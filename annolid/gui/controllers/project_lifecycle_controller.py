"""Controller for Annolid project lifecycle: schema editor, creation, open/close, recent history, and async export."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

from qtpy import QtCore, QtWidgets

from annolid.domain import (
    DEFAULT_SCHEMA_FILENAME,
    default_behavior_spec,
    load_behavior_spec,
)
from annolid.services.project_workspace import (
    export_project_bundle,
    prune_missing_recent_entries,
    resolve_project_dir,
    upsert_recent_project_entries,
)
from annolid.utils.logger import logger

__all__ = [
    "ProjectLifecycleController",
    "_ProjectExportBridge",
    "_ProjectExportWorker",
]


class _ProjectExportWorker(QtCore.QObject):
    """Background worker exporting an Annolid project folder or atomic ZIP archive."""

    progressChanged = QtCore.Signal(int, int, str)  # done, total, rel_path
    finished = QtCore.Signal(bool, str)  # ok, message

    def __init__(
        self,
        *,
        project_dir: Path,
        export_path: Path,
        config: Optional[Dict[str, Any]] = None,
        include_data: bool = True,
        include_models: bool = False,
        as_zip: bool = False,
    ) -> None:
        super().__init__()
        self._project_dir = Path(project_dir)
        self._export_path = Path(export_path)
        self._config = dict(config) if config else None
        self._include_data = bool(include_data)
        self._include_models = bool(include_models)
        self._as_zip = bool(as_zip)
        self._cancel_event = threading.Event()

    @QtCore.Slot()
    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @QtCore.Slot()
    def run(self) -> None:
        ok = False
        message = "Export failed."
        try:
            ok, message = export_project_bundle(
                self._project_dir,
                self._export_path,
                config=self._config,
                include_data=self._include_data,
                include_models=self._include_models,
                as_zip=self._as_zip,
                progress_callback=lambda done, total, rel: self.progressChanged.emit(
                    int(done), int(total), str(rel)
                ),
                cancel_check=self._cancel_event.is_set,
            )
        except Exception as exc:
            ok = False
            message = f"Failed to export project: {exc}"
        finally:
            self.finished.emit(bool(ok), str(message))
            app = QtCore.QCoreApplication.instance()
            if app is not None and self.thread() != app.thread():
                try:
                    self.moveToThread(app.thread())
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed returning project export worker to main thread: %s",
                        exc,
                        exc_info=True,
                    )


class _ProjectExportBridge(QtCore.QObject):
    """GUI-thread QObject receiver ensuring worker signals never run on the worker thread."""

    def __init__(
        self,
        *,
        on_progress,
        on_finished,
        parent: Optional[QtCore.QObject] = None,
        owner: Optional[QtCore.QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._on_progress = on_progress
        self._on_finished = on_finished
        self._active = True
        if isinstance(owner, QtCore.QObject):
            try:
                owner.destroyed.connect(self.deactivate)
            except RuntimeError:
                self._active = False

    def deactivate(self) -> None:
        self._active = False
        self._on_progress = None
        self._on_finished = None

    @QtCore.Slot(int, int, str)
    def handle_progress(self, done: int, total: int, label: str) -> None:
        if not self._active or not callable(self._on_progress):
            return
        self._on_progress(done, total, label)

    @QtCore.Slot(bool, str)
    def handle_finished(self, ok: bool, message: str) -> None:
        if not self._active or not callable(self._on_finished):
            return
        self._on_finished(ok, message)


class ProjectLifecycleController:
    """Coordinate project schema editing, project open/create/close, recent history, and export."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _parent_qobject(self) -> QtCore.QObject | None:
        return self._window if isinstance(self._window, QtCore.QObject) else None

    def _show_status(self, message: str, timeout_ms: int) -> None:
        status_bar_fn = getattr(self._window, "statusBar", None)
        status_bar = status_bar_fn() if callable(status_bar_fn) else None
        if status_bar is not None:
            status_bar.showMessage(message, timeout_ms)

    def open_project_schema_dialog(self) -> None:
        """Open the schema editor dialog and persist changes."""
        from annolid.gui.widgets.project_dialog import ProjectDialog

        win = self._window
        schema = getattr(win, "project_schema", None) or default_behavior_spec()
        dialog = ProjectDialog(schema, parent=self._parent_widget())
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            new_schema = dialog.get_schema()
            win.project_schema = new_schema
            refresh_catalog = getattr(win, "_refresh_behavior_catalog_views", None)
            if callable(refresh_catalog):
                refresh_catalog()

            save_catalog = getattr(win, "save_behavior_catalog", None)
            if callable(save_catalog):
                try:
                    save_result = save_catalog()
                except OSError as exc:
                    QtWidgets.QMessageBox.critical(
                        self._parent_widget(),
                        self._tr("Project Schema"),
                        self._tr("Failed to save schema:\n%s") % exc,
                    )
                else:
                    target_path = str(
                        (save_result or {}).get("path")
                        or getattr(win, "project_schema_path", "")
                    )
                    if target_path:
                        self._show_status(
                            self._tr("Project schema saved to %s")
                            % Path(target_path).name,
                            4000,
                        )

            imported = getattr(dialog, "imported_boris_project", None)
            if imported is not None and imported.observations:
                reply = QtWidgets.QMessageBox.question(
                    self._parent_widget(),
                    self._tr("Load BORIS Observations"),
                    self._tr(
                        "The imported BORIS project contains %d observation(s). "
                        "Load an observation's behavior events into the timeline now?"
                    )
                    % len(imported.observations),
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                    QtWidgets.QMessageBox.Yes,
                )
                if reply == QtWidgets.QMessageBox.Yes:
                    chosen_obs = imported.observations[0]
                    if len(imported.observations) > 1:
                        obs_ids = [o.observation_id for o in imported.observations]
                        choice, ok = QtWidgets.QInputDialog.getItem(
                            self._parent_widget(),
                            self._tr("Select BORIS Observation"),
                            self._tr("Observation:"),
                            obs_ids,
                            0,
                            False,
                        )
                        if not ok:
                            return
                        chosen_obs = next(
                            (
                                o
                                for o in imported.observations
                                if o.observation_id == choice
                            ),
                            imported.observations[0],
                        )
                    fps = (
                        float(win.fps)
                        if getattr(win, "fps", None) and win.fps > 0
                        else float(chosen_obs.fps or 29.97)
                    )
                    behavior_controller = getattr(win, "behavior_controller", None)
                    if behavior_controller is not None:
                        behavior_controller.load_events_from_rows(
                            chosen_obs.events,
                            time_to_frame=lambda t: int(round(float(t) * fps)),
                        )
                        if getattr(win, "seekbar", None) is not None:
                            behavior_controller.attach_slider(win.seekbar)
                    refresh_log = getattr(win, "_refresh_behavior_log", None)
                    if callable(refresh_log):
                        refresh_log()
                    refresh_badges = getattr(
                        win, "_refresh_ethogram_active_badges", None
                    )
                    if callable(refresh_badges):
                        refresh_badges()

    def open_new_project_wizard(self) -> None:
        """Open the new project wizard for guided project creation."""
        from annolid.gui.widgets.project_wizard import ProjectWizard

        win = self._window
        wizard = ProjectWizard(parent=self._parent_widget())

        def _handle_created(
            path: Any, schema: Any, videos: Any, _w: Any = wizard
        ) -> None:
            on_created = getattr(win, "_on_project_created", None)
            if not callable(on_created):
                on_created = self.on_project_created
            on_created(
                path,
                schema,
                videos,
                open_first_video=bool(_w.should_open_video()),
            )

        wizard.project_created.connect(_handle_created)
        wizard.exec_()

    def register_videos_in_manager(self, videos: List[str]) -> None:
        video_mgr = getattr(self._window, "video_manager_widget", None)
        if video_mgr is None:
            return
        add_fn = getattr(video_mgr, "add_video", None)
        if not callable(add_fn):
            return
        for video in videos or []:
            path_str = str(video or "").strip()
            if path_str and Path(path_str).exists():
                try:
                    add_fn(path_str)
                except Exception:
                    logger.debug("Failed adding video %s to manager", path_str)

    def get_recent_projects(
        self, *, prune_missing: bool = True
    ) -> List[Dict[str, str]]:
        """Return persisted recent projects as normalized dicts."""
        win = self._window
        manager = getattr(win, "settings_manager", None)
        if manager is not None and callable(
            getattr(manager, "get_recent_projects", None)
        ):
            return manager.get_recent_projects(prune_missing=prune_missing)
        settings = getattr(win, "settings", None)
        if settings is None:
            return []
        raw = settings.value("recentProjects", "[]")
        entries: list[Any] = []
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    entries = parsed
            except json.JSONDecodeError:
                entries = []
        elif isinstance(raw, list):
            entries = raw
        if prune_missing:
            cleaned = prune_missing_recent_entries(entries)
            if len(cleaned) != len(entries):
                try:
                    settings.setValue("recentProjects", json.dumps(cleaned))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed persisting pruned recentProjects list: %s",
                        exc,
                        exc_info=True,
                    )
            return cleaned
        return [
            {
                "name": str(e.get("name") or "") if isinstance(e, dict) else "",
                "path": str(e.get("path") or e or ""),
                "last_opened": str(e.get("last_opened") or "")
                if isinstance(e, dict)
                else "",
            }
            for e in entries
            if (isinstance(e, dict) and e.get("path"))
            or (isinstance(e, str) and e.strip())
        ]

    def record_recent_project(self, project_path: Path | str, name: str = "") -> None:
        win = self._window
        manager = getattr(win, "settings_manager", None)
        if manager is not None and callable(
            getattr(manager, "add_recent_project", None)
        ):
            manager.add_recent_project(str(project_path), name=name)
            return
        settings = getattr(win, "settings", None)
        if settings is None:
            return
        get_recent = getattr(win, "get_recent_projects", self.get_recent_projects)
        updated = upsert_recent_project_entries(
            get_recent(prune_missing=False),
            project_path,
            name=name,
            max_entries=12,
        )
        try:
            settings.setValue("recentProjects", json.dumps(updated))
        except Exception:
            logger.debug("Failed persisting recentProjects", exc_info=True)

    def refresh_project_hub(self, *, context: str) -> None:
        hub = getattr(self._window, "_project_hub_dialog", None)
        if hub is None:
            return
        try:
            hub.refresh()
        except Exception as exc:
            logger.debug(
                "Failed refreshing Project Hub %s: %s", context, exc, exc_info=True
            )

    def clear_recent_history(self) -> None:
        """Clear both recent projects and recent files from memory and QSettings."""
        win = self._window
        if hasattr(win, "recentFiles"):
            win.recentFiles = []
        manager = getattr(win, "settings_manager", None)
        if manager is not None:
            if callable(getattr(manager, "clear_recent_files", None)):
                manager.clear_recent_files()
            if callable(getattr(manager, "clear_recent_projects", None)):
                manager.clear_recent_projects()
        else:
            settings = getattr(win, "settings", None)
            if settings is not None:
                try:
                    settings.setValue("recentFiles", [])
                    settings.setValue("recentProjects", "[]")
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug(
                        "Failed clearing recent history in settings: %s",
                        exc,
                        exc_info=True,
                    )
        refresh_hub = getattr(win, "_refresh_project_hub", self.refresh_project_hub)
        refresh_hub(context="after clearing recent history")
        self._show_status(self._tr("Cleared recent projects and files"), 2500)

    def on_project_created(
        self,
        project_path: Path,
        schema: Any,
        videos: list,
        *,
        open_first_video: bool = True,
    ) -> None:
        """Handle project creation from the wizard."""
        win = self._window
        project_dir = resolve_project_dir(project_path)
        controller = getattr(win, "project_controller", None)
        if controller is not None:
            try:
                controller.load_project(project_dir)
            except Exception:
                logger.debug(
                    "ProjectController failed to load newly created project %s",
                    project_dir,
                    exc_info=True,
                )

        win.project_schema = schema
        win.project_schema_path = project_dir / DEFAULT_SCHEMA_FILENAME
        refresh_catalog = getattr(win, "_refresh_behavior_catalog_views", None)
        if callable(refresh_catalog):
            refresh_catalog()
        configure_pose = getattr(win, "_configure_pose_schema_from_project", None)
        if callable(configure_pose):
            configure_pose(schema, project_dir=project_dir)

        record_recent = getattr(
            win, "_record_recent_project", self.record_recent_project
        )
        record_recent(project_dir, name=project_dir.name)
        video_list = [str(v) for v in (videos or []) if str(v or "").strip()]
        register_videos = getattr(
            win, "_register_videos_in_manager", self.register_videos_in_manager
        )
        register_videos(video_list)

        if video_list and open_first_video and hasattr(win, "openVideo"):
            win.openVideo(from_video_list=True, video_path=video_list[0])

        refresh_hub = getattr(win, "_refresh_project_hub", self.refresh_project_hub)
        refresh_hub(context="after project creation")

        self._show_status(
            self._tr("Project '%s' created successfully") % project_dir.name,
            5000,
        )

    def open_project(
        self,
        project_path: Optional[str | Path] = None,
        *,
        open_first_video: bool = True,
    ) -> bool:
        """Open an existing Annolid project folder (or `project.annolid.json`)."""
        win = self._window
        target = project_path
        if not target:
            start_dir = str(getattr(win, "lastOpenDir", None) or Path.home())
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self._parent_widget(),
                self._tr("Open Annolid Project Folder"),
                start_dir,
            )
            if not chosen:
                return False
            target = chosen

        project_dir = resolve_project_dir(target)
        controller = getattr(win, "project_controller", None)
        if controller is None:
            return False

        loaded = controller.load_project(project_dir)
        if not loaded:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Open Project"),
                self._tr("Could not open Annolid project at:\n%s") % str(project_dir),
            )
            return False

        info = controller.get_project_info() or {}
        schema_file = project_dir / DEFAULT_SCHEMA_FILENAME
        if schema_file.is_file():
            try:
                schema, resolved_schema_path = load_behavior_spec(path=schema_file)
                win.project_schema = schema
                win.project_schema_path = resolved_schema_path or schema_file
                refresh_catalog = getattr(win, "_refresh_behavior_catalog_views", None)
                if callable(refresh_catalog):
                    refresh_catalog()
                configure_pose = getattr(
                    win, "_configure_pose_schema_from_project", None
                )
                if callable(configure_pose):
                    configure_pose(schema, project_dir=project_dir)
            except Exception as exc:
                logger.debug("Failed loading behavior schema from project: %s", exc)

        win.lastOpenDir = str(project_dir)
        project_name = str(info.get("name") or project_dir.name)
        record_recent = getattr(
            win, "_record_recent_project", self.record_recent_project
        )
        record_recent(project_dir, name=project_name)

        project_videos = [
            v for v in controller.get_project_videos() if Path(v).is_file()
        ]
        register_videos = getattr(
            win, "_register_videos_in_manager", self.register_videos_in_manager
        )
        register_videos(project_videos)
        if open_first_video and project_videos and hasattr(win, "openVideo"):
            win.openVideo(from_video_list=True, video_path=project_videos[0])
        elif not project_videos and hasattr(win, "importDirImages"):
            images_dir = controller.get_project_directory("images")
            annotations_dir = controller.get_project_directory("annotations")
            browse_dir = None
            if (
                images_dir is not None
                and images_dir.is_dir()
                and any(images_dir.iterdir())
            ):
                browse_dir = images_dir
            elif (
                annotations_dir is not None
                and annotations_dir.is_dir()
                and any(annotations_dir.iterdir())
            ):
                browse_dir = annotations_dir
            if browse_dir is not None:
                win.importDirImages(str(browse_dir), load=False)

        refresh_hub = getattr(win, "_refresh_project_hub", self.refresh_project_hub)
        refresh_hub(context="after opening project")

        self._show_status(
            self._tr("Opened project '%s'") % project_name,
            4000,
        )
        return True

    def add_videos_to_active_project(
        self,
        video_paths: Optional[List[str]] = None,
        *,
        copy_into_project: bool = False,
    ) -> List[str]:
        """Add video files to the active project and Video Manager."""
        win = self._window
        controller = getattr(win, "project_controller", None)
        if controller is None or not controller.is_project_loaded():
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Add Videos"),
                self._tr("Open or create an Annolid project first."),
            )
            return []

        selected = list(video_paths or [])
        if not selected:
            files, _ = QtWidgets.QFileDialog.getOpenFileNames(
                self._parent_widget(),
                self._tr("Add Videos to Project"),
                str(controller.get_current_project_path() or Path.home()),
                "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
            )
            selected = list(files or [])
        if not selected:
            return []

        ok, registered = controller.register_project_videos(
            selected, copy_into_project=copy_into_project
        )
        if not ok:
            return []

        register_videos = getattr(
            win, "_register_videos_in_manager", self.register_videos_in_manager
        )
        register_videos(registered)
        refresh_hub = getattr(win, "_refresh_project_hub", self.refresh_project_hub)
        refresh_hub(context="after adding videos")
        self._show_status(
            self._tr("Added %d video(s) to project") % len(registered),
            3500,
        )
        return registered

    def close_active_project(self) -> None:
        """Close the currently loaded project and refresh Project Hub views."""
        win = self._window
        controller = getattr(win, "project_controller", None)
        if controller is None:
            return
        active_path = controller.get_current_project_path()
        controller.close_project()
        schema_path = getattr(win, "project_schema_path", None)
        if active_path is not None and schema_path is not None:
            if Path(schema_path).resolve().is_relative_to(Path(active_path).resolve()):
                win.project_schema_path = None
        refresh_hub = getattr(win, "_refresh_project_hub", self.refresh_project_hub)
        refresh_hub(context="after closing project")
        self._show_status(self._tr("Closed active project"), 3000)

    def cancel_active_project_export(self, *, wait_ms: int = 2000) -> None:
        """Cooperatively cancel and retire any running project export worker."""
        from annolid.gui.qt_threads import retire_thread

        win = self._window
        worker = getattr(win, "_project_export_worker", None)
        thread = getattr(win, "_project_export_thread", None)
        progress = getattr(win, "_project_export_progress", None)
        bridge = getattr(win, "_project_export_bridge", None)
        if worker is not None:
            try:
                worker.cancel()
            except RuntimeError as exc:
                logger.debug(
                    "Project export worker already deleted during cancel: %s",
                    exc,
                    exc_info=True,
                )
        if progress is not None:
            try:
                progress.canceled.disconnect()
            except (RuntimeError, TypeError) as exc:
                logger.debug(
                    "Project export progress cancel signal already disconnected: %s",
                    exc,
                    exc_info=True,
                )
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError as exc:
                logger.debug(
                    "Project export progress dialog already deleted: %s",
                    exc,
                    exc_info=True,
                )
            win._project_export_progress = None
        if wait_ms > 0:
            win._project_export_thread = None
            win._project_export_worker = None
            win._project_export_bridge = None
            retire_thread(
                thread,
                worker,
                bridge=bridge,
                wait_ms=wait_ms,
                delete_later=True,
            )

    def export_current_project(
        self,
        *,
        target_path: Optional[str | Path] = None,
        include_data: bool = True,
        include_models: bool = False,
        async_export: bool = True,
    ) -> bool:
        """Export the active Annolid project to a `.zip` archive or folder.

        Runs on a cancellable background `QThread` with a progress dialog by default
        so multi-GB video exports never block the UI thread.
        """
        win = self._window
        controller = getattr(win, "project_controller", None)
        if controller is None or not controller.is_project_loaded():
            QtWidgets.QMessageBox.information(
                self._parent_widget(),
                self._tr("Export Project"),
                self._tr("Open or create an Annolid project first."),
            )
            return False

        existing_thread = getattr(win, "_project_export_thread", None)
        if existing_thread is not None:
            try:
                if existing_thread.isRunning():
                    QtWidgets.QMessageBox.information(
                        self._parent_widget(),
                        self._tr("Export Project"),
                        self._tr("A project export is already in progress."),
                    )
                    return False
            except RuntimeError:
                win._project_export_thread = None

        info = controller.get_project_info() or {}
        project_dir = controller.get_current_project_path()
        if project_dir is None:
            return False

        if target_path is None:
            project_name = str(info.get("name") or "annolid_project")
            default_zip = str(Path.home() / f"{project_name}_bundle.zip")
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
                self._parent_widget(),
                self._tr("Export Project Bundle"),
                default_zip,
                "ZIP Archive (*.zip);;Folder (*)",
            )
            if not chosen:
                return False
            target = Path(chosen)
        else:
            target = Path(target_path)

        as_zip = target.suffix.lower() == ".zip"
        if not async_export:
            ok = controller.export_project(
                target,
                include_data=include_data,
                include_models=include_models,
                as_zip=as_zip,
            )
            if ok:
                self._show_status(
                    self._tr("Exported project to %s") % target.name,
                    4000,
                )
            return bool(ok)

        from annolid.gui.qt_threads import (
            anchor_thread,
            configure_worker_thread_stack,
            retire_thread,
        )

        config_snapshot: Dict[str, Any] = {
            "directories": dict(info.get("directories") or {})
        }
        worker = _ProjectExportWorker(
            project_dir=Path(project_dir),
            export_path=target,
            config=config_snapshot,
            include_data=include_data,
            include_models=include_models,
            as_zip=as_zip,
        )
        thread = configure_worker_thread_stack(QtCore.QThread())
        worker.moveToThread(thread)

        progress = QtWidgets.QProgressDialog(
            self._tr("Preparing project export…"),
            self._tr("Cancel"),
            0,
            0,
            self._parent_widget(),
        )
        progress.setWindowTitle(self._tr("Export Project Bundle"))
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumDuration(0)
        progress.canceled.connect(worker.cancel, QtCore.Qt.DirectConnection)

        def _on_progress(done: int, total: int, label: str) -> None:
            if getattr(win, "_project_export_progress", None) is not progress:
                return
            try:
                if total > 0:
                    if progress.maximum() != total:
                        progress.setRange(0, total)
                    progress.setValue(min(done, total))
                    progress.setLabelText(
                        self._tr("Exporting (%d/%d): %s") % (done, total, label)
                    )
                else:
                    progress.setLabelText(label or self._tr("Exporting project…"))
            except RuntimeError as exc:
                logger.debug(
                    "Project export progress dialog deleted before update: %s",
                    exc,
                    exc_info=True,
                )

        def _on_finished(ok: bool, message: str) -> None:
            cancelled = worker.is_cancelled()
            if getattr(win, "_project_export_progress", None) is progress:
                win._project_export_progress = None
            try:
                progress.canceled.disconnect()
            except (RuntimeError, TypeError) as exc:
                logger.debug(
                    "Project export progress cancel signal already disconnected: %s",
                    exc,
                    exc_info=True,
                )
            try:
                progress.close()
                progress.deleteLater()
            except RuntimeError as exc:
                logger.debug(
                    "Project export progress dialog already deleted on finish: %s",
                    exc,
                    exc_info=True,
                )

            if getattr(win, "_project_export_thread", None) is thread:
                win._project_export_thread = None
            if getattr(win, "_project_export_worker", None) is worker:
                win._project_export_worker = None
            if getattr(win, "_project_export_bridge", None) is bridge:
                win._project_export_bridge = None
            retire_thread(
                thread,
                worker,
                bridge=bridge,
                wait_ms=2000,
                delete_later=True,
            )

            if ok:
                self._show_status(
                    self._tr("Exported project to %s") % target.name,
                    4000,
                )
            elif cancelled:
                self._show_status(self._tr("Project export cancelled"), 3500)
            else:
                self._show_status(self._tr("Project export failed: %s") % message, 5000)
                if controller is not None and hasattr(controller, "project_error"):
                    try:
                        controller.project_error.emit(message)
                    except (AttributeError, RuntimeError, TypeError) as exc:
                        logger.debug(
                            "Failed emitting project_error signal after export failure: %s",
                            exc,
                            exc_info=True,
                        )
                QtWidgets.QMessageBox.warning(
                    self._parent_widget(),
                    self._tr("Export Project"),
                    message,
                )

            refresh_hub = getattr(win, "_refresh_project_hub", self.refresh_project_hub)
            refresh_hub(context="after project export")

        bridge = _ProjectExportBridge(
            on_progress=_on_progress,
            on_finished=_on_finished,
            owner=self._parent_qobject(),
        )
        anchor_thread(thread, worker, bridge)
        worker.progressChanged.connect(
            bridge.handle_progress, QtCore.Qt.QueuedConnection
        )
        worker.finished.connect(bridge.handle_finished, QtCore.Qt.QueuedConnection)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)

        win._project_export_bridge = bridge
        win._project_export_worker = worker
        win._project_export_thread = thread
        win._project_export_progress = progress
        progress.show()
        thread.start()
        return True
