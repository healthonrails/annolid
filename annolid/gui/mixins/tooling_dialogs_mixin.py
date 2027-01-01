from __future__ import annotations

import functools
import webbrowser
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

from annolid.annotation.pose_schema import PoseSchema
from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.studio_dialogs_controller import StudioDialogsController
from annolid.gui.cursor_utils import set_widget_busy_cursor
from annolid.gui.window_base import newAction
from annolid.utils.logger import logger


def _studio_dialogs_controller_for(host: object) -> StudioDialogsController:
    return resolve_window_controller(
        host,
        mixin_cls=ToolingDialogsMixin,
        prop_name="studio_dialogs_controller",
        cache_attr="_studio_dialogs_controller",
        factory=StudioDialogsController,
    )


class ToolingDialogsMixin:
    """UI actions and utility dialogs for tools, conversion, and schemas."""

    @property
    def studio_dialogs_controller(self) -> StudioDialogsController:
        return _studio_dialogs_controller_for(self)

    def _setup_canvas_screenshot_action(self):
        action = functools.partial(newAction, self)
        self.save_canvas_screenshot_action = action(
            self.tr("Save Canvas Image"),
            self._save_canvas_screenshot,
            "Ctrl+Shift+I",
            "Save Canvas Image",
            self.tr("Save the current canvas as a PNG image."),
            enabled=True,
        )
        self.menus.file.addAction(self.save_canvas_screenshot_action)

    def _setup_open_pdf_action(self):
        action = functools.partial(newAction, self)
        self.open_pdf_action = action(
            self.tr("Open &PDF..."),
            self.pdf_import_widget.open_pdf,
            None,
            "open",
            self.tr("Convert PDF pages to images and load them"),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            actions = file_menu.actions()
            target_action = None
            for act in actions:
                text = act.text() if act is not None else ""
                if text and "Open Dir" in text:
                    target_action = act
                    break
            if target_action:
                file_menu.insertAction(target_action, self.open_pdf_action)
            else:
                file_menu.addAction(self.open_pdf_action)

    def _setup_label_collection_action(self) -> None:
        action = functools.partial(newAction, self)
        self.collect_labels_action = action(
            self.tr("Collect &Labels..."),
            self._open_label_collection_dialog,
            None,
            "open",
            self.tr("Index labeled PNG/JSON pairs into a central dataset JSONL file."),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.collect_labels_action)

    def _setup_log_manager_action(self) -> None:
        action = functools.partial(newAction, self)
        self.manage_logs_action = action(
            self.tr("Manage &Logs..."),
            self._open_log_manager_dialog,
            None,
            "open",
            self.tr("Open Annolid logs manager."),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.manage_logs_action)

    def ensure_background_task_manager(self):
        manager = getattr(self, "_background_task_manager", None)
        if manager is None:
            from annolid.gui.background_tasks import BackgroundTaskManager

            parent_obj = self if isinstance(self, QtCore.QObject) else None
            manager = BackgroundTaskManager(parent=parent_obj)
            self._background_task_manager = manager
        return manager

    @property
    def background_task_manager(self):
        return self.ensure_background_task_manager()

    def setup_background_tasks_dock(self) -> None:
        if getattr(self, "background_tasks_dock", None) is not None:
            return
        from annolid.gui.widgets.background_tasks_dock import BackgroundTasksDock

        manager = self.ensure_background_task_manager()
        parent_widget = self if isinstance(self, QtWidgets.QWidget) else None
        dock = BackgroundTasksDock(manager, parent=parent_widget)
        dock.hide()
        self.background_tasks_dock = dock
        add_dock = getattr(self, "addDockWidget", None)
        if callable(add_dock):
            add_dock(QtCore.Qt.BottomDockWidgetArea, dock)
        view_menu = getattr(getattr(self, "menus", None), "view", None)
        if view_menu is not None:
            view_menu.addAction(dock.toggleViewAction())

    def show_background_tasks_dock(self) -> None:
        if getattr(self, "background_tasks_dock", None) is None:
            self.setup_background_tasks_dock()
        dock = getattr(self, "background_tasks_dock", None)
        if dock is not None:
            try:
                dock.show()
                dock.raise_()
            except RuntimeError:
                logger.debug(
                    "Ignored showing BackgroundTasksDock after teardown.",
                    exc_info=True,
                )

    def _apply_diff_ghost_overlay(self, frame_number: int, shapes: list) -> None:
        self._active_diff_ghost_overlay = (int(frame_number), list(shapes or []))
        canvas = getattr(self, "canvas", None)
        if canvas is None or not callable(getattr(canvas, "setDiffGhostShapes", None)):
            return
        current_frame = getattr(self, "frame_number", None)
        try:
            if current_frame is not None and int(current_frame) == int(frame_number):
                canvas.setDiffGhostShapes(self._active_diff_ghost_overlay[1])
        except (TypeError, ValueError, RuntimeError):
            logger.debug(
                "Failed applying immediate diff ghost overlay for frame %s",
                frame_number,
                exc_info=True,
            )

    def _clear_diff_ghost_overlay(self) -> None:
        self._active_diff_ghost_overlay = None
        canvas = getattr(self, "canvas", None)
        if canvas is not None and callable(
            getattr(canvas, "clearDiffGhostShapes", None)
        ):
            try:
                canvas.clearDiffGhostShapes()
            except RuntimeError:
                logger.debug(
                    "Ignored clearing diff ghost overlay after canvas teardown.",
                    exc_info=True,
                )

    def _adopt_diff_run_b_shapes(
        self,
        frame_number: int,
        shape_dicts: list,
        mode: str = "replace_matching_labels",
    ) -> int:
        """Adopt Run B shapes from AnnotationDiffDialog onto the canvas with Undo/Redo support."""
        from annolid.annotation.shape_io import deserialize_shape_record

        current_frame = getattr(self, "frame_number", None)
        if current_frame is not None:
            try:
                if int(current_frame) != int(frame_number):
                    set_frame = getattr(self, "set_frame_number", None)
                    if callable(set_frame):
                        set_frame(int(frame_number))
            except (TypeError, ValueError):
                pass

        canvas = getattr(self, "canvas", None)
        if canvas is None:
            return 0
        if not getattr(canvas, "shapesBackups", None) and callable(
            getattr(canvas, "storeShapes", None)
        ):
            canvas.storeShapes()

        incoming_dicts = [dict(s) for s in (shape_dicts or ()) if isinstance(s, dict)]
        incoming_labels = {
            str(s.get("label") or "").strip()
            for s in incoming_dicts
            if str(s.get("label") or "").strip()
        }
        existing_shapes = list(getattr(canvas, "shapes", ()) or ())
        if str(mode or "").strip().lower() == "replace_all":
            kept: list = []
        else:
            kept = [
                sh
                for sh in existing_shapes
                if str(getattr(sh, "label", "") or "").strip() not in incoming_labels
            ]

        normalized = [deserialize_shape_record(item) for item in incoming_dicts]
        materialize = getattr(self, "_materialize_label_shapes", None)
        if callable(materialize):
            new_shapes = list(materialize(normalized))
        else:
            from annolid.gui.shape import Shape

            new_shapes = []
            for rec in normalized:
                shape = Shape(
                    label=str(rec.get("label") or ""),
                    shape_type=str(rec.get("shape_type") or "polygon"),
                    flags=dict(rec.get("flags") or {}),
                    group_id=rec.get("group_id"),
                    description=rec.get("description") or "",
                )
                for pt in rec.get("points") or ():
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        shape.addPoint(QtCore.QPointF(float(pt[0]), float(pt[1])))
                shape.close()
                new_shapes.append(shape)

        merged = kept + new_shapes
        load_shapes = getattr(self, "loadShapes", None)
        if callable(load_shapes):
            load_shapes(merged, replace=True)
        elif callable(getattr(canvas, "loadShapes", None)):
            canvas.loadShapes(merged, replace=True)

        set_dirty = getattr(self, "setDirty", None)
        if callable(set_dirty):
            set_dirty()
        self._clear_diff_ghost_overlay()

        status_bar_fn = getattr(self, "statusBar", None)
        if callable(status_bar_fn):
            try:
                sb = status_bar_fn()
                if sb is not None:
                    sb.showMessage(
                        f"Adopted {len(new_shapes)} Run B shape(s) on frame {int(frame_number)} (Ctrl+Z to undo).",
                        6000,
                    )
            except RuntimeError:
                logger.debug(
                    "Ignored statusBar update after adopting diff Run B shapes.",
                    exc_info=True,
                )
        return len(new_shapes)

    def _setup_project_doctor_action(self) -> None:
        action = functools.partial(newAction, self)
        self.project_doctor_action = action(
            self.tr("Project && Storage &Health Doctor..."),
            self._open_project_doctor_dialog,
            None,
            "open",
            self.tr(
                "Audit project/results dual-storage integrity (.json and *_annotations.ndjson) and run safe atomic repair."
            ),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.project_doctor_action)

    def _open_project_doctor_dialog(self) -> None:
        from annolid.gui.widgets.project_doctor_dialog import ProjectDoctorDialog

        initial = (
            getattr(self, "video_results_folder", None)
            or getattr(self, "lastOpenDir", None)
            or None
        )
        manager = self.ensure_background_task_manager()
        parent_widget = self if isinstance(self, QtWidgets.QWidget) else None
        dlg = ProjectDoctorDialog(
            initial_path=initial,
            task_manager=manager,
            parent=parent_widget,
        )
        dlg.exec_()

    def _setup_annotation_diff_action(self) -> None:
        action = functools.partial(newAction, self)
        self.annotation_diff_action = action(
            self.tr("Compare Annotation &Runs (Diff)..."),
            self._open_annotation_diff_dialog,
            None,
            "open",
            self.tr(
                "Compare two dual-storage annotation or tracking runs (IoU, OKS, and top divergent frames)."
            ),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.annotation_diff_action)

    def _open_annotation_diff_dialog(self) -> None:
        from annolid.gui.widgets.annotation_diff_dialog import AnnotationDiffDialog

        existing = getattr(self, "_annotation_diff_dialog", None)
        if existing is not None:
            try:
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                self._annotation_diff_dialog = None

        initial_a = (
            getattr(self, "video_results_folder", None)
            or getattr(self, "lastOpenDir", None)
            or None
        )
        manager = self.ensure_background_task_manager()
        parent_widget = self if isinstance(self, QtWidgets.QWidget) else None
        dlg = AnnotationDiffDialog(
            initial_run_a=initial_a,
            task_manager=manager,
            parent=parent_widget,
        )
        dlg.setModal(False)
        dlg.diff_ghost_requested.connect(self._apply_diff_ghost_overlay)
        dlg.diff_ghost_cleared.connect(self._clear_diff_ghost_overlay)
        dlg.adopt_run_b_requested.connect(self._adopt_diff_run_b_shapes)
        set_frame = getattr(self, "set_frame_number", None)
        if callable(set_frame):
            dlg.frame_jump_requested.connect(set_frame)

        def _clear_dialog_ref(_result: int = 0, target=dlg) -> None:
            if getattr(self, "_annotation_diff_dialog", None) is target:
                self._annotation_diff_dialog = None

        dlg.finished.connect(_clear_dialog_ref)
        self._annotation_diff_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _setup_compact_annotations_action(self) -> None:
        action = functools.partial(newAction, self)
        self.compact_annotations_action = action(
            self.tr("Compact Annotation &Stores..."),
            self.compact_annotation_stores_in_background,
            None,
            "open",
            self.tr(
                "Atomically compact superseded rows in *_annotations.ndjson stores in the background."
            ),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.compact_annotations_action)

    def compact_annotation_stores_in_background(
        self,
        target_dir: str | Path | None = None,
        *,
        backup: bool = True,
    ) -> str | None:
        """Compact ``*_annotations.ndjson`` stores asynchronously via BackgroundTaskManager."""
        if not target_dir or isinstance(target_dir, bool):
            default_dir = str(
                getattr(self, "video_results_folder", None)
                or getattr(self, "lastOpenDir", None)
                or Path.home()
            )
            parent_widget = self if isinstance(self, QtWidgets.QWidget) else None
            selected = QtWidgets.QFileDialog.getExistingDirectory(
                parent_widget,
                self.tr("Select Folder to Compact *_annotations.ndjson Stores"),
                default_dir,
            )
            if not selected:
                return None
            target = Path(selected)
        else:
            target = Path(target_dir)

        from annolid.services.annotation_ops import compact_annotation_stores

        manager = self.ensure_background_task_manager()
        self.show_background_tasks_dock()

        def _worker(cancel_event, report_progress):
            return compact_annotation_stores(
                target,
                dry_run=False,
                backup=backup,
                sort_by_frame=True,
                recursive=True,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(results) -> None:
            removed = sum(item.redundant_lines_removed for item in results)
            saved = sum(item.bytes_saved for item in results)
            msg = (
                f"Compacted {len(results)} store(s): "
                f"removed {removed} redundant row(s), saved {saved} bytes."
            )
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    sb = status_bar_fn()
                    if sb is not None:
                        sb.showMessage(msg, 6000)
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar update after teardown during compaction.",
                        exc_info=True,
                    )

        def _on_error(err: str) -> None:
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    sb = status_bar_fn()
                    if sb is not None:
                        sb.showMessage(f"Annotation compaction failed: {err}", 8000)
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar error update after teardown.",
                        exc_info=True,
                    )

        return manager.submit(
            f"Compact NDJSON ({target.name})",
            _worker,
            category="storage",
            output_path=target,
            on_result=_on_result,
            on_error=_on_error,
        )

    def materialize_annotation_store_in_background(
        self,
        source_path: str | Path | None = None,
        *,
        direction: str = "to-json",
        output_path: str | Path | None = None,
        overwrite: bool = False,
        backup: bool = True,
    ) -> str | None:
        """Sync NDJSON <-> per-frame LabelMe .json asynchronously via BackgroundTaskManager."""
        if not source_path or isinstance(source_path, bool):
            default_dir = str(
                getattr(self, "video_results_folder", None)
                or getattr(self, "lastOpenDir", None)
                or Path.home()
            )
            parent_widget = self if isinstance(self, QtWidgets.QWidget) else None
            selected = QtWidgets.QFileDialog.getExistingDirectory(
                parent_widget,
                self.tr("Select Annotation Folder to Sync"),
                default_dir,
            )
            if not selected:
                return None
            src = Path(selected)
        else:
            src = Path(source_path)

        from annolid.services.annotation_ops import materialize_annotation_store

        manager = self.ensure_background_task_manager()
        self.show_background_tasks_dock()
        resolved_out = Path(output_path) if output_path is not None else src

        def _worker(cancel_event, report_progress):
            res = materialize_annotation_store(
                src,
                direction=direction,
                output_path=output_path,
                overwrite=overwrite,
                dry_run=False,
                backup=backup,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )
            return res.to_dict()

        def _on_result(payload: dict) -> None:
            msg = (
                f"Materialized ({payload.get('direction', direction)}): "
                f"written={payload.get('frames_written', 0)}, "
                f"skipped={payload.get('frames_skipped', 0)}."
            )
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    sb = status_bar_fn()
                    if sb is not None:
                        sb.showMessage(msg, 6000)
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar update after materialize teardown.",
                        exc_info=True,
                    )

        def _on_error(err: str) -> None:
            status_bar_fn = getattr(self, "statusBar", None)
            if callable(status_bar_fn):
                try:
                    sb = status_bar_fn()
                    if sb is not None:
                        sb.showMessage(f"Annotation sync failed: {err}", 8000)
                except RuntimeError:
                    logger.debug(
                        "Ignored statusBar error update after materialize teardown.",
                        exc_info=True,
                    )

        return manager.submit(
            f"Sync Annotations ({direction}: {src.name})",
            _worker,
            category="storage",
            output_path=resolved_out,
            on_result=_on_result,
            on_error=_on_error,
        )

    def _setup_annotation_storage_tools_action(self) -> None:
        action = functools.partial(newAction, self)
        self.annotation_storage_tools_action = action(
            self.tr("Sync && Merge &Annotations..."),
            self._open_annotation_storage_tools_dialog,
            None,
            "open",
            self.tr(
                "Losslessly sync NDJSON <-> per-frame .json annotations or merge two annotation runs."
            ),
            enabled=True,
        )
        file_menu = getattr(self.menus, "file", None)
        if file_menu is not None:
            file_menu.addAction(self.annotation_storage_tools_action)

    def _open_annotation_storage_tools_dialog(self, *, initial_tab: int = 0) -> None:
        from annolid.gui.widgets.annotation_storage_tools_dialog import (
            AnnotationStorageToolsDialog,
        )

        existing = getattr(self, "_annotation_storage_tools_dialog", None)
        if existing is not None:
            try:
                existing.tabs.setCurrentIndex(max(0, min(1, int(initial_tab))))
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                self._annotation_storage_tools_dialog = None

        initial = (
            getattr(self, "video_results_folder", None)
            or getattr(self, "lastOpenDir", None)
            or None
        )
        manager = self.ensure_background_task_manager()
        parent_widget = self if isinstance(self, QtWidgets.QWidget) else None
        dlg = AnnotationStorageToolsDialog(
            initial_path=initial,
            initial_tab=initial_tab,
            task_manager=manager,
            parent=parent_widget,
        )
        dlg.setModal(False)

        def _clear_ref(_result: int = 0, target=dlg) -> None:
            if getattr(self, "_annotation_storage_tools_dialog", None) is target:
                self._annotation_storage_tools_dialog = None

        dlg.finished.connect(_clear_ref)
        self._annotation_storage_tools_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _open_label_collection_dialog(self) -> None:
        from annolid.gui.widgets.label_collection_dialog import LabelCollectionDialog

        dlg = LabelCollectionDialog(settings=self.settings, parent=self)
        if hasattr(dlg, "file_open_requested"):
            open_handler = getattr(self, "_open_audited_file", None) or getattr(
                self, "loadFile", None
            )
            if callable(open_handler):
                dlg.file_open_requested.connect(open_handler)
        dlg.exec_()

    def _open_log_manager_dialog(self) -> None:
        from annolid.gui.widgets.log_manager_dialog import LogManagerDialog

        dlg = LogManagerDialog(parent=self)
        dlg.exec_()

    def open_runtime_manager_dialog(self) -> None:
        from annolid.gui.widgets.runtime_manager_dialog import RuntimeManagerDialog

        dlg = RuntimeManagerDialog(parent=self)
        dlg.exec_()

    def _set_active_view(self, mode: str = "canvas") -> None:
        logger.debug("Switching active view to: %s", mode)
        # Toggle main toolbar visibility.
        if hasattr(self, "tools"):
            self.tools.setVisible(mode == "canvas")

        if mode != "threejs":
            existing_threejs = getattr(self, "threejs_manager", None)
            if existing_threejs is not None:
                threejs_viewer = existing_threejs.viewer_widget()
                set_active = getattr(threejs_viewer, "set_viewer_active", None)
                if callable(set_active):
                    try:
                        set_active(False)
                    except (RuntimeError, TypeError, AttributeError):
                        logger.debug(
                            "Failed pausing Three.js viewer when switching to %s",
                            mode,
                            exc_info=True,
                        )

        if mode == "canvas":
            self.set_unrelated_docks_visible(True)
            self._viewer_stack.setCurrentIndex(0)
            return

        frame_loader = getattr(self, "frame_loader", None)
        trim_cache = getattr(frame_loader, "trim_cache", None)
        if callable(trim_cache):
            try:
                trim_cache(keep_entries=1)
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed to trim frame loader cache while switching view to %s",
                    mode,
                    exc_info=True,
                )

        stack = getattr(self, "_viewer_stack", None)
        if stack is None:
            logger.warning("Cannot switch view to %s: _viewer_stack is missing.", mode)
            return

        if mode == "pdf":
            pdf_manager = getattr(self, "pdf_manager", None)
            if pdf_manager is None and hasattr(self, "ensure_pdf_manager"):
                try:
                    pdf_manager = self.ensure_pdf_manager()
                except Exception:
                    pdf_manager = None
            if pdf_manager is not None:
                self.set_unrelated_docks_visible(False)
                viewer = pdf_manager.pdf_widget()
                if viewer is not None:
                    idx = stack.indexOf(viewer)
                    if idx != -1:
                        stack.setCurrentIndex(idx)
                        return
                    logger.warning("PDF viewer widget not found in stack.")
            else:
                logger.warning("pdf_manager is missing, cannot switch to PDF view.")

        if mode == "web":
            web_manager = getattr(self, "web_manager", None)
            if web_manager is None and hasattr(self, "ensure_web_manager"):
                try:
                    web_manager = self.ensure_web_manager()
                except Exception:
                    web_manager = None
            if web_manager is not None:
                self.set_unrelated_docks_visible(False)
                viewer = web_manager.viewer_widget()
                if viewer is not None:
                    idx = stack.indexOf(viewer)
                    if idx != -1:
                        stack.setCurrentIndex(idx)
                        return
                    logger.warning("Web viewer widget not found in stack.")

        if mode == "threejs":
            threejs_manager = getattr(self, "threejs_manager", None)
            if threejs_manager is None and hasattr(self, "ensure_threejs_manager"):
                try:
                    threejs_manager = self.ensure_threejs_manager()
                except Exception:
                    threejs_manager = None
            if threejs_manager is not None:
                self.set_unrelated_docks_visible(False)
                viewer = threejs_manager.viewer_widget()
                if viewer is not None:
                    idx = stack.indexOf(viewer)
                    if idx != -1:
                        stack.setCurrentIndex(idx)
                        set_active = getattr(viewer, "set_viewer_active", None)
                        if callable(set_active):
                            try:
                                set_active(True)
                            except (RuntimeError, TypeError, AttributeError):
                                logger.debug(
                                    "Failed resuming Three.js viewer on activation",
                                    exc_info=True,
                                )
                        return
                    logger.warning("ThreeJS viewer widget not found in stack.")

        logger.warning(
            "Fallback: Switching to default canvas view (mode was: %s)", mode
        )
        stack.setCurrentIndex(0)

    def show_pdf_in_viewer(self, pdf_path: str) -> None:
        manager = getattr(self, "pdf_manager", None)
        if manager is None and hasattr(self, "ensure_pdf_manager"):
            try:
                manager = self.ensure_pdf_manager()
            except Exception:
                manager = None
        if manager is not None:
            manager.show_pdf_in_viewer(pdf_path)

    def show_web_in_viewer(self, url: str) -> bool:
        manager = getattr(self, "web_manager", None)
        viewer = manager.viewer_widget() if manager is not None else None
        if (
            manager is None
            or viewer is None
            or not getattr(viewer, "webengine_available", False)
        ) and hasattr(self, "ensure_web_manager"):
            try:
                manager = self.ensure_web_manager()
            except (
                ImportError,
                RuntimeError,
                OSError,
                AttributeError,
                TypeError,
                ValueError,
            ):
                logger.debug(
                    "Failed to initialize web manager for URL viewer",
                    exc_info=True,
                )
        if manager is not None:
            return bool(manager.show_url_in_viewer(url))
        return False

    @QtCore.Slot(str)
    def _apply_pdf_selection_to_caption(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if self.caption_widget is None:
            self.openCaption()
        if self.caption_widget is not None:
            try:
                self.caption_widget.set_caption(cleaned, mark_dirty=True)
            except TypeError:
                self.caption_widget.set_caption(cleaned)
                if hasattr(self, "canvas") and hasattr(self.canvas, "setCaption"):
                    self.canvas.setCaption(cleaned)
                if hasattr(self, "setDirty"):
                    self.setDirty()

    def _save_canvas_screenshot(self):
        self.canvas_screenshot_widget.save_canvas_screenshot(filename=self.filename)

    def downsample_videos(self):
        from annolid.gui.widgets.downsample_videos_dialog import VideoRescaleWidget

        video_downsample_widget = VideoRescaleWidget(
            initial_video_path=getattr(self, "video_file", None),
            parent=self,
        )
        video_downsample_widget.exec_()

    def open_zone_manager(self):
        dock = getattr(self, "zone_dock", None)
        if dock is None:
            return
        refresh = getattr(dock, "refresh_from_current_canvas", None)
        if callable(refresh):
            refresh()
        dock.show()
        dock.raise_()
        dock.activateWindow()

    def run_optical_flow_tool(self):
        if getattr(self, "optical_flow_manager", None) is not None:
            return self.optical_flow_manager.run_tool()

    def stop_optical_flow_tool(self):
        manager = getattr(self, "optical_flow_manager", None)
        if manager is None:
            return
        if (
            callable(getattr(manager, "is_live_running", None))
            and manager.is_live_running()
        ):
            manager.stop_tool()
            try:
                self.statusBar().showMessage(self.tr("Optical flow stopped."), 2500)
            except (AttributeError, RuntimeError):
                pass
        else:
            try:
                self.statusBar().showMessage(
                    self.tr("No optical flow job is currently running."), 2000
                )
            except (AttributeError, RuntimeError):
                pass

    def configure_optical_flow_settings(self):
        if getattr(self, "optical_flow_manager", None) is not None:
            self.optical_flow_manager.configure_tool()

    def toggleOpticalFlowOverlayVisible(self, checked=None):
        manager = getattr(self, "optical_flow_manager", None)
        if manager is None:
            return
        target = (
            (not manager.is_overlay_visible()) if checked is None else bool(checked)
        )
        manager.set_overlay_visible(target)

    def trigger_gap_analysis(self):
        default_dir = str(getattr(self, "video_file", "") or "").strip() or str(
            getattr(self, "lastOpenDir", "") or ""
        )
        video_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Select Video or Tracking CSV to Analyze"),
            default_dir,
            self.tr(
                "Videos & Tracking CSVs (*.mp4 *.avi *.mov *.mkv *.csv);;All Files (*)"
            ),
        )

        if not video_path:
            return

        video_file = Path(video_path)
        if not video_file.is_file():
            QtWidgets.QMessageBox.warning(
                self,
                "File Not Found",
                f"The selected file does not exist:\n{video_path}",
            )
            return

        has_csv = video_file.suffix.lower() == ".csv" or any(
            video_file.with_name(f"{video_file.stem}{suf}").is_file()
            for suf in ("_tracking.csv", "_tracked.csv")
        )
        json_dir = video_file.with_suffix("")
        if not has_csv and not json_dir.is_dir():
            QtWidgets.QMessageBox.warning(
                self,
                "Results Not Found",
                f"Could not find tracking CSV or results directory:\n{json_dir}\n\n"
                "Please ensure tracking has been run for this video.",
            )
            return

        try:
            self.statusBar().showMessage(
                self.tr(f"Analyzing {video_file.name}, please wait...")
            )
            set_widget_busy_cursor(self, True)

            from annolid.postprocessing.tracking_reports import (
                find_tracking_gaps,
                generate_reports,
            )

            gaps = find_tracking_gaps(str(video_file))
            md_filepath = generate_reports(gaps, str(video_file))
            report_path = str(md_filepath)
            self.statusBar().showMessage(self.tr("Gap analysis complete."), 5000)

            reply = QtWidgets.QMessageBox.information(
                self,
                "Analysis Complete",
                f"A tracking gap report has been saved to:\n{report_path}\n\nWould you like to open it now?",
                QtWidgets.QMessageBox.Open | QtWidgets.QMessageBox.Close,
                QtWidgets.QMessageBox.Open,
            )
            if reply == QtWidgets.QMessageBox.Open:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(report_path))

        except Exception as e:
            logger.error(f"An error occurred during gap analysis: {e}", exc_info=True)
            QtWidgets.QMessageBox.critical(
                self, "Analysis Error", f"An unexpected error occurred:\n\n{e}"
            )
            self.statusBar().showMessage(self.tr("Gap analysis failed."), 5000)
        finally:
            set_widget_busy_cursor(self, False)

    def _handle_dashboard_video_frame_jump(
        self, stats_or_video_ref: str, frame_index: int
    ) -> None:
        jump_fn = getattr(self, "_jump_to_frame_from_log", None)
        if callable(jump_fn):
            jump_fn(max(0, int(frame_index)))

    def open_tracking_stats_dashboard(self) -> None:
        """Open cross-video tracking stats analysis/visualization dashboard."""
        try:
            from annolid.gui.widgets.tracking_stats_dashboard_dialog import (
                TrackingStatsDashboardDialog,
            )

            dialog = getattr(self, "_tracking_stats_dashboard_dialog", None)
            if dialog is None:
                initial_root = None
                if getattr(self, "video_results_folder", None):
                    initial_root = Path(self.video_results_folder).resolve()
                elif getattr(self, "annotation_dir", None):
                    initial_root = Path(self.annotation_dir).resolve()
                elif getattr(self, "lastOpenDir", None):
                    initial_root = Path(str(self.lastOpenDir)).resolve()
                else:
                    initial_root = Path.cwd()
                dialog = TrackingStatsDashboardDialog(
                    initial_root_dir=initial_root,
                    parent=self,
                )
                dialog.jumpToVideoFrameRequested.connect(
                    self._handle_dashboard_video_frame_jump
                )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_tracking_stats_dashboard_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_tracking_stats_dashboard_dialog", None)
                )
                self._tracking_stats_dashboard_dialog = dialog

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open tracking stats dashboard: %s", exc)

    def open_analysis_studio(self, *, initial_tab: str = "report") -> None:
        """Open the unified non-modal Analysis, Statistics & Reporting Studio."""
        try:
            from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog

            dialog = getattr(self, "_analysis_studio_dialog", None)
            if dialog is None:
                dialog = AnalysisStudioDialog(
                    owner_window=self,
                    initial_tab=initial_tab,
                    parent=self,
                )
                jump_fn = getattr(self, "_jump_to_frame_from_log", None)
                if callable(jump_fn):
                    dialog.jumpToFrameRequested.connect(jump_fn)
                queue_fn = getattr(self, "_queue_frames_for_labeling", None)
                if callable(queue_fn) and hasattr(dialog, "queueFramesRequested"):
                    dialog.queueFramesRequested.connect(
                        lambda indices, vpath, reasons: queue_fn(
                            indices,
                            video_path=vpath,
                            task="tracking",
                            algo="track_qc",
                            feature_backend="track_qc",
                            reasons_by_frame=reasons,
                            role="track_qc_review",
                        )
                    )
                if hasattr(dialog, "openIdentityGovernorRequested"):
                    dialog.openIdentityGovernorRequested.connect(
                        lambda folder: self.open_identity_governor_dialog(
                            annotation_dir=folder or None
                        )
                    )
                dialog.finished.connect(
                    lambda *_: setattr(self, "_analysis_studio_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(self, "_analysis_studio_dialog", None)
                )
                self._analysis_studio_dialog = dialog
            else:
                dialog.studio.apply_owner_context()
                dialog.studio.select_tab(initial_tab)

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            logger.debug("Could not open Analysis & Reporting Studio: %s", exc)

    def open_spatial_calibration_dialog(self) -> None:
        """Open interactive 2-point ruler & 4-corner planar homography calibration dialog."""
        try:
            from annolid.gui.widgets.spatial_calibration_dialog import (
                SpatialCalibrationDialog,
            )

            cur_img = getattr(self, "image", None)
            qimg = (
                cur_img
                if isinstance(cur_img, QtGui.QImage) and not cur_img.isNull()
                else None
            )
            src_hint = getattr(self, "video_file", None) or getattr(
                self, "filename", None
            )
            dlg = SpatialCalibrationDialog(
                image=qimg,
                source_path=src_hint,
                parent=self,
            )
            if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.calibration is not None:
                self._last_spatial_calibration = dlg.calibration
                if dlg.saved_path is not None:
                    self._last_spatial_calibration_path = str(dlg.saved_path)
                studio_dlg = getattr(self, "_analysis_studio_dialog", None)
                if studio_dlg is not None and hasattr(studio_dlg, "studio"):
                    studio_dlg.studio.px_per_cm_spin.setValue(
                        float(dlg.calibration.px_per_cm_nominal)
                    )
                    if dlg.saved_path is not None:
                        studio_dlg.studio.calibration_edit.setText(str(dlg.saved_path))
                if hasattr(self, "status"):
                    self.status(
                        f"Spatial calibration ready: {dlg.calibration.summary_label()}"
                    )
        except Exception as exc:
            logger.debug("Could not open Spatial Calibration dialog: %s", exc)

    def open_blinding_dialog(self) -> None:
        """Open the Zero-Copy Blinded Scoring Manager dialog."""
        try:
            from annolid.gui.widgets.blinding_dialog import BlindingManagerDialog

            dlg = BlindingManagerDialog(parent=self)

            def _open_blinded(media_path: str, alias: str) -> None:
                self._active_blind_alias = alias
                loader = getattr(self, "loadVideo", None) or getattr(
                    self, "openVideoFile", None
                )
                if callable(loader):
                    loader(media_path)
                self.setWindowTitle(f"Annolid — [BLINDED] {alias}")
                self._mask_file_dock_for_blinding(alias)
                if hasattr(self, "status"):
                    self.status(f"Blinded scoring active: {alias} (filename masked)")

            dlg.openBlindedVideoRequested.connect(_open_blinded)
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Blinded Scoring Manager dialog: %s", exc)

    def _mask_file_dock_for_blinding(self, alias: str) -> int:
        """Mask visible filenames and tooltips in ``fileListWidget`` while blinded scoring is active."""
        flw = getattr(self, "fileListWidget", None)
        if flw is None or not hasattr(flw, "count"):
            return 0
        masked = 0
        for i in range(int(flw.count())):
            item = flw.item(i)
            if item is None:
                continue
            orig_text = item.data(QtCore.Qt.UserRole + 31)
            if orig_text is None:
                item.setData(QtCore.Qt.UserRole + 31, item.text())
            masked_text = f"[BLINDED] {alias} — item {i + 1:04d}"
            item.setText(masked_text)
            item.setToolTip(f"Blinded session: {alias}")
            masked += 1
        return masked

    def open_bidirectional_verify_dialog(self) -> None:
        """Open the Bidirectional VOS Disagreement Verification & Swap Triage dialog."""
        try:
            from annolid.gui.widgets.bidirectional_verify_dialog import (
                BidirectionalVerifyDialog,
            )

            dlg = BidirectionalVerifyDialog(parent=self)
            jump_fn = getattr(self, "_jump_to_frame_from_log", None)
            if callable(jump_fn):
                dlg.jumpToFrameRequested.connect(jump_fn)
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Bidirectional Verification dialog: %s", exc)

    def open_active_motif_dialog(self) -> None:
        """Open the Active Behavior Classifier & Unsupervised Motif Explorer dialog."""
        try:
            from annolid.gui.widgets.active_motif_dialog import (
                ActiveBehaviorMotifDialog,
            )

            vpath = getattr(self, "video_file", None)
            trk_csv = None
            if vpath:
                vp = Path(str(vpath))
                for suf in ("_tracking.csv", "_tracked.csv"):
                    cand = vp.parent / f"{vp.stem}{suf}"
                    if cand.is_file():
                        trk_csv = str(cand)
                        break
            dlg = ActiveBehaviorMotifDialog(
                tracking_csv=trk_csv,
                video_path=vpath,
                fps=float(getattr(self, "fps", 30.0) or 30.0),
                parent=self,
            )
            jump_fn = getattr(self, "_jump_to_frame_from_log", None)
            if callable(jump_fn):
                dlg.jumpToFrameRequested.connect(jump_fn)
                dlg.replayBoutRequested.connect(self._replay_frame_range)
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Active Motif Explorer dialog: %s", exc)

    def _replay_frame_range(self, start_frame: int, end_frame: int) -> None:
        """Step through ``[start_frame, end_frame]`` on the canvas via a widget-owned QTimer."""
        jump_fn = getattr(self, "_jump_to_frame_from_log", None)
        if not callable(jump_fn):
            return
        start_f = int(min(start_frame, end_frame))
        end_f = int(max(start_frame, end_frame))
        old_timer = getattr(self, "_bout_replay_timer", None)
        if old_timer is not None:
            try:
                old_timer.stop()
                old_timer.deleteLater()
            except RuntimeError:
                pass
            self._bout_replay_timer = None
        jump_fn(start_f)
        if end_f <= start_f:
            return
        fps_val = float(getattr(self, "fps", 30.0) or 30.0)
        interval_ms = max(15, int(round(1000.0 / max(1.0, fps_val))))
        state = {"cur": start_f}
        timer = QtCore.QTimer(self if isinstance(self, QtCore.QObject) else None)
        timer.setInterval(interval_ms)

        def _tick() -> None:
            state["cur"] += 1
            if state["cur"] > end_f or bool(getattr(self, "_cleanup_done", False)):
                timer.stop()
                timer.deleteLater()
                if getattr(self, "_bout_replay_timer", None) is timer:
                    self._bout_replay_timer = None
                return
            jump_fn(state["cur"])

        timer.timeout.connect(_tick)
        self._bout_replay_timer = timer
        timer.start()

    def open_video_timing_dialog(self) -> None:
        """Open the non-blocking Video Timing Integrity Guard & CFR conversion dialog."""
        try:
            from annolid.gui.widgets.video_timing_dialog import (
                VideoTimingGuardDialog,
            )

            dlg = VideoTimingGuardDialog(
                video_path=getattr(self, "video_file", None),
                parent=self,
            )
            dlg.timestampsCsvSelected.connect(
                lambda path: setattr(self, "_active_timestamps_csv", path)
            )
            dlg.exec()
        except Exception as exc:
            logger.debug("Could not open Video Timing Guard dialog: %s", exc)

    def show_vfr_timing_banner(self, report) -> QtWidgets.QFrame:
        """Show a non-blocking dismissible VFR/dropped-frame warning banner with 1-click CFR action."""
        status_bar_fn = getattr(self, "statusBar", None)
        status_bar = status_bar_fn() if callable(status_bar_fn) else None

        existing = getattr(self, "_vfr_timing_banner", None)
        if existing is not None:
            try:
                if status_bar is not None:
                    status_bar.removeWidget(existing)
                existing.deleteLater()
            except RuntimeError:
                pass
        banner = QtWidgets.QFrame(self if isinstance(self, QtWidgets.QWidget) else None)
        banner.setFrameShape(QtWidgets.QFrame.StyledPanel)
        banner.setStyleSheet(
            "QFrame { background-color: #fef3c7; border: 1px solid #f59e0b; border-radius: 4px; }"
        )
        lay = QtWidgets.QHBoxLayout(banner)
        lay.setContentsMargins(8, 4, 8, 4)
        gaps = len(getattr(report, "dropped_frame_gaps", ()) or ())
        eff = getattr(report, "effective_fps", None)
        msg = QtWidgets.QLabel(
            f"Video Timing Warning: VFR={bool(getattr(report, 'is_vfr', False))}, "
            f"dropped gaps={gaps}, effective FPS={eff or 'n/a'}. "
            "Kinematics & sync may drift without CFR conversion or hardware timestamps.",
            banner,
        )
        msg.setStyleSheet("color: #92400e; font-weight: 600;")
        msg.setWordWrap(True)
        lay.addWidget(msg, 1)

        fix_btn = QtWidgets.QPushButton("Convert to CFR / Attach Timestamps…", banner)
        fix_btn.clicked.connect(self.open_video_timing_dialog)
        lay.addWidget(fix_btn)

        def _dismiss() -> None:
            if status_bar is not None:
                try:
                    status_bar.removeWidget(banner)
                except RuntimeError:
                    pass
            banner.hide()

        dismiss_btn = QtWidgets.QPushButton("Dismiss", banner)
        dismiss_btn.clicked.connect(_dismiss)
        lay.addWidget(dismiss_btn)

        self._vfr_timing_banner = banner
        if status_bar is not None:
            try:
                status_bar.addWidget(banner, 1)
                banner.show()
                status_bar.showMessage(msg.text(), 10000)
            except RuntimeError:
                pass
        return banner

    def audit_opened_video_timing_async(self, video_path: str | Path) -> None:
        """Probe video timing off the UI thread and surface a non-blocking VFR banner if needed."""
        import os
        import threading
        import weakref

        if os.environ.get("ANNOLID_DISABLE_AUTO_TIMING_CHECK", "") == "1":
            return
        vpath = Path(str(video_path)).expanduser()
        if not vpath.is_file() or vpath.suffix.lower() not in {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".webm",
            ".m4v",
        }:
            return

        seq = int(getattr(self, "_vfr_timing_probe_seq", 0)) + 1
        self._vfr_timing_probe_seq = seq
        weak_self = weakref.ref(self)

        def _probe() -> None:
            try:
                from annolid.core.media.timing import inspect_video_timing

                rep = inspect_video_timing(vpath, max_packets=300)
            except Exception:
                return
            if not (rep.is_vfr or len(rep.dropped_frame_gaps) > 0):
                return

            win_now = weak_self()
            if win_now is None or bool(getattr(win_now, "_cleanup_done", False)):
                return
            if int(getattr(win_now, "_vfr_timing_probe_seq", 0)) != seq:
                return

            def _notify() -> None:
                win = weak_self()
                if win is None or bool(getattr(win, "_cleanup_done", False)):
                    return
                if int(getattr(win, "_vfr_timing_probe_seq", 0)) != seq:
                    return
                try:
                    win.show_vfr_timing_banner(rep)
                except RuntimeError:
                    pass

            try:
                if isinstance(win_now, QtCore.QObject):
                    QtCore.QTimer.singleShot(0, win_now, _notify)
                else:
                    QtCore.QTimer.singleShot(0, _notify)
            except RuntimeError:
                pass

        t = threading.Thread(
            target=_probe, name="annolid-vfr-timing-probe", daemon=True
        )
        t.start()

    def open_pose_workbench(self, *, initial_tab: str = "eval") -> None:
        """Open the non-modal Pose Estimation Workbench (Eval, Filter, Outliers, Kinematics, Video/Swap)."""
        _studio_dialogs_controller_for(self).open_pose_workbench(
            initial_tab=initial_tab
        )

    def open_fastpose_studio(
        self,
        *,
        initial_tab: str = "train",
        initial_data_source: str | None = None,
        initial_weights: str | None = None,
    ) -> None:
        """Open the non-modal FastPose Studio (Train, Infer, Export/Process, Benchmark & Reports)."""
        _studio_dialogs_controller_for(self).open_fastpose_studio(
            initial_tab=initial_tab,
            initial_data_source=initial_data_source,
            initial_weights=initial_weights,
        )

    def open_vlm_keypoint_draft_studio(self, *, initial_tab: str = "define") -> None:
        """Open the non-modal VLM Keypoint Draft Studio (Zero-Shot Pose Prelabeling & Selective Review)."""
        _studio_dialogs_controller_for(self).open_vlm_keypoint_draft_studio(
            initial_tab=initial_tab
        )

    def open_keypoint_moseq_studio(self, *, initial_tab: str = "setup") -> None:
        """Open the non-modal Keypoint-MoSeq Studio (PCA, Kappa Scan, Student-t SLDS, Syllables & Stats)."""
        _studio_dialogs_controller_for(self).open_keypoint_moseq_studio(
            initial_tab=initial_tab
        )

    def open_model_zoo(self) -> None:
        """Open the non-modal Pretrained Model Zoo browser (~/.annolid/models)."""
        _studio_dialogs_controller_for(self).open_model_zoo()

    def open_voice_studio(self, *, initial_tab: str = "voice") -> None:
        """Open the non-modal Voice & Narration Studio (TTS, Profiles, Audio Export, Batch SRT)."""
        _studio_dialogs_controller_for(self).open_voice_studio(initial_tab=initial_tab)

    def open_explainer_video_studio(
        self,
        *,
        initial_tab: str = "storyboard",
        initial_preset: str = "softmax_3b1b",
    ) -> None:
        """Open the non-modal 3Blue1Brown / Andrew Ng Explainer Video Studio."""
        _studio_dialogs_controller_for(self).open_explainer_video_studio(
            initial_tab=initial_tab,
            initial_preset=initial_preset,
        )

    def open_ocr_studio(self, *, initial_tab: str = "frame") -> None:
        """Open the non-modal OCR Studio powered by ``llamaindex/OCRia-nano-1``."""
        _studio_dialogs_controller_for(self).open_ocr_studio(initial_tab=initial_tab)

    def _add_real_time_stamps(self):
        _studio_dialogs_controller_for(self).add_real_time_stamps()

    def convert_sleap_h5_to_labelme(self):
        from annolid.gui.widgets.convert_sleap_dialog import ConvertSleapDialog

        convert_sleap_h5_widget = ConvertSleapDialog(parent=self)
        convert_sleap_h5_widget.exec_()

    def convert_deeplabcut_csv_to_labelme(self):
        from annolid.gui.widgets.convert_deeplabcut_dialog import ConvertDLCDialog

        convert_deeplabcut_widget = ConvertDLCDialog(parent=self)
        convert_deeplabcut_widget.exec_()

    def convert_labelme2yolo_format(self):
        from annolid.gui.widgets import convert_labelme2yolo

        convert_labelme2yolo_widget = convert_labelme2yolo.YOLOConverterWidget(
            parent=self
        )
        convert_labelme2yolo_widget.exec_()

    def batch_rename_shape_labels(self) -> None:
        from annolid.gui.widgets.batch_relabel_dialog import BatchRelabelDialog

        start_dir = (
            getattr(self, "annotation_dir", None)
            or getattr(self, "lastOpenDir", None)
            or str(Path.cwd())
        )
        manager = self.ensure_background_task_manager()
        dlg = BatchRelabelDialog(
            initial_root=start_dir, task_manager=manager, parent=self
        )
        dlg.exec_()

        # If dashboard is open, refresh to reflect bulk relabel updates.
        try:
            dialog = getattr(self, "_labeling_progress_dashboard_dialog", None)
            dashboard = getattr(dialog, "dashboard", None)
            if dashboard is not None:
                dashboard.refresh_stats()
        except Exception:
            logger.debug(
                "Failed to refresh dashboard after batch relabel.", exc_info=True
            )

    def open_identity_governor_dialog(
        self, *, annotation_dir: str | Path | None = None
    ) -> None:
        _studio_dialogs_controller_for(self).open_identity_governor_dialog(
            annotation_dir=annotation_dir
        )

    def _on_identity_governor_jump_to_frame(self, frame_number: int) -> None:
        _studio_dialogs_controller_for(self).on_identity_governor_jump_to_frame(
            frame_number
        )

    def _on_identity_governor_repair_applied(self, result: object) -> None:
        _studio_dialogs_controller_for(self).on_identity_governor_repair_applied(result)

    def open_pose_schema_dialog(self):
        _studio_dialogs_controller_for(self).open_pose_schema_dialog()

    def _persist_pose_schema_to_project_schema(
        self, schema: PoseSchema, schema_path: str
    ) -> None:
        _studio_dialogs_controller_for(self).persist_pose_schema_to_project_schema(
            schema, schema_path
        )

    def extract_and_save_shape_keypoints(self):
        from annolid.gui.widgets.extract_keypoints_dialog import (
            ExtractShapeKeyPointsDialog,
        )

        start_dir = (
            getattr(self, "video_results_folder", None)
            or getattr(self, "annotation_dir", None)
            or getattr(self, "lastOpenDir", None)
        )
        extract_shape_keypoints_dialog = ExtractShapeKeyPointsDialog(
            parent=self, start_dir=start_dir
        )
        extract_shape_keypoints_dialog.exec_()

    def place_preference_analyze(self):
        from annolid.gui.widgets.place_preference_dialog import TrackingAnalyzerDialog

        existing_dialog = getattr(self, "_zone_analysis_dialog", None)
        if isinstance(existing_dialog, TrackingAnalyzerDialog):
            existing_dialog.apply_session_context()
            existing_dialog.show()
            existing_dialog.raise_()
            existing_dialog.activateWindow()
            return

        place_preference_analyze_widget = TrackingAnalyzerDialog(
            parent=self,
            video_path=str(getattr(self, "video_file", "") or "").strip() or None,
            zone_path=str(getattr(self, "zone_path", "") or "").strip() or None,
            zone_policy_path=str(getattr(self, "zone_policy_path", "") or "").strip()
            or None,
            fps=getattr(self, "fps", None),
        )
        place_preference_analyze_widget.setModal(False)
        place_preference_analyze_widget.setWindowModality(QtCore.Qt.NonModal)
        place_preference_analyze_widget.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        self._zone_analysis_dialog = place_preference_analyze_widget
        place_preference_analyze_widget.destroyed.connect(
            lambda *_: setattr(self, "_zone_analysis_dialog", None)
        )
        place_preference_analyze_widget.show()
        place_preference_analyze_widget.raise_()
        place_preference_analyze_widget.activateWindow()

    def place_preference_analyze_auto(self):
        from annolid.gui.widgets.place_preference_dialog import TrackingAnalyzerDialog

        if self.video_file is not None:
            analyzer_dialog = TrackingAnalyzerDialog()
            analyzer_dialog.run_analysis_without_gui(
                self.video_file, self.zone_path, self.fps
            )

    def convert_labelme_json_to_csv(self):
        from annolid.gui.widgets.convert_labelme2csv_dialog import (
            LabelmeJsonToCsvDialog,
        )

        convert_labelme_json_to_csv_widget = LabelmeJsonToCsvDialog()
        convert_labelme_json_to_csv_widget.exec_()

    def about_annolid_and_system_info(self):
        from annolid.gui.widgets.about_dialog import SystemInfoDialog

        about_annolid_dialog = SystemInfoDialog()
        about_annolid_dialog.exec_()

    def tutorial(self):
        url = "https://github.com/healthonrails/annolid/tree/main/docs/tutorials"
        webbrowser.open(url)
