from __future__ import annotations

from collections import deque
import os
import os.path as osp
from pathlib import Path
import threading
import weakref

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from annolid.gui.label_file import LabelFile
from annolid.gui.window_base import AnnolidToolBar, utils
from annolid.utils.logger import logger


_SCAN_CALLBACK_EVENT_TYPE = QtCore.QEvent.Type(QtCore.QEvent.registerEventType())


class _ScanGuiDispatcher(QtCore.QObject):
    """GUI-thread QObject draining worker scan callbacks on the owner's thread."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._lock = threading.Lock()
        self._callbacks: deque = deque()

    def post(self, callback) -> None:
        with self._lock:
            self._callbacks.append(callback)
        QtCore.QCoreApplication.postEvent(
            self, QtCore.QEvent(_SCAN_CALLBACK_EVENT_TYPE)
        )

    def clear(self) -> None:
        with self._lock:
            self._callbacks.clear()

    def customEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        if event.type() != _SCAN_CALLBACK_EVENT_TYPE:
            return
        with self._lock:
            callback = self._callbacks.popleft() if self._callbacks else None
        if callback is not None:
            callback()


class _ImportDirScanWorker(QtCore.QObject):
    batchReady = QtCore.Signal(int, object)
    finished = QtCore.Signal(int)
    failed = QtCore.Signal(int, str)

    def __init__(
        self,
        *,
        token: int,
        dirpath: str,
        extensions: tuple[str, ...],
        pattern: str = "",
        batch_size: int = 300,
    ) -> None:
        super().__init__()
        self._token = int(token)
        self._dirpath = str(dirpath)
        self._extensions = tuple(extensions)
        self._pattern = str(pattern or "")
        self._batch_size = max(50, int(batch_size))
        self._stopped = False

    @QtCore.Slot()
    def stop(self) -> None:
        self._stopped = True

    @QtCore.Slot()
    def run(self) -> None:
        try:
            batch: list[str] = []
            for root, _dirs, files in os.walk(self._dirpath):
                if self._stopped:
                    break
                for file in files:
                    if self._stopped:
                        break
                    if not file.lower().endswith(self._extensions):
                        continue
                    filename = osp.join(root, file)
                    if self._pattern and self._pattern not in filename:
                        continue
                    batch.append(filename)
                    if len(batch) >= self._batch_size:
                        self.batchReady.emit(self._token, list(batch))
                        batch = []
            if batch and not self._stopped:
                self.batchReady.emit(self._token, list(batch))
            self.finished.emit(self._token)
        except Exception as exc:
            self.failed.emit(self._token, str(exc))
        finally:
            app = QtCore.QCoreApplication.instance()
            if app is not None and self.thread() != app.thread():
                try:
                    self.moveToThread(app.thread())
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed moving directory scan worker back to app thread: %s",
                        exc,
                    )


class FileBrowserMixin:
    """Toolbar creation and directory/image list workflows."""

    def toolbar(self, title, actions=None):
        toolbar = AnnolidToolBar(title)
        toolbar.setObjectName("%sToolBar" % title)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setIconSize(QtCore.QSize(32, 32))
        toolbar.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        if actions:
            utils.addActions(toolbar, actions)
        self.addToolBar(Qt.TopToolBarArea, toolbar)
        return toolbar

    def scanAllImages(self, folderPath):
        extensions = [
            ".%s" % fmt.data().decode().lower()
            for fmt in QtGui.QImageReader.supportedImageFormats()
        ]

        extensions.append(".json")
        self.only_json_files = True

        images = []
        for root, dirs, files in os.walk(folderPath):
            for file in files:
                if file.lower().endswith(tuple(extensions)):
                    relativePath = osp.join(root, file)
                    if self.only_json_files and not file.lower().endswith(".json"):
                        self.only_json_files = False
                    images.append(relativePath)
        images.sort(key=lambda x: x.lower())
        return images

    def _addItem(self, filename, label_file, *, apply_updates=True):
        known_paths = getattr(self, "_known_file_paths", None)
        if known_paths is None:
            known_paths = set()
            self._known_file_paths = known_paths
        if filename in known_paths:
            return

        item = QtWidgets.QListWidgetItem(filename)
        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
        has_label = False
        if QtCore.QFile.exists(label_file):
            if LabelFile.is_label_file(label_file):
                has_label = True
        elif self._annotation_store_has_frame(label_file):
            has_label = True

        item.setCheckState(Qt.Checked)
        item.setData(Qt.UserRole, bool(has_label))
        if not has_label:
            item.setForeground(QtGui.QBrush(QtGui.QColor(160, 160, 160)))
        self.fileListWidget.addItem(item)
        known_paths.add(filename)
        if apply_updates:
            try:
                apply_item_filter = getattr(
                    self,
                    "_apply_search_visibility_to_item",
                    None,
                )
                if callable(apply_item_filter):
                    apply_item_filter(item)
                else:
                    self._apply_file_search_filter()
            except Exception as exc:
                logger.debug(
                    "Failed applying file search visibility to new item: %s", exc
                )
            try:
                if hasattr(self, "_apply_file_dock_sort") and bool(
                    getattr(self, "_file_dock_sort_enabled", False)
                ):
                    self._apply_file_dock_sort()
            except Exception as exc:
                logger.debug("Failed sorting file dock after adding item: %s", exc)

    @staticmethod
    def _resolve_pending_restore_candidate(
        pending_path: str, available_paths: list[str]
    ) -> str:
        pending = str(pending_path or "").strip()
        if not pending or not available_paths:
            return ""
        if pending in available_paths:
            return pending

        try:
            pending_obj = Path(pending)
            pending_stem = pending_obj.stem.lower()
            pending_suffix = pending_obj.suffix.lower()
        except Exception:
            return ""

        stem_matches = [
            p for p in available_paths if Path(p).stem.lower() == pending_stem
        ]
        if not stem_matches:
            return ""
        if pending_suffix == ".json":
            for path in stem_matches:
                if Path(path).suffix.lower() != ".json":
                    return path
        else:
            for path in stem_matches:
                if Path(path).suffix.lower() == ".json":
                    return path
        return stem_matches[0]

    def _getLabelFile(self, filename):
        stack_label_resolver = getattr(self, "_large_image_stack_label_path", None)
        if callable(stack_label_resolver):
            try:
                stack_label_file = stack_label_resolver(image_path=filename)
            except TypeError:
                stack_label_file = stack_label_resolver()
            except Exception:
                stack_label_file = None
            if stack_label_file:
                return stack_label_file
        label_file = osp.splitext(filename)[0] + ".json"
        if self.output_dir:
            label_file_without_path = osp.basename(label_file)
            label_file = osp.join(self.output_dir, label_file_without_path)
        return label_file

    def removeSelectedPoint(self):
        editor = (
            self._active_shape_editor()
            if hasattr(self, "_active_shape_editor")
            else self.canvas
        )
        remove_fn = getattr(editor, "removeSelectedPoint", None)
        removed = bool(remove_fn()) if callable(remove_fn) else False
        if removed:
            store_fn = getattr(editor, "storeShapes", None)
            if callable(store_fn):
                try:
                    store_fn()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed storing shapes after removing selected point: %s", exc
                    )
            moved_signal = getattr(editor, "shapeMoved", None)
            if moved_signal is not None and hasattr(moved_signal, "emit"):
                try:
                    moved_signal.emit()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed emitting shapeMoved after removing selected point: %s",
                        exc,
                    )
            self.setDirty()
        update_fn = getattr(editor, "update", None)
        if callable(update_fn):
            update_fn()
        # Canvas-only fallback: delete point shapes that became empty.
        if (
            editor is self.canvas
            and self.canvas.hShape
            and not self.canvas.hShape.points
        ):
            empty_shape = self.canvas.hShape
            if self.canvas.deleteShape(empty_shape):
                self.remLabels([empty_shape])
                self.setDirty()
                if self.noShapes():
                    for action in self.actions.onShapesPresent:
                        action.setEnabled(False)

    def importDirImages(self, dirpath, pattern=None, load=True):
        self.actions.openNextImg.setEnabled(True)
        self.actions.openPrevImg.setEnabled(True)

        if not self.mayContinue() or not dirpath:
            return

        preserved_pending_select = (
            str(getattr(self, "_dir_scan_pending_select", "") or "") if not load else ""
        )
        self._cancel_import_dir_scan()
        if preserved_pending_select:
            self._dir_scan_pending_select = preserved_pending_select
        self.lastOpenDir = dirpath
        self.annotation_dir = dirpath
        if hasattr(self, "_auto_load_pose_schema_from_dir"):
            try:
                self._auto_load_pose_schema_from_dir(dirpath, overwrite=True)
            except Exception as exc:
                logger.debug(
                    "Failed auto-loading pose schema from %s: %s", dirpath, exc
                )
        if load:
            self.filename = None
        self.imageList = []
        self._known_file_paths = set()
        blocker = QtCore.QSignalBlocker(self.fileListWidget)
        try:
            self.fileListWidget.clear()
            if hasattr(self, "_reset_file_dock_incremental_state"):
                self._reset_file_dock_incremental_state()
        finally:
            del blocker
        if hasattr(self, "_update_file_selection_counter"):
            self._update_file_selection_counter()
        self._start_import_dir_scan(dirpath, pattern=pattern, load=load)

    def _cancel_import_dir_scan(self) -> None:
        current = int(getattr(self, "_dir_scan_token", 0))
        had_active_scan = bool(getattr(self, "_dir_scan_running", False))
        self._dir_scan_token = current + 1
        dispatcher = getattr(self, "_dir_scan_dispatcher", None)
        if dispatcher is not None:
            dispatcher.clear()
        self._stop_import_dir_scan_worker()
        self._dir_scan_load = False
        self._dir_scan_first_loaded = False
        self._dir_scan_pending_restore = ""
        self._dir_scan_wait_for_pending_restore = False
        self._dir_scan_pending_select = ""
        self._dir_scan_running = False
        if had_active_scan and hasattr(self, "_set_file_scan_status"):
            self._set_file_scan_status(self.tr("Scan canceled"), visible=True)

    def _start_import_dir_scan(self, dirpath, *, pattern=None, load=True) -> None:
        extensions = [
            ".%s" % fmt.data().decode().lower()
            for fmt in QtGui.QImageReader.supportedImageFormats()
        ]
        extensions.append(".json")
        self.only_json_files = True
        self._dir_scan_extensions = tuple(extensions)
        self._dir_scan_pattern = str(pattern) if pattern else ""
        self._dir_scan_load = bool(load)
        self._dir_scan_first_loaded = False
        self._dir_scan_loaded_count = 0
        self._dir_scan_running = True
        self._dir_scan_pending_restore = ""
        self._dir_scan_wait_for_pending_restore = False
        if bool(load):
            resolver = getattr(self, "_pending_last_worked_file_for_directory", None)
            if callable(resolver):
                try:
                    pending = str(resolver(str(dirpath or "")) or "")
                except Exception:
                    pending = ""
                self._dir_scan_pending_restore = pending
                self._dir_scan_wait_for_pending_restore = bool(pending)
        self._dir_scan_token = int(getattr(self, "_dir_scan_token", 0)) + 1
        self._ensure_import_dir_scan_dispatcher()
        if hasattr(self, "_set_file_scan_status"):
            self._set_file_scan_status(self.tr("Scanning..."), visible=True)
        self._start_import_dir_scan_worker(dirpath)

    def _ensure_import_dir_scan_dispatcher(self) -> _ScanGuiDispatcher:
        dispatcher = getattr(self, "_dir_scan_dispatcher", None)
        if dispatcher is not None:
            try:
                _ = dispatcher.objectName()
                return dispatcher
            except RuntimeError:
                dispatcher = None
        parent = (
            self
            if isinstance(self, QtCore.QObject)
            and self.thread() == QtCore.QThread.currentThread()
            else None
        )
        dispatcher = _ScanGuiDispatcher(parent)
        if isinstance(self, QtCore.QObject) and dispatcher.thread() != self.thread():
            dispatcher.moveToThread(self.thread())
        self._dir_scan_dispatcher = dispatcher
        return dispatcher

    def _is_import_dir_scan_owner_thread(self) -> bool:
        if isinstance(self, QtCore.QObject):
            try:
                return QtCore.QThread.currentThread() == self.thread()
            except RuntimeError:
                return False
        app = QtCore.QCoreApplication.instance()
        if app is None:
            return True
        return QtCore.QThread.currentThread() == app.thread()

    def _dispatch_import_dir_scan_to_owner_thread(self, callback) -> None:
        dispatcher = getattr(self, "_dir_scan_dispatcher", None)
        if dispatcher is None and self._is_import_dir_scan_owner_thread():
            dispatcher = self._ensure_import_dir_scan_dispatcher()
        if dispatcher is not None:
            try:
                dispatcher.post(callback)
                return
            except RuntimeError:
                pass
        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(self, 0, callback)

    def _start_import_dir_scan_worker(self, dirpath: str) -> None:
        from annolid.gui.qt_threads import attach_worker_to_thread

        self._stop_import_dir_scan_worker()
        token = int(getattr(self, "_dir_scan_token", 0))
        worker = _ImportDirScanWorker(
            token=token,
            dirpath=dirpath,
            extensions=tuple(getattr(self, "_dir_scan_extensions", ()) or ()),
            pattern=str(getattr(self, "_dir_scan_pattern", "") or ""),
            batch_size=320,
        )
        owner_ref = weakref.ref(self)

        def _forward_batch(t: int, paths_obj: object, ref=owner_ref) -> None:
            owner = ref()
            if owner is not None:
                owner._on_import_dir_scan_batch(t, paths_obj)

        def _forward_finished(t: int, ref=owner_ref) -> None:
            owner = ref()
            if owner is not None:
                owner._on_import_dir_scan_finished(t)

        def _forward_failed(t: int, err: str, ref=owner_ref) -> None:
            owner = ref()
            if owner is not None:
                owner._on_import_dir_scan_failed(t, err)

        thread, bridge = attach_worker_to_thread(worker, owner=self)
        bridge.connect(worker.batchReady, _forward_batch, arity=2)
        bridge.connect(worker.finished, _forward_finished, arity=1)
        bridge.connect(worker.failed, _forward_failed, arity=2)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        self._dir_scan_worker = worker
        self._dir_scan_thread = thread
        self._dir_scan_bridge = bridge
        thread.start()

    def _stop_import_dir_scan_worker(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        worker = getattr(self, "_dir_scan_worker", None)
        thread = getattr(self, "_dir_scan_thread", None)
        bridge = getattr(self, "_dir_scan_bridge", None)
        self._dir_scan_worker = None
        self._dir_scan_thread = None
        self._dir_scan_bridge = None
        if worker is not None:
            try:
                worker.stop()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping directory scan worker: %s", exc)
        retire_thread(thread, worker, bridge=bridge, wait_ms=2000)

    def _on_import_dir_scan_batch(self, token: int, paths_obj: object) -> None:
        if not self._is_import_dir_scan_owner_thread():
            owner_ref = weakref.ref(self)
            batch_copy = list(paths_obj) if isinstance(paths_obj, list) else paths_obj
            self._dispatch_import_dir_scan_to_owner_thread(
                lambda t=token, p=batch_copy, ref=owner_ref: (
                    ref()._on_import_dir_scan_batch(t, p) if ref() is not None else None
                )
            )
            return
        if token != int(getattr(self, "_dir_scan_token", 0)):
            return
        if not bool(getattr(self, "_dir_scan_running", False)):
            return
        if not isinstance(paths_obj, list):
            return
        self._consume_import_dir_scan_paths(paths_obj)

    def _on_import_dir_scan_finished(self, token: int) -> None:
        owner_ref = weakref.ref(self)
        if not self._is_import_dir_scan_owner_thread():
            self._dispatch_import_dir_scan_to_owner_thread(
                lambda t=token, ref=owner_ref: (
                    ref()._on_import_dir_scan_finished(t) if ref() is not None else None
                )
            )
            return
        if token != int(getattr(self, "_dir_scan_token", 0)):
            return
        # Defer finalization by one event-loop turn on the window's thread so
        # any already-queued batch callbacks run before closing scan state.

        def _finalize_if_alive(t: int = token) -> None:
            owner = owner_ref()
            if owner is not None:
                owner._finalize_import_dir_scan(t)

        self._dispatch_import_dir_scan_to_owner_thread(_finalize_if_alive)

    def _finalize_import_dir_scan(self, token: int) -> None:
        if token != int(getattr(self, "_dir_scan_token", 0)):
            return
        if not bool(getattr(self, "_dir_scan_running", False)):
            return
        if (
            bool(getattr(self, "_dir_scan_load", False))
            and not bool(getattr(self, "_dir_scan_first_loaded", False))
            and self.imageList
        ):
            self._dir_scan_first_loaded = True
            self.openNextImg(load=True)
        if token != int(getattr(self, "_dir_scan_token", 0)) or not bool(
            getattr(self, "_dir_scan_running", False)
        ):
            return
        self._stop_import_dir_scan_worker()
        self._dir_scan_pending_restore = ""
        self._dir_scan_wait_for_pending_restore = False
        pending_select = str(
            getattr(self, "_dir_scan_pending_select", "") or ""
        ).strip()
        if pending_select:
            self._dir_scan_pending_select = ""
            if hasattr(self, "_flush_file_dock_pending"):
                try:
                    while getattr(self, "_file_dock_pending_entries", None):
                        self._load_more_file_dock_items(batch_size=500)
                except Exception as exc:
                    logger.debug(
                        "Failed flushing pending file dock items during scan finalization: %s",
                        exc,
                    )
            matches = self.fileListWidget.findItems(
                pending_select, QtCore.Qt.MatchExactly
            )
            if matches:
                self.fileListWidget.setCurrentItem(matches[0])
        count = len(self.imageList)
        if hasattr(self, "_set_file_scan_idle"):
            self._set_file_scan_idle(count=count, hide=False)
        status_bar = self.statusBar() if hasattr(self, "statusBar") else None
        if status_bar is not None:
            status_bar.showMessage(
                self.tr("Loaded %1 files from %2")
                .replace("%1", str(count))
                .replace("%2", str(self.lastOpenDir or "")),
                2500,
            )
        self._dir_scan_running = False

    def _on_import_dir_scan_failed(self, token: int, error_text: str) -> None:
        if not self._is_import_dir_scan_owner_thread():
            owner_ref = weakref.ref(self)
            self._dispatch_import_dir_scan_to_owner_thread(
                lambda t=token, err=str(error_text or ""), ref=owner_ref: (
                    ref()._on_import_dir_scan_failed(t, err)
                    if ref() is not None
                    else None
                )
            )
            return
        if token != int(getattr(self, "_dir_scan_token", 0)):
            return
        self._stop_import_dir_scan_worker()
        self._dir_scan_pending_restore = ""
        self._dir_scan_wait_for_pending_restore = False
        self._dir_scan_pending_select = ""
        if hasattr(self, "_set_file_scan_status"):
            self._set_file_scan_status(
                self.tr("Scan error: %1").replace("%1", str(error_text or "unknown")),
                visible=True,
            )
        status_bar = self.statusBar() if hasattr(self, "statusBar") else None
        if status_bar is not None:
            status_bar.showMessage(
                self.tr("Directory scan failed: %1").replace(
                    "%1", str(error_text or "unknown")
                ),
                4000,
            )
        self._dir_scan_running = False

    def _consume_import_dir_scan_paths(self, paths: list[str]) -> None:
        loaded_entries = []
        for filename in paths:
            if self.only_json_files and not str(filename).lower().endswith(".json"):
                self.only_json_files = False
                self.imageList = [
                    path
                    for path in self.imageList
                    if not str(path).lower().endswith(".json")
                ]
                if hasattr(self, "_remove_json_items_from_file_dock"):
                    self._remove_json_items_from_file_dock()
                loaded_entries = [
                    (path, label)
                    for path, label in loaded_entries
                    if not str(path).lower().endswith(".json")
                ]

            if str(filename).lower().endswith(".json") and not self.only_json_files:
                continue

            label_file = self._getLabelFile(filename)
            self.imageList.append(filename)
            loaded_entries.append((filename, label_file))

        if loaded_entries:
            if hasattr(self, "_append_file_dock_entries"):
                self._append_file_dock_entries(loaded_entries)
            else:
                for filename, label_file in loaded_entries:
                    self._addItem(filename, label_file)
        self._dir_scan_loaded_count = int(
            getattr(self, "_dir_scan_loaded_count", 0)
        ) + len(loaded_entries)
        if hasattr(self, "_update_file_scan_progress"):
            self._update_file_scan_progress(
                int(getattr(self, "_dir_scan_loaded_count", 0))
            )

        if (
            bool(getattr(self, "_dir_scan_load", False))
            and not bool(getattr(self, "_dir_scan_first_loaded", False))
            and self.imageList
        ):
            pending_for_dir = str(getattr(self, "_dir_scan_pending_restore", "") or "")
            restore_candidate = self._resolve_pending_restore_candidate(
                pending_for_dir, self.imageList
            )
            if restore_candidate:
                self._dir_scan_first_loaded = True
                self._dir_scan_pending_restore = ""
                self._dir_scan_wait_for_pending_restore = False
                self.loadFile(restore_candidate)
                self._set_current_file_item(restore_candidate)
                if self.caption_widget is not None:
                    self.caption_widget.set_image_path(restore_candidate)
                clear_pending = getattr(self, "_clear_pending_last_worked_file", None)
                if callable(clear_pending):
                    try:
                        clear_pending()
                    except Exception as exc:
                        logger.debug(
                            "Failed clearing pending last-worked-file state: %s", exc
                        )
                return
            if bool(getattr(self, "_dir_scan_wait_for_pending_restore", False)):
                return
            self._dir_scan_first_loaded = True
            self.openNextImg(load=True)
