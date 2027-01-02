from __future__ import annotations

import os.path as osp
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.configs import get_config
from annolid.gui.file_dock import FileDockMixin
from annolid.gui.label_file import LabelFile, LabelFileError
from annolid.gui.large_image import (
    DEFAULT_LARGE_IMAGE_CACHE_MAX_ENTRIES,
    DEFAULT_LARGE_IMAGE_CACHE_MAX_SIZE_BYTES,
    TIFF_SUFFIXES,
    clear_all_large_image_caches,
    format_large_image_cache_size,
    is_large_tiff_path,
    large_image_cache_root,
    large_image_cache_size_bytes,
    list_large_image_cache_entries,
    load_image_with_backends,
    open_large_image,
    optimize_large_tiff_for_viewing,
    probe_large_image,
    pyvips_optimization_available,
    remove_large_image_cache_file,
    resolve_fresh_optimized_large_image_path,
)
from annolid.gui.large_image_document import LargeImageDocument
from annolid.gui.window_layout_mixin import WindowLayoutMixin
from annolid.gui.window_state_mixin import WindowStateMixin
from annolid.gui.window_widgets import (
    AnnolidLabelListItem,
    AnnolidLabelListWidget,
    AnnolidToolBar,
    AnnolidToolButton,
    AnnolidUniqLabelListWidget,
    ReorderableListWidget,
    format_tool_button_text,
)
from annolid.gui.workers import FlexibleWorker
from annolid.utils.annotation_compat import (
    AI_MODELS,
    PY2,
    QT4,
    QT5,
    addActions,
    newAction,
    utils,
)
from annolid.utils.logger import logger
from annolid.version import __version__

LARGE_IMAGE_CACHE_MAX_ENTRIES_KEY = "large_image_cache/max_entries"
LARGE_IMAGE_CACHE_MAX_SIZE_GB_KEY = "large_image_cache/max_size_gb"


class AnnolidWindowBase(
    WindowLayoutMixin, WindowStateMixin, FileDockMixin, QtWidgets.QMainWindow
):
    """In-tree replacement for the LabelMe MainWindow API used by Annolid."""

    FIT_WINDOW, FIT_WIDTH, MANUAL_ZOOM = 0, 1, 2

    def __init__(self, config=None):
        super().__init__()

        if isinstance(config, dict):
            self._config = get_config(config_from_args=config)
        else:
            self._config = get_config(config)

        self.image = QtGui.QImage()
        self.imagePath: Optional[str] = None
        self.imageData = None
        self.filename: Optional[str] = None
        self.labelFile = None
        self.otherData = {}
        self.large_image_backend = None
        self.large_image_document: LargeImageDocument | None = None
        self._active_image_view = "canvas"
        self._large_image_surface_reason: str = ""
        self._large_image_hidden_docks_states: dict[QtWidgets.QDockWidget, bool] = {}
        self._play_button_owner: str | None = None
        self._large_image_surface_label = None
        self._large_image_mode_label = None
        self._large_image_return_button = None
        self.dirty = False
        self.output_dir: Optional[str] = None
        self.lastOpenDir: Optional[str] = None
        self.recentFiles: list[str] = []
        self.imageList: list[str] = []
        self.zoomMode = self.FIT_WINDOW
        self.zoom_values: dict[str, tuple[int, int]] = {}
        self.scroll_values = {
            QtCore.Qt.Vertical: {},
            QtCore.Qt.Horizontal: {},
        }
        self.brightnessContrast_values: dict[
            str, tuple[Optional[int], Optional[int]]
        ] = {}
        self.video_brightness_contrast_values: dict[
            str, tuple[Optional[int], Optional[int]]
        ] = {}
        self._icons_dir = Path(__file__).resolve().parent / "icons"

        self._selectAiModelComboBox = QtWidgets.QComboBox()
        self._suppress_unsaved_prompt = False

        self.labelList = AnnolidLabelListWidget()
        self.uniqLabelList = AnnolidUniqLabelListWidget()
        self._init_file_dock_ui()

        self.tools = AnnolidToolBar(self.tr("Tools"))
        self.tools.setObjectName("mainTools")
        self.tools.setMovable(False)
        self.tools.setFloatable(False)
        self.tools.setIconSize(QtCore.QSize(32, 32))
        self.tools.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        # Tighten toolbar spacing and keep dock tab bars scrollable/compact so multi-tab
        # right-dock groups never force wide sidebar columns.
        self.tools.setStyleSheet(
            "QToolBar { spacing: 2px; padding: 2px 4px; }"
            "QToolButton { margin: 0px; padding: 2px 3px; border-radius: 4px; }"
        )
        self.setStyleSheet(
            self.styleSheet()
            + "\nQMainWindow > QTabBar { qproperty-usesScrollButtons: true; "
            "qproperty-elideMode: ElideRight; font-size: 12px; }"
            "\nQDockWidget { font-size: 12px; }"
            "\nQDockWidget::title { padding: 4px 8px; font-weight: 600; }"
        )
        self.addToolBar(QtCore.Qt.TopToolBarArea, self.tools)

        self.flag_widget = QtWidgets.QWidget(self)
        self.flag_dock = QtWidgets.QDockWidget(self.tr("Flags"), self)
        self.flag_dock.setObjectName("flagDock")
        self.flag_dock.setWidget(self.flag_widget)

        # Unique labels summary dock.
        self.label_dock = QtWidgets.QDockWidget(self.tr("Labels"), self)
        self.label_dock.setObjectName("labelDock")
        self.label_dock.setWidget(self.uniqLabelList)

        # Per-shape label instances dock.
        self.shape_dock = QtWidgets.QDockWidget(self.tr("Label Instances"), self)
        self.shape_dock.setObjectName("shapeDock")
        self.shape_dock.setWidget(self.labelList)

        # Add flag_dock first (top position), then tabify file_dock with it
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.flag_dock)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.file_dock)
        # Tabify Files and Flags docks together (Flags on top, Files as tab)
        self.tabifyDockWidget(self.flag_dock, self.file_dock)

        # Add label and shape docks below the tabified Flags/Files.
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.label_dock)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self.shape_dock)
        # Tabify Labels + Label Instances, with Label Instances active by default.
        self.tabifyDockWidget(self.shape_dock, self.label_dock)
        self.shape_dock.raise_()
        self.zoomWidget = QtWidgets.QSpinBox(self)
        self.zoomWidget.setRange(1, 1000)
        self.zoomWidget.setValue(100)
        self.zoomWidget.setSuffix("%")
        self.zoomWidget.valueChanged.connect(self._on_zoom_changed)

        self.menus = SimpleNamespace(
            file=self.menuBar().addMenu(self.tr("&File")),
            edit=self.menuBar().addMenu(self.tr("&Edit")),
            view=self.menuBar().addMenu(self.tr("&View")),
            help=self.menuBar().addMenu(self.tr("&Help")),
            labelList=QtWidgets.QMenu(self.tr("&Label List"), self),
        )

        self.actions = SimpleNamespace()
        self._init_actions()
        self.toggleActions(False)

    def errorMessage(self, title: str, text: str) -> None:
        QtWidgets.QMessageBox.critical(self, title, text)

    def hasLabelFile(self) -> bool:
        if not self.filename:
            return False
        try:
            label_file = self._getLabelFile(self.filename)
        except Exception:
            return False
        if not label_file:
            return False
        if osp.exists(label_file):
            return True
        if getattr(self, "video_file", None):
            has_store_frame = getattr(self, "_annotation_store_has_frame", None)
            if callable(has_store_frame):
                try:
                    return bool(has_store_frame(label_file))
                except Exception:
                    return False
            try:
                from annolid.utils.annotation_store import AnnotationStore

                frame_num = AnnotationStore.frame_number_from_path(label_file)
                if frame_num is None:
                    frame_num = getattr(self, "frame_number", None)
                if frame_num is None:
                    return False
                store = AnnotationStore.for_frame_path(Path(label_file))
                return bool(
                    store.store_path.exists() and store.has_frame_fast(int(frame_num))
                )
            except Exception:
                return False
        return False

    def mayContinue(self) -> bool:
        if bool(getattr(self, "_suppress_unsaved_prompt", False)):
            return True
        if not self.dirty:
            return True
        response = QtWidgets.QMessageBox.warning(
            self,
            self.tr("Unsaved Changes"),
            self.tr("You have unsaved changes. Save before continuing?"),
            QtWidgets.QMessageBox.Save
            | QtWidgets.QMessageBox.Discard
            | QtWidgets.QMessageBox.Cancel,
            QtWidgets.QMessageBox.Save,
        )
        if response == QtWidgets.QMessageBox.Cancel:
            return False
        if response == QtWidgets.QMessageBox.Save:
            self.saveFile()
            return not self.dirty
        if response == QtWidgets.QMessageBox.Discard:
            cancel_autosave = getattr(self, "_cancel_auto_save", None)
            if callable(cancel_autosave):
                try:
                    cancel_autosave()
                except Exception as exc:
                    logger.debug(
                        "Failed canceling pending autosave on discard: %s", exc
                    )
            self.dirty = False
            save_action = getattr(getattr(self, "actions", None), "save", None)
            if save_action is not None:
                try:
                    save_action.setEnabled(False)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed disabling save action on discard: %s", exc)
        return True

    def saveFile(self) -> None:
        if not self.filename:
            return
        try:
            target = self._getLabelFile(self.filename)
        except Exception:
            target = None
        if target and hasattr(self, "_saveFile"):
            prev = bool(getattr(self, "_suppress_unsaved_prompt", False))
            self._suppress_unsaved_prompt = True
            try:
                self._saveFile(target)
            finally:
                self._suppress_unsaved_prompt = prev

    def openFile(self, _value=False) -> None:
        start_dir = self.lastOpenDir or str(Path.home())
        filters = self.tr("Images/JSON (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.json)")
        filenames, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            self.tr("Open Image/Annotation"),
            start_dir,
            filters,
        )
        selected_paths = [
            str(path or "").strip()
            for path in list(filenames or [])
            if str(path or "").strip()
        ]
        if not selected_paths:
            return
        first_path = selected_paths[0]
        self.lastOpenDir = str(Path(first_path).parent)

        def _is_large_tiff(path_text: str) -> bool:
            try:
                return bool(is_large_tiff_path(Path(path_text)))
            except Exception:
                return False

        # User-friendly behavior: when a large TIFF is already open in tiled mode,
        # let users add another TIFF as a layer instead of always replacing.
        if (
            len(selected_paths) == 1
            and _is_large_tiff(first_path)
            and getattr(self, "_active_image_view", "") == "tiled"
            and bool(
                is_large_tiff_path(Path(str(getattr(self, "imagePath", "") or "")))
            )
            and hasattr(self, "addRasterImageLayersFromPaths")
            and str(Path(first_path))
            != str(Path(str(getattr(self, "imagePath", "") or "")))
        ):
            answer = QtWidgets.QMessageBox.question(
                self,
                self.tr("Open Large TIFF"),
                self.tr(
                    "A large TIFF is already open.\n\n"
                    "Choose Yes to add this TIFF as a new layer,\n"
                    "No to replace the current base image."
                ),
                QtWidgets.QMessageBox.Yes
                | QtWidgets.QMessageBox.No
                | QtWidgets.QMessageBox.Cancel,
                QtWidgets.QMessageBox.Yes,
            )
            if answer == QtWidgets.QMessageBox.Cancel:
                return
            if answer == QtWidgets.QMessageBox.Yes:
                added = int(self.addRasterImageLayersFromPaths([first_path]))  # type: ignore[attr-defined]
                if added > 0 and hasattr(self, "status"):
                    self.status(self.tr("Loaded %d TIFF layer(s)") % int(added))
                return

        if not self.mayContinue():
            return
        self.loadFile(first_path)

        # Multi-select large TIFF workflow: first file is base image, rest become layers.
        if (
            len(selected_paths) > 1
            and all(_is_large_tiff(path) for path in selected_paths)
            and getattr(self, "_active_image_view", "") == "tiled"
            and hasattr(self, "addRasterImageLayersFromPaths")
        ):
            added = int(self.addRasterImageLayersFromPaths(selected_paths[1:]))  # type: ignore[attr-defined]
            if added > 0 and hasattr(self, "status"):
                self.status(self.tr("Loaded %d TIFF layer(s)") % int(added))

    def openDir(self, _value=False) -> None:
        start_dir = self.lastOpenDir or str(Path.home())
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            self.tr("Open Folder"),
            start_dir,
        )
        if not directory:
            return
        self.lastOpenDir = directory
        if hasattr(self, "importDirImages"):
            self.importDirImages(directory, load=True)

    @staticmethod
    def _close_large_image_backend_safely(backend) -> None:
        if backend is None:
            return
        close_fn = getattr(backend, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception as exc:
                logger.debug("Failed closing large-image backend cleanly: %s", exc)

    def _restore_large_image_overlays_after_reload(self) -> None:
        for method_name in (
            "_restoreLabelImageOverlayFromState",
            "_restoreBaseRasterImageVisibilityFromState",
            "_restoreRasterImageLayersFromState",
        ):
            fn = getattr(self, method_name, None)
            if callable(fn):
                try:
                    fn()
                except Exception as exc:
                    logger.debug(
                        "Failed running %s after large-image reload: %s",
                        method_name,
                        exc,
                    )

    def _activate_tiled_image_view(
        self,
        image_path: Path,
        backend=None,
        *,
        preview_image: QtGui.QImage | None = None,
        content_size: tuple[int, int] | None = None,
    ) -> bool:
        if not hasattr(self, "canvas") or self.canvas is None:
            return False
        if not bool(is_large_tiff_path(image_path)) or not hasattr(
            self, "large_image_view"
        ):
            return False
        previous_backend = getattr(self, "large_image_backend", None)
        new_backend = backend if backend is not None else open_large_image(image_path)
        self.large_image_backend = new_backend
        self.large_image_view.set_backend(
            self.large_image_backend,
            initial_thumbnail=preview_image,
            initial_content_size=content_size,
        )
        if previous_backend is not None and previous_backend is not new_backend:
            self._close_large_image_backend_safely(previous_backend)
        if hasattr(self, "_viewer_stack") and self._viewer_stack is not None:
            self._viewer_stack.setCurrentWidget(self.large_image_view)
        self._active_image_view = "tiled"
        self._large_image_surface_reason = ""
        self.canvas.setEnabled(False)
        self._syncLargeImageDocument()
        return True

    def _large_tiff_annotation_root(
        self, image_path: str | Path | None = None
    ) -> Path | None:
        candidate = (
            image_path if image_path is not None else getattr(self, "imagePath", None)
        )
        if not candidate:
            return None
        path = Path(candidate)
        if not bool(is_large_tiff_path(path)):
            return None
        path_str = str(path)
        lower_path = path_str.lower()
        matched_suffix = ""
        for suffix in sorted(TIFF_SUFFIXES, key=len, reverse=True):
            if lower_path.endswith(suffix):
                matched_suffix = suffix
                break
        if matched_suffix:
            return Path(path_str[: -len(matched_suffix)])
        return path.with_suffix("")

    def _large_image_stack_annotation_dir(
        self, image_path: str | Path | None = None
    ) -> Path | None:
        return self._large_tiff_annotation_root(image_path=image_path)

    def _large_image_stack_label_path(
        self,
        page_index: int | None = None,
        image_path: str | Path | None = None,
    ) -> str | None:
        backend = getattr(self, "large_image_backend", None)
        page_count = int(getattr(backend, "get_page_count", lambda: 1)() or 1)
        if image_path is None:
            if not self._has_large_image_page_navigation() and page_count <= 1:
                return None
            annotation_dir = self._large_image_stack_annotation_dir(
                image_path=image_path
            )
        else:
            if page_count <= 1:
                return None
            current_image_path = getattr(self, "imagePath", None)
            if not current_image_path:
                return None
            try:
                same_image = (
                    Path(current_image_path).expanduser().resolve()
                    == Path(image_path).expanduser().resolve()
                )
            except Exception:
                same_image = str(current_image_path) == str(image_path)
            if not same_image:
                return None
            annotation_dir = self._large_image_stack_annotation_dir(
                image_path=current_image_path
            )
        if annotation_dir is None:
            return None
        target_page = (
            int(page_index) if page_index is not None else self._largeImageCurrentPage()
        )
        return str(annotation_dir / f"{annotation_dir.name}_{target_page:09}.json")

    def _has_large_image_page_navigation(self) -> bool:
        return bool(getattr(self, "_seekbar_owner", "") == "large_image_stack")

    def _clear_large_image_stack_navigation(self) -> None:
        stack_annotation_dir = self._large_image_stack_annotation_dir()
        self._large_image_seekbar_drag_active = False
        if not self._has_large_image_page_navigation():
            if getattr(self, "_play_button_owner", "") == "large_image_stack":
                play_button = getattr(self, "playButton", None)
                if play_button is not None:
                    try:
                        self.statusBar().removeWidget(play_button)
                    except (AttributeError, RuntimeError) as exc:
                        logger.debug(
                            "Failed removing large-image play button from statusBar: %s",
                            exc,
                        )
                self.playButton = None
                self._play_button_owner = None
            if stack_annotation_dir is not None and str(
                getattr(self, "annotation_dir", "") or ""
            ) == str(stack_annotation_dir):
                self.annotation_dir = None
            return
        for attr in ("seekbar", "frameJumpLabel", "frameJumpInput"):
            widget = getattr(self, attr, None)
            if widget is not None:
                try:
                    self.statusBar().removeWidget(widget)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed removing large-image %s from statusBar: %s",
                        attr,
                        exc,
                    )
                try:
                    widget.deleteLater()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed scheduling deletion for %s: %s", attr, exc)
                setattr(self, attr, None)
        if getattr(self, "_play_button_owner", "") == "large_image_stack":
            play_button = getattr(self, "playButton", None)
            if play_button is not None:
                try:
                    self.statusBar().removeWidget(play_button)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed removing stack play button from statusBar: %s", exc
                    )
                try:
                    play_button.deleteLater()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed scheduling deletion for playButton: %s", exc)
            self.playButton = None
            self._play_button_owner = None
        self._seekbar_owner = None
        self._large_image_page_count = 0
        if stack_annotation_dir is not None and str(
            getattr(self, "annotation_dir", "") or ""
        ) == str(stack_annotation_dir):
            self.annotation_dir = None

    def _on_large_image_seekbar_pressed(self, *_args) -> None:
        self._large_image_seekbar_drag_active = True

    def _on_large_image_seekbar_released(self, *_args) -> None:
        seekbar = getattr(self, "seekbar", None)
        if seekbar is None or not self._has_large_image_page_navigation():
            self._large_image_seekbar_drag_active = False
            return
        self._large_image_seekbar_drag_active = False
        self.requestLargeImagePageNumber(int(seekbar.value()))

    def _on_large_image_seekbar_value_changed(self, value: int) -> None:
        if getattr(self, "_large_image_seekbar_drag_active", False):
            return
        self.requestLargeImagePageNumber(int(value))

    def _setup_large_image_stack_navigation(self, backend) -> None:
        from annolid.gui.widgets.video_slider import VideoSlider

        if not self._largeImageSupportsPages(backend):
            self._clear_large_image_stack_navigation()
            return
        page_count = max(1, int(getattr(backend, "get_page_count", lambda: 1)() or 1))
        self._clear_status_bar_media_controls()
        seekbar = VideoSlider()
        if hasattr(seekbar, "setFrameInputVisible"):
            seekbar.setFrameInputVisible(False)
        seekbar.setMinimum(0)
        seekbar.setMaximum(page_count - 1)
        seekbar.setEnabled(True)
        seekbar.resizeEvent()
        if hasattr(self, "keyPressEvent"):
            seekbar.keyPress.connect(self.keyPressEvent)
        if hasattr(self, "keyReleaseEvent"):
            seekbar.keyRelease.connect(self.keyReleaseEvent)
        seekbar.mousePressed.connect(self._on_large_image_seekbar_pressed)
        seekbar.mouseReleased.connect(self._on_large_image_seekbar_released)
        seekbar.valueChanged.connect(self._on_large_image_seekbar_value_changed)
        play_button = QtWidgets.QPushButton("Play", self)
        toggle_play = getattr(self, "togglePlay", None)
        if callable(toggle_play):
            play_button.clicked.connect(toggle_play)
        self.statusBar().addPermanentWidget(play_button)
        frame_jump_label = QtWidgets.QLabel("Frame:", self)
        self.statusBar().addPermanentWidget(frame_jump_label)
        frame_jump = self._create_frame_jump_input(
            minimum=0,
            maximum=page_count - 1,
            value=int(getattr(backend, "get_current_page", lambda: 0)() or 0),
        )
        self.statusBar().addPermanentWidget(frame_jump)
        self.statusBar().addPermanentWidget(seekbar, stretch=1)
        self.playButton = play_button
        self.frameJumpLabel = frame_jump_label
        self.frameJumpInput = frame_jump
        self.seekbar = seekbar
        self._play_button_owner = "large_image_stack"
        self._seekbar_owner = "large_image_stack"
        self._set_play_button_state(False, enabled=callable(toggle_play))
        self._large_image_page_count = page_count
        annotation_dir = self._large_image_stack_annotation_dir()
        if annotation_dir is not None:
            self.annotation_dir = str(annotation_dir)
        current_page = int(getattr(backend, "get_current_page", lambda: 0)() or 0)
        try:
            with QtCore.QSignalBlocker(seekbar):
                seekbar.setValue(current_page)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed syncing initial large-image seekbar page: %s", exc)

    def requestLargeImagePageNumber(self, page_index: int) -> bool:
        target = int(page_index)
        current = self._largeImageCurrentPage()
        if target == current:
            return True
        if not self.mayContinue():
            seekbar = getattr(self, "seekbar", None)
            if seekbar is not None and self._has_large_image_page_navigation():
                try:
                    with QtCore.QSignalBlocker(seekbar):
                        seekbar.setValue(current)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Failed reverting seekbar page after cancel: %s", exc)
            return False
        try:
            return self.setLargeImagePageNumber(target)
        except Exception as exc:
            seekbar = getattr(self, "seekbar", None)
            if seekbar is not None and self._has_large_image_page_navigation():
                try:
                    with QtCore.QSignalBlocker(seekbar):
                        seekbar.setValue(current)
                except (
                    AttributeError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as revert_exc:
                    logger.debug(
                        "Failed reverting seekbar page after navigation error: %s",
                        revert_exc,
                    )
            message = str(exc)
            if hasattr(self, "errorMessage"):
                self.errorMessage(
                    self.tr("TIFF Page Navigation"),
                    self.tr("Failed to open TIFF page: %s") % message,
                )
            else:
                self._post_window_status(
                    self.tr("Failed to open TIFF page: %s") % message,
                    timeout=5000,
                )
            return False

    def setLargeImagePageNumber(self, page_index: int) -> bool:
        backend = getattr(self, "large_image_backend", None)
        large_view = getattr(self, "large_image_view", None)
        canvas = getattr(self, "canvas", None)
        if backend is None or large_view is None:
            return False
        if not self._largeImageSupportsPages(backend):
            return False
        page_count = max(1, int(getattr(backend, "get_page_count", lambda: 1)() or 1))
        if page_count <= 1:
            return False
        target = int(page_index)
        if target < 0 or target >= page_count:
            return False
        current = int(getattr(backend, "get_current_page", lambda: 0)() or 0)
        if target != current:
            backend.set_page(target)
            try:
                large_view.set_backend(backend)
            except Exception:
                try:
                    backend.set_page(current)
                except Exception as rollback_exc:
                    logger.debug(
                        "Failed rolling back large-image backend to page %s: %s",
                        current,
                        rollback_exc,
                    )
                raise
            label_backend = None
            if hasattr(large_view, "label_layer_backend"):
                label_backend = large_view.label_layer_backend()
            if label_backend is not None:
                try:
                    label_page_count = int(
                        getattr(label_backend, "get_page_count", lambda: 1)() or 1
                    )
                    if label_page_count == page_count and page_count > 1:
                        label_backend.set_page(target)
                except Exception as exc:
                    logger.debug(
                        "Failed syncing label overlay backend to page %s: %s",
                        target,
                        exc,
                    )
        self.frame_number = target
        self.num_frames = page_count
        if hasattr(self, "_loadLargeImagePageAnnotations"):
            self._loadLargeImagePageAnnotations(target)
        elif canvas is not None:
            large_view.set_shapes(getattr(canvas, "shapes", []) or [])
        if hasattr(self, "_restoreLabelImageOverlayFromState"):
            self._restoreLabelImageOverlayFromState()
        if hasattr(self, "_restoreBaseRasterImageVisibilityFromState"):
            self._restoreBaseRasterImageVisibilityFromState()
        if hasattr(self, "_restoreRasterImageLayersFromState"):
            self._restoreRasterImageLayersFromState()
        seekbar = getattr(self, "seekbar", None)
        if seekbar is not None and self._has_large_image_page_navigation():
            try:
                with QtCore.QSignalBlocker(seekbar):
                    seekbar.setValue(target)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed syncing seekbar value to target page: %s", exc)
        frame_jump = getattr(self, "frameJumpInput", None)
        if frame_jump is not None:
            try:
                with QtCore.QSignalBlocker(frame_jump):
                    frame_jump.setValue(int(target))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed syncing frameJumpInput to target page: %s", exc)
        self._syncLargeImageDocument()
        if hasattr(self, "_refreshBrain3DSessionDock"):
            try:
                self._refreshBrain3DSessionDock()
            except Exception as exc:
                logger.debug(
                    "Failed refreshing Brain3D session dock on page change: %s", exc
                )
        self._post_window_status(
            self.tr("Viewing TIFF page %d of %d") % (target + 1, page_count)
        )
        return True

    def returnToLargeImageTiledView(self, _value: bool = False) -> bool:
        backend = getattr(self, "large_image_backend", None)
        large_view = getattr(self, "large_image_view", None)
        if backend is None or large_view is None:
            return False
        if hasattr(self, "toggleDrawMode"):
            try:
                self.toggleDrawMode(True)
            except Exception as exc:
                logger.debug(
                    "Failed resetting draw mode before activating tiled view: %s", exc
                )
        try:
            large_view.set_shapes(list(getattr(self.canvas, "shapes", []) or []))
        except Exception as exc:
            logger.debug("Failed syncing canvas shapes to tiled view: %s", exc)
        if hasattr(self, "_viewer_stack") and self._viewer_stack is not None:
            self._viewer_stack.setCurrentWidget(large_view)
        self._active_image_view = "tiled"
        self._large_image_surface_reason = ""
        if hasattr(self, "canvas") and self.canvas is not None:
            self.canvas.setEnabled(False)
        self._syncLargeImageDocument()
        return True

    def largeImageCachePolicy(self) -> dict[str, int]:
        max_entries = self._settings_value(
            LARGE_IMAGE_CACHE_MAX_ENTRIES_KEY,
            DEFAULT_LARGE_IMAGE_CACHE_MAX_ENTRIES,
            int,
        )
        max_size_gb = self._settings_value(
            LARGE_IMAGE_CACHE_MAX_SIZE_GB_KEY,
            max(1, DEFAULT_LARGE_IMAGE_CACHE_MAX_SIZE_BYTES // (1024**3)),
            int,
        )
        max_entries = max(1, int(max_entries))
        max_size_gb = max(1, int(max_size_gb))
        return {
            "max_entries": max_entries,
            "max_size_gb": max_size_gb,
            "max_size_bytes": max_size_gb * 1024 * 1024 * 1024,
        }

    def setLargeImageCachePolicy(
        self, *, max_entries: int, max_size_gb: int
    ) -> dict[str, int]:
        policy = {
            "max_entries": max(1, int(max_entries)),
            "max_size_gb": max(1, int(max_size_gb)),
        }
        settings = getattr(self, "settings", None)
        if settings is not None:
            try:
                settings.setValue(
                    LARGE_IMAGE_CACHE_MAX_ENTRIES_KEY, policy["max_entries"]
                )
                settings.setValue(
                    LARGE_IMAGE_CACHE_MAX_SIZE_GB_KEY, policy["max_size_gb"]
                )
            except Exception as exc:
                logger.debug("Failed persisting large-image cache policy: %s", exc)
        policy["max_size_bytes"] = policy["max_size_gb"] * 1024 * 1024 * 1024
        return policy

    def largeImageCacheOptimizeOptions(self) -> dict[str, int]:
        policy = self.largeImageCachePolicy()
        return {
            "max_cache_entries": policy["max_entries"],
            "max_cache_size_bytes": policy["max_size_bytes"],
        }

    def configureLargeImageCachePolicy(
        self, _value: bool = False
    ) -> dict[str, int] | None:
        current = self.largeImageCachePolicy()
        max_entries, ok_entries = QtWidgets.QInputDialog.getInt(
            self,
            self.tr("Large TIFF Cache Limits"),
            self.tr("Maximum optimized TIFF cache files to keep:"),
            current["max_entries"],
            1,
            1000,
            1,
        )
        if not ok_entries:
            return None
        max_size_gb, ok_size = QtWidgets.QInputDialog.getInt(
            self,
            self.tr("Large TIFF Cache Limits"),
            self.tr("Maximum total optimized TIFF cache size (GB):"),
            current["max_size_gb"],
            1,
            4096,
            1,
        )
        if not ok_size:
            return None
        policy = self.setLargeImageCachePolicy(
            max_entries=max_entries, max_size_gb=max_size_gb
        )
        if hasattr(self, "status"):
            self.status(
                self.tr("Updated large TIFF cache limits to %d file(s), %d GB")
                % (policy["max_entries"], policy["max_size_gb"])
            )
        return policy

    def optimizeLargeImageForViewing(self, _value: bool = False) -> str | None:
        source_path = Path(str(getattr(self, "imagePath", "") or "")).expanduser()
        if not source_path.exists() or not bool(is_large_tiff_path(source_path)):
            if hasattr(self, "errorMessage"):
                self.errorMessage(
                    self.tr("Optimize Large Image"),
                    self.tr(
                        "Open a TIFF-family image before creating an optimized viewing cache."
                    ),
                )
            return None
        available, reason = pyvips_optimization_available()
        if not available:
            if hasattr(self, "errorMessage"):
                self.errorMessage(
                    self.tr("Optimize Large Image"),
                    self.tr(
                        "Fast-view optimization requires a working pyvips/libvips runtime. Current error: %s"
                    )
                    % str(reason or self.tr("unknown error")),
                )
            return None
        if getattr(self, "_large_image_opt_thread", None) is not None:
            if hasattr(self, "status"):
                self.status(self.tr("Large image optimization is already running"))
            return None

        progress = QtWidgets.QProgressDialog(
            self.tr("Building optimized pyramidal TIFF cache…"),
            "",
            0,
            0,
            self,
        )
        progress.setWindowTitle(self.tr("Optimize Large Image"))
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setWindowModality(QtCore.Qt.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)

        def _task() -> str:
            return str(
                optimize_large_tiff_for_viewing(
                    source_path,
                    **self.largeImageCacheOptimizeOptions(),
                )
            )

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = FlexibleWorker(_task)
        thread, bridge = attach_worker_to_thread(worker, owner=self)
        self._large_image_opt_thread = thread
        self._large_image_opt_worker = worker
        self._large_image_opt_bridge = bridge
        self._large_image_opt_progress = progress
        self._large_image_opt_source_path = source_path

        bridge.connect(
            worker.finished_signal, self._finishLargeImageOptimization, arity=1
        )
        worker.finished_signal.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        progress.show()
        thread.start()
        if hasattr(self, "status"):
            self.status(self.tr("Optimizing large TIFF for faster future viewing…"))
        return None

    def _cancelLargeImageOptimization(self, wait_ms: int = 200) -> None:
        from annolid.gui.qt_threads import retire_thread

        progress = getattr(self, "_large_image_opt_progress", None)
        thread = getattr(self, "_large_image_opt_thread", None)
        worker = getattr(self, "_large_image_opt_worker", None)
        bridge = getattr(self, "_large_image_opt_bridge", None)
        self._large_image_opt_progress = None
        self._large_image_opt_thread = None
        self._large_image_opt_worker = None
        self._large_image_opt_bridge = None
        self._large_image_opt_source_path = None
        try:
            if progress is not None:
                progress.close()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed closing large-image optimization dialog: %s", exc)
        if worker is not None:
            try:
                worker.request_stop()
            except Exception as exc:
                logger.debug("Failed requesting stop on optimization worker: %s", exc)
        retire_thread(thread, worker, bridge=bridge, wait_ms=wait_ms)

    def _finishLargeImageOptimization(self, result) -> None:
        from annolid.gui.qt_threads import retire_thread

        progress = getattr(self, "_large_image_opt_progress", None)
        thread = getattr(self, "_large_image_opt_thread", None)
        worker = getattr(self, "_large_image_opt_worker", None)
        bridge = getattr(self, "_large_image_opt_bridge", None)
        source_path = getattr(self, "_large_image_opt_source_path", None)
        try:
            if progress is not None:
                progress.close()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed closing finished optimization dialog: %s", exc)
        self._large_image_opt_progress = None
        self._large_image_opt_thread = None
        self._large_image_opt_worker = None
        self._large_image_opt_bridge = None
        self._large_image_opt_source_path = None
        if thread is not None or worker is not None or bridge is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=200)

        if isinstance(result, Exception):
            if hasattr(self, "errorMessage"):
                self.errorMessage(
                    self.tr("Optimize Large Image"),
                    self.tr("Failed to build optimized viewing cache: %s")
                    % str(result),
                )
            return
        if source_path is None:
            return
        current_path_str = str(getattr(self, "imagePath", "") or "").strip()
        if current_path_str:
            try:
                same_image = (
                    Path(current_path_str).expanduser().resolve()
                    == Path(source_path).expanduser().resolve()
                )
            except OSError:
                same_image = current_path_str == str(source_path)
            if not same_image:
                logger.debug(
                    "Skipping stale large-image optimization result for %s (current=%s)",
                    source_path,
                    current_path_str,
                )
                return
        self._applyOptimizedLargeImageCache(source_path, Path(str(result)))

    def _applyOptimizedLargeImageCache(
        self, source_path: Path, cache_path: Path
    ) -> str:
        if not isinstance(getattr(self, "otherData", None), dict):
            self.otherData = {}
        large_info = dict(self.otherData.get("large_image") or {})
        large_info["optimized_cache_path"] = str(cache_path)
        self.otherData["large_image"] = large_info

        try:
            backend = open_large_image(cache_path)
            self._activate_tiled_image_view(source_path, backend=backend)
            if hasattr(self, "large_image_view"):
                self.large_image_view.set_shapes(getattr(self.canvas, "shapes", []))
            self._restore_large_image_overlays_after_reload()
        except Exception as exc:
            logger.debug(
                "Failed activating optimized large-image cache %s: %s", cache_path, exc
            )
        if hasattr(self, "status"):
            self.status(
                self.tr("Created optimized pyramidal TIFF cache at %s")
                % str(cache_path)
            )
        if hasattr(self, "setDirty"):
            self.setDirty()
        return str(cache_path)

    def _currentLargeImageCachePath(self) -> Path | None:
        large_info = (
            self.otherData.get("large_image")
            if isinstance(getattr(self, "otherData", None), dict)
            else None
        )
        if not isinstance(large_info, dict):
            return None
        cache_path = large_info.get("optimized_cache_path")
        if not cache_path:
            return None
        return Path(str(cache_path)).expanduser()

    def _reloadCurrentLargeImageFromSource(self) -> None:
        source_path = Path(str(getattr(self, "imagePath", "") or "")).expanduser()
        if not source_path.exists() or not bool(is_large_tiff_path(source_path)):
            return
        try:
            backend = open_large_image(source_path)
            self._activate_tiled_image_view(source_path, backend=backend)
            if hasattr(self, "large_image_view"):
                self.large_image_view.set_shapes(getattr(self.canvas, "shapes", []))
            self._restore_large_image_overlays_after_reload()
        except Exception as exc:
            logger.warning(
                "Failed to reload large image source after cache cleanup: %s", exc
            )

    def showLargeImageCacheInfo(self, _value: bool = False) -> dict[str, object]:
        entries = list_large_image_cache_entries()
        total_size = large_image_cache_size_bytes()
        cache_root = large_image_cache_root()
        policy = self.largeImageCachePolicy()
        current_cache_path = self._currentLargeImageCachePath()
        current_cache_exists = bool(current_cache_path and current_cache_path.exists())
        current_cache_size = 0
        if current_cache_exists and current_cache_path is not None:
            try:
                current_cache_size = int(current_cache_path.stat().st_size)
            except OSError:
                current_cache_exists = False
        message_lines = [
            self.tr("Cache folder: %s") % str(cache_root),
            self.tr("Cached TIFFs: %d") % len(entries),
            self.tr("Disk usage: %s") % format_large_image_cache_size(total_size),
            self.tr("Cache limit: %d file(s), %d GB")
            % (policy["max_entries"], policy["max_size_gb"]),
        ]
        if current_cache_path is not None:
            message_lines.append(
                self.tr("Current image cache: %s") % str(current_cache_path)
            )
            if current_cache_exists:
                message_lines.append(
                    self.tr("Current cache size: %s")
                    % format_large_image_cache_size(current_cache_size)
                )
            else:
                message_lines.append(
                    self.tr("Current image cache is not present on disk")
                )
        QtWidgets.QMessageBox.information(
            self,
            self.tr("Large Image Cache"),
            "\n".join(message_lines),
        )
        return {
            "cache_root": str(cache_root),
            "entry_count": len(entries),
            "total_size_bytes": total_size,
            "policy": policy,
            "current_cache_path": str(current_cache_path)
            if current_cache_path
            else None,
            "current_cache_exists": current_cache_exists,
        }

    def openLargeImageCacheFolder(self, _value: bool = False) -> str | None:
        cache_root = large_image_cache_root()
        cache_root.mkdir(parents=True, exist_ok=True)
        ok = QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(cache_root)))
        if not ok:
            if hasattr(self, "errorMessage"):
                self.errorMessage(
                    self.tr("Large Image Cache"),
                    self.tr("Could not open cache folder: %s") % str(cache_root),
                )
            return None
        if hasattr(self, "status"):
            self.status(
                self.tr("Opened large image cache folder: %s") % str(cache_root)
            )
        return str(cache_root)

    def clearCurrentLargeImageCache(self, _value: bool = False) -> int:
        cache_path = self._currentLargeImageCachePath()
        if cache_path is None:
            if hasattr(self, "status"):
                self.status(
                    self.tr("No optimized cache is recorded for the current image")
                )
            return 0
        answer = QtWidgets.QMessageBox.question(
            self,
            self.tr("Clear Current Cache"),
            self.tr("Delete the optimized TIFF cache for the current image?\n\n%s")
            % str(cache_path),
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return 0
        removed = remove_large_image_cache_file(cache_path)
        if isinstance(getattr(self, "otherData", None), dict):
            large_info = dict(self.otherData.get("large_image") or {})
            large_info.pop("optimized_cache_path", None)
            self.otherData["large_image"] = large_info
        self._reloadCurrentLargeImageFromSource()
        if hasattr(self, "status"):
            if removed:
                self.status(self.tr("Cleared optimized cache for the current image"))
            else:
                self.status(
                    self.tr("Removed stale cache reference for the current image")
                )
        if hasattr(self, "setDirty"):
            self.setDirty()
        return 1 if removed else 0

    def clearAllLargeImageCaches(self, _value: bool = False) -> int:
        entries = list_large_image_cache_entries()
        if not entries:
            if hasattr(self, "status"):
                self.status(self.tr("No large image caches are present"))
            return 0
        answer = QtWidgets.QMessageBox.question(
            self,
            self.tr("Clear All Large Image Caches"),
            self.tr("Delete %d optimized TIFF cache file(s) from %s?")
            % (len(entries), str(large_image_cache_root())),
        )
        if answer != QtWidgets.QMessageBox.Yes:
            return 0
        removed = clear_all_large_image_caches()
        if isinstance(getattr(self, "otherData", None), dict):
            large_info = dict(self.otherData.get("large_image") or {})
            large_info.pop("optimized_cache_path", None)
            self.otherData["large_image"] = large_info
        self._reloadCurrentLargeImageFromSource()
        if hasattr(self, "status"):
            self.status(
                self.tr("Cleared %d optimized TIFF cache file(s)") % int(removed)
            )
        if removed and hasattr(self, "setDirty"):
            self.setDirty()
        return int(removed)

    def _activate_canvas_image_view(
        self,
        image: QtGui.QImage,
        *,
        preserve_shapes: bool = False,
        clear_large_image_view: bool = True,
    ) -> None:
        if not hasattr(self, "canvas") or self.canvas is None:
            return
        previous_backend = None
        if clear_large_image_view:
            previous_backend = getattr(self, "large_image_backend", None)
            self.large_image_backend = None
        self._active_image_view = "canvas"
        self.canvas.setEnabled(True)
        if clear_large_image_view and hasattr(self, "large_image_view"):
            self.large_image_view.clear()
        if previous_backend is not None:
            self._close_large_image_backend_safely(previous_backend)
        if hasattr(self, "_viewer_stack") and self._viewer_stack is not None:
            self._viewer_stack.setCurrentWidget(self.canvas)
        pixmap = QtGui.QPixmap.fromImage(image)
        self.canvas.loadPixmap(pixmap, clear_shapes=not bool(preserve_shapes))
        self._syncLargeImageDocument()

    def activateLargeImageCanvasEditMode(
        self, *, reason: str = "overlay editing"
    ) -> bool:
        if getattr(self, "_active_image_view", "canvas") != "tiled":
            return False
        image = getattr(self, "image", None)
        if image is None or image.isNull():
            return False
        self._large_image_surface_reason = str(reason or self.tr("editing"))
        self._activate_canvas_image_view(
            image,
            preserve_shapes=True,
            clear_large_image_view=False,
        )
        if hasattr(self.canvas, "setEditing"):
            self.canvas.setEditing(True)
        return True

    def _resolve_label_file_and_image_path(self, path: Path):
        image_path = path
        shapes = []
        loaded_label_file = None
        deferred_sidecar_label_path: Path | None = None
        self.labelFile = None
        self.otherData = {}
        initial_large_image_page = None

        if path.suffix.lower() == ".json":
            try:
                label_file = LabelFile(str(path))
            except LabelFileError as exc:
                self.errorMessage(self.tr("Load Error"), str(exc))
                return False, image_path, shapes, None, None, None
            self.labelFile = label_file
            loaded_label_file = label_file
            self.otherData = dict(getattr(label_file, "otherData", {}) or {})
            try:
                initial_large_image_page = int(
                    (getattr(label_file, "otherData", {}) or {})
                    .get("large_image_page", {})
                    .get("page_index", 0)
                )
            except Exception:
                logger.debug(
                    "Failed parsing initial large-image page index from %s",
                    path,
                    exc_info=True,
                )
                initial_large_image_page = None
            shapes = label_file.shapes
            image_rel = label_file.imagePath or ""
            if image_rel:
                image_path = (path.parent / image_rel).resolve()
        else:
            candidate = path.with_suffix(".json")
            if hasattr(self, "_getLabelFile"):
                try:
                    resolved = self._getLabelFile(str(path))
                    if resolved:
                        candidate = Path(str(resolved))
                except Exception:
                    logger.debug(
                        "Failed resolving label file path for %s via _getLabelFile",
                        path,
                        exc_info=True,
                    )
                    candidate = path.with_suffix(".json")
            if candidate.exists():
                if bool(is_large_tiff_path(path)):
                    deferred_sidecar_label_path = candidate
                else:
                    try:
                        label_file = LabelFile(str(candidate))
                        self.labelFile = label_file
                        loaded_label_file = label_file
                        self.otherData = dict(
                            getattr(label_file, "otherData", {}) or {}
                        )
                        shapes = label_file.shapes
                    except Exception:
                        logger.debug(
                            "Failed loading sidecar LabelFile %s",
                            candidate,
                            exc_info=True,
                        )
                        shapes = []
            if not isinstance(getattr(self, "otherData", None), dict):
                self.otherData = {}

        return (
            True,
            image_path,
            shapes,
            loaded_label_file,
            deferred_sidecar_label_path,
            initial_large_image_page,
        )

    def _load_image_for_file(self, image_path: Path, loaded_label_file):
        backend_image_path = image_path
        if bool(is_large_tiff_path(image_path)):
            cached_large_image = resolve_fresh_optimized_large_image_path(image_path)
            if cached_large_image is not None:
                backend_image_path = cached_large_image
        is_large_tiff = bool(is_large_tiff_path(backend_image_path))

        image_result = None
        probed_large_image = None
        large_backend = None
        timings = {
            "open_backend_ms": 0.0,
            "backend_load_ms": 0.0,
            "fallback_load_ms": 0.0,
            "activate_tiled_ms": 0.0,
            "sidecar_json_ms": 0.0,
            "shape_apply_ms": 0.0,
        }
        if is_large_tiff and hasattr(self, "large_image_view"):
            try:
                phase_started = perf_counter()
                large_backend = open_large_image(backend_image_path)
                timings["open_backend_ms"] = (perf_counter() - phase_started) * 1000.0
                phase_started = perf_counter()
                image_result = large_backend.load()
                timings["backend_load_ms"] = (perf_counter() - phase_started) * 1000.0
                probed_large_image = image_result.metadata
            except Exception:
                logger.debug(
                    "Failed loading large-image backend for %s",
                    backend_image_path,
                    exc_info=True,
                )
                image_result = None
                large_backend = None
        if image_result is None:
            try:
                phase_started = perf_counter()
                image_result = load_image_with_backends(backend_image_path)
                timings["fallback_load_ms"] = (perf_counter() - phase_started) * 1000.0
            except Exception:
                logger.debug(
                    "Fallback image backend failed for %s",
                    backend_image_path,
                    exc_info=True,
                )
                image_result = None

        image = image_result.qimage if image_result is not None else QtGui.QImage()
        embedded_image_data = (
            getattr(loaded_label_file, "imageData", None)
            if loaded_label_file is not None
            else None
        )
        if image.isNull() and embedded_image_data:
            try:
                decoded = QtGui.QImage.fromData(embedded_image_data)
                if not decoded.isNull():
                    image = decoded
            except Exception:
                logger.debug(
                    "Failed decoding embedded imageData from LabelFile",
                    exc_info=True,
                )
                image = QtGui.QImage()
        return (
            image,
            embedded_image_data,
            image_result,
            probed_large_image,
            large_backend,
            backend_image_path,
            is_large_tiff,
            timings,
        )

    def _apply_large_image_metadata(
        self,
        image_path: Path,
        backend_image_path: Path,
        image_result,
        probed_large_image,
    ) -> None:
        if probed_large_image is None:
            probed_large_image = probe_large_image(backend_image_path)
        metadata = (
            image_result.metadata
            if image_result is not None and image_result.metadata is not None
            else probed_large_image
        )
        if metadata is None:
            return
        if not isinstance(self.otherData, dict):
            self.otherData = {}
        large_info = metadata.to_dict()
        if backend_image_path != image_path:
            large_info["optimized_cache_path"] = str(backend_image_path)
            large_info["source_path"] = str(image_path)
        self.otherData["large_image"] = large_info

    def _activate_loaded_image_viewer(
        self,
        image,
        image_path: Path,
        image_result,
        large_backend,
        is_large_tiff: bool,
        initial_large_image_page,
        shapes,
    ) -> tuple[bool, bool, float]:
        use_tiled_view = False
        handled_page_shapes = False
        activate_tiled_ms = 0.0
        if is_large_tiff and hasattr(self, "large_image_view"):
            try:
                preview_image = image if isinstance(image, QtGui.QImage) else None
                preview_size: tuple[int, int] | None = None
                if (
                    image_result is not None
                    and image_result.metadata is not None
                    and int(image_result.metadata.width or 0) > 0
                    and int(image_result.metadata.height or 0) > 0
                ):
                    preview_size = (
                        int(image_result.metadata.width),
                        int(image_result.metadata.height),
                    )
                phase_started = perf_counter()
                use_tiled_view = self._activate_tiled_image_view(
                    image_path,
                    backend=large_backend,
                    preview_image=preview_image,
                    content_size=preview_size,
                )
                activate_tiled_ms = (perf_counter() - phase_started) * 1000.0
            except Exception:
                logger.debug(
                    "Failed activating tiled large-image viewer for %s",
                    image_path,
                    exc_info=True,
                )
                self.large_image_backend = None
                use_tiled_view = False

        if not use_tiled_view:
            self._clear_large_image_stack_navigation()
            self.setLargeImageDocksActive(False)
            self._activate_canvas_image_view(image)
            if hasattr(self, "_restoreLabelImageOverlayFromState"):
                self._restoreLabelImageOverlayFromState()
            if hasattr(self, "_restoreRasterImageLayersFromState"):
                self._restoreRasterImageLayersFromState()
            return use_tiled_view, handled_page_shapes, activate_tiled_ms

        if large_backend is not None:
            self.setLargeImageDocksActive(True)
            if initial_large_image_page is not None and self._largeImageSupportsPages(
                large_backend
            ):
                try:
                    page_count = int(
                        getattr(large_backend, "get_page_count", lambda: 1)() or 1
                    )
                    if 0 <= int(initial_large_image_page) < page_count:
                        large_backend.set_page(int(initial_large_image_page))
                        self.large_image_view.set_backend(large_backend)
                except Exception as exc:
                    logger.debug(
                        "Failed restoring initial large-image page %s: %s",
                        initial_large_image_page,
                        exc,
                    )
            self._setup_large_image_stack_navigation(large_backend)
            if self._largeImageSupportsPages(large_backend) and hasattr(
                self, "_loadLargeImagePageAnnotations"
            ):
                handled_page_shapes = True
                self.frame_number = int(
                    getattr(large_backend, "get_current_page", lambda: 0)() or 0
                )
                self.num_frames = int(
                    getattr(large_backend, "get_page_count", lambda: 1)() or 1
                )
                self._loadLargeImagePageAnnotations(
                    self.frame_number,
                    fallback_shapes=shapes,
                    fallback_other_data=self.otherData,
                )
        return use_tiled_view, handled_page_shapes, activate_tiled_ms

    def _load_deferred_sidecar_label_file(
        self, deferred_sidecar_label_path: Path
    ) -> tuple[object | None, list, float]:
        try:
            phase_started = perf_counter()
            label_file = LabelFile(
                str(deferred_sidecar_label_path), is_video_frame=True
            )
            sidecar_json_ms = (perf_counter() - phase_started) * 1000.0
            self.labelFile = label_file
            merged_other_data = dict(getattr(self, "otherData", {}) or {})
            fresh_large_image = merged_other_data.get("large_image")
            merged_other_data.update(dict(getattr(label_file, "otherData", {}) or {}))
            if fresh_large_image is not None:
                merged_other_data["large_image"] = fresh_large_image
            self.otherData = merged_other_data
            return (
                label_file,
                list(getattr(label_file, "shapes", []) or []),
                sidecar_json_ms,
            )
        except Exception:
            logger.debug(
                "Failed loading deferred sidecar LabelFile %s",
                deferred_sidecar_label_path,
                exc_info=True,
            )
            return None, [], 0.0

    def _apply_loaded_shapes_to_canvas(
        self, shapes, *, handled_page_shapes: bool
    ) -> float:
        # AnnolidWindow.loadLabels expects LabelFile JSON dict payloads and
        # materializes Shape objects before forwarding to loadShapes.
        if handled_page_shapes:
            return 0.0
        if shapes and isinstance(shapes[0], dict) and hasattr(self, "loadLabels"):
            phase_started = perf_counter()
            self.loadLabels(shapes)
            return (perf_counter() - phase_started) * 1000.0
        if shapes and hasattr(self, "loadShapes"):
            phase_started = perf_counter()
            self.loadShapes(shapes, replace=True)
            return (perf_counter() - phase_started) * 1000.0
        if not shapes:
            phase_started = perf_counter()
            if hasattr(self, "labelList"):
                self.labelList.clear()
            uniq_list = getattr(self, "uniqLabelList", None)
            if uniq_list is not None and callable(getattr(uniq_list, "clear", None)):
                uniq_list.clear()
            self.canvas.shapes = []
            self.canvas.selectedShapes = []
            if hasattr(self.canvas, "selectedShapesCopy"):
                self.canvas.selectedShapesCopy = []
            if hasattr(self.canvas, "hShape"):
                self.canvas.hShape = None
            self.canvas.shapesBackups = [[]]
            self.canvas.shapesRedoBackups = []
            large_view = getattr(self, "large_image_view", None)
            if large_view is not None:
                if hasattr(large_view, "set_shapes"):
                    large_view.set_shapes([])
                if hasattr(large_view, "set_selected_shapes"):
                    large_view.set_selected_shapes([])
            if hasattr(self.canvas, "update"):
                self.canvas.update()
            if hasattr(self, "_sync_undo_redo_actions"):
                self._sync_undo_redo_actions()
            refresh_vector_dock = getattr(self, "_refreshVectorOverlayDock", None)
            if callable(refresh_vector_dock):
                try:
                    refresh_vector_dock()
                except Exception as exc:
                    logger.debug(
                        "Failed refreshing vector overlay dock on empty shapes: %s", exc
                    )
            return (perf_counter() - phase_started) * 1000.0
        return 0.0

    def _sync_loaded_file_flags_and_caption(self, loaded_label_file) -> None:
        active_img = str(getattr(self, "imagePath", "") or self.filename or "")
        if loaded_label_file is not None:
            if hasattr(self, "update_flags_from_file"):
                self.update_flags_from_file(loaded_label_file)
            loaded_caption = ""
            if hasattr(loaded_label_file, "get_caption"):
                try:
                    loaded_caption = str(loaded_label_file.get_caption() or "")
                except Exception:
                    logger.debug(
                        "Failed reading caption from loaded LabelFile",
                        exc_info=True,
                    )
                    loaded_caption = ""
            if hasattr(self.canvas, "setCaption"):
                self.canvas.setCaption(loaded_caption)
            if loaded_caption:
                if getattr(self, "caption_widget", None) is None and hasattr(
                    self, "openCaption"
                ):
                    self.openCaption()
                if getattr(self, "caption_widget", None) is not None:
                    self.caption_widget.set_caption(loaded_caption)
                    self.caption_widget.set_image_path(active_img)
            elif getattr(self, "caption_widget", None) is not None:
                self.caption_widget.set_caption("")
                self.caption_widget.set_image_path(active_img)
            return

        if hasattr(self.canvas, "setNegativeFrame"):
            self.canvas.setNegativeFrame(False)
        if hasattr(self.canvas, "setBehaviorText"):
            self.canvas.setBehaviorText(None)
        if hasattr(self.canvas, "setCaption"):
            self.canvas.setCaption(None)
        if getattr(self, "caption_widget", None) is not None:
            self.caption_widget.set_caption("")
            self.caption_widget.set_image_path(active_img)
        flags_ctrl = getattr(self, "flags_controller", None)
        if (
            flags_ctrl is not None
            and not getattr(self, "video_loader", None)
            and hasattr(flags_ctrl, "pinned_flags")
        ):
            flags_widget = getattr(self, "flag_widget", None)
            for flag_name in list(flags_ctrl.pinned_flags.keys()):
                flags_ctrl.pinned_flags[flag_name] = False
                if flags_widget is not None and hasattr(
                    flags_widget, "_update_row_value"
                ):
                    flags_widget._update_row_value(flag_name, False)

    def _finalize_loaded_file_ui(
        self,
        image_path: Path,
        backend_image_path: Path,
        image_result,
        is_large_tiff: bool,
        timings: dict[str, float],
        file_started_at: float,
    ) -> None:
        # Ensure image workflows (Open / Open Dir) activate toolbar actions.
        if hasattr(self, "toggleActions"):
            self.toggleActions(True)

        if (
            bool(is_large_tiff_path(image_path))
            and image_result is not None
            and image_result.metadata is not None
            and hasattr(self, "status")
        ):
            backend_name = str(image_result.metadata.backend_name or "image backend")
            hint = str(image_result.metadata.performance_hint or "").strip()
            message = self.tr("Opened large image with %s backend") % backend_name
            if hint:
                message = f"{message}. {hint}"
            self.status(message)
        if is_large_tiff:
            total_ms = (perf_counter() - file_started_at) * 1000.0
            logger.info(
                "window_base:loadFile: large_tiff path=%s backend_path=%s "
                "open_backend=%0.1fms backend_load=%0.1fms fallback_load=%0.1fms "
                "activate_tiled=%0.1fms sidecar_json=%0.1fms shape_apply=%0.1fms "
                "total=%0.1fms",
                str(image_path),
                str(backend_image_path),
                float(timings["open_backend_ms"]),
                float(timings["backend_load_ms"]),
                float(timings["fallback_load_ms"]),
                float(timings["activate_tiled_ms"]),
                float(timings["sidecar_json_ms"]),
                float(timings["shape_apply_ms"]),
                float(total_ms),
            )

        blind_alias = str(getattr(self, "_active_blind_alias", "") or "").strip()
        if blind_alias:
            self.setWindowTitle(f"Annolid — [BLINDED] {blind_alias}")
        else:
            self.setWindowTitle(f"Annolid - {osp.basename(self.filename)}")
        try:
            matches = self.fileListWidget.findItems(
                self.filename, QtCore.Qt.MatchExactly
            )
            if matches:
                blocker = QtCore.QSignalBlocker(self.fileListWidget)
                try:
                    self.fileListWidget.setCurrentItem(matches[0])
                finally:
                    del blocker
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed syncing fileListWidget selection on load: %s", exc)

        # A freshly loaded file is the new baseline; only user edits should
        # mark it dirty afterwards.
        if hasattr(self, "setClean"):
            self.setClean()

    def loadFile(self, filename: str) -> None:
        file_started_at = perf_counter()
        path = Path(filename)
        if not path.exists():
            self.errorMessage(
                self.tr("File Error"), self.tr("Missing file: %s") % filename
            )
            return

        cancel_vis = getattr(self, "_cancel_pending_shape_visibility_apply", None)
        if callable(cancel_vis):
            cancel_vis()

        if getattr(self, "_pose_schema", None) is None and hasattr(
            self, "_auto_load_pose_schema_from_dir"
        ):
            try:
                self._auto_load_pose_schema_from_dir(path.parent, overwrite=False)
            except Exception as exc:
                logger.debug(
                    "Failed auto-loading pose schema from %s: %s", path.parent, exc
                )

        (
            ok,
            image_path,
            shapes,
            loaded_label_file,
            deferred_sidecar_label_path,
            initial_large_image_page,
        ) = self._resolve_label_file_and_image_path(path)
        if not ok:
            return

        (
            image,
            embedded_image_data,
            image_result,
            probed_large_image,
            large_backend,
            backend_image_path,
            is_large_tiff,
            timings,
        ) = self._load_image_for_file(image_path, loaded_label_file)
        if image.isNull():
            self.errorMessage(
                self.tr("Load Error"),
                self.tr("Failed to load image: %s") % str(image_path),
            )
            return

        self.image = image
        self.filename = str(path)
        self.imagePath = str(image_path)
        self.imageData = embedded_image_data if embedded_image_data else image
        reset_edit_state = getattr(self, "_reset_single_image_edit_state", None)
        if callable(reset_edit_state):
            reset_edit_state(clear_original=True)
        self._apply_large_image_metadata(
            image_path, backend_image_path, image_result, probed_large_image
        )

        if hasattr(self, "canvas") and self.canvas is not None:
            use_tiled_view, handled_page_shapes, timings["activate_tiled_ms"] = (
                self._activate_loaded_image_viewer(
                    image,
                    image_path,
                    image_result,
                    large_backend,
                    is_large_tiff,
                    initial_large_image_page,
                    shapes,
                )
            )
            if (
                deferred_sidecar_label_path is not None
                and deferred_sidecar_label_path.exists()
                and not handled_page_shapes
            ):
                loaded_sidecar, shapes, timings["sidecar_json_ms"] = (
                    self._load_deferred_sidecar_label_file(deferred_sidecar_label_path)
                )
                if loaded_sidecar is not None:
                    loaded_label_file = loaded_sidecar
            if use_tiled_view and large_backend is not None:
                if hasattr(self, "_restoreLabelImageOverlayFromState"):
                    self._restoreLabelImageOverlayFromState()
                if hasattr(self, "_restoreBaseRasterImageVisibilityFromState"):
                    self._restoreBaseRasterImageVisibilityFromState()
                if hasattr(self, "_restoreRasterImageLayersFromState"):
                    self._restoreRasterImageLayersFromState()

            timings["shape_apply_ms"] = self._apply_loaded_shapes_to_canvas(
                shapes, handled_page_shapes=handled_page_shapes
            )
            if not handled_page_shapes:
                self._sync_loaded_file_flags_and_caption(loaded_label_file)
            self._syncLargeImageDocument()

        self._finalize_loaded_file_ui(
            image_path,
            backend_image_path,
            image_result,
            is_large_tiff,
            timings,
            file_started_at,
        )
        sync_edit_dock = getattr(self, "_sync_image_editing_dock_state", None)
        if callable(sync_edit_dock):
            sync_edit_dock()

    def _resolve_is_large_tiff_path(self):
        return is_large_tiff_path

    def closeFile(self, _value=False):
        return None


# Aliases kept so existing import sites can be migrated incrementally.
MainWindow = AnnolidWindowBase
ToolBar = AnnolidToolBar
LabelListWidgetItem = AnnolidLabelListItem


__all__ = [
    "AI_MODELS",
    "AnnolidLabelListItem",
    "AnnolidLabelListWidget",
    "AnnolidToolBar",
    "AnnolidToolButton",
    "AnnolidUniqLabelListWidget",
    "AnnolidWindowBase",
    "LARGE_IMAGE_CACHE_MAX_ENTRIES_KEY",
    "LARGE_IMAGE_CACHE_MAX_SIZE_GB_KEY",
    "LabelListWidgetItem",
    "MainWindow",
    "PY2",
    "QT4",
    "QT5",
    "ReorderableListWidget",
    "ToolBar",
    "WindowLayoutMixin",
    "WindowStateMixin",
    "__version__",
    "addActions",
    "format_tool_button_text",
    "logger",
    "newAction",
    "utils",
]
