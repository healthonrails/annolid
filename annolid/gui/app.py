from __future__ import annotations
# ruff: noqa: E402

# Enable CPU fallback for unsupported MPS ops
import os  # noqa

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # noqa
# Windows: mitigate OpenMP runtime conflicts (e.g. PyTorch + ONNX Runtime).
if os.name == "nt":  # noqa
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # noqa

import sys
from pathlib import Path
from annolid.infrastructure.runtime import (
    configure_qt_runtime,
)

try:
    configure_qt_runtime()
except Exception as exc:
    if sys.platform == "darwin":
        print(
            f"Warning: Failed to initialize Qt runtime config: {exc.__class__.__name__}: {exc}",
            file=sys.stderr,
        )

from qtpy import QtCore
from qtpy.QtCore import Signal
from qtpy import QtWidgets
from qtpy import QtGui
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.gui.window_base import (
    AnnolidWindowBase,
)
from annolid.gui.workers import (
    FlexibleWorker,
    LoadFrameThread,
)
from annolid.utils.logger import configure_logging, logger
from annolid.gui.widgets.canvas import Canvas
from annolid.domain import ProjectSchema
from annolid.gui.widgets.label_dialog import AnnolidLabelDialog
import atexit
import weakref
from annolid.gui.widgets.step_size_widget import StepSizeWidget
from annolid.gui.widgets.screen_shot import CanvasScreenshotWidget
from annolid.gui.widgets.pdf_import_widget import PdfImportWidget
from annolid.gui.features import (
    GuiFeatureDeps,
    ensure_ai_chat_manager,
    ensure_depth_manager,
    ensure_pdf_manager,
    ensure_realtime_manager,
    ensure_sam3d_manager,
    ensure_threejs_manager,
    ensure_web_manager,
    setup_annotation_feature,
    setup_frame_selection_feature,
    setup_search_feature,
    setup_timeline_feature,
    setup_zone_feature,
    setup_video_feature,
    setup_viewers_feature,
)

from annolid.annotation.pose_schema import PoseSchema
from annolid.features.dino_models import resolve_dino_model_id
from annolid.gui.model_manager import AIModelManager
from annolid.gui.models_registry import (
    PATCH_SIMILARITY_DEFAULT_MODEL,
    get_runtime_model_registry,
    validate_model_registry_entries,
)
from typing import Any, Dict, List, Optional, Set
from annolid.jobs.tracking_jobs import TrackingSegment

from annolid.tracking.configuration import CutieDinoTrackerConfig
from annolid.gui.behavior_controller import BehaviorController
from annolid.gui.keypoint_catalog import extract_labels_from_uniq_label_list
from annolid.gui.application import create_qapp
from annolid.gui.cli import parse_cli
from annolid.infrastructure.runtime import sanitize_qt_plugin_env
from annolid.gui.controllers.annotation_controller import AnnotationController
from annolid.gui.controllers.inference_controller import InferenceController
from annolid.gui.controllers.menu import MenuController
from annolid.gui.controllers.project_controller import ProjectController
from annolid.gui.controllers.tracking import TrackingController
from annolid.gui.controllers.tracking_data import TrackingDataController
from annolid.gui.controllers.video_controller import VideoController
from annolid.gui.managers import SettingsManager
from annolid.gui.mixins import (
    AnnolidWindowMixinBundle,
)
from annolid.gui.theme import apply_theme
from annolid.version import __version__


__appname__ = "Annolid"


class AnnolidWindow(AnnolidWindowMixinBundle, AnnolidWindowBase):
    """Annolid main window built on AnnolidWindowBase."""

    live_annolid_frame_updated = Signal(int, str)  # For modeless dialogs if any
    status_message_requested = Signal(str, int)

    def __init__(self, config=None):
        self.config = config
        tracker_cfg = dict((self.config or {}).get("tracker", {}) or {})
        tracker_fields = set(CutieDinoTrackerConfig.__dataclass_fields__)
        unsupported_tracker_keys = set(tracker_cfg.keys()) - tracker_fields
        if unsupported_tracker_keys:
            logger.warning(
                "Ignoring unsupported tracker config keys: %s",
                sorted(unsupported_tracker_keys),
            )
        tracker_kwargs = {k: v for k, v in tracker_cfg.items() if k in tracker_fields}
        self.tracker_runtime_config = CutieDinoTrackerConfig(**tracker_kwargs)
        super().__init__(config=self.config)
        from annolid.gui.runtime_installer import register_gui_capability_handler

        register_gui_capability_handler()
        self.status_message_requested.connect(self._show_status_message)

        # self.flag_dock.setVisible(True)
        self.flag_widget.close()
        self.flag_widget = None
        self.label_dock.setVisible(True)
        self.shape_dock.setVisible(True)
        self.file_dock.setVisible(True)
        self._other_docks_states: Dict[QtWidgets.QDockWidget, bool] = {}

        self.csv_thread = None
        self.csv_worker = None
        self._last_tracking_csv_path = None
        self._csv_conversion_queue = []
        self._prediction_stop_requested = False
        self.florence_dock: Optional[QtWidgets.QDockWidget] = None
        self.tracking_controller = TrackingController(self)
        feature_deps = GuiFeatureDeps(
            window=self,
            status_message=self.post_status_message,
        )
        self.feature_states: Dict[str, object] = {}

        self.feature_states["video"] = setup_video_feature(feature_deps)

        self.here = Path(__file__).resolve().parent
        self.settings_manager = SettingsManager("Annolid", "Annolid")
        self.settings = self.settings_manager.qt_settings
        self._initialize_dino_defaults()
        self._load_label_color_overrides_from_settings()
        ui_settings = self.settings_manager.get_ui_settings()
        pose_settings = self.settings_manager.get_pose_settings()
        self._agent_mode_enabled = bool(ui_settings.get("agent_mode", True))
        self._show_embedding_search = bool(
            ui_settings.get("show_embedding_search", False)
        )
        self._show_pose_edges = bool(pose_settings.get("show_edges", True))
        self._show_pose_bboxes = bool(pose_settings.get("show_bbox", True))
        self._save_pose_bbox = bool(pose_settings.get("save_bbox", True))
        self.annotation_controller = AnnotationController(parent=self)
        self.video_controller = VideoController(parent=self)
        self.inference_controller = InferenceController(parent=self)
        self.project_controller = ProjectController(parent=self)
        self._agent_run_config: Dict[str, Any] = {}
        self._agent_thread: Optional[QtCore.QThread] = None
        self._agent_worker: Optional[FlexibleWorker] = None
        self._agent_progress_dialog: Optional[QtWidgets.QProgressDialog] = None
        self._df = None
        self._df_deeplabcut = None
        self._df_deeplabcut_scorer = None
        self._df_deeplabcut_columns = None
        self._df_deeplabcut_bodyparts = None
        self._df_deeplabcut_animal_ids = None
        self._df_deeplabcut_multi_animal = False
        self.label_stats = {}
        self.shape_hash_ids = {}
        self._noSelectionSlot = False
        self.changed_json_stats = {}
        self._pred_res_folder_suffix = "_tracking_results_labelme"
        self.ai_model_manager = AIModelManager(
            parent=self,
            combo=self._selectAiModelComboBox,
            settings=self.settings,
            base_config=self._config,
            canvas_getter=lambda: getattr(self, "canvas", None),
        )
        self._validate_model_registry_startup()
        self.yolo_training_manager = None
        self.dino_kpseg_training_manager = None
        self._training_dashboard_dialog = None
        self.frame_number = 0
        self.video_loader = None
        self.video_file = None
        self.isPlaying = False
        self.event_type = None
        self._time_stamp = ""
        self.behavior_controller = BehaviorController(self._get_rgb_by_label)
        self.project_schema: Optional[ProjectSchema] = None
        self.project_schema_path: Optional[Path] = None
        self._pose_schema_path: Optional[str] = None
        self._pose_schema: Optional[PoseSchema] = None
        self.behavior_controller.configure_from_schema(self.project_schema)
        self.annotation_dir = None
        self.step_size = 1
        self.stepSizeWidget = StepSizeWidget(1)

        self.prev_shapes = None
        self.pred_worker = None
        self.video_processor = None
        self._active_subject_name: Optional[str] = None
        self._behavior_modifier_state: Dict[str, Set[str]] = {}
        self.zone_path = None
        self._display_zones_on_all_frames = bool(
            self.settings.value("zones/display_on_all_frames", True, type=bool)
        )
        # Initialize a flag to control thread termination
        self.stop_prediction_flag = False
        self.epsilon_for_polygon = 2.0
        self.automatic_pause_enabled = False
        self.t_max_value = 5
        self.use_cpu_only = False
        self.save_video_with_color_mask = False
        self.auto_recovery_missing_instances = True
        self.videomt_mask_threshold = 0.5
        self.videomt_logit_threshold = -2.0
        self.videomt_seed_iou_threshold = 0.01
        self.videomt_window = 8
        self.videomt_input_height = 0
        self.videomt_input_width = 0
        self.playButton = None
        self.saveButton = None
        # Create progress bar
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self._progress_bar_owner: Optional[str] = None

        self._current_video_defined_segments: List[TrackingSegment] = []
        self.menu_controller = MenuController(self)
        self.menu_controller.setup()

        # In-tree replacement for LabelMe's label dialog.
        self.labelDialog = AnnolidLabelDialog(parent=self, config=self._config)

        self.prediction_progress_watcher = None
        self.last_known_predicted_frame = -1  # Track the latest frame seen
        self.prediction_start_timestamp = 0.0
        self._prediction_progress_mark = None
        self._prediction_start_frame = None
        self._prediction_existing_store_frames = set()
        self._prediction_existing_json_frames = set()
        self._prediction_store_path = None
        self._prediction_store_baseline_size = 0
        self._prediction_appended_frames = set()
        self._follow_prediction_progress = True

        canvas_cfg = self._config.get("canvas") or {}
        self.canvas = self.labelList.canvas = Canvas(
            epsilon=self._config["epsilon"],
            double_click=canvas_cfg.get("double_click", "close"),
            num_backups=canvas_cfg.get("num_backups", 10),
            crosshair=canvas_cfg.get("crosshair"),
            allow_points_outside_image=bool(
                canvas_cfg.get("allow_points_outside_image", False)
            ),
            show_label_names=bool(canvas_cfg.get("show_label_names", True)),
            show_behavior_overlay=bool(canvas_cfg.get("show_behavior_overlay", True)),
            behavior_overlay_position=str(
                canvas_cfg.get("behavior_overlay_position", "top_left") or "top_left"
            ),
            sam=self._config["sam"],
        )
        if hasattr(self.canvas, "setBehaviorColorProvider"):
            self.canvas.setBehaviorColorProvider(self._get_rgb_by_label)
        if hasattr(self.behavior_controller, "add_change_listener") and hasattr(
            self, "_on_behavior_controller_changed"
        ):
            self.behavior_controller.add_change_listener(
                self._on_behavior_controller_changed
            )
        # Restore persisted Auto Save preference when the user previously toggled it
        # and no explicit override was passed via constructor config.
        if (
            not isinstance(self.config, dict) or "auto_save" not in self.config
        ) and self.settings.contains("app/auto_save"):
            saved_auto = bool(self.settings.value("app/auto_save", False, type=bool))
            self._config["auto_save"] = saved_auto
            if getattr(self.actions, "saveAuto", None) is not None:
                self.actions.saveAuto.blockSignals(True)
                try:
                    self.actions.saveAuto.setChecked(saved_auto)
                finally:
                    self.actions.saveAuto.blockSignals(False)
        try:
            self.canvas.setShowPoseEdges(self._show_pose_edges)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed applying initial pose edge display state: %s", exc)
        try:
            self.canvas.setShowPoseBBoxes(self._show_pose_bboxes)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed applying initial pose bbox display state: %s", exc)
        self.feature_states["viewers"] = setup_viewers_feature(feature_deps)
        if getattr(self, "large_image_view", None) is not None:
            if hasattr(self.large_image_view, "setAllowPointsOutsideImage"):
                self.large_image_view.setAllowPointsOutsideImage(
                    bool(canvas_cfg.get("allow_points_outside_image", False))
                )
            if hasattr(self.large_image_view, "setShowLabelNames"):
                self.large_image_view.setShowLabelNames(
                    bool(canvas_cfg.get("show_label_names", True))
                )
            if hasattr(self.large_image_view, "setShowBehaviorOverlay"):
                self.large_image_view.setShowBehaviorOverlay(
                    bool(canvas_cfg.get("show_behavior_overlay", True))
                )
            if hasattr(self.large_image_view, "setBehaviorOverlayPosition"):
                self.large_image_view.setBehaviorOverlayPosition(
                    str(
                        canvas_cfg.get("behavior_overlay_position", "top_left")
                        or "top_left"
                    )
                )
            if hasattr(self.large_image_view, "setBehaviorColorProvider"):
                self.large_image_view.setBehaviorColorProvider(self._get_rgb_by_label)
            if hasattr(self.canvas, "behaviorOverlayChanged"):
                self.canvas.behaviorOverlayChanged.connect(
                    self._sync_behavior_overlay_to_tiled_view
                )
        self.canvas.zoomRequest.connect(self.zoomRequest)

        self.canvas.scrollRequest.connect(self.scrollRequest)

        self.canvas.newShape.connect(self.newShape)
        self.canvas.shapeMoved.connect(self.setDirty)
        self.canvas.selectionChanged.connect(self.shapeSelectionChanged)
        self.canvas.selectionChanged.connect(self.large_image_view.set_selected_shapes)
        self.large_image_view.selectionChanged.connect(self._on_tiled_selection_changed)
        self.large_image_view.shapeMoved.connect(self.canvas.storeShapes)
        self.large_image_view.shapeMoved.connect(self.setDirty)
        self.large_image_view.newShape.connect(self.newShape)
        self.large_image_view.drawingPolygon.connect(self.toggleDrawingSensitive)
        self.large_image_view.vertexSelected.connect(
            self.actions.removePoint.setEnabled
        )
        self.canvas.drawingPolygon.connect(self.toggleDrawingSensitive)
        self.canvas.vertexSelected.connect(self.actions.removePoint.setEnabled)
        if (
            hasattr(self.canvas, "edgeSelected")
            and getattr(self.actions, "addPointToEdge", None) is not None
        ):
            self.canvas.edgeSelected.connect(self.actions.addPointToEdge.setEnabled)
        self._setup_label_list_connections()
        self._setup_file_list_connections()

        self.feature_states["annotation"] = setup_annotation_feature(feature_deps)
        self.feature_states["zones"] = setup_zone_feature(feature_deps)

        # Ensure all drawing/edit mode actions work without relying on LabelMe.
        self._setup_drawing_mode_actions()

        self.dino_controller = None

        self.tracking_data_controller = TrackingDataController(self)

        self._behavior_event_detail_dialog = None
        self.feature_states["search"] = setup_search_feature(feature_deps)
        self.feature_states["frame_selection"] = setup_frame_selection_feature(
            feature_deps
        )
        self._apply_agent_mode(self._agent_mode_enabled)
        self.feature_states["timeline"] = setup_timeline_feature(feature_deps)
        self.setCentralWidget(self._main_scroll_area)

        self.statusBar().showMessage(self.tr("%s started.") % __appname__)
        self.statusBar().show()
        self.setWindowTitle(__appname__)
        # Restore application settings.
        self.recentFiles = self.settings.value("recentFiles", []) or []
        position = self.settings.value("window/position", QtCore.QPoint(0, 0))
        size = self.settings.value("window/size", QtCore.QSize(1600, 900))
        if isinstance(position, QtCore.QPoint):
            self.move(position)
        if (
            isinstance(size, QtCore.QSize)
            and size.width() > 200
            and size.height() > 200
        ):
            self.resize(size)
        self._window_state_save_timer = QtCore.QTimer(self)
        self._window_state_save_timer.setSingleShot(True)
        self._window_state_save_timer.setInterval(300)
        self._window_state_save_timer.timeout.connect(self._persist_window_geometry)
        self._fit_window_applied_video_key: Optional[str] = None

        self.video_results_folder = None
        self.seekbar = None
        self.audio_widget = None
        self.audio_dock = None
        self._audio_loader = None
        self._suppress_audio_seek = False
        self.caption_widget = None

        self.frame_worker = configure_worker_thread_stack(QtCore.QThread())
        self.frame_loader = LoadFrameThread()
        self.seg_pred_thread = configure_worker_thread_stack(QtCore.QThread())
        self.seg_train_thread = configure_worker_thread_stack(QtCore.QThread())
        weak_self = weakref.ref(self)

        def _cleanup_from_weakref(*_args) -> None:
            win = weak_self()
            if win is not None:
                win.clean_up()

        self._atexit_cleanup_callback = _cleanup_from_weakref
        self.destroyed.connect(_cleanup_from_weakref)
        self.stepSizeWidget.valueChanged.connect(self.update_step_size)
        self.stepSizeWidget.predict_button.pressed.connect(self.predict_from_next_frame)
        atexit.register(_cleanup_from_weakref)
        # Callbacks:
        self.zoomWidget.valueChanged.connect(self.paintCanvas)

        # Prefer Cutie as the GUI default for the AI model dropdown.
        # This is a UX default only; users can pick a different model at runtime.
        self.ai_model_manager.initialize(default_selection="Cutie")

        self.canvas_screenshot_widget = CanvasScreenshotWidget(
            canvas=self.canvas, here=Path(__file__).resolve().parent
        )
        self.pdf_import_widget = PdfImportWidget(self)
        if hasattr(self, "setupVectorOverlayDock"):
            self.setupVectorOverlayDock()
        self._setup_canvas_screenshot_action()
        self._setup_open_pdf_action()
        self._setup_label_collection_action()
        self._setup_log_manager_action()
        self._setup_project_doctor_action()
        self._setup_annotation_diff_action()
        self._setup_compact_annotations_action()
        self._setup_annotation_storage_tools_action()
        self.setup_background_tasks_dock()

        self.populateModeActions()

        def _restore_last_file_if_alive() -> None:
            win = weak_self()
            if win is None or bool(getattr(win, "_cleanup_done", False)):
                return
            restore_prof = getattr(win, "restore_saved_workspace_profile", None)
            if callable(restore_prof):
                restore_prof()
            win._restore_last_worked_file_if_available()

        def _raise_initial_shape_dock(dock=self.shape_dock) -> None:
            win = weak_self()
            if win is None or bool(getattr(win, "_cleanup_done", False)):
                return
            try:
                dock.show()
                dock.raise_()
            except RuntimeError:
                return

        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(self, 0, _restore_last_file_if_alive)
        # Defer bot runtime boot to keep first paint and first interaction snappy.
        self._bot_autostart_timer: Optional[QtCore.QTimer] = None
        if self._should_autostart_annolid_bot():
            bot_timer = QtCore.QTimer(self)
            bot_timer.setSingleShot(True)
            bot_timer.timeout.connect(self._startup_annolid_bot)
            bot_timer.start(2500)
            self._bot_autostart_timer = bot_timer
        self._auto_update_timer: Optional[QtCore.QTimer] = None
        self._startup_update_worker = None
        if self._should_run_startup_auto_update_check():
            update_timer = QtCore.QTimer(self)
            update_timer.setSingleShot(True)
            update_timer.timeout.connect(self._startup_auto_update_check)
            update_timer.start(5000)
            self._auto_update_timer = update_timer
        QtCore.QTimer.singleShot(0, _raise_initial_shape_dock)
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            safe_single_shot(self, 1200, self._notify_recoverable_drafts_nonblocking)

    @QtCore.Slot(str, int)
    def _show_status_message(self, message: str, timeout: int = 4000) -> None:
        self.statusBar().showMessage(str(message or ""), int(timeout or 0))

    def post_status_message(self, message: str, timeout: int = 4000) -> None:
        self.status_message_requested.emit(str(message or ""), int(timeout or 0))

    def _on_tiled_selection_changed(self, selected_shapes) -> None:
        if bool(getattr(self, "_shape_visibility_apply_in_progress", False)):
            return
        try:
            self.canvas.selectShapes(selected_shapes)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed syncing tiled selection to canvas: %s", exc)

    def _setup_keypoint_sequence_quick_toggle(self) -> None:
        """Add quick toggle action (toolbar + shortcut) for keypoint sequencing."""
        shortcut = self._shortcut("toggle_keypoint_sequence") or "Ctrl+Shift+K"
        action = QtWidgets.QAction(self.tr("Keypoint Sequence"), self)
        action.setCheckable(True)
        action.setChecked(
            bool(self.keypoint_sequence_widget.enable_checkbox.isChecked())
        )
        action.setShortcut(QtGui.QKeySequence(shortcut))
        action.setStatusTip(
            self.tr("Enable/disable sequential keypoint labeling for point clicks")
        )
        action.setToolTip(
            self.tr("Toggle keypoint sequencer on/off (shortcut: %s)") % shortcut
        )
        action.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_DialogApplyButton))

        action.toggled.connect(self.keypoint_sequence_widget.enable_checkbox.setChecked)
        self.keypoint_sequence_widget.enable_checkbox.toggled.connect(action.setChecked)

        self.toggle_keypoint_sequence_action = action
        try:
            self.menus.view.addAction(action)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed adding keypoint sequence toggle to View menu: %s", exc)
        try:
            self.tools.add_stacked_action(
                action,
                "Keypoint\nSequence",
                width=58,
                min_height=68,
                icon_size=QtCore.QSize(32, 32),
            )
        except Exception:
            self.tools.addAction(action)

    def _setup_keypoint_sequence_label_sync(self) -> None:
        """Keep sequencer keypoints merged with Labels dock entries."""
        uniq = getattr(self, "uniqLabelList", None)
        if uniq is None:
            return
        try:
            model = uniq.model()
        except Exception:
            model = None
        if model is not None:
            try:
                model.rowsInserted.connect(
                    self._sync_keypoint_sequencer_from_labels_dock
                )
                model.rowsRemoved.connect(
                    self._sync_keypoint_sequencer_from_labels_dock
                )
                model.modelReset.connect(self._sync_keypoint_sequencer_from_labels_dock)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed connecting uniqLabelList model signals for keypoint sequencer: %s",
                    exc,
                )
        try:
            self._sync_keypoint_sequencer_from_labels_dock()
        except Exception as exc:
            logger.debug(
                "Failed initial keypoint sequencer sync from Labels dock: %s", exc
            )

    def _sync_keypoint_sequencer_from_labels_dock(self, *args) -> None:
        _ = args
        widget = getattr(self, "keypoint_sequence_widget", None)
        uniq = getattr(self, "uniqLabelList", None)
        if widget is None or uniq is None:
            return
        labels = extract_labels_from_uniq_label_list(uniq)
        if labels:
            widget.load_keypoints_from_labels(labels)

    @property
    def pose_schema_path(self) -> Optional[str]:
        return getattr(self, "_pose_schema_path", None)

    @pose_schema_path.setter
    def pose_schema_path(self, value: Optional[str | Path]) -> None:
        self._pose_schema_path = str(value) if value is not None else None

    def _on_keypoint_sequence_schema_changed(self, schema, schema_path: str) -> None:
        if schema is None:
            return
        self._pose_schema = schema
        if schema_path:
            self._pose_schema_path = str(schema_path)
        try:
            self.canvas.setPoseSchema(schema)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed applying pose schema to canvas: %s", exc)
        if schema_path:
            try:
                self._persist_pose_schema_to_project_schema(schema, str(schema_path))
            except Exception as exc:
                logger.debug("Failed persisting pose schema to project schema: %s", exc)

    def _validate_model_registry_startup(self) -> None:
        try:
            registry = get_runtime_model_registry(
                config=self._config,
                settings=self.settings,
            )
            is_valid, errors, warnings = validate_model_registry_entries(registry)
            for message in warnings:
                logger.info("Model registry notice: %s", message)
            if not is_valid:
                for message in errors:
                    logger.error("Model registry error: %s", message)
        except Exception as exc:
            logger.warning("Model registry startup validation failed: %s", exc)

    def ensure_pdf_manager(self):
        return ensure_pdf_manager(self)

    def ensure_web_manager(self):
        return ensure_web_manager(self)

    def ensure_threejs_manager(self):
        return ensure_threejs_manager(self)

    def ensure_depth_manager(self):
        return ensure_depth_manager(self)

    def ensure_sam3d_manager(self):
        return ensure_sam3d_manager(self)

    def ensure_realtime_manager(self):
        return ensure_realtime_manager(self)

    def ensure_ai_chat_manager(self):
        return ensure_ai_chat_manager(self)

    def ensure_dino_controller(self):
        controller = getattr(self, "dino_controller", None)
        if controller is not None:
            return controller
        from annolid.gui.controllers.dino import DinoController

        controller = DinoController(self)
        controller.initialize()
        self.dino_controller = controller
        return controller

    def _initialize_dino_defaults(self) -> None:
        self.patch_similarity_model = resolve_dino_model_id(
            self.settings.value(
                "patch_similarity/model", PATCH_SIMILARITY_DEFAULT_MODEL
            )
        )
        self.patch_similarity_alpha = float(
            self.settings.value("patch_similarity/alpha", 0.55)
        )
        self.patch_similarity_alpha = min(max(self.patch_similarity_alpha, 0.05), 1.0)
        self.pca_map_model = resolve_dino_model_id(
            self.settings.value(
                "pca_map/model",
                self.patch_similarity_model or PATCH_SIMILARITY_DEFAULT_MODEL,
            )
        )
        self.pca_map_alpha = float(self.settings.value("pca_map/alpha", 0.65))
        self.pca_map_alpha = min(max(self.pca_map_alpha, 0.05), 1.0)
        self.pca_map_clusters = int(self.settings.value("pca_map/clusters", 0))
        if self.pca_map_clusters < 0:
            self.pca_map_clusters = 0
        saved_cutie_override = (
            str(self.settings.value("cutie/weights_override", "") or "").strip() or None
        )
        configured_cutie_weights = getattr(
            self.tracker_runtime_config, "cutie_weights_path", None
        )
        self.cutie_weights_override = configured_cutie_weights or saved_cutie_override
        if configured_cutie_weights is None and saved_cutie_override is not None:
            self.tracker_runtime_config.cutie_weights_path = saved_cutie_override

    def ensure_yolo_training_manager(self):
        manager = getattr(self, "yolo_training_manager", None)
        if manager is not None:
            return manager
        from annolid.gui.yolo_training_manager import YOLOTrainingManager

        manager = YOLOTrainingManager(self)
        manager.training_started.connect(self._show_training_dashboard_for_training)
        self.yolo_training_manager = manager
        return manager

    def ensure_dino_kpseg_training_manager(self):
        manager = getattr(self, "dino_kpseg_training_manager", None)
        if manager is not None:
            return manager
        from annolid.gui.dino_kpseg_training_manager import DinoKPSEGTrainingManager

        manager = DinoKPSEGTrainingManager(self)
        manager.training_started.connect(self._show_training_dashboard_for_training)
        self.dino_kpseg_training_manager = manager
        return manager

    def _startup_annolid_bot(self) -> None:
        """Start Annolid Bot when the main window opens."""
        if not self._should_autostart_annolid_bot():
            logger.debug("Annolid Bot hidden background autostart skipped.")
            return
        try:
            manager = self.ensure_ai_chat_manager()
            manager.initialize_annolid_bot(start_visible=False)
            self.statusBar().showMessage(
                self.tr("Annolid Bot initializing in background."), 3000
            )
        except Exception as exc:
            logger.warning("Failed to auto-start Annolid Bot: %s", exc)

    def _should_autostart_annolid_bot(self) -> bool:
        """Return whether hidden Annolid Bot services should start at GUI launch."""
        if os.environ.get("ANNOLID_DISABLE_BOT_AUTOSTART"):
            return False
        if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("CI"):
            return False
        if not bool(getattr(self, "_agent_mode_enabled", True)):
            return False

        env_opt_in = str(os.environ.get("ANNOLID_ENABLE_BOT_AUTOSTART", "")).strip()
        if env_opt_in:
            return env_opt_in.lower() in {"1", "true", "yes", "on"}

        try:
            if self.settings.contains("ui/bot_autostart"):
                return bool(self.settings.value("ui/bot_autostart", False, type=bool))
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed reading ui/bot_autostart setting: %s", exc)

        # On Windows, hidden background channel startup can make the Qt GUI look
        # permanently busy during launch. Keep manual Bot opening available.
        if os.name == "nt":
            return False

        return True

    def _should_run_startup_auto_update_check(self) -> bool:
        """Return whether startup may check the auto-update policy in background."""
        if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("CI"):
            return False
        if os.environ.get("ANNOLID_DISABLE_AUTO_UPDATE_CHECK"):
            return False
        if str(os.environ.get("QT_QPA_PLATFORM") or "").strip().lower() == "offscreen":
            return False
        return True

    def _startup_auto_update_check(self) -> None:
        """Run a non-blocking update check on startup if enabled and due."""
        if not self._should_run_startup_auto_update_check():
            return
        if bool(getattr(self, "_cleanup_done", False)):
            return
        if self._startup_update_worker is not None:
            return
        try:
            from annolid.gui.widgets.update_dialog import StartupAutoUpdateWorker

            worker = StartupAutoUpdateWorker(project="annolid", parent=self)
            worker.update_found.connect(self._on_startup_update_found)
            worker.finished.connect(self._on_startup_update_worker_finished)
            self._startup_update_worker = worker
            worker.start()
        except Exception as exc:
            logger.debug("Skipped startup auto-update check: %s", exc)

    def _on_startup_update_found(self, payload: object) -> None:
        if bool(getattr(self, "_cleanup_done", False)):
            return
        if not isinstance(payload, dict):
            return
        target = str(payload.get("target_version") or "").strip()
        current = str(payload.get("current_version") or __version__).strip()
        if not target:
            return
        self.post_status_message(
            self.tr(
                "Annolid v%s is available (installed: v%s). "
                "Open Help → Check for Updates to update."
            )
            % (target, current),
            12000,
        )

    def _on_startup_update_worker_finished(self) -> None:
        worker = self._startup_update_worker
        self._startup_update_worker = None
        if worker is not None:
            worker.deleteLater()

    def _restore_last_worked_file_if_available(self) -> None:
        """Cache last worked file from settings; restore only after opening its folder."""
        # Keep automated tests deterministic; avoid opening user files in CI/test runs.
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        self._pending_last_worked_file = ""
        try:
            enabled = bool(
                self.settings.value("session/restore_last_worked_file", True, type=bool)
            )
        except Exception:
            enabled = True
        if not enabled:
            return
        try:
            last_file = str(
                self.settings.value("session/last_worked_file", "", type=str) or ""
            ).strip()
        except Exception:
            last_file = ""
        if not last_file:
            return
        last_path = Path(last_file).expanduser()
        if not last_path.exists() or not last_path.is_file():
            return
        self._pending_last_worked_file = str(last_path)

    def _pending_last_worked_file_for_directory(self, directory: str) -> str:
        """Return pending restore file if it is contained by the opened directory."""
        pending = str(getattr(self, "_pending_last_worked_file", "") or "").strip()
        if not pending:
            return ""
        pending_path = Path(pending).expanduser()
        if not pending_path.exists() or not pending_path.is_file():
            self._pending_last_worked_file = ""
            return ""
        try:
            dir_path = Path(directory).expanduser().resolve()
            pending_path.resolve().relative_to(dir_path)
        except Exception:
            return ""
        return str(pending_path)

    def _clear_pending_last_worked_file(self) -> None:
        self._pending_last_worked_file = ""

    def keyReleaseEvent(self, event: QtGui.QKeyEvent):
        return super().keyReleaseEvent(event)

    def set_unrelated_docks_visible(
        self, visible: bool, exclude: Optional[List[QtWidgets.QDockWidget]] = None
    ) -> None:
        """Hide all docks except excluded ones for distraction-free viewing."""
        if not visible:
            if getattr(self, "_hiding_unrelated_docks", False) or getattr(
                self, "_restoring_unrelated_docks", False
            ):
                return
            self._hiding_unrelated_docks = True
            try:
                # Only capture baseline states on the first hide so switching
                # between focus docks (e.g. Annolid Bot -> Image Editing) keeps
                # the user's original workspace restore snapshot intact.
                save_baseline = not self._other_docks_states
                for dock in self.findChildren(QtWidgets.QDockWidget):
                    if exclude and dock in exclude:
                        continue
                    if dock.isVisible():
                        if save_baseline:
                            self._other_docks_states[dock] = True
                        dock.hide()
            finally:
                self._hiding_unrelated_docks = False
        else:
            # Ignore re-entrant restore fired synchronously while a sibling
            # focus dock is actively hiding unrelated docks.
            if getattr(self, "_hiding_unrelated_docks", False):
                return
            # Restore previously hidden docks.
            restore_states = list(self._other_docks_states.items())
            # Clear first so re-entrant visibility changes can store fresh state
            # without being wiped after this restore pass.
            self._other_docks_states.clear()
            self._restoring_unrelated_docks = True
            try:
                for dock, was_visible in restore_states:
                    if was_visible:
                        try:
                            dock.show()
                            dock.raise_()
                        except (RuntimeError, Exception):
                            continue
            finally:
                self._restoring_unrelated_docks = False


def _open_launch_target(win: AnnolidWindow, target: str) -> None:
    """Open an initial video, image, or annotation directory passed on the CLI."""
    candidate = Path(str(target)).expanduser()
    if not candidate.exists():
        logger.warning("CLI launch target does not exist: %s", candidate)
        return
    resolved = str(candidate.resolve())
    if candidate.is_dir():
        win.importDirImages(resolved)
        return
    video_exts = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".flv",
        ".wmv",
        ".mpg",
        ".mpeg",
        ".m4v",
        ".webm",
    }
    if candidate.suffix.lower() in video_exts:
        win.openVideo(video_path=resolved)
    else:
        win.loadFile(resolved)


def main(argv=None, *, config=None, filename=None):
    """
    Launch the Annolid GUI.

    When ``config`` is provided (e.g., by a lightweight launcher), CLI parsing
    is skipped to avoid duplicate work.
    """
    launch_target = filename
    if config is None:
        config, namespace, version_requested = parse_cli(argv)
        if launch_target is None:
            launch_target = getattr(namespace, "filename", None)
    else:
        # Assume caller already decided whether to show version/help
        version_requested = False

    if version_requested:
        print(__version__)
        return 0

    try:
        configure_logging(enable_file_logging=True)
    except TypeError:
        configure_logging()

    # OpenCV may reset Qt plugin env vars during import; sanitize again right
    # before QApplication is constructed so Qt does not resolve cv2 plugins.
    sanitize_qt_plugin_env(os.environ)

    qt_args = sys.argv if argv is None else [sys.argv[0], *argv]
    app = create_qapp(qt_args)

    # Apply global theme preference only if user explicitly selected one.
    try:
        settings = QtCore.QSettings("Annolid", "Annolid")
        theme_choice = str(settings.value("ui/theme", "") or "")
        if theme_choice:
            apply_theme(app, theme_choice, refresh=False)
    except Exception as exc:
        logger.debug("Failed applying saved UI theme on startup: %s", exc)

    app.setApplicationName(__appname__)
    annolid_icon = QtGui.QIcon(
        str(Path(__file__).resolve().parent / "icons/icon_annolid.png")
    )
    app.setWindowIcon(annolid_icon)
    win = AnnolidWindow(config=config)
    about_to_quit_cb = getattr(win, "_atexit_cleanup_callback", None)
    if callable(about_to_quit_cb):
        try:
            app.aboutToQuit.connect(about_to_quit_cb)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed connecting aboutToQuit cleanup callback: %s", exc)
    logger.info("Qt config file: %s" % win.settings.fileName())

    win.show()
    win.raise_()
    if launch_target:
        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(win, 0, lambda: _open_launch_target(win, str(launch_target)))
    smoke_exit_raw = str(os.environ.get("ANNOLID_SMOKE_TEST_EXIT_MS", "") or "").strip()
    if smoke_exit_raw:
        try:
            smoke_exit_ms = max(0, int(smoke_exit_raw))
        except ValueError:
            smoke_exit_ms = 0
        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(app, smoke_exit_ms, app.quit)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
