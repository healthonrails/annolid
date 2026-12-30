"""Controller for training wizard launch, backend dispatch, and training dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from qtpy import QtCore, QtWidgets

from annolid.utils.logger import logger

__all__ = ["TrainingWizardController"]


class TrainingWizardController:
    """Coordinate guided training wizard launches and backend-specific training start."""

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        return str(tr_fn(text)) if callable(tr_fn) else text

    def _show_status(self, message: str, timeout_ms: int) -> None:
        status_bar_fn = getattr(self._window, "statusBar", None)
        if callable(status_bar_fn):
            bar = status_bar_fn()
            if bar is not None and hasattr(bar, "showMessage"):
                bar.showMessage(message, timeout_ms)

    def _parent_widget(self) -> Optional[QtWidgets.QWidget]:
        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def open_training_wizard(
        self,
        *,
        initial_weights: Optional[str] = None,
        initial_backend: Optional[str] = None,
        dataset_path: Optional[str] = None,
    ) -> None:
        """Open the training wizard for guided model training or few-shot fine-tuning."""
        from annolid.gui.training_launch import detect_project_training_dataset
        from annolid.gui.widgets.training_wizard import TrainingWizard

        win = self._window
        resolved_dataset = dataset_path or detect_project_training_dataset(win)

        wizard = TrainingWizard(
            dataset_path=resolved_dataset,
            initial_weights=initial_weights,
            initial_backend=initial_backend,
            parent=self._parent_widget(),
        )
        on_requested = getattr(
            win, "_on_training_requested", self.on_training_requested
        )
        wizard.training_requested.connect(on_requested)
        if hasattr(win, "open_colab_studio"):
            wizard.colab_requested.connect(
                lambda cfg: win.open_colab_studio(
                    initial_tab="train", training_config=cfg
                )
            )
        wizard.exec_()

    def on_training_requested(self, config: dict) -> None:
        """Handle training request from the wizard."""
        from annolid.gui.training_launch import normalize_training_backend

        win = self._window
        backend = normalize_training_backend(config.get("backend", "yolo"))

        dispatch = {
            "yolo": getattr(
                win,
                "_start_yolo_training_from_wizard",
                self.start_yolo_training_from_wizard,
            ),
            "fast_pose": getattr(
                win,
                "_start_fastpose_training_from_wizard",
                self.start_fastpose_training_from_wizard,
            ),
            "dino_kpseg": getattr(
                win,
                "_start_dino_training_from_wizard",
                self.start_dino_training_from_wizard,
            ),
            "keypoint_rcnn": getattr(
                win,
                "_start_keypoint_rcnn_training_from_wizard",
                self.start_keypoint_rcnn_training_from_wizard,
            ),
            "behavior_classifier": getattr(
                win,
                "_start_behavior_classifier_training_from_wizard",
                self.start_behavior_classifier_training_from_wizard,
            ),
            "tcn_behavior": getattr(
                win,
                "_start_tcn_behavior_training_from_wizard",
                self.start_tcn_behavior_training_from_wizard,
            ),
            "polygon_classifier": getattr(
                win,
                "_start_polygon_classifier_training_from_wizard",
                self.start_polygon_classifier_training_from_wizard,
            ),
            "maskrcnn": getattr(
                win,
                "_start_maskrcnn_training_from_wizard",
                self.start_maskrcnn_training_from_wizard,
            ),
        }
        starter = dispatch.get(backend)
        if starter is None:
            msg = self._tr("Unsupported training backend: %s") % str(backend)
            logger.warning("%s", msg)
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Unsupported Backend"),
                msg,
            )
            return
        started = starter(config)
        if started is False:
            return

        open_tb = bool(config.get("open_tensorboard"))
        if config.get("open_dashboard") or open_tb:
            open_dash = getattr(
                win, "_open_training_dashboard", self.open_training_dashboard
            )
            open_dash(
                initial_tab="tensorboard" if open_tb else "monitor",
                start_tensorboard=open_tb,
            )

    def start_yolo_training_from_wizard(self, config: dict) -> bool:
        """Start YOLO training with wizard configuration."""
        win = self._window
        try:
            from annolid.gui.widgets.yolo_training_ui_shared import (
                default_yolo_plots_enabled,
            )

            manager = (
                win.ensure_yolo_training_manager()
                if hasattr(win, "ensure_yolo_training_manager")
                else getattr(win, "yolo_training_manager", None)
            )
            if manager is None:
                return False

            selected_model = str(config.get("model") or "yolo11n-seg.pt").strip()
            selected_candidate = Path(selected_model).expanduser()
            if selected_candidate.is_file():
                model_path: Optional[str] = str(selected_candidate.resolve())
                yolo_model_file = selected_candidate.name
            else:
                model_path = None
                yolo_model_file = selected_model

            train_overrides: dict = {}
            for key in (
                "lr0",
                "lrf",
                "weight_decay",
                "patience",
                "close_mosaic",
                "optimizer",
                "cos_lr",
                "cache",
            ):
                if key in config and config[key] is not None:
                    train_overrides[key] = config[key]
            freeze_val = config.get("freeze")
            if freeze_val is not None and int(freeze_val) > 0:
                train_overrides["freeze"] = int(freeze_val)

            plots_val = (
                bool(config["plots"])
                if "plots" in config and config["plots"] is not None
                else default_yolo_plots_enabled()
            )
            resume_val = bool(config.get("resume", False))
            open_dash_val = bool(
                config.get("open_dashboard", True)
                or config.get("open_tensorboard", False)
            )

            started = bool(
                manager.start_training(
                    yolo_model_file=yolo_model_file,
                    model_path=model_path,
                    data_config_path=config.get("dataset_path"),
                    epochs=int(config.get("epochs", 100)),
                    image_size=int(config.get("imgsz", 640)),
                    batch_size=int(config.get("batch", 8)),
                    device=config.get("device", ""),
                    plots=plots_val,
                    train_overrides=train_overrides or None,
                    out_dir=config.get("output_dir"),
                    resume=resume_val,
                    open_dashboard=open_dash_val,
                )
            )
            if started:
                self._show_status(self._tr("YOLO training started"), 3000)
            return started
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                self._tr("Training Error"),
                self._tr("Failed to start training: %s") % str(e),
            )
            return False

    def start_dino_training_from_wizard(self, config: dict) -> bool:
        """Start DINO KPSEG training with wizard configuration."""
        win = self._window
        try:
            from annolid.segmentation.dino_kpseg import defaults as dino_defaults

            manager = (
                win.ensure_dino_kpseg_training_manager()
                if hasattr(win, "ensure_dino_kpseg_training_manager")
                else getattr(win, "dino_kpseg_training_manager", None)
            )
            if manager is None:
                return False
            started = bool(
                manager.start_training(
                    data_config_path=config.get("dataset_path"),
                    data_format=str(config.get("data_format", "auto") or "auto"),
                    out_dir=config.get("output_dir"),
                    model_name=config.get("model"),
                    short_side=config.get("short_side", dino_defaults.SHORT_SIDE),
                    layers=config.get("layers", dino_defaults.LAYERS),
                    radius_px=config.get("radius_px", dino_defaults.RADIUS_PX),
                    hidden_dim=config.get("hidden_dim", dino_defaults.HIDDEN_DIM),
                    lr=config.get("lr", dino_defaults.LR),
                    epochs=config.get("epochs", dino_defaults.EPOCHS),
                    batch_size=config.get("batch", dino_defaults.BATCH),
                    threshold=config.get("threshold", dino_defaults.THRESHOLD),
                    bce_type=config.get("bce_type", dino_defaults.BCE_TYPE),
                    focal_alpha=config.get("focal_alpha", dino_defaults.FOCAL_ALPHA),
                    focal_gamma=config.get("focal_gamma", dino_defaults.FOCAL_GAMMA),
                    device=config.get("device", ""),
                    cache_features=config.get("cache_features", True),
                    head_type=config.get("head_type", dino_defaults.HEAD_TYPE),
                    attn_heads=config.get("attn_heads", dino_defaults.ATTN_HEADS),
                    attn_layers=config.get("attn_layers", dino_defaults.ATTN_LAYERS),
                    obj_loss_weight=config.get(
                        "obj_loss_weight", dino_defaults.OBJ_LOSS_WEIGHT
                    ),
                    box_loss_weight=config.get(
                        "box_loss_weight", dino_defaults.BOX_LOSS_WEIGHT
                    ),
                    inst_loss_weight=config.get(
                        "inst_loss_weight", dino_defaults.INST_LOSS_WEIGHT
                    ),
                    multitask_aux_warmup_epochs=config.get(
                        "multitask_aux_warmup_epochs",
                        dino_defaults.MULTITASK_AUX_WARMUP_EPOCHS,
                    ),
                    freeze_bn=config.get("freeze_bn", None),
                )
            )
            if started:
                self._show_status(self._tr("DINO KPSEG training started"), 3000)
            return started
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self._parent_widget(),
                self._tr("Training Error"),
                self._tr("Failed to start training: %s") % str(e),
            )
            return False

    def start_maskrcnn_training_from_wizard(self, config: dict) -> bool:
        """Start Torchvision Mask R-CNN training with wizard configuration."""
        starter = getattr(
            self._window,
            "_start_rcnn_training_from_wizard",
            self.start_rcnn_training_from_wizard,
        )
        return bool(starter("maskrcnn", config))

    def start_keypoint_rcnn_training_from_wizard(self, config: dict) -> bool:
        """Start Torchvision Keypoint R-CNN training with wizard configuration."""
        starter = getattr(
            self._window,
            "_start_rcnn_training_from_wizard",
            self.start_rcnn_training_from_wizard,
        )
        return bool(starter("keypoint_rcnn", config))

    def start_rcnn_training_from_wizard(self, backend: str, config: dict) -> bool:
        """Delegate wizard Mask R-CNN / Keypoint R-CNN launches to the shared launcher."""
        launcher = getattr(self._window, "_launch_rcnn_training", None)
        if not callable(launcher):
            self._show_status(
                self._tr("Torchvision R-CNN training launcher is unavailable."), 5000
            )
            return False
        dataset_path = str(config.get("dataset_path") or "").strip()
        if not dataset_path:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Missing Dataset"),
                self._tr(
                    "Please select a COCO dataset folder before starting training."
                ),
            )
            return False
        return bool(
            launcher(
                backend=backend,
                dataset_path=dataset_path,
                out_dir=config.get("output_dir"),
                max_iterations=int(config.get("max_iterations", 2000)),
                batch_size=int(config.get("batch", 2)),
                weights=config.get("weights"),
                base_lr=config.get("base_lr"),
                score_threshold=config.get("score_threshold"),
                checkpoint_period=config.get("checkpoint_period"),
                model_arch=config.get("model_arch"),
            )
        )

    def start_fastpose_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard Annolid FastPose launches to the shared launcher."""
        launcher = getattr(self._window, "_launch_fastpose_training", None)
        if not callable(launcher):
            self._show_status(
                self._tr("FastPose training launcher is unavailable."), 5000
            )
            return False
        dataset_path = str(config.get("dataset_path") or "").strip()
        if not dataset_path:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Missing Dataset"),
                self._tr("Please select a pose dataset before starting training."),
            )
            return False
        preset_key = str(config.get("preset_key") or "").strip()
        extra_kw: dict = {}
        if preset_key and preset_key != "custom":
            extra_kw["preset"] = preset_key
        return bool(
            launcher(
                data_path=dataset_path,
                out_dir=config.get("output_dir"),
                backbone=str(config.get("backbone") or "resnet18"),
                variant=str(config.get("variant") or "small"),
                mode=str(config.get("mode") or "auto"),
                input_size=str(config.get("input_size") or "256"),
                epochs=int(config.get("epochs", 35)),
                batch_size=int(config.get("batch", 16)),
                lr=float(config.get("lr", 2.0e-3)),
                device=config.get("device", "auto"),
                pretrained=bool(config.get("pretrained", True)),
                export_onnx=bool(config.get("export_onnx", True)),
                seed=int(config.get("seed", 42)),
                pose_schema=config.get("pose_schema"),
                **extra_kw,
            )
        )

    def start_behavior_classifier_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard Behavior Classifier launches to the shared launcher."""
        launcher = getattr(self._window, "_launch_behavior_classifier_training", None)
        if not callable(launcher):
            self._show_status(
                self._tr("Behavior Classifier launcher is unavailable."), 5000
            )
            return False
        dataset_path = str(config.get("dataset_path") or "").strip()
        if not dataset_path:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Missing Dataset"),
                self._tr(
                    "Please select a labeled video folder before starting training."
                ),
            )
            return False
        return bool(
            launcher(
                video_folder=dataset_path,
                out_dir=config.get("output_dir"),
                feature_backbone=str(config.get("feature_backbone") or "dinov3"),
                epochs=int(config.get("epochs", 10)),
                batch_size=int(config.get("batch", 1)),
                learning_rate=float(config.get("learning_rate", 1e-3)),
                validation_split=float(config.get("validation_split", 0.2)),
                dinov3_model_name=config.get("dinov3_model_name"),
                unfreeze_dinov3=bool(config.get("unfreeze_dinov3", False)),
                transformer_dim=config.get("transformer_dim"),
                feature_dim=config.get("feature_dim"),
                device=config.get("device"),
            )
        )

    def start_tcn_behavior_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard TCN Behavior launches to the shared launcher."""
        launcher = getattr(self._window, "_launch_tcn_behavior_training", None)
        if not callable(launcher):
            self._show_status(self._tr("TCN Behavior launcher is unavailable."), 5000)
            return False
        dataset_path = str(config.get("dataset_path") or "").strip()
        if not dataset_path:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Missing Config"),
                self._tr(
                    "Please select a TCN behavior YAML config before starting training."
                ),
            )
            return False
        return bool(
            launcher(
                config_path=dataset_path,
                out_dir=config.get("output_dir"),
                checkpoint_name=str(config.get("checkpoint_name") or "best_model.pt"),
                epochs=config.get("epochs"),
                device=config.get("device"),
            )
        )

    def start_polygon_classifier_training_from_wizard(self, config: dict) -> bool:
        """Delegate wizard Polygon Classifier launches to the shared launcher."""
        launcher = getattr(self._window, "_launch_polygon_classifier_training", None)
        if not callable(launcher):
            self._show_status(
                self._tr("Polygon Classifier launcher is unavailable."), 5000
            )
            return False
        dataset_path = str(config.get("dataset_path") or "").strip()
        if not dataset_path:
            QtWidgets.QMessageBox.warning(
                self._parent_widget(),
                self._tr("Missing Input"),
                self._tr(
                    "Please select a polygon run_config.yaml or train feature CSV."
                ),
            )
            return False
        return bool(
            launcher(
                input_path=dataset_path,
                out_dir=config.get("output_dir"),
                model_type=str(config.get("model_type") or "tcn"),
                test_csv=config.get("test_csv"),
                run_name=str(config.get("run_name") or "exp"),
                num_epochs=config.get("epochs"),
                batch_size=config.get("batch"),
                learning_rate=config.get("learning_rate"),
                window_size=config.get("window_size"),
                hidden_dim=config.get("hidden_dim"),
                num_residual_blocks=config.get("num_residual_blocks"),
                kernel_size=config.get("kernel_size"),
                dropout=config.get("dropout"),
                device=config.get("device"),
            )
        )

    def open_training_dashboard(
        self,
        *,
        initial_tab: Optional[str] = None,
        run_dir: Optional[str | Path] = None,
        start_tensorboard: bool = False,
    ) -> None:
        """Open the unified Training Monitor & Visualization Dashboard."""
        win = self._window
        try:
            open_fn = getattr(win, "open_training_dashboard", None)
            if callable(open_fn):
                open_fn(
                    initial_tab=initial_tab,
                    run_dir=run_dir,
                    start_tensorboard=start_tensorboard,
                )
                return

            from annolid.gui.widgets.training_dashboard import TrainingDashboardDialog

            dialog = getattr(win, "_training_dashboard_dialog", None)
            if dialog is None:
                yolo_manager = (
                    win.ensure_yolo_training_manager()
                    if hasattr(win, "ensure_yolo_training_manager")
                    else getattr(win, "yolo_training_manager", None)
                )
                dino_manager = (
                    win.ensure_dino_kpseg_training_manager()
                    if hasattr(win, "ensure_dino_kpseg_training_manager")
                    else getattr(win, "dino_kpseg_training_manager", None)
                )
                dialog = TrainingDashboardDialog(
                    settings=getattr(win, "settings", None),
                    parent=self._parent_widget(),
                )
                if yolo_manager is not None:
                    dialog.dashboard.register_training_manager(yolo_manager)
                if dino_manager is not None:
                    dialog.dashboard.register_training_manager(dino_manager)
                dialog.finished.connect(
                    lambda *_: setattr(win, "_training_dashboard_dialog", None)
                )
                dialog.destroyed.connect(
                    lambda *_: setattr(win, "_training_dashboard_dialog", None)
                )
                win._training_dashboard_dialog = dialog

            dialog.show()
            dialog.setWindowState(dialog.windowState() & ~QtCore.Qt.WindowMinimized)
            dialog.raise_()
            dialog.activateWindow()
            QtWidgets.QApplication.processEvents()
            if run_dir is not None:
                dialog.dashboard.select_run_dir(run_dir)
            if initial_tab:
                dialog.dashboard.select_tab(initial_tab)
            if start_tensorboard:
                dialog.dashboard.start_tensorboard_for_current_scope(switch_to_tab=True)
        except Exception as e:
            logger.debug(f"Could not open training dashboard: {e}")
