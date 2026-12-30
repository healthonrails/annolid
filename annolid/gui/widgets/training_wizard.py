"""
Training Wizard - Streamlined model training workflow.

A QWizard-based interface that guides users through dataset selection,
backend choice, parameter configuration, and training launch with
integrated progress monitoring.

GUI goals (this patch):
- Modern, cohesive theme (single QSS)
- Clear dataset selection (YOLO vs COCO tabs, drag/drop, inline validation)
- Clickable backend “cards” with persistent selected styling
- Presets + tidy parameter forms
- Polished review screen + “Copy config” button
"""

from __future__ import annotations

import html as _html
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from qtpy import QtCore, QtGui, QtWidgets
from annolid.gui.qt_threads import safe_single_shot
from qtpy.QtCore import Qt, Signal

from annolid.gui.theme import is_dark_theme, semantic_color
from annolid.gui.training_launch import (
    BACKEND_DISPLAY_LABELS,
    inspect_behavior_video_folder,
    inspect_dino_dataset,
    inspect_fastpose_dataset,
    inspect_polygon_classifier_input,
    inspect_rcnn_dataset,
    inspect_tcn_behavior_config,
    normalize_training_backend,
)
from annolid.gui.widgets.training_wizard_common import (
    YOLO11_MODEL_SIZES as YOLO11_MODEL_SIZES,
    YOLO11_TASK_SUFFIXES as YOLO11_TASK_SUFFIXES,
    YOLO_SIZES as YOLO_SIZES,
    YOLO_TASKS as YOLO_TASKS,
    ClickableCard as ClickableCard,
    PathPicker as PathPicker,
    _AutoHeightStackedWidget as _AutoHeightStackedWidget,
    _compute_yolo_weight_name as _compute_yolo_weight_name,
    _default_yolo_weight_from_registry as _default_yolo_weight_from_registry,
    _header as _header,
    _try_select_registry_weight as _try_select_registry_weight,
    _yolo_weight_configs as _yolo_weight_configs,
)
from annolid.gui.widgets.training_wizard_params import (
    ConfigureParametersPage as ConfigureParametersPage,
)
from annolid.gui.widgets.yolo_training_ui_shared import (
    select_or_insert_yolo_weight,
    task_key_to_label,
)
from annolid.segmentation.dino_kpseg import defaults as dino_defaults

logger = logging.getLogger(__name__)


# ---------------------------
# Page 1: Dataset selection
# ---------------------------


class SelectDatasetPage(QtWidgets.QWizardPage):
    """Select YOLO data.yaml or COCO folder, with preview + validation."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Select Dataset")
        self.setSubTitle("")

        outer = QtWidgets.QVBoxLayout(self)
        outer.setSpacing(14)

        outer.addWidget(
            _header(
                "Dataset",
                "Pick a YOLO, COCO, LabelMe, Pose (SLEAP/DLC/video), or Behavior dataset. Drag & drop is supported.",
            )
        )

        source_group = QtWidgets.QGroupBox("Dataset Source")
        source_layout = QtWidgets.QVBoxLayout(source_group)

        self.source_tabs = QtWidgets.QTabWidget()
        self.source_tabs.setDocumentMode(True)

        # YOLO tab
        yolo_tab = QtWidgets.QWidget()
        yolo_l = QtWidgets.QVBoxLayout(yolo_tab)
        yolo_l.setSpacing(10)

        self.yolo_picker = PathPicker(
            "YOLO data.yaml or folder",
            "Select data.yaml or a YOLO dataset folder",
            mode="file",
            file_filter="YAML files (*.yaml *.yml);;All Files (*)",
            allow_folder_button=True,
        )
        self.yolo_picker.changed.connect(self._on_yolo_changed)
        yolo_l.addWidget(self.yolo_picker)

        hint = QtWidgets.QLabel(
            "Tip: Use the Dataset Export wizard if you need to generate a YOLO dataset."
        )
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        yolo_l.addWidget(hint)

        yolo_l.addStretch()
        self.source_tabs.addTab(yolo_tab, "YOLO")

        # COCO tab
        coco_tab = QtWidgets.QWidget()
        coco_l = QtWidgets.QVBoxLayout(coco_tab)
        coco_l.setSpacing(10)

        self.coco_picker = PathPicker(
            "COCO folder",
            "Folder containing train.json (and optionally val.json)",
            mode="dir",
        )
        self.coco_picker.changed.connect(self._on_coco_changed)
        coco_l.addWidget(self.coco_picker)

        hint2 = QtWidgets.QLabel("Expected files: train.json and (optional) val.json")
        hint2.setProperty("muted", True)
        hint2.setWordWrap(True)
        coco_l.addWidget(hint2)

        coco_l.addStretch()
        self.source_tabs.addTab(coco_tab, "COCO")

        # LabelMe tab (DinoKPSEG)
        labelme_tab = QtWidgets.QWidget()
        labelme_l = QtWidgets.QVBoxLayout(labelme_tab)
        labelme_l.setSpacing(10)

        self.labelme_picker = PathPicker(
            "LabelMe spec.yaml",
            "Select spec.yaml (LabelMe)",
            mode="file",
            file_filter="YAML files (*.yaml *.yml);;All Files (*)",
        )
        self.labelme_picker.changed.connect(self._on_labelme_changed)
        labelme_l.addWidget(self.labelme_picker)

        hint3 = QtWidgets.QLabel(
            "Spec must include kpt_shape and keypoint_names. Train/val can be dirs or JSONL."
        )
        hint3.setProperty("muted", True)
        hint3.setWordWrap(True)
        labelme_l.addWidget(hint3)

        labelme_l.addStretch()
        self.source_tabs.addTab(labelme_tab, "LabelMe")

        # Pose / Behavior tab (Annolid FastPose, Behavior Classifier, TCN, Polygon)
        general_tab = QtWidgets.QWidget()
        general_l = QtWidgets.QVBoxLayout(general_tab)
        general_l.setSpacing(10)

        self.general_picker = PathPicker(
            "Pose or Behavior source",
            "LabelMe dir, SLEAP .slp/.h5, DLC CSV/H5, video, behavior video folder, or TCN/Polygon YAML/CSV",
            mode="file",
            file_filter=(
                "Pose & Behavior (*.json *.slp *.h5 *.csv *.yaml *.yml *.mp4 *.avi *.mov);;All Files (*)"
            ),
            allow_folder_button=True,
        )
        self.general_picker.changed.connect(self._on_general_changed)
        general_l.addWidget(self.general_picker)

        hint4 = QtWidgets.QLabel(
            "Supports Annolid FastPose (LabelMe dir, COCO JSON, SLEAP, DLC, annotated video), "
            "Behavior Classifier (labeled video folder), TCN Behavior (YAML), and Polygon Classifier (YAML/CSV)."
        )
        hint4.setProperty("muted", True)
        hint4.setWordWrap(True)
        general_l.addWidget(hint4)

        general_l.addStretch()
        self.source_tabs.addTab(general_tab, "Pose && Behavior")

        source_layout.addWidget(self.source_tabs)
        # Connect after pickers/tabs are created to avoid triggering
        # validation before attributes exist during construction.
        self.source_tabs.currentChanged.connect(lambda _: self._validate_dataset())
        outer.addWidget(source_group)

        # Preview
        info_group = QtWidgets.QGroupBox("Preview")
        form = QtWidgets.QFormLayout(info_group)
        form.setLabelAlignment(Qt.AlignLeft)

        self.info_classes = QtWidgets.QLabel("—")
        self.info_classes.setProperty("muted", True)
        self.info_train = QtWidgets.QLabel("—")
        self.info_train.setProperty("muted", True)
        self.info_val = QtWidgets.QLabel("—")
        self.info_val.setProperty("muted", True)
        self.info_type = QtWidgets.QLabel("—")
        self.info_type.setProperty("muted", True)
        self.info_warnings = QtWidgets.QLabel("")
        self.info_warnings.setWordWrap(True)
        self.info_warnings.setVisible(False)

        form.addRow("Classes:", self.info_classes)
        form.addRow("Training images:", self.info_train)
        form.addRow("Validation images:", self.info_val)
        form.addRow("Task type:", self.info_type)
        form.addRow("Notes:", self.info_warnings)

        outer.addWidget(info_group)

        # Bottom actions
        actions = QtWidgets.QHBoxLayout()
        actions.addStretch()
        self.create_dataset_btn = QtWidgets.QPushButton("Create Dataset…")
        self.create_dataset_btn.setToolTip("Open the Dataset Export wizard")
        self.create_dataset_btn.clicked.connect(self._open_dataset_wizard)
        actions.addWidget(self.create_dataset_btn)
        outer.addLayout(actions)

        outer.addStretch()

        self._validate_dataset()

    def _on_yolo_changed(self, _: str) -> None:
        # switching tabs shouldn’t keep stale status
        self._validate_dataset()

    def _on_coco_changed(self, _: str) -> None:
        self._validate_dataset()

    def _on_labelme_changed(self, _: str) -> None:
        self._validate_dataset()

    def _on_general_changed(self, _: str) -> None:
        self._validate_dataset()

    def _reset_preview(self) -> None:
        # Some signals may fire during construction before these widgets
        # are created; guard against AttributeError by checking presence.
        self._dataset_summary = None
        self._labelme_valid = False
        self._general_valid = False
        self._general_detected_backend: Optional[str] = None
        try:
            self.info_classes.setText("—")
            self.info_train.setText("—")
            self.info_val.setText("—")
            self.info_type.setText("—")
            if hasattr(self, "info_warnings"):
                self.info_warnings.setText("")
                self.info_warnings.setVisible(False)
        except AttributeError:
            return

    def _validate_dataset(self) -> None:
        self._reset_preview()
        dtype = self.get_dataset_type()

        if dtype == "yolo":
            raw_path = self.yolo_picker.path()
            p = Path(raw_path)
            if not raw_path:
                self.yolo_picker.setStatus("—", None)
            elif p.exists() and (p.is_file() or p.is_dir()):
                self._parse_yolo_yaml(p)
            else:
                self.yolo_picker.setStatus("Not found", False)

            if self.coco_picker.path():
                self.coco_picker.setStatus("—", None)
            if self.labelme_picker.path():
                self.labelme_picker.setStatus("—", None)
            if self.general_picker.path():
                self.general_picker.setStatus("—", None)

        elif dtype == "coco":
            raw_path = self.coco_picker.path()
            d = Path(raw_path)
            if not raw_path:
                self.coco_picker.setStatus("—", None)
            elif d.exists() and d.is_dir():
                self._parse_coco_dir(d)
            else:
                self.coco_picker.setStatus("Not found", False)

            if self.yolo_picker.path():
                self.yolo_picker.setStatus("—", None)
            if self.labelme_picker.path():
                self.labelme_picker.setStatus("—", None)
            if self.general_picker.path():
                self.general_picker.setStatus("—", None)

        elif dtype == "labelme":
            p = Path(self.labelme_picker.path())
            if not self.labelme_picker.path():
                self.labelme_picker.setStatus("—", None)
            elif p.exists() and p.is_file():
                self._parse_labelme_yaml(p)
            else:
                self.labelme_picker.setStatus("Not found", False)

            if self.yolo_picker.path():
                self.yolo_picker.setStatus("—", None)
            if self.coco_picker.path():
                self.coco_picker.setStatus("—", None)
            if self.general_picker.path():
                self.general_picker.setStatus("—", None)

        else:
            raw_path = self.general_picker.path()
            p = Path(raw_path)
            if not raw_path:
                self.general_picker.setStatus("—", None)
            elif p.exists():
                self._parse_general_source(p)
            else:
                self.general_picker.setStatus("Not found", False)

            if self.yolo_picker.path():
                self.yolo_picker.setStatus("—", None)
            if self.coco_picker.path():
                self.coco_picker.setStatus("—", None)
            if self.labelme_picker.path():
                self.labelme_picker.setStatus("—", None)

        self.completeChanged.emit()

    def _parse_general_source(self, path: Path) -> None:
        """Auto-detect Pose (FastPose) or Behavior (Video/TCN/Polygon) sources."""
        checks = [
            ("fast_pose", "Annolid FastPose", inspect_fastpose_dataset(path)),
            ("tcn_behavior", "TCN Behavior", inspect_tcn_behavior_config(path)),
            (
                "behavior_classifier",
                "Behavior Classifier",
                inspect_behavior_video_folder(path),
            ),
            (
                "polygon_classifier",
                "Polygon Classifier",
                inspect_polygon_classifier_input(path, require_test_csv=False),
            ),
        ]
        matched = next((entry for entry in checks if entry[2].is_valid), None)
        if matched is None:
            self._general_valid = False
            self._general_detected_backend = None
            self.general_picker.setStatus("Unrecognized", False)
            self.info_type.setText("—")
            if hasattr(self, "info_warnings"):
                self.info_warnings.setStyleSheet(
                    f"color: {semantic_color('warning', widget=self)}; font-size: 11px;"
                )
                self.info_warnings.setText(
                    "Could not recognize source as FastPose, Behavior video folder, TCN YAML, or Polygon CSV/YAML."
                )
                self.info_warnings.setVisible(True)
            return

        backend_key, label, res = matched
        self._general_valid = True
        self._general_detected_backend = backend_key
        self.general_picker.setStatus("OK ✓", True)
        names = list(res.keypoint_names or res.class_names)
        if names:
            preview = [str(n) for n in names[:6]]
            self.info_classes.setText(
                f"{len(names)}: {', '.join(preview)}{'…' if len(names) > 6 else ''}"
            )
        else:
            self.info_classes.setText("Auto-detected")
        self.info_train.setText(str(res.train_items) if res.train_items else "Auto")
        self.info_val.setText(str(res.val_items) if res.val_items else "Auto")
        self.info_type.setText(f"{label} ({res.format_kind})")
        if res.warnings and hasattr(self, "info_warnings"):
            self.info_warnings.setStyleSheet(
                f"color: {semantic_color('warning', widget=self)}; font-size: 11px;"
            )
            self.info_warnings.setText(" • ".join(res.warnings[:2]))
            self.info_warnings.setVisible(True)

    def _apply_dataset_summary_preview(
        self, summary: Any, picker: PathPicker, *, fallback_type: str
    ) -> None:
        self._dataset_summary = summary
        if summary.is_valid:
            picker.setStatus("OK ✓", True)
        else:
            issue = summary.issues[0] if summary.issues else "Invalid dataset"
            picker.setStatus(issue[:42], False)

        names = list(summary.class_names)
        if names:
            preview = [str(n) for n in names[:6]]
            self.info_classes.setText(
                f"{len(names)}: {', '.join(preview)}{'…' if len(names) > 6 else ''}"
            )
        else:
            self.info_classes.setText("—")

        self.info_train.setText(
            f"{summary.train_images} images" if summary.train_images else "—"
        )
        self.info_val.setText(
            f"{summary.val_images} images" if summary.val_images else "—"
        )
        task_label = (
            task_key_to_label(summary.task) if summary.task != "unknown" else None
        )
        if summary.kpt_shape:
            self.info_type.setText(
                f"{task_label or 'Pose Estimation'} ({summary.kpt_shape[0]} kpts)"
            )
        else:
            self.info_type.setText(task_label or fallback_type)

        if hasattr(self, "info_warnings"):
            messages = list(getattr(summary, "issues", ()) or ()) or list(
                getattr(summary, "warnings", ()) or ()
            )
            if messages:
                tone = "error" if not summary.is_valid else "warning"
                self.info_warnings.setStyleSheet(
                    f"color: {semantic_color(tone, widget=self)}; font-size: 11px;"
                )
                self.info_warnings.setText(" • ".join(str(m) for m in messages[:2]))
                self.info_warnings.setVisible(True)
            else:
                self.info_warnings.setText("")
                self.info_warnings.setVisible(False)

    def _parse_yolo_yaml(self, path: Path) -> None:
        try:
            from annolid.yolo.dataset_prep import inspect_yolo_dataset

            summary = inspect_yolo_dataset(path)
            self._apply_dataset_summary_preview(
                summary, self.yolo_picker, fallback_type="YOLO Detection"
            )
        except Exception as e:
            self.yolo_picker.setStatus("Invalid YAML", False)
            self.info_classes.setText(f"Error: {e}")

    def _parse_labelme_yaml(self, path: Path) -> None:
        try:
            import yaml

            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}

            if not isinstance(data, dict):
                self.labelme_picker.setStatus("Invalid YAML", False)
                self.info_classes.setText("Spec file must be a YAML mapping.")
                return

            keypoint_names = data.get("keypoint_names") or data.get("kpt_names") or []
            if isinstance(keypoint_names, dict):
                keypoint_names = list(keypoint_names.values())
            if not isinstance(keypoint_names, list):
                keypoint_names = [keypoint_names]
            preview = [str(n) for n in keypoint_names[:6]]
            self.info_classes.setText(
                f"{len(keypoint_names)}: {', '.join(preview)}{'…' if len(keypoint_names) > 6 else ''}"
                if keypoint_names
                else "—"
            )

            base = path.parent
            train_value = data.get("train")
            val_value = data.get("val")
            train_count = self._count_labelme_items(train_value, base)
            val_count = self._count_labelme_items(val_value, base)

            self.info_train.setText(str(train_count) if train_count else "—")
            self.info_val.setText(str(val_count) if val_count else "—")
            self.info_type.setText("Pose Estimation (LabelMe)")

            issues: List[str] = []
            if not data.get("kpt_shape"):
                issues.append("Missing required 'kpt_shape' in LabelMe spec.")
            if not keypoint_names:
                issues.append("Missing required 'keypoint_names' in LabelMe spec.")
            if issues:
                self._labelme_valid = False
                self.labelme_picker.setStatus(issues[0][:42], False)
                if hasattr(self, "info_warnings"):
                    self.info_warnings.setStyleSheet(
                        f"color: {semantic_color('error', widget=self)}; font-size: 11px;"
                    )
                    self.info_warnings.setText(" • ".join(issues))
                    self.info_warnings.setVisible(True)
            else:
                self._labelme_valid = True
                self.labelme_picker.setStatus("OK ✓", True)

        except Exception as e:
            self._labelme_valid = False
            self.labelme_picker.setStatus("Invalid YAML", False)
            self.info_classes.setText(f"Error: {e}")

    def _parse_coco_dir(self, path: Path) -> None:
        try:
            from annolid.yolo.dataset_prep import inspect_yolo_dataset

            summary = inspect_yolo_dataset(path)
            self._apply_dataset_summary_preview(
                summary,
                self.coco_picker,
                fallback_type="COCO Detection/Segmentation",
            )
        except Exception as e:
            self.coco_picker.setStatus("Invalid COCO", False)
            self.info_classes.setText(f"Error: {e}")

    def _count_images(self, path: Path) -> int:
        if not path.exists():
            return 0
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if path.is_file():
            return sum(
                1
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        return sum(1 for f in path.iterdir() if f.suffix.lower() in extensions)

    def _count_labelme_items(self, entry: object, base: Path) -> int:
        if not entry:
            return 0
        if isinstance(entry, (list, tuple)):
            return sum(self._count_labelme_items(item, base) for item in entry)
        try:
            raw = str(entry).strip()
        except Exception:
            return 0
        if not raw:
            return 0
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = base / p
        if not p.exists():
            return 0
        if p.is_dir():
            from annolid.infrastructure import iter_dual_source_frame_records

            count = 0
            for _vpath, _fnum, payload, _stat in iter_dual_source_frame_records(
                p, recursive=True
            ):
                if isinstance(payload, dict) and (
                    "shapes" in payload or "imagePath" in payload
                ):
                    count += 1
            return count
        if p.is_file():
            if p.name.endswith("_annotations.ndjson") or p.suffix.lower() == ".ndjson":
                from annolid.infrastructure import AnnotationStore

                return len(AnnotationStore(p).iter_records())
            if p.suffix.lower() in {".txt", ".list", ".jsonl"}:
                return sum(
                    1
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            if p.suffix.lower() == ".json":
                return 1
        return 0

    def _open_dataset_wizard(self) -> None:
        from annolid.gui.widgets.dataset_wizard import DatasetExportWizard

        wizard = DatasetExportWizard(parent=self)
        wizard.export_complete.connect(self._on_dataset_export_complete)
        wizard.exec_()

    def _on_dataset_export_complete(self, output_path: Path, format_type: str) -> None:
        """Handle dataset export completion by updating the matching dataset tab."""
        if format_type == "yolo":
            self.source_tabs.setCurrentIndex(0)
            data_yaml = output_path / "YOLO_dataset" / "data.yaml"
            if data_yaml.exists():
                self.yolo_picker.setPath(str(data_yaml))
            else:
                data_yaml = output_path / "data.yaml"
                if data_yaml.exists():
                    self.yolo_picker.setPath(str(data_yaml))
                else:
                    self.yolo_picker.setPath(str(output_path))

        elif format_type == "coco":
            self.source_tabs.setCurrentIndex(1)
            self.coco_picker.setPath(str(output_path))

        elif format_type == "jsonl":
            data_yaml = output_path / "YOLO_dataset" / "data.yaml"
            if not data_yaml.exists():
                data_yaml = output_path / "data.yaml"
            if data_yaml.exists():
                self.source_tabs.setCurrentIndex(0)
                self.yolo_picker.setPath(str(data_yaml))
            else:
                index_file = output_path / "dataset_index.jsonl"
                target_note = str(index_file if index_file.exists() else output_path)
                if hasattr(self, "info_warnings"):
                    self.info_warnings.setStyleSheet(
                        f"color: {semantic_color('warning', widget=self)}; font-size: 11px;"
                    )
                    self.info_warnings.setText(
                        f"JSONL index exported to {target_note}. "
                        "Use YOLO or COCO export to train YOLO, or reference this index in a LabelMe spec.yaml."
                    )
                    self.info_warnings.setVisible(True)

    def get_dataset_summary(self) -> Any:
        return getattr(self, "_dataset_summary", None)

    def isComplete(self) -> bool:
        p = self.get_dataset_path().strip()
        if not p:
            return False
        dtype = self.get_dataset_type()
        if dtype == "labelme":
            return (
                Path(p).exists()
                and Path(p).is_file()
                and bool(getattr(self, "_labelme_valid", False))
            )
        if dtype == "pose_behavior":
            return Path(p).exists() and bool(getattr(self, "_general_valid", False))
        summary = getattr(self, "_dataset_summary", None)
        if summary is not None:
            return bool(summary.is_valid)
        if dtype == "yolo":
            return Path(p).exists() and (Path(p).is_file() or Path(p).is_dir())
        d = Path(p)
        return (
            d.exists()
            and d.is_dir()
            and (
                (d / "train.json").exists()
                or (d / "annotations" / "train.json").exists()
                or (d / "annotations" / "instances_train.json").exists()
                or (d / "annotations" / "person_keypoints_train.json").exists()
                or (d / "train" / "annotations.json").exists()
            )
        )

    def get_dataset_path(self) -> str:
        dtype = self.get_dataset_type()
        if dtype == "yolo":
            return self.yolo_picker.path()
        if dtype == "labelme":
            return self.labelme_picker.path()
        if dtype == "pose_behavior":
            return self.general_picker.path()
        return self.coco_picker.path()

    def get_dataset_type(self) -> str:
        idx = self.source_tabs.currentIndex()
        if idx == 0:
            return "yolo"
        if idx == 1:
            return "coco"
        if idx == 2:
            return "labelme"
        return "pose_behavior"


# ---------------------------
# Page 2: Backend selection
# ---------------------------


class SelectBackendPage(QtWidgets.QWizardPage):
    """Choose training backend."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Choose Backend")
        self.setSubTitle("")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(14)

        layout.addWidget(
            _header(
                "Training Backend",
                "Pick a training engine. YOLO is the default for most workflows.",
            )
        )

        self.recommendation_banner = QtWidgets.QLabel("")
        self.recommendation_banner.setWordWrap(True)
        self.recommendation_banner.setVisible(False)
        layout.addWidget(self.recommendation_banner)

        self.backend_group = QtWidgets.QButtonGroup(self)
        self.backend_cards: List[ClickableCard] = []
        self._user_selected_backend = False

        backends = [
            (
                "yolo",
                "YOLO (Ultralytics)",
                "Fast, strong default for detection / segmentation / pose. Great for production + real-time.",
                [
                    "Detection",
                    "Segmentation",
                    "Pose",
                    "Fast training",
                    "Real-time inference",
                ],
                True,
            ),
            (
                "fast_pose",
                "Annolid FastPose",
                "High-speed sub-pixel single- and multi-animal pose estimation (SimCC/DSNT + CenterPose) with fused ONNX export.",
                [
                    "Sub-pixel pose",
                    "100+ FPS CPU/ONNX",
                    "LabelMe / COCO / SLEAP / DLC / Video",
                ],
                False,
            ),
            (
                "dino_kpseg",
                "DINO KPSEG",
                "Self-supervised keypoint discovery using frozen DINO features. Excellent for limited labels / few-shot pose.",
                ["Keypoints", "Few-shot", "YOLO / LabelMe / COCO"],
                False,
            ),
            (
                "maskrcnn",
                "Mask R-CNN (Torchvision)",
                "Torchvision ResNet-50 FPN instance segmentation baseline for COCO mask datasets (no Detectron2 build required).",
                ["Instance segmentation", "COCO train/valid", "Torchvision"],
                False,
            ),
            (
                "keypoint_rcnn",
                "Keypoint R-CNN (Torchvision)",
                "Torchvision ResNet-50 FPN multi-instance body keypoint detector for COCO keypoints datasets.",
                ["Multi-instance pose", "COCO keypoints", "Torchvision"],
                False,
            ),
            (
                "behavior_classifier",
                "Behavior Classifier (Video)",
                "Video-folder behavior classifier using DINOv3, ResNet-18, or CLIP backbones over labeled clip subfolders.",
                ["Video classification", "DINOv3 / ResNet-18 / CLIP", "Class folders"],
                False,
            ),
            (
                "tcn_behavior",
                "TCN Behavior (Pose/CSV)",
                "Frame-level Temporal Convolutional Network for behavior classification from pose or tracking feature CSV sessions.",
                ["Temporal modeling", "Pose / feature CSV", "YAML session config"],
                False,
            ),
            (
                "polygon_classifier",
                "Polygon Classifier (Tracking)",
                "TCN or ConvNet behavior classifier trained on resampled Annolid polygon tracking feature CSVs or run YAML.",
                ["Polygon tracking", "TCN / ConvNet", "CSV / Run YAML"],
                False,
            ),
        ]

        cards_scroll = QtWidgets.QScrollArea(self)
        cards_scroll.setWidgetResizable(True)
        cards_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        cards_container = QtWidgets.QWidget(cards_scroll)
        cards_layout = QtWidgets.QVBoxLayout(cards_container)
        cards_layout.setContentsMargins(0, 0, 4, 0)
        cards_layout.setSpacing(10)
        self.backend_scroll_area = cards_scroll

        for i, (backend_id, title, desc, feats, recommended) in enumerate(backends):
            card, radio = self._make_backend_card(
                backend_id, title, desc, feats, recommended
            )
            self.backend_group.addButton(radio, i)
            self.backend_cards.append(card)
            cards_layout.addWidget(card)

        cards_layout.addStretch(1)
        cards_scroll.setWidget(cards_container)
        layout.addWidget(cards_scroll, 1)

        # Default selection: YOLO
        first_radio = self.backend_group.button(0)
        if first_radio:
            first_radio.setChecked(True)
        self.backend_group.buttonClicked.connect(
            lambda _btn: setattr(self, "_user_selected_backend", True)
        )

    def _make_backend_card(
        self,
        backend_id: str,
        title: str,
        description: str,
        features: List[str],
        recommended: bool,
    ) -> tuple[ClickableCard, QtWidgets.QRadioButton]:
        card = ClickableCard()
        root = QtWidgets.QVBoxLayout(card)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(6)

        # Header
        header = QtWidgets.QHBoxLayout()
        radio = QtWidgets.QRadioButton()
        radio.setObjectName(backend_id)
        header.addWidget(radio)

        title_lbl = QtWidgets.QLabel(title)
        title_lbl.setStyleSheet("font-size: 13pt; font-weight: 800;")
        header.addWidget(title_lbl)

        if recommended:
            badge = QtWidgets.QLabel("Recommended")
            badge.setStyleSheet("""
                background: #2B7FFF;
                color: white;
                padding: 2px 10px;
                border-radius: 10px;
                font-size: 10pt;
                font-weight: 800;
            """)
            header.addWidget(badge)

        header.addStretch()
        root.addLayout(header)

        # Description
        desc = QtWidgets.QLabel(description)
        desc.setWordWrap(True)
        desc.setProperty("muted", True)
        desc.setStyleSheet("margin-left: 26px;")
        root.addWidget(desc)

        # Features
        feats_lbl = QtWidgets.QLabel(" • ".join(features))
        feats_lbl.setWordWrap(True)
        feats_lbl.setProperty("muted", True)
        feats_lbl.setStyleSheet("margin-left: 26px;")
        root.addWidget(feats_lbl)

        # Card click selects radio; radio toggles card selected styling
        card.clicked.connect(radio.click)
        radio.toggled.connect(lambda on, c=card: c.setSelected(on))

        return card, radio

    def initializePage(self) -> None:
        wizard = self.wizard()
        if not isinstance(wizard, TrainingWizard):
            return
        ds_page = wizard.select_dataset_page
        ds_type = ds_page.get_dataset_type()
        ds_path = ds_page.get_dataset_path()
        summary = ds_page.get_dataset_summary()

        hint = ""
        tone = "accent"
        if ds_type == "labelme":
            if not getattr(self, "_user_selected_backend", False):
                if self.get_backend() not in {"dino_kpseg", "fast_pose"}:
                    self.set_backend("dino_kpseg", mark_user=False)
            hint = (
                "LabelMe spec detected — select DINO KPSEG or Annolid FastPose "
                "(other backends require YOLO or COCO format)."
            )
            tone = "warning"
        elif ds_type == "pose_behavior":
            detected = getattr(ds_page, "_general_detected_backend", None)
            if detected and not getattr(self, "_user_selected_backend", False):
                self.set_backend(detected, mark_user=False)
            if detected == "fast_pose":
                hint = (
                    "Pose dataset detected — Annolid FastPose is recommended for fast sub-pixel pose "
                    "with automatic ONNX export."
                )
            elif detected == "behavior_classifier":
                hint = "Labeled video folder detected — select Behavior Classifier (Video)."
            elif detected == "tcn_behavior":
                hint = "TCN session YAML detected — select TCN Behavior (Pose/CSV)."
            elif detected == "polygon_classifier":
                hint = "Polygon classifier config/CSV detected — select Polygon Classifier (Tracking)."
        else:
            if (
                not getattr(self, "_user_selected_backend", False)
                and self.get_backend() != "yolo"
            ):
                self.set_backend("yolo", mark_user=False)
            if summary is not None and getattr(summary, "kpt_shape", None):
                nkpt = summary.kpt_shape[0]
                hint = (
                    f"Pose dataset detected ({nkpt} keypoints) — YOLO Pose, Annolid FastPose (COCO/LabelMe), "
                    "DINO KPSEG, and Keypoint R-CNN all support keypoint training."
                )
            elif ds_type == "coco" and ds_path:
                rcnn_check = inspect_rcnn_dataset(ds_path, require_keypoints=False)
                if rcnn_check.is_valid:
                    hint = (
                        "COCO train/annotations.json layout detected — compatible with YOLO, "
                        "Annolid FastPose (with keypoints), Mask R-CNN, Keypoint R-CNN, and DINO KPSEG."
                    )
                else:
                    hint = (
                        "COCO folder detected — YOLO auto-converts all standard COCO layouts. "
                        "Torchvision R-CNN expects train/annotations.json."
                    )
            elif summary is not None and getattr(summary, "task", "") == "seg":
                hint = "Instance segmentation dataset detected — YOLO Segmentation is recommended."

        if hint:
            self.recommendation_banner.setStyleSheet(
                f"color: {semantic_color(tone, widget=self)}; font-size: 11px; padding: 2px 0;"
            )
            self.recommendation_banner.setText(hint)
            self.recommendation_banner.setVisible(True)
        else:
            self.recommendation_banner.setVisible(False)

    def validatePage(self) -> bool:
        wizard = self.wizard()
        if not isinstance(wizard, TrainingWizard):
            return True
        ds_page = wizard.select_dataset_page
        ds_type = ds_page.get_dataset_type()
        ds_path = ds_page.get_dataset_path().strip()
        backend = self.get_backend()

        if not ds_path:
            return True

        if ds_type == "labelme" and backend not in {"dino_kpseg", "fast_pose"}:
            QtWidgets.QMessageBox.warning(
                self,
                "Incompatible Dataset & Backend",
                "LabelMe spec files are supported by DINO KPSEG and Annolid FastPose.\n\n"
                "Select DINO KPSEG or Annolid FastPose here, or go back and choose a YOLO/COCO dataset.",
            )
            return False

        if backend == "fast_pose":
            res = inspect_fastpose_dataset(ds_path)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Dataset for Annolid FastPose",
                    "\n".join(res.issues)
                    + "\n\nSelect a LabelMe folder, COCO keypoints JSON/folder, SLEAP (.slp/.h5), "
                    "DLC CSV/H5, or annotated video.",
                )
                return False
            return True

        if backend == "behavior_classifier":
            res = inspect_behavior_video_folder(ds_path)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Dataset for Behavior Classifier",
                    "\n".join(res.issues),
                )
                return False
            return True

        if backend == "tcn_behavior":
            res = inspect_tcn_behavior_config(ds_path)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Config for TCN Behavior",
                    "\n".join(res.issues),
                )
                return False
            return True

        if backend == "yolo" and ds_type == "pose_behavior":
            try:
                from annolid.yolo.dataset_prep import inspect_yolo_dataset

                y_res = inspect_yolo_dataset(ds_path)
            except Exception:
                y_res = None
            if y_res is None or not y_res.is_valid:
                detected = getattr(ds_page, "_general_detected_backend", None)
                suggested = (
                    BACKEND_DISPLAY_LABELS.get(detected, "Annolid FastPose")
                    if detected
                    else "Annolid FastPose or a behavior classifier"
                )
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Dataset for YOLO",
                    f"The selected Pose / Behavior source is not a valid YOLO/COCO dataset.\n\n"
                    f"Select {suggested} here, or go back and choose a YOLO or COCO dataset.",
                )
                return False

        if backend == "polygon_classifier":
            res = inspect_polygon_classifier_input(ds_path, require_test_csv=False)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Input for Polygon Classifier",
                    "\n".join(res.issues),
                )
                return False
            return True

        if backend in {"maskrcnn", "keypoint_rcnn"}:
            res = inspect_rcnn_dataset(
                ds_path, require_keypoints=(backend == "keypoint_rcnn")
            )
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Dataset for Torchvision R-CNN",
                    "\n".join(res.issues)
                    + "\n\nSelect YOLO or go back and choose a COCO folder containing train/annotations.json.",
                )
                return False

        if backend == "dino_kpseg":
            fmt = (
                "labelme"
                if ds_type == "labelme"
                else ("coco" if ds_type == "coco" else "auto")
            )
            res = inspect_dino_dataset(ds_path, data_format=fmt)
            if not res.is_valid:
                QtWidgets.QMessageBox.warning(
                    self,
                    "Incompatible Dataset for DINO KPSEG",
                    "\n".join(res.issues)
                    + "\n\nChoose a pose/keypoint dataset or select YOLO / Mask R-CNN / Annolid FastPose instead.",
                )
                return False

        return True

    def get_backend(self) -> str:
        checked = self.backend_group.checkedButton()
        return checked.objectName() if checked else "yolo"

    def set_backend(self, backend: str, *, mark_user: bool = True) -> None:
        normalized = normalize_training_backend(backend)
        for button in self.backend_group.buttons():
            if button.objectName().lower() == normalized:
                button.setChecked(True)
                if mark_user:
                    self._user_selected_backend = True
                return


# ---------------------------
# Page 4: Review + launch
# ---------------------------


class TrainingSummaryPage(QtWidgets.QWizardPage):
    """Review configuration, choose monitoring options, then start training."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Review")
        self.setSubTitle("")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(14)

        layout.addWidget(
            _header("Review & Launch", "Double-check settings, then start training.")
        )

        self.summary_text = QtWidgets.QTextBrowser()
        self.summary_text.setOpenExternalLinks(False)
        self.summary_text.setMinimumHeight(260)
        layout.addWidget(self.summary_text)

        # Quick actions row
        quick = QtWidgets.QHBoxLayout()
        self.copy_btn = QtWidgets.QPushButton("Copy configuration")
        self.copy_btn.clicked.connect(self._copy_summary_text)
        quick.addWidget(self.copy_btn)

        self.preflight_btn = QtWidgets.QPushButton("Pre-Flight Dataset Check")
        self.preflight_btn.setToolTip(
            "Run dual-storage integrity, class balance, and split-leakage checks before training"
        )
        self.preflight_btn.clicked.connect(
            lambda _checked=False: self.run_preflight_check()
        )
        quick.addWidget(self.preflight_btn)

        self.fix_split_leakage_btn = QtWidgets.QPushButton("Fix Split Leakage…")
        self.fix_split_leakage_btn.setToolTip(
            "Open Leakage-Free Split prefilled with this dataset to separate overlapping video groups"
        )
        self.fix_split_leakage_btn.setVisible(False)
        self.fix_split_leakage_btn.clicked.connect(
            lambda _checked=False: self.open_leakage_split_dialog()
        )
        quick.addWidget(self.fix_split_leakage_btn)

        self.use_clean_split_btn = QtWidgets.QPushButton("Use Clean Split && Re-Check")
        self.use_clean_split_btn.setToolTip(
            "Switch this training wizard to the newly created leakage-free split and re-run pre-flight check"
        )
        self.use_clean_split_btn.setVisible(False)
        self.use_clean_split_btn.setEnabled(False)
        self.use_clean_split_btn.clicked.connect(self.apply_clean_split_and_recheck)
        quick.addWidget(self.use_clean_split_btn)

        self.colab_btn = QtWidgets.QPushButton("Run on Google Colab…")
        self.colab_btn.setToolTip(
            "Open Google Colab Studio prefilled with this training configuration"
        )
        self.colab_btn.clicked.connect(self._open_in_colab)
        quick.addWidget(self.colab_btn)

        quick.addStretch()
        layout.addLayout(quick)

        self.preflight_label = QtWidgets.QLabel("")
        self.preflight_label.setWordWrap(True)
        self.preflight_label.setVisible(False)
        layout.addWidget(self.preflight_label)
        self._preflight_task_manager = None
        self._owns_preflight_manager = False
        self._preflight_task_id: Optional[str] = None
        self._last_preflight_report = None
        self._last_preflight_target: Optional[str] = None
        self._last_preflight_dataset_raw: Optional[str] = None
        self._pending_clean_split: Optional[tuple[str, str]] = None
        self._preflight_closed = False

        options_group = QtWidgets.QGroupBox("Monitoring")
        options_layout = QtWidgets.QVBoxLayout(options_group)

        self.open_dashboard_check = QtWidgets.QCheckBox(
            "Open training dashboard to monitor progress"
        )
        self.open_dashboard_check.setChecked(True)
        options_layout.addWidget(self.open_dashboard_check)

        self.open_tensorboard_check = QtWidgets.QCheckBox(
            "Launch TensorBoard for visualization"
        )
        options_layout.addWidget(self.open_tensorboard_check)

        layout.addWidget(options_group)

        self.time_estimate = QtWidgets.QLabel(
            "Estimated time: varies with dataset size and hardware."
        )
        self.time_estimate.setProperty("muted", True)
        layout.addWidget(self.time_estimate)

        layout.addStretch()

    def _copy_summary_text(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.summary_text.toPlainText())
        self.copy_btn.setText("Copied ✓")
        safe_single_shot(
            self, 1800, lambda: self.copy_btn.setText("Copy configuration")
        )

    def _open_in_colab(self) -> None:
        wizard = self.wizard()
        if isinstance(wizard, TrainingWizard):
            wizard.request_colab_launch()

    @property
    def last_preflight_report(self):
        return self._last_preflight_report

    def _ensure_preflight_manager(self):
        if self._preflight_task_manager is not None:
            return self._preflight_task_manager
        wizard = self.wizard()
        host = wizard.parent() if wizard is not None else None
        ensure_fn = getattr(host, "ensure_background_task_manager", None)
        if callable(ensure_fn):
            self._preflight_task_manager = ensure_fn()
            self._owns_preflight_manager = False
        else:
            from annolid.gui.background_tasks import BackgroundTaskManager

            self._preflight_task_manager = BackgroundTaskManager(self)
            self._owns_preflight_manager = True
        return self._preflight_task_manager

    def run_preflight_check(
        self, dataset_path_override: Optional[str | Path] = None
    ) -> Optional[str]:
        """Run a non-blocking Project Doctor training-readiness audit on the selected dataset."""
        wizard = self.wizard()
        raw_path = (
            str(dataset_path_override).strip()
            if dataset_path_override is not None
            else (
                str(wizard.select_dataset_page.get_dataset_path() or "").strip()
                if isinstance(wizard, TrainingWizard)
                else ""
            )
        )
        if not raw_path:
            self.preflight_label.setText(
                "Pre-flight check: select a dataset path first."
            )
            self.preflight_label.setVisible(True)
            return None

        target = Path(raw_path).expanduser()
        if target.is_file() and target.suffix.lower() not in {".yaml", ".yml", ".json"}:
            target = target.parent
        self._last_preflight_target = str(target)
        self._last_preflight_dataset_raw = raw_path

        from annolid.services.project_doctor import run_project_doctor

        manager = self._ensure_preflight_manager()
        self._preflight_closed = False
        self.preflight_btn.setEnabled(False)
        self.fix_split_leakage_btn.setVisible(False)
        self.fix_split_leakage_btn.setEnabled(False)
        self.preflight_label.setText(
            f"Running pre-flight dataset check on {target.name}..."
        )
        self.preflight_label.setVisible(True)

        def _worker(cancel_event, report_progress):
            return run_project_doctor(
                target,
                fix=False,
                compact=False,
                training_ready=True,
                cancel_check=cancel_event.is_set,
                progress_cb=report_progress,
            )

        def _on_result(report) -> None:
            if self._preflight_closed:
                return
            self._last_preflight_report = report
            s = report.summary
            tr = s.get("training_readiness") or {}
            badge = "READY" if tr.get("ready") else "ATTENTION NEEDED"
            fmt_txt = str(tr.get("format") or "labelme").upper()
            ratio = tr.get("imbalance_ratio")
            ratio_txt = f"{ratio:.1f}x" if ratio is not None else "n/a"
            leak_groups = tr.get("split_leakage_groups") or []
            dup_stems = tr.get("split_duplicate_stems") or []
            leak_txt = (
                f", split_dups={len(dup_stems)}, leak_groups={len(leak_groups)}"
                if (dup_stems or leak_groups)
                else ""
            )
            top_msg = ""
            if report.issues:
                top_msg = f" Top issue: [{report.issues[0].severity.upper()}] {report.issues[0].message}"
            try:
                self.preflight_label.setText(
                    f"Pre-Flight [{badge}] ({fmt_txt}): labeled={tr.get('total_labeled_frames', 0)}, "
                    f"classes={tr.get('unique_labels', 0)}, "
                    f"source_groups={tr.get('source_group_count', 0)}, "
                    f"imbalance={ratio_txt}{leak_txt}, errors={s.get('error_count', 0)}, "
                    f"warnings={s.get('warning_count', 0)}.{top_msg}"
                )
                self.preflight_label.setVisible(True)
                has_leakage = bool(dup_stems or leak_groups)
                self.fix_split_leakage_btn.setVisible(has_leakage)
                self.fix_split_leakage_btn.setEnabled(has_leakage)
            except RuntimeError:
                pass

        def _on_error(err: str) -> None:
            if self._preflight_closed:
                return
            try:
                self.preflight_label.setText(f"Pre-flight check failed: {err}")
                self.preflight_label.setVisible(True)
                self.fix_split_leakage_btn.setVisible(False)
            except RuntimeError:
                pass

        def _on_finished(_rec) -> None:
            self._preflight_task_id = None
            if not self._preflight_closed:
                try:
                    self.preflight_btn.setEnabled(True)
                except RuntimeError:
                    pass

        self._preflight_task_id = manager.submit(
            f"Training Pre-Flight ({target.name})",
            _worker,
            category="doctor",
            on_result=_on_result,
            on_error=_on_error,
            on_finished=_on_finished,
        )
        return self._preflight_task_id

    def open_leakage_split_dialog(self):
        """Open AnnotationStorageToolsDialog on the Leakage-Free Split tab."""
        from annolid.gui.widgets.annotation_storage_tools_dialog import (
            AnnotationStorageToolsDialog,
        )

        dlg = AnnotationStorageToolsDialog(
            initial_path=self._last_preflight_target,
            initial_tab=3,
            task_manager=self._ensure_preflight_manager(),
            parent=self,
        )
        dlg.split_completed.connect(self._on_clean_split_completed)
        dlg.setModal(False)
        dlg.show()
        dlg.raise_()
        self._leakage_split_dialog = dlg
        return dlg

    def _on_clean_split_completed(self, clean_target: str, dataset_format: str) -> None:
        if self._preflight_closed or not clean_target:
            return
        self._pending_clean_split = (str(clean_target), str(dataset_format or ""))
        try:
            self.use_clean_split_btn.setVisible(True)
            self.use_clean_split_btn.setEnabled(True)
            self.preflight_label.setText(
                f"Clean split created at {clean_target} — click 'Use Clean Split & Re-Check' to switch and verify."
            )
            self.preflight_label.setVisible(True)
        except RuntimeError:
            pass

    def apply_clean_split_and_recheck(self) -> Optional[str]:
        """Switch wizard dataset selection to the clean split and re-run pre-flight check."""
        if not self._pending_clean_split:
            return None
        clean_target, dataset_format = self._pending_clean_split
        self._pending_clean_split = None
        self.use_clean_split_btn.setVisible(False)
        self.use_clean_split_btn.setEnabled(False)

        wizard = self.wizard()
        if isinstance(wizard, TrainingWizard):
            ds_page = wizard.select_dataset_page
            fmt = dataset_format.strip().lower()
            if fmt == "yolo":
                ds_page.source_tabs.setCurrentIndex(0)
                ds_page.yolo_picker.setPath(clean_target)
            elif fmt == "coco":
                ds_page.source_tabs.setCurrentIndex(1)
                ds_page.coco_picker.setPath(clean_target)
            else:
                ds_page.source_tabs.setCurrentIndex(3)
                ds_page.general_picker.setPath(clean_target)
            self.initializePage()
        return self.run_preflight_check(dataset_path_override=clean_target)

    def cleanup_preflight(self) -> None:
        self._preflight_closed = True
        if self._preflight_task_id and self._preflight_task_manager is not None:
            self._preflight_task_manager.cancel(self._preflight_task_id)
            self._preflight_task_id = None
        if self._owns_preflight_manager and self._preflight_task_manager is not None:
            self._preflight_task_manager.shutdown(wait_ms=1000)
            self._preflight_task_manager = None

    def initializePage(self) -> None:
        wizard = self.wizard()
        if not isinstance(wizard, TrainingWizard):
            return

        dataset_path = wizard.select_dataset_page.get_dataset_path()
        dataset_type = wizard.select_dataset_page.get_dataset_type()
        backend = wizard.select_backend_page.get_backend()
        config = wizard.configure_params_page.get_config()

        if (
            self._last_preflight_dataset_raw is not None
            and str(dataset_path or "").strip() != self._last_preflight_dataset_raw
        ):
            self._last_preflight_report = None
            self._last_preflight_target = None
            self._last_preflight_dataset_raw = None
            self._pending_clean_split = None
            self.preflight_label.setText("")
            self.preflight_label.setVisible(False)
            self.fix_split_leakage_btn.setVisible(False)
            self.fix_split_leakage_btn.setEnabled(False)
            self.use_clean_split_btn.setVisible(False)
            self.use_clean_split_btn.setEnabled(False)

        dark = is_dark_theme(self)
        card_bg = "#0D1218" if dark else "#F6F8FA"
        card_border = "#283241" if dark else "#D0D7DE"
        heading_fg = "#FFFFFF" if dark else "#111827"
        section_fg = "#CFE3FF" if dark else "#1D4ED8"
        key_fg = "#A7B3C2" if dark else "#5B6573"
        val_fg = "#E9EEF5" if dark else "#111827"

        # Build theme-aware review screen HTML
        def row(k: str, v: str) -> str:
            safe_k = _html.escape(str(k or ""), quote=True)
            safe_v = _html.escape(str(v or ""), quote=True)
            return f"""
            <tr>
              <td style="padding: 6px 10px; color:{key_fg}; width: 180px; font-weight:700;">{safe_k}</td>
              <td style="padding: 6px 10px; color:{val_fg}; font-weight:700;">{safe_v}</td>
            </tr>
            """

        ds_name = Path(dataset_path).name if dataset_path else "—"
        if dataset_type == "yolo":
            ds_kind = "YOLO"
        elif dataset_type == "labelme":
            ds_kind = "LabelMe"
        elif dataset_type == "pose_behavior":
            ds_kind = "Pose / Behavior"
        else:
            ds_kind = "COCO"
        bk = BACKEND_DISPLAY_LABELS.get(backend, backend)

        params_rows = []
        if backend == "yolo":
            mode_label = (
                "Resume interrupted run"
                if bool(config.get("resume", False))
                else "Fine-tune / Train"
            )
            params_rows += [
                row("Model", str(config.get("model", "yolo11n-seg.pt"))),
                row("Mode", mode_label),
                row("Preset", str(config.get("preset", "Balanced"))),
                row("Epochs", str(config.get("epochs", 100))),
                row("Batch", str(config.get("batch", 8))),
                row("Image size", str(config.get("imgsz", 640))),
                row("Device", str(config.get("device", "auto") or "auto")),
                row("LR (lr0)", str(config.get("lr0", 0.01))),
                row("Weight decay", str(config.get("weight_decay", 0.0005))),
                row("Patience", str(config.get("patience", 50))),
                row("Freeze layers", str(config.get("freeze", 0))),
                row("Optimizer", str(config.get("optimizer", "auto"))),
                row("Cosine LR", "Yes" if config.get("cos_lr", True) else "No"),
                row(
                    "Dataset cache",
                    "Disk"
                    if config.get("cache") == "disk"
                    else ("RAM" if config.get("cache", False) else "Off"),
                ),
                row("Plots", "Yes" if config.get("plots", False) else "No"),
            ]
        elif backend == "fast_pose":
            params_rows += [
                row("Backbone", str(config.get("backbone", "resnet18"))),
                row("Variant", str(config.get("variant", "small"))),
                row("Mode", str(config.get("mode", "auto"))),
                row("Input size", str(config.get("input_size", "256"))),
                row("Epochs", str(config.get("epochs", 35))),
                row("Batch", str(config.get("batch", 16))),
                row("Peak LR", str(config.get("lr", 2.0e-3))),
                row("Device", str(config.get("device", "auto") or "auto")),
                row(
                    "ImageNet pretrained",
                    "Yes" if config.get("pretrained", True) else "No",
                ),
                row(
                    "Export fused ONNX",
                    "Yes" if config.get("export_onnx", True) else "No",
                ),
            ]
            if config.get("pose_schema"):
                params_rows.append(row("Pose schema", str(config["pose_schema"])))
        elif backend == "behavior_classifier":
            params_rows += [
                row("Feature backbone", str(config.get("feature_backbone", "dinov3"))),
                row("Epochs", str(config.get("epochs", 10))),
                row("Batch", str(config.get("batch", 1))),
                row("Learning rate", str(config.get("learning_rate", 1e-3))),
                row("Validation split", str(config.get("validation_split", 0.2))),
                row("Device", str(config.get("device", "auto") or "auto")),
                row(
                    "Unfreeze DINOv3",
                    "Yes" if config.get("unfreeze_dinov3", False) else "No",
                ),
            ]
        elif backend == "tcn_behavior":
            params_rows += [
                row(
                    "Epochs",
                    str(config["epochs"])
                    if config.get("epochs")
                    else "From config YAML",
                ),
                row("Checkpoint", str(config.get("checkpoint_name", "best_model.pt"))),
                row("Device", str(config.get("device", "auto") or "auto")),
            ]
        elif backend == "polygon_classifier":
            params_rows += [
                row("Architecture", str(config.get("model_type", "tcn")).upper()),
                row(
                    "Epochs",
                    str(config["epochs"]) if config.get("epochs") else "Model default",
                ),
                row(
                    "Batch",
                    str(config["batch"]) if config.get("batch") else "Model default",
                ),
                row("Device", str(config.get("device", "auto") or "auto")),
            ]
            if config.get("test_csv"):
                params_rows.append(row("Test CSV", str(config["test_csv"])))
        elif backend == "dino_kpseg":
            freeze_bn_val = config.get("freeze_bn", None)
            if freeze_bn_val is None:
                freeze_bn_text = "Auto"
            else:
                freeze_bn_text = "Enabled" if bool(freeze_bn_val) else "Disabled"
            params_rows += [
                row("Model", str(config.get("model", "DINO"))),
                row("Device", str(config.get("device", "auto") or "auto")),
                row("Epochs", str(config.get("epochs", 210))),
                row("Batch", str(config.get("batch", 8))),
                row(
                    "Short side",
                    str(config.get("short_side", dino_defaults.SHORT_SIDE)),
                ),
                row("Layers", str(config.get("layers", dino_defaults.LAYERS))),
                row("LR", str(config.get("lr", 5e-4))),
                row("Freeze BN stats", freeze_bn_text),
                row("Radius (px)", str(config.get("radius_px", 6.0))),
                row("Head type", str(config.get("head_type", dino_defaults.HEAD_TYPE))),
                row(
                    "Hidden dim",
                    str(config.get("hidden_dim", dino_defaults.HIDDEN_DIM)),
                ),
                row(
                    "Relational heads",
                    str(config.get("attn_heads", dino_defaults.ATTN_HEADS)),
                ),
                row(
                    "Relational layers",
                    str(config.get("attn_layers", dino_defaults.ATTN_LAYERS)),
                ),
                row("BCE type", str(config.get("bce_type", dino_defaults.BCE_TYPE))),
                row("Dataset format", str(config.get("data_format", "auto"))),
            ]
        else:
            if backend == "maskrcnn":
                params_rows.append(
                    row("Backbone", str(config.get("model_arch", "resnet50_fpn_v2")))
                )
            params_rows += [
                row("Max iterations", str(config.get("max_iterations", 2000))),
                row("Batch", str(config.get("batch", 2))),
                row("Base LR", str(config.get("base_lr", 0.0025))),
                row("Score threshold", str(config.get("score_threshold", 0.15))),
                row("Checkpoint period", str(config.get("checkpoint_period", 1000))),
            ]
            if config.get("weights"):
                params_rows.append(row("Initial weights", str(config["weights"])))

        out_dir = config.get("output_dir") or "Default runs directory"

        html = f"""
        <div style="font-family: -apple-system, Segoe UI, Roboto, Arial;">
          <div style="margin-bottom: 10px;">
            <span style="font-size: 15pt; font-weight: 900; color: {heading_fg};">Configuration</span>
          </div>

          <div style="background:{card_bg}; border:1px solid {card_border}; border-radius:14px; padding:12px; margin-bottom:12px;">
            <div style="color:{section_fg}; font-weight:900; margin-bottom:8px;">Dataset</div>
            <table style="width:100%; border-collapse:collapse;">
              {row("Type", ds_kind)}
              {row("File/Folder", ds_name)}
            </table>
          </div>

          <div style="background:{card_bg}; border:1px solid {card_border}; border-radius:14px; padding:12px; margin-bottom:12px;">
            <div style="color:{section_fg}; font-weight:900; margin-bottom:8px;">Backend</div>
            <table style="width:100%; border-collapse:collapse;">
              {row("Training engine", bk)}
            </table>
          </div>

          <div style="background:{card_bg}; border:1px solid {card_border}; border-radius:14px; padding:12px; margin-bottom:12px;">
            <div style="color:{section_fg}; font-weight:900; margin-bottom:8px;">Parameters</div>
            <table style="width:100%; border-collapse:collapse;">
              {"".join(params_rows)}
            </table>
          </div>

          <div style="background:{card_bg}; border:1px solid {card_border}; border-radius:14px; padding:12px;">
            <div style="color:{section_fg}; font-weight:900; margin-bottom:8px;">Output</div>
            <table style="width:100%; border-collapse:collapse;">
              {row("Directory", str(out_dir))}
            </table>
          </div>
        </div>
        """

        self.summary_text.setHtml(html)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            if self.isVisible():
                self.initializePage()

    def should_open_dashboard(self) -> bool:
        return self.open_dashboard_check.isChecked()

    def should_open_tensorboard(self) -> bool:
        return self.open_tensorboard_check.isChecked()


# ---------------------------
# Main wizard
# ---------------------------


class TrainingWizard(QtWidgets.QWizard):
    """Main training wizard combining all pages."""

    training_requested = Signal(dict)  # config dict
    colab_requested = Signal(dict)  # config dict for Google Colab Studio

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        initial_weights: Optional[str] = None,
        initial_backend: Optional[str] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)

        # Theme application is handled at app startup/settings level.
        # The wizard should not apply themes directly.

        self.setWindowTitle("Training Wizard")
        self.setWizardStyle(QtWidgets.QWizard.ModernStyle)
        # Prevent Qt6 on macOS from probing CoreTypes.bundle via NSBundle when
        # BackgroundPixmap is unset (avoids NSInvalidArgumentException in headless/sandboxed runs).
        transparent_bg = QtGui.QPixmap(1, 1)
        transparent_bg.fill(QtCore.Qt.transparent)
        self.setPixmap(QtWidgets.QWizard.BackgroundPixmap, transparent_bg)
        self.setMinimumSize(860, 640)

        # Pages
        self.select_dataset_page = SelectDatasetPage()
        self.select_backend_page = SelectBackendPage()
        self.configure_params_page = ConfigureParametersPage()
        self.summary_page = TrainingSummaryPage()

        self.addPage(self.select_dataset_page)
        self.addPage(self.select_backend_page)
        self.addPage(self.configure_params_page)
        self.addPage(self.summary_page)

        # Prefill dataset if provided
        norm_initial_backend = (
            normalize_training_backend(initial_backend) if initial_backend else ""
        )
        if dataset_path:
            ds_candidate = Path(dataset_path).expanduser()
            if norm_initial_backend in {
                "fast_pose",
                "behavior_classifier",
                "tcn_behavior",
                "polygon_classifier",
            } or (
                ds_candidate.is_file()
                and ds_candidate.suffix.lower()
                in {".slp", ".h5", ".csv", ".mp4", ".avi", ".mov", ".mkv"}
            ):
                self.select_dataset_page.source_tabs.setCurrentIndex(3)
                self.select_dataset_page.general_picker.setPath(dataset_path)
            elif ds_candidate.is_file() and "labelme" in ds_candidate.name.lower():
                self.select_dataset_page.source_tabs.setCurrentIndex(2)
                self.select_dataset_page.labelme_picker.setPath(dataset_path)
            elif ds_candidate.is_dir() and not (ds_candidate / "data.yaml").is_file():
                if (ds_candidate / "train" / "annotations.json").is_file() or (
                    ds_candidate / "train.json"
                ).is_file():
                    self.select_dataset_page.source_tabs.setCurrentIndex(1)
                    self.select_dataset_page.coco_picker.setPath(dataset_path)
                else:
                    self.select_dataset_page.source_tabs.setCurrentIndex(3)
                    self.select_dataset_page.general_picker.setPath(dataset_path)
            else:
                self.select_dataset_page.source_tabs.setCurrentIndex(0)
                self.select_dataset_page.yolo_picker.setPath(dataset_path)

        # Prefill backend and starting checkpoint (e.g. from Pretrained Model Zoo)
        if initial_backend:
            self.select_backend_page.set_backend(initial_backend)
        if initial_weights and str(initial_weights).strip():
            weight_str = str(initial_weights).strip()
            backend_now = self.select_backend_page.get_backend()
            if backend_now == "yolo":
                select_or_insert_yolo_weight(
                    self.configure_params_page.yolo_weights_combo,
                    weight_str,
                )
                self.configure_params_page._on_yolo_preset_changed()
                if Path(weight_str).expanduser().is_file():
                    self.configure_params_page._apply_yolo_train_preset("small_dataset")
                    self.configure_params_page._yolo_preset_manually_set = True
                    self.configure_params_page._yolo_weights_locked = True
            elif backend_now in {"maskrcnn", "keypoint_rcnn"}:
                self.configure_params_page.rcnn_weights_edit.setText(weight_str)

        # Buttons
        self.setButtonText(QtWidgets.QWizard.FinishButton, "Start Training")
        self.setButtonText(QtWidgets.QWizard.NextButton, "Next →")
        self.setButtonText(QtWidgets.QWizard.BackButton, "← Back")

        # Make finish button look primary
        finish_btn = self.button(QtWidgets.QWizard.FinishButton)
        if finish_btn:
            finish_btn.setProperty("primary", True)
            finish_btn.style().unpolish(finish_btn)
            finish_btn.style().polish(finish_btn)

    def accept(self) -> None:
        config = self.configure_params_page.get_config()
        config["dataset_path"] = self.select_dataset_page.get_dataset_path()
        config["dataset_type"] = self.select_dataset_page.get_dataset_type()
        config["open_dashboard"] = self.summary_page.should_open_dashboard()
        config["open_tensorboard"] = self.summary_page.should_open_tensorboard()

        self.training_requested.emit(config)
        super().accept()

    def get_training_config(self) -> Dict[str, Any]:
        config = self.configure_params_page.get_config()
        config["dataset_path"] = self.select_dataset_page.get_dataset_path()
        config["dataset_type"] = self.select_dataset_page.get_dataset_type()
        return config

    def request_colab_launch(self) -> None:
        config = self.get_training_config()
        self.colab_requested.emit(config)
        self.reject()

    def done(self, result: int) -> None:
        self.summary_page.cleanup_preflight()
        super().done(result)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.summary_page.cleanup_preflight()
        super().closeEvent(event)
