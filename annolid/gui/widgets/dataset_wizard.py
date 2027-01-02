"""Dataset Export Wizard - Unified dataset export workflow.

A QWizard-based interface that consolidates COCO, YOLO, and JSONL export
workflows into a single streamlined experience with format selection,
split configuration, and preview capabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt, Signal

from annolid.gui.theme import is_dark_theme, semantic_color
from annolid.gui.widgets.file_audit_widget import FileAuditWidget
from annolid.services.project_workspace import is_non_annotation_json

logger = logging.getLogger(__name__)
_FRAME_SUFFIX_RE = re.compile(r"(\d+)$")


def _apply_label_tone(
    label: QtWidgets.QLabel,
    tone: str,
    *,
    extra: str = "",
) -> None:
    """Apply a contrast-safe semantic color and remember metadata for theme refreshes."""
    label.setProperty("_annolid_tone", tone)
    label.setProperty("_annolid_tone_extra", extra)
    color = semantic_color(tone, widget=label)
    suffix = f" {extra.strip()}" if extra and extra.strip() else ""
    qss = f"color: {color};{suffix}"
    if label.styleSheet() != qss:
        label.setStyleSheet(qss)


def _refresh_toned_labels(root: QtWidgets.QWidget) -> None:
    """Re-apply semantic tone styles to descendant labels after palette/theme changes."""
    for label in root.findChildren(QtWidgets.QLabel):
        tone = label.property("_annolid_tone")
        if tone:
            extra = label.property("_annolid_tone_extra") or ""
            _apply_label_tone(label, str(tone), extra=str(extra))


def _resolve_path_safe(raw: str | Path) -> Optional[Path]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return Path(text).expanduser().resolve()
    except OSError:
        return Path(text).expanduser()


def _validate_output_against_source(
    output_raw: str | Path,
    source_raw: str | Path,
) -> Tuple[bool, str, str]:
    """Validate an export output path against the source directory.

    Returns ``(is_blocking_error, tone, message)``.
    """
    out_res = _resolve_path_safe(output_raw)
    src_res = _resolve_path_safe(source_raw)
    if out_res is None or src_res is None:
        return False, "", ""
    if out_res == src_res:
        return (
            True,
            "error",
            "⚠ Output directory cannot be the same as source directory",
        )
    if out_res in src_res.parents:
        return (
            True,
            "error",
            "⚠ Output directory cannot be a parent of the source directory",
        )
    if src_res in out_res.parents:
        return (
            False,
            "warning",
            "⚠ Output directory is inside the source directory; a sibling folder is recommended.",
        )
    return False, "", ""


@dataclass
class DatasetExportConfig:
    """Configuration for dataset export."""

    source_dir: Path
    output_dir: Path
    format: str  # 'coco', 'yolo', 'jsonl'
    train_split: float
    val_split: float
    test_split: float
    labels_file: Optional[Path] = None
    pose_schema_path: Optional[Path] = None
    include_visibility: bool = True
    recursive: bool = True
    include_empty: bool = False


class _FormatCard(QtWidgets.QFrame):
    """Clickable, theme-aware format card wrapping a radio button."""

    clicked = Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._selected = False
        self._refreshing_style = False
        self.setFrameStyle(QtWidgets.QFrame.StyledPanel)
        self.setCursor(QtGui.QCursor(Qt.PointingHandCursor))
        self.refresh_style()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def set_selected(self, selected: bool) -> None:
        if self._selected != bool(selected):
            self._selected = bool(selected)
            self.refresh_style()

    def refresh_style(self) -> None:
        if getattr(self, "_refreshing_style", False):
            return
        self._refreshing_style = True
        try:
            theme_widget = self.parentWidget() or self
            selected = bool(getattr(self, "_selected", False))
            dark = is_dark_theme(theme_widget)
            accent = semantic_color("accent", widget=theme_widget)
            border = accent if selected else ("#374151" if dark else "#D1D5DB")
            border_width = "2px" if selected else "1px"
            bg = (
                ("#172334" if dark else "#EFF6FF")
                if selected
                else ("#151B23" if dark else "#FFFFFF")
            )
            qss = (
                f"_FormatCard {{"
                f" border: {border_width} solid {border};"
                f" border-radius: 8px;"
                f" background-color: {bg};"
                f" padding: 4px;"
                f"}}"
                f"_FormatCard:hover {{"
                f" border-color: {accent};"
                f"}}"
            )
            if self.styleSheet() != qss:
                self.setStyleSheet(qss)
        finally:
            self._refreshing_style = False

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if getattr(self, "_refreshing_style", False):
            return
        if event is not None and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.ApplicationPaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self.refresh_style()
            self._refreshing_style = True
            try:
                _refresh_toned_labels(self)
            finally:
                self._refreshing_style = False


class _TonedLabelsWizardPage(QtWidgets.QWizardPage):
    """QWizardPage base that refreshes themed status labels on palette/style changes."""

    def _refresh_theme_styles(self) -> None:
        _refresh_toned_labels(self)

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if getattr(self, "_refreshing_theme_styles", False):
            return
        if event is not None and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.ApplicationPaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self._refreshing_theme_styles = True
            try:
                self._refresh_theme_styles()
            finally:
                self._refreshing_theme_styles = False


class SelectAnnotationsPage(_TonedLabelsWizardPage):
    """Page 1: Select annotation source directory."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Select Annotations")
        self.setSubTitle(
            "Choose the directory containing your LabelMe annotations. "
            "The wizard will scan for JSON and AnnotationStore NDJSON annotation files."
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Source directory
        source_group = QtWidgets.QGroupBox("Annotation Source")
        source_layout = QtWidgets.QVBoxLayout(source_group)

        dir_layout = QtWidgets.QHBoxLayout()
        self.source_edit = QtWidgets.QLineEdit()
        self.source_edit.setPlaceholderText("Select folder with LabelMe annotations")
        self.source_edit.setToolTip(
            "Path to the directory containing LabelMe JSON or AnnotationStore NDJSON files"
        )
        self._scan_debounce_timer = QtCore.QTimer(self)
        self._scan_debounce_timer.setSingleShot(True)
        self._scan_debounce_timer.setInterval(250)
        self._scan_debounce_timer.timeout.connect(self._on_source_changed)
        self.source_edit.textChanged.connect(self._on_source_text_changed)
        self.source_edit.editingFinished.connect(self._flush_debounced_scan)
        dir_layout.addWidget(self.source_edit)

        browse_btn = QtWidgets.QPushButton("Browse…")
        browse_btn.setToolTip("Select a directory using the file dialog")
        browse_btn.clicked.connect(self._browse_source)
        dir_layout.addWidget(browse_btn)
        source_layout.addLayout(dir_layout)

        self.recursive_check = QtWidgets.QCheckBox("Search subdirectories recursively")
        self.recursive_check.setChecked(True)
        self.recursive_check.setToolTip("Include annotation files in subdirectories")
        self.recursive_check.toggled.connect(self._on_source_changed)
        source_layout.addWidget(self.recursive_check)

        layout.addWidget(source_group)

        # Scan results
        results_group = QtWidgets.QGroupBox("Scan Results")
        results_layout = QtWidgets.QVBoxLayout(results_group)

        self.scan_status = QtWidgets.QLabel("No folder selected")
        _apply_label_tone(self.scan_status, "muted")
        results_layout.addWidget(self.scan_status)

        self.annotations_count = QtWidgets.QLabel("")
        self.annotations_count.setStyleSheet("font-weight: bold;")
        results_layout.addWidget(self.annotations_count)

        self.audit_widget = FileAuditWidget()
        results_layout.addWidget(self.audit_widget)

        self.labels_preview = QtWidgets.QTextEdit()
        self.labels_preview.setReadOnly(True)
        self.labels_preview.setMaximumHeight(100)
        self.labels_preview.setPlaceholderText("Detected labels will appear here...")
        results_layout.addWidget(self.labels_preview)

        layout.addWidget(results_group)
        layout.addStretch()

        self.registerField("sourceDir*", self.source_edit)

        self._annotation_files: List[Path] = []
        self._store_files: List[Path] = []
        self._store_frame_count: int = 0
        self._detected_labels: set[str] = set()

    def _browse_dir(self, line_edit: QtWidgets.QLineEdit, caption: str) -> None:
        """Helper to browse for a directory."""
        start = line_edit.text().strip() or str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, caption, start)
        if folder:
            line_edit.setText(folder)

    def _browse_file(
        self,
        line_edit: QtWidgets.QLineEdit,
        caption: str,
        filter: str = "All Files (*)",
    ) -> None:
        """Helper to browse for a file."""
        start = line_edit.text().strip() or str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, caption, start, filter)
        if path:
            line_edit.setText(path)

    def _browse_source(self) -> None:
        self._browse_dir(self.source_edit, "Select Annotation Directory")

    def _on_source_text_changed(self, *_args: object) -> None:
        if self.source_edit.hasFocus():
            self._scan_debounce_timer.start()
            return
        self._scan_debounce_timer.stop()
        self._on_source_changed()

    def _flush_debounced_scan(self) -> None:
        if self._scan_debounce_timer.isActive():
            self._scan_debounce_timer.stop()
            self._on_source_changed()

    def _on_source_changed(self, *_args: object) -> None:
        self._scan_annotations()
        self.completeChanged.emit()

    def _scan_annotations(self) -> None:
        source = self.source_edit.text().strip()
        if not source or not Path(source).expanduser().is_dir():
            self.scan_status.setText("No valid folder selected")
            _apply_label_tone(self.scan_status, "muted")
            self.annotations_count.setText("")
            self.labels_preview.clear()
            self.audit_widget.set_items([])
            self._annotation_files = []
            self._store_files = []
            self._store_frame_count = 0
            self._detected_labels = set()
            return

        try:
            from annolid.annotation.negative_frames import is_negative_frame_payload
            from annolid.datasets.labelme_collection import (
                is_non_labelme_json,
                resolve_image_path,
            )
            from annolid.utils.annotation_store import (
                AnnotationStore,
                load_labelme_json,
            )

            source_path = Path(source).expanduser()
            recursive = self.recursive_check.isChecked()

            raw_json_iter = (
                source_path.rglob("*.json") if recursive else source_path.glob("*.json")
            )
            json_files = sorted(
                jf
                for jf in raw_json_iter
                if not is_non_annotation_json(jf) and not is_non_labelme_json(jf)
            )
            raw_ndjson_iter = (
                source_path.rglob("*_annotations.ndjson")
                if recursive
                else source_path.glob("*_annotations.ndjson")
            )
            ndjson_files = sorted(raw_ndjson_iter)

            self._annotation_files = []
            self._store_files = []
            self._store_frame_count = 0
            self._detected_labels = set()

            valid_count = 0
            missing_image_count = 0
            empty_count = 0
            audit_items: List[Dict[str, Any]] = []
            disk_frames_by_dir: Dict[Tuple[Path, str], Set[int]] = {}
            disk_image_paths: Set[Path] = set()

            for jf in json_files:
                status = "valid"
                shapes_len = 0
                image_abs_path: Optional[Path] = None
                is_negative = False

                try:
                    data = load_labelme_json(jf)
                    if not isinstance(data, dict):
                        raise ValueError("Expected JSON object")

                    image_path = resolve_image_path(jf, payload=data)
                    image_abs_path = image_path
                    if image_path is None and not data.get("imageData"):
                        missing_image_count += 1
                        status = "missing_image"

                    shapes = data.get("shapes")
                    if not isinstance(shapes, list):
                        shapes = []
                    shapes_len = len(shapes)
                    is_negative = is_negative_frame_payload(data)
                    if not shapes and not is_negative:
                        empty_count += 1
                        if status == "valid":
                            status = "empty"

                    if status == "valid":
                        self._annotation_files.append(jf)
                        valid_count += 1
                        if image_path is not None:
                            disk_image_paths.add(image_path.resolve())
                        m_f = _FRAME_SUFFIX_RE.search(jf.stem)
                        if m_f:
                            stem_prefix = jf.stem[: m_f.start()].rstrip("_- ").lower()
                            disk_frames_by_dir.setdefault(
                                (jf.parent.resolve(), stem_prefix), set()
                            ).add(int(m_f.group(1)))

                    for shape in shapes:
                        if isinstance(shape, dict):
                            label = str(shape.get("label") or "").strip()
                            if label:
                                self._detected_labels.add(label)
                except Exception:
                    status = "error"

                audit_items.append(
                    {
                        "json_path": jf,
                        "image_path": image_abs_path,
                        "status": status,
                        "shape_count": shapes_len,
                        "is_negative": is_negative,
                    }
                )

            # Scan AnnotationStore NDJSON files (dual-storage deduplicated against disk JSON seeds)
            suffix_len = len(AnnotationStore.STORE_SUFFIX)
            for ndjson_path in ndjson_files:
                store_status = "valid"
                store_frames = 0
                store_missing_imgs = 0
                store_shapes = 0
                store_image_ref: Optional[Path] = None
                try:
                    store_dir = ndjson_path.parent.resolve()
                    prefix = ndjson_path.name[:-suffix_len] or store_dir.name
                    store_key = (store_dir, prefix.rstrip("_- ").lower())
                    disk_frames = disk_frames_by_dir.get(store_key, set())
                    store = AnnotationStore(ndjson_path)
                    records = store.iter_records()
                    for fno in sorted(records.keys()):
                        try:
                            frame_num = int(fno)
                        except (TypeError, ValueError):
                            continue
                        if frame_num in disk_frames:
                            continue
                        rec = records[fno]
                        if not isinstance(rec, dict):
                            continue
                        synthetic_json = store_dir / f"{prefix}_{frame_num:09d}.json"
                        resolved_img = resolve_image_path(synthetic_json, payload=rec)
                        has_image = (
                            resolved_img is not None and resolved_img.exists()
                        ) or bool(rec.get("imageData"))
                        if not has_image:
                            store_missing_imgs += 1
                            missing_image_count += 1
                            continue
                        if resolved_img is not None:
                            res_abs = resolved_img.resolve()
                            if res_abs in disk_image_paths:
                                continue
                            disk_image_paths.add(res_abs)
                            if store_image_ref is None:
                                store_image_ref = res_abs
                        disk_frames_by_dir.setdefault(store_key, set()).add(frame_num)
                        store_frames += 1
                        shapes = rec.get("shapes")
                        if isinstance(shapes, list):
                            store_shapes += len(shapes)
                            for shape in shapes:
                                if isinstance(shape, dict):
                                    label = str(shape.get("label") or "").strip()
                                    if label:
                                        self._detected_labels.add(label)
                    if store_frames > 0:
                        self._store_files.append(ndjson_path)
                        self._store_frame_count += store_frames
                        if store_image_ref is None:
                            store_image_ref = ndjson_path
                    elif store_missing_imgs > 0:
                        store_status = "missing_image"
                    else:
                        store_status = "empty"
                except Exception:
                    store_status = "error"

                audit_items.append(
                    {
                        "json_path": ndjson_path,
                        "image_path": store_image_ref,
                        "status": store_status,
                        "shape_count": store_shapes,
                    }
                )

            self.audit_widget.set_items(audit_items)

            status_parts: List[str] = []
            if valid_count > 0 or self._store_frame_count == 0:
                status_parts.append(f"Found {valid_count} valid JSON pairs")
            if self._store_frame_count > 0:
                status_parts.append(
                    f"{self._store_frame_count} AnnotationStore frames "
                    f"({len(self._store_files)} NDJSON store(s))"
                )
            if missing_image_count > 0:
                status_parts.append(f"({missing_image_count} missing images)")
            if empty_count > 0:
                status_parts.append(f"({empty_count} empty)")

            self.annotations_count.setText(" · ".join(status_parts))

            total_usable = valid_count + self._store_frame_count
            if total_usable > 0:
                self.scan_status.setText("✓ Scan complete")
                _apply_label_tone(self.scan_status, "success")
            elif missing_image_count > 0:
                self.scan_status.setText("⚠ Missing images found")
                _apply_label_tone(self.scan_status, "warning")
            else:
                self.scan_status.setText("No annotations found")
                _apply_label_tone(self.scan_status, "muted")

            if self._detected_labels:
                labels_text = ", ".join(sorted(self._detected_labels)[:20])
                if len(self._detected_labels) > 20:
                    labels_text += f", ... (+{len(self._detected_labels) - 20} more)"
                self.labels_preview.setText(f"Labels: {labels_text}")
            else:
                self.labels_preview.setText("No labels detected")

        except Exception as e:
            self.scan_status.setText(f"Error: {e}")
            _apply_label_tone(self.scan_status, "error")
            self._annotation_files = []
            self._store_files = []
            self._store_frame_count = 0

    def isComplete(self) -> bool:
        return len(self._annotation_files) > 0 or self._store_frame_count > 0

    def get_source_path(self) -> Path:
        return Path(self.source_edit.text().strip()).expanduser()

    def is_recursive(self) -> bool:
        return self.recursive_check.isChecked()

    def get_annotation_count(self) -> int:
        return len(self._annotation_files) + self._store_frame_count

    def has_ndjson_stores(self) -> bool:
        return self._store_frame_count > 0

    def get_detected_labels(self) -> set[str]:
        return self._detected_labels


class SelectFormatPage(_TonedLabelsWizardPage):
    """Page 2: Choose export format."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Choose Export Format")
        self.setSubTitle(
            "Select the dataset format for export. Different formats are "
            "compatible with different training frameworks."
        )

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        self.format_group = QtWidgets.QButtonGroup(self)
        self._format_cards: List[Tuple[_FormatCard, QtWidgets.QRadioButton]] = []

        formats = [
            (
                "yolo",
                "YOLO Format",
                "For Ultralytics YOLO training. Creates data.yaml, images/, and labels/ folders.",
                "✓ Detection, Segmentation, Pose\n✓ Fast training\n✓ Supports NDJSON stores",
            ),
            (
                "coco",
                "COCO Format",
                "Standard COCO JSON format. Compatible with Detectron2, FastPose, R-CNN, etc.",
                "✓ Detection, Segmentation, Keypoints\n✓ Industry standard\n✓ Supports NDJSON stores",
            ),
            (
                "jsonl",
                "JSONL Index",
                "Create a dataset index without copying files. Points to original annotations.",
                "✓ No file duplication\n✓ Flexible pipeline\n✓ Atomic index export",
            ),
        ]

        for i, (fmt_id, title, description, features) in enumerate(formats):
            card, radio = self._create_format_card(fmt_id, title, description, features)
            self.format_group.addButton(radio, i)
            self._format_cards.append((card, radio))
            layout.addWidget(card)

        self.format_group.buttonToggled.connect(self._sync_card_styles)

        first_radio = self.format_group.button(0)
        if first_radio:
            first_radio.setChecked(True)
        self._sync_card_styles()

        layout.addStretch()

    def _create_format_card(
        self, fmt_id: str, title: str, description: str, features: str
    ) -> Tuple[_FormatCard, QtWidgets.QRadioButton]:
        card = _FormatCard()

        layout = QtWidgets.QHBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)

        radio = QtWidgets.QRadioButton()
        radio.setObjectName(fmt_id)
        radio.setToolTip(f"Export dataset in {title} format")
        layout.addWidget(radio)

        card.clicked.connect(radio.click)

        text_layout = QtWidgets.QVBoxLayout()
        text_layout.setSpacing(4)

        title_label = QtWidgets.QLabel(f"<b>{title}</b>")
        text_layout.addWidget(title_label)

        desc_label = QtWidgets.QLabel(description)
        _apply_label_tone(desc_label, "muted")
        desc_label.setWordWrap(True)
        text_layout.addWidget(desc_label)

        layout.addLayout(text_layout, 1)

        features_label = QtWidgets.QLabel(features)
        _apply_label_tone(features_label, "success", extra="font-size: 11px;")
        layout.addWidget(features_label)

        return card, radio

    def _sync_card_styles(self, *_args: object) -> None:
        for card, radio in self._format_cards:
            card.set_selected(radio.isChecked())

    def _refresh_theme_styles(self) -> None:
        for card, _radio in getattr(self, "_format_cards", ()):
            card.refresh_style()
        super()._refresh_theme_styles()

    def get_format(self) -> str:
        checked = self.format_group.checkedButton()
        if checked:
            return checked.objectName()
        return "yolo"


class ConfigureSplitPage(_TonedLabelsWizardPage):
    """Page 3: Configure train/val/test split and output location."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Configure Split & Output")
        self.setSubTitle(
            "Set the train/validation/test split ratios and choose the output directory."
        )
        self.setCommitPage(True)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Split configuration
        split_group = QtWidgets.QGroupBox("Dataset Split")
        split_layout = QtWidgets.QGridLayout(split_group)

        # Train
        split_layout.addWidget(QtWidgets.QLabel("Training:"), 0, 0)
        self.train_spin = QtWidgets.QDoubleSpinBox()
        self.train_spin.setRange(0.0, 1.0)
        self.train_spin.setSingleStep(0.05)
        self.train_spin.setValue(0.8)
        self.train_spin.setDecimals(2)
        self.train_spin.setToolTip("Fraction of data for training (0.0 to 1.0)")
        self.train_spin.valueChanged.connect(self._update_split_preview)
        split_layout.addWidget(self.train_spin, 0, 1)
        self.train_count = QtWidgets.QLabel("")
        split_layout.addWidget(self.train_count, 0, 2)

        # Validation
        split_layout.addWidget(QtWidgets.QLabel("Validation:"), 1, 0)
        self.val_spin = QtWidgets.QDoubleSpinBox()
        self.val_spin.setRange(0.0, 1.0)
        self.val_spin.setSingleStep(0.05)
        self.val_spin.setValue(0.1)
        self.val_spin.setDecimals(2)
        self.val_spin.setToolTip("Fraction of data for validation (0.0 to 1.0)")
        self.val_spin.valueChanged.connect(self._update_split_preview)
        split_layout.addWidget(self.val_spin, 1, 1)
        self.val_count = QtWidgets.QLabel("")
        split_layout.addWidget(self.val_count, 1, 2)

        # Test
        split_layout.addWidget(QtWidgets.QLabel("Test:"), 2, 0)
        self.test_spin = QtWidgets.QDoubleSpinBox()
        self.test_spin.setRange(0.0, 1.0)
        self.test_spin.setSingleStep(0.05)
        self.test_spin.setValue(0.1)
        self.test_spin.setDecimals(2)
        self.test_spin.setToolTip("Fraction of data for testing (0.0 to 1.0)")
        self.test_spin.valueChanged.connect(self._update_split_preview)
        split_layout.addWidget(self.test_spin, 2, 1)
        self.test_count = QtWidgets.QLabel("")
        split_layout.addWidget(self.test_count, 2, 2)

        # Normalize button
        normalize_btn = QtWidgets.QPushButton("Normalize")
        normalize_btn.setToolTip("Adjust ratios to sum to 100%")
        normalize_btn.clicked.connect(self._normalize_splits)
        split_layout.addWidget(normalize_btn, 3, 0, 1, 2)

        # Split warning
        self.split_warning = QtWidgets.QLabel("")
        _apply_label_tone(self.split_warning, "error")
        split_layout.addWidget(self.split_warning, 4, 0, 1, 3)

        layout.addWidget(split_group)

        # Output directory
        output_group = QtWidgets.QGroupBox("Output Directory")
        output_layout = QtWidgets.QVBoxLayout(output_group)

        dir_layout = QtWidgets.QHBoxLayout()
        self.output_edit = QtWidgets.QLineEdit()
        self.output_edit.setPlaceholderText("Select output directory")
        self.output_edit.setToolTip("Directory where the dataset will be exported")
        self.output_edit.textChanged.connect(self._update_split_preview)
        dir_layout.addWidget(self.output_edit)

        browse_btn = QtWidgets.QPushButton("Browse…")
        browse_btn.setToolTip("Select an output directory")
        browse_btn.clicked.connect(self._browse_output)
        dir_layout.addWidget(browse_btn)
        output_layout.addLayout(dir_layout)

        self.output_warning = QtWidgets.QLabel("")
        self.output_warning.setWordWrap(True)
        _apply_label_tone(self.output_warning, "error", extra="font-size: 11px;")
        output_layout.addWidget(self.output_warning)

        self.auto_output_check = QtWidgets.QCheckBox(
            "Create subfolder with dataset name automatically"
        )
        self.auto_output_check.setChecked(True)
        self.auto_output_check.setToolTip(
            "Automatically append a '<source>_dataset' subfolder when choosing an output folder"
        )
        self.auto_output_check.toggled.connect(self._on_auto_output_toggled)
        output_layout.addWidget(self.auto_output_check)

        layout.addWidget(output_group)

        # Advanced options (collapsed by default)
        advanced_group = QtWidgets.QGroupBox("Advanced Options")
        advanced_group.setCheckable(True)
        advanced_group.setChecked(False)
        advanced_layout = QtWidgets.QVBoxLayout(advanced_group)

        # Labels file (for COCO)
        labels_layout = QtWidgets.QHBoxLayout()
        labels_layout.addWidget(QtWidgets.QLabel("Labels file (optional):"))
        self.labels_edit = QtWidgets.QLineEdit()
        self.labels_edit.setPlaceholderText("labels.txt")
        labels_layout.addWidget(self.labels_edit, 1)
        labels_browse = QtWidgets.QPushButton("Browse…")
        labels_browse.clicked.connect(self._browse_labels)
        labels_layout.addWidget(labels_browse)
        advanced_layout.addLayout(labels_layout)

        # Pose schema (for YOLO pose / COCO keypoints)
        pose_layout = QtWidgets.QHBoxLayout()
        pose_layout.addWidget(QtWidgets.QLabel("Pose schema (optional):"))
        self.pose_schema_edit = QtWidgets.QLineEdit()
        self.pose_schema_edit.setPlaceholderText("pose_schema.json")
        pose_layout.addWidget(self.pose_schema_edit, 1)
        pose_browse = QtWidgets.QPushButton("Browse…")
        pose_browse.clicked.connect(self._browse_pose_schema)
        pose_layout.addWidget(pose_browse)
        advanced_layout.addLayout(pose_layout)

        # COCO output mode (avoids auto-detected pose_schema silently hijacking segmentation)
        coco_mode_layout = QtWidgets.QHBoxLayout()
        coco_mode_layout.addWidget(QtWidgets.QLabel("COCO mode:"))
        self.coco_mode_combo = QtWidgets.QComboBox()
        self.coco_mode_combo.addItem(
            "Auto (Keypoints if Pose Schema else Segmentation)", "auto"
        )
        self.coco_mode_combo.addItem("Segmentation (polygons / masks)", "segmentation")
        self.coco_mode_combo.addItem("Keypoints (COCO pose)", "keypoints")
        self.coco_mode_combo.setCurrentIndex(0)
        coco_mode_layout.addWidget(self.coco_mode_combo, 1)
        advanced_layout.addLayout(coco_mode_layout)

        # Include visibility
        self.visibility_check = QtWidgets.QCheckBox(
            "Include keypoint visibility (for YOLO pose)"
        )
        self.visibility_check.setChecked(True)
        advanced_layout.addWidget(self.visibility_check)

        # Include empty / negative frames
        self.include_empty_check = QtWidgets.QCheckBox(
            "Include empty / negative frames"
        )
        self.include_empty_check.setChecked(False)
        self.include_empty_check.setToolTip(
            "Include unlabeled or background-only frames when exporting"
        )
        advanced_layout.addWidget(self.include_empty_check)

        # Group-aware split + deterministic seed
        split_opts_layout = QtWidgets.QHBoxLayout()
        self.group_split_check = QtWidgets.QCheckBox(
            "Leakage-free group split (keep frames from the same video together)"
        )
        self.group_split_check.setChecked(False)
        split_opts_layout.addWidget(self.group_split_check, 1)
        split_opts_layout.addWidget(QtWidgets.QLabel("Seed:"))
        self.seed_spin = QtWidgets.QSpinBox()
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(0)
        split_opts_layout.addWidget(self.seed_spin)
        advanced_layout.addLayout(split_opts_layout)

        layout.addWidget(advanced_group)

        layout.addStretch()

        self.registerField("outputDir*", self.output_edit)
        self._total_count = 0
        self._last_source_dir: Optional[Path] = None

    def _default_dataset_subfolder_name(self) -> str:
        wizard = self.wizard()
        if isinstance(wizard, DatasetExportWizard):
            source = wizard.select_annotations_page.get_source_path()
            if source.name:
                return f"{source.name}_dataset"
        return "annolid_dataset"

    def _browse_dir(self, line_edit: QtWidgets.QLineEdit, caption: str) -> None:
        """Helper to browse for a directory."""
        start = line_edit.text().strip() or str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, caption, start)
        if folder:
            chosen = Path(folder)
            if line_edit is self.output_edit and self.auto_output_check.isChecked():
                subfolder = self._default_dataset_subfolder_name()
                if chosen.name != subfolder:
                    chosen = chosen / subfolder
            line_edit.setText(str(chosen))

    def _browse_file(
        self,
        line_edit: QtWidgets.QLineEdit,
        caption: str,
        filter: str = "All Files (*)",
    ) -> None:
        """Helper to browse for a file."""
        start = line_edit.text().strip() or str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, caption, start, filter)
        if path:
            line_edit.setText(path)

    def _on_auto_output_toggled(self, checked: bool) -> None:
        current = self.output_edit.text().strip()
        if not current:
            return
        subfolder = self._default_dataset_subfolder_name()
        current_path = Path(current).expanduser()
        if checked:
            if current_path.name != subfolder:
                self.output_edit.setText(str(current_path / subfolder))
        elif current_path.name == subfolder and current_path.parent != current_path:
            self.output_edit.setText(str(current_path.parent))

    def initializePage(self) -> None:
        wizard = self.wizard()
        if isinstance(wizard, DatasetExportWizard):
            self._total_count = wizard.select_annotations_page.get_annotation_count()
            source = wizard.select_annotations_page.get_source_path()
            resolved_source = _resolve_path_safe(source)
            source_changed = resolved_source != self._last_source_dir
            self._last_source_dir = resolved_source
            if source.exists():
                if not self.output_edit.text().strip() or source_changed:
                    if self.auto_output_check.isChecked():
                        default_out = source.parent / f"{source.name}_dataset"
                    else:
                        default_out = source.parent / f"{source.name}_export"
                    self.output_edit.setText(str(default_out))

                if source_changed:
                    self.pose_schema_edit.clear()
                    self.labels_edit.clear()
                self._auto_detect_config_files(source)
        self._update_split_preview()

    def _auto_detect_config_files(self, source_path: Path) -> None:
        """Automatically detect and set pose schema and labels files from source directory."""
        if not self.pose_schema_edit.text().strip():
            from annolid.annotation.pose_schema import find_pose_schema_in_dir

            found_schema = find_pose_schema_in_dir(source_path)
            if found_schema is not None:
                self.pose_schema_edit.setText(str(found_schema))
            else:
                for schema_name in (
                    "keypoints.json",
                    "keypoints.yaml",
                    "keypoints.yml",
                ):
                    schema_path = source_path / schema_name
                    if schema_path.is_file():
                        self.pose_schema_edit.setText(str(schema_path))
                        break

        if not self.labels_edit.text().strip():
            for labels_name in ("labels.txt", "classes.txt", "obj.names", "coco.names"):
                labels_path = source_path / labels_name
                if labels_path.is_file():
                    self.labels_edit.setText(str(labels_path))
                    break

    def _update_split_preview(self, *_args: object) -> None:
        total = self._total_count
        train_pct = self.train_spin.value()
        val_pct = self.val_spin.value()
        test_pct = self.test_spin.value()

        train_count = int(total * train_pct)
        val_count = int(total * val_pct)
        test_count = int(total * test_pct)

        self.train_count.setText(f"≈ {train_count} files")
        self.val_count.setText(f"≈ {val_count} files")
        self.test_count.setText(f"≈ {test_count} files")

        total_pct = train_pct + val_pct + test_pct
        if train_pct <= 0.0 or (val_pct + test_pct) >= 1.0:
            self.split_warning.setText(
                "⚠ Training split must be greater than 0% (val + test < 100%)"
            )
            _apply_label_tone(self.split_warning, "error")
        elif round(abs(total_pct - 1.0), 4) > 0.01:
            self.split_warning.setText(
                f"⚠ Split ratios sum to {total_pct:.0%} (should be 100%)"
            )
            _apply_label_tone(self.split_warning, "error")
        else:
            self.split_warning.setText("")

        output = self.output_edit.text().strip()
        wizard = self.wizard()
        if isinstance(wizard, DatasetExportWizard) and output:
            source = wizard.select_annotations_page.get_source_path()
            _is_err, tone, msg = _validate_output_against_source(output, source)
            self.output_warning.setText(msg)
            if msg and tone:
                _apply_label_tone(self.output_warning, tone, extra="font-size: 11px;")
        else:
            self.output_warning.setText("")

        self.completeChanged.emit()

    def _browse_output(self) -> None:
        self._browse_dir(self.output_edit, "Select Output Directory")

    def _browse_labels(self) -> None:
        self._browse_file(
            self.labels_edit, "Select Labels File", "Text Files (*.txt);;All Files (*)"
        )

    def _browse_pose_schema(self) -> None:
        self._browse_file(
            self.pose_schema_edit,
            "Select Pose Schema",
            "Schema Files (*.json *.yaml *.yml);;All Files (*)",
        )

    def _normalize_splits(self) -> None:
        """Normalize split ratios to sum cleanly to 1.00 at 2-decimal precision."""
        tr_raw = self.train_spin.value()
        val_raw = self.val_spin.value()
        test_raw = self.test_spin.value()
        total = tr_raw + val_raw + test_raw
        if total > 0:
            val_norm = round(val_raw / total, 2)
            test_norm = round(test_raw / total, 2)
            max_eval = 0.99 if tr_raw > 0 else 1.0
            if val_norm + test_norm > max_eval:
                if val_norm >= test_norm:
                    val_norm = round(max(0.0, max_eval - test_norm), 2)
                else:
                    test_norm = round(max(0.0, max_eval - val_norm), 2)
            train_norm = round(max(0.0, 1.0 - val_norm - test_norm), 2)
            self.train_spin.blockSignals(True)
            self.val_spin.blockSignals(True)
            self.test_spin.blockSignals(True)
            self.train_spin.setValue(train_norm)
            self.val_spin.setValue(val_norm)
            self.test_spin.setValue(test_norm)
            self.train_spin.blockSignals(False)
            self.val_spin.blockSignals(False)
            self.test_spin.blockSignals(False)
        self._update_split_preview()

    def isComplete(self) -> bool:
        output = self.output_edit.text().strip()
        if not output:
            return False

        wizard = self.wizard()
        if isinstance(wizard, DatasetExportWizard):
            source = wizard.select_annotations_page.get_source_path()
            is_blocking_error, _tone, _msg = _validate_output_against_source(
                output, source
            )
            if is_blocking_error:
                return False

        train_pct = self.train_spin.value()
        val_pct = self.val_spin.value()
        test_pct = self.test_spin.value()
        if train_pct <= 0.0 or (val_pct + test_pct) >= 1.0:
            return False
        total_pct = train_pct + val_pct + test_pct
        return round(abs(total_pct - 1.0), 4) <= 0.01

    def get_config(self) -> Dict[str, Any]:
        coco_mode = str(self.coco_mode_combo.currentData() or "auto")
        return {
            "train_split": self.train_spin.value(),
            "val_split": self.val_spin.value(),
            "test_split": self.test_spin.value(),
            "output_dir": self.output_edit.text().strip(),
            "labels_file": self.labels_edit.text().strip() or None,
            "pose_schema": self.pose_schema_edit.text().strip() or None,
            "output_mode": coco_mode,
            "include_visibility": self.visibility_check.isChecked(),
            "include_empty": self.include_empty_check.isChecked(),
            "group_by_source": self.group_split_check.isChecked(),
            "seed": int(self.seed_spin.value()),
        }


class ExportProgressPage(_TonedLabelsWizardPage):
    """Page 4: Export progress and results."""

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setTitle("Export Dataset")
        self.setSubTitle("The dataset is being exported...")

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(16)

        # Progress
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        layout.addWidget(self.progress_bar)

        # Status
        self.status_label = QtWidgets.QLabel("Preparing export...")
        self.status_label.setStyleSheet("font-size: 13px;")
        layout.addWidget(self.status_label)

        # Log
        self.log_text = QtWidgets.QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        layout.addWidget(self.log_text)

        # Results summary (hidden until complete)
        self.results_group = QtWidgets.QGroupBox("Export Results")
        self.results_group.setVisible(False)
        results_layout = QtWidgets.QFormLayout(self.results_group)

        self.result_format = QtWidgets.QLabel("")
        results_layout.addRow("Format:", self.result_format)
        self.result_train = QtWidgets.QLabel("")
        results_layout.addRow("Training:", self.result_train)
        self.result_val = QtWidgets.QLabel("")
        results_layout.addRow("Validation:", self.result_val)
        self.result_test = QtWidgets.QLabel("")
        results_layout.addRow("Test:", self.result_test)
        self.result_output = QtWidgets.QLabel("")
        self.result_output.setTextInteractionFlags(Qt.TextSelectableByMouse)
        results_layout.addRow("Output:", self.result_output)

        layout.addWidget(self.results_group)

        # Open folder button
        self.open_folder_btn = QtWidgets.QPushButton("📂 Open Output Folder")
        self.open_folder_btn.setVisible(False)
        self.open_folder_btn.clicked.connect(self._open_output_folder)
        layout.addWidget(self.open_folder_btn)

        layout.addStretch()

        self._export_complete = False
        self._output_path: Optional[Path] = None
        self._worker: Optional[ExportWorker] = None

    def initializePage(self) -> None:
        self._export_complete = False
        self.completeChanged.emit()
        self._start_export()

    def cleanupPage(self) -> None:
        self.cancel_export(wait_ms=500)
        self._export_complete = False
        super().cleanupPage()

    def _start_export(self) -> None:
        wizard = self.wizard()
        if not isinstance(wizard, DatasetExportWizard):
            return

        self.log_text.clear()
        self.progress_bar.setValue(0)
        self.status_label.setText("Starting export...")
        self.status_label.setProperty("_annolid_tone", None)
        self.status_label.setStyleSheet("font-size: 13px;")
        self.results_group.setVisible(False)
        self.open_folder_btn.setVisible(False)

        source = wizard.select_annotations_page.get_source_path()
        recursive = wizard.select_annotations_page.is_recursive()
        fmt = wizard.select_format_page.get_format()
        config = wizard.configure_split_page.get_config()

        self._output_path = Path(config["output_dir"]).expanduser().resolve()

        self._log(f"Source: {source}")
        self._log(f"Format: {fmt.upper()}")
        self._log(f"Output: {self._output_path}")
        self._log(
            f"Split: {config['train_split']:.0%} / {config['val_split']:.0%} / {config['test_split']:.0%}"
        )
        self._log("")

        from annolid.gui.qt_threads import anchor_thread, configure_worker_thread_stack

        self.cancel_export(wait_ms=200)
        worker = configure_worker_thread_stack(
            ExportWorker(source, recursive, fmt, config)
        )
        anchor_thread(worker)
        worker.progress.connect(self.progress_bar.setValue, QtCore.Qt.QueuedConnection)
        worker.log_message.connect(self._log, QtCore.Qt.QueuedConnection)
        worker.export_finished.connect(
            self._on_export_finished, QtCore.Qt.QueuedConnection
        )
        self._worker = worker
        worker.start()

    def cancel_export(self, wait_ms: int = 500) -> None:
        from annolid.gui.qt_threads import retire_worker_thread

        worker = self._worker
        self._worker = None
        if worker is None:
            return
        worker.request_stop()
        retire_worker_thread(
            worker,
            wait_ms=wait_ms,
            disconnect_pairs=(
                (worker.progress, self.progress_bar.setValue),
                (worker.log_message, self._log),
                (worker.export_finished, self._on_export_finished),
            ),
        )

    def _on_export_finished(self, success: bool, message: str) -> None:
        worker = self._worker
        created_count = (
            getattr(worker, "created_files_count", None) if worker is not None else None
        )
        self._worker = None
        if success:
            self._on_export_complete(created_files_count=created_count)
        else:
            self._export_complete = False
            self._log(f"\n❌ {message}")
            summary_line = str(message).splitlines()[0] if message else "Unknown error"
            self.status_label.setText(f"Export failed: {summary_line}")
            _apply_label_tone(self.status_label, "error", extra="font-size: 13px;")
            self.completeChanged.emit()

    def _on_export_complete(self, *, created_files_count: Optional[int] = None) -> None:
        self._export_complete = True
        self.status_label.setText("✓ Export completed successfully!")
        _apply_label_tone(
            self.status_label, "success", extra="font-size: 13px; font-weight: bold;"
        )

        wizard = self.wizard()
        if isinstance(wizard, DatasetExportWizard):
            fmt = wizard.select_format_page.get_format()
            config = wizard.configure_split_page.get_config()

            self.result_format.setText(fmt.upper())
            self.result_train.setText(f"{config['train_split']:.0%}")
            self.result_val.setText(f"{config['val_split']:.0%}")
            if fmt == "coco":
                self.result_test.setText("N/A (COCO uses train/valid)")
            else:
                self.result_test.setText(f"{config['test_split']:.0%}")
            self.result_output.setText(str(self._output_path))

            if created_files_count is not None:
                if created_files_count > 0:
                    self._log(
                        f"✓ Created {created_files_count} files in output directory"
                    )
                else:
                    self._log("⚠ Warning: Output directory is empty")
            elif self._output_path and self._output_path.exists():
                self._log(f"✓ Export saved to {self._output_path}")
            else:
                self._log("⚠ Warning: Output directory does not exist")

        self.results_group.setVisible(True)
        self.open_folder_btn.setVisible(True)
        self.completeChanged.emit()

    def _log(self, message: str) -> None:
        self.log_text.append(message)
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    def _open_output_folder(self) -> None:
        if self._output_path and self._output_path.exists():
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(str(self._output_path))
            )

    def isComplete(self) -> bool:
        return self._export_complete


class ExportWorker(QtCore.QThread):
    """Worker thread for running dataset export in background."""

    progress = QtCore.Signal(int)
    log_message = QtCore.Signal(str)
    export_finished = QtCore.Signal(bool, str)  # success, message

    def __init__(self, source: Path, recursive: bool, fmt: str, config: Dict[str, Any]):
        super().__init__()
        self.source = Path(source).expanduser()
        self.recursive = bool(recursive)
        self.fmt = str(fmt).strip().lower()
        self.config = dict(config)
        self._stop_event = threading.Event()
        self.created_files_count: int = 0

    def request_stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set() or self.isInterruptionRequested()

    def run(self) -> None:
        try:
            if self.is_stop_requested():
                return
            source_dir = self.source.resolve()
            output_dir = Path(self.config["output_dir"]).expanduser().resolve()
            is_blocking_error, _tone, err_msg = _validate_output_against_source(
                output_dir, source_dir
            )
            if is_blocking_error:
                raise ValueError(err_msg)

            output_dir.mkdir(parents=True, exist_ok=True)
            self.log_message.emit(f"Created output directory: {output_dir}")

            if self.fmt == "yolo":
                self._export_yolo(source_dir, output_dir, self.config)
            elif self.fmt == "coco":
                self._export_coco(source_dir, output_dir, self.config)
            elif self.fmt == "jsonl":
                self._export_jsonl(source_dir, output_dir, self.config, self.recursive)
            else:
                raise ValueError(f"Unsupported export format: {self.fmt!r}")

            if not self.is_stop_requested():
                self.export_finished.emit(True, "Export completed successfully")

        except Exception as e:
            if self.is_stop_requested():
                return
            import traceback

            error_msg = f"Export failed: {e}\n{traceback.format_exc()}"
            self.export_finished.emit(False, error_msg)

    def _export_yolo(self, source: Path, output: Path, config: Dict[str, Any]) -> None:
        self.log_message.emit("Converting to YOLO format...")
        self.progress.emit(20)

        from annolid.datasets.labelme_collection import is_non_labelme_json
        from annolid.services.export import export_labelme_to_yolo

        raw_json = source.rglob("*.json") if self.recursive else source.glob("*.json")
        json_files = [
            jf
            for jf in raw_json
            if not is_non_annotation_json(jf) and not is_non_labelme_json(jf)
        ]
        ndjson_files = (
            list(source.rglob("*_annotations.ndjson"))
            if self.recursive
            else list(source.glob("*_annotations.ndjson"))
        )
        if not json_files and not ndjson_files:
            raise RuntimeError(
                f"No LabelMe JSON or *_annotations.ndjson files found in {source}"
            )

        if ndjson_files and not json_files:
            self.log_message.emit(
                f"Found {len(ndjson_files)} AnnotationStore NDJSON file(s) to convert"
            )
        elif ndjson_files:
            self.log_message.emit(
                f"Found {len(json_files)} JSON file(s) and "
                f"{len(ndjson_files)} AnnotationStore NDJSON file(s) to convert"
            )
        else:
            self.log_message.emit(f"Found {len(json_files)} JSON files to convert")

        if self.is_stop_requested():
            return

        yolo_output = (output / "YOLO_dataset").resolve()
        is_blocking_error, _tone, err_msg = _validate_output_against_source(
            yolo_output, source
        )
        if is_blocking_error:
            raise ValueError(err_msg)

        self.progress.emit(50)
        self.log_message.emit(f"Converting annotations directly into {yolo_output}...")

        data_yaml_path = export_labelme_to_yolo(
            source,
            output_dir=yolo_output,
            val_size=float(config["val_split"]),
            test_size=float(config["test_split"]),
            pose_schema_path=config.get("pose_schema"),
            include_visibility=bool(config.get("include_visibility", True)),
            recursive=self.recursive,
            seed=int(config.get("seed", 0) or 0),
            group_by_source=bool(config.get("group_by_source", False)),
            stop_event=self._stop_event,
        )

        if self.is_stop_requested():
            return

        if not yolo_output.is_dir() or not data_yaml_path.is_file():
            raise RuntimeError(
                "YOLO conversion did not produce a valid dataset (missing data.yaml). "
                "Verify that the source directory contains valid LabelMe JSON/image pairs "
                "or populated AnnotationStore NDJSON files with shape annotations."
            )

        created_files = sum(1 for f in yolo_output.rglob("*") if f.is_file())
        self.created_files_count = created_files
        self.log_message.emit(
            f"Generated {created_files} files in {yolo_output} (data.yaml ready)"
        )
        self.progress.emit(100)
        self.log_message.emit("✓ YOLO dataset created successfully")

    def _export_coco(self, source: Path, output: Path, config: Dict[str, Any]) -> None:
        self.log_message.emit("Converting to COCO format...")
        self.progress.emit(20)

        from annolid.annotation import labelme2coco

        labels_file = config.get("labels_file")
        pose_schema = config.get("pose_schema")
        raw_mode = str(config.get("output_mode") or "auto").strip().lower()
        if raw_mode in {"segmentation", "keypoints"}:
            output_mode = raw_mode
        else:
            output_mode = "keypoints" if pose_schema else "segmentation"
        train_split = float(config.get("train_split", 0.0))
        val_split = float(config.get("val_split", 0.0))
        denom = train_split + val_split
        if denom > 0.0:
            train_valid_split = train_split / denom
        else:
            train_valid_split = 0.8
            self.log_message.emit(
                "⚠ Train and validation splits are both 0%; defaulting COCO train/valid split to 80%/20%."
            )

        self.progress.emit(50)
        self.log_message.emit(f"Creating COCO annotations (mode={output_mode})...")

        for pct, current_json in labelme2coco.convert(
            str(source),
            str(output),
            labels_file=labels_file,
            train_valid_split=train_valid_split,
            output_mode=output_mode,
            pose_schema_path=pose_schema,
            recursive=self.recursive,
            seed=int(config.get("seed", 0) or 0),
            group_by_source=bool(config.get("group_by_source", False)),
            include_empty=bool(config.get("include_empty", False)),
        ):
            if self.is_stop_requested():
                return
            self.progress.emit(max(50, min(99, int(round(50 + pct * 0.5)))))
            if pct % 20 == 0:
                self.log_message.emit(
                    f"Converted {pct}% (latest: {Path(current_json).name})"
                )

        if self.is_stop_requested():
            return

        coco_files = sorted(output.rglob("*.json"))
        if not coco_files:
            raise RuntimeError(
                "COCO export produced no annotation JSON files. "
                "Verify that the source directory contains valid LabelMe JSON/image pairs."
            )

        self.created_files_count = sum(1 for f in output.rglob("*") if f.is_file())
        self.log_message.emit(f"Created COCO files: {[f.name for f in coco_files]}")
        self.progress.emit(100)
        self.log_message.emit("✓ COCO dataset created successfully")

    def _export_jsonl(
        self, source: Path, output: Path, config: Dict[str, Any], recursive: bool
    ) -> None:
        self.log_message.emit("Creating JSONL dataset index...")
        self.progress.emit(20)

        from annolid.datasets.labelme_collection import (
            is_labeled_labelme_json,
            iter_labelme_json_files,
            resolve_image_path,
            write_labelme_index,
        )
        from annolid.utils.annotation_store import load_labelme_json

        index_file = output / "dataset_index.jsonl"
        include_empty = bool(config.get("include_empty", False))

        json_files = [
            jf
            for jf in iter_labelme_json_files(source, recursive=recursive)
            if not is_non_annotation_json(jf)
        ]

        total = len(json_files)
        pairs: List[Tuple[Path, Path]] = []
        seen_keys: set[str] = set()

        for i, jf in enumerate(json_files):
            if self.is_stop_requested():
                return
            try:
                payload = load_labelme_json(jf)
                if not isinstance(payload, dict):
                    continue
                if not include_empty and not is_labeled_labelme_json(
                    jf, payload=payload
                ):
                    continue
                image_path = resolve_image_path(jf, payload=payload)
                if image_path is not None:
                    key = str(jf.resolve())
                    if key not in seen_keys:
                        seen_keys.add(key)
                        pairs.append((jf, image_path))
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                logger.debug(
                    "Skipping annotation file %s during dataset indexing",
                    jf,
                    exc_info=True,
                )

            if total > 0:
                pct = int((i + 1) / total * 75) + 20
                self.progress.emit(pct)
                if (i + 1) % 50 == 0 or (i + 1) == total:
                    self.log_message.emit(f"Scanned {i + 1}/{total} files...")

        if self.is_stop_requested():
            return

        if not pairs:
            ndjson_found = (
                list(source.rglob("*_annotations.ndjson"))
                if recursive
                else list(source.glob("*_annotations.ndjson"))
            )
            if ndjson_found:
                raise RuntimeError(
                    "JSONL Index requires per-frame LabelMe .json files, but this folder "
                    "only contains AnnotationStore (*_annotations.ndjson) stores. "
                    "Use YOLO or COCO export to export AnnotationStore frames directly."
                )
            raise RuntimeError(
                "No valid LabelMe JSON/image pairs found to write to dataset_index.jsonl."
            )

        write_labelme_index(pairs, index_file=index_file, source="dataset_wizard")
        self.created_files_count = 1 if index_file.exists() else 0

        self.progress.emit(100)
        self.log_message.emit(
            f"✓ Indexed {len(pairs)} annotations to {index_file.name}"
        )
        if index_file.exists():
            self.log_message.emit(f"Index file size: {index_file.stat().st_size} bytes")


class DatasetExportWizard(QtWidgets.QWizard):
    """Main dataset export wizard combining all pages."""

    export_complete = Signal(Path, str)  # output_path, format
    file_open_requested = Signal(str)  # path emitted from embedded FileAuditWidget

    def __init__(
        self,
        source_dir: Optional[str] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Export Dataset")
        self.setWizardStyle(QtWidgets.QWizard.ModernStyle)
        # Prevent Qt6 on macOS from probing CoreTypes.bundle via NSBundle when
        # BackgroundPixmap is unset (avoids NSInvalidArgumentException in headless/sandboxed runs).
        transparent_bg = QtGui.QPixmap(1, 1)
        transparent_bg.fill(QtCore.Qt.transparent)
        self.setPixmap(QtWidgets.QWizard.BackgroundPixmap, transparent_bg)
        self.setMinimumSize(700, 550)

        self.select_annotations_page = SelectAnnotationsPage()
        self.select_annotations_page.audit_widget.fileOpenRequested.connect(
            self.file_open_requested.emit
        )
        self.select_format_page = SelectFormatPage()
        self.configure_split_page = ConfigureSplitPage()
        self.export_progress_page = ExportProgressPage()

        self.addPage(self.select_annotations_page)
        self.addPage(self.select_format_page)
        self.addPage(self.configure_split_page)
        self.addPage(self.export_progress_page)

        if source_dir:
            self.select_annotations_page.source_edit.setText(source_dir)

        self.setButtonText(QtWidgets.QWizard.FinishButton, "Done")
        self.setButtonText(QtWidgets.QWizard.NextButton, "Next →")
        self.setButtonText(QtWidgets.QWizard.BackButton, "← Back")
        self.setButtonText(QtWidgets.QWizard.CommitButton, "Export")

    def accept(self) -> None:
        if (
            self.export_progress_page._export_complete
            and self.export_progress_page._output_path
        ):
            fmt = self.select_format_page.get_format()
            self.export_complete.emit(self.export_progress_page._output_path, fmt)
        super().accept()

    def reject(self) -> None:
        self.export_progress_page.cancel_export(wait_ms=500)
        super().reject()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.export_progress_page.cancel_export(wait_ms=500)
        super().closeEvent(event)
