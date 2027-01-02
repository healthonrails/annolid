from __future__ import annotations

from pathlib import Path
import re
from typing import Optional, Set, Tuple

from qtpy import QtCore, QtWidgets

from annolid.annotation.pose_schema import find_pose_schema_in_dir
from annolid.datasets.labelme_collection import (
    is_non_labelme_json,
    resolve_image_path,
)
from annolid.gui.theme import semantic_color
from annolid.services.project_workspace import is_non_annotation_json
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json

_FRAME_SUFFIX_RE = re.compile(r"(\d+)$")


def _resolve_dir_safe(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    try:
        return path.resolve()
    except OSError:
        return path


class ConvertCOODialog(QtWidgets.QDialog):
    """User-friendly dialog for exporting LabelMe annotations to COCO."""

    def __init__(self, annotation_dir: Optional[str] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWindowTitle("Export LabelMe -> COCO")
        self.setModal(True)
        self.resize(760, 420)

        # Public attributes used by existing workflow code.
        self.annotation_dir: Optional[str] = annotation_dir
        self.out_dir: Optional[str] = None
        self.label_list_text: Optional[str] = None
        self.num_train_frames: float = 0.7  # ratio for labelme2coco.convert(...)
        self.output_mode: str = "segmentation"
        self.pose_schema_path: Optional[str] = None
        self.recursive: bool = False

        self._cached_scan: Optional[Tuple[Path, bool, int, int, int, int]] = None
        self._last_disk_frames: Set[Tuple[Path, int]] = set()
        self._last_disk_images: Set[Path] = set()
        self._summary_tone: str = "muted"
        self._last_auto_out_dir: str = ""
        self._last_auto_pose_schema: str = ""

        self._scan_debounce_timer = QtCore.QTimer(self)
        self._scan_debounce_timer.setSingleShot(True)
        self._scan_debounce_timer.setInterval(250)
        self._scan_debounce_timer.timeout.connect(self._apply_annotation_dir_change)

        self._build_ui()
        self._connect_signals()

        if annotation_dir:
            self.anno_dir_edit.setText(str(annotation_dir))
            self._auto_fill_output_dir()
            self._auto_fill_pose_schema()

        self._update_summary()

    def _build_ui(self) -> None:
        main = QtWidgets.QVBoxLayout(self)
        main.setSpacing(12)

        intro = QtWidgets.QLabel(
            "Choose a LabelMe annotation folder and export a COCO train/valid dataset.\n"
            "Train split controls how many samples go to train; the rest go to valid."
        )
        intro.setWordWrap(True)
        main.addWidget(intro)

        form = QtWidgets.QFormLayout()
        form.setLabelAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)

        self.anno_dir_edit = QtWidgets.QLineEdit(self)
        self.anno_dir_edit.setPlaceholderText(
            "Folder containing LabelMe *.json and images"
        )
        anno_btn = QtWidgets.QPushButton("Browse...", self)
        anno_btn.clicked.connect(self._browse_annotation_dir)
        anno_row = QtWidgets.QHBoxLayout()
        anno_row.addWidget(self.anno_dir_edit, 1)
        anno_row.addWidget(anno_btn)
        form.addRow("Annotation dir:", self._wrap_row(anno_row))

        self.out_dir_edit = QtWidgets.QLineEdit(self)
        self.out_dir_edit.setPlaceholderText(
            "Optional. Defaults to <annotation_dir>_coco_dataset"
        )
        out_btn = QtWidgets.QPushButton("Browse...", self)
        out_btn.clicked.connect(self._browse_output_dir)
        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(self.out_dir_edit, 1)
        out_row.addWidget(out_btn)
        form.addRow("Output dir:", self._wrap_row(out_row))

        self.labels_edit = QtWidgets.QLineEdit(self)
        self.labels_edit.setPlaceholderText(
            "Optional labels.txt. Leave empty to auto-detect labels from JSON."
        )
        labels_btn = QtWidgets.QPushButton("Browse...", self)
        labels_btn.clicked.connect(self._browse_labels_file)
        labels_row = QtWidgets.QHBoxLayout()
        labels_row.addWidget(self.labels_edit, 1)
        labels_row.addWidget(labels_btn)
        form.addRow("Labels file:", self._wrap_row(labels_row))

        split_box = QtWidgets.QWidget(self)
        split_layout = QtWidgets.QHBoxLayout(split_box)
        split_layout.setContentsMargins(0, 0, 0, 0)
        self.train_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, self)
        self.train_slider.setMinimum(10)
        self.train_slider.setMaximum(95)
        self.train_slider.setValue(70)
        self.train_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.train_slider.setTickInterval(5)
        self.train_percent_spin = QtWidgets.QSpinBox(self)
        self.train_percent_spin.setRange(10, 95)
        self.train_percent_spin.setValue(70)
        self.train_percent_spin.setSuffix("%")
        split_layout.addWidget(self.train_slider, 1)
        split_layout.addWidget(self.train_percent_spin, 0)
        form.addRow("Train split:", split_box)

        self.mode_combo = QtWidgets.QComboBox(self)
        self.mode_combo.addItem(
            "Segmentation (COCO polygons per shape)", userData="segmentation"
        )
        self.mode_combo.addItem(
            "Keypoints (strict COCO pose annotations)", userData="keypoints"
        )
        self.mode_combo.setCurrentIndex(0)
        self.mode_combo.setToolTip(
            "Segmentation mode exports polygon masks per shape label. "
            "Keypoints mode exports one annotation per instance with keypoints/num_keypoints/skeleton."
        )
        form.addRow("Output mode:", self.mode_combo)

        self.pose_schema_edit = QtWidgets.QLineEdit(self)
        self.pose_schema_edit.setPlaceholderText(
            "Optional pose_schema.json/.yaml for keypoint order & COCO skeleton"
        )
        pose_btn = QtWidgets.QPushButton("Browse...", self)
        pose_btn.clicked.connect(self._browse_pose_schema_file)
        pose_row = QtWidgets.QHBoxLayout()
        pose_row.addWidget(self.pose_schema_edit, 1)
        pose_row.addWidget(pose_btn)
        form.addRow("Pose schema:", self._wrap_row(pose_row))

        self.recursive_check = QtWidgets.QCheckBox(
            "Search subdirectories recursively", self
        )
        self.recursive_check.setChecked(False)
        form.addRow("", self.recursive_check)

        main.addLayout(form)

        self.summary_label = QtWidgets.QLabel(self)
        self.summary_label.setWordWrap(True)
        self._apply_summary_tone("muted")
        main.addWidget(self.summary_label)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        main.addWidget(buttons)

        self._button_box = buttons

    def _apply_summary_tone(self, tone: str) -> None:
        self._summary_tone = tone
        self.summary_label.setStyleSheet(f"color: {semantic_color(tone, widget=self)};")

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.PaletteChange, QtCore.QEvent.StyleChange):
            self._apply_summary_tone(self._summary_tone)

    def _connect_signals(self) -> None:
        self.anno_dir_edit.textChanged.connect(self._on_annotation_dir_changed)
        self.anno_dir_edit.editingFinished.connect(self._flush_annotation_dir_change)
        self.out_dir_edit.textChanged.connect(self._update_summary)
        self.labels_edit.textChanged.connect(self._update_summary)
        self.pose_schema_edit.textChanged.connect(self._update_summary)
        self.recursive_check.toggled.connect(self._on_recursive_toggled)
        self.train_slider.valueChanged.connect(self.train_percent_spin.setValue)
        self.train_percent_spin.valueChanged.connect(self.train_slider.setValue)
        self.train_percent_spin.valueChanged.connect(self._update_summary)
        self.mode_combo.currentIndexChanged.connect(self._update_summary)

    @staticmethod
    def _wrap_row(layout: QtWidgets.QHBoxLayout) -> QtWidgets.QWidget:
        widget = QtWidgets.QWidget()
        widget.setLayout(layout)
        return widget

    def _browse_annotation_dir(self) -> None:
        start = self.anno_dir_edit.text().strip() or str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select LabelMe annotation directory", start
        )
        if folder:
            self.anno_dir_edit.setText(folder)

    def _browse_output_dir(self) -> None:
        start = self.out_dir_edit.text().strip() or str(Path.home())
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select output directory", start
        )
        if folder:
            self.out_dir_edit.setText(folder)

    def _browse_labels_file(self) -> None:
        start = self.labels_edit.text().strip() or str(Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select labels file (optional)",
            start,
            "Text files (*.txt);;All files (*)",
        )
        if path:
            self.labels_edit.setText(path)

    def _browse_pose_schema_file(self) -> None:
        start = (
            self.pose_schema_edit.text().strip()
            or self.anno_dir_edit.text().strip()
            or str(Path.home())
        )
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select PoseSchema file (optional)",
            start,
            "PoseSchema files (*.json *.yaml *.yml);;All files (*)",
        )
        if path:
            self.pose_schema_edit.setText(path)

    def _on_annotation_dir_changed(self) -> None:
        self._cached_scan = None
        if self.anno_dir_edit.hasFocus():
            self._scan_debounce_timer.start()
            return
        self._scan_debounce_timer.stop()
        self._apply_annotation_dir_change()

    def _flush_annotation_dir_change(self) -> None:
        if self._scan_debounce_timer.isActive():
            self._scan_debounce_timer.stop()
            self._apply_annotation_dir_change()

    def _apply_annotation_dir_change(self) -> None:
        self._cached_scan = None
        self._auto_fill_output_dir()
        self._auto_fill_pose_schema()
        self._update_summary()

    def _on_recursive_toggled(self) -> None:
        self._cached_scan = None
        self._update_summary()

    def _auto_fill_pose_schema(self) -> None:
        current = self.pose_schema_edit.text().strip()
        if current and current != self._last_auto_pose_schema:
            return
        src = self.anno_dir_edit.text().strip()
        if not src:
            if current == self._last_auto_pose_schema:
                self.pose_schema_edit.clear()
                self._last_auto_pose_schema = ""
            return
        found = find_pose_schema_in_dir(src)
        if found is not None:
            new_val = str(found)
            self._last_auto_pose_schema = new_val
            self.pose_schema_edit.setText(new_val)
        elif current == self._last_auto_pose_schema:
            self.pose_schema_edit.clear()
            self._last_auto_pose_schema = ""

    def _auto_fill_output_dir(self) -> None:
        current = self.out_dir_edit.text().strip()
        if current and current != self._last_auto_out_dir:
            return
        src = self.anno_dir_edit.text().strip()
        if not src:
            return
        src_path = Path(src).expanduser()
        new_val = str(src_path.parent / f"{src_path.name}_coco_dataset")
        self._last_auto_out_dir = new_val
        self.out_dir_edit.setText(new_val)

    def _count_valid_pairs(self, annotation_dir: Path) -> tuple[int, int]:
        total_json = 0
        valid_pairs = 0
        disk_frames: Set[Tuple[Path, int]] = set()
        disk_images: Set[Path] = set()
        recursive = bool(self.recursive_check.isChecked())
        json_iter = (
            sorted(annotation_dir.rglob("*.json"))
            if recursive
            else sorted(annotation_dir.glob("*.json"))
        )
        for jf in json_iter:
            if is_non_annotation_json(jf) or is_non_labelme_json(jf):
                continue
            total_json += 1
            try:
                payload = load_labelme_json(jf)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            image_path = resolve_image_path(jf, payload=payload)
            if (image_path is not None and image_path.exists()) or bool(
                payload.get("imageData")
            ):
                valid_pairs += 1
                m_f = _FRAME_SUFFIX_RE.search(jf.stem)
                if m_f:
                    disk_frames.add((_resolve_dir_safe(jf.parent), int(m_f.group(1))))
                if image_path is not None and image_path.exists():
                    disk_images.add(image_path.resolve())
        self._last_disk_frames = disk_frames
        self._last_disk_images = disk_images
        return total_json, valid_pairs

    def _count_valid_store_frames(
        self,
        annotation_dir: Path,
        *,
        disk_frames: Set[Tuple[Path, int]],
        disk_image_paths: Set[Path],
    ) -> tuple[int, int]:
        recursive = bool(self.recursive_check.isChecked())
        ndjson_files = (
            sorted(annotation_dir.rglob("*_annotations.ndjson"))
            if recursive
            else sorted(annotation_dir.glob("*_annotations.ndjson"))
        )
        valid_store_frames = 0
        suffix_len = len(AnnotationStore.STORE_SUFFIX)
        seen_frames: Set[Tuple[Path, int]] = set(disk_frames)
        seen_images = set(disk_image_paths)
        for store_path in ndjson_files:
            store_dir = store_path.parent
            store_dir_key = _resolve_dir_safe(store_dir)
            prefix = store_path.name[:-suffix_len] or store_dir.name
            try:
                records = AnnotationStore(store_path).iter_records()
            except Exception:
                continue
            for fno in sorted(records.keys()):
                try:
                    frame_num = int(fno)
                except (TypeError, ValueError):
                    continue
                frame_key = (store_dir_key, frame_num)
                if frame_key in seen_frames:
                    continue
                rec = records[fno]
                if not isinstance(rec, dict):
                    continue
                synthetic_json = store_dir / f"{prefix}_{frame_num:09d}.json"
                image_path = resolve_image_path(synthetic_json, payload=rec)
                has_image = (image_path is not None and image_path.exists()) or bool(
                    rec.get("imageData")
                )
                if not has_image:
                    continue
                resolved_img = image_path.resolve() if image_path is not None else None
                if resolved_img is not None and resolved_img in seen_images:
                    continue
                if resolved_img is not None:
                    seen_images.add(resolved_img)
                seen_frames.add(frame_key)
                valid_store_frames += 1
        return valid_store_frames, len(ndjson_files)

    def _get_cached_counts(
        self, annotation_dir: Path, *, force_refresh: bool = False
    ) -> tuple[int, int, int, int]:
        resolved = _resolve_dir_safe(annotation_dir)
        recursive = bool(self.recursive_check.isChecked())
        if (
            not force_refresh
            and self._cached_scan is not None
            and self._cached_scan[0] == resolved
            and self._cached_scan[1] == recursive
        ):
            _, _rec, total_json, valid_pairs, valid_store_frames, ndjson_count = (
                self._cached_scan
            )
            return total_json, valid_pairs, valid_store_frames, ndjson_count

        total_json, valid_pairs = self._count_valid_pairs(annotation_dir)
        valid_store_frames, ndjson_count = self._count_valid_store_frames(
            annotation_dir,
            disk_frames=self._last_disk_frames,
            disk_image_paths=self._last_disk_images,
        )

        self._cached_scan = (
            resolved,
            recursive,
            total_json,
            valid_pairs,
            valid_store_frames,
            ndjson_count,
        )
        return total_json, valid_pairs, valid_store_frames, ndjson_count

    def _has_output_conflict(self, src_path: Path, out_raw: str) -> Optional[str]:
        if not out_raw:
            return None
        src_res = _resolve_dir_safe(src_path)
        out_res = _resolve_dir_safe(out_raw)
        if out_res == src_res:
            return "Output directory cannot be the same as the annotation directory."
        if out_res in src_res.parents:
            return "Output directory cannot be a parent of the annotation directory."
        return None

    def _update_summary(self) -> None:
        src = self.anno_dir_edit.text().strip()
        if not src:
            self._apply_summary_tone("muted")
            self.summary_label.setText(
                "Select an annotation directory to preview split."
            )
            return

        src_path = Path(src).expanduser()
        if not src_path.is_dir():
            self._apply_summary_tone("error")
            self.summary_label.setText("Annotation directory does not exist.")
            return

        conflict = self._has_output_conflict(src_path, self.out_dir_edit.text().strip())
        if conflict:
            self._apply_summary_tone("error")
            self.summary_label.setText(f"⚠ {conflict}")
            return

        total_json, valid_pairs, valid_store_frames, ndjson_count = (
            self._get_cached_counts(src_path)
        )
        total_usable = valid_pairs + valid_store_frames
        train_ratio = float(self.train_percent_spin.value()) / 100.0
        train_n = int(round(total_usable * train_ratio))
        valid_n = max(0, total_usable - train_n)
        mode = str(self.mode_combo.currentData() or "segmentation")
        mode_text = (
            "strict COCO keypoints"
            if mode == "keypoints"
            else "COCO instance segmentation"
        )
        source_summary = f"Detected {total_json} LabelMe JSON files, {valid_pairs} valid JSON+image pairs"
        if valid_store_frames > 0:
            source_summary += (
                f" + {valid_store_frames} AnnotationStore frame(s) "
                f"({ndjson_count} NDJSON store(s))"
            )
        elif ndjson_count > 0:
            source_summary += f" ({ndjson_count} AnnotationStore NDJSON file(s) with no additional images)"
        msg = (
            f"{source_summary}. "
            f"Estimated split: train={train_n}, valid={valid_n}. Export mode: {mode_text}."
        )
        self._apply_summary_tone("warning" if total_usable == 0 else "muted")
        self.summary_label.setText(msg)

    def accept(self) -> None:
        annotation_dir = self.anno_dir_edit.text().strip()
        output_dir = self.out_dir_edit.text().strip()
        labels_file = self.labels_edit.text().strip()

        if not annotation_dir:
            QtWidgets.QMessageBox.warning(
                self,
                "Missing annotation directory",
                "Please select an annotation directory.",
            )
            return
        src_path = Path(annotation_dir).expanduser()
        if not src_path.is_dir():
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid annotation directory",
                f"Directory not found:\n{src_path}",
            )
            return

        conflict = self._has_output_conflict(src_path, output_dir)
        if conflict:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid output directory",
                conflict,
            )
            return

        _total_json, valid_pairs, valid_store_frames, _ndjson_count = (
            self._get_cached_counts(src_path, force_refresh=True)
        )
        if (valid_pairs + valid_store_frames) == 0:
            QtWidgets.QMessageBox.warning(
                self,
                "No valid annotations",
                "No valid LabelMe JSON/image pairs or exportable AnnotationStore frames found in the selected directory.",
            )
            return

        if labels_file:
            labels_path = Path(labels_file).expanduser()
            if not labels_path.is_file():
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid labels file",
                    f"Labels file not found:\n{labels_path}",
                )
                return
            self.label_list_text = str(labels_path)
        else:
            self.label_list_text = None

        pose_schema_file = self.pose_schema_edit.text().strip()
        if pose_schema_file:
            ps_path = Path(pose_schema_file).expanduser()
            if not ps_path.is_file():
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid pose schema",
                    f"Pose schema file not found:\n{ps_path}",
                )
                return
            self.pose_schema_path = str(ps_path)
        else:
            self.pose_schema_path = None

        self.annotation_dir = str(src_path)
        self.out_dir = str(Path(output_dir).expanduser()) if output_dir else None
        self.num_train_frames = float(self.train_percent_spin.value()) / 100.0
        self.output_mode = str(self.mode_combo.currentData() or "segmentation")
        self.recursive = bool(self.recursive_check.isChecked())
        super().accept()
