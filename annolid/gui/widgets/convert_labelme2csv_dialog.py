from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Callable, List

from qtpy import QtCore, QtGui
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from annolid.annotation.labelme2csv import convert_json_to_csv
from annolid.gui.qt_threads import configure_worker_thread_stack
from annolid.postprocessing.zone_schema import load_zone_shapes
from annolid.services.export import export_pose_dataset
from annolid.utils.annotation_store import load_labelme_json

_RETIRING_EXPORT_WORKERS: List[QtCore.QThread] = []


class _LabelmeExportWorker(QtCore.QThread):
    """Run LabelMe CSV and pose export off the GUI thread."""

    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(
        self, fn: Callable[[], Any], parent: QtCore.QObject | None = None
    ) -> None:
        super().__init__(parent)
        configure_worker_thread_stack(self)
        self._fn = fn

    def run(self) -> None:
        try:
            self.succeeded.emit(self._fn())
        except Exception as exc:
            self.failed.emit(str(exc))


class LabelmeJsonToCsvDialog(QDialog):
    def __init__(self):
        super().__init__()
        self.json_folder_path: str | None = None
        self._worker: _LabelmeExportWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        self.setWindowTitle("Export Tracking CSV(s)")
        self.setMinimumWidth(680)

        root = QVBoxLayout(self)

        intro = QLabel(
            "Export tracking outputs from LabelMe JSON predictions. "
            "Optionally apply zone occupancy policy rules to create a corrected tracked CSV.",
            self,
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        root.addWidget(self._build_source_group())
        root.addWidget(self._build_output_group())
        root.addWidget(self._build_zone_policy_group())
        root.addLayout(self._build_buttons())

        self._refresh_ui_state()

    def _build_source_group(self) -> QGroupBox:
        box = QGroupBox("Source", self)
        layout = QFormLayout(box)

        folder_row = QHBoxLayout()
        self.txt_selected_folder = QLineEdit(self)
        self.txt_selected_folder.setPlaceholderText("Select JSON folder")
        self.txt_selected_folder.setReadOnly(True)
        folder_row.addWidget(self.txt_selected_folder)

        self.btn_select_folder = QPushButton("Browse…", self)
        self.btn_select_folder.clicked.connect(self.select_folder)
        folder_row.addWidget(self.btn_select_folder)
        layout.addRow("JSON folder", folder_row)

        return box

    def _build_output_group(self) -> QGroupBox:
        box = QGroupBox("Outputs", self)
        layout = QVBoxLayout(box)

        self.generate_tracking_checkbox = QCheckBox("Generate *_tracking.csv", self)
        self.generate_tracking_checkbox.setChecked(True)
        self.generate_tracking_checkbox.toggled.connect(self._refresh_ui_state)
        layout.addWidget(self.generate_tracking_checkbox)

        self.generate_tracked_checkbox = QCheckBox("Generate *_tracked.csv", self)
        self.generate_tracked_checkbox.setChecked(True)
        self.generate_tracked_checkbox.toggled.connect(self._refresh_ui_state)
        layout.addWidget(self.generate_tracked_checkbox)

        self.force_rewrite_tracking_checkbox = QCheckBox(
            "Force rewrite *_tracking.csv even when all frames already exist",
            self,
        )
        self.force_rewrite_tracking_checkbox.setChecked(False)
        layout.addWidget(self.force_rewrite_tracking_checkbox)

        self.generate_pose_export_checkbox = QCheckBox(
            "Also export pose-model compatible output (DeepLabCut / SimBA / B-SOiD / SLEAP)",
            self,
        )
        self.generate_pose_export_checkbox.setChecked(False)
        self.generate_pose_export_checkbox.toggled.connect(self._refresh_ui_state)
        layout.addWidget(self.generate_pose_export_checkbox)

        pose_opts_row = QHBoxLayout()
        pose_opts_row.addWidget(QLabel("Pose format:", self))
        self.pose_export_format_combo = QComboBox(self)
        self.pose_export_format_combo.addItem(
            "DeepLabCut / SimBA / B-SOiD CSV (*_dlc.csv)", "deeplabcut-csv"
        )
        self.pose_export_format_combo.addItem(
            "DeepLabCut HDF5 (*_dlc.h5)", "deeplabcut-h5"
        )
        self.pose_export_format_combo.addItem(
            "SLEAP Analysis HDF5 (*.analysis.h5)", "sleap-h5"
        )
        self.pose_export_format_combo.addItem("SLEAP Project (*.slp)", "sleap-slp")
        pose_opts_row.addWidget(self.pose_export_format_combo, 1)

        pose_opts_row.addWidget(QLabel("Shapes:", self))
        self.pose_export_shape_mode_combo = QComboBox(self)
        self.pose_export_shape_mode_combo.addItem("Auto", "auto")
        self.pose_export_shape_mode_combo.addItem("Keypoints only", "points")
        self.pose_export_shape_mode_combo.addItem("Centroids", "centroids")
        self.pose_export_shape_mode_combo.addItem("All", "all")
        self.pose_export_shape_mode_combo.addItem("Body-parts → 7-kp", "body_parts")
        pose_opts_row.addWidget(self.pose_export_shape_mode_combo)
        layout.addLayout(pose_opts_row)

        return box

    def _build_zone_policy_group(self) -> QGroupBox:
        box = QGroupBox("Optional Zone Policy", self)
        layout = QFormLayout(box)

        self.apply_zone_policy_checkbox = QCheckBox(
            "Apply zone occupancy policy rules to tracked CSV", self
        )
        self.apply_zone_policy_checkbox.setChecked(False)
        self.apply_zone_policy_checkbox.toggled.connect(self._refresh_ui_state)
        layout.addRow(self.apply_zone_policy_checkbox)

        policy_row = QHBoxLayout()
        self.zone_policy_path_edit = QLineEdit(self)
        self.zone_policy_path_edit.setPlaceholderText("Select zone policy JSON file")
        policy_row.addWidget(self.zone_policy_path_edit)

        self.zone_policy_browse_btn = QPushButton("Browse…", self)
        self.zone_policy_browse_btn.clicked.connect(self._choose_zone_policy_file)
        policy_row.addWidget(self.zone_policy_browse_btn)
        layout.addRow("Policy JSON", policy_row)

        zone_row = QHBoxLayout()
        self.zone_file_path_edit = QLineEdit(self)
        self.zone_file_path_edit.setPlaceholderText(
            "Optional zone JSON file (auto-detected if empty)"
        )
        zone_row.addWidget(self.zone_file_path_edit)

        self.zone_file_browse_btn = QPushButton("Browse…", self)
        self.zone_file_browse_btn.clicked.connect(self._choose_zone_file)
        zone_row.addWidget(self.zone_file_browse_btn)
        layout.addRow("Zone JSON", zone_row)

        self.export_policy_audit_checkbox = QCheckBox(
            "Export policy audit CSV (*_tracked_zone_corrected_audit.csv)", self
        )
        self.export_policy_audit_checkbox.setChecked(True)
        layout.addRow(self.export_policy_audit_checkbox)

        hint = QLabel(
            "Policy rules are applied to the tracked table only. "
            "JSON annotations and raw centroid extraction are not modified.",
            self,
        )
        hint.setWordWrap(True)
        layout.addRow(hint)
        return box

    def _build_buttons(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addStretch(1)

        self.btn_run = QPushButton("Export", self)
        self.btn_run.clicked.connect(self._on_export_clicked)
        row.addWidget(self.btn_run)

        self.btn_close = QPushButton("Close", self)
        self.btn_close.clicked.connect(self.close)
        row.addWidget(self.btn_close)
        return row

    def _refresh_ui_state(self) -> None:
        running = self._worker is not None and self._worker.isRunning()
        has_folder = bool(self.json_folder_path)
        pose_enabled = self.generate_pose_export_checkbox.isChecked()
        has_output = (
            self.generate_tracking_checkbox.isChecked()
            or self.generate_tracked_checkbox.isChecked()
            or pose_enabled
        )
        tracked_enabled = self.generate_tracked_checkbox.isChecked()
        policy_enabled = self.apply_zone_policy_checkbox.isChecked() and tracked_enabled

        self.btn_run.setEnabled((not running) and has_folder and has_output)
        self.btn_select_folder.setEnabled(not running)
        self.pose_export_format_combo.setEnabled((not running) and pose_enabled)
        self.pose_export_shape_mode_combo.setEnabled((not running) and pose_enabled)
        self.apply_zone_policy_checkbox.setEnabled((not running) and tracked_enabled)
        self.zone_policy_path_edit.setEnabled((not running) and policy_enabled)
        self.zone_policy_browse_btn.setEnabled((not running) and policy_enabled)
        self.zone_file_path_edit.setEnabled((not running) and policy_enabled)
        self.zone_file_browse_btn.setEnabled((not running) and policy_enabled)
        self.export_policy_audit_checkbox.setEnabled((not running) and policy_enabled)

    @staticmethod
    def _folder_sibling_path(json_folder_path: str, suffix: str) -> Path:
        folder = Path(json_folder_path)
        if folder.name:
            return folder.parent / f"{folder.name}{suffix}"
        trimmed = str(json_folder_path).rstrip("/\\")
        return Path(f"{trimmed}{suffix}")

    @classmethod
    def _default_pose_export_path(
        cls, json_folder_path: str, target_format: str
    ) -> Path:
        if target_format == "deeplabcut-h5":
            return cls._folder_sibling_path(json_folder_path, "_dlc.h5")
        if target_format == "sleap-h5":
            return cls._folder_sibling_path(json_folder_path, ".analysis.h5")
        if target_format == "sleap-slp":
            return cls._folder_sibling_path(json_folder_path, ".slp")
        return cls._folder_sibling_path(json_folder_path, "_dlc.csv")

    @classmethod
    def _default_tracking_csv_path(cls, json_folder_path: str) -> Path:
        return cls._folder_sibling_path(json_folder_path, "_tracking.csv")

    @classmethod
    def _default_tracked_csv_path(cls, json_folder_path: str) -> Path:
        return cls._folder_sibling_path(json_folder_path, "_tracked.csv")

    @classmethod
    def _default_zone_corrected_tracked_csv_path(cls, json_folder_path: str) -> Path:
        return cls._folder_sibling_path(json_folder_path, "_tracked_zone_corrected.csv")

    def _suggest_zone_file(self, json_folder_path: str) -> Path | None:
        folder = Path(json_folder_path)
        candidate = folder.parent / f"{folder.name}_zones.json"
        if candidate.exists() and candidate.is_file():
            return candidate
        return None

    def select_folder(self) -> None:
        folder_dialog = QFileDialog(self)
        folder_dialog.setFileMode(QFileDialog.Directory)
        folder_dialog.setNameFilter("JSON files (*.json)")
        folder_dialog.setOption(QFileDialog.ShowDirsOnly, True)
        folder_dialog.setWindowTitle("Select JSON folder")
        if not folder_dialog.exec_():
            return

        folder_path = folder_dialog.selectedFiles()[0]
        self.json_folder_path = folder_path
        self.txt_selected_folder.setText(folder_path)

        suggested_zone = self._suggest_zone_file(folder_path)
        if suggested_zone is not None and not self.zone_file_path_edit.text().strip():
            self.zone_file_path_edit.setText(str(suggested_zone))

        self._refresh_ui_state()

    def _choose_zone_policy_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Zone Occupancy Policy JSON",
            str(Path(self.json_folder_path).parent) if self.json_folder_path else "",
            "JSON files (*.json)",
        )
        if path:
            self.zone_policy_path_edit.setText(path)

    def _choose_zone_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Zone JSON",
            str(Path(self.json_folder_path).parent) if self.json_folder_path else "",
            "JSON files (*.json)",
        )
        if path:
            self.zone_file_path_edit.setText(path)

    def _load_zone_specs(
        self, explicit_zone_path: str | None
    ) -> tuple[list, str | None]:
        if explicit_zone_path:
            zone_path = Path(explicit_zone_path).expanduser()
        elif self.json_folder_path:
            zone_path = self._suggest_zone_file(self.json_folder_path)
            if zone_path is None:
                return [], None
        else:
            return [], None

        if zone_path is None or not zone_path.exists() or not zone_path.is_file():
            return [], None

        payload = load_labelme_json(zone_path)
        specs = load_zone_shapes(payload)
        return specs, str(zone_path)

    def _apply_zone_policy_to_tracked_csv(
        self,
        tracked_csv_path: Path,
        *,
        json_folder_path: str,
        policy_path_raw: str,
        zone_file_raw: str | None,
        export_audit: bool,
    ) -> tuple[Path, Path | None, str | None]:
        if not policy_path_raw:
            raise ValueError(
                "Zone policy is enabled but no policy JSON file was selected."
            )

        zone_specs, resolved_zone_path = self._load_zone_specs(zone_file_raw)

        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError(
                "Zone occupancy policy post-processing requires 'pandas' for "
                "DataFrame operations. Install it with: pip install pandas"
            ) from exc

        from annolid.postprocessing.zone_occupancy_policy import (
            apply_zone_occupancy_policy_file,
        )

        tracked_df = pd.read_csv(tracked_csv_path)
        result = apply_zone_occupancy_policy_file(
            tracked_df,
            zone_specs,
            policy_path_raw,
        )

        corrected_path = self._default_zone_corrected_tracked_csv_path(json_folder_path)
        result.dataframe.to_csv(corrected_path, index=False)

        audit_path: Path | None = None
        if export_audit:
            audit_path = corrected_path.with_name(
                f"{corrected_path.stem}_audit{corrected_path.suffix}"
            )
            result.audit.to_csv(audit_path, index=False)

        zone_message: str | None = None
        if not zone_specs:
            zone_message = (
                "No zone shapes were loaded. Policy was applied only to existing zone columns "
                "already present in tracked CSV."
            )
            if resolved_zone_path:
                zone_message = (
                    f"Zone JSON loaded from {resolved_zone_path} but no valid zone shapes were found. "
                    "Policy was applied only to existing zone columns in tracked CSV."
                )

        return corrected_path, audit_path, zone_message

    def _on_export_clicked(self) -> None:
        self._start_conversion_worker(wait_for_completion=False)

    def run_conversion(self) -> None:
        self._start_conversion_worker(wait_for_completion=True)

    def _start_conversion_worker(self, *, wait_for_completion: bool) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        export_tracking = self.generate_tracking_checkbox.isChecked()
        export_tracked = self.generate_tracked_checkbox.isChecked()
        export_pose = self.generate_pose_export_checkbox.isChecked()
        if not (export_tracking or export_tracked or export_pose):
            QMessageBox.warning(
                self,
                "No Output Selected",
                "Select at least one output file type.",
            )
            return

        if not self.json_folder_path:
            QMessageBox.warning(self, "Missing Source", "Select a JSON folder first.")
            return

        apply_zone_policy = (
            self.apply_zone_policy_checkbox.isChecked() and export_tracked
        )
        policy_path_raw = self.zone_policy_path_edit.text().strip()
        if apply_zone_policy and not policy_path_raw:
            QMessageBox.warning(
                self,
                "Missing Zone Policy",
                "Select a zone policy JSON file or disable zone policy application.",
            )
            return

        json_folder_path = self.json_folder_path
        force_rewrite = self.force_rewrite_tracking_checkbox.isChecked()
        zone_file_raw = self.zone_file_path_edit.text().strip() or None
        export_audit = self.export_policy_audit_checkbox.isChecked()
        pose_fmt = str(self.pose_export_format_combo.currentData() or "deeplabcut-csv")
        pose_shape_mode = str(self.pose_export_shape_mode_combo.currentData() or "auto")

        def _job() -> dict[str, Any]:
            tracking_csv_path = self._default_tracking_csv_path(json_folder_path)
            tracked_csv_path = self._default_tracked_csv_path(json_folder_path)

            if export_tracking or export_tracked:
                convert_json_to_csv(
                    json_folder_path,
                    csv_file=str(tracking_csv_path),
                    tracked_csv_file=(
                        str(tracked_csv_path) if export_tracked else None
                    ),
                    force_rewrite_tracking_csv=force_rewrite,
                    include_tracking_output=export_tracking,
                )

            corrected_path = None
            audit_path = None
            zone_message = None
            if apply_zone_policy:
                corrected_path, audit_path, zone_message = (
                    self._apply_zone_policy_to_tracked_csv(
                        tracked_csv_path,
                        json_folder_path=json_folder_path,
                        policy_path_raw=policy_path_raw,
                        zone_file_raw=zone_file_raw,
                        export_audit=export_audit,
                    )
                )

            pose_output_path = None
            if export_pose:
                pose_target = self._default_pose_export_path(json_folder_path, pose_fmt)
                pose_summary = export_pose_dataset(
                    json_folder_path,
                    pose_target,
                    target_format=pose_fmt,
                    shape_mode=pose_shape_mode,
                    fill_missing_frames=pose_fmt
                    in ("deeplabcut-csv", "deeplabcut-h5", "sleap-h5"),
                )
                pose_output_path = pose_summary.get("output_path") or str(pose_target)

            return {
                "export_tracking": export_tracking,
                "export_tracked": export_tracked,
                "tracking_csv_path": tracking_csv_path,
                "tracked_csv_path": tracked_csv_path,
                "corrected_path": corrected_path,
                "audit_path": audit_path,
                "zone_message": zone_message,
                "pose_output_path": pose_output_path,
            }

        worker = _LabelmeExportWorker(_job, parent=self)
        self._worker = worker
        loop = QtCore.QEventLoop(self) if wait_for_completion else None
        worker.succeeded.connect(self._on_conversion_succeeded)
        worker.failed.connect(self._on_conversion_failed)
        worker.finished.connect(self._on_conversion_finished)
        if loop is not None:
            worker.finished.connect(loop.quit)
        self._refresh_ui_state()
        worker.start()
        if loop is not None and worker.isRunning():
            loop.exec_()
        if loop is not None:
            QApplication.processEvents()

    def _on_conversion_succeeded(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        zone_message = payload.get("zone_message")
        if zone_message:
            QMessageBox.information(self, "Zone Policy", str(zone_message))
        lines = ["Export completed successfully."]
        if payload.get("export_tracking"):
            lines.append(f"- Tracking CSV: {payload['tracking_csv_path']}")
        if payload.get("export_tracked"):
            lines.append(f"- Tracked CSV: {payload['tracked_csv_path']}")
        if payload.get("corrected_path") is not None:
            lines.append(f"- Zone-corrected tracked CSV: {payload['corrected_path']}")
        if payload.get("audit_path") is not None:
            lines.append(f"- Zone policy audit CSV: {payload['audit_path']}")
        if payload.get("pose_output_path") is not None:
            lines.append(f"- Pose-compatible export: {payload['pose_output_path']}")
        QMessageBox.information(self, "Success", "\n".join(lines))

    def _on_conversion_failed(self, error_text: str) -> None:
        QMessageBox.critical(self, "Error", f"An error occurred: {error_text}")

    def _on_conversion_finished(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        self._refresh_ui_state()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        worker = self._worker
        self._worker = None
        if worker is not None:
            for sig, slot in (
                (worker.succeeded, self._on_conversion_succeeded),
                (worker.failed, self._on_conversion_failed),
                (worker.finished, self._on_conversion_finished),
            ):
                with contextlib.suppress(Exception):
                    sig.disconnect(slot)
            if worker.isRunning() and not worker.wait(1500):
                worker.setParent(None)
                _RETIRING_EXPORT_WORKERS.append(worker)

                def _drop(w: QtCore.QThread = worker) -> None:
                    with contextlib.suppress(ValueError):
                        _RETIRING_EXPORT_WORKERS.remove(w)
                    with contextlib.suppress(Exception):
                        w.deleteLater()

                with contextlib.suppress(Exception):
                    worker.finished.connect(_drop)
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    dialog = LabelmeJsonToCsvDialog()
    dialog.show()
    sys.exit(app.exec_())
