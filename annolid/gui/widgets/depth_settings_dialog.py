from __future__ import annotations

from typing import Any, Mapping, Optional

from qtpy import QtWidgets

from annolid.gui.managers.settings_manager import coerce_setting_bool
from annolid.gui.widgets.settings_ui_shared import (
    make_hint_label,
    make_section_group,
)

DEFAULT_DEPTH_CONFIG: dict[str, Any] = {
    "encoder": "vits",
    "device": "auto",
    "input_size": 518,
    "max_res": 1280,
    "max_len": -1,
    "target_fps": -1,
    "metric": False,
    "fp32": False,
    "grayscale": False,
    "show_preview": True,
    "save_depth_video": False,
    "save_depth_frames": False,
    "save_npz": False,
    "save_exr": False,
    "save_point_clouds": False,
    "save_point_cloud_ply": False,
    "include_region_labels": False,
    "focal_length_x": 470.4,
    "focal_length_y": 470.4,
    "output_dir": "",
    "streaming": True,
}


def _safe_int(value: Any, default: int) -> int:
    from annolid.utils.coerce import safe_int as _coerce_safe_int

    return _coerce_safe_int(value, int(default))


def _safe_float(value: Any, default: float) -> float:
    from annolid.utils.coerce import safe_float as _coerce_safe_float

    return _coerce_safe_float(value, float(default))


class DepthSettingsDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Video Depth Anything Settings"))
        self.setModal(True)
        self.setMinimumWidth(480)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        root.addWidget(
            make_hint_label(
                self.tr(
                    "Configure Video-Depth-Anything encoder size, device, resolution limits, and output artifacts."
                ),
                self,
            )
        )

        model_group, model_form = make_section_group(
            self.tr("Model && Resolution"), self
        )
        self.encoder_combo = QtWidgets.QComboBox(model_group)
        self.encoder_combo.addItems(["vitl", "vitb", "vits"])
        self.encoder_combo.setToolTip(
            self.tr("vits = fastest, vitb = balanced, vitl = highest fidelity.")
        )
        model_form.addRow(self.tr("Encoder:"), self.encoder_combo)

        self.device_combo = QtWidgets.QComboBox(model_group)
        self.device_combo.addItems(["auto", "cpu", "cuda", "mps"])
        self.device_combo.setToolTip(
            self.tr(
                "auto selects CUDA/MPS when available; select cpu to avoid GPU out-of-memory errors."
            )
        )
        model_form.addRow(self.tr("Device:"), self.device_combo)

        self.input_size_spin = QtWidgets.QSpinBox(model_group)
        self.input_size_spin.setRange(256, 1024)
        self.input_size_spin.setSingleStep(14)
        self.input_size_spin.setSuffix(" px")
        self.input_size_spin.setToolTip(
            self.tr(
                "Internal network input size (DINOv2 uses 14px patches; 518px default)."
            )
        )
        model_form.addRow(self.tr("Input size:"), self.input_size_spin)

        self.max_res_spin = QtWidgets.QSpinBox(model_group)
        self.max_res_spin.setRange(512, 2048)
        self.max_res_spin.setSingleStep(16)
        self.max_res_spin.setSuffix(" px")
        model_form.addRow(self.tr("Max resolution:"), self.max_res_spin)

        self.max_len_spin = QtWidgets.QSpinBox(model_group)
        self.max_len_spin.setRange(-1, 20000)
        self.max_len_spin.setSingleStep(1)
        self.max_len_spin.setSpecialValueText(self.tr("Unlimited (-1)"))
        model_form.addRow(self.tr("Max frames (-1 = unlimited):"), self.max_len_spin)

        self.target_fps_spin = QtWidgets.QSpinBox(model_group)
        self.target_fps_spin.setRange(-1, 240)
        self.target_fps_spin.setSpecialValueText(self.tr("Original (-1)"))
        model_form.addRow(self.tr("Target FPS (-1 = original):"), self.target_fps_spin)

        out_row = QtWidgets.QHBoxLayout()
        out_row.setContentsMargins(0, 0, 0, 0)
        out_row.setSpacing(6)
        self.output_dir_edit = QtWidgets.QLineEdit(model_group)
        self.output_dir_edit.setPlaceholderText(
            self.tr("Default (<video_dir>/<video_stem>)")
        )
        self.output_dir_edit.setToolTip(
            self.tr(
                "Optional directory for depth.ndjson and exported artifacts. Leave blank to save beside the video."
            )
        )
        self.output_dir_browse_btn = QtWidgets.QPushButton(
            self.tr("Browse..."), model_group
        )
        self.output_dir_browse_btn.clicked.connect(self._browse_output_dir)
        out_row.addWidget(self.output_dir_edit, 1)
        out_row.addWidget(self.output_dir_browse_btn)
        model_form.addRow(self.tr("Output directory:"), out_row)
        root.addWidget(model_group)

        options_group, options_form = make_section_group(
            self.tr("Inference && Outputs"), self
        )
        self.metric_chk = QtWidgets.QCheckBox(
            self.tr("Metric depth model"), options_group
        )
        self.fp32_chk = QtWidgets.QCheckBox(self.tr("Infer with FP32"), options_group)
        self.grayscale_chk = QtWidgets.QCheckBox(
            self.tr("Grayscale overlay"), options_group
        )
        self.show_preview_chk = QtWidgets.QCheckBox(
            self.tr("Show live preview overlay"), options_group
        )
        self.streaming_chk = QtWidgets.QCheckBox(
            self.tr("Streaming mode (lower peak memory)"), options_group
        )
        self.streaming_chk.setChecked(True)
        self.save_video_chk = QtWidgets.QCheckBox(
            self.tr("Save depth video"), options_group
        )
        self.save_frames_chk = QtWidgets.QCheckBox(
            self.tr("Save depth frames"), options_group
        )
        self.save_npz_chk = QtWidgets.QCheckBox(
            self.tr("Save depth stack (.npz)"), options_group
        )
        self.save_exr_chk = QtWidgets.QCheckBox(
            self.tr("Save float32 EXR frames"), options_group
        )
        self.save_exr_chk.setToolTip(
            self.tr("Requires optional OpenEXR and Imath packages.")
        )
        self.save_point_cloud_chk = QtWidgets.QCheckBox(
            self.tr("Save point cloud CSVs"), options_group
        )
        self.save_point_cloud_ply_chk = QtWidgets.QCheckBox(
            self.tr("Save point cloud PLYs"), options_group
        )
        self.include_region_chk = QtWidgets.QCheckBox(
            self.tr("Include tracking regions in point cloud CSVs"), options_group
        )

        self.save_point_cloud_chk.toggled.connect(self._update_dependent_states)
        self.save_point_cloud_ply_chk.toggled.connect(self._update_dependent_states)

        flag_grid = QtWidgets.QGridLayout()
        flag_grid.setContentsMargins(0, 0, 0, 0)
        flag_grid.setHorizontalSpacing(14)
        flag_grid.setVerticalSpacing(6)
        flag_grid.addWidget(self.metric_chk, 0, 0)
        flag_grid.addWidget(self.save_video_chk, 0, 1)
        flag_grid.addWidget(self.fp32_chk, 1, 0)
        flag_grid.addWidget(self.save_frames_chk, 1, 1)
        flag_grid.addWidget(self.grayscale_chk, 2, 0)
        flag_grid.addWidget(self.save_npz_chk, 2, 1)
        flag_grid.addWidget(self.show_preview_chk, 3, 0)
        flag_grid.addWidget(self.save_exr_chk, 3, 1)
        flag_grid.addWidget(self.streaming_chk, 4, 0)
        flag_grid.addWidget(self.save_point_cloud_chk, 4, 1)
        flag_grid.addWidget(self.save_point_cloud_ply_chk, 5, 1)
        flag_grid.addWidget(self.include_region_chk, 6, 0, 1, 2)
        options_form.addRow(flag_grid)

        focal_row = QtWidgets.QHBoxLayout()
        focal_row.setContentsMargins(0, 0, 0, 0)
        focal_row.setSpacing(8)
        self.focal_length_x_spin = QtWidgets.QDoubleSpinBox(options_group)
        self.focal_length_x_spin.setRange(1.0, 100000.0)
        self.focal_length_x_spin.setDecimals(1)
        self.focal_length_x_spin.setSingleStep(10.0)
        self.focal_length_x_spin.setPrefix("fx: ")
        self.focal_length_x_spin.setSuffix(" px")

        self.focal_length_y_spin = QtWidgets.QDoubleSpinBox(options_group)
        self.focal_length_y_spin.setRange(1.0, 100000.0)
        self.focal_length_y_spin.setDecimals(1)
        self.focal_length_y_spin.setSingleStep(10.0)
        self.focal_length_y_spin.setPrefix("fy: ")
        self.focal_length_y_spin.setSuffix(" px")

        focal_row.addWidget(self.focal_length_x_spin, 1)
        focal_row.addWidget(self.focal_length_y_spin, 1)
        options_form.addRow(self.tr("Point-cloud focal lengths:"), focal_row)
        root.addWidget(options_group)

        button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.RestoreDefaults
            | QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        reset_btn = button_box.button(QtWidgets.QDialogButtonBox.RestoreDefaults)
        if reset_btn is not None:
            reset_btn.clicked.connect(self.reset_to_defaults)
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        root.addWidget(button_box)

        self._apply_config(config or {})

    def _browse_output_dir(self) -> None:
        start_dir = self.output_dir_edit.text().strip()
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self,
            self.tr("Select Depth Output Directory"),
            start_dir,
        )
        if chosen:
            self.output_dir_edit.setText(chosen)

    def _update_dependent_states(self, *_args) -> None:
        csv_enabled = self.save_point_cloud_chk.isChecked()
        ply_enabled = self.save_point_cloud_ply_chk.isChecked()
        self.include_region_chk.setEnabled(csv_enabled)
        pc_enabled = csv_enabled or ply_enabled
        self.focal_length_x_spin.setEnabled(pc_enabled)
        self.focal_length_y_spin.setEnabled(pc_enabled)

    def reset_to_defaults(self) -> None:
        """Reset all depth controls back to canonical defaults."""
        self._apply_config(DEFAULT_DEPTH_CONFIG)

    def _apply_config(self, cfg: Mapping[str, Any]) -> None:
        encoder = str(cfg.get("encoder") or DEFAULT_DEPTH_CONFIG["encoder"]).strip()
        idx = self.encoder_combo.findText(encoder)
        self.encoder_combo.setCurrentIndex(idx if idx >= 0 else 2)

        device = (
            str(cfg.get("device") or DEFAULT_DEPTH_CONFIG["device"]).strip().lower()
        )
        dev_idx = self.device_combo.findText(device)
        self.device_combo.setCurrentIndex(dev_idx if dev_idx >= 0 else 0)

        self.input_size_spin.setValue(
            _safe_int(cfg.get("input_size"), DEFAULT_DEPTH_CONFIG["input_size"])
        )
        self.max_res_spin.setValue(
            _safe_int(cfg.get("max_res"), DEFAULT_DEPTH_CONFIG["max_res"])
        )
        self.max_len_spin.setValue(
            _safe_int(cfg.get("max_len"), DEFAULT_DEPTH_CONFIG["max_len"])
        )
        self.target_fps_spin.setValue(
            _safe_int(cfg.get("target_fps"), DEFAULT_DEPTH_CONFIG["target_fps"])
        )
        self.output_dir_edit.setText(str(cfg.get("output_dir") or "").strip())

        self.metric_chk.setChecked(coerce_setting_bool(cfg.get("metric"), False))
        self.fp32_chk.setChecked(coerce_setting_bool(cfg.get("fp32"), False))
        self.grayscale_chk.setChecked(coerce_setting_bool(cfg.get("grayscale"), False))
        self.show_preview_chk.setChecked(
            coerce_setting_bool(cfg.get("show_preview"), True)
        )
        self.save_video_chk.setChecked(
            coerce_setting_bool(cfg.get("save_depth_video"), False)
        )
        self.save_frames_chk.setChecked(
            coerce_setting_bool(cfg.get("save_depth_frames"), False)
        )
        self.save_npz_chk.setChecked(coerce_setting_bool(cfg.get("save_npz"), False))
        self.save_exr_chk.setChecked(coerce_setting_bool(cfg.get("save_exr"), False))
        self.save_point_cloud_chk.setChecked(
            coerce_setting_bool(cfg.get("save_point_clouds"), False)
        )
        self.save_point_cloud_ply_chk.setChecked(
            coerce_setting_bool(cfg.get("save_point_cloud_ply"), False)
        )
        self.include_region_chk.setChecked(
            coerce_setting_bool(cfg.get("include_region_labels"), False)
        )
        self.streaming_chk.setChecked(coerce_setting_bool(cfg.get("streaming"), True))

        fx = _safe_float(
            cfg.get("focal_length_x"), DEFAULT_DEPTH_CONFIG["focal_length_x"]
        )
        fy = _safe_float(
            cfg.get("focal_length_y"), DEFAULT_DEPTH_CONFIG["focal_length_y"]
        )
        self.focal_length_x_spin.setValue(
            fx if fx >= 1.0 else DEFAULT_DEPTH_CONFIG["focal_length_x"]
        )
        self.focal_length_y_spin.setValue(
            fy if fy >= 1.0 else DEFAULT_DEPTH_CONFIG["focal_length_y"]
        )
        self._update_dependent_states()

    def values(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder_combo.currentText(),
            "device": self.device_combo.currentText(),
            "input_size": self.input_size_spin.value(),
            "max_res": self.max_res_spin.value(),
            "max_len": self.max_len_spin.value(),
            "target_fps": self.target_fps_spin.value(),
            "metric": self.metric_chk.isChecked(),
            "fp32": self.fp32_chk.isChecked(),
            "grayscale": self.grayscale_chk.isChecked(),
            "show_preview": self.show_preview_chk.isChecked(),
            "save_depth_video": self.save_video_chk.isChecked(),
            "save_depth_frames": self.save_frames_chk.isChecked(),
            "save_npz": self.save_npz_chk.isChecked(),
            "save_exr": self.save_exr_chk.isChecked(),
            "save_point_clouds": self.save_point_cloud_chk.isChecked(),
            "save_point_cloud_ply": self.save_point_cloud_ply_chk.isChecked(),
            "include_region_labels": self.include_region_chk.isChecked(),
            "focal_length_x": float(self.focal_length_x_spin.value()),
            "focal_length_y": float(self.focal_length_y_spin.value()),
            "output_dir": self.output_dir_edit.text().strip(),
            "streaming": self.streaming_chk.isChecked(),
        }
