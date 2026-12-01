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
    "input_size": 518,
    "max_res": 1280,
    "max_len": -1,
    "target_fps": -1,
    "metric": False,
    "fp32": False,
    "grayscale": False,
    "save_depth_video": False,
    "save_depth_frames": False,
    "save_point_clouds": False,
    "include_region_labels": False,
    "streaming": True,
}


def _safe_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


class DepthSettingsDialog(QtWidgets.QDialog):
    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("Video Depth Anything Settings"))
        self.setModal(True)
        self.setMinimumWidth(420)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        root.addWidget(
            make_hint_label(
                self.tr(
                    "Configure Video-Depth-Anything encoder size, resolution limits, and output artifacts."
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

        self.input_size_spin = QtWidgets.QSpinBox(model_group)
        self.input_size_spin.setRange(256, 1024)
        self.input_size_spin.setSingleStep(2)
        self.input_size_spin.setSuffix(" px")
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
        self.save_video_chk = QtWidgets.QCheckBox(
            self.tr("Save depth video"), options_group
        )
        self.save_frames_chk = QtWidgets.QCheckBox(
            self.tr("Save depth frames"), options_group
        )
        self.save_point_cloud_chk = QtWidgets.QCheckBox(
            self.tr("Save point cloud CSVs"), options_group
        )
        self.include_region_chk = QtWidgets.QCheckBox(
            self.tr("Include tracking regions in point cloud CSVs"), options_group
        )
        self.streaming_chk = QtWidgets.QCheckBox(
            self.tr("Streaming mode (lower peak memory)"), options_group
        )
        self.streaming_chk.setChecked(True)
        self.save_point_cloud_chk.toggled.connect(self._update_dependent_states)

        flag_layout = QtWidgets.QVBoxLayout()
        flag_layout.setSpacing(6)
        flag_layout.addWidget(self.metric_chk)
        flag_layout.addWidget(self.fp32_chk)
        flag_layout.addWidget(self.grayscale_chk)
        flag_layout.addWidget(self.save_video_chk)
        flag_layout.addWidget(self.save_frames_chk)
        flag_layout.addWidget(self.save_point_cloud_chk)
        flag_layout.addWidget(self.include_region_chk)
        flag_layout.addWidget(self.streaming_chk)
        options_form.addRow(flag_layout)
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

    def _update_dependent_states(self, *_args) -> None:
        self.include_region_chk.setEnabled(self.save_point_cloud_chk.isChecked())

    def reset_to_defaults(self) -> None:
        """Reset all depth controls back to canonical defaults."""
        self._apply_config(DEFAULT_DEPTH_CONFIG)

    def _apply_config(self, cfg: Mapping[str, Any]) -> None:
        encoder = str(cfg.get("encoder") or DEFAULT_DEPTH_CONFIG["encoder"]).strip()
        idx = self.encoder_combo.findText(encoder)
        self.encoder_combo.setCurrentIndex(idx if idx >= 0 else 2)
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
        self.metric_chk.setChecked(coerce_setting_bool(cfg.get("metric"), False))
        self.fp32_chk.setChecked(coerce_setting_bool(cfg.get("fp32"), False))
        self.grayscale_chk.setChecked(coerce_setting_bool(cfg.get("grayscale"), False))
        self.save_video_chk.setChecked(
            coerce_setting_bool(cfg.get("save_depth_video"), False)
        )
        self.save_frames_chk.setChecked(
            coerce_setting_bool(cfg.get("save_depth_frames"), False)
        )
        self.save_point_cloud_chk.setChecked(
            coerce_setting_bool(cfg.get("save_point_clouds"), False)
        )
        self.include_region_chk.setChecked(
            coerce_setting_bool(cfg.get("include_region_labels"), False)
        )
        self.streaming_chk.setChecked(coerce_setting_bool(cfg.get("streaming"), True))
        self._update_dependent_states()

    def values(self) -> dict[str, Any]:
        return {
            "encoder": self.encoder_combo.currentText(),
            "input_size": self.input_size_spin.value(),
            "max_res": self.max_res_spin.value(),
            "max_len": self.max_len_spin.value(),
            "target_fps": self.target_fps_spin.value(),
            "metric": self.metric_chk.isChecked(),
            "fp32": self.fp32_chk.isChecked(),
            "grayscale": self.grayscale_chk.isChecked(),
            "save_depth_video": self.save_video_chk.isChecked(),
            "save_depth_frames": self.save_frames_chk.isChecked(),
            "save_point_clouds": self.save_point_cloud_chk.isChecked(),
            "include_region_labels": self.include_region_chk.isChecked(),
            "streaming": self.streaming_chk.isChecked(),
        }
