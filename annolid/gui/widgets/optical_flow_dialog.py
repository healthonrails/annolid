from __future__ import annotations

from typing import Optional, Tuple, Union

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.settings_ui_shared import apply_status_label_tone
from annolid.motion.optical_flow import (
    DEFAULT_FARNEBACK_ITERATIONS,
    DEFAULT_FARNEBACK_LEVELS,
    DEFAULT_FARNEBACK_POLY_N,
    DEFAULT_FARNEBACK_POLY_SIGMA,
    DEFAULT_FARNEBACK_PYR_SCALE,
    DEFAULT_FARNEBACK_WINSIZE,
    OPTICAL_FLOW_BACKEND_LABELS,
    OPTICAL_FLOW_VISUALIZATIONS,
    OpticalFlowPreferences,
    normalize_optical_flow_backend,
    optical_flow_backend_combo_index,
    torch_farneback_supports_parameters,
)


class FlowOptionsDialog(QtWidgets.QDialog):
    """Simple dialog to pick optical-flow backend, visualization, and overlay options."""

    def __init__(
        self,
        parent=None,
        *,
        default_backend: str = "farneback",
        default_raft_model: str = "small",
        default_viz: str = "quiver",
        default_opacity: Union[int, float] = 70,
        default_quiver_step: int = 16,
        default_quiver_gain: Union[int, float] = 1.0,
        default_stable_hsv: bool = True,
        default_pyr_scale: Union[int, float] = DEFAULT_FARNEBACK_PYR_SCALE,
        default_levels: int = DEFAULT_FARNEBACK_LEVELS,
        default_winsize: int = DEFAULT_FARNEBACK_WINSIZE,
        default_iterations: int = DEFAULT_FARNEBACK_ITERATIONS,
        default_poly_n: int = DEFAULT_FARNEBACK_POLY_N,
        default_poly_sigma: Union[int, float] = DEFAULT_FARNEBACK_POLY_SIGMA,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Optical Flow Settings")

        backend_label = QtWidgets.QLabel("Flow backend:")
        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.addItems(list(OPTICAL_FLOW_BACKEND_LABELS))
        self.backend_combo.setCurrentIndex(
            optical_flow_backend_combo_index(default_backend)
        )

        raft_label = QtWidgets.QLabel("RAFT model:")
        self.raft_combo = QtWidgets.QComboBox()
        self.raft_combo.addItems(["small", "large"])
        raft_val = (
            str(default_raft_model).lower()
            if default_raft_model is not None
            else "small"
        )
        self.raft_combo.setCurrentIndex(1 if raft_val == "large" else 0)

        viz_label = QtWidgets.QLabel("Overlay visualization:")
        self.viz_combo = QtWidgets.QComboBox()
        self.viz_combo.addItems(list(OPTICAL_FLOW_VISUALIZATIONS))
        viz_val = str(default_viz).lower() if default_viz is not None else "quiver"
        viz_idx = (
            list(OPTICAL_FLOW_VISUALIZATIONS).index(viz_val)
            if viz_val in OPTICAL_FLOW_VISUALIZATIONS
            else 0
        )
        self.viz_combo.setCurrentIndex(viz_idx)

        opacity_label = QtWidgets.QLabel("Overlay opacity:")
        self.opacity_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        try:
            opacity_default = int(round(float(default_opacity)))
        except Exception:
            opacity_default = 70
        self.opacity_slider.setValue(max(0, min(100, opacity_default)))
        self.opacity_value_label = QtWidgets.QLabel(f"{self.opacity_slider.value()}%")
        self.opacity_slider.valueChanged.connect(
            lambda v: self.opacity_value_label.setText(f"{int(v)}%")
        )

        self.stable_hsv_checkbox = QtWidgets.QCheckBox(
            "Stable HSV magnitude across frames"
        )
        self.stable_hsv_checkbox.setChecked(bool(default_stable_hsv))

        # Farneback params
        self.farneback_group = QtWidgets.QGroupBox("Farneback parameters")
        farneback_form = QtWidgets.QFormLayout(self.farneback_group)

        self.pyr_scale_spin = QtWidgets.QDoubleSpinBox()
        self.pyr_scale_spin.setRange(0.05, 0.99)
        self.pyr_scale_spin.setSingleStep(0.05)
        self.pyr_scale_spin.setValue(
            float(
                DEFAULT_FARNEBACK_PYR_SCALE
                if default_pyr_scale is None
                else default_pyr_scale
            )
        )

        self.levels_spin = QtWidgets.QSpinBox()
        self.levels_spin.setRange(1, 10)
        self.levels_spin.setValue(
            int(DEFAULT_FARNEBACK_LEVELS if default_levels is None else default_levels)
        )

        self.winsize_spin = QtWidgets.QSpinBox()
        self.winsize_spin.setRange(1, 127)
        self.winsize_spin.setSingleStep(2)  # prefer odd sizes
        winsize_default = max(
            1,
            int(
                DEFAULT_FARNEBACK_WINSIZE
                if default_winsize is None
                else default_winsize
            ),
        )
        if winsize_default % 2 == 0:
            winsize_default = min(127, winsize_default + 1)
        self.winsize_spin.setValue(winsize_default)

        self.iterations_spin = QtWidgets.QSpinBox()
        self.iterations_spin.setRange(1, 50)
        self.iterations_spin.setValue(
            int(
                DEFAULT_FARNEBACK_ITERATIONS
                if default_iterations is None
                else default_iterations
            )
        )

        self.poly_n_spin = QtWidgets.QSpinBox()
        self.poly_n_spin.setRange(3, 15)
        self.poly_n_spin.setSingleStep(2)  # enforce odd sizes
        poly_n_default = max(
            3,
            int(DEFAULT_FARNEBACK_POLY_N if default_poly_n is None else default_poly_n),
        )
        if poly_n_default % 2 == 0:
            poly_n_default = min(15, poly_n_default + 1)
        self.poly_n_spin.setValue(poly_n_default)

        self.poly_sigma_spin = QtWidgets.QDoubleSpinBox()
        self.poly_sigma_spin.setRange(0.5, 5.0)
        self.poly_sigma_spin.setSingleStep(0.05)
        self.poly_sigma_spin.setValue(
            float(
                DEFAULT_FARNEBACK_POLY_SIGMA
                if default_poly_sigma is None
                else default_poly_sigma
            )
        )

        farneback_form.addRow(QtWidgets.QLabel("Pyramid scale:"), self.pyr_scale_spin)
        farneback_form.addRow(QtWidgets.QLabel("Levels:"), self.levels_spin)
        farneback_form.addRow(QtWidgets.QLabel("Window size:"), self.winsize_spin)
        farneback_form.addRow(QtWidgets.QLabel("Iterations:"), self.iterations_spin)
        farneback_form.addRow(QtWidgets.QLabel("Poly N:"), self.poly_n_spin)
        farneback_form.addRow(QtWidgets.QLabel("Poly Sigma:"), self.poly_sigma_spin)
        self.farneback_hint_label = QtWidgets.QLabel("")
        self.farneback_hint_label.setWordWrap(True)
        apply_status_label_tone(self.farneback_hint_label, "warning", font_size_px=11)
        self.farneback_hint_label.setVisible(False)
        farneback_form.addRow(self.farneback_hint_label)

        self.quiver_group = QtWidgets.QGroupBox("Quiver options")
        quiver_form = QtWidgets.QFormLayout(self.quiver_group)
        self.quiver_step_spin = QtWidgets.QSpinBox()
        self.quiver_step_spin.setRange(4, 64)
        self.quiver_step_spin.setSingleStep(2)
        self.quiver_step_spin.setValue(
            int(16 if default_quiver_step is None else default_quiver_step)
        )
        self.quiver_gain_spin = QtWidgets.QDoubleSpinBox()
        self.quiver_gain_spin.setRange(0.1, 10.0)
        self.quiver_gain_spin.setSingleStep(0.1)
        self.quiver_gain_spin.setValue(
            float(1.0 if default_quiver_gain is None else default_quiver_gain)
        )
        quiver_form.addRow(QtWidgets.QLabel("Step (density):"), self.quiver_step_spin)
        quiver_form.addRow(
            QtWidgets.QLabel("Gain (arrow length):"), self.quiver_gain_spin
        )

        form_layout = QtWidgets.QFormLayout()
        form_layout.addRow(backend_label, self.backend_combo)
        form_layout.addRow(raft_label, self.raft_combo)
        form_layout.addRow(viz_label, self.viz_combo)
        opacity_layout = QtWidgets.QHBoxLayout()
        opacity_layout.addWidget(self.opacity_slider)
        opacity_layout.addWidget(self.opacity_value_label)
        form_layout.addRow(opacity_label, opacity_layout)
        form_layout.addRow(self.stable_hsv_checkbox)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.RestoreDefaults
            | QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel
        )
        reset_btn = buttons.button(QtWidgets.QDialogButtonBox.RestoreDefaults)
        if reset_btn is not None:
            reset_btn.clicked.connect(self.reset_to_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QtWidgets.QVBoxLayout()
        layout.addLayout(form_layout)
        layout.addWidget(self.farneback_group)
        layout.addWidget(self.quiver_group)
        layout.addWidget(buttons)
        self.setLayout(layout)

        self.viz_combo.currentIndexChanged.connect(self._update_enabled_states)
        self.backend_combo.currentIndexChanged.connect(self._update_enabled_states)
        self.winsize_spin.valueChanged.connect(self._update_enabled_states)
        self.poly_n_spin.valueChanged.connect(self._update_enabled_states)
        self._update_enabled_states()

    def reset_to_defaults(self) -> None:
        """Reset all optical flow controls back to canonical defaults."""
        defaults = OpticalFlowPreferences()
        self.backend_combo.setCurrentIndex(
            optical_flow_backend_combo_index(defaults.backend)
        )
        self.raft_combo.setCurrentIndex(1 if defaults.raft_model == "large" else 0)
        viz_idx = (
            list(OPTICAL_FLOW_VISUALIZATIONS).index(defaults.visualization)
            if defaults.visualization in OPTICAL_FLOW_VISUALIZATIONS
            else 0
        )
        self.viz_combo.setCurrentIndex(viz_idx)
        self.opacity_slider.setValue(int(defaults.opacity))
        self.stable_hsv_checkbox.setChecked(bool(defaults.stable_hsv))
        self.pyr_scale_spin.setValue(float(defaults.farneback_pyr_scale))
        self.levels_spin.setValue(int(defaults.farneback_levels))
        self.winsize_spin.setValue(int(defaults.farneback_winsize))
        self.iterations_spin.setValue(int(defaults.farneback_iterations))
        self.poly_n_spin.setValue(int(defaults.farneback_poly_n))
        self.poly_sigma_spin.setValue(float(defaults.farneback_poly_sigma))
        self.quiver_step_spin.setValue(int(defaults.quiver_step))
        self.quiver_gain_spin.setValue(float(defaults.quiver_gain))
        self._update_enabled_states()

    def _update_enabled_states(self) -> None:
        is_quiver = self.viz_combo.currentText().strip().lower() == "quiver"
        self.quiver_group.setEnabled(is_quiver)
        self.stable_hsv_checkbox.setEnabled(not is_quiver)
        backend = self._backend_value()
        is_raft = backend == "raft"
        self.raft_combo.setEnabled(is_raft)
        self.farneback_group.setEnabled(not is_raft)
        show_legacy_hint = backend == "farneback_torch" and not (
            torch_farneback_supports_parameters(
                winsize=int(self.winsize_spin.value()),
                poly_n=int(self.poly_n_spin.value()),
            )
        )
        if show_legacy_hint:
            self.farneback_hint_label.setText(
                f"Legacy winsize=1, poly_n=3 falls back to OpenCV Farneback. "
                f"Use winsize={DEFAULT_FARNEBACK_WINSIZE} and poly_n={DEFAULT_FARNEBACK_POLY_N} "
                f"to run Torch/GPU Farneback."
            )
        else:
            self.farneback_hint_label.setText("")
        self.farneback_hint_label.setVisible(show_legacy_hint)

    def _backend_value(self) -> str:
        return normalize_optical_flow_backend(self.backend_combo.currentText())

    def preferences(self) -> Optional[OpticalFlowPreferences]:
        if self.result() != QtWidgets.QDialog.Accepted:
            return None
        winsize = max(1, int(self.winsize_spin.value()))
        if winsize % 2 == 0:
            winsize = min(127, winsize + 1)
        poly_n = max(3, int(self.poly_n_spin.value()))
        if poly_n % 2 == 0:
            poly_n = min(15, poly_n + 1)
        return OpticalFlowPreferences(
            backend=self._backend_value(),
            raft_model=self.raft_combo.currentText().strip().lower(),
            visualization=self.viz_combo.currentText().strip().lower(),
            opacity=int(self.opacity_slider.value()),
            quiver_step=int(self.quiver_step_spin.value()),
            quiver_gain=float(self.quiver_gain_spin.value()),
            stable_hsv=bool(self.stable_hsv_checkbox.isChecked()),
            farneback_pyr_scale=float(self.pyr_scale_spin.value()),
            farneback_levels=int(self.levels_spin.value()),
            farneback_winsize=winsize,
            farneback_iterations=int(self.iterations_spin.value()),
            farneback_poly_n=poly_n,
            farneback_poly_sigma=float(self.poly_sigma_spin.value()),
        )

    def values(
        self,
    ) -> Optional[
        Tuple[str, str, str, int, int, float, bool, float, int, int, int, int, float]
    ]:
        prefs = self.preferences()
        if prefs is None:
            return None
        return (
            prefs.backend,
            prefs.raft_model,
            prefs.visualization,
            prefs.opacity,
            prefs.quiver_step,
            prefs.quiver_gain,
            prefs.stable_hsv,
            prefs.farneback_pyr_scale,
            prefs.farneback_levels,
            prefs.farneback_winsize,
            prefs.farneback_iterations,
            prefs.farneback_poly_n,
            prefs.farneback_poly_sigma,
        )
