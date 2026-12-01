from __future__ import annotations

from typing import Any, Mapping, Optional

from qtpy import QtWidgets

from annolid.gui.managers.settings_manager import coerce_setting_bool
from annolid.gui.widgets.settings_ui_shared import (
    make_hint_label,
    make_path_picker_row,
    make_section_group,
)

DEFAULT_SAM3D_CONFIG: dict[str, Any] = {
    "repo_path": "sam-3d-objects",
    "checkpoints_dir": "",
    "checkpoint_tag": "hf",
    "python_executable": "",
    "output_dir": "",
    "seed": None,
    "compile": False,
    "timeout_s": 3600,
}


def _safe_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


class Sam3DSettingsDialog(QtWidgets.QDialog):
    """Settings dialog for SAM 3D integration."""

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(self.tr("SAM 3D Settings"))
        self.setModal(True)
        self.setMinimumWidth(480)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        root.addWidget(
            make_hint_label(
                self.tr(
                    "Configure the SAM 3D Objects repository, checkpoints, Python environment, and execution limits."
                ),
                self,
            )
        )

        paths_group, paths_form = make_section_group(
            self.tr("Repository && Environment"), self
        )
        self.repo_edit = QtWidgets.QLineEdit(paths_group)
        self.repo_edit.setPlaceholderText("sam-3d-objects (or set SAM3D_HOME)")
        paths_form.addRow(
            self.tr("SAM3D repo:"),
            make_path_picker_row(self.repo_edit, self._browse_repo, parent=paths_group),
        )

        self.checkpoints_edit = QtWidgets.QLineEdit(paths_group)
        self.checkpoints_edit.setPlaceholderText(self.tr("Optional checkpoints folder"))
        paths_form.addRow(
            self.tr("Checkpoints dir:"),
            make_path_picker_row(
                self.checkpoints_edit, self._browse_checkpoints, parent=paths_group
            ),
        )

        self.tag_edit = QtWidgets.QLineEdit(paths_group)
        self.tag_edit.setPlaceholderText("hf")
        paths_form.addRow(self.tr("Checkpoint tag:"), self.tag_edit)

        self.python_edit = QtWidgets.QLineEdit(paths_group)
        self.python_edit.setPlaceholderText(
            self.tr("Optional SAM3D venv Python executable")
        )
        paths_form.addRow(
            self.tr("Python (SAM3D env):"),
            make_path_picker_row(
                self.python_edit, self._browse_python, parent=paths_group
            ),
        )

        self.output_edit = QtWidgets.QLineEdit(paths_group)
        self.output_edit.setPlaceholderText(
            self.tr("Leave empty to write beside the video")
        )
        paths_form.addRow(
            self.tr("Default output dir:"),
            make_path_picker_row(
                self.output_edit, self._browse_output, parent=paths_group
            ),
        )
        root.addWidget(paths_group)

        exec_group, exec_form = make_section_group(self.tr("Execution Options"), self)
        self.seed_spin = QtWidgets.QSpinBox(exec_group)
        self.seed_spin.setRange(-1, 2_147_483_647)
        self.seed_spin.setSpecialValueText(self.tr("Random (-1)"))
        exec_form.addRow(self.tr("Seed (-1 = random):"), self.seed_spin)

        self.compile_chk = QtWidgets.QCheckBox(
            self.tr("Enable torch.compile"), exec_group
        )
        self.compile_chk.setToolTip(
            self.tr("Compile model graphs when supported (first run warms up slower).")
        )
        exec_form.addRow(self.compile_chk)

        self.timeout_spin = QtWidgets.QSpinBox(exec_group)
        self.timeout_spin.setRange(5, 24 * 3600)
        self.timeout_spin.setSingleStep(60)
        self.timeout_spin.setSuffix(" s")
        exec_form.addRow(self.tr("Timeout:"), self.timeout_spin)
        root.addWidget(exec_group)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.RestoreDefaults
            | QtWidgets.QDialogButtonBox.Ok
            | QtWidgets.QDialogButtonBox.Cancel,
            parent=self,
        )
        reset_btn = buttons.button(QtWidgets.QDialogButtonBox.RestoreDefaults)
        if reset_btn is not None:
            reset_btn.clicked.connect(self.reset_to_defaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._apply_config(config or {})

    def reset_to_defaults(self) -> None:
        """Reset all SAM 3D settings controls to default values."""
        self._apply_config(DEFAULT_SAM3D_CONFIG)

    def _apply_config(self, cfg: Mapping[str, Any]) -> None:
        self.repo_edit.setText(
            str(cfg.get("repo_path") or DEFAULT_SAM3D_CONFIG["repo_path"])
        )
        self.checkpoints_edit.setText(str(cfg.get("checkpoints_dir") or ""))
        self.tag_edit.setText(
            str(cfg.get("checkpoint_tag") or DEFAULT_SAM3D_CONFIG["checkpoint_tag"])
        )
        self.python_edit.setText(str(cfg.get("python_executable") or ""))
        self.output_edit.setText(str(cfg.get("output_dir") or ""))
        raw_seed = cfg.get("seed")
        self.seed_spin.setValue(
            -1 if raw_seed in (None, "") else _safe_int(raw_seed, -1)
        )
        self.compile_chk.setChecked(coerce_setting_bool(cfg.get("compile"), False))
        self.timeout_spin.setValue(
            _safe_int(cfg.get("timeout_s"), DEFAULT_SAM3D_CONFIG["timeout_s"])
        )

    def _browse_repo(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select SAM3D repository")
        )
        if path:
            self.repo_edit.setText(path)

    def _browse_checkpoints(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select checkpoints directory")
        )
        if path:
            self.checkpoints_edit.setText(path)

    def _browse_python(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, self.tr("Select Python executable")
        )
        if path:
            self.python_edit.setText(path)

    def _browse_output(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.tr("Select output directory")
        )
        if path:
            self.output_edit.setText(path)

    def values(self) -> dict[str, Any]:
        seed_val = self.seed_spin.value()
        return {
            "repo_path": self.repo_edit.text().strip(),
            "checkpoints_dir": self.checkpoints_edit.text().strip(),
            "checkpoint_tag": self.tag_edit.text().strip() or "hf",
            "python_executable": self.python_edit.text().strip(),
            "output_dir": self.output_edit.text().strip(),
            "seed": None if seed_val < 0 else seed_val,
            "compile": self.compile_chk.isChecked(),
            "timeout_s": self.timeout_spin.value(),
        }
