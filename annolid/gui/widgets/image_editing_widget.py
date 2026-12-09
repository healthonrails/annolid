from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shlex
import tempfile
import threading
import time
from typing import List, Optional, Tuple
import uuid

import numpy as np
from PIL import Image
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.workers import FlexibleWorker
from annolid.image_editing.errors import ImageEditingError
from annolid.image_editing.factory import (
    StableDiffusionCppPresetConfig,
    create_backend,
)
from annolid.image_editing.presets import list_stable_diffusion_cpp_presets
from annolid.image_editing.types import (
    ImageEditMode,
    ImageEditRequest,
    ImageEditResult,
)

try:
    from annolid.utils.annotation_compat import shape_to_mask  # type: ignore
except (ImportError, OSError):
    shape_to_mask = None  # type: ignore

logger = logging.getLogger(__name__)

_MAX_CACHED_DIFFUSERS_MODELS = 2
_MAX_PREVIEW_TEMP_FILES = 24


@dataclass(frozen=True)
class ImageEditingConfig:
    """Model-agnostic configuration emitted by ``ImageEditingWidget``."""

    backend: str
    mode: ImageEditMode
    prompt: str
    negative_prompt: str
    width: int
    height: int
    steps: int
    cfg_scale: float
    seed: Optional[int]
    strength: float
    num_images: int

    # Mask & reference controls
    mask_dilate: int = 0
    mask_feather: int = 0
    preserve_unmasked: bool = True
    ref_image_paths: Tuple[str, ...] = ()

    # OpenCV (zero-ML)
    inpaint_method: str = "telea"
    inpaint_radius: float = 5.0

    # Diffusers (any Hugging Face model ID or local checkpoint)
    model_id: str = ""
    device: str = "auto"
    dtype: str = "auto"
    local_files_only: bool = False
    cpu_offload: bool = False

    # OpenAI-compatible HTTP API
    api_base_url: str = "https://api.openai.com/v1"
    api_model: str = ""
    api_key_env: str = "OPENAI_API_KEY"
    api_timeout_s: float = 120.0

    # stable-diffusion.cpp
    sd_cli_path: str = ""
    sdcpp_model_path: str = ""
    preset: Optional[str] = None
    quant: Optional[str] = None
    llm_quant: Optional[str] = None
    extra_args: Tuple[str, ...] = ()


class ImageEditingWidget(QtWidgets.QWidget):
    """Model-agnostic dock form for local, Diffusers, sd-cli, and HTTP image editing."""

    runRequested = QtCore.Signal(object)
    cancelRequested = QtCore.Signal()
    unloadRequested = QtCore.Signal()
    matchFrameSizeRequested = QtCore.Signal()
    loadPreviewOnCanvasRequested = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._ref_image_paths: List[str] = []
        self._result_paths: List[Path] = []
        self._result_index: int = 0
        self._build_ui()

    def _build_ui(self) -> None:
        self.backend_combo = QtWidgets.QComboBox()
        self.backend_combo.addItem(
            "OpenCV (No ML — Inpaint & Filters)", userData="opencv"
        )
        self.backend_combo.addItem(
            "Diffusers (Any HF / Local Model)", userData="diffusers"
        )
        self.backend_combo.addItem(
            "HTTP / OpenAI-Compatible API", userData="openai_compat"
        )
        self.backend_combo.addItem("stable-diffusion.cpp (sd-cli)", userData="sdcpp")
        self.backend_combo.addItem("Pillow (lightweight demo)", userData="pillow")
        self.backend_combo.currentIndexChanged.connect(self._sync_backend_panel)

        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItem("Inpaint Selected Shapes", userData="inpaint")
        self.mode_combo.addItem("Frame → Image (img2img)", userData="image_to_image")
        self.mode_combo.addItem("Text → Image", userData="text_to_image")
        self.mode_combo.addItem("Reference Image Edit", userData="ref_image_edit")
        self.mode_combo.currentIndexChanged.connect(self._sync_mode_controls)

        self.prompt_edit = QtWidgets.QPlainTextEdit()
        self.prompt_edit.setPlaceholderText(
            "Describe the edit or generation (e.g. 'remove object', 'denoise', 'sunny background')"
        )
        self.prompt_edit.setMaximumHeight(76)

        self.negative_prompt_edit = QtWidgets.QLineEdit()
        self.negative_prompt_edit.setPlaceholderText("Optional negative prompt")

        # Dimensions row + match active frame button
        self.width_spin = QtWidgets.QSpinBox()
        self.width_spin.setRange(64, 4096)
        self.width_spin.setValue(512)

        self.height_spin = QtWidgets.QSpinBox()
        self.height_spin.setRange(64, 4096)
        self.height_spin.setValue(512)

        self.match_size_button = QtWidgets.QPushButton("Match Frame")
        self.match_size_button.setToolTip(
            "Copy width and height from the currently loaded frame"
        )
        self.match_size_button.clicked.connect(self.matchFrameSizeRequested.emit)

        size_row = QtWidgets.QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QtWidgets.QLabel("×"))
        size_row.addWidget(self.height_spin)
        size_row.addWidget(self.match_size_button)

        self.steps_spin = QtWidgets.QSpinBox()
        self.steps_spin.setRange(1, 200)
        self.steps_spin.setValue(20)

        self.cfg_spin = QtWidgets.QDoubleSpinBox()
        self.cfg_spin.setRange(0.0, 30.0)
        self.cfg_spin.setDecimals(2)
        self.cfg_spin.setValue(5.0)

        self.seed_edit = QtWidgets.QLineEdit()
        self.seed_edit.setPlaceholderText("Blank = random")

        self.strength_spin = QtWidgets.QDoubleSpinBox()
        self.strength_spin.setRange(0.0, 1.0)
        self.strength_spin.setDecimals(2)
        self.strength_spin.setSingleStep(0.05)
        self.strength_spin.setValue(0.75)

        self.num_images_spin = QtWidgets.QSpinBox()
        self.num_images_spin.setRange(1, 16)
        self.num_images_spin.setValue(1)

        # Mask controls (inpaint)
        self.mask_dilate_spin = QtWidgets.QSpinBox()
        self.mask_dilate_spin.setRange(0, 64)
        self.mask_dilate_spin.setValue(2)
        self.mask_dilate_spin.setSuffix(" px")

        self.mask_feather_spin = QtWidgets.QSpinBox()
        self.mask_feather_spin.setRange(0, 64)
        self.mask_feather_spin.setValue(2)
        self.mask_feather_spin.setSuffix(" px")

        self.preserve_unmasked_cb = QtWidgets.QCheckBox("Preserve pixels outside mask")
        self.preserve_unmasked_cb.setChecked(True)

        # Reference images row (ref_image_edit)
        self.ref_images_label = QtWidgets.QLabel("No reference images selected")
        self.ref_images_label.setWordWrap(True)
        self.add_ref_button = QtWidgets.QPushButton("Add Ref…")
        self.add_ref_button.clicked.connect(self._browse_ref_images)
        self.clear_ref_button = QtWidgets.QPushButton("Clear")
        self.clear_ref_button.clicked.connect(self._clear_ref_images)
        ref_row = QtWidgets.QHBoxLayout()
        ref_row.setContentsMargins(0, 0, 0, 0)
        ref_row.addWidget(self.add_ref_button)
        ref_row.addWidget(self.clear_ref_button)
        self.ref_controls_container = QtWidgets.QWidget()
        ref_v = QtWidgets.QVBoxLayout(self.ref_controls_container)
        ref_v.setContentsMargins(0, 0, 0, 0)
        ref_v.addLayout(ref_row)
        ref_v.addWidget(self.ref_images_label)

        # Backend-specific stacked panels
        self.backend_stack = QtWidgets.QStackedWidget()
        self._backend_panel_indices: dict[str, int] = {}

        # Panel 0: OpenCV
        opencv_panel = QtWidgets.QWidget()
        opencv_form = QtWidgets.QFormLayout(opencv_panel)
        opencv_form.setContentsMargins(0, 0, 0, 0)
        self.inpaint_method_combo = QtWidgets.QComboBox()
        self.inpaint_method_combo.addItem("Telea (fast marching)", userData="telea")
        self.inpaint_method_combo.addItem("Navier-Stokes (fluid)", userData="ns")
        self.inpaint_radius_spin = QtWidgets.QDoubleSpinBox()
        self.inpaint_radius_spin.setRange(1.0, 50.0)
        self.inpaint_radius_spin.setValue(5.0)
        self.inpaint_radius_spin.setSuffix(" px")
        opencv_form.addRow("Inpaint method", self.inpaint_method_combo)
        opencv_form.addRow("Inpaint radius", self.inpaint_radius_spin)
        self._backend_panel_indices["opencv"] = self.backend_stack.addWidget(
            opencv_panel
        )

        # Panel 1: Diffusers (model-agnostic)
        diffusers_panel = QtWidgets.QWidget()
        diffusers_form = QtWidgets.QFormLayout(diffusers_panel)
        diffusers_form.setContentsMargins(0, 0, 0, 0)
        self.model_id_edit = QtWidgets.QLineEdit()
        self.model_id_edit.setPlaceholderText(
            "Any HF model id or local checkpoint path"
        )
        browse_model_btn = QtWidgets.QPushButton("…")
        browse_model_btn.setMaximumWidth(28)
        browse_model_btn.setToolTip("Browse for a local checkpoint or model folder")
        browse_model_btn.clicked.connect(self._browse_diffusers_model)
        model_row = QtWidgets.QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.addWidget(self.model_id_edit)
        model_row.addWidget(browse_model_btn)

        self.device_edit = QtWidgets.QLineEdit("auto")
        self.device_edit.setPlaceholderText("auto|cuda|mps|cpu")
        self.dtype_edit = QtWidgets.QLineEdit("auto")
        self.dtype_edit.setPlaceholderText("auto|bfloat16|float16|float32")
        self.local_files_only_cb = QtWidgets.QCheckBox("Local cache only (offline)")
        self.cpu_offload_cb = QtWidgets.QCheckBox("CPU offload (low VRAM CUDA)")
        self.unload_button = QtWidgets.QPushButton("Unload Cached Models")
        self.unload_button.clicked.connect(self.unloadRequested.emit)
        diffusers_form.addRow("Model id / path", model_row)
        diffusers_form.addRow("Device", self.device_edit)
        diffusers_form.addRow("Dtype", self.dtype_edit)
        diffusers_form.addRow("", self.local_files_only_cb)
        diffusers_form.addRow("", self.cpu_offload_cb)
        diffusers_form.addRow("", self.unload_button)
        self._backend_panel_indices["diffusers"] = self.backend_stack.addWidget(
            diffusers_panel
        )

        # Panel 2: OpenAI-compatible HTTP API
        api_panel = QtWidgets.QWidget()
        api_form = QtWidgets.QFormLayout(api_panel)
        api_form.setContentsMargins(0, 0, 0, 0)
        self.api_base_url_edit = QtWidgets.QLineEdit("https://api.openai.com/v1")
        self.api_base_url_edit.setPlaceholderText(
            "https://api.openai.com/v1 or http://localhost:8080/v1"
        )
        self.api_model_edit = QtWidgets.QLineEdit()
        self.api_model_edit.setPlaceholderText("Any model supported by your endpoint")
        self.api_key_env_edit = QtWidgets.QLineEdit("OPENAI_API_KEY")
        self.api_key_env_edit.setPlaceholderText("Env var holding API key")
        api_form.addRow("API base URL", self.api_base_url_edit)
        api_form.addRow("API model", self.api_model_edit)
        api_form.addRow("API key env", self.api_key_env_edit)
        self._backend_panel_indices["openai_compat"] = self.backend_stack.addWidget(
            api_panel
        )

        # Panel 3: stable-diffusion.cpp
        sdcpp_panel = QtWidgets.QWidget()
        sdcpp_form = QtWidgets.QFormLayout(sdcpp_panel)
        sdcpp_form.setContentsMargins(0, 0, 0, 0)
        self.sd_cli_edit = QtWidgets.QLineEdit()
        self.sd_cli_edit.setPlaceholderText("Path to sd-cli (blank = auto from PATH)")
        browse_sdcli_btn = QtWidgets.QPushButton("…")
        browse_sdcli_btn.setMaximumWidth(28)
        browse_sdcli_btn.clicked.connect(self._browse_sd_cli)
        sdcli_row = QtWidgets.QHBoxLayout()
        sdcli_row.setContentsMargins(0, 0, 0, 0)
        sdcli_row.addWidget(self.sd_cli_edit)
        sdcli_row.addWidget(browse_sdcli_btn)

        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.addItem("(custom local weights)", userData=None)
        for preset in list_stable_diffusion_cpp_presets():
            self.preset_combo.addItem(preset, userData=preset)

        self.sdcpp_model_edit = QtWidgets.QLineEdit()
        self.sdcpp_model_edit.setPlaceholderText(
            "Monolithic .safetensors/.gguf checkpoint (optional)"
        )
        browse_sdcpp_model_btn = QtWidgets.QPushButton("…")
        browse_sdcpp_model_btn.setMaximumWidth(28)
        browse_sdcpp_model_btn.clicked.connect(self._browse_sdcpp_model)
        sdcpp_model_row = QtWidgets.QHBoxLayout()
        sdcpp_model_row.setContentsMargins(0, 0, 0, 0)
        sdcpp_model_row.addWidget(self.sdcpp_model_edit)
        sdcpp_model_row.addWidget(browse_sdcpp_model_btn)

        self.quant_edit = QtWidgets.QLineEdit()
        self.quant_edit.setPlaceholderText("Preset quant (e.g. Q4_K_M)")
        self.llm_quant_edit = QtWidgets.QLineEdit()
        self.llm_quant_edit.setPlaceholderText("Encoder quant (e.g. Q8_0)")
        self.extra_args_edit = QtWidgets.QLineEdit()
        self.extra_args_edit.setPlaceholderText("Extra sd-cli flags (shell-quoted)")

        sdcpp_form.addRow("sd-cli", sdcli_row)
        sdcpp_form.addRow("Preset", self.preset_combo)
        sdcpp_form.addRow("Model file", sdcpp_model_row)
        sdcpp_form.addRow("Preset quant", self.quant_edit)
        sdcpp_form.addRow("Encoder quant", self.llm_quant_edit)
        sdcpp_form.addRow("Extra args", self.extra_args_edit)
        self._backend_panel_indices["sdcpp"] = self.backend_stack.addWidget(sdcpp_panel)

        # Panel 4: Pillow demo
        pillow_panel = QtWidgets.QWidget()
        pillow_layout = QtWidgets.QVBoxLayout(pillow_panel)
        pillow_layout.setContentsMargins(0, 0, 0, 0)
        pillow_note = QtWidgets.QLabel(
            "Lightweight Pillow demo backend (no external model required)."
        )
        pillow_note.setWordWrap(True)
        pillow_layout.addWidget(pillow_note)
        self._backend_panel_indices["pillow"] = self.backend_stack.addWidget(
            pillow_panel
        )

        # Action row
        self.run_button = QtWidgets.QPushButton("Run")
        self.run_button.clicked.connect(self._emit_request)
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancelRequested.emit)

        action_row = QtWidgets.QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.addWidget(self.run_button, 1)
        action_row.addWidget(self.cancel_button)

        self.auto_load_canvas_cb = QtWidgets.QCheckBox(
            "Auto-load generated image onto canvas"
        )
        self.auto_load_canvas_cb.setChecked(False)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setWordWrap(True)

        # Non-destructive multi-image preview strip
        self.preview_group = QtWidgets.QGroupBox("Result Preview")
        preview_layout = QtWidgets.QVBoxLayout(self.preview_group)
        preview_layout.setContentsMargins(6, 6, 6, 6)
        self.preview_label = QtWidgets.QLabel("No result yet")
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setMinimumHeight(140)
        self.preview_label.setFrameShape(QtWidgets.QFrame.StyledPanel)
        preview_layout.addWidget(self.preview_label)

        nav_row = QtWidgets.QHBoxLayout()
        self.prev_result_button = QtWidgets.QPushButton("◀")
        self.prev_result_button.setMaximumWidth(32)
        self.prev_result_button.clicked.connect(lambda: self._step_preview(-1))
        self.result_counter_label = QtWidgets.QLabel("0 / 0")
        self.result_counter_label.setAlignment(QtCore.Qt.AlignCenter)
        self.next_result_button = QtWidgets.QPushButton("▶")
        self.next_result_button.setMaximumWidth(32)
        self.next_result_button.clicked.connect(lambda: self._step_preview(1))
        self.save_result_button = QtWidgets.QPushButton("Save As…")
        self.save_result_button.clicked.connect(self._save_current_preview)
        self.apply_canvas_button = QtWidgets.QPushButton("Load on Canvas")
        self.apply_canvas_button.clicked.connect(self._apply_current_preview)
        nav_row.addWidget(self.prev_result_button)
        nav_row.addWidget(self.result_counter_label)
        nav_row.addWidget(self.next_result_button)
        nav_row.addStretch(1)
        nav_row.addWidget(self.save_result_button)
        nav_row.addWidget(self.apply_canvas_button)
        preview_layout.addLayout(nav_row)
        self.preview_group.setVisible(False)

        # Assemble main form
        form = QtWidgets.QFormLayout()
        form.addRow("Backend", self.backend_combo)
        form.addRow("Mode", self.mode_combo)
        form.addRow("Prompt", self.prompt_edit)
        form.addRow("Negative", self.negative_prompt_edit)
        form.addRow("Size", size_row)
        form.addRow("Steps", self.steps_spin)
        form.addRow("CFG scale", self.cfg_spin)
        form.addRow("Seed", self.seed_edit)
        form.addRow("Strength", self.strength_spin)
        form.addRow("# Images", self.num_images_spin)
        form.addRow("Mask dilate", self.mask_dilate_spin)
        form.addRow("Mask feather", self.mask_feather_spin)
        form.addRow("", self.preserve_unmasked_cb)
        form.addRow("Ref images", self.ref_controls_container)

        scroll_content = QtWidgets.QWidget()
        content_layout = QtWidgets.QVBoxLayout(scroll_content)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.addLayout(form)
        content_layout.addWidget(self.backend_stack)
        content_layout.addWidget(self.auto_load_canvas_cb)
        content_layout.addLayout(action_row)
        content_layout.addWidget(self.status_label)
        content_layout.addWidget(self.preview_group)
        content_layout.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(scroll_content)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._sync_backend_panel()
        self._sync_mode_controls()

    def _sync_backend_panel(self) -> None:
        backend = str(self.backend_combo.currentData() or "opencv")
        idx = self._backend_panel_indices.get(backend, 0)
        self.backend_stack.setCurrentIndex(idx)
        uses_diffusion_params = backend in {"diffusers", "sdcpp"}
        self.steps_spin.setEnabled(uses_diffusion_params)
        self.cfg_spin.setEnabled(uses_diffusion_params)
        self.negative_prompt_edit.setEnabled(uses_diffusion_params)

    def _sync_mode_controls(self) -> None:
        mode = str(self.mode_combo.currentData() or "inpaint")
        is_inpaint = mode == "inpaint"
        is_ref = mode == "ref_image_edit"
        self.mask_dilate_spin.setEnabled(is_inpaint)
        self.mask_feather_spin.setEnabled(is_inpaint)
        self.preserve_unmasked_cb.setEnabled(is_inpaint)
        self.ref_controls_container.setVisible(is_ref)
        self.strength_spin.setEnabled(mode != "text_to_image")

    def _browse_diffusers_model(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Local Model Checkpoint (or Cancel to pick folder)",
            "",
            "Checkpoints (*.safetensors *.ckpt *.pt *.bin);;All Files (*)",
        )
        if not chosen:
            chosen = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select Local Diffusers Model Directory"
            )
        if chosen:
            self.model_id_edit.setText(chosen)

    def _browse_sd_cli(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Select sd-cli Executable"
        )
        if chosen:
            self.sd_cli_edit.setText(chosen)

    def _browse_sdcpp_model(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select stable-diffusion.cpp Checkpoint",
            "",
            "Models (*.safetensors *.gguf *.ckpt);;All Files (*)",
        )
        if chosen:
            self.sdcpp_model_edit.setText(chosen)

    def _browse_ref_images(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Reference Images",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if chosen:
            self._ref_image_paths.extend(chosen)
            self._update_ref_label()

    def _clear_ref_images(self) -> None:
        self._ref_image_paths.clear()
        self._update_ref_label()

    def _update_ref_label(self) -> None:
        if not self._ref_image_paths:
            self.ref_images_label.setText("No reference images selected")
        else:
            names = [Path(p).name for p in self._ref_image_paths]
            self.ref_images_label.setText(
                f"{len(names)} file(s): "
                + ", ".join(names[:4])
                + (" …" if len(names) > 4 else "")
            )

    def set_result_paths(self, paths: List[Path]) -> None:
        self._result_paths = list(paths)
        self._result_index = 0
        self.preview_group.setVisible(bool(self._result_paths))
        self._render_preview()

    def _step_preview(self, delta: int) -> None:
        if not self._result_paths:
            return
        self._result_index = (self._result_index + int(delta)) % len(self._result_paths)
        self._render_preview()

    def _render_preview(self) -> None:
        total = len(self._result_paths)
        if total == 0:
            self.preview_label.setPixmap(QtGui.QPixmap())
            self.preview_label.setText("No result yet")
            self.result_counter_label.setText("0 / 0")
            self.prev_result_button.setEnabled(False)
            self.next_result_button.setEnabled(False)
            return

        current = self._result_paths[self._result_index]
        pm = QtGui.QPixmap(str(current))
        if not pm.isNull():
            scaled = pm.scaled(
                280,
                180,
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            self.preview_label.setPixmap(scaled)
        else:
            self.preview_label.setText(current.name)
        self.result_counter_label.setText(f"{self._result_index + 1} / {total}")
        self.prev_result_button.setEnabled(total > 1)
        self.next_result_button.setEnabled(total > 1)

    def _save_current_preview(self) -> None:
        if not self._result_paths:
            return
        src = self._result_paths[self._result_index]
        chosen, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Edited Image",
            src.name,
            "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg)",
        )
        if not chosen:
            return
        dest = Path(chosen).expanduser()
        if not dest.suffix:
            dest = dest.with_suffix(".png")
        with Image.open(src) as im:
            _save_pil_atomic(im.convert("RGB"), dest)
        self.status_label.setText(f"Saved: {dest.name}")

    def _apply_current_preview(self) -> None:
        if not self._result_paths:
            return
        self.loadPreviewOnCanvasRequested.emit(
            str(self._result_paths[self._result_index])
        )

    def _emit_request(self) -> None:
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QtWidgets.QMessageBox.warning(
                self, "Missing prompt", "Please enter a prompt."
            )
            return

        backend = str(self.backend_combo.currentData() or "opencv")
        mode = self.mode_combo.currentData()

        seed_text = self.seed_edit.text().strip()
        seed_value: Optional[int] = None
        if seed_text:
            try:
                seed_value = int(seed_text)
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self, "Invalid seed", "Seed must be a whole integer or blank."
                )
                return

        extra_text = self.extra_args_edit.text().strip()
        try:
            extra_args = tuple(shlex.split(extra_text)) if extra_text else ()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid extra arguments",
                f"Could not parse extra sd-cli arguments: {exc}",
            )
            return

        cfg = ImageEditingConfig(
            backend=backend,
            mode=mode,
            prompt=prompt,
            negative_prompt=self.negative_prompt_edit.text().strip(),
            width=int(self.width_spin.value()),
            height=int(self.height_spin.value()),
            steps=int(self.steps_spin.value()),
            cfg_scale=float(self.cfg_spin.value()),
            seed=seed_value,
            strength=float(self.strength_spin.value()),
            num_images=int(self.num_images_spin.value()),
            mask_dilate=int(self.mask_dilate_spin.value()),
            mask_feather=int(self.mask_feather_spin.value()),
            preserve_unmasked=self.preserve_unmasked_cb.isChecked(),
            ref_image_paths=tuple(self._ref_image_paths),
            inpaint_method=str(self.inpaint_method_combo.currentData() or "telea"),
            inpaint_radius=float(self.inpaint_radius_spin.value()),
            model_id=self.model_id_edit.text().strip(),
            device=self.device_edit.text().strip() or "auto",
            dtype=self.dtype_edit.text().strip() or "auto",
            local_files_only=self.local_files_only_cb.isChecked(),
            cpu_offload=self.cpu_offload_cb.isChecked(),
            api_base_url=self.api_base_url_edit.text().strip()
            or "https://api.openai.com/v1",
            api_model=self.api_model_edit.text().strip(),
            api_key_env=self.api_key_env_edit.text().strip() or "OPENAI_API_KEY",
            sd_cli_path=self.sd_cli_edit.text().strip(),
            sdcpp_model_path=self.sdcpp_model_edit.text().strip(),
            preset=self.preset_combo.currentData(),
            quant=self.quant_edit.text().strip() or None,
            llm_quant=self.llm_quant_edit.text().strip() or None,
            extra_args=extra_args,
        )
        self.runRequested.emit(cfg)


class ImageEditingDockWidget(QtWidgets.QDockWidget):
    """Dock host managing background execution, bounded model caching, and previews."""

    def __init__(self, window: QtWidgets.QMainWindow) -> None:
        super().__init__(window.tr("Image Editing"), window)
        self.window = window
        self.setObjectName("ImageEditingDock")

        self.editor_widget = ImageEditingWidget(self)
        self.editor_widget.runRequested.connect(self._handle_request)
        self.editor_widget.cancelRequested.connect(self.cancel_job)
        self.editor_widget.unloadRequested.connect(self.unload_cached_backends)
        self.editor_widget.matchFrameSizeRequested.connect(
            self._match_active_frame_size
        )
        self.editor_widget.loadPreviewOnCanvasRequested.connect(
            self._load_result_on_canvas
        )
        self.setWidget(self.editor_widget)
        self.setFeatures(
            QtWidgets.QDockWidget.DockWidgetMovable
            | QtWidgets.QDockWidget.DockWidgetFloatable
            | QtWidgets.QDockWidget.DockWidgetClosable
        )

        self._thread: Optional[QtCore.QThread] = None
        self._worker: Optional[FlexibleWorker] = None
        self._active_backend: Optional[object] = None
        self._cancel_requested: bool = False
        self._run_started_mono: float = 0.0
        self._cache_lock = threading.Lock()
        self._diffusers_backend_cache: OrderedDict[tuple, object] = OrderedDict()
        self._owned_temp_paths: List[Path] = []
        self._pinned_temp_paths: set[Path] = set()

        self._load_persisted_preferences()
        self.destroyed.connect(lambda *_: self.shutdown())

    def show_or_raise(self) -> None:
        if self.isHidden():
            self.show()
        self.raise_()

    def _set_status_text(self, text: str) -> None:
        try:
            self.editor_widget.status_label.setText(text)
        except RuntimeError:
            pass

    def cancel_job(self) -> None:
        self._cancel_requested = True
        with self._cache_lock:
            backend = self._active_backend
        if backend is not None and hasattr(backend, "cancel"):
            try:
                backend.cancel()
            except (RuntimeError, OSError, AttributeError, ImageEditingError):
                logger.debug(
                    "Failed cancelling active image-editing backend", exc_info=True
                )
        if self._worker is not None:
            try:
                self._worker.request_stop()
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Failed requesting stop on image-editing worker", exc_info=True
                )
        self._set_status_text("Cancelling…")

    def unload_cached_backends(self) -> None:
        with self._cache_lock:
            cached_items = list(self._diffusers_backend_cache.values())
            self._diffusers_backend_cache.clear()
        for backend in cached_items:
            if hasattr(backend, "unload"):
                try:
                    backend.unload()
                except (RuntimeError, OSError, AttributeError, ImageEditingError):
                    logger.debug(
                        "Failed unloading cached image-editing backend", exc_info=True
                    )
        self._set_status_text("Cached models unloaded.")

    def _cleanup_unpinned_temp_files(self, *, keep_recent: int = 0) -> None:
        keep_limit = max(0, int(keep_recent))
        removable = [
            p for p in self._owned_temp_paths if p not in self._pinned_temp_paths
        ]
        if keep_limit > 0:
            to_delete = removable[:-keep_limit]
        else:
            to_delete = removable
        for path in to_delete:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        deleted_set = set(to_delete)
        self._owned_temp_paths = [
            p for p in self._owned_temp_paths if p not in deleted_set
        ]

    def shutdown(self, wait_ms: int = 2000) -> None:
        """Cancel any active worker, unload cached weights, and clean temp previews."""
        self.cancel_job()
        if self._thread is not None:
            try:
                self._thread.quit()
                self._thread.wait(int(wait_ms))
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed waiting for image-editing thread shutdown", exc_info=True
                )
        self._worker = None
        self._thread = None
        with self._cache_lock:
            self._active_backend = None
        self.unload_cached_backends()
        self._cleanup_unpinned_temp_files(keep_recent=0)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self._save_persisted_preferences()
        super().closeEvent(event)

    def _clear_worker(self) -> None:
        self.shutdown()

    def _settings_object(self):
        return getattr(self.window, "settings", None)

    def _load_persisted_preferences(self) -> None:
        settings = self._settings_object()
        if settings is None or not hasattr(settings, "value"):
            return
        try:
            backend = str(settings.value("image_editing/backend", "") or "").strip()
            if backend:
                idx = self.editor_widget.backend_combo.findData(backend)
                if idx >= 0:
                    self.editor_widget.backend_combo.setCurrentIndex(idx)
            for key, widget in (
                ("image_editing/model_id", self.editor_widget.model_id_edit),
                ("image_editing/device", self.editor_widget.device_edit),
                ("image_editing/dtype", self.editor_widget.dtype_edit),
                ("image_editing/api_base_url", self.editor_widget.api_base_url_edit),
                ("image_editing/api_model", self.editor_widget.api_model_edit),
                ("image_editing/api_key_env", self.editor_widget.api_key_env_edit),
                ("image_editing/sd_cli_path", self.editor_widget.sd_cli_edit),
            ):
                val = settings.value(key, "")
                if isinstance(val, str) and val.strip():
                    widget.setText(val.strip())
        except (RuntimeError, OSError, TypeError, ValueError, AttributeError):
            logger.debug(
                "Failed loading persisted image-editing preferences", exc_info=True
            )

    def _save_persisted_preferences(self) -> None:
        settings = self._settings_object()
        if settings is None or not hasattr(settings, "setValue"):
            return
        try:
            # Persist only non-secret model/backend configuration (never raw API keys).
            settings.setValue(
                "image_editing/backend",
                str(self.editor_widget.backend_combo.currentData() or "opencv"),
            )
            settings.setValue(
                "image_editing/model_id",
                self.editor_widget.model_id_edit.text().strip(),
            )
            settings.setValue(
                "image_editing/device", self.editor_widget.device_edit.text().strip()
            )
            settings.setValue(
                "image_editing/dtype", self.editor_widget.dtype_edit.text().strip()
            )
            settings.setValue(
                "image_editing/api_base_url",
                self.editor_widget.api_base_url_edit.text().strip(),
            )
            settings.setValue(
                "image_editing/api_model",
                self.editor_widget.api_model_edit.text().strip(),
            )
            settings.setValue(
                "image_editing/api_key_env",
                self.editor_widget.api_key_env_edit.text().strip(),
            )
            settings.setValue(
                "image_editing/sd_cli_path",
                self.editor_widget.sd_cli_edit.text().strip(),
            )
        except (RuntimeError, OSError, TypeError, ValueError, AttributeError):
            logger.debug(
                "Failed saving persisted image-editing preferences", exc_info=True
            )

    def _match_active_frame_size(self) -> None:
        getter = getattr(self.window, "_get_pil_image_from_state", None)
        img = getter() if callable(getter) else None
        if img is None:
            self.editor_widget.status_label.setText("No active frame loaded.")
            return
        w = max(64, min(4096, int(img.width)))
        h = max(64, min(4096, int(img.height)))
        self.editor_widget.width_spin.setValue(w)
        self.editor_widget.height_spin.setValue(h)
        self.editor_widget.status_label.setText(f"Matched frame size: {w}×{h}")

    @staticmethod
    def _validate_config_fast(cfg: ImageEditingConfig) -> None:
        """Validate cheap config invariants on the UI thread without network/disk I/O."""
        if cfg.backend == "diffusers":
            model_id = (
                cfg.model_id or os.environ.get("ANNOLID_IMAGE_EDIT_MODEL_ID") or ""
            ).strip()
            if not model_id:
                raise ValueError(
                    "Enter a Diffusers Hugging Face model ID or local checkpoint path."
                )
        elif cfg.backend == "openai_compat":
            api_model = (
                cfg.api_model or os.environ.get("ANNOLID_IMAGE_EDIT_API_MODEL") or ""
            ).strip()
            if not api_model:
                raise ValueError(
                    "Enter an API model name for the OpenAI-compatible backend."
                )
        elif cfg.backend == "sdcpp" and cfg.preset:
            available = list_stable_diffusion_cpp_presets()
            if str(cfg.preset).strip().lower() not in available:
                raise ValueError(
                    f"Unknown sd-cli preset {cfg.preset!r}. Available: {', '.join(available)}"
                )

    def _prepare_and_run_backend(
        self, cfg: ImageEditingConfig, request: ImageEditRequest
    ) -> ImageEditResult:
        """Resolve/download backend and execute inference on the background worker thread."""
        if self._cancel_requested:
            raise ImageEditingError("Image editing cancelled.")
        backend = self._get_backend(cfg)
        with self._cache_lock:
            self._active_backend = backend
        if self._cancel_requested:
            raise ImageEditingError("Image editing cancelled.")
        return _run_backend(backend, request)

    def _handle_request(self, cfg: ImageEditingConfig) -> None:
        if self._thread is not None and self._thread.isRunning():
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Busy"),
                self.window.tr("An image editing job is already running. Please wait."),
            )
            return

        self._save_persisted_preferences()

        try:
            self._validate_config_fast(cfg)
            request = self._build_request(cfg)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Invalid configuration"),
                str(exc),
            )
            return

        self._cancel_requested = False
        with self._cache_lock:
            self._active_backend = None
        self._run_started_mono = time.monotonic()
        self.editor_widget.run_button.setEnabled(False)
        self.editor_widget.cancel_button.setEnabled(True)
        self.editor_widget.status_label.setText(f"Running ({cfg.backend})…")

        from annolid.gui.qt_threads import attach_worker_to_thread

        self._worker = FlexibleWorker(self._prepare_and_run_backend, cfg, request)
        self._thread, self._bridge = attach_worker_to_thread(self._worker, owner=self)
        self._thread.started.connect(self._worker.run)
        self._bridge.connect(
            self._worker.finished_signal, self._handle_finished, arity=1
        )
        self._worker.finished_signal.connect(
            self._thread.quit, QtCore.Qt.DirectConnection
        )
        self._thread.start()

    def _build_request(self, cfg: ImageEditingConfig) -> ImageEditRequest:
        mode = cfg.mode
        init_image: Optional[Image.Image] = None
        mask_image: Optional[Image.Image] = None
        ref_images: Optional[List[Image.Image]] = None

        if mode in ("image_to_image", "inpaint", "ref_image_edit"):
            getter = getattr(self.window, "_get_pil_image_from_state", None)
            init_image = getter() if callable(getter) else None
            if mode in ("image_to_image", "inpaint") and init_image is None:
                raise ValueError("Load a frame before using frame-based modes.")

        if mode == "inpaint":
            mask_image = self._mask_from_selected_shapes(init_image)

        if mode == "ref_image_edit":
            loaded_refs: List[Image.Image] = []
            for path in cfg.ref_image_paths:
                with Image.open(path) as im:
                    loaded_refs.append(im.convert("RGB").copy())
            if not loaded_refs and init_image is not None:
                loaded_refs.append(init_image.convert("RGB").copy())
            if not loaded_refs:
                raise ValueError(
                    "Select at least one reference image (or load a frame) for Reference Image Edit."
                )
            ref_images = loaded_refs

        return ImageEditRequest(
            mode=mode,
            prompt=cfg.prompt,
            negative_prompt=cfg.negative_prompt,
            width=cfg.width,
            height=cfg.height,
            steps=cfg.steps,
            cfg_scale=cfg.cfg_scale,
            seed=cfg.seed,
            strength=cfg.strength,
            init_image=init_image,
            mask_image=mask_image,
            ref_images=ref_images,
            num_images=cfg.num_images,
            mask_dilate=cfg.mask_dilate,
            mask_feather=cfg.mask_feather,
            preserve_unmasked=cfg.preserve_unmasked,
        )

    def _get_backend(self, cfg: ImageEditingConfig):
        if cfg.backend == "diffusers":
            key = (
                cfg.model_id,
                cfg.device,
                cfg.dtype,
                cfg.local_files_only,
                cfg.cpu_offload,
            )
            with self._cache_lock:
                backend = self._diffusers_backend_cache.get(key)
                if backend is not None:
                    self._diffusers_backend_cache.move_to_end(key)
                    return backend

            backend = create_backend(
                "diffusers",
                diffusers_model_id=cfg.model_id,
                diffusers_device=cfg.device,
                diffusers_dtype=cfg.dtype,
                diffusers_local_files_only=cfg.local_files_only,
                diffusers_cpu_offload=cfg.cpu_offload,
            )
            evicted: List[object] = []
            with self._cache_lock:
                while (
                    len(self._diffusers_backend_cache) >= _MAX_CACHED_DIFFUSERS_MODELS
                ):
                    _old_key, old_backend = self._diffusers_backend_cache.popitem(
                        last=False
                    )
                    evicted.append(old_backend)
                self._diffusers_backend_cache[key] = backend
            for old_backend in evicted:
                if hasattr(old_backend, "unload"):
                    try:
                        old_backend.unload()
                    except (RuntimeError, OSError, AttributeError, ImageEditingError):
                        logger.debug(
                            "Failed unloading evicted image-editing backend",
                            exc_info=True,
                        )
            return backend

        if cfg.backend == "openai_compat":
            return create_backend(
                "openai_compat",
                api_model=cfg.api_model,
                api_base_url=cfg.api_base_url,
                api_key_env=cfg.api_key_env,
                api_timeout_s=cfg.api_timeout_s,
            )

        if cfg.backend == "sdcpp":
            preset_cfg = None
            if cfg.preset:
                preset_cfg = StableDiffusionCppPresetConfig(
                    name=str(cfg.preset),
                    quant=cfg.quant,
                    llm_quant=cfg.llm_quant,
                )
            return create_backend(
                "sdcpp",
                sd_cli_path=cfg.sd_cli_path or None,
                sdcpp_model_path=cfg.sdcpp_model_path or None,
                sdcpp_preset=preset_cfg,
                sdcpp_extra_args=tuple(cfg.extra_args),
            )

        if cfg.backend == "opencv":
            return create_backend(
                "opencv",
                opencv_inpaint_method=cfg.inpaint_method,
                opencv_inpaint_radius=cfg.inpaint_radius,
            )

        return create_backend("pillow")

    def _mask_from_selected_shapes(self, image: Optional[Image.Image]) -> Image.Image:
        if image is None:
            raise ValueError("No image available for mask generation.")
        if shape_to_mask is None:
            raise ValueError(
                "Mask generation requires Annolid's annotation helpers (shape_to_mask missing)."
            )
        canvas = getattr(self.window, "canvas", None)
        shapes = getattr(canvas, "selectedShapes", []) if canvas is not None else []
        if not shapes:
            raise ValueError("Select one or more shapes to use as an inpaint mask.")

        h, w = image.height, image.width
        mask = np.zeros((h, w), dtype=np.uint8)
        for shape in shapes:
            pts = [_point_to_xy(p) for p in getattr(shape, "points", [])]
            shape_type = getattr(shape, "shape_type", None) or "polygon"
            min_pts = 3 if shape_type == "polygon" else 2
            if len(pts) < min_pts:
                continue
            shape_mask = shape_to_mask((h, w), pts, shape_type)
            mask[shape_mask] = 255
        if mask.max() == 0:
            raise ValueError("Selected shapes produced an empty mask.")
        return Image.fromarray(mask, mode="L")

    def _handle_finished(self, payload: object) -> None:
        elapsed = (
            max(0.0, time.monotonic() - self._run_started_mono)
            if self._run_started_mono > 0.0
            else 0.0
        )
        self.editor_widget.run_button.setEnabled(True)
        self.editor_widget.cancel_button.setEnabled(False)
        with self._cache_lock:
            self._active_backend = None

        from annolid.gui.qt_threads import retire_thread

        thread = self._thread
        worker = self._worker
        bridge = getattr(self, "_bridge", None)
        self._thread = None
        self._worker = None
        self._bridge = None
        if thread is not None:
            retire_thread(thread, worker, bridge=bridge, wait_ms=2000)

        if isinstance(payload, Exception):
            self.editor_widget.status_label.setText("Failed.")
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Image editing failed"),
                str(payload),
            )
            return

        if not isinstance(payload, ImageEditResult) or not payload.images:
            self.editor_widget.status_label.setText("No image produced.")
            QtWidgets.QMessageBox.warning(
                self.window,
                self.window.tr("Image editing failed"),
                self.window.tr("No image was produced."),
            )
            return

        out_dir = Path(tempfile.gettempdir()) / "annolid_generated"
        out_dir.mkdir(parents=True, exist_ok=True)
        batch_id = uuid.uuid4().hex
        saved_paths: List[Path] = []
        for idx, img in enumerate(payload.images):
            suffix = f"_{idx:02d}" if len(payload.images) > 1 else ""
            out_path = out_dir / f"annolid_image_edit_{batch_id}{suffix}.png"
            _save_pil_atomic(img.convert("RGB"), out_path)
            saved_paths.append(out_path)
            self._owned_temp_paths.append(out_path)

        self._cleanup_unpinned_temp_files(
            keep_recent=max(_MAX_PREVIEW_TEMP_FILES, len(saved_paths))
        )

        backend_name = str(payload.meta.get("backend", "image-edit"))
        self.editor_widget.set_result_paths(saved_paths)
        self.editor_widget.status_label.setText(
            f"Done ({backend_name}, {len(saved_paths)} image(s) in {elapsed:.1f}s)."
        )

        if self.editor_widget.auto_load_canvas_cb.isChecked():
            self._load_result_on_canvas(str(saved_paths[0]))

    def _load_result_on_canvas(self, image_path: str) -> None:
        self._pinned_temp_paths.add(Path(image_path))
        display = getattr(self.window, "display_generated_image", None)
        if callable(display):
            display(image_path)
        else:
            QtWidgets.QMessageBox.information(
                self.window,
                self.window.tr("Image generated"),
                self.window.tr("Saved: %s") % image_path,
            )


def _save_pil_atomic(image: Image.Image, dest: Path) -> None:
    from annolid.utils.atomic_io import atomic_save_pil_image

    atomic_save_pil_image(image, dest)


def _point_to_xy(point) -> Tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        try:
            return (float(point.x()), float(point.y()))
        except (TypeError, ValueError, AttributeError):
            logger.debug(
                "Point x()/y() extraction failed for %s; trying sequence fallback",
                type(point).__name__,
            )
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        return (float(point[0]), float(point[1]))
    raise ValueError(f"Unsupported point type: {point!r}")


def _run_backend(backend, request: ImageEditRequest) -> ImageEditResult:
    try:
        return backend.run(request)
    except ImageEditingError:
        raise
    except Exception as exc:
        raise ImageEditingError(str(exc)) from exc
