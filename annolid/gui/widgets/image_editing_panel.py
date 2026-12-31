"""Studio-grade DreamLite2 image editing panel widget."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.theme import is_dark_theme
from annolid.gui.widgets.image_editing_studio_components import (
    MODE_BUTTON_SPECS,
    QUICK_PROMPT_PRESETS,
    CollapsibleSection,
    PromptEditor,
    build_studio_stylesheet,
    format_engine_pill,
    make_studio_card,
)
from annolid.image_editing.hub import get_variant_spec, list_variants
from annolid.image_editing.types import (
    DREAMLITE2_MAX_REFERENCE_IMAGES,
    DREAMLITE2_REPO_ID,
    DREAMLITE2_RESOLUTION_BUCKETS,
    DREAMLITE2_WEIGHTS_LICENSE,
    DreamLite2Variant,
    ImageEditMode,
)
from annolid.services.video_frame_edits import VideoFrameEditEntry


@dataclass(frozen=True)
class ImageEditingConfig:
    """DreamLite2 configuration emitted by ``ImageEditingWidget``."""

    variant: DreamLite2Variant
    mode: ImageEditMode
    prompt: str
    negative_prompt: str
    width: Optional[int]
    height: Optional[int]
    steps: int
    cfg_scale: float
    text_guidance_scale: float
    image_guidance_scale: float
    seed: Optional[int]
    num_images: int

    # Mask & reference controls
    mask_dilate: int = 2
    mask_feather: int = 2
    preserve_unmasked: bool = True
    ref_image_paths: Tuple[str, ...] = ()

    # Model & runtime settings
    model_id: str = DREAMLITE2_REPO_ID
    device: str = "auto"
    dtype: str = "auto"
    local_files_only: bool = False
    runtime: str = "auto"
    onnx_provider: str = "auto"


class ImageEditingWidget(QtWidgets.QWidget):
    """Canvas-first DreamLite2 panel for video frame editing, inpainting, and export."""

    runRequested = QtCore.Signal(object)
    runRangeRequested = QtCore.Signal(object, int, int, int)
    cancelRequested = QtCore.Signal()
    unloadRequested = QtCore.Signal()
    exportOnnxRequested = QtCore.Signal()
    matchFrameSizeRequested = QtCore.Signal()
    applyPreviewToFrameRequested = QtCore.Signal(str)
    loadPreviewOnCanvasRequested = QtCore.Signal(str)

    # Canvas mask & before/after signals
    maskToolChanged = QtCore.Signal(object)  # "brush" | "eraser" | None
    brushSizeChanged = QtCore.Signal(int)
    maskFromShapesRequested = QtCore.Signal()
    maskUndoRequested = QtCore.Signal()
    maskInvertRequested = QtCore.Signal()
    maskClearRequested = QtCore.Signal()
    showEditedToggled = QtCore.Signal(bool)
    compareToggled = QtCore.Signal(bool)
    compareSplitChanged = QtCore.Signal(float)
    undoFrameEditRequested = QtCore.Signal()
    redoFrameEditRequested = QtCore.Signal()
    revertFrameEditRequested = QtCore.Signal()
    jumpToFrameRequested = QtCore.Signal(int)
    exportVideoRequested = QtCore.Signal()
    clearAllEditsRequested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("ImageEditingStudio")
        self.setMinimumWidth(300)
        self._ref_image_paths: List[str] = []
        self._result_paths: List[Path] = []
        self._result_index: int = 0
        self._mode_buttons: Dict[str, QtWidgets.QPushButton] = {}
        self._applying_theme: bool = False
        self._last_theme_dark: Optional[bool] = None
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 1. Fixed studio top bar (active frame, engine status pill, history/compare)
        outer.addWidget(self._build_studio_header())

        # 2. Fixed segmented mode switcher (Inpaint | Edit | Compose | Create)
        outer.addWidget(self._build_mode_switcher_bar())

        # 3. Scrollable context-aware workspace + collapsible advanced drawers
        scroll_content = QtWidgets.QWidget()
        scroll_content.setObjectName("StudioScrollContent")
        content_layout = QtWidgets.QVBoxLayout(scroll_content)
        content_layout.setContentsMargins(10, 8, 10, 10)
        content_layout.setSpacing(8)

        content_layout.addWidget(self._build_preview_group())
        content_layout.addWidget(self._build_mask_tools_card())
        content_layout.addWidget(self._build_reference_images_card())
        content_layout.addWidget(self._build_prompt_card())
        content_layout.addWidget(self._build_generation_section())
        content_layout.addWidget(self._build_video_sequence_group())
        content_layout.addWidget(self._build_runtime_group())
        content_layout.addStretch(1)

        self._scroll_area = QtWidgets.QScrollArea()
        self._scroll_area.setObjectName("StudioScrollArea")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self._scroll_area.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll_area.setWidget(scroll_content)
        outer.addWidget(self._scroll_area, 1)

        # 4. Sticky bottom CTA footer (always reachable without scrolling)
        outer.addWidget(self._build_actions_and_status())

        self._apply_studio_theme(force=True)
        self._on_variant_changed()
        self._sync_mode_controls()
        self._sync_size_controls()
        self._refresh_engine_indicators()

    def changeEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.StyleChange,
            QtCore.QEvent.ApplicationPaletteChange,
        ):
            self._apply_studio_theme(force=False)

    def _apply_studio_theme(self, *, force: bool = False) -> None:
        if self._applying_theme:
            return
        dark = is_dark_theme(self)
        if not force and dark == self._last_theme_dark:
            return
        self._applying_theme = True
        try:
            self._last_theme_dark = dark
            self.setStyleSheet(build_studio_stylesheet(dark=dark))
        finally:
            self._applying_theme = False

    def _build_studio_header(self) -> QtWidgets.QFrame:
        header = QtWidgets.QFrame()
        header.setProperty("studioHeader", True)
        layout = QtWidgets.QVBoxLayout(header)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        # Row 1: Active frame badge + clickable Engine status pill
        top_row = QtWidgets.QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.frame_status_label = QtWidgets.QLabel("Empty Canvas · Ready to Create")
        self.frame_status_label.setProperty("frameBadge", True)
        self.frame_status_label.setWordWrap(True)

        self.engine_pill_button = QtWidgets.QPushButton("Auto")
        self.engine_pill_button.setProperty("enginePill", True)
        self.engine_pill_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.engine_pill_button.setToolTip(
            "Active DreamLite2 runtime — click to open Model & Engine settings"
        )
        self.engine_pill_button.clicked.connect(self._focus_runtime_section)

        top_row.addWidget(self.frame_status_label, 1)
        top_row.addWidget(self.engine_pill_button, 0, QtCore.Qt.AlignTop)
        layout.addLayout(top_row)

        # Row 2: Compact studio view & history toolbar
        toolbar_row = QtWidgets.QHBoxLayout()
        toolbar_row.setContentsMargins(0, 0, 0, 0)
        toolbar_row.setSpacing(5)

        self.show_edited_cb = QtWidgets.QCheckBox("Edited")
        self.show_edited_cb.setToolTip("Toggle between edited and original frame view")
        self.show_edited_cb.setChecked(True)
        self.show_edited_cb.toggled.connect(
            lambda *_: self.showEditedToggled.emit(self.show_edited_cb.isChecked())
        )

        self.compare_toggle_cb = QtWidgets.QCheckBox("Split")
        self.compare_toggle_cb.setToolTip(
            "Enable Before / After split wipe on the canvas"
        )
        self.compare_toggle_cb.setEnabled(False)
        self.compare_toggle_cb.toggled.connect(self._on_compare_toggle_changed)

        self.undo_frame_edit_button = QtWidgets.QPushButton("↶")
        self.undo_frame_edit_button.setProperty("subtleBtn", True)
        self.undo_frame_edit_button.setToolTip("Undo frame edit")
        self.undo_frame_edit_button.setFixedWidth(30)
        self.undo_frame_edit_button.setEnabled(False)
        self.undo_frame_edit_button.clicked.connect(self.undoFrameEditRequested.emit)

        self.redo_frame_edit_button = QtWidgets.QPushButton("↷")
        self.redo_frame_edit_button.setProperty("subtleBtn", True)
        self.redo_frame_edit_button.setToolTip("Redo frame edit")
        self.redo_frame_edit_button.setFixedWidth(30)
        self.redo_frame_edit_button.setEnabled(False)
        self.redo_frame_edit_button.clicked.connect(self.redoFrameEditRequested.emit)

        self.revert_frame_button = QtWidgets.QPushButton("Revert")
        self.revert_frame_button.setProperty("subtleBtn", True)
        self.revert_frame_button.setToolTip("Revert this frame back to original")
        self.revert_frame_button.setEnabled(False)
        self.revert_frame_button.clicked.connect(self.revertFrameEditRequested.emit)

        toolbar_row.addWidget(self.show_edited_cb)
        toolbar_row.addWidget(self.compare_toggle_cb)
        toolbar_row.addStretch(1)
        toolbar_row.addWidget(self.undo_frame_edit_button)
        toolbar_row.addWidget(self.redo_frame_edit_button)
        toolbar_row.addWidget(self.revert_frame_button)
        layout.addLayout(toolbar_row)

        # Row 3: Contextual Before/After slider (appears cleanly when Split is active)
        self._compare_strip = QtWidgets.QWidget()
        self._compare_strip.setProperty("transparentBox", True)
        compare_row = QtWidgets.QHBoxLayout(self._compare_strip)
        compare_row.setContentsMargins(0, 2, 0, 0)
        compare_row.setSpacing(6)
        before_lbl = QtWidgets.QLabel("Before")
        before_lbl.setProperty("mutedNote", True)
        after_lbl = QtWidgets.QLabel("After")
        after_lbl.setProperty("mutedNote", True)
        self.compare_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.compare_slider.setRange(0, 100)
        self.compare_slider.setValue(50)
        self.compare_slider.setEnabled(False)
        self.compare_slider.valueChanged.connect(
            lambda v: self.compareSplitChanged.emit(float(v) / 100.0)
        )
        compare_row.addWidget(before_lbl)
        compare_row.addWidget(self.compare_slider, 1)
        compare_row.addWidget(after_lbl)
        self._compare_strip.setVisible(False)
        layout.addWidget(self._compare_strip)

        return header

    def _build_mode_switcher_bar(self) -> QtWidgets.QWidget:
        wrapper = QtWidgets.QWidget()
        wrapper.setProperty("transparentBox", True)
        outer = QtWidgets.QVBoxLayout(wrapper)
        outer.setContentsMargins(10, 8, 10, 2)
        outer.setSpacing(0)

        # Hidden backing QComboBox kept synchronized for programmatic & test callers.
        self.mode_combo = QtWidgets.QComboBox(wrapper)
        self.mode_combo.setVisible(False)

        track = QtWidgets.QFrame()
        track.setProperty("modeTrack", True)
        track_row = QtWidgets.QHBoxLayout(track)
        track_row.setContentsMargins(3, 3, 3, 3)
        track_row.setSpacing(2)

        self._mode_button_group = QtWidgets.QButtonGroup(self)
        self._mode_button_group.setExclusive(True)

        for mode_id, label, tooltip, _cta in MODE_BUTTON_SPECS:
            self.mode_combo.addItem(label, userData=mode_id)
            btn = QtWidgets.QPushButton(label)
            btn.setProperty("modeSegment", True)
            btn.setCheckable(True)
            btn.setCursor(QtCore.Qt.PointingHandCursor)
            btn.setToolTip(tooltip)
            btn.clicked.connect(lambda _chk=False, m=mode_id: self._select_mode(m))
            self._mode_button_group.addButton(btn)
            self._mode_buttons[mode_id] = btn
            track_row.addWidget(btn, 1)

        self.mode_combo.currentIndexChanged.connect(self._sync_mode_controls)
        outer.addWidget(track)
        return wrapper

    def _build_mask_tools_card(self) -> QtWidgets.QFrame:
        self.mask_card, layout = make_studio_card()

        # Header row: Mask title + live coverage readout
        head_row = QtWidgets.QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        title = QtWidgets.QLabel("Edit Mask")
        title.setProperty("cardHeading", True)
        self.mask_status_label = QtWidgets.QLabel("None (paint or select shapes)")
        self.mask_status_label.setProperty("mutedNote", True)
        self.mask_status_label.setAlignment(
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        )
        head_row.addWidget(title)
        head_row.addWidget(self.mask_status_label, 1)
        layout.addLayout(head_row)

        # Row 1: Prominent Brush & Eraser toggles + From Shapes
        tool_row = QtWidgets.QHBoxLayout()
        tool_row.setContentsMargins(0, 0, 0, 0)
        tool_row.setSpacing(6)

        self.mask_brush_button = QtWidgets.QPushButton("Brush")
        self.mask_brush_button.setProperty("toolToggle", True)
        self.mask_brush_button.setCheckable(True)
        self.mask_brush_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.mask_brush_button.setToolTip(
            "Paint an inpaint edit mask on the canvas (Esc to exit, [ / ] to resize)"
        )
        self.mask_brush_button.clicked.connect(
            lambda *_: self._toggle_mask_tool("brush")
        )

        self.mask_eraser_button = QtWidgets.QPushButton("Eraser")
        self.mask_eraser_button.setProperty("toolToggle", True)
        self.mask_eraser_button.setCheckable(True)
        self.mask_eraser_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.mask_eraser_button.setToolTip("Erase parts of the painted edit mask")
        self.mask_eraser_button.clicked.connect(
            lambda *_: self._toggle_mask_tool("eraser")
        )

        self.mask_from_shapes_button = QtWidgets.QPushButton("From Shapes")
        self.mask_from_shapes_button.setProperty("subtleBtn", True)
        self.mask_from_shapes_button.setToolTip(
            "Import currently selected canvas shapes into the paintable edit mask"
        )
        self.mask_from_shapes_button.clicked.connect(self.maskFromShapesRequested.emit)

        tool_row.addWidget(self.mask_brush_button, 1)
        tool_row.addWidget(self.mask_eraser_button, 1)
        tool_row.addWidget(self.mask_from_shapes_button)
        layout.addLayout(tool_row)

        # Row 2: Visual Brush Size slider + px spinbox (synced bidirectionally)
        size_row = QtWidgets.QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.setSpacing(6)
        size_lbl = QtWidgets.QLabel("Size")
        size_lbl.setProperty("mutedNote", True)

        self.brush_size_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.brush_size_slider.setRange(2, 256)
        self.brush_size_slider.setValue(24)
        self.brush_size_slider.setToolTip(
            "Drag to adjust brush radius ([ / ] shortcuts resize while painting)"
        )

        self.brush_size_spin = QtWidgets.QSpinBox()
        self.brush_size_spin.setRange(2, 256)
        self.brush_size_spin.setValue(24)
        self.brush_size_spin.setSuffix(" px")
        self.brush_size_spin.setFixedWidth(74)
        self.brush_size_spin.setToolTip(
            "Edit mask brush radius in image pixels ([ / ] shortcuts resize while painting)"
        )

        self.brush_size_slider.valueChanged.connect(self._on_brush_slider_changed)
        self.brush_size_spin.valueChanged.connect(self._on_brush_spin_changed)

        size_row.addWidget(size_lbl)
        size_row.addWidget(self.brush_size_slider, 1)
        size_row.addWidget(self.brush_size_spin)
        layout.addLayout(size_row)

        # Row 3: Compact mask operations
        ops_row = QtWidgets.QHBoxLayout()
        ops_row.setContentsMargins(0, 0, 0, 0)
        ops_row.setSpacing(5)
        self.mask_undo_button = QtWidgets.QPushButton("Undo Stroke")
        self.mask_undo_button.setProperty("subtleBtn", True)
        self.mask_undo_button.setEnabled(False)
        self.mask_undo_button.clicked.connect(self.maskUndoRequested.emit)
        self.mask_invert_button = QtWidgets.QPushButton("Invert")
        self.mask_invert_button.setProperty("subtleBtn", True)
        self.mask_invert_button.clicked.connect(self.maskInvertRequested.emit)
        self.mask_clear_button = QtWidgets.QPushButton("Clear")
        self.mask_clear_button.setProperty("subtleBtn", True)
        self.mask_clear_button.clicked.connect(self.maskClearRequested.emit)
        ops_row.addWidget(self.mask_undo_button, 1)
        ops_row.addWidget(self.mask_invert_button, 1)
        ops_row.addWidget(self.mask_clear_button, 1)
        layout.addLayout(ops_row)

        # Row 4: Inline edge blending controls (Dilate / Feather / Preserve)
        edge_row = QtWidgets.QHBoxLayout()
        edge_row.setContentsMargins(0, 2, 0, 0)
        edge_row.setSpacing(6)

        dilate_lbl = QtWidgets.QLabel("Expand")
        dilate_lbl.setProperty("mutedNote", True)
        self.mask_dilate_spin = QtWidgets.QSpinBox()
        self.mask_dilate_spin.setRange(0, 64)
        self.mask_dilate_spin.setValue(2)
        self.mask_dilate_spin.setSuffix(" px")
        self.mask_dilate_spin.setToolTip("Expand mask edges before inpainting")

        feather_lbl = QtWidgets.QLabel("Feather")
        feather_lbl.setProperty("mutedNote", True)
        self.mask_feather_spin = QtWidgets.QSpinBox()
        self.mask_feather_spin.setRange(0, 64)
        self.mask_feather_spin.setValue(2)
        self.mask_feather_spin.setSuffix(" px")
        self.mask_feather_spin.setToolTip("Soften mask seam with Gaussian feathering")

        edge_row.addWidget(dilate_lbl)
        edge_row.addWidget(self.mask_dilate_spin, 1)
        edge_row.addWidget(feather_lbl)
        edge_row.addWidget(self.mask_feather_spin, 1)
        layout.addLayout(edge_row)

        self.preserve_unmasked_cb = QtWidgets.QCheckBox("Preserve pixels outside mask")
        self.preserve_unmasked_cb.setChecked(True)
        layout.addWidget(self.preserve_unmasked_cb)

        return self.mask_card

    def _build_reference_images_card(self) -> QtWidgets.QFrame:
        self.ref_controls_container, layout = make_studio_card()

        head_row = QtWidgets.QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        head_row.setSpacing(6)
        title = QtWidgets.QLabel("Reference Images")
        title.setProperty("cardHeading", True)
        self.add_ref_button = QtWidgets.QPushButton("+ Add…")
        self.add_ref_button.setProperty("subtleBtn", True)
        self.add_ref_button.clicked.connect(self._browse_ref_images)
        self.clear_ref_button = QtWidgets.QPushButton("Clear")
        self.clear_ref_button.setProperty("subtleBtn", True)
        self.clear_ref_button.clicked.connect(self._clear_ref_images)
        head_row.addWidget(title, 1)
        head_row.addWidget(self.add_ref_button)
        head_row.addWidget(self.clear_ref_button)
        layout.addLayout(head_row)

        self._ref_thumb_widget = QtWidgets.QWidget()
        self._ref_thumb_widget.setProperty("transparentBox", True)
        self._ref_thumb_layout = QtWidgets.QHBoxLayout(self._ref_thumb_widget)
        self._ref_thumb_layout.setContentsMargins(0, 0, 0, 0)
        self._ref_thumb_layout.setSpacing(6)
        self._ref_thumb_widget.setVisible(False)
        layout.addWidget(self._ref_thumb_widget)

        self.ref_images_label = QtWidgets.QLabel(
            f"No reference images (add up to {DREAMLITE2_MAX_REFERENCE_IMAGES})"
        )
        self.ref_images_label.setProperty("mutedNote", True)
        self.ref_images_label.setWordWrap(True)
        layout.addWidget(self.ref_images_label)
        return self.ref_controls_container

    def _build_prompt_card(self) -> QtWidgets.QFrame:
        self.prompt_card, layout = make_studio_card()

        head_row = QtWidgets.QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        title = QtWidgets.QLabel("Prompt")
        title.setProperty("cardHeading", True)
        hint = QtWidgets.QLabel("⌘/Ctrl+↵ to run")
        hint.setProperty("mutedNote", True)
        head_row.addWidget(title)
        head_row.addStretch(1)
        head_row.addWidget(hint)
        layout.addLayout(head_row)

        self.prompt_edit = PromptEditor()
        self.prompt_edit.setPlaceholderText(
            "Describe your edit (e.g. 'remove dark floor cable and restore clean bedding')"
        )
        self.prompt_edit.setMinimumHeight(64)
        self.prompt_edit.setMaximumHeight(88)
        self.prompt_edit.submitRequested.connect(self._emit_request)
        layout.addWidget(self.prompt_edit)

        # Mode-aware quick-action prompt chips (2-row compact grid)
        self._prompt_chips_container = QtWidgets.QWidget()
        self._prompt_chips_container.setProperty("transparentBox", True)
        self._prompt_chips_grid = QtWidgets.QGridLayout(self._prompt_chips_container)
        self._prompt_chips_grid.setContentsMargins(0, 0, 0, 0)
        self._prompt_chips_grid.setHorizontalSpacing(5)
        self._prompt_chips_grid.setVerticalSpacing(5)
        layout.addWidget(self._prompt_chips_container)

        # Negative prompt (shown only for CFG-enabled Base variant)
        self._negative_prompt_container = QtWidgets.QWidget()
        self._negative_prompt_container.setProperty("transparentBox", True)
        neg_layout = QtWidgets.QVBoxLayout(self._negative_prompt_container)
        neg_layout.setContentsMargins(0, 2, 0, 0)
        neg_layout.setSpacing(3)
        neg_lbl = QtWidgets.QLabel("Negative prompt")
        neg_lbl.setProperty("mutedNote", True)
        self.negative_prompt_edit = QtWidgets.QLineEdit()
        self.negative_prompt_edit.setPlaceholderText(
            "What to avoid (Base CFG variant only)"
        )
        neg_layout.addWidget(neg_lbl)
        neg_layout.addWidget(self.negative_prompt_edit)
        layout.addWidget(self._negative_prompt_container)

        return self.prompt_card

    def _build_generation_section(self) -> CollapsibleSection:
        self.generation_section = CollapsibleSection(
            "Generation Settings", expanded=False, summary="Mobile · 4 steps"
        )
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self._generation_form = form

        self.variant_combo = QtWidgets.QComboBox()
        self.variant_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.variant_combo.setMinimumContentsLength(12)
        self.variant_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        for spec in list_variants():
            self.variant_combo.addItem(spec.label, userData=spec.name)
        self.variant_combo.currentIndexChanged.connect(self._on_variant_changed)

        self.size_preset_combo = QtWidgets.QComboBox()
        self.size_preset_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.size_preset_combo.setMinimumContentsLength(12)
        self.size_preset_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.size_preset_combo.addItem(
            "Auto (Match Frame / 1024×1024)", userData="auto"
        )
        for bh, bw in DREAMLITE2_RESOLUTION_BUCKETS:
            self.size_preset_combo.addItem(f"{bw} × {bh}", userData=(bw, bh))
        self.size_preset_combo.addItem("Custom", userData="custom")
        self.size_preset_combo.currentIndexChanged.connect(self._sync_size_controls)

        self.width_spin = QtWidgets.QSpinBox()
        self.width_spin.setRange(64, 4096)
        self.width_spin.setSingleStep(32)
        self.width_spin.setValue(1024)
        self.width_spin.setMinimumWidth(62)

        self.height_spin = QtWidgets.QSpinBox()
        self.height_spin.setRange(64, 4096)
        self.height_spin.setSingleStep(32)
        self.height_spin.setValue(1024)
        self.height_spin.setMinimumWidth(62)

        self.match_size_button = QtWidgets.QPushButton("Match Frame")
        self.match_size_button.setProperty("subtleBtn", True)
        self.match_size_button.setToolTip(
            "Copy width and height from the currently loaded frame"
        )
        self.match_size_button.clicked.connect(self.matchFrameSizeRequested.emit)

        size_row = QtWidgets.QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        size_row.setSpacing(4)
        size_row.addWidget(self.width_spin)
        size_row.addWidget(QtWidgets.QLabel("×"))
        size_row.addWidget(self.height_spin)
        size_row.addWidget(self.match_size_button)
        self.custom_size_container = QtWidgets.QWidget()
        self.custom_size_container.setProperty("transparentBox", True)
        self.custom_size_container.setLayout(size_row)

        self.steps_spin = QtWidgets.QSpinBox()
        self.steps_spin.setRange(1, 100)
        self.steps_spin.setValue(4)
        self.steps_spin.valueChanged.connect(self._refresh_generation_summary)

        self.num_images_spin = QtWidgets.QSpinBox()
        self.num_images_spin.setRange(1, 8)
        self.num_images_spin.setValue(1)

        steps_count_row = QtWidgets.QHBoxLayout()
        steps_count_row.setContentsMargins(0, 0, 0, 0)
        steps_count_row.setSpacing(6)
        steps_count_row.addWidget(self.steps_spin, 1)
        count_lbl = QtWidgets.QLabel("Count")
        count_lbl.setProperty("mutedNote", True)
        steps_count_row.addWidget(count_lbl)
        steps_count_row.addWidget(self.num_images_spin, 1)
        steps_count_box = QtWidgets.QWidget()
        steps_count_box.setProperty("transparentBox", True)
        steps_count_box.setLayout(steps_count_row)

        self.seed_edit = QtWidgets.QLineEdit()
        self.seed_edit.setPlaceholderText("Blank = random")
        self.random_seed_button = QtWidgets.QPushButton("Random")
        self.random_seed_button.setProperty("subtleBtn", True)
        self.random_seed_button.setToolTip("Generate a reproducible random seed")
        self.random_seed_button.clicked.connect(
            lambda: self.seed_edit.setText(str(random.randint(0, 2_147_483_647)))
        )
        seed_row = QtWidgets.QHBoxLayout()
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.setSpacing(4)
        seed_row.addWidget(self.seed_edit, 1)
        seed_row.addWidget(self.random_seed_button)
        seed_box = QtWidgets.QWidget()
        seed_box.setProperty("transparentBox", True)
        seed_box.setLayout(seed_row)

        self.cfg_spin = QtWidgets.QDoubleSpinBox()
        self.cfg_spin.setRange(0.0, 20.0)
        self.cfg_spin.setDecimals(2)
        self.cfg_spin.setSingleStep(0.5)
        self.cfg_spin.setValue(7.5)

        self.text_cfg_spin = QtWidgets.QDoubleSpinBox()
        self.text_cfg_spin.setRange(0.0, 20.0)
        self.text_cfg_spin.setDecimals(2)
        self.text_cfg_spin.setSingleStep(0.5)
        self.text_cfg_spin.setValue(4.0)

        self.image_cfg_spin = QtWidgets.QDoubleSpinBox()
        self.image_cfg_spin.setRange(0.0, 10.0)
        self.image_cfg_spin.setDecimals(2)
        self.image_cfg_spin.setSingleStep(0.1)
        self.image_cfg_spin.setValue(1.5)

        form.addRow("Variant", self.variant_combo)
        form.addRow("Resolution", self.size_preset_combo)
        form.addRow("Size", self.custom_size_container)
        form.addRow("Steps", steps_count_box)
        form.addRow("Seed", seed_box)
        form.addRow("T2I CFG", self.cfg_spin)
        form.addRow("Edit Text CFG", self.text_cfg_spin)
        form.addRow("Edit Image CFG", self.image_cfg_spin)

        self.generation_section.content_layout.addLayout(form)
        return self.generation_section

    def _build_runtime_group(self) -> CollapsibleSection:
        self.runtime_section = CollapsibleSection(
            "Model & Engine", expanded=False, summary="Auto"
        )
        runtime_form = QtWidgets.QFormLayout()
        runtime_form.setContentsMargins(0, 0, 0, 0)
        runtime_form.setSpacing(6)
        runtime_form.setFieldGrowthPolicy(QtWidgets.QFormLayout.ExpandingFieldsGrow)
        self._runtime_form = runtime_form

        self.model_id_edit = QtWidgets.QLineEdit(DREAMLITE2_REPO_ID)
        self.model_id_edit.setPlaceholderText(
            f"{DREAMLITE2_REPO_ID} or local ONNX/DreamLite2 folder"
        )
        self.model_id_edit.textChanged.connect(self._refresh_engine_indicators)
        browse_model_btn = QtWidgets.QPushButton("…")
        browse_model_btn.setProperty("subtleBtn", True)
        browse_model_btn.setMaximumWidth(28)
        browse_model_btn.setToolTip("Browse for a local DreamLite2 or ONNX directory")
        browse_model_btn.clicked.connect(self._browse_model_dir)
        model_row = QtWidgets.QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(4)
        model_row.addWidget(self.model_id_edit, 1)
        model_row.addWidget(browse_model_btn)

        self.runtime_combo = QtWidgets.QComboBox()
        self.runtime_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.runtime_combo.setMinimumContentsLength(12)
        self.runtime_combo.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.runtime_combo.addItem("Auto (Local ONNX / PyTorch)", userData="auto")
        self.runtime_combo.addItem("ONNX Runtime (Optimized)", userData="onnx")
        self.runtime_combo.addItem("PyTorch", userData="pytorch")
        self.runtime_combo.currentIndexChanged.connect(self._refresh_engine_indicators)

        self.onnx_provider_combo = QtWidgets.QComboBox()
        for ep in ("auto", "cpu", "cuda", "coreml", "dml"):
            self.onnx_provider_combo.addItem(ep, userData=ep)
        self.onnx_provider_combo.currentIndexChanged.connect(
            self._refresh_engine_indicators
        )

        self.device_combo = QtWidgets.QComboBox()
        for dev in ("auto", "cuda", "mps", "cpu"):
            self.device_combo.addItem(dev, userData=dev)
        self.device_combo.setEditable(True)

        self.dtype_combo = QtWidgets.QComboBox()
        for dt in ("auto", "bfloat16", "float16", "float32"):
            self.dtype_combo.addItem(dt, userData=dt)

        self.local_files_only_cb = QtWidgets.QCheckBox("Local cache only (offline)")
        self.unload_button = QtWidgets.QPushButton("Unload Model")
        self.unload_button.setProperty("subtleBtn", True)
        self.unload_button.clicked.connect(self.unloadRequested.emit)
        self.export_onnx_button = QtWidgets.QPushButton("Optimize && Export ONNX…")
        self.export_onnx_button.setProperty("subtleBtn", True)
        self.export_onnx_button.setToolTip(
            "Convert DreamLite2 weights to an optimized INT8 / FP16 / Hybrid ONNX bundle"
        )
        self.export_onnx_button.clicked.connect(self.exportOnnxRequested.emit)

        runtime_btn_row = QtWidgets.QHBoxLayout()
        runtime_btn_row.setContentsMargins(0, 0, 0, 0)
        runtime_btn_row.setSpacing(6)
        runtime_btn_row.addWidget(self.export_onnx_button, 1)
        runtime_btn_row.addWidget(self.unload_button)

        license_note = QtWidgets.QLabel(
            f"Weights: {DREAMLITE2_REPO_ID} ({DREAMLITE2_WEIGHTS_LICENSE})."
        )
        license_note.setWordWrap(True)
        license_note.setProperty("mutedNote", True)

        runtime_form.addRow("Model path", model_row)
        runtime_form.addRow("Runtime", self.runtime_combo)
        runtime_form.addRow("ONNX EP", self.onnx_provider_combo)
        runtime_form.addRow("Device", self.device_combo)
        runtime_form.addRow("Dtype", self.dtype_combo)
        runtime_form.addRow("", self.local_files_only_cb)

        self.runtime_section.content_layout.addLayout(runtime_form)
        self.runtime_section.content_layout.addLayout(runtime_btn_row)
        self.runtime_section.content_layout.addWidget(license_note)
        return self.runtime_section

    def _build_actions_and_status(self) -> QtWidgets.QFrame:
        footer = QtWidgets.QFrame()
        footer.setProperty("studioFooter", True)
        layout = QtWidgets.QVBoxLayout(footer)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        self.auto_load_canvas_cb = QtWidgets.QCheckBox(
            "Auto-apply edit to frame (keeps shapes)"
        )
        self.auto_load_canvas_cb.setChecked(False)
        self.auto_apply_frame_cb = self.auto_load_canvas_cb

        self.run_button = QtWidgets.QPushButton("Inpaint Masked Area")
        self.run_button.setProperty("primaryCta", True)
        self.run_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.run_button.clicked.connect(self._emit_request)

        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setProperty("subtleBtn", True)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancelRequested.emit)

        action_row = QtWidgets.QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(6)
        action_row.addWidget(self.run_button, 1)
        action_row.addWidget(self.cancel_button)

        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setVisible(False)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setProperty("mutedNote", True)
        self.status_label.setWordWrap(True)

        layout.addWidget(self.auto_load_canvas_cb)
        layout.addLayout(action_row)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)
        return footer

    def _build_preview_group(self) -> QtWidgets.QFrame:
        self.preview_group, preview_layout = make_studio_card()

        head_row = QtWidgets.QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        head_row.setSpacing(6)
        title = QtWidgets.QLabel("Result Preview")
        title.setProperty("cardHeading", True)
        self.save_result_button = QtWidgets.QPushButton("Save As…")
        self.save_result_button.setProperty("subtleBtn", True)
        self.save_result_button.clicked.connect(self._save_current_preview)
        self.dismiss_preview_button = QtWidgets.QPushButton("×")
        self.dismiss_preview_button.setProperty("subtleBtn", True)
        self.dismiss_preview_button.setFixedWidth(26)
        self.dismiss_preview_button.setToolTip("Hide result preview")
        self.dismiss_preview_button.clicked.connect(
            lambda: self.preview_group.setVisible(False)
        )
        head_row.addWidget(title)
        head_row.addStretch(1)
        head_row.addWidget(self.save_result_button)
        head_row.addWidget(self.dismiss_preview_button)
        preview_layout.addLayout(head_row)

        self.preview_label = QtWidgets.QLabel("No result yet")
        self.preview_label.setProperty("previewCanvas", True)
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_label.setMinimumHeight(150)
        preview_layout.addWidget(self.preview_label)

        nav_row = QtWidgets.QHBoxLayout()
        nav_row.setContentsMargins(0, 0, 0, 0)
        nav_row.setSpacing(6)
        self.prev_result_button = QtWidgets.QPushButton("◀")
        self.prev_result_button.setProperty("subtleBtn", True)
        self.prev_result_button.setMaximumWidth(32)
        self.prev_result_button.clicked.connect(lambda: self._step_preview(-1))
        self.result_counter_label = QtWidgets.QLabel("0 / 0")
        self.result_counter_label.setProperty("mutedNote", True)
        self.result_counter_label.setAlignment(QtCore.Qt.AlignCenter)
        self.next_result_button = QtWidgets.QPushButton("▶")
        self.next_result_button.setProperty("subtleBtn", True)
        self.next_result_button.setMaximumWidth(32)
        self.next_result_button.clicked.connect(lambda: self._step_preview(1))
        nav_row.addStretch(1)
        nav_row.addWidget(self.prev_result_button)
        nav_row.addWidget(self.result_counter_label)
        nav_row.addWidget(self.next_result_button)
        nav_row.addStretch(1)
        preview_layout.addLayout(nav_row)

        apply_row = QtWidgets.QHBoxLayout()
        apply_row.setContentsMargins(0, 0, 0, 0)
        apply_row.setSpacing(6)
        self.apply_frame_button = QtWidgets.QPushButton("Apply to Frame (Keep Shapes)")
        self.apply_frame_button.setProperty("secondaryCta", True)
        self.apply_frame_button.setCursor(QtCore.Qt.PointingHandCursor)
        self.apply_frame_button.setToolTip(
            "Non-destructively replace the active video frame pixels while preserving all annotations"
        )
        self.apply_frame_button.clicked.connect(self._apply_current_preview_to_frame)
        self.apply_canvas_button = QtWidgets.QPushButton("Open as New")
        self.apply_canvas_button.setProperty("subtleBtn", True)
        self.apply_canvas_button.setToolTip(
            "Load the generated image as a standalone canvas image"
        )
        self.apply_canvas_button.clicked.connect(self._apply_current_preview)
        apply_row.addWidget(self.apply_frame_button, 1)
        apply_row.addWidget(self.apply_canvas_button)
        preview_layout.addLayout(apply_row)

        self.preview_group.setVisible(False)
        return self.preview_group

    def _build_video_sequence_group(self) -> CollapsibleSection:
        self.video_sequence_group = CollapsibleSection(
            "Video Batch & Export", expanded=False, summary="0 edited"
        )
        layout = self.video_sequence_group.content_layout

        range_row = QtWidgets.QHBoxLayout()
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.setSpacing(4)
        self.range_start_spin = QtWidgets.QSpinBox()
        self.range_start_spin.setRange(0, 10_000_000)
        self.range_start_spin.setPrefix("Start ")
        self.range_end_spin = QtWidgets.QSpinBox()
        self.range_end_spin.setRange(0, 10_000_000)
        self.range_end_spin.setPrefix("End ")
        self.range_step_spin = QtWidgets.QSpinBox()
        self.range_step_spin.setRange(1, 10_000)
        self.range_step_spin.setValue(1)
        self.range_step_spin.setPrefix("Step ")
        range_row.addWidget(self.range_start_spin, 1)
        range_row.addWidget(self.range_end_spin, 1)
        range_row.addWidget(self.range_step_spin, 1)
        layout.addLayout(range_row)

        self.run_range_button = QtWidgets.QPushButton(
            "Edit Frame Range with DreamLite2"
        )
        self.run_range_button.setProperty("secondaryCta", True)
        self.run_range_button.setToolTip(
            "Apply the current DreamLite2 prompt (and painted mask) across Start..End frames"
        )
        self.run_range_button.clicked.connect(self._emit_range_request)
        layout.addWidget(self.run_range_button)

        self.edited_frames_label = QtWidgets.QLabel("Edited frames: 0")
        self.edited_frames_label.setProperty("mutedNote", True)
        layout.addWidget(self.edited_frames_label)

        self.edited_frames_list = QtWidgets.QListWidget()
        self.edited_frames_list.setMaximumHeight(96)
        self.edited_frames_list.itemClicked.connect(self._on_edited_frame_clicked)
        layout.addWidget(self.edited_frames_list)

        export_row = QtWidgets.QHBoxLayout()
        export_row.setContentsMargins(0, 0, 0, 0)
        export_row.setSpacing(6)
        self.export_video_button = QtWidgets.QPushButton("Export Edited Video…")
        self.export_video_button.setProperty("subtleBtn", True)
        self.export_video_button.setEnabled(False)
        self.export_video_button.clicked.connect(self.exportVideoRequested.emit)
        self.clear_all_edits_button = QtWidgets.QPushButton("Clear All")
        self.clear_all_edits_button.setProperty("subtleBtn", True)
        self.clear_all_edits_button.setEnabled(False)
        self.clear_all_edits_button.clicked.connect(self.clearAllEditsRequested.emit)
        export_row.addWidget(self.export_video_button, 1)
        export_row.addWidget(self.clear_all_edits_button)
        layout.addLayout(export_row)

        self.video_sequence_group.setEnabled(False)
        return self.video_sequence_group

    # ------------------------------------------------------------------
    # Control sync & state helpers
    # ------------------------------------------------------------------
    def _select_mode(self, mode_id: str) -> None:
        idx = self.mode_combo.findData(mode_id)
        if idx >= 0 and self.mode_combo.currentIndex() != idx:
            self.mode_combo.setCurrentIndex(idx)
        else:
            self._sync_mode_controls()

    def _focus_runtime_section(self) -> None:
        self.runtime_section.set_expanded(not self.runtime_section.is_expanded())
        if self.runtime_section.is_expanded():
            self._scroll_area.ensureWidgetVisible(self.runtime_section)

    def _on_compare_toggle_changed(self, *_args: Any) -> None:
        enabled = self.compare_toggle_cb.isChecked()
        self._compare_strip.setVisible(enabled)
        self.compareToggled.emit(enabled)

    def _on_brush_slider_changed(self, value: int) -> None:
        if self.brush_size_spin.value() != int(value):
            self.brush_size_spin.blockSignals(True)
            self.brush_size_spin.setValue(int(value))
            self.brush_size_spin.blockSignals(False)
        self.brushSizeChanged.emit(int(value))

    def _on_brush_spin_changed(self, value: int) -> None:
        if self.brush_size_slider.value() != int(value):
            self.brush_size_slider.blockSignals(True)
            self.brush_size_slider.setValue(int(value))
            self.brush_size_slider.blockSignals(False)
        self.brushSizeChanged.emit(int(value))

    def _rebuild_prompt_chips(self, mode: str) -> None:
        while self._prompt_chips_grid.count():
            item = self._prompt_chips_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        presets = QUICK_PROMPT_PRESETS.get(mode, ())
        for idx, (label, prompt_text) in enumerate(presets):
            chip = QtWidgets.QPushButton(label)
            chip.setProperty("promptChip", True)
            chip.setCursor(QtCore.Qt.PointingHandCursor)
            chip.setToolTip(prompt_text)
            chip.clicked.connect(
                lambda _chk=False, text=prompt_text: self._apply_prompt_preset(text)
            )
            self._prompt_chips_grid.addWidget(chip, idx // 2, idx % 2)
        self._prompt_chips_container.setVisible(bool(presets))

    def _apply_prompt_preset(self, prompt_text: str) -> None:
        self.prompt_edit.setPlainText(prompt_text)
        self.prompt_edit.setFocus()
        cursor = self.prompt_edit.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        self.prompt_edit.setTextCursor(cursor)

    def _refresh_generation_summary(self) -> None:
        variant = str(self.variant_combo.currentData() or "mobile").capitalize()
        steps = int(self.steps_spin.value())
        preset = self.size_preset_combo.currentData()
        if preset == "auto":
            res_txt = "Auto"
        elif isinstance(preset, tuple) and len(preset) == 2:
            res_txt = f"{preset[0]}×{preset[1]}"
        else:
            res_txt = f"{self.width_spin.value()}×{self.height_spin.value()}"
        self.generation_section.set_summary(f"{variant} · {steps} steps · {res_txt}")

    def _refresh_engine_indicators(self) -> None:
        rt = str(self.runtime_combo.currentData() or "auto")
        ep = str(self.onnx_provider_combo.currentData() or "auto")
        mid = self.model_id_edit.text().strip() or DREAMLITE2_REPO_ID

        pill_text, tone = format_engine_pill(model_id=mid, runtime=rt, onnx_provider=ep)
        self.engine_pill_button.setText(pill_text)
        self.engine_pill_button.setProperty("engineTone", tone)
        self.engine_pill_button.style().unpolish(self.engine_pill_button)
        self.engine_pill_button.style().polish(self.engine_pill_button)

        short_name = Path(mid).name if ("/" in mid or "\\" in mid) else mid
        if len(short_name) > 24:
            short_name = short_name[:21] + "…"
        self.runtime_section.set_summary(f"{pill_text} · {short_name}")

        # Show only runtime-relevant rows inside Model & Engine drawer.
        self._set_form_row_visible(
            self._runtime_form, self.onnx_provider_combo, rt != "pytorch"
        )
        self._set_form_row_visible(self._runtime_form, self.device_combo, rt != "onnx")
        self._set_form_row_visible(self._runtime_form, self.dtype_combo, rt != "onnx")

    @staticmethod
    def _set_form_row_visible(
        form: QtWidgets.QFormLayout, field: QtWidgets.QWidget, visible: bool
    ) -> None:
        lbl = form.labelForField(field)
        if lbl is not None:
            lbl.setVisible(bool(visible))
        field.setVisible(bool(visible))

    def _toggle_mask_tool(self, tool: str) -> None:
        if tool == "brush":
            active = self.mask_brush_button.isChecked()
            self.mask_eraser_button.blockSignals(True)
            self.mask_eraser_button.setChecked(False)
            self.mask_eraser_button.blockSignals(False)
            self.maskToolChanged.emit("brush" if active else None)
        else:
            active = self.mask_eraser_button.isChecked()
            self.mask_brush_button.blockSignals(True)
            self.mask_brush_button.setChecked(False)
            self.mask_brush_button.blockSignals(False)
            self.maskToolChanged.emit("eraser" if active else None)

    def sync_mask_tool_buttons(self, tool: Optional[str]) -> None:
        for btn, name in (
            (self.mask_brush_button, "brush"),
            (self.mask_eraser_button, "eraser"),
        ):
            btn.blockSignals(True)
            btn.setChecked(tool == name)
            btn.blockSignals(False)

    def sync_brush_size_spin(self, radius: int) -> None:
        clamped = max(2, min(256, int(radius)))
        self.brush_size_spin.blockSignals(True)
        self.brush_size_spin.setValue(clamped)
        self.brush_size_spin.blockSignals(False)
        self.brush_size_slider.blockSignals(True)
        self.brush_size_slider.setValue(clamped)
        self.brush_size_slider.blockSignals(False)

    def update_mask_status(
        self, *, has_mask: bool, coverage_ratio: float, can_undo: bool
    ) -> None:
        self.mask_undo_button.setEnabled(bool(can_undo))
        if has_mask:
            pct = coverage_ratio * 100.0
            self.mask_status_label.setText(f"Painted ({pct:.1f}% of frame)")
        else:
            self.mask_status_label.setText("None (paint or select shapes)")

    def update_canvas_frame_banner(
        self,
        *,
        is_video: bool,
        frame_index: Optional[int],
        total_frames: int,
        has_edit: bool,
        can_undo: bool,
        can_redo: bool,
        show_edited: bool,
        compare_enabled: bool,
        compare_split: float,
    ) -> None:
        if is_video and frame_index is not None:
            state_txt = "Edited" if has_edit else "Original"
            self.frame_status_label.setText(
                f"Video Frame #{frame_index} / {max(0, total_frames - 1)} · {state_txt}"
            )
            self.video_sequence_group.setEnabled(True)
            max_idx = max(0, total_frames - 1)
            self.range_start_spin.setMaximum(max_idx)
            self.range_end_spin.setMaximum(max_idx)
            if self.range_end_spin.value() == 0 and max_idx > 0:
                self.range_start_spin.setValue(frame_index)
                self.range_end_spin.setValue(min(max_idx, frame_index + 5))
        elif frame_index is not None:
            state_txt = "Edited" if has_edit else "Original"
            self.frame_status_label.setText(f"Canvas Image · {state_txt}")
            self.video_sequence_group.setEnabled(False)
        else:
            self.frame_status_label.setText("Empty Canvas · Ready to Create")
            self.video_sequence_group.setEnabled(False)

        self.show_edited_cb.blockSignals(True)
        self.show_edited_cb.setChecked(bool(show_edited))
        self.show_edited_cb.blockSignals(False)

        self.undo_frame_edit_button.setEnabled(bool(can_undo))
        self.redo_frame_edit_button.setEnabled(bool(can_redo))
        self.revert_frame_button.setEnabled(bool(has_edit))

        can_compare = bool(has_edit and show_edited)
        active_compare = bool(can_compare and compare_enabled)
        self.compare_toggle_cb.setEnabled(can_compare)
        self.compare_slider.setEnabled(active_compare)
        self._compare_strip.setVisible(active_compare)
        self.compare_toggle_cb.blockSignals(True)
        self.compare_toggle_cb.setChecked(active_compare)
        self.compare_toggle_cb.blockSignals(False)
        self.compare_slider.blockSignals(True)
        self.compare_slider.setValue(
            int(round(max(0.0, min(1.0, compare_split)) * 100))
        )
        self.compare_slider.blockSignals(False)

    def update_edited_frames_list(self, entries: List[VideoFrameEditEntry]) -> None:
        self.edited_frames_list.clear()
        for entry in entries:
            snippet = (entry.prompt or entry.mode or "edited").strip()
            if len(snippet) > 36:
                snippet = snippet[:33] + "…"
            item = QtWidgets.QListWidgetItem(
                f"Frame {entry.frame_index:06d} · {snippet}"
            )
            item.setData(QtCore.Qt.UserRole, int(entry.frame_index))
            self.edited_frames_list.addItem(item)
        count = len(entries)
        self.edited_frames_label.setText(f"Edited frames: {count}")
        self.video_sequence_group.set_summary(f"{count} edited")
        self.export_video_button.setEnabled(count > 0)
        self.clear_all_edits_button.setEnabled(count > 0)

    def _on_edited_frame_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        idx = item.data(QtCore.Qt.UserRole)
        if idx is not None:
            self.jumpToFrameRequested.emit(int(idx))

    def _on_variant_changed(self) -> None:
        variant = str(self.variant_combo.currentData() or "mobile")
        spec = get_variant_spec(variant)
        self.steps_spin.setValue(spec.default_steps)
        if not spec.cfg_free:
            self.cfg_spin.setValue(spec.default_guidance_scale)
            self.text_cfg_spin.setValue(spec.default_text_guidance_scale)
            self.image_cfg_spin.setValue(spec.default_image_guidance_scale)
        cur_model = self.model_id_edit.text().strip()
        if cur_model and cur_model.lower() != DREAMLITE2_REPO_ID.lower():
            from annolid.image_editing.dreamlite2.onnx_export import (
                find_local_dreamlite2_onnx_dir,
                is_complete_dreamlite2_onnx_dir,
                is_dreamlite2_onnx_dir,
            )

            if is_dreamlite2_onnx_dir(
                cur_model
            ) and not is_complete_dreamlite2_onnx_dir(cur_model, variant=variant):
                matching = find_local_dreamlite2_onnx_dir(variant=variant)
                if matching is not None:
                    self.model_id_edit.setText(str(matching))
                else:
                    self.model_id_edit.setText(DREAMLITE2_REPO_ID)
                    auto_idx = self.runtime_combo.findData("auto")
                    if auto_idx >= 0:
                        self.runtime_combo.setCurrentIndex(auto_idx)
        self._sync_guidance_controls()
        self._refresh_generation_summary()
        self._refresh_engine_indicators()

    def _sync_guidance_controls(self) -> None:
        variant = str(self.variant_combo.currentData() or "mobile")
        mode = str(self.mode_combo.currentData() or "inpaint")
        spec = get_variant_spec(variant)
        uses_cfg = not spec.cfg_free
        is_t2i = mode == "text_to_image"

        self.negative_prompt_edit.setEnabled(uses_cfg)
        self._negative_prompt_container.setVisible(uses_cfg)

        self.cfg_spin.setEnabled(uses_cfg and is_t2i)
        self.text_cfg_spin.setEnabled(uses_cfg and not is_t2i)
        self.image_cfg_spin.setEnabled(uses_cfg and not is_t2i)

        self._set_form_row_visible(
            self._generation_form, self.cfg_spin, uses_cfg and is_t2i
        )
        self._set_form_row_visible(
            self._generation_form, self.text_cfg_spin, uses_cfg and not is_t2i
        )
        self._set_form_row_visible(
            self._generation_form, self.image_cfg_spin, uses_cfg and not is_t2i
        )

    def _sync_mode_controls(self) -> None:
        mode = str(self.mode_combo.currentData() or "inpaint")
        for mode_id, btn in self._mode_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(mode_id == mode)
            btn.blockSignals(False)

        is_inpaint = mode == "inpaint"
        is_ref = mode == "ref_image_edit"

        self.mask_card.setVisible(is_inpaint)
        self.mask_dilate_spin.setEnabled(is_inpaint)
        self.mask_feather_spin.setEnabled(is_inpaint)
        self.preserve_unmasked_cb.setEnabled(is_inpaint)

        self.ref_controls_container.setVisible(is_ref)

        cta_map = {m_id: cta for m_id, _lbl, _tip, cta in MODE_BUTTON_SPECS}
        self.run_button.setText(cta_map.get(mode, "Run DreamLite2 on Frame"))
        if mode == "text_to_image":
            self.auto_load_canvas_cb.setText("Auto-load generated image to canvas")
        else:
            self.auto_load_canvas_cb.setText("Auto-apply edit to frame (keeps shapes)")

        self._rebuild_prompt_chips(mode)
        self._sync_guidance_controls()

    def _sync_size_controls(self) -> None:
        preset = self.size_preset_combo.currentData()
        if isinstance(preset, tuple) and len(preset) == 2:
            self.width_spin.setValue(int(preset[0]))
            self.height_spin.setValue(int(preset[1]))
        is_custom = preset == "custom"
        self.width_spin.setEnabled(is_custom)
        self.height_spin.setEnabled(is_custom)
        self.match_size_button.setEnabled(is_custom or preset == "auto")
        self._set_form_row_visible(
            self._generation_form, self.custom_size_container, preset != "auto"
        )
        self._refresh_generation_summary()

    def set_progress_status(self, message: str, step: int = 0, total: int = 0) -> None:
        self.status_label.setText(message)
        if total > 0:
            self.progress_bar.setRange(0, int(total))
            self.progress_bar.setValue(max(0, min(int(step), int(total))))
            self.progress_bar.setVisible(True)
        elif message:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setVisible(True)
        else:
            self.progress_bar.setVisible(False)

    def _browse_model_dir(self) -> None:
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Local DreamLite2 Model Directory"
        )
        if chosen:
            self.model_id_edit.setText(chosen)

    def _browse_ref_images(self) -> None:
        chosen, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self,
            "Select Reference Images",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if chosen:
            self._ref_image_paths.extend(chosen)
            self._ref_image_paths = self._ref_image_paths[
                :DREAMLITE2_MAX_REFERENCE_IMAGES
            ]
            self._update_ref_label()

    def _clear_ref_images(self) -> None:
        self._ref_image_paths.clear()
        self._update_ref_label()

    def _update_ref_label(self) -> None:
        while self._ref_thumb_layout.count():
            item = self._ref_thumb_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self._ref_image_paths:
            self._ref_thumb_widget.setVisible(False)
            self.ref_images_label.setText(
                f"No reference images (add up to {DREAMLITE2_MAX_REFERENCE_IMAGES})"
            )
            return

        for path_str in self._ref_image_paths[:DREAMLITE2_MAX_REFERENCE_IMAGES]:
            thumb = QtWidgets.QLabel()
            thumb.setFixedSize(52, 52)
            thumb.setAlignment(QtCore.Qt.AlignCenter)
            thumb.setProperty("previewCanvas", True)
            thumb.setToolTip(Path(path_str).name)
            pm = QtGui.QPixmap(path_str)
            if not pm.isNull():
                thumb.setPixmap(
                    pm.scaled(
                        46,
                        46,
                        QtCore.Qt.KeepAspectRatio,
                        QtCore.Qt.SmoothTransformation,
                    )
                )
            else:
                thumb.setText(Path(path_str).name[:6])
            self._ref_thumb_layout.addWidget(thumb)
        self._ref_thumb_layout.addStretch(1)
        self._ref_thumb_widget.setVisible(True)

        names = [Path(p).name for p in self._ref_image_paths]
        self.ref_images_label.setText(
            f"{len(names)} file(s): "
            + ", ".join(names[:4])
            + (" …" if len(names) > 4 else "")
        )

    def set_result_paths(self, paths: List[Path]) -> None:
        self._result_paths = list(paths)
        self._result_index = 0
        has_results = bool(self._result_paths)
        self.preview_group.setVisible(has_results)
        self._render_preview()
        if has_results:
            self._scroll_area.verticalScrollBar().setValue(0)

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
                310,
                190,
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

    def _apply_current_preview_to_frame(self) -> None:
        if not self._result_paths:
            return
        self.applyPreviewToFrameRequested.emit(
            str(self._result_paths[self._result_index])
        )

    def _collect_config(self) -> Optional[ImageEditingConfig]:
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QtWidgets.QMessageBox.warning(
                self, "Missing prompt", "Please enter a prompt or edit instruction."
            )
            return None

        seed_text = self.seed_edit.text().strip()
        seed_value: Optional[int] = None
        if seed_text:
            try:
                seed_value = int(seed_text)
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    self, "Invalid seed", "Seed must be a whole integer or blank."
                )
                return None

        preset = self.size_preset_combo.currentData()
        if preset == "auto":
            width_val: Optional[int] = None
            height_val: Optional[int] = None
        elif isinstance(preset, tuple) and len(preset) == 2:
            width_val, height_val = int(preset[0]), int(preset[1])
        else:
            width_val = int(self.width_spin.value())
            height_val = int(self.height_spin.value())

        return ImageEditingConfig(
            variant=self.variant_combo.currentData() or "mobile",
            mode=self.mode_combo.currentData(),
            prompt=prompt,
            negative_prompt=self.negative_prompt_edit.text().strip(),
            width=width_val,
            height=height_val,
            steps=int(self.steps_spin.value()),
            cfg_scale=float(self.cfg_spin.value()),
            text_guidance_scale=float(self.text_cfg_spin.value()),
            image_guidance_scale=float(self.image_cfg_spin.value()),
            seed=seed_value,
            num_images=int(self.num_images_spin.value()),
            mask_dilate=int(self.mask_dilate_spin.value()),
            mask_feather=int(self.mask_feather_spin.value()),
            preserve_unmasked=self.preserve_unmasked_cb.isChecked(),
            ref_image_paths=tuple(self._ref_image_paths),
            model_id=self.model_id_edit.text().strip() or DREAMLITE2_REPO_ID,
            device=self.device_combo.currentText().strip() or "auto",
            dtype=str(self.dtype_combo.currentData() or "auto"),
            local_files_only=self.local_files_only_cb.isChecked(),
            runtime=str(self.runtime_combo.currentData() or "auto"),
            onnx_provider=str(self.onnx_provider_combo.currentData() or "auto"),
        )

    def _emit_request(self) -> None:
        cfg = self._collect_config()
        if cfg is not None:
            self.runRequested.emit(cfg)

    def _emit_range_request(self) -> None:
        cfg = self._collect_config()
        if cfg is None:
            return
        start = int(self.range_start_spin.value())
        end = int(self.range_end_spin.value())
        step = max(1, int(self.range_step_spin.value()))
        if end < start:
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid frame range",
                "End frame must be greater than or equal to Start frame.",
            )
            return
        self.runRangeRequested.emit(cfg, start, end, step)


def _save_pil_atomic(image: Image.Image, dest: Path) -> None:
    from annolid.utils.atomic_io import atomic_save_pil_image

    atomic_save_pil_image(image, dest)


__all__ = ["ImageEditingConfig", "ImageEditingWidget", "_save_pil_atomic"]
