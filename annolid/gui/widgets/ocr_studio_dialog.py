"""Non-modal OCR Studio dialog powered by ``llamaindex/OCRia-nano-1``.

Provides a unified GUI workspace inside Annolid for:
  1. Running local CPU OCR on the active canvas image/video frame or any image
     file, inspecting bounding boxes, and adding OCR shapes onto the canvas.
  2. Sampling video frames (with optional canvas-selected ROI for timestamps,
     trial IDs, or apparatus overlays), jumping directly to detected frames,
     and exporting SRT subtitles, CSV, JSON, Markdown, or LabelMe JSONs.
  3. Parsing scanned or born-digital PDFs and image folders with automatic
     OCRia-nano-1 fallback and Markdown/Text/JSON/CSV/LabelMe export.
  4. Managing and verifying pinned ``llamaindex/OCRia-nano-1`` ONNX weights.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
import threading
from typing import Any, Callable, List, Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets

from annolid.core.models.adapters.ocria_nano_onnx import (
    OCRIA_NANO_LAYOUT_ARTIFACTS,
    OCRIA_NANO_OCR_ARTIFACTS,
)
from annolid.domain.ocr import (
    OCRDocumentResult,
    OCRIA_NANO_MODEL_ID,
    OCRIA_SCRIPT_GROUPS,
    OCROptions,
    OCRPageResult,
    lines_to_labelme_shapes,
    parse_roi,
)
from annolid.services.ocr_service import (
    build_ocr_cli_command,
    download_ocria_nano_models,
    export_ocr_result,
    ocr_image,
    ocr_path,
    ocr_pdf,
    ocr_status,
    ocr_video,
)
from annolid.utils.cancellation import InferenceCancelledError


class _OcrJobWorker(QtCore.QObject):
    """Background worker for non-blocking OCR inference and model downloads."""

    progress = QtCore.Signal(int, int, str)
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()
    finished = QtCore.Signal()

    def __init__(
        self,
        fn: Callable[[Callable[[int, int | None, str], None], threading.Event], Any],
    ) -> None:
        super().__init__()
        self._fn = fn
        self._stop_event = threading.Event()

    def cancel(self) -> None:
        self._stop_event.set()

    @QtCore.Slot()
    def run(self) -> None:
        try:
            result = self._fn(self._emit_progress, self._stop_event)
            if self._stop_event.is_set():
                self.cancelled.emit()
            else:
                self.succeeded.emit(result)
        except InferenceCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()

    def _emit_progress(self, step: int, total: int | None, message: str) -> None:
        self.progress.emit(int(step), int(total or 0), str(message))


_RETIRING_OCR_THREADS: List[QtCore.QThread] = []
_GUI_DISPLAY_ARTIFACTS = tuple(OCRIA_NANO_OCR_ARTIFACTS) + tuple(
    art for art in OCRIA_NANO_LAYOUT_ARTIFACTS if art.name == "tablenet.onnx"
)


class OcrStudioWidget(QtWidgets.QWidget):
    """Unified OCRia-nano-1 studio for canvas frames, images, videos, and PDFs."""

    jumpToFrameRequested = QtCore.Signal(int)

    def __init__(
        self,
        *,
        current_image_getter: Optional[Callable[[], Any]] = None,
        current_roi_getter: Optional[
            Callable[[], Optional[tuple[int, int, int, int]]]
        ] = None,
        current_video_getter: Optional[Callable[[], Optional[str]]] = None,
        current_pdf_getter: Optional[Callable[[], Optional[str]]] = None,
        frame_token_getter: Optional[Callable[[], Any]] = None,
        apply_shapes_callback: Optional[
            Callable[[Sequence[dict[str, Any]], bool], int]
        ] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._current_image_getter = current_image_getter
        self._current_roi_getter = current_roi_getter
        self._current_video_getter = current_video_getter
        self._current_pdf_getter = current_pdf_getter
        self._frame_token_getter = frame_token_getter
        self._apply_shapes_callback = apply_shapes_callback

        self._job_thread: Optional[QtCore.QThread] = None
        self._job_worker: Optional[_OcrJobWorker] = None
        self._active_job_kind: str = ""
        self._closing: bool = False

        self._last_frame_result: Optional[OCRPageResult] = None
        self._last_frame_token: Any = None
        self._last_frame_from_canvas: bool = False
        self._last_video_result: Optional[OCRDocumentResult] = None
        self._last_pdf_result: Optional[OCRDocumentResult] = None

        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------ #
    # UI construction
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Header status banner
        header = QtWidgets.QFrame(self)
        header.setStyleSheet(
            "QFrame { background: #F0F9FF; border: 1px solid #BAE6FD; border-radius: 8px; }"
        )
        h_layout = QtWidgets.QHBoxLayout(header)
        h_layout.setContentsMargins(12, 8, 12, 8)
        h_layout.setSpacing(10)

        info_col = QtWidgets.QVBoxLayout()
        info_col.setSpacing(2)
        self.header_title_label = QtWidgets.QLabel(
            f"OCRia-nano-1 Studio ({OCRIA_NANO_MODEL_ID})", header
        )
        self.header_title_label.setStyleSheet(
            "font-weight: 600; font-size: 13px; color: #0369A1; border: none;"
        )
        self.header_status_label = QtWidgets.QLabel("", header)
        self.header_status_label.setStyleSheet(
            "font-size: 11px; color: #334155; border: none;"
        )
        self.header_status_label.setWordWrap(True)
        info_col.addWidget(self.header_title_label)
        info_col.addWidget(self.header_status_label)
        h_layout.addLayout(info_col, 1)

        self.quick_download_btn = QtWidgets.QPushButton("Download Models", header)
        self.quick_download_btn.setToolTip(
            "Download and SHA-256 verify OCRia-nano-1 ONNX weights from HuggingFace."
        )
        self.quick_download_btn.clicked.connect(self._on_download_models)
        h_layout.addWidget(self.quick_download_btn)

        self.refresh_btn = QtWidgets.QPushButton("Refresh", header)
        self.refresh_btn.clicked.connect(self.refresh)
        h_layout.addWidget(self.refresh_btn)

        root.addWidget(header)

        # Tabs
        self.tabs = QtWidgets.QTabWidget(self)
        self._build_frame_tab()
        self._build_video_tab()
        self._build_pdf_tab()
        self._build_models_tab()
        root.addWidget(self.tabs, 1)

        # Bottom progress & cancel bar
        prog_row = QtWidgets.QHBoxLayout()
        prog_row.setSpacing(8)
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("Idle")
        prog_row.addWidget(self.progress_bar, 1)

        self.stop_btn = QtWidgets.QPushButton("Stop", self)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._cancel_active_job)
        prog_row.addWidget(self.stop_btn)
        root.addLayout(prog_row)

    def _build_frame_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        src_row = QtWidgets.QHBoxLayout()
        self.frame_path_edit = QtWidgets.QLineEdit(tab)
        self.frame_path_edit.setPlaceholderText(
            "Leave empty to OCR the active canvas frame, or pick an image file..."
        )
        browse_btn = QtWidgets.QPushButton("Browse Image…", tab)
        browse_btn.clicked.connect(self._browse_image_file)
        self.run_canvas_btn = QtWidgets.QPushButton("OCR Active Canvas", tab)
        self.run_canvas_btn.clicked.connect(
            lambda: self._on_run_frame_ocr(use_canvas=True)
        )
        self.run_image_btn = QtWidgets.QPushButton("OCR Image File", tab)
        self.run_image_btn.clicked.connect(
            lambda: self._on_run_frame_ocr(use_canvas=False)
        )
        src_row.addWidget(self.frame_path_edit, 1)
        src_row.addWidget(browse_btn)
        src_row.addWidget(self.run_canvas_btn)
        src_row.addWidget(self.run_image_btn)
        layout.addLayout(src_row)

        opts_row = QtWidgets.QHBoxLayout()
        opts_row.addWidget(QtWidgets.QLabel("ROI (x1,y1,x2,y2):", tab))
        self.frame_roi_edit = QtWidgets.QLineEdit(tab)
        self.frame_roi_edit.setPlaceholderText("optional, e.g. 0,0,360,60")
        self.frame_roi_edit.setMaximumWidth(180)
        roi_btn = QtWidgets.QPushButton("From Selection", tab)
        roi_btn.setToolTip(
            "Populate ROI from the currently selected shape on the canvas."
        )
        roi_btn.clicked.connect(
            lambda: self._fill_roi_from_selection(self.frame_roi_edit)
        )
        opts_row.addWidget(self.frame_roi_edit)
        opts_row.addWidget(roi_btn)

        opts_row.addWidget(QtWidgets.QLabel("Min Conf:", tab))
        self.frame_conf_spin = QtWidgets.QDoubleSpinBox(tab)
        self.frame_conf_spin.setRange(0.0, 1.0)
        self.frame_conf_spin.setSingleStep(0.05)
        self.frame_conf_spin.setValue(0.0)
        opts_row.addWidget(self.frame_conf_spin)

        self.frame_orient_cb = QtWidgets.QCheckBox("Auto-orient", tab)
        self.frame_orient_cb.setChecked(True)
        self.frame_tiling_cb = QtWidgets.QCheckBox("Large-page tiling", tab)
        self.frame_tiling_cb.setChecked(False)
        self.enable_layout_cb = QtWidgets.QCheckBox("LayoutNet (tables)", tab)
        self.enable_layout_cb.setChecked(False)
        self.enable_layout_cb.setToolTip(
            "Run native ONNX LayoutNet (tablenet.onnx) for spanning-cell tables "
            "and 13-class semantic layout blocks."
        )
        self.enable_layout_cb.toggled.connect(self._on_layout_toggled)
        opts_row.addWidget(self.frame_orient_cb)
        opts_row.addWidget(self.frame_tiling_cb)
        opts_row.addWidget(self.enable_layout_cb)
        opts_row.addStretch(1)
        layout.addLayout(opts_row)

        # Canvas shape insertion controls
        shape_row = QtWidgets.QHBoxLayout()
        shape_row.addWidget(QtWidgets.QLabel("Canvas Label:", tab))
        self.label_mode_combo = QtWidgets.QComboBox(tab)
        self.label_mode_combo.addItem("Fixed ('ocr_text')", "fixed")
        self.label_mode_combo.addItem("Recognized Text", "text")
        self.label_mode_combo.addItem("Prefixed ('ocr_text:...')", "prefix")
        shape_row.addWidget(self.label_mode_combo)

        self.shape_type_combo = QtWidgets.QComboBox(tab)
        self.shape_type_combo.addItem("Polygon (4-pt quad)", "polygon")
        self.shape_type_combo.addItem("Rectangle", "rectangle")
        shape_row.addWidget(self.shape_type_combo)

        self.replace_ocr_shapes_cb = QtWidgets.QCheckBox(
            "Replace prior OCR shapes", tab
        )
        self.replace_ocr_shapes_cb.setChecked(True)
        shape_row.addWidget(self.replace_ocr_shapes_cb)

        self.add_shapes_btn = QtWidgets.QPushButton("Add OCR Boxes to Canvas", tab)
        self.add_shapes_btn.setEnabled(False)
        self.add_shapes_btn.clicked.connect(self._on_add_shapes_to_canvas)
        shape_row.addWidget(self.add_shapes_btn)
        shape_row.addStretch(1)
        layout.addLayout(shape_row)

        # Results splitter: detected lines table + markdown/text preview
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal, tab)
        self.frame_lines_table = QtWidgets.QTableWidget(0, 6, splitter)
        self.frame_lines_table.setHorizontalHeaderLabels(
            ["#", "Text", "Conf", "Script", "Layout", "BBox"]
        )
        self.frame_lines_table.horizontalHeader().setStretchLastSection(True)
        self.frame_lines_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.frame_lines_table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectRows
        )

        self.frame_output_edit = QtWidgets.QPlainTextEdit(splitter)
        self.frame_output_edit.setPlaceholderText(
            "Recognized text / Markdown will appear here."
        )
        splitter.setSizes([420, 380])
        layout.addWidget(splitter, 1)

        export_row = QtWidgets.QHBoxLayout()
        copy_btn = QtWidgets.QPushButton("Copy Text", tab)
        copy_btn.clicked.connect(
            lambda: self._copy_text(self.frame_output_edit.toPlainText())
        )
        export_md_btn = QtWidgets.QPushButton("Export Markdown…", tab)
        export_md_btn.clicked.connect(
            lambda: self._export_result(self._last_frame_result, "markdown")
        )
        export_json_btn = QtWidgets.QPushButton("Export JSON…", tab)
        export_json_btn.clicked.connect(
            lambda: self._export_result(self._last_frame_result, "json")
        )
        export_lm_btn = QtWidgets.QPushButton("Export LabelMe JSON…", tab)
        export_lm_btn.clicked.connect(
            lambda: self._export_result(self._last_frame_result, "labelme")
        )
        export_row.addWidget(copy_btn)
        export_row.addWidget(export_md_btn)
        export_row.addWidget(export_json_btn)
        export_row.addWidget(export_lm_btn)
        export_row.addStretch(1)
        layout.addLayout(export_row)

        self.tabs.addTab(tab, "Frame / Image")

    def _build_video_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        vid_row = QtWidgets.QHBoxLayout()
        self.video_path_edit = QtWidgets.QLineEdit(tab)
        self.video_path_edit.setPlaceholderText(
            "Path to video file (.mp4, .avi, .mov, .mkv)..."
        )
        vid_browse = QtWidgets.QPushButton("Browse Video…", tab)
        vid_browse.clicked.connect(self._browse_video_file)
        self.run_video_btn = QtWidgets.QPushButton("Run Video OCR", tab)
        self.run_video_btn.clicked.connect(self._on_run_video_ocr)
        vid_row.addWidget(self.video_path_edit, 1)
        vid_row.addWidget(vid_browse)
        vid_row.addWidget(self.run_video_btn)
        layout.addLayout(vid_row)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.addWidget(QtWidgets.QLabel("Start:", tab))
        self.vid_start_spin = QtWidgets.QSpinBox(tab)
        self.vid_start_spin.setRange(0, 10_000_000)
        self.vid_start_spin.setValue(0)
        ctrl_row.addWidget(self.vid_start_spin)

        ctrl_row.addWidget(QtWidgets.QLabel("End (-1=all):", tab))
        self.vid_end_spin = QtWidgets.QSpinBox(tab)
        self.vid_end_spin.setRange(-1, 10_000_000)
        self.vid_end_spin.setValue(-1)
        ctrl_row.addWidget(self.vid_end_spin)

        ctrl_row.addWidget(QtWidgets.QLabel("Every N frames:", tab))
        self.vid_step_spin = QtWidgets.QSpinBox(tab)
        self.vid_step_spin.setRange(1, 100_000)
        self.vid_step_spin.setValue(30)
        ctrl_row.addWidget(self.vid_step_spin)

        ctrl_row.addWidget(QtWidgets.QLabel("ROI:", tab))
        self.vid_roi_edit = QtWidgets.QLineEdit(tab)
        self.vid_roi_edit.setPlaceholderText("x1,y1,x2,y2")
        self.vid_roi_edit.setMaximumWidth(150)
        vid_roi_btn = QtWidgets.QPushButton("From Selection", tab)
        vid_roi_btn.clicked.connect(
            lambda: self._fill_roi_from_selection(self.vid_roi_edit)
        )
        ctrl_row.addWidget(self.vid_roi_edit)
        ctrl_row.addWidget(vid_roi_btn)

        self.vid_dedup_cb = QtWidgets.QCheckBox("Deduplicate timeline", tab)
        self.vid_dedup_cb.setChecked(True)
        ctrl_row.addWidget(self.vid_dedup_cb)
        ctrl_row.addStretch(1)
        layout.addLayout(ctrl_row)

        self.video_table = QtWidgets.QTableWidget(0, 5, tab)
        self.video_table.setHorizontalHeaderLabels(
            ["Frame", "Time (s)", "Lines", "Conf", "Recognized Text"]
        )
        self.video_table.horizontalHeader().setStretchLastSection(True)
        self.video_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.video_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.video_table.cellDoubleClicked.connect(self._on_video_row_double_clicked)
        layout.addWidget(self.video_table, 1)

        tip = QtWidgets.QLabel(
            "Tip: Double-click any frame row to jump the main Annolid video player to that frame.",
            tab,
        )
        tip.setStyleSheet("color: #64748B; font-size: 11px;")
        layout.addWidget(tip)

        v_export = QtWidgets.QHBoxLayout()
        for label, fmt in (
            ("Export SRT…", "srt"),
            ("Export CSV…", "csv"),
            ("Export JSON…", "json"),
            ("Export Markdown…", "markdown"),
            ("Export LabelMe Dir…", "labelme"),
            ("Export NDJSON Store…", "ndjson"),
        ):
            btn = QtWidgets.QPushButton(label, tab)
            btn.clicked.connect(
                lambda _checked=False, f=fmt: self._export_result(
                    self._last_video_result, f
                )
            )
            v_export.addWidget(btn)
        v_export.addStretch(1)
        layout.addLayout(v_export)

        self.tabs.addTab(tab, "Video Frames")

    def _build_pdf_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        path_row = QtWidgets.QHBoxLayout()
        self.pdf_path_edit = QtWidgets.QLineEdit(tab)
        self.pdf_path_edit.setPlaceholderText("Path to PDF document or image folder...")
        pdf_btn = QtWidgets.QPushButton("Browse PDF…", tab)
        pdf_btn.clicked.connect(self._browse_pdf_file)
        dir_btn = QtWidgets.QPushButton("Browse Folder…", tab)
        dir_btn.clicked.connect(self._browse_image_dir)
        self.run_pdf_btn = QtWidgets.QPushButton("Run PDF / Batch OCR", tab)
        self.run_pdf_btn.clicked.connect(self._on_run_pdf_ocr)
        path_row.addWidget(self.pdf_path_edit, 1)
        path_row.addWidget(pdf_btn)
        path_row.addWidget(dir_btn)
        path_row.addWidget(self.run_pdf_btn)
        layout.addLayout(path_row)

        opts_row = QtWidgets.QHBoxLayout()
        opts_row.addWidget(QtWidgets.QLabel("PDF Mode:", tab))
        self.pdf_mode_combo = QtWidgets.QComboBox(tab)
        self.pdf_mode_combo.addItem("Auto (Text Layer + OCR Scanned)", "auto")
        self.pdf_mode_combo.addItem("OCR Only (Force OCRia-nano-1)", "ocr_only")
        self.pdf_mode_combo.addItem("Hybrid (Text Layer + OCR Figures)", "hybrid")
        opts_row.addWidget(self.pdf_mode_combo)

        opts_row.addWidget(QtWidgets.QLabel("DPI:", tab))
        self.pdf_dpi_spin = QtWidgets.QSpinBox(tab)
        self.pdf_dpi_spin.setRange(72, 600)
        self.pdf_dpi_spin.setValue(200)
        opts_row.addWidget(self.pdf_dpi_spin)

        opts_row.addWidget(QtWidgets.QLabel("Start Page:", tab))
        self.pdf_start_spin = QtWidgets.QSpinBox(tab)
        self.pdf_start_spin.setRange(1, 100_000)
        self.pdf_start_spin.setValue(1)
        opts_row.addWidget(self.pdf_start_spin)

        opts_row.addWidget(QtWidgets.QLabel("End Page (0=all):", tab))
        self.pdf_end_spin = QtWidgets.QSpinBox(tab)
        self.pdf_end_spin.setRange(0, 100_000)
        self.pdf_end_spin.setValue(0)
        opts_row.addWidget(self.pdf_end_spin)

        self.pdf_layout_cb = QtWidgets.QCheckBox("LayoutNet (tables)", tab)
        self.pdf_layout_cb.setChecked(False)
        self.pdf_layout_cb.setToolTip(
            "Detect spanning-cell tables and semantic blocks via tablenet.onnx."
        )
        self.pdf_layout_cb.toggled.connect(self._on_layout_toggled)
        opts_row.addWidget(self.pdf_layout_cb)
        opts_row.addStretch(1)
        layout.addLayout(opts_row)

        self.pdf_output_edit = QtWidgets.QPlainTextEdit(tab)
        self.pdf_output_edit.setPlaceholderText(
            "Extracted Markdown from PDF pages or image batch will appear here."
        )
        layout.addWidget(self.pdf_output_edit, 1)

        p_export = QtWidgets.QHBoxLayout()
        copy_pdf_btn = QtWidgets.QPushButton("Copy Markdown", tab)
        copy_pdf_btn.clicked.connect(
            lambda: self._copy_text(self.pdf_output_edit.toPlainText())
        )
        p_export.addWidget(copy_pdf_btn)
        for label, fmt in (
            ("Export Markdown…", "markdown"),
            ("Export Text…", "txt"),
            ("Export JSON…", "json"),
            ("Export CSV…", "csv"),
            ("Export LabelMe Dir…", "labelme"),
        ):
            btn = QtWidgets.QPushButton(label, tab)
            btn.clicked.connect(
                lambda _checked=False, f=fmt: self._export_result(
                    self._last_pdf_result, f
                )
            )
            p_export.addWidget(btn)
        p_export.addStretch(1)
        layout.addLayout(p_export)

        self.tabs.addTab(tab, "PDF & Batch")

    def _build_models_tab(self) -> None:
        tab = QtWidgets.QWidget(self)
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setSpacing(8)

        form = QtWidgets.QFormLayout()
        dir_row = QtWidgets.QHBoxLayout()
        self.model_dir_edit = QtWidgets.QLineEdit(tab)
        self.model_dir_edit.setPlaceholderText(
            "Default (~/.annolid/models/ocria_nano_1)"
        )
        dir_browse = QtWidgets.QPushButton("Choose Folder…", tab)
        dir_browse.clicked.connect(self._browse_model_dir)
        dir_row.addWidget(self.model_dir_edit, 1)
        dir_row.addWidget(dir_browse)
        form.addRow("Model Directory:", dir_row)

        self.backend_combo = QtWidgets.QComboBox(tab)
        self.backend_combo.addItem("Auto (Native ONNX preferred)", "auto")
        self.backend_combo.addItem("Native ONNX Runtime (ocria-nano-onnx)", "onnx")
        self.backend_combo.addItem("LiteParse (if installed)", "liteparse")
        form.addRow("OCR Backend:", self.backend_combo)

        self.latin_only_cb = QtWidgets.QCheckBox(
            "Latin-only compact download (~1.45 MB instead of ~13.3 MB multilingual)",
            tab,
        )
        self.latin_only_cb.setChecked(False)
        self.latin_only_cb.toggled.connect(lambda _c: self._refresh_cli_preview())
        form.addRow("Script Pack:", self.latin_only_cb)

        self.include_layout_download_cb = QtWidgets.QCheckBox(
            "Include LayoutNet (`tablenet.onnx`, ~17.2 MB) for spanning-cell tables & layout blocks",
            tab,
        )
        self.include_layout_download_cb.setChecked(False)
        form.addRow("Table & Layout:", self.include_layout_download_cb)
        layout.addLayout(form)

        btn_row = QtWidgets.QHBoxLayout()
        self.download_models_btn = QtWidgets.QPushButton(
            "Download / Verify OCRia-nano-1 Models", tab
        )
        self.download_models_btn.clicked.connect(self._on_download_models)
        btn_row.addWidget(self.download_models_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.artifacts_table = QtWidgets.QTableWidget(0, 4, tab)
        self.artifacts_table.setHorizontalHeaderLabels(
            ["File", "Group", "Size (MB)", "Status"]
        )
        self.artifacts_table.horizontalHeader().setStretchLastSection(True)
        self.artifacts_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.artifacts_table, 1)

        cli_row = QtWidgets.QHBoxLayout()
        self.cli_preview_edit = QtWidgets.QLineEdit(tab)
        self.cli_preview_edit.setReadOnly(True)
        copy_cli_btn = QtWidgets.QPushButton("Copy CLI", tab)
        copy_cli_btn.clicked.connect(
            lambda: self._copy_text(self.cli_preview_edit.text())
        )
        cli_row.addWidget(QtWidgets.QLabel("CLI:", tab))
        cli_row.addWidget(self.cli_preview_edit, 1)
        cli_row.addWidget(copy_cli_btn)
        layout.addLayout(cli_row)

        self.tabs.addTab(tab, "Models & Settings")

    # ------------------------------------------------------------------ #
    # Public helpers
    # ------------------------------------------------------------------ #

    def select_tab(self, name: str) -> None:
        mapping = {
            "frame": 0,
            "image": 0,
            "video": 1,
            "pdf": 2,
            "batch": 2,
            "models": 3,
        }
        idx = mapping.get(str(name or "").strip().lower(), 0)
        if 0 <= idx < self.tabs.count():
            self.tabs.setCurrentIndex(idx)

    def _on_layout_toggled(self, checked: bool) -> None:
        state = bool(checked)
        for cb in (
            getattr(self, "enable_layout_cb", None),
            getattr(self, "pdf_layout_cb", None),
        ):
            if cb is not None and cb.isChecked() != state:
                cb.blockSignals(True)
                cb.setChecked(state)
                cb.blockSignals(False)
        dl_cb = getattr(self, "include_layout_download_cb", None)
        if state and dl_cb is not None and not dl_cb.isChecked():
            dl_cb.setChecked(True)
        self._refresh_cli_preview()

    def refresh(self) -> None:
        if callable(self._current_video_getter):
            vid = self._current_video_getter()
            if vid and not self.video_path_edit.text().strip():
                self.video_path_edit.setText(str(vid))
        if callable(self._current_pdf_getter):
            pdf = self._current_pdf_getter()
            if pdf and not self.pdf_path_edit.text().strip():
                self.pdf_path_edit.setText(str(pdf))

        model_dir = self.model_dir_edit.text().strip() or None
        scripts = ("latin",) if self.latin_only_cb.isChecked() else OCRIA_SCRIPT_GROUPS
        info = ocr_status(model_dir=model_dir, scripts=scripts, include_layout=True)
        models = info["models"]
        runtimes = info["runtimes"]
        ort_ok = bool(runtimes["onnxruntime"]["available"])
        pdf_ok = bool(runtimes["pymupdf"]["available"])
        layout_ok = bool(info.get("layout_ready", False))
        scripts_str = ", ".join(models["installed_scripts"]) or "none"
        status_text = (
            f"Backend: {info['active_backend']} | "
            f"ONNX Runtime: {'ready' if ort_ok else 'missing'} | "
            f"PyMuPDF: {'ready' if pdf_ok else 'missing'} | "
            f"LayoutNet: {'ready' if layout_ok else 'not downloaded'} | "
            f"Scripts: {scripts_str} | "
            f"Dir: {models['model_dir']}"
        )
        self.header_status_label.setText(status_text)

        present_names = {item["name"] for item in models["present_files"]}
        self.artifacts_table.setRowCount(len(_GUI_DISPLAY_ARTIFACTS))
        for row_idx, art in enumerate(_GUI_DISPLAY_ARTIFACTS):
            installed = art.name in present_names
            vals = (
                art.name,
                art.group,
                f"{art.size / 1e6:.2f}",
                "Installed" if installed else "Not downloaded",
            )
            for col_idx, val in enumerate(vals):
                self.artifacts_table.setItem(
                    row_idx, col_idx, QtWidgets.QTableWidgetItem(val)
                )
        self._refresh_cli_preview()

    def _refresh_cli_preview(self) -> None:
        target = (
            self.pdf_path_edit.text().strip()
            or self.video_path_edit.text().strip()
            or self.frame_path_edit.text().strip()
            or "document.pdf"
        )
        cmd = build_ocr_cli_command(
            target,
            latin_only=self.latin_only_cb.isChecked(),
            tiling=self.frame_tiling_cb.isChecked(),
            enable_layout=self.enable_layout_cb.isChecked(),
            min_confidence=float(self.frame_conf_spin.value()),
        )
        self.cli_preview_edit.setText(cmd)

    # ------------------------------------------------------------------ #
    # Options & browse helpers
    # ------------------------------------------------------------------ #

    def _build_options(self, *, roi_text: str = "") -> OCROptions:
        scripts = ("latin",) if self.latin_only_cb.isChecked() else OCRIA_SCRIPT_GROUPS
        return OCROptions(
            model_dir=self.model_dir_edit.text().strip() or None,
            backend=self.backend_combo.currentData() or "auto",
            scripts=scripts,
            auto_orient=self.frame_orient_cb.isChecked(),
            enable_tiling=self.frame_tiling_cb.isChecked(),
            enable_layout=self.enable_layout_cb.isChecked(),
            min_confidence=float(self.frame_conf_spin.value()),
            roi=parse_roi(roi_text) if roi_text.strip() else None,
            auto_download=True,
        )

    def _ensure_ocr_runtime(self, *, needs_pdf: bool = False) -> bool:
        info = ocr_status(self.model_dir_edit.text().strip() or None)
        ort_ok = bool(info["runtimes"]["onnxruntime"]["available"])
        lp_ok = bool(info["runtimes"]["liteparse"]["available"])
        if not ort_ok and not lp_ok:
            from annolid.gui.runtime_installer import ensure_gui_capability

            if not ensure_gui_capability(self, "ocr", feature_title="OCRia-nano-1 OCR"):
                return False
        if needs_pdf and not bool(info["runtimes"]["pymupdf"]["available"]):
            from annolid.gui.runtime_installer import ensure_gui_capability

            if not ensure_gui_capability(self, "pdf", feature_title="PDF OCR"):
                return False
        return True

    def _fill_roi_from_selection(self, target_edit: QtWidgets.QLineEdit) -> None:
        if not callable(self._current_roi_getter):
            return
        roi = self._current_roi_getter()
        if roi is None:
            QtWidgets.QMessageBox.information(
                self,
                "No Canvas Selection",
                "Select a rectangle or polygon shape on the Annolid canvas first.",
            )
            return
        target_edit.setText(",".join(str(int(v)) for v in roi))

    def _browse_image_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Image for OCR",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;All Files (*)",
        )
        if path:
            self.frame_path_edit.setText(path)
            self._refresh_cli_preview()

    def _browse_video_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Video for OCR",
            "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All Files (*)",
        )
        if path:
            self.video_path_edit.setText(path)
            self._refresh_cli_preview()

    def _browse_pdf_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select PDF for OCR",
            "",
            "PDF Files (*.pdf);;All Files (*)",
        )
        if path:
            self.pdf_path_edit.setText(path)
            self._refresh_cli_preview()

    def _browse_image_dir(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Image Folder for Batch OCR"
        )
        if folder:
            self.pdf_path_edit.setText(folder)
            self._refresh_cli_preview()

    def _browse_model_dir(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select OCRia-nano-1 Model Directory"
        )
        if folder:
            self.model_dir_edit.setText(folder)
            self.refresh()

    # ------------------------------------------------------------------ #
    # Background job lifecycle
    # ------------------------------------------------------------------ #

    def _set_busy(self, busy: bool, status_msg: str = "") -> None:
        for btn in (
            self.quick_download_btn,
            self.download_models_btn,
            self.run_canvas_btn,
            self.run_image_btn,
            self.run_video_btn,
            self.run_pdf_btn,
        ):
            btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)
        if not busy:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(status_msg or "Idle")
        elif status_msg:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(status_msg)

    def _start_job(
        self,
        kind: str,
        fn: Callable[[Callable[[int, int | None, str], None], threading.Event], Any],
        on_success: Callable[[Any], None],
        start_message: str,
    ) -> None:
        if self._job_thread is not None:
            QtWidgets.QMessageBox.information(
                self,
                "OCR Busy",
                "Another OCR task is currently running. Stop it or wait for it to finish.",
            )
            return

        from annolid.gui.qt_threads import attach_worker_to_thread

        worker = _OcrJobWorker(fn)

        def _guarded_success(result: Any) -> None:
            if self._closing:
                return
            on_success(result)

        thread: QtCore.QThread | None = None

        def _finish_cleanup() -> None:
            if thread is not None:
                self._on_thread_finished(thread)

        thread, bridge = attach_worker_to_thread(
            worker,
            owner=self,
            on_thread_finished=_finish_cleanup,
        )
        thread.started.connect(worker.run)
        bridge.connect(worker.progress, self._on_job_progress, arity=3)
        bridge.connect(worker.succeeded, _guarded_success, arity=1)
        bridge.connect(worker.failed, self._on_job_failed, arity=1)
        bridge.connect(worker.cancelled, self._on_job_cancelled, arity=0)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)

        self._job_worker = worker
        self._job_thread = thread
        self._job_bridge = bridge
        self._active_job_kind = kind
        self._set_busy(True, start_message)
        thread.start()

    @QtCore.Slot(int, int, str)
    def _on_job_progress(self, step: int, total: int, message: str) -> None:
        if self._closing:
            return
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(step, total))
        else:
            self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat(message)

    @QtCore.Slot(str)
    def _on_job_failed(self, err: str) -> None:
        if self._closing:
            return
        self._set_busy(False, "Failed")
        QtWidgets.QMessageBox.critical(self, "OCR Error", err)

    @QtCore.Slot()
    def _on_job_cancelled(self) -> None:
        if self._closing:
            return
        self._set_busy(False, "Cancelled")

    def _on_thread_finished(self, thread: QtCore.QThread) -> None:
        if self._job_thread is thread:
            self._job_thread = None
            self._job_worker = None
            self._job_bridge = None
            self._active_job_kind = ""
        with contextlib.suppress(ValueError):
            _RETIRING_OCR_THREADS.remove(thread)

    def _cancel_active_job(self) -> None:
        if self._job_worker is not None:
            self._job_worker.cancel()
            if not self._closing:
                self.progress_bar.setFormat("Cancelling…")

    def shutdown_workers(self) -> None:
        from annolid.gui.qt_threads import retire_thread

        self._closing = True
        worker = self._job_worker
        thread = self._job_thread
        bridge = getattr(self, "_job_bridge", None)
        self._job_worker = None
        self._job_thread = None
        self._job_bridge = None
        self._active_job_kind = ""
        if worker is not None:
            worker.cancel()
        retire_thread(thread, worker, bridge=bridge, wait_ms=0)

    # ------------------------------------------------------------------ #
    # Task handlers
    # ------------------------------------------------------------------ #

    def _on_download_models(self) -> None:
        model_dir = self.model_dir_edit.text().strip() or None
        scripts = ("latin",) if self.latin_only_cb.isChecked() else OCRIA_SCRIPT_GROUPS
        include_layout = (
            self.include_layout_download_cb.isChecked()
            or self.enable_layout_cb.isChecked()
        )

        def _work(progress_cb, _stop_event):
            return download_ocria_nano_models(
                model_dir=model_dir,
                scripts=scripts,
                include_layout=include_layout,
                verify_checksums=True,
                progress_callback=progress_cb,
            )

        def _done(status: dict[str, Any]) -> None:
            self._set_busy(False, "OCRia-nano-1 models ready")
            self.refresh()
            QtWidgets.QMessageBox.information(
                self,
                "OCRia-nano-1 Ready",
                f"Downloaded {len(status.get('downloaded_files', []))} file(s), "
                f"verified {len(status.get('present_files', []))} total in:\n"
                f"{status.get('model_dir')}",
            )

        self._start_job("download", _work, _done, "Downloading OCRia-nano-1…")

    def _on_run_frame_ocr(self, *, use_canvas: bool) -> None:
        if not self._ensure_ocr_runtime(needs_pdf=False):
            return
        try:
            opts = self._build_options(roi_text=self.frame_roi_edit.text())
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid ROI", str(exc))
            return

        captured_token: Any = None
        source: Any
        if use_canvas:
            img = (
                self._current_image_getter()
                if callable(self._current_image_getter)
                else None
            )
            if img is None:
                QtWidgets.QMessageBox.warning(
                    self,
                    "No Active Frame",
                    "Open an image or video in Annolid before running canvas OCR.",
                )
                return
            source = img.copy() if hasattr(img, "copy") else img
            if callable(self._frame_token_getter):
                captured_token = self._frame_token_getter()
        else:
            raw_path = self.frame_path_edit.text().strip()
            if not raw_path:
                QtWidgets.QMessageBox.warning(
                    self, "Missing Image", "Select an image file first."
                )
                return
            source = Path(raw_path)

        def _work(progress_cb, _stop_event):
            progress_cb(0, 0, "Running OCRia-nano-1 on image…")
            return ocr_image(source, options=opts, progress_callback=progress_cb)

        def _done(result: OCRPageResult) -> None:
            self._last_frame_result = result
            self._last_frame_token = captured_token
            self._last_frame_from_canvas = bool(use_canvas)
            self._populate_frame_result(result)
            table_note = f", {len(result.tables)} table(s)" if result.tables else ""
            self._set_busy(
                False,
                f"Detected {len(result.lines)} line(s){table_note} in {result.duration_ms:.0f} ms",
            )
            self.refresh()

        self._start_job("frame", _work, _done, "Running OCRia-nano-1…")

    def _populate_frame_result(self, result: OCRPageResult) -> None:
        self.frame_lines_table.setRowCount(len(result.lines))
        for idx, line in enumerate(result.lines):
            bbox_txt = ", ".join(f"{v:.0f}" for v in line.bbox)
            vals = (
                str(idx + 1),
                line.text,
                f"{line.confidence:.2f}",
                line.script,
                line.layout_class or "-",
                bbox_txt,
            )
            for col, val in enumerate(vals):
                self.frame_lines_table.setItem(
                    idx, col, QtWidgets.QTableWidgetItem(val)
                )
        self.frame_output_edit.setPlainText(result.markdown or result.text)
        self.add_shapes_btn.setEnabled(
            bool(result.lines) and callable(self._apply_shapes_callback)
        )

    def _on_add_shapes_to_canvas(self) -> None:
        if self._last_frame_result is None or not callable(self._apply_shapes_callback):
            return
        if self._last_frame_from_canvas and callable(self._frame_token_getter):
            current_token = self._frame_token_getter()
            if (
                self._last_frame_token is not None
                and current_token != self._last_frame_token
            ):
                QtWidgets.QMessageBox.warning(
                    self,
                    "Canvas Frame Changed",
                    "The active canvas image or video frame changed after OCR ran.\n"
                    "Re-run 'OCR Active Canvas' on the current frame before adding boxes.",
                )
                return
        shapes = lines_to_labelme_shapes(
            self._last_frame_result.lines,
            label_mode=self.label_mode_combo.currentData() or "fixed",
            shape_type=self.shape_type_combo.currentData() or "polygon",
            min_confidence=float(self.frame_conf_spin.value()),
        )
        added = self._apply_shapes_callback(
            shapes, self.replace_ocr_shapes_cb.isChecked()
        )
        self.progress_bar.setFormat(f"Added {added} OCR shape(s) to canvas")

    def _on_run_video_ocr(self) -> None:
        if not self._ensure_ocr_runtime(needs_pdf=False):
            return
        vid_path = self.video_path_edit.text().strip()
        if not vid_path:
            QtWidgets.QMessageBox.warning(
                self, "Missing Video", "Select a video file first."
            )
            return
        try:
            opts = self._build_options(roi_text=self.vid_roi_edit.text())
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid ROI", str(exc))
            return

        start_frame = int(self.vid_start_spin.value())
        end_frame = int(self.vid_end_spin.value())
        step = int(self.vid_step_spin.value())
        dedup = self.vid_dedup_cb.isChecked()

        def _work(progress_cb, stop_event):
            return ocr_video(
                vid_path,
                start_frame=start_frame,
                end_frame=end_frame,
                step=step,
                deduplicate=dedup,
                options=opts,
                stop_event=stop_event,
                progress_callback=progress_cb,
            )

        def _done(result: OCRDocumentResult) -> None:
            self._last_video_result = result
            self._populate_video_result(result)
            self._set_busy(
                False,
                f"Video OCR complete: {len(result.pages)} frame(s), {result.total_lines} line(s)",
            )
            self.refresh()

        self._start_job("video", _work, _done, "Running video OCR…")

    def _populate_video_result(self, result: OCRDocumentResult) -> None:
        self.video_table.setRowCount(len(result.pages))
        for row_idx, page in enumerate(result.pages):
            frame_i = int(page.frame_index or 0)
            ts = f"{page.timestamp_s:.2f}" if page.timestamp_s is not None else "-"
            compact_text = " | ".join(line.text for line in page.lines)
            frame_item = QtWidgets.QTableWidgetItem(str(frame_i))
            frame_item.setData(QtCore.Qt.UserRole, frame_i)
            vals = (
                frame_item,
                QtWidgets.QTableWidgetItem(ts),
                QtWidgets.QTableWidgetItem(str(len(page.lines))),
                QtWidgets.QTableWidgetItem(f"{page.mean_confidence:.2f}"),
                QtWidgets.QTableWidgetItem(compact_text),
            )
            for col_idx, item in enumerate(vals):
                self.video_table.setItem(row_idx, col_idx, item)

    @QtCore.Slot(int, int)
    def _on_video_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.video_table.item(row, 0)
        if item is None:
            return
        frame_val = item.data(QtCore.Qt.UserRole)
        if frame_val is not None:
            self.jumpToFrameRequested.emit(int(frame_val))

    def _on_run_pdf_ocr(self) -> None:
        raw_path = self.pdf_path_edit.text().strip()
        if not raw_path:
            QtWidgets.QMessageBox.warning(
                self, "Missing Input", "Select a PDF file or image directory first."
            )
            return
        target = Path(raw_path).expanduser()
        is_pdf = target.suffix.lower() == ".pdf"
        if not self._ensure_ocr_runtime(needs_pdf=is_pdf):
            return
        opts = self._build_options()
        mode = self.pdf_mode_combo.currentData() or "auto"
        dpi = int(self.pdf_dpi_spin.value())
        start_page = int(self.pdf_start_spin.value())
        end_val = int(self.pdf_end_spin.value())
        end_page = end_val if end_val > 0 else None

        def _work(progress_cb, stop_event):
            if is_pdf:
                return ocr_pdf(
                    target,
                    start_page=start_page,
                    end_page=end_page,
                    dpi=dpi,
                    mode=mode,
                    options=opts,
                    stop_event=stop_event,
                    progress_callback=progress_cb,
                )
            return ocr_path(
                target,
                options=opts,
                stop_event=stop_event,
                progress_callback=progress_cb,
            )

        def _done(result: OCRDocumentResult) -> None:
            self._last_pdf_result = result
            self.pdf_output_edit.setPlainText(result.markdown or result.text)
            self._set_busy(
                False,
                f"Done ({result.backend}): {len(result.pages)} page(s), {result.total_lines} line(s)",
            )
            self.refresh()

        self._start_job("pdf", _work, _done, "Running PDF / batch OCR…")

    # ------------------------------------------------------------------ #
    # Export & clipboard helpers
    # ------------------------------------------------------------------ #

    def _copy_text(self, text: str) -> None:
        if not text:
            return
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
            self.progress_bar.setFormat("Copied to clipboard")

    def _export_result(
        self,
        result: Optional[OCRDocumentResult | OCRPageResult],
        fmt: str,
    ) -> None:
        if result is None:
            QtWidgets.QMessageBox.information(
                self, "No OCR Result", "Run OCR first before exporting."
            )
            return
        if (
            fmt == "labelme"
            and isinstance(result, OCRDocumentResult)
            and len(result.pages) > 1
        ):
            target = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Select Output Folder for LabelMe JSON Files"
            )
            if not target:
                return
            out_path = Path(target)
        else:
            ext_map = {
                "markdown": ("Markdown (*.md)", ".md"),
                "txt": ("Text (*.txt)", ".txt"),
                "json": ("JSON (*.json)", ".json"),
                "csv": ("CSV (*.csv)", ".csv"),
                "srt": ("SubRip Subtitles (*.srt)", ".srt"),
                "labelme": ("LabelMe JSON (*.json)", ".json"),
                "ndjson": ("Annolid AnnotationStore (*.ndjson)", "_annotations.ndjson"),
            }
            filt, ext = ext_map.get(fmt, ("All Files (*)", ".txt"))
            default_name = (
                f"ocr_result{ext}" if not ext.startswith("_") else f"video{ext}"
            )
            target, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, f"Export OCR ({fmt})", default_name, filt
            )
            if not target:
                return
            out_path = Path(target)

        written = export_ocr_result(
            result,
            out_path,
            fmt=fmt,
            label_mode=self.label_mode_combo.currentData() or "fixed",
            shape_type=self.shape_type_combo.currentData() or "polygon",
            min_confidence=float(self.frame_conf_spin.value()),
            replace_existing_ocr=self.replace_ocr_shapes_cb.isChecked(),
        )
        if written:
            self.progress_bar.setFormat(
                f"Exported {len(written)} file(s) -> {written[0].name}"
            )
        else:
            self.progress_bar.setFormat("Exported 0 files")


class OcrStudioDialog(QtWidgets.QDialog):
    """Non-modal dialog wrapper around :class:`OcrStudioWidget`."""

    def __init__(
        self,
        *,
        initial_tab: str = "frame",
        current_image_getter: Optional[Callable[[], Any]] = None,
        current_roi_getter: Optional[
            Callable[[], Optional[tuple[int, int, int, int]]]
        ] = None,
        current_video_getter: Optional[Callable[[], Optional[str]]] = None,
        current_pdf_getter: Optional[Callable[[], Optional[str]]] = None,
        frame_token_getter: Optional[Callable[[], Any]] = None,
        apply_shapes_callback: Optional[
            Callable[[Sequence[dict[str, Any]], bool], int]
        ] = None,
        parent: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Annolid — OCR Studio (OCRia-nano-1)")
        self.resize(960, 680)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.studio = OcrStudioWidget(
            current_image_getter=current_image_getter,
            current_roi_getter=current_roi_getter,
            current_video_getter=current_video_getter,
            current_pdf_getter=current_pdf_getter,
            frame_token_getter=frame_token_getter,
            apply_shapes_callback=apply_shapes_callback,
            parent=self,
        )
        self.studio.select_tab(initial_tab)
        layout.addWidget(self.studio)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802
        self.studio.shutdown_workers()
        super().closeEvent(event)


__all__ = ["OcrStudioDialog", "OcrStudioWidget"]
