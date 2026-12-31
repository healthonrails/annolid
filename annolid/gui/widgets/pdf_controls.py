from __future__ import annotations

from typing import Optional

from qtpy import QtCore, QtWidgets

_CONTROLS_STYLESHEET = """
QGroupBox {
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.28);
    border-radius: 8px;
    margin-top: 10px;
    padding: 10px 8px 8px 8px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
"""


class PdfControlsWidget(QtWidgets.QWidget):
    """User-friendly navigation, zoom, search, outline, and OCR controls for PDFs."""

    previous_requested = QtCore.Signal()
    next_requested = QtCore.Signal()
    page_requested = QtCore.Signal(int)
    rotation_requested = QtCore.Signal()
    reset_zoom_requested = QtCore.Signal()
    fit_width_requested = QtCore.Signal()
    zoom_changed = QtCore.Signal(float)
    find_requested = QtCore.Signal()
    outline_requested = QtCore.Signal()
    ocr_pages_requested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._syncing_page = False
        self._total_pages = 0
        self._current_page = 0
        self._controls_enabled = True
        self._build_ui()

    def _build_ui(self) -> None:
        self.setStyleSheet(_CONTROLS_STYLESHEET)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # ---- 1. Navigation & Document Card ----
        nav_box = QtWidgets.QGroupBox("Page & Navigation", self)
        nav_v = QtWidgets.QVBoxLayout(nav_box)
        nav_v.setContentsMargins(8, 10, 8, 8)
        nav_v.setSpacing(6)

        nav_row = QtWidgets.QHBoxLayout()
        nav_row.setContentsMargins(0, 0, 0, 0)
        nav_row.setSpacing(6)
        self.prev_button = QtWidgets.QToolButton(nav_box)
        self.prev_button.setText("◀")
        self.prev_button.setToolTip("Previous page")
        self.prev_button.setAutoRaise(False)
        self.prev_button.setMinimumSize(28, 26)
        self.prev_button.clicked.connect(self.previous_requested.emit)

        self.page_spinbox = QtWidgets.QSpinBox(nav_box)
        self.page_spinbox.setMinimum(1)
        self.page_spinbox.setMaximum(1)
        self.page_spinbox.setValue(1)
        self.page_spinbox.setAlignment(QtCore.Qt.AlignCenter)
        self.page_spinbox.setToolTip("Jump to page number")
        self.page_spinbox.editingFinished.connect(self._on_page_spin_committed)

        self.page_label = QtWidgets.QLabel("Page - / -", nav_box)
        self.page_label.setAlignment(QtCore.Qt.AlignCenter)
        self.page_label.setStyleSheet("opacity: 0.80;")

        self.next_button = QtWidgets.QToolButton(nav_box)
        self.next_button.setText("▶")
        self.next_button.setToolTip("Next page")
        self.next_button.setAutoRaise(False)
        self.next_button.setMinimumSize(28, 26)
        self.next_button.clicked.connect(self.next_requested.emit)

        nav_row.addWidget(self.prev_button)
        nav_row.addWidget(self.page_spinbox, 1)
        nav_row.addWidget(self.page_label, 1)
        nav_row.addWidget(self.next_button)
        nav_v.addLayout(nav_row)

        quick_row = QtWidgets.QHBoxLayout()
        quick_row.setContentsMargins(0, 0, 0, 0)
        quick_row.setSpacing(6)
        self.find_button = QtWidgets.QPushButton("🔍 Find Text", nav_box)
        self.find_button.setToolTip("Search inside this PDF (Ctrl/Cmd+F)")
        self.find_button.clicked.connect(self.find_requested.emit)
        self.outline_button = QtWidgets.QPushButton("📑 Contents", nav_box)
        self.outline_button.setToolTip("Toggle the Table of Contents panel")
        self.outline_button.clicked.connect(self.outline_requested.emit)
        quick_row.addWidget(self.find_button, 1)
        quick_row.addWidget(self.outline_button, 1)
        nav_v.addLayout(quick_row)

        layout.addWidget(nav_box)

        # ---- 2. View & Zoom Card ----
        zoom_box = QtWidgets.QGroupBox("View & Zoom", self)
        zoom_v = QtWidgets.QVBoxLayout(zoom_box)
        zoom_v.setContentsMargins(8, 10, 8, 8)
        zoom_v.setSpacing(6)

        zoom_row = QtWidgets.QHBoxLayout()
        zoom_row.setContentsMargins(0, 0, 0, 0)
        zoom_row.setSpacing(6)
        self.zoom_out_button = QtWidgets.QToolButton(zoom_box)
        self.zoom_out_button.setText("−")
        self.zoom_out_button.setToolTip("Zoom out")
        self.zoom_out_button.clicked.connect(lambda: self._step_zoom(-15))

        self.zoom_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal, zoom_box)
        self.zoom_slider.setRange(25, 300)
        self.zoom_slider.setValue(125)
        self.zoom_slider.setSingleStep(10)
        self.zoom_slider.setPageStep(25)
        self.zoom_slider.valueChanged.connect(self._on_slider_changed)

        self.zoom_value_label = QtWidgets.QLabel("125%", zoom_box)
        self.zoom_value_label.setMinimumWidth(42)
        self.zoom_value_label.setAlignment(
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        )

        self.zoom_in_button = QtWidgets.QToolButton(zoom_box)
        self.zoom_in_button.setText("+")
        self.zoom_in_button.setToolTip("Zoom in")
        self.zoom_in_button.clicked.connect(lambda: self._step_zoom(15))

        zoom_row.addWidget(self.zoom_out_button)
        zoom_row.addWidget(self.zoom_slider, 1)
        zoom_row.addWidget(self.zoom_in_button)
        zoom_row.addWidget(self.zoom_value_label)
        zoom_v.addLayout(zoom_row)

        actions_row = QtWidgets.QHBoxLayout()
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(6)
        self.fit_width_button = QtWidgets.QPushButton("Fit Width", zoom_box)
        self.fit_width_button.setToolTip("Fit PDF page to viewer width")
        self.fit_width_button.clicked.connect(self.fit_width_requested.emit)
        self.reset_zoom_button = QtWidgets.QPushButton("100%", zoom_box)
        self.reset_zoom_button.setToolTip("Reset zoom to 100%")
        self.reset_zoom_button.clicked.connect(self.reset_zoom_requested.emit)
        self.rotate_button = QtWidgets.QPushButton("⟳ Rotate", zoom_box)
        self.rotate_button.setToolTip("Rotate PDF pages 90° clockwise")
        self.rotate_button.clicked.connect(self.rotation_requested.emit)
        actions_row.addWidget(self.fit_width_button, 1)
        actions_row.addWidget(self.reset_zoom_button, 1)
        actions_row.addWidget(self.rotate_button, 1)
        zoom_v.addLayout(actions_row)

        layout.addWidget(zoom_box)

        # ---- 3. Annotation OCR Card ----
        annot_box = QtWidgets.QGroupBox("Canvas OCR", self)
        annot_v = QtWidgets.QVBoxLayout(annot_box)
        annot_v.setContentsMargins(8, 10, 8, 8)
        annot_v.setSpacing(6)

        self.ocr_pages_button = QtWidgets.QPushButton("OCR Pages (Annotate)", annot_box)
        self.ocr_pages_button.setToolTip(
            "Open this PDF on the main annotation canvas and run OCRia-nano-1 across all pages."
        )
        self.ocr_pages_button.clicked.connect(self.ocr_pages_requested.emit)
        annot_v.addWidget(self.ocr_pages_button)
        layout.addWidget(annot_box)

        self._disabled_hint = QtWidgets.QLabel("", self)
        self._disabled_hint.setWordWrap(True)
        self._disabled_hint.setStyleSheet("opacity: 0.72; font-size: 11px;")
        self._disabled_hint.setVisible(False)
        layout.addWidget(self._disabled_hint)
        layout.addStretch(1)

    def _step_zoom(self, delta: int) -> None:
        target = max(
            self.zoom_slider.minimum(),
            min(self.zoom_slider.maximum(), self.zoom_slider.value() + int(delta)),
        )
        self.zoom_slider.setValue(target)

    def _on_page_spin_committed(self) -> None:
        if self._syncing_page or self._total_pages <= 0:
            return
        self.page_requested.emit(int(self.page_spinbox.value()))

    def _on_slider_changed(self, value: int) -> None:
        self.zoom_value_label.setText(f"{value}%")
        self.zoom_changed.emit(float(value))

    def set_page_info(self, current: int, total: int) -> None:
        self._total_pages = max(0, int(total or 0))
        self._current_page = max(0, int(current or 0))
        self._syncing_page = True
        try:
            if self._total_pages <= 0:
                self.page_spinbox.setRange(1, 1)
                self.page_spinbox.setValue(1)
                self.page_label.setText("Page - / -")
                self.prev_button.setEnabled(False)
                self.next_button.setEnabled(False)
            else:
                shown = max(1, min(self._total_pages, self._current_page + 1))
                self.page_spinbox.setRange(1, self._total_pages)
                self.page_spinbox.setValue(shown)
                self.page_label.setText(f"of {self._total_pages}")
                self.prev_button.setEnabled(self._controls_enabled and shown > 1)
                self.next_button.setEnabled(
                    self._controls_enabled and shown < self._total_pages
                )
        finally:
            self._syncing_page = False

    def set_zoom_percent(self, percent: int) -> None:
        clamped = max(
            self.zoom_slider.minimum(),
            min(self.zoom_slider.maximum(), int(percent)),
        )
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(clamped)
        self.zoom_slider.blockSignals(False)
        self.zoom_value_label.setText(f"{clamped}%")

    def set_controls_enabled(self, enabled: bool, reason: str = "") -> None:
        self._controls_enabled = bool(enabled)
        for widget in (
            self.page_spinbox,
            self.find_button,
            self.outline_button,
            self.zoom_out_button,
            self.zoom_slider,
            self.zoom_in_button,
            self.fit_width_button,
            self.reset_zoom_button,
            self.rotate_button,
        ):
            widget.setEnabled(self._controls_enabled)
        if self._total_pages > 0:
            shown = max(1, min(self._total_pages, self._current_page + 1))
            self.prev_button.setEnabled(self._controls_enabled and shown > 1)
            self.next_button.setEnabled(
                self._controls_enabled and shown < self._total_pages
            )
        else:
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
        self._disabled_hint.setText(reason if not self._controls_enabled else "")
        self._disabled_hint.setVisible(bool(reason) and not self._controls_enabled)


__all__ = ["PdfControlsWidget"]
