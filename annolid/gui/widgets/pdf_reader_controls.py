from __future__ import annotations

from typing import Optional, Sequence

from qtpy import QtCore, QtWidgets

from annolid.services.speech_highlighting import parse_keywords

_READER_STYLESHEET = """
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
QPushButton#PdfReadPageButton {
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
    border-radius: 6px;
    font-weight: 600;
    padding: 6px 10px;
}
QPushButton#PdfReadPageButton:hover {
    background-color: #1d4ed8;
}
QPushButton#PdfReadPageButton[readingActive="true"] {
    background-color: #dc2626;
    border-color: #ef4444;
    color: #ffffff;
}
QPushButton#PdfReadPageButton[readingActive="true"]:hover {
    background-color: #b91c1c;
}
QPushButton#PdfReadPageButton:disabled {
    background-color: rgba(128, 128, 128, 0.28);
    border-color: rgba(128, 128, 128, 0.25);
    color: rgba(160, 160, 160, 0.85);
}
QProgressBar#PdfReaderProgressBar {
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 4px;
    background: rgba(128, 128, 128, 0.14);
    height: 7px;
}
QProgressBar#PdfReaderProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 3px;
}
QLabel#PdfNowReadingLabel {
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 6px;
    background: rgba(128, 128, 128, 0.08);
    padding: 6px 8px;
    font-size: 11.5px;
}
"""


class PdfReaderControlsWidget(QtWidgets.QWidget):
    """Compact, card-organized controls for PDF click-to-read TTS & highlighting."""

    reader_enabled_changed = QtCore.Signal(bool)
    pdfjs_mode_requested = QtCore.Signal(bool)
    read_page_requested = QtCore.Signal()
    pause_resume_requested = QtCore.Signal()
    stop_requested = QtCore.Signal()
    previous_requested = QtCore.Signal()
    next_requested = QtCore.Signal()
    skip_fillers_changed = QtCore.Signal(bool)
    keywords_changed = QtCore.Signal(list)
    keyword_highlighting_changed = QtCore.Signal(bool)
    auto_keywords_changed = QtCore.Signal(bool)
    ocr_assist_changed = QtCore.Signal(bool)
    ocr_current_page_requested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._available = False
        self._state = "idle"
        self._syncing = False
        self._build_ui()
        self.set_reader_available(False, reason="Open a PDF to start reading.")

    def _build_ui(self) -> None:
        self.setStyleSheet(_READER_STYLESHEET)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # ---- 1. Read Aloud Card ----
        playback_box = QtWidgets.QGroupBox("Read Aloud", self)
        pb_layout = QtWidgets.QVBoxLayout(playback_box)
        pb_layout.setContentsMargins(8, 10, 8, 8)
        pb_layout.setSpacing(6)

        # Status & sentence progress row
        header_row = QtWidgets.QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        self.status_label = QtWidgets.QLabel("Idle", playback_box)
        self.status_label.setStyleSheet("font-weight: 600;")
        self.progress_label = QtWidgets.QLabel("Sentence - / -", playback_box)
        self.progress_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.progress_label.setStyleSheet("opacity: 0.78; font-size: 11.5px;")
        header_row.addWidget(self.status_label, 1)
        header_row.addWidget(self.progress_label, 0)
        pb_layout.addLayout(header_row)

        self.progress_bar = QtWidgets.QProgressBar(playback_box)
        self.progress_bar.setObjectName("PdfReaderProgressBar")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setMaximumHeight(8)
        pb_layout.addWidget(self.progress_bar)

        style = self.style()
        self._icon_play = style.standardIcon(QtWidgets.QStyle.SP_MediaPlay)
        self._icon_stop = style.standardIcon(QtWidgets.QStyle.SP_MediaStop)
        self._icon_pause = style.standardIcon(QtWidgets.QStyle.SP_MediaPause)
        self._icon_prev = style.standardIcon(QtWidgets.QStyle.SP_MediaSkipBackward)
        self._icon_next = style.standardIcon(QtWidgets.QStyle.SP_MediaSkipForward)

        # Primary one-click Play / Stop button
        self.read_page_button = QtWidgets.QPushButton(
            self._icon_play, "Read Current Page", playback_box
        )
        self.read_page_button.setObjectName("PdfReadPageButton")
        self.read_page_button.setProperty("readingActive", False)
        self.read_page_button.setIconSize(QtCore.QSize(15, 15))
        self.read_page_button.setToolTip(
            "Start reading aloud from the current page (click again to stop)."
        )
        self.read_page_button.clicked.connect(self._on_read_stop_clicked)
        pb_layout.addWidget(self.read_page_button)

        # Transport controls row
        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)
        self.prev_button = QtWidgets.QPushButton(self._icon_prev, "Prev", playback_box)
        self.prev_button.setToolTip("Previous sentence")
        self.pause_button = QtWidgets.QPushButton(
            self._icon_pause, "Pause", playback_box
        )
        self.pause_button.setToolTip("Pause or resume reading")
        self.stop_button = QtWidgets.QPushButton(self._icon_stop, "Stop", playback_box)
        self.stop_button.setToolTip("Stop reading and clear highlights")
        self.next_button = QtWidgets.QPushButton(self._icon_next, "Next", playback_box)
        self.next_button.setToolTip("Next sentence")

        self.prev_button.clicked.connect(self.previous_requested.emit)
        self.pause_button.clicked.connect(self.pause_resume_requested.emit)
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.next_button.clicked.connect(self.next_requested.emit)

        for btn in (
            self.prev_button,
            self.pause_button,
            self.stop_button,
            self.next_button,
        ):
            btn.setIconSize(QtCore.QSize(13, 13))
            btn.setMinimumHeight(26)
            btn_row.addWidget(btn, 1)
        pb_layout.addLayout(btn_row)

        # Live spoken sentence preview
        self.current_sentence_label = QtWidgets.QLabel(
            "Double-click any sentence in the PDF or press Read to begin.",
            playback_box,
        )
        self.current_sentence_label.setObjectName("PdfNowReadingLabel")
        self.current_sentence_label.setWordWrap(True)
        self.current_sentence_label.setMaximumHeight(58)
        pb_layout.addWidget(self.current_sentence_label)

        # Reading behavior toggles
        self.enable_checkbox = QtWidgets.QCheckBox(
            "Click-to-read (double-click text)", playback_box
        )
        self.enable_checkbox.setChecked(True)
        self.enable_checkbox.stateChanged.connect(self._on_reader_toggled)
        pb_layout.addWidget(self.enable_checkbox)

        self.skip_fillers_checkbox = QtWidgets.QCheckBox(
            "Skip dot leaders (....) & filler symbols", playback_box
        )
        self.skip_fillers_checkbox.setChecked(True)
        self.skip_fillers_checkbox.setToolTip(
            "Automatically skip Table of Contents dots (.... / . . . .) and decorative dividers while keeping decimals and abbreviations."
        )
        self.skip_fillers_checkbox.stateChanged.connect(self._on_skip_fillers_toggled)
        pb_layout.addWidget(self.skip_fillers_checkbox)

        # Keep hidden compatibility checkbox so existing callers/tests inspecting
        # `pdfjs_checkbox` continue working without showing obsolete fallback UI.
        self.pdfjs_checkbox = QtWidgets.QCheckBox("Use PDF.js", playback_box)
        self.pdfjs_checkbox.setChecked(True)
        self.pdfjs_checkbox.stateChanged.connect(self._on_pdfjs_toggled)
        self.pdfjs_checkbox.setVisible(False)
        pb_layout.addWidget(self.pdfjs_checkbox)

        layout.addWidget(playback_box)

        # ---- 2. Highlights & Keywords Card ----
        kw_box = QtWidgets.QGroupBox("Highlights & Keywords", self)
        kw_layout = QtWidgets.QVBoxLayout(kw_box)
        kw_layout.setContentsMargins(8, 10, 8, 8)
        kw_layout.setSpacing(6)

        kw_toggle_row = QtWidgets.QHBoxLayout()
        kw_toggle_row.setContentsMargins(0, 0, 0, 0)
        kw_toggle_row.setSpacing(8)
        self.highlight_keywords_checkbox = QtWidgets.QCheckBox(
            "Highlight keywords", kw_box
        )
        self.highlight_keywords_checkbox.setChecked(True)
        self.highlight_keywords_checkbox.stateChanged.connect(
            self._on_keyword_highlighting_toggled
        )
        self.auto_keywords_checkbox = QtWidgets.QCheckBox("Auto key terms", kw_box)
        self.auto_keywords_checkbox.setChecked(False)
        self.auto_keywords_checkbox.setToolTip(
            "Automatically emphasize acronyms and salient technical terms in each spoken sentence."
        )
        self.auto_keywords_checkbox.stateChanged.connect(self._on_auto_keywords_toggled)
        kw_toggle_row.addWidget(self.highlight_keywords_checkbox)
        kw_toggle_row.addWidget(self.auto_keywords_checkbox)
        kw_toggle_row.addStretch(1)
        kw_layout.addLayout(kw_toggle_row)

        self.keywords_edit = QtWidgets.QLineEdit(kw_box)
        self.keywords_edit.setClearButtonEnabled(True)
        self.keywords_edit.setPlaceholderText("e.g. dopamine, freezing, Figure 2")
        self.keywords_edit.setToolTip(
            "Comma- or semicolon-separated terms pinned in teal across pages and spotlighted when spoken."
        )
        self.keywords_edit.textChanged.connect(self._on_keywords_text_changed)
        kw_layout.addWidget(self.keywords_edit)

        layout.addWidget(kw_box)

        # ---- 3. OCR & Multi-Column Layout Card ----
        ocr_box = QtWidgets.QGroupBox("OCR & Layout Analysis", self)
        ocr_layout = QtWidgets.QVBoxLayout(ocr_box)
        ocr_layout.setContentsMargins(8, 10, 8, 8)
        ocr_layout.setSpacing(6)

        self.ocr_assist_checkbox = QtWidgets.QCheckBox(
            "Background OCR & multi-column layout", ocr_box
        )
        self.ocr_assist_checkbox.setChecked(True)
        self.ocr_assist_checkbox.setToolTip(
            "Runs OCRia-nano-1 + LayoutNet automatically in the background to detect text blocks, multi-column reading order, and scanned pages."
        )
        self.ocr_assist_checkbox.stateChanged.connect(self._on_ocr_assist_toggled)
        ocr_layout.addWidget(self.ocr_assist_checkbox)

        self.ocr_page_button = QtWidgets.QPushButton("OCR Current Page", ocr_box)
        self.ocr_page_button.setToolTip(
            "Run OCRia-nano-1 on the visible page and align selectable text boxes for reading."
        )
        self.ocr_page_button.clicked.connect(self.ocr_current_page_requested.emit)
        ocr_layout.addWidget(self.ocr_page_button)

        self.ocr_status_label = QtWidgets.QLabel("", ocr_box)
        self.ocr_status_label.setWordWrap(True)
        self.ocr_status_label.setStyleSheet("opacity: 0.78; font-size: 11px;")
        self.ocr_status_label.setVisible(False)
        ocr_layout.addWidget(self.ocr_status_label)

        layout.addWidget(ocr_box)

        self.hint_label = QtWidgets.QLabel("", self)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet("opacity: 0.72; font-size: 11px;")
        layout.addWidget(self.hint_label)
        layout.addStretch(1)

    def _on_read_stop_clicked(self) -> None:
        if self._state in {"reading", "paused"}:
            self.stop_requested.emit()
        else:
            self.read_page_requested.emit()

    def _on_reader_toggled(self, _state: int) -> None:
        if self._syncing:
            return
        self.reader_enabled_changed.emit(self.enable_checkbox.isChecked())

    def _on_skip_fillers_toggled(self, _state: int) -> None:
        if self._syncing:
            return
        self.skip_fillers_changed.emit(self.skip_fillers_checkbox.isChecked())

    def _on_pdfjs_toggled(self, _state: int) -> None:
        if self._syncing:
            return
        self.pdfjs_mode_requested.emit(self.pdfjs_checkbox.isChecked())

    def _on_keyword_highlighting_toggled(self, _state: int) -> None:
        enabled = self.highlight_keywords_checkbox.isChecked()
        self._update_keyword_inputs_enabled()
        if self._syncing:
            return
        self.keyword_highlighting_changed.emit(enabled)

    def _on_auto_keywords_toggled(self, _state: int) -> None:
        if self._syncing:
            return
        self.auto_keywords_changed.emit(self.auto_keywords_checkbox.isChecked())

    def _on_keywords_text_changed(self, text: str) -> None:
        if self._syncing:
            return
        self.keywords_changed.emit(parse_keywords(text))

    def _on_ocr_assist_toggled(self, _state: int) -> None:
        if self._syncing:
            return
        self.ocr_assist_changed.emit(self.ocr_assist_checkbox.isChecked())

    def _update_keyword_inputs_enabled(self) -> None:
        kw_on = self.highlight_keywords_checkbox.isChecked()
        self.keywords_edit.setEnabled(kw_on)
        self.auto_keywords_checkbox.setEnabled(kw_on)

    def set_keywords(self, keywords: Sequence[str] | str) -> None:
        parsed = parse_keywords(keywords)
        formatted = ", ".join(parsed)
        self._syncing = True
        try:
            if self.keywords_edit.text() != formatted:
                self.keywords_edit.setText(formatted)
        finally:
            self._syncing = False

    def keywords(self) -> list[str]:
        return parse_keywords(self.keywords_edit.text())

    def set_keyword_highlighting_enabled(self, enabled: bool) -> None:
        self._syncing = True
        try:
            self.highlight_keywords_checkbox.setChecked(bool(enabled))
        finally:
            self._syncing = False
        self._update_keyword_inputs_enabled()

    def set_auto_keywords_enabled(self, enabled: bool) -> None:
        self._syncing = True
        try:
            self.auto_keywords_checkbox.setChecked(bool(enabled))
        finally:
            self._syncing = False

    def set_skip_fillers_enabled(self, enabled: bool) -> None:
        self._syncing = True
        try:
            self.skip_fillers_checkbox.setChecked(bool(enabled))
        finally:
            self._syncing = False

    def set_ocr_assist_enabled(self, enabled: bool) -> None:
        self._syncing = True
        try:
            self.ocr_assist_checkbox.setChecked(bool(enabled))
        finally:
            self._syncing = False

    def set_ocr_status(self, message: str) -> None:
        text = str(message or "").strip()
        self.ocr_status_label.setText(text)
        self.ocr_status_label.setVisible(bool(text))

    def set_current_sentence(self, text: str) -> None:
        cleaned = " ".join(str(text or "").split()).strip()
        if not cleaned:
            self.current_sentence_label.setText(
                "Double-click any sentence in the PDF or press Read to begin."
            )
            self.current_sentence_label.setToolTip("")
            return
        preview = cleaned if len(cleaned) <= 150 else (cleaned[:147].rstrip() + "…")
        self.current_sentence_label.setText(f"“{preview}”")
        self.current_sentence_label.setToolTip(cleaned)

    def set_pdfjs_checked(self, checked: bool) -> None:
        self._syncing = True
        try:
            self.pdfjs_checkbox.setChecked(bool(checked))
        finally:
            self._syncing = False

    def set_reader_enabled(self, enabled: bool) -> None:
        self._syncing = True
        try:
            self.enable_checkbox.setChecked(bool(enabled))
        finally:
            self._syncing = False

    def set_reader_available(self, available: bool, reason: str = "") -> None:
        self._available = bool(available)
        self.enable_checkbox.setEnabled(self._available)
        self.read_page_button.setEnabled(self._available)
        self.skip_fillers_checkbox.setEnabled(self._available)
        self.ocr_assist_checkbox.setEnabled(self._available)
        self.ocr_page_button.setEnabled(self._available)
        self.hint_label.setText(reason or "")
        self.hint_label.setVisible(bool(reason))
        self._update_button_states()

    def set_reader_state(self, state: str, current: int, total: int) -> None:
        normalized = (state or "idle").strip().lower()
        self._state = normalized
        active = normalized in {"reading", "paused"}
        if normalized == "reading":
            self.status_label.setText("● Reading")
            self.status_label.setStyleSheet("font-weight: 600; color: #2563eb;")
            self.pause_button.setIcon(self._icon_pause)
            self.pause_button.setText("Pause")
        elif normalized == "paused":
            self.status_label.setText("❚❚ Paused")
            self.status_label.setStyleSheet("font-weight: 600; color: #d97706;")
            self.pause_button.setIcon(self._icon_play)
            self.pause_button.setText("Resume")
        else:
            self.status_label.setText("Idle")
            self.status_label.setStyleSheet("font-weight: 600;")
            self.pause_button.setIcon(self._icon_pause)
            self.pause_button.setText("Pause")
            self.set_current_sentence("")
        if active:
            self.read_page_button.setIcon(self._icon_stop)
            self.read_page_button.setText("Stop Reading")
            self.read_page_button.setToolTip("Stop reading aloud")
        else:
            self.read_page_button.setIcon(self._icon_play)
            self.read_page_button.setText("Read Current Page")
            self.read_page_button.setToolTip(
                "Start reading aloud from the current page (click again to stop)."
            )
        self.read_page_button.setProperty("readingActive", active)
        btn_style = self.read_page_button.style()
        if btn_style is not None:
            btn_style.unpolish(self.read_page_button)
            btn_style.polish(self.read_page_button)
        if total > 0:
            shown = min(max(1, current + 1), total)
            self.progress_label.setText(f"Sentence {shown} / {total}")
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(shown)
        else:
            self.progress_label.setText("Sentence - / -")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        self._update_button_states()

    def _update_button_states(self) -> None:
        active = self._available and self._state in {"reading", "paused"}
        self.prev_button.setEnabled(active)
        self.pause_button.setEnabled(active)
        self.stop_button.setEnabled(active)
        self.next_button.setEnabled(active)


__all__ = ["PdfReaderControlsWidget"]
