from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

_POPOVER_STYLESHEET = """
QFrame#PdfSettingsPopover {
    border: 1px solid rgba(128, 128, 128, 0.36);
    border-radius: 10px;
}
QWidget#PdfPopoverHeader {
    border-bottom: 1px solid rgba(128, 128, 128, 0.24);
}
QToolButton[popoverTab="true"] {
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11.5px;
    font-weight: 500;
}
QToolButton[popoverTab="true"]:hover {
    background: rgba(128, 128, 128, 0.16);
}
QToolButton[popoverTab="true"][checked="true"],
QToolButton[popoverTab="true"]:checked {
    background: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}
QToolButton#PdfPopoverCloseBtn {
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px 7px;
    font-size: 12px;
}
QToolButton#PdfPopoverCloseBtn:hover {
    background: rgba(220, 38, 38, 0.18);
}
"""

_TAB_SPECS: tuple[tuple[str, str, str], ...] = (
    ("reader", "Reader", "Read aloud, highlights, keywords, and OCR"),
    ("voice", "Voice", "TTS engine, voice selection, speed, and voice cloning"),
    ("view", "View", "Page navigation, zoom, search, outline, and canvas OCR"),
    ("log", "Log", "Reading history, bookmarks, and jump points"),
    ("files", "Files", "Recent PDF files"),
)


class PdfRecentFilesPanel(QtWidgets.QWidget):
    """Compact recent PDF switcher hosted inside the floating settings popover."""

    pdf_selected = QtCore.Signal(str)
    open_pdf_requested = QtCore.Signal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        header = QtWidgets.QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        title = QtWidgets.QLabel("Recent PDFs", self)
        title.setStyleSheet("font-weight: 600;")
        self.open_button = QtWidgets.QPushButton("Open PDF…", self)
        self.open_button.setFixedHeight(24)
        self.open_button.clicked.connect(self.open_pdf_requested.emit)
        header.addWidget(title, 1)
        header.addWidget(self.open_button, 0)
        layout.addLayout(header)

        self.empty_label = QtWidgets.QLabel(
            "No recent PDFs yet. Click Open PDF… to open a document.",
            self,
        )
        self.empty_label.setWordWrap(True)
        self.empty_label.setAlignment(Qt.AlignCenter)
        self.empty_label.setStyleSheet(
            "opacity: 0.70; padding: 14px 10px; font-size: 11.5px;"
        )
        layout.addWidget(self.empty_label)

        self.list_widget = QtWidgets.QListWidget(self)
        self.list_widget.setAlternatingRowColors(True)
        self.list_widget.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.list_widget.itemActivated.connect(self._on_item_clicked)
        self.list_widget.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.list_widget, 1)
        self._refresh_empty_state()

    def _refresh_empty_state(self) -> None:
        has_items = self.list_widget.count() > 0
        self.empty_label.setVisible(not has_items)
        self.list_widget.setVisible(has_items)

    def set_files(self, paths: Sequence[str], *, current_path: str = "") -> None:
        self.list_widget.clear()
        current_norm = str(current_path or "").strip()
        selected_row = -1
        for raw_path in reversed(list(paths)):
            text = str(raw_path or "").strip()
            if not text:
                continue
            p = Path(text)
            item = QtWidgets.QListWidgetItem(p.name)
            item.setData(Qt.UserRole, text)
            item.setToolTip(text)
            self.list_widget.addItem(item)
            if current_norm and text == current_norm:
                selected_row = self.list_widget.count() - 1
        if selected_row >= 0:
            self.list_widget.setCurrentRow(selected_row)
        self._refresh_empty_state()

    def _on_item_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        if item is None:
            return
        path = str(item.data(Qt.UserRole) or "").strip()
        if path:
            self.pdf_selected.emit(path)


class PdfSettingsPopover(QtWidgets.QFrame):
    """Floating on-demand settings popover anchored below the PDF reader toolbar.

    Uses ``Qt.Tool | Qt.FramelessWindowHint`` so it floats reliably above
    embedded QtWebEngine views across platforms without taking permanent sidebar
    width, while allowing child combo boxes and file dialogs to work natively.
    """

    visibility_changed = QtCore.Signal(bool, str)

    def __init__(
        self,
        parent: Optional[QtWidgets.QWidget] = None,
        *,
        anchor_widget: Optional[QtWidgets.QWidget] = None,
    ) -> None:
        flags = Qt.Tool | Qt.FramelessWindowHint
        super().__init__(parent, flags)
        self.setObjectName("PdfSettingsPopover")
        self.setAttribute(Qt.WA_QuitOnClose, False)
        self.setAttribute(Qt.WA_ShowWithoutActivating, False)
        self.setFrameShape(QtWidgets.QFrame.StyledPanel)
        self.setStyleSheet(_POPOVER_STYLESHEET)

        self._anchor_widget = anchor_widget
        self._active_tab = "reader"
        self._tab_buttons: dict[str, QtWidgets.QToolButton] = {}
        self._tab_pages: dict[str, QtWidgets.QWidget] = {}
        self._tab_indices: dict[str, int] = {}

        self._build_ui()

        self._esc_shortcut = QtWidgets.QShortcut(
            QtGui.QKeySequence(Qt.Key_Escape), self
        )
        self._esc_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._esc_shortcut.activated.connect(self.close_popover)

        if parent is not None:
            parent.installEventFilter(self)

    def _build_ui(self) -> None:
        self.setMinimumWidth(340)
        self.setMaximumWidth(400)
        self.resize(366, 520)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QtWidgets.QWidget(self)
        header.setObjectName("PdfPopoverHeader")
        h_lay = QtWidgets.QHBoxLayout(header)
        h_lay.setContentsMargins(8, 7, 8, 7)
        h_lay.setSpacing(3)

        self._tab_group = QtWidgets.QButtonGroup(self)
        self._tab_group.setExclusive(True)
        for key, label, tip in _TAB_SPECS:
            btn = QtWidgets.QToolButton(header)
            btn.setText(label)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setAutoRaise(True)
            btn.setProperty("popoverTab", True)
            btn.clicked.connect(lambda _checked=False, k=key: self.select_tab(k))
            self._tab_group.addButton(btn)
            self._tab_buttons[key] = btn
            h_lay.addWidget(btn)

        h_lay.addStretch(1)
        self.close_button = QtWidgets.QToolButton(header)
        self.close_button.setObjectName("PdfPopoverCloseBtn")
        self.close_button.setText("✕")
        self.close_button.setToolTip("Close settings (Esc)")
        self.close_button.setAutoRaise(True)
        self.close_button.clicked.connect(self.close_popover)
        h_lay.addWidget(self.close_button)
        root.addWidget(header, 0)

        self._stack = QtWidgets.QStackedWidget(self)
        root.addWidget(self._stack, 1)

    @staticmethod
    def _wrap_scroll(
        parent: QtWidgets.QWidget, inner: QtWidgets.QWidget
    ) -> QtWidgets.QScrollArea:
        scroll = QtWidgets.QScrollArea(parent)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setWidget(inner)
        return scroll

    def set_anchor_widget(self, anchor_widget: Optional[QtWidgets.QWidget]) -> None:
        self._anchor_widget = anchor_widget
        if self.isVisible():
            self.reposition()

    def set_tab_widget(
        self, key: str, widget: QtWidgets.QWidget, *, scrollable: bool = True
    ) -> None:
        tab_key = str(key or "").strip().lower()
        if tab_key not in self._tab_buttons:
            return
        page = self._wrap_scroll(self._stack, widget) if scrollable else widget
        old_idx = self._tab_indices.get(tab_key)
        if old_idx is not None and 0 <= old_idx < self._stack.count():
            old_page = self._stack.widget(old_idx)
            self._stack.removeWidget(old_page)
            self._stack.insertWidget(old_idx, page)
            self._tab_pages[tab_key] = page
        else:
            idx = self._stack.addWidget(page)
            self._tab_indices[tab_key] = idx
            self._tab_pages[tab_key] = page
        if tab_key == self._active_tab:
            self.select_tab(tab_key)

    def active_tab(self) -> str:
        return self._active_tab

    def select_tab(self, key: str) -> None:
        tab_key = str(key or "reader").strip().lower()
        if tab_key not in self._tab_buttons:
            tab_key = "reader"
        self._active_tab = tab_key
        btn = self._tab_buttons.get(tab_key)
        if btn is not None:
            btn.setChecked(True)
        idx = self._tab_indices.get(tab_key)
        if idx is not None and 0 <= idx < self._stack.count():
            self._stack.setCurrentIndex(idx)
        if self.isVisible():
            self.visibility_changed.emit(True, self._active_tab)

    def open_tab(self, key: str = "reader") -> None:
        self.select_tab(key)
        self.reposition()
        self.show()
        self.raise_()
        self.visibility_changed.emit(True, self._active_tab)

    def toggle_tab(self, key: str = "reader") -> bool:
        tab_key = str(key or "reader").strip().lower()
        if tab_key not in self._tab_buttons:
            tab_key = "reader"
        if self.isVisible() and self._active_tab == tab_key:
            self.close_popover()
            return False
        self.open_tab(tab_key)
        return True

    def close_popover(self) -> None:
        was_visible = self.isVisible()
        self.hide()
        if was_visible:
            self.visibility_changed.emit(False, "")

    def dispose(self) -> None:
        """Detach from parent event filter and close the floating window cleanly."""
        self.close_popover()
        parent = self.parentWidget()
        if parent is not None:
            try:
                parent.removeEventFilter(self)
            except RuntimeError:
                pass
        self._anchor_widget = None
        try:
            self.close()
        except RuntimeError:
            pass

    def reposition(self) -> None:
        anchor = self._anchor_widget or self.parentWidget()
        if anchor is None:
            return
        try:
            anchor_w = max(360, int(anchor.width()))
            anchor_h = max(320, int(anchor.height()))
            top_left = anchor.mapToGlobal(QtCore.QPoint(0, 0))
        except RuntimeError:
            return
        toolbar_clearance = 56
        margin_right = 14
        margin_bottom = 16
        pop_w = min(372, max(340, anchor_w - 28))
        pop_h = min(600, max(300, anchor_h - toolbar_clearance - margin_bottom))
        self.resize(pop_w, pop_h)

        x = top_left.x() + anchor_w - pop_w - margin_right
        y = top_left.y() + toolbar_clearance

        screen = QtWidgets.QApplication.screenAt(top_left)
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 8, min(x, avail.right() - pop_w - 8))
            y = max(avail.top() + 8, min(y, avail.bottom() - pop_h - 8))
        self.move(int(x), int(y))

    def eventFilter(  # noqa: N802 - Qt override
        self, watched: QtCore.QObject, event: QtCore.QEvent
    ) -> bool:
        if watched is self.parentWidget():
            etype = event.type()
            if etype in (QtCore.QEvent.Move, QtCore.QEvent.Resize):
                if self.isVisible():
                    self.reposition()
            elif etype in (QtCore.QEvent.Hide, QtCore.QEvent.Close):
                if self.isVisible():
                    self.close_popover()
        return super().eventFilter(watched, event)


__all__ = ["PdfRecentFilesPanel", "PdfSettingsPopover"]
