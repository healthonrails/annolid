from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from qtpy import QtCore, QtGui, QtWidgets
from annolid.gui.qt_compat import palette_color_role

_BUBBLE_THINK_BLOCK_RE = re.compile(
    r"<(think|thinking|thought)>([\s\S]*?)</\1>",
    re.IGNORECASE,
)
_BUBBLE_UNCLOSED_THINK_RE = re.compile(
    r"<(think|thinking|thought)>([\s\S]*)$",
    re.IGNORECASE,
)


def _split_embedded_thinking(text: str) -> Tuple[str, str]:
    """Extract embedded `<think>`/`<thinking>`/`<thought>` blocks from raw text."""
    raw = str(text or "")
    if not raw or "<" not in raw:
        return "", raw
    thoughts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        body = str(match.group(2) or "").strip()
        if body:
            thoughts.append(body)
        return ""

    cleaned = _BUBBLE_THINK_BLOCK_RE.sub(_collect, raw)
    unclosed = _BUBBLE_UNCLOSED_THINK_RE.search(cleaned)
    if unclosed is not None:
        tail = str(unclosed.group(2) or "").strip()
        if tail:
            thoughts.append(tail)
        cleaned = cleaned[: unclosed.start()]
    return "\n\n".join(thoughts).strip(), re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _emoji_supported(text: str) -> bool:
    candidate = str(text or "")
    if not candidate:
        return False
    font = QtWidgets.QApplication.font()
    metrics = QtGui.QFontMetrics(font)
    for ch in candidate:
        codepoint = ord(ch)
        if codepoint < 128:
            continue
        if not metrics.inFontUcs4(codepoint):
            return False
    return True


def _symbol_text(preferred: str, fallback: str) -> str:
    # Ubuntu/Linux font stacks can report emoji coverage but still render
    # placeholder glyphs in Qt widgets. Prefer stable ASCII labels there.
    if sys.platform.startswith("linux"):
        return str(fallback)
    return str(preferred) if _emoji_supported(preferred) else str(fallback)


_BUBBLE_POSTER_SIBLING_SUFFIXES = (
    "_poster.png",
    "_poster.jpg",
    "_thumb.png",
    "_thumb.jpg",
    ".poster.png",
)


class _VideoPosterSignals(QtCore.QObject):
    ready = QtCore.Signal(bytes)
    finished = QtCore.Signal()


class _VideoPosterRunnable(QtCore.QRunnable):
    """Extract a single video poster PNG off the GUI thread via ffmpeg."""

    def __init__(self, video_path: str, signals: _VideoPosterSignals) -> None:
        super().__init__()
        self._video_path = str(video_path or "")
        self._signals = signals

    def run(self) -> None:
        png_bytes = b""
        try:
            png_bytes = _ChatBubble._extract_video_poster_png_with_ffmpeg(
                self._video_path
            )
        finally:
            try:
                if png_bytes:
                    self._signals.ready.emit(png_bytes)
            except RuntimeError:
                pass
            try:
                self._signals.finished.emit()
            except RuntimeError:
                pass


class _ChatBubble(QtWidgets.QFrame):
    """Single chat bubble row with timestamp, collapsible thinking, and theme-aware styles."""

    thinkingToggled = QtCore.Signal()
    mediaLoadRequested = QtCore.Signal(str, str)
    mediaOpenExternalRequested = QtCore.Signal(str)

    def __init__(
        self,
        sender: str,
        text: str,
        *,
        is_user: bool,
        on_speak=None,
        on_copy=None,
        on_regenerate=None,
        on_stop=None,
        on_delete=None,
        on_open_link=None,
        on_open_link_in_browser=None,
        allow_regenerate: bool = False,
        allow_stop: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._sender = sender
        self._is_user = is_user
        self._ts = datetime.now().strftime("%H:%M")
        self._on_speak = on_speak
        self._on_copy = on_copy
        self._on_regenerate = on_regenerate
        self._on_stop = on_stop
        self._on_delete = on_delete
        self._on_open_link = on_open_link
        self._on_open_link_in_browser = on_open_link_in_browser
        self._allow_regenerate = bool(allow_regenerate)
        self._allow_stop = bool(allow_stop)
        self._raw_text = str(text or "")
        self._syncing_message_height = False
        self._syncing_thinking_height = False
        self._thinking_text = ""
        self._thinking_finished = False
        self._thinking_user_collapsed = False
        self._thinking_user_expanded = False
        self._thinking_is_placeholder = False
        self._thinking_streaming_active = False
        self._thinking_started_at: Optional[float] = None
        self._thinking_elapsed_s: Optional[float] = None
        self._media_items: List[Dict[str, str]] = []
        self._poster_signal_refs: List[_VideoPosterSignals] = []
        self._is_dark_theme = self._detect_dark_theme()

        self.setObjectName("chatBubble")
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.setAutoFillBackground(True)
        self.setProperty("role", "user" if is_user else "assistant")

        self.main_layout = QtWidgets.QVBoxLayout(self)
        self.main_layout.setContentsMargins(12, 10, 12, 10)
        self.main_layout.setSpacing(4)

        if not self._is_user:
            self.sender_label = QtWidgets.QLabel(sender, self)
            self.sender_label.setObjectName("sender")
            self.main_layout.addWidget(self.sender_label)

        self.message_view = QtWidgets.QTextBrowser(self)
        self.message_view.setObjectName("messageView")
        self.message_view.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.message_view.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.message_view.setAutoFillBackground(False)
        self.message_view.setOpenExternalLinks(False)
        self.message_view.setOpenLinks(False)
        self.message_view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.message_view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.message_view.setSizeAdjustPolicy(
            QtWidgets.QAbstractScrollArea.AdjustToContents
        )
        self.message_view.setTextInteractionFlags(
            QtCore.Qt.TextSelectableByMouse | QtCore.Qt.LinksAccessibleByMouse
        )
        self.message_view.anchorClicked.connect(self._handle_anchor_clicked)
        self.message_view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.message_view.customContextMenuRequested.connect(
            self._show_message_context_menu
        )

        self.message_doc = QtGui.QTextDocument(self.message_view)
        self.message_doc.setDocumentMargin(0)
        text_option = self.message_doc.defaultTextOption()
        text_option.setWrapMode(QtGui.QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.message_doc.setDefaultTextOption(text_option)
        self._apply_message_doc_styles(is_dark=self._is_dark_theme)
        self.message_view.setDocument(self.message_doc)

        viewport = self.message_view.viewport()
        viewport.setAutoFillBackground(False)
        viewport.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        viewport.setStyleSheet("background: transparent;")

        doc_layout = self.message_doc.documentLayout()
        if doc_layout is not None:
            doc_layout.documentSizeChanged.connect(self._sync_message_height)

        self.main_layout.addWidget(self.message_view)

        self.thinking_toggle_button: Optional[QtWidgets.QToolButton] = None
        self.thinking_view: Optional[QtWidgets.QTextBrowser] = None
        self.thinking_doc: Optional[QtGui.QTextDocument] = None
        if not self._is_user:
            thinking_insert_idx = 1 if hasattr(self, "sender_label") else 0
            self.thinking_toggle_button = QtWidgets.QToolButton(self)
            self.thinking_toggle_button.setObjectName("thinkingToggleButton")
            self.thinking_toggle_button.setCursor(QtCore.Qt.PointingHandCursor)
            self.thinking_toggle_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
            self.thinking_toggle_button.clicked.connect(self.toggle_thinking_content)
            self.thinking_toggle_button.hide()
            self.main_layout.insertWidget(
                thinking_insert_idx, self.thinking_toggle_button
            )

            self.thinking_view = QtWidgets.QTextBrowser(self)
            self.thinking_view.setObjectName("thinkingView")
            self.thinking_view.setFrameShape(QtWidgets.QFrame.NoFrame)
            self.thinking_view.setOpenExternalLinks(False)
            self.thinking_view.setOpenLinks(False)
            self.thinking_view.setHorizontalScrollBarPolicy(
                QtCore.Qt.ScrollBarAlwaysOff
            )
            self.thinking_view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
            self.thinking_view.setSizeAdjustPolicy(
                QtWidgets.QAbstractScrollArea.AdjustToContents
            )
            self.thinking_view.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            self.thinking_doc = QtGui.QTextDocument(self.thinking_view)
            self.thinking_doc.setDocumentMargin(0)
            thinking_option = self.thinking_doc.defaultTextOption()
            thinking_option.setWrapMode(QtGui.QTextOption.WrapAtWordBoundaryOrAnywhere)
            self.thinking_doc.setDefaultTextOption(thinking_option)
            self._apply_thinking_doc_styles(is_dark=self._is_dark_theme)
            self.thinking_view.setDocument(self.thinking_doc)
            thinking_layout = self.thinking_doc.documentLayout()
            if thinking_layout is not None:
                thinking_layout.documentSizeChanged.connect(self._sync_thinking_height)
            self.thinking_view.hide()
            self.main_layout.insertWidget(thinking_insert_idx + 1, self.thinking_view)

        self.set_text(self._raw_text)

        self.media_container = QtWidgets.QWidget(self)
        self.media_container.setObjectName("bubbleMediaContainer")
        self.media_layout = QtWidgets.QVBoxLayout(self.media_container)
        self.media_layout.setContentsMargins(0, 4, 0, 2)
        self.media_layout.setSpacing(6)
        self.media_container.hide()
        self.main_layout.addWidget(self.media_container)

        self.footer_layout = QtWidgets.QHBoxLayout()
        self.footer_layout.setContentsMargins(0, 4, 0, 0)
        self.footer_layout.setSpacing(8)

        self.actions_layout = QtWidgets.QHBoxLayout()
        self.actions_layout.setSpacing(4)

        self.speak_button = self._create_action_button(
            _symbol_text("🔊", "S"), "Read aloud"
        )
        self.copy_button = self._create_action_button(
            _symbol_text("📋", "C"), "Copy text"
        )
        self._copy_button_default_text = self.copy_button.text()
        self._copy_reset_timer = QtCore.QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.timeout.connect(self._restore_copy_button)
        self.regenerate_button = self._create_action_button(
            _symbol_text("🔄", "R"), "Regenerate"
        )
        self.stop_button = self._create_action_button(
            _symbol_text("⏹", "X"), "Stop running"
        )
        self.delete_button = self._create_action_button(
            _symbol_text("🗑", "D"), "Delete message"
        )
        self.regenerate_button.setVisible(
            (not self._is_user) and self._allow_regenerate
        )
        self.stop_button.setVisible((not self._is_user) and self._allow_stop)

        self.speak_button.clicked.connect(self._speak)
        self.copy_button.clicked.connect(self._copy_text)
        self.regenerate_button.clicked.connect(self._regenerate)
        self.stop_button.clicked.connect(self._stop)
        self.delete_button.clicked.connect(self._delete)

        self.actions_layout.addWidget(self.speak_button)
        self.actions_layout.addWidget(self.copy_button)
        self.actions_layout.addWidget(self.regenerate_button)
        self.actions_layout.addWidget(self.stop_button)
        self.actions_layout.addWidget(self.delete_button)
        self.actions_layout.addStretch(1)

        self.footer_layout.addLayout(self.actions_layout)

        self.meta_label = QtWidgets.QLabel(self._ts, self)
        self.meta_label.setObjectName("meta")
        self.meta_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        self.footer_layout.addWidget(self.meta_label)

        self.main_layout.addLayout(self.footer_layout)
        self.apply_theme(is_dark=self._is_dark_theme)

    def _detect_dark_theme(self) -> bool:
        try:
            palette = self.palette()
            return bool(palette.color(palette_color_role("Window")).lightness() < 128)
        except Exception:
            return True

    def _create_action_button(self, text_icon: str, tooltip: str):
        btn = QtWidgets.QPushButton(text_icon, self)
        btn.setObjectName("bubbleActionButton")
        btn.setToolTip(tooltip)
        btn.setCursor(QtCore.Qt.PointingHandCursor)
        btn.setFixedSize(28, 28)
        return btn

    def _apply_action_button_styles(self, *, is_dark: bool) -> None:
        if is_dark:
            fg = "#8f96a3"
            hover_bg = "rgba(255, 255, 255, 0.1)"
            hover_fg = "#E0E0E0"
            pressed_bg = "rgba(255, 255, 255, 0.2)"
        else:
            fg = "#5f6368"
            hover_bg = "rgba(0, 0, 0, 0.08)"
            hover_fg = "#202124"
            pressed_bg = "rgba(0, 0, 0, 0.14)"
        qss = f"""
            QPushButton#bubbleActionButton {{
                background: transparent;
                border: none;
                color: {fg};
                font-size: 14px;
                padding: 4px;
                border-radius: 4px;
            }}
            QPushButton#bubbleActionButton:hover {{
                background: {hover_bg};
                color: {hover_fg};
            }}
            QPushButton#bubbleActionButton:pressed {{
                background: {pressed_bg};
            }}
        """
        for btn in (
            self.speak_button,
            self.copy_button,
            self.regenerate_button,
            self.stop_button,
            self.delete_button,
        ):
            btn.setStyleSheet(qss)

    def _apply_thinking_doc_styles(self, *, is_dark: bool) -> None:
        if self.thinking_doc is None:
            return
        if is_dark:
            thinking_fg = "#AEB6C2"
            code_bg = "rgba(255, 255, 255, 0.08)"
            code_fg = "#D6DCE5"
            border_fg = "rgba(255, 255, 255, 0.16)"
        else:
            thinking_fg = "#525860"
            code_bg = "rgba(0, 0, 0, 0.06)"
            code_fg = "#2c3138"
            border_fg = "rgba(0, 0, 0, 0.15)"
        self.thinking_doc.setDefaultStyleSheet(
            f"""
            body, p, li, ul, ol, blockquote {{
                color: {thinking_fg};
                font-size: 12px;
                line-height: 1.4;
            }}
            p {{ margin: 0 0 6px 0; }}
            p:last-child {{ margin-bottom: 0; }}
            ul, ol {{ margin: 2px 0 6px 16px; }}
            blockquote {{
                margin: 4px 0;
                padding-left: 8px;
                border-left: 2px solid {border_fg};
            }}
            pre {{
                font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, Courier, monospace;
                font-size: 11px;
                background: {code_bg};
                color: {code_fg};
                border: 1px solid {border_fg};
                border-radius: 4px;
                padding: 6px 8px;
                margin: 4px 0;
            }}
            code {{
                font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, Courier, monospace;
                font-size: 11px;
                background: {code_bg};
                color: {code_fg};
                padding: 1px 3px;
                border-radius: 3px;
            }}
            """
        )

    def apply_theme(self, *, is_dark: bool) -> None:
        self._is_dark_theme = bool(is_dark)
        self._apply_message_doc_styles(is_dark=self._is_dark_theme)
        self._apply_thinking_doc_styles(is_dark=self._is_dark_theme)
        self._apply_action_button_styles(is_dark=self._is_dark_theme)
        # Re-render so QTextDocument reapplies the updated default stylesheet.
        self._render_markdown(self._raw_text)
        if self._thinking_text and self.thinking_doc is not None:
            if hasattr(self.thinking_doc, "setMarkdown"):
                self.thinking_doc.setMarkdown(self._thinking_text)
            else:
                self.thinking_doc.setPlainText(self._thinking_text)
            self._sync_thinking_height()

    def _apply_message_doc_styles(self, *, is_dark: Optional[bool] = None) -> None:
        dark = self._is_dark_theme if is_dark is None else bool(is_dark)
        base_css = """
            body, p, li, ul, ol, blockquote {
                font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                font-size: 13px;
                line-height: 1.4;
            }
            p { margin: 0 0 8px 0; }
            p:last-child { margin-bottom: 0; }
            a { text-decoration: none; font-weight: 500; }
            pre {
                font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, Courier, monospace;
                font-size: 12px;
                border-radius: 6px;
                padding: 10px;
                margin: 8px 0;
            }
            code {
                font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, Courier, monospace;
                font-size: 12px;
                padding: 2px 4px;
                border-radius: 4px;
            }
        """

        if dark:
            if self._is_user:
                theme_css = """
                body, p, li, ul, ol, blockquote { color: #FFFFFF; }
                a { color: #d0e8ff; }
                pre { background: rgba(0,0,0,0.2); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.2); }
                code { background: rgba(0,0,0,0.2); color: #FFFFFF; }
                """
            else:
                theme_css = """
                body, p, li, ul, ol, blockquote { color: #E0E0E0; }
                a { color: #64B5F6; }
                pre { background: #2b2d31; color: #E0E0E0; border: 1px solid #3f4148; }
                code { background: #2f3136; color: #E0E0E0; }
                """
        else:
            if self._is_user:
                theme_css = """
                body, p, li, ul, ol, blockquote { color: #172b4d; }
                a { color: #1a73e8; }
                pre { background: rgba(26, 115, 232, 0.08); color: #172b4d; border: 1px solid #c6dafc; }
                code { background: rgba(26, 115, 232, 0.1); color: #172b4d; }
                """
            else:
                theme_css = """
                body, p, li, ul, ol, blockquote { color: #202124; }
                a { color: #1a73e8; }
                pre { background: #e8eaed; color: #202124; border: 1px solid #dadce0; }
                code { background: #e8eaed; color: #202124; }
                """

        self.message_doc.setDefaultStyleSheet(base_css + theme_css)

    def append_text(self, chunk: str) -> None:
        self._raw_text += str(chunk or "")
        self._render_markdown(self._raw_text)

    def set_text(self, text: str) -> None:
        raw = str(text or "")
        if not self._is_user and "<" in raw:
            embedded_thinking, clean_answer = _split_embedded_thinking(raw)
            if embedded_thinking:
                if not self._thinking_text or self._thinking_is_placeholder:
                    self.set_thinking_text(embedded_thinking, in_progress=False)
                    self.finish_thinking(collapse=True)
                raw = clean_answer
        self._raw_text = raw
        self._render_markdown(self._raw_text)

    def text(self) -> str:
        return str(self.message_doc.toPlainText() or "").strip()

    def raw_text(self) -> str:
        return str(self._raw_text or "").strip()

    def _render_markdown(self, text: str) -> None:
        content = str(text or "")
        if hasattr(self.message_doc, "setMarkdown"):
            self.message_doc.setMarkdown(content)
        else:
            self.message_doc.setPlainText(content)
        self._sync_message_height()

    def _sync_message_height(self, _doc_size: Optional[QtCore.QSizeF] = None) -> None:
        if self._syncing_message_height:
            return
        self._syncing_message_height = True
        try:
            vp_width = self.message_view.viewport().width()
            if vp_width > 0:
                self.message_doc.setTextWidth(float(vp_width))

            doc_height = int(self.message_doc.size().height())
            target_height = doc_height + 25

            parent_window = self.window()
            max_limit = 600
            if parent_window:
                max_limit = int(max(parent_window.height() * 0.6, 200))

            if target_height > max_limit:
                self.message_view.setFixedHeight(max_limit)
                self.message_view.setVerticalScrollBarPolicy(
                    QtCore.Qt.ScrollBarAsNeeded
                )
            else:
                self.message_view.setFixedHeight(target_height)
                self.message_view.setVerticalScrollBarPolicy(
                    QtCore.Qt.ScrollBarAlwaysOff
                )
        finally:
            self._syncing_message_height = False

    def _sync_thinking_height(self, _doc_size: Optional[QtCore.QSizeF] = None) -> None:
        if self._syncing_thinking_height:
            return
        if self.thinking_view is None or self.thinking_doc is None:
            return
        if not self.thinking_view.isVisible():
            return
        self._syncing_thinking_height = True
        try:
            vp_width = self.thinking_view.viewport().width()
            if vp_width <= 0:
                vp_width = self.message_view.viewport().width()
            if vp_width <= 0:
                vp_width = max(120, self.width() - 32)
            if vp_width > 0:
                self.thinking_doc.setTextWidth(float(vp_width))
            doc_height = int(self.thinking_doc.size().height())
            target_height = max(28, doc_height + 12)
            parent_window = self.window()
            max_limit = 240
            if parent_window:
                max_limit = int(max(parent_window.height() * 0.35, 120))
            if target_height > max_limit:
                self.thinking_view.setFixedHeight(max_limit)
                self.thinking_view.setVerticalScrollBarPolicy(
                    QtCore.Qt.ScrollBarAsNeeded
                )
            else:
                self.thinking_view.setFixedHeight(target_height)
                self.thinking_view.setVerticalScrollBarPolicy(
                    QtCore.Qt.ScrollBarAlwaysOff
                )
        finally:
            self._syncing_thinking_height = False

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._sync_message_height()
        self._sync_thinking_height()

    def set_message_width(self, width: int) -> None:
        if self.message_doc:
            self.message_doc.setTextWidth(float(width))

    def apply_layout_width(self, text_width: int, bubble_max_width: int) -> None:
        del bubble_max_width
        if self.message_doc:
            self.message_doc.setTextWidth(float(text_width))
        if self.thinking_doc:
            self.thinking_doc.setTextWidth(float(text_width))
        self._sync_message_height()
        self._sync_thinking_height()

    def set_thinking_placeholder(self, text: str = "Thinking.") -> None:
        """Show a transient loading indicator that auto-hides if no real thinking arrives."""
        self.set_thinking_text(text, in_progress=True, is_placeholder=True)

    def set_thinking_text(
        self,
        text: str,
        *,
        in_progress: bool = True,
        is_placeholder: bool = False,
    ) -> None:
        if self._is_user:
            return
        value = str(text or "").strip()
        if is_placeholder and self._thinking_text and not self._thinking_is_placeholder:
            return
        unchanged = (
            value == self._thinking_text
            and bool(is_placeholder) == self._thinking_is_placeholder
            and (not in_progress or not self._thinking_finished)
        )
        self._thinking_text = value
        self._thinking_is_placeholder = bool(is_placeholder)
        if in_progress:
            self._thinking_finished = False
            if self._thinking_started_at is None and value:
                self._thinking_started_at = time.monotonic()
            self._thinking_elapsed_s = None
        if self.thinking_toggle_button is None or self.thinking_view is None:
            return
        if not value:
            self.thinking_toggle_button.hide()
            self.thinking_view.hide()
            return
        bar = self.thinking_view.verticalScrollBar()
        was_near_bottom = bar is None or int(bar.maximum() - bar.value()) <= 24
        if not unchanged and self.thinking_doc is not None:
            if hasattr(self.thinking_doc, "setMarkdown"):
                self.thinking_doc.setMarkdown(value)
            else:
                self.thinking_doc.setPlainText(value)
        self.thinking_toggle_button.show()
        self._set_thinking_streaming_style(bool(in_progress and not is_placeholder))
        if not self._thinking_user_collapsed:
            self.thinking_view.show()
        self._sync_thinking_height()
        if (
            in_progress
            and was_near_bottom
            and bar is not None
            and self.thinking_view.isVisible()
        ):
            bar.setValue(bar.maximum())
        self._refresh_thinking_toggle_text()

    def _set_thinking_streaming_style(self, active: bool) -> None:
        state = bool(active)
        if state == self._thinking_streaming_active:
            return
        self._thinking_streaming_active = state
        prop_val = "true" if state else "false"
        for widget in (self.thinking_toggle_button, self.thinking_view):
            if widget is None:
                continue
            widget.setProperty("streaming", prop_val)
            style = widget.style()
            if style is not None:
                style.unpolish(widget)
                style.polish(widget)

    def finish_thinking(self, collapse: bool = True) -> None:
        if self._is_user:
            return
        if self._thinking_started_at is not None and self._thinking_elapsed_s is None:
            self._thinking_elapsed_s = max(
                0.0, time.monotonic() - self._thinking_started_at
            )
        self._thinking_finished = True
        self._set_thinking_streaming_style(False)
        if self.thinking_toggle_button is None or self.thinking_view is None:
            return
        if not self._thinking_text or self._thinking_is_placeholder:
            self._thinking_text = ""
            self._thinking_is_placeholder = False
            self.thinking_toggle_button.hide()
            self.thinking_view.hide()
            self.thinkingToggled.emit()
            return
        if collapse and not self._thinking_user_expanded:
            self.thinking_view.hide()
        elif not collapse and not self._thinking_user_collapsed:
            self.thinking_view.show()
            self._sync_thinking_height()
        self._refresh_thinking_toggle_text()
        self.thinkingToggled.emit()

    def toggle_thinking_content(self) -> None:
        if self.thinking_view is None or self.thinking_toggle_button is None:
            return
        if not self._thinking_text:
            return
        next_visible = not self.thinking_view.isVisible()
        self._thinking_user_collapsed = not next_visible
        self._thinking_user_expanded = next_visible
        self.thinking_view.setVisible(next_visible)
        self._refresh_thinking_toggle_text()
        self._sync_thinking_height()
        self.thinkingToggled.emit()

    def _refresh_thinking_toggle_text(self) -> None:
        if self.thinking_toggle_button is None:
            return
        is_open = bool(
            self.thinking_view is not None and self.thinking_view.isVisible()
        )
        chevron = "▼" if is_open else "▶"
        status = "finished" if self._thinking_finished else "running"
        elapsed: Optional[float] = None
        if self._thinking_finished:
            elapsed = self._thinking_elapsed_s
        elif self._thinking_started_at is not None:
            elapsed = max(0.0, time.monotonic() - self._thinking_started_at)
        if elapsed is not None and elapsed >= 1.0:
            self.thinking_toggle_button.setText(
                f"{chevron} Thinking ({status} · {int(round(elapsed))}s)"
            )
        else:
            self.thinking_toggle_button.setText(f"{chevron} Thinking ({status})")

    @staticmethod
    def _find_sibling_video_poster(video_path: str) -> Optional[Path]:
        vp = Path(str(video_path or ""))
        if not vp.name:
            return None
        for suffix in _BUBBLE_POSTER_SIBLING_SUFFIXES:
            candidate = vp.with_name(f"{vp.stem}{suffix}")
            if candidate.exists() and candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _extract_video_poster_png_with_ffmpeg(video_path: str) -> bytes:
        vp = Path(str(video_path or ""))
        try:
            if not vp.is_file() or vp.stat().st_size < 64:
                return b""
        except OSError:
            return b""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return b""
        for seek_args in (["-ss", "00:00:00.5"], []):
            cmd = [
                ffmpeg_bin,
                "-v",
                "error",
                *seek_args,
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=340:-2",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return b""
            if proc.returncode == 0 and proc.stdout:
                return bytes(proc.stdout)
        return b""

    @staticmethod
    def _frame_is_near_black(frame: Any) -> bool:
        try:
            mean_val = float(frame.mean())
            std_val = float(frame.std())
            return mean_val < 8.0 and std_val < 6.0
        except Exception:
            return False

    @staticmethod
    def _load_video_poster_pixmap(video_path: str) -> Optional[QtGui.QPixmap]:
        sibling = _ChatBubble._find_sibling_video_poster(video_path)
        if sibling is not None:
            pix = QtGui.QPixmap(str(sibling))
            if not pix.isNull():
                return pix
        try:
            from annolid.utils.video_probe import open_video_capture

            cap = open_video_capture(video_path)
            if cap is None:
                return None
            try:
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None
                if _ChatBubble._frame_is_near_black(frame):
                    try:
                        total_frames = int(cap.get(7) or 0)
                    except Exception:
                        total_frames = 0
                    if total_frames > 2:
                        target_idx = min(15, max(1, int(total_frames * 0.15)))
                        cap.set(1, float(target_idx))
                        ok2, frame2 = cap.read()
                        if ok2 and frame2 is not None:
                            frame = frame2
                height, width = frame.shape[:2]
                if height <= 0 or width <= 0:
                    return None
                rgb = frame[:, :, ::-1].copy()
                qimg = QtGui.QImage(
                    rgb.data,
                    width,
                    height,
                    int(rgb.strides[0]),
                    QtGui.QImage.Format_RGB888,
                )
                pix = QtGui.QPixmap.fromImage(qimg.copy())
                return pix if not pix.isNull() else None
            finally:
                cap.release()
        except Exception:
            return None

    def _schedule_async_video_poster(
        self,
        *,
        video_path: str,
        badge_label: QtWidgets.QLabel,
        vbox: QtWidgets.QVBoxLayout,
        card: QtWidgets.QFrame,
    ) -> None:
        if not shutil.which("ffmpeg"):
            return
        signals = _VideoPosterSignals(self)
        self._poster_signal_refs.append(signals)

        def _on_poster_ready(png_bytes: bytes) -> None:
            if not png_bytes:
                return
            pix = QtGui.QPixmap()
            if not pix.loadFromData(png_bytes) or pix.isNull():
                return
            try:
                scaled = pix.scaled(
                    340,
                    220,
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
                thumb_label = QtWidgets.QLabel(card)
                thumb_label.setObjectName("bubbleMediaThumb")
                thumb_label.setPixmap(scaled)
                thumb_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
                thumb_label.setToolTip(video_path)
                idx = vbox.indexOf(badge_label)
                if idx >= 0:
                    vbox.insertWidget(idx, thumb_label)
                    badge_label.hide()
                    badge_label.deleteLater()
                else:
                    vbox.insertWidget(0, thumb_label)
                self.thinkingToggled.emit()
            except RuntimeError:
                return

        def _on_finished() -> None:
            try:
                self._poster_signal_refs.remove(signals)
            except (ValueError, RuntimeError):
                pass

        signals.ready.connect(_on_poster_ready)
        signals.finished.connect(_on_finished)
        QtCore.QThreadPool.globalInstance().start(
            _VideoPosterRunnable(video_path, signals)
        )

    def media_items(self) -> List[Dict[str, str]]:
        return [dict(item) for item in self._media_items]

    def set_media_items(self, items: Sequence[Mapping[str, Any]]) -> None:
        """Display inline generated image/video preview cards with Load-to-Canvas actions."""
        if self._is_user:
            return
        existing_paths: set[str] = set()
        for existing in self._media_items:
            raw_existing = str(existing.get("path") or "").strip()
            if raw_existing:
                try:
                    existing_paths.add(str(Path(raw_existing).expanduser().resolve()))
                except OSError:
                    existing_paths.add(raw_existing)
        added = False
        for raw in items or ():
            if not isinstance(raw, Mapping):
                continue
            path_str = str(raw.get("path") or "").strip()
            if not path_str:
                continue
            p = Path(path_str).expanduser()
            if not p.exists() or not p.is_file():
                continue
            try:
                canonical = str(p.resolve())
            except OSError:
                canonical = str(p)
            if canonical in existing_paths:
                continue
            kind = str(raw.get("kind") or "").strip().lower()
            if kind not in {"image", "video"}:
                ext = p.suffix.lower()
                if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
                    kind = "image"
                elif ext in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}:
                    kind = "video"
                else:
                    continue
            label = str(raw.get("label") or p.name).strip() or p.name
            entry = {"path": canonical, "kind": kind, "label": label}
            self._media_items.append(entry)
            existing_paths.add(canonical)
            self._add_media_card_widget(entry)
            added = True
        if self._media_items:
            self.media_container.show()
        if added:
            self.thinkingToggled.emit()

    def _add_media_card_widget(self, item: Mapping[str, str]) -> None:
        path_str = str(item.get("path") or "")
        kind = str(item.get("kind") or "image")
        label = str(item.get("label") or os.path.basename(path_str))

        card = QtWidgets.QFrame(self.media_container)
        card.setObjectName("bubbleMediaCard")
        card.setFrameShape(QtWidgets.QFrame.StyledPanel)
        vbox = QtWidgets.QVBoxLayout(card)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(6)

        preview_pixmap: Optional[QtGui.QPixmap] = None
        if kind == "image":
            pix = QtGui.QPixmap(path_str)
            if not pix.isNull():
                preview_pixmap = pix
        elif kind == "video":
            preview_pixmap = self._load_video_poster_pixmap(path_str)

        if preview_pixmap is not None and not preview_pixmap.isNull():
            scaled = preview_pixmap.scaled(
                340,
                220,
                QtCore.Qt.KeepAspectRatio,
                QtCore.Qt.SmoothTransformation,
            )
            thumb_label = QtWidgets.QLabel(card)
            thumb_label.setObjectName("bubbleMediaThumb")
            thumb_label.setPixmap(scaled)
            thumb_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            thumb_label.setToolTip(path_str)
            vbox.addWidget(thumb_label)
        else:
            badge_prefix = (
                _symbol_text("🎬", "[Video]")
                if kind == "video"
                else _symbol_text("🖼", "[Image]")
            )
            badge_label = QtWidgets.QLabel(f"{badge_prefix}  {label}", card)
            badge_label.setObjectName("bubbleMediaBadge")
            badge_label.setWordWrap(True)
            vbox.addWidget(badge_label)
            if kind == "video":
                self._schedule_async_video_poster(
                    video_path=path_str,
                    badge_label=badge_label,
                    vbox=vbox,
                    card=card,
                )

        action_row = QtWidgets.QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(6)

        name_label = QtWidgets.QLabel(
            f"{'Video' if kind == 'video' else 'Image'}: {label}", card
        )
        name_label.setObjectName("chatStatusLabel")
        name_label.setToolTip(path_str)
        action_row.addWidget(name_label, 1)

        load_btn = QtWidgets.QPushButton("Load to Canvas", card)
        load_btn.setObjectName("bubbleMediaLoadButton")
        load_btn.setCursor(QtCore.Qt.PointingHandCursor)
        load_btn.setFixedHeight(24)
        load_btn.clicked.connect(
            lambda _checked=False, p=path_str, k=kind: self.mediaLoadRequested.emit(
                p, k
            )
        )
        action_row.addWidget(load_btn, 0)

        open_btn = QtWidgets.QPushButton("Open", card)
        open_btn.setObjectName("bubbleMediaOpenButton")
        open_btn.setCursor(QtCore.Qt.PointingHandCursor)
        open_btn.setFixedHeight(24)
        open_btn.clicked.connect(
            lambda _checked=False, p=path_str: self.mediaOpenExternalRequested.emit(p)
        )
        action_row.addWidget(open_btn, 0)

        vbox.addLayout(action_row)
        self.media_layout.addWidget(card)

    def _speak(self) -> None:
        if callable(self._on_speak):
            self._on_speak(self.text())

    def _restore_copy_button(self) -> None:
        try:
            self.copy_button.setText(self._copy_button_default_text)
            self.copy_button.setToolTip("Copy text")
        except RuntimeError:
            return

    def _copy_text(self) -> None:
        if callable(self._on_copy):
            self._on_copy(self.raw_text() or self.text())
        self.copy_button.setText("✓")
        self.copy_button.setToolTip("Copied!")
        self._copy_reset_timer.start(1200)

    def _regenerate(self) -> None:
        if callable(self._on_regenerate):
            self._on_regenerate(self)

    def _stop(self) -> None:
        if callable(self._on_stop):
            self._on_stop()

    def _delete(self) -> None:
        if callable(self._on_delete):
            self._on_delete(self)

    def set_stop_visible(self, visible: bool) -> None:
        self.stop_button.setVisible(bool(visible))

    def _handle_anchor_clicked(self, url: QtCore.QUrl) -> None:
        target = str(url.toString() if isinstance(url, QtCore.QUrl) else url).strip()
        if not target:
            return
        if callable(self._on_open_link):
            self._on_open_link(target)

    def _show_message_context_menu(self, position: QtCore.QPoint) -> None:
        menu = self.message_view.createStandardContextMenu()
        link = str(self.message_view.anchorAt(position) or "").strip()
        if link:
            menu.addSeparator()

            open_viewer_action = menu.addAction("Open Link in Annolid Web Viewer")
            open_viewer_action.triggered.connect(
                lambda _checked=False, value=link: self._open_link_in_viewer(value)
            )

            open_browser_action = menu.addAction("Open Link in Default Browser")
            open_browser_action.triggered.connect(
                lambda _checked=False, value=link: self._open_link_in_browser(
                    value, "default"
                )
            )

            open_tab_action = menu.addAction("Open Link in Default Browser (New Tab)")
            open_tab_action.triggered.connect(
                lambda _checked=False, value=link: self._open_link_in_browser(
                    value, "new_tab"
                )
            )

            open_window_action = menu.addAction(
                "Open Link in Default Browser (New Window)"
            )
            open_window_action.triggered.connect(
                lambda _checked=False, value=link: self._open_link_in_browser(
                    value, "new_window"
                )
            )

            copy_link_action = menu.addAction("Copy Link Address")
            copy_link_action.triggered.connect(
                lambda _checked=False,
                value=link: QtGui.QGuiApplication.clipboard().setText(value)
            )
        if callable(self._on_delete):
            menu.addSeparator()
            delete_action = menu.addAction("Delete Message")
            delete_action.triggered.connect(self._delete)

        menu.exec_(self.message_view.viewport().mapToGlobal(position))

    def _open_link_in_viewer(self, url: str) -> None:
        target = str(url or "").strip()
        if not target:
            return
        if callable(self._on_open_link):
            self._on_open_link(target)

    def _open_link_in_browser(self, url: str, mode: str) -> None:
        target = str(url or "").strip()
        if not target:
            return
        if callable(self._on_open_link_in_browser):
            self._on_open_link_in_browser(target, str(mode or "default"))


__all__ = ["_ChatBubble", "_emoji_supported", "_symbol_text"]
