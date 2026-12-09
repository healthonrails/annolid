"""Caption editor, Markdown/LaTeX preview, multimodal vision actions, and AI chat dock."""

from __future__ import annotations

import logging
import os
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import QThreadPool, QTimer, Qt, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)

from annolid.gui.qt_compat import configure_compact_combo
from annolid.gui.widgets.behavior_describe_widget import BehaviorDescribeWidget
from annolid.gui.widgets.caption_ai_tasks_mixin import CaptionAiTasksMixin
from annolid.gui.widgets.caption_chat_mixin import CaptionChatMixin

if TYPE_CHECKING:
    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask
from annolid.gui.widgets.caption_tasks import (
    DescribeImageTask,
    GeminiImageGenerationTask,
    ImproveCaptionTask,
    OpenAIImageGenerationTask,
    ReadCaptionTask,
)
from annolid.gui.widgets.caption_theme import (
    build_caption_document_css,
    build_caption_icon,
    build_caption_widget_stylesheet,
    caption_theme_tokens,
    is_dark_palette,
)
from annolid.gui.widgets.caption_voice_tts_mixin import CaptionVoiceTtsMixin
from annolid.gui.widgets.llm_settings_dialog import LLMSettingsDialog
from annolid.gui.widgets.provider_registry import ProviderRegistry
from annolid.gui.widgets.provider_runtime_sync import (
    apply_llm_settings_to_chat_owner,
    refresh_runtime_llm_settings as refresh_runtime_provider_settings,
)
from annolid.gui.widgets.rich_text_renderer import RichTextRenderer
from annolid.jobs.tracking_jobs import TrackingSegment
from annolid.services.caption_service import (
    compute_caption_stats,
    is_caption_provider_ready,
    sanitize_caption_text,
)
from annolid.services.voice_service import chunk_text_for_speech
from annolid.utils.audio_playback import (
    play_audio_buffer,
    stop_audio_playback,
)
from annolid.utils.llm_settings import (
    load_llm_settings,
    save_llm_settings,
)
from annolid.utils.tts_settings import get_tts_settings_snapshot  # noqa: F401

logger = logging.getLogger(__name__)

_STREAM_RENDER_INTERVAL_MS = 45


class CaptionWidget(
    CaptionChatMixin,
    CaptionAiTasksMixin,
    CaptionVoiceTtsMixin,
    QtWidgets.QWidget,
):
    """Widget for editing/previewing frame captions (with LaTeX) and multimodal AI helpers."""

    captionChanged = Signal(str)
    charInserted = Signal(str)
    charDeleted = Signal(str)
    readCaptionFinished = Signal()
    imageNotFound = Signal(str)
    voiceRecordingFinished = Signal(str)
    imageGenerated = Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("CaptionWidget")

        self._renderer = RichTextRenderer()
        self.llm_settings = load_llm_settings()
        self._providers = ProviderRegistry(
            self.llm_settings,
            save_llm_settings,
        )
        self.provider_labels: Dict[str, str] = self._providers.labels()
        self.selected_provider = self._providers.current_provider()
        self.available_models = self._providers.available_models(self.selected_provider)
        self.selected_model = self._providers.resolve_initial_model(
            self.selected_provider, self.available_models
        )
        self._suppress_model_updates = False
        self._suppress_provider_updates = False
        self._applying_theme = False
        self._is_dark = is_dark_palette(self)

        # Core caption / media state
        self.previous_text: str = ""
        self.image_path: str = ""
        self.is_recording: bool = False
        self._is_transcribing: bool = False
        self._voice_lock = threading.Lock()
        self._voice_target_image: str = ""
        self._record_stop_event = threading.Event()
        self.thread_pool = QThreadPool()
        self.is_streaming_chat: bool = False
        self.current_ai_span_id: Optional[str] = None
        self.canvas_widget: Optional[QtWidgets.QWidget] = None
        self.host_window_widget: Optional[QtWidgets.QWidget] = None
        self._canvas_snapshot_paths: List[str] = []
        self._message_buffers: Dict[str, str] = {}
        self._chat_mode_active: bool = False
        self._chat_entries: List[Dict[str, Any]] = []
        self._last_assistant_reply: str = ""
        self._last_nonempty_caption: str = ""
        self._allow_empty_caption: bool = False
        self._last_emitted_caption: Optional[str] = None
        self._description_buffer: str = ""
        self._caption_before_describe: str = ""
        self._current_caption_raw: str = ""
        self._current_caption_html: str = ""
        self._is_restoring_caption: bool = False
        self._is_programmatic_update: bool = False
        self._view_mode: str = "caption"  # "caption" | "preview" | "chat"
        self._closed: bool = False

        # Active cancellable tasks & stale-result generation tokens
        self._active_describe_task: Optional[DescribeImageTask] = None
        self._describe_run_id: int = 0
        self._active_describe_run_id: Optional[int] = None
        self._describe_target_image: str = ""
        self._active_improve_task: Optional[ImproveCaptionTask] = None
        self._improve_run_id: int = 0
        self._active_improve_run_id: Optional[int] = None
        self._improve_target_image: str = ""
        self._improve_append_mode: bool = False
        self._active_read_task: Optional[ReadCaptionTask] = None
        self._active_chat_task: Optional[StreamingChatTask] = None
        self._active_image_task: Optional[Any] = None

        self.behavior_widget: Optional[BehaviorDescribeWidget] = None
        self._video_context: Tuple[Optional[str], Optional[float], Optional[int]] = (
            None,
            None,
            None,
        )
        self._tts_settings_snapshot: Optional[Dict[str, object]] = None

        # Coalescing timers to keep streaming UI buttery smooth
        self._describe_render_timer = QTimer(self)
        self._describe_render_timer.setSingleShot(True)
        self._describe_render_timer.setInterval(_STREAM_RENDER_INTERVAL_MS)
        self._describe_render_timer.timeout.connect(self._flush_description_stream)

        self._chat_render_timer = QTimer(self)
        self._chat_render_timer.setSingleShot(True)
        self._chat_render_timer.setInterval(_STREAM_RENDER_INTERVAL_MS)
        self._chat_render_timer.timeout.connect(self._flush_chat_render)

        self._status_clear_timer = QTimer(self)
        self._status_clear_timer.setSingleShot(True)
        self._status_clear_timer.timeout.connect(self._clear_transient_status)

        self.init_ui()
        self.voiceRecordingFinished.connect(self.on_voice_recording_finished)
        self._apply_theme_styles()
        self._update_stats_label()

    # ------------------------------------------------------------------ UI setup
    def init_ui(self) -> None:
        """Initialize the UI components."""
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(8, 6, 8, 6)
        self.layout.setSpacing(6)

        self.layout.addLayout(self._build_header_controls())
        self.layout.addWidget(self._build_status_banner())
        self.layout.addWidget(self._build_content_stack(), 1)
        self.layout.addLayout(self._build_action_buttons())
        self.layout.addLayout(self._build_prompt_controls())
        self.layout.addLayout(self._build_footer_bar())
        self.setLayout(self.layout)

        self._wire_caption_signals()
        self._setup_shortcuts()
        self.set_view_mode("caption")

    def _build_header_controls(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(6)

        self.provider_label = QLabel("Provider:", self)
        self.provider_selector = QComboBox(self)
        configure_compact_combo(
            self.provider_selector, min_chars=10, popup_min_width=200, max_width=150
        )
        self._populate_provider_selector()
        provider_index = self.provider_selector.findData(self.selected_provider)
        if provider_index != -1:
            self.provider_selector.setCurrentIndex(provider_index)

        self.model_label = QLabel("Model:", self)
        self.model_selector = QComboBox(self)
        self.model_selector.setEditable(True)
        self.model_selector.setInsertPolicy(QComboBox.NoInsert)
        configure_compact_combo(self.model_selector, min_chars=14, popup_min_width=260)
        self._update_model_selector()

        self.configure_models_button = QPushButton("Configure…", self)
        self.configure_models_button.setObjectName("captionSecondaryButton")
        self.configure_models_button.setToolTip(
            "Configure AI providers, API keys, and preferred models."
        )
        self.configure_models_button.clicked.connect(self.open_llm_settings_dialog)

        # Segmented view switcher: Caption (edit) | Preview (Markdown/LaTeX) | Chat
        self.mode_caption_button = QPushButton("Caption", self)
        self.mode_caption_button.setObjectName("captionModeButton")
        self.mode_caption_button.setToolTip(
            "Edit the frame caption (Markdown / LaTeX)."
        )
        self.mode_caption_button.clicked.connect(lambda: self.set_view_mode("caption"))

        self.mode_preview_button = QPushButton("Preview", self)
        self.mode_preview_button.setObjectName("captionModeButton")
        self.mode_preview_button.setToolTip(
            "Preview rendered Markdown and LaTeX equations (Ctrl+Shift+P)."
        )
        self.mode_preview_button.clicked.connect(lambda: self.set_view_mode("preview"))

        self.mode_chat_button = QPushButton("Chat", self)
        self.mode_chat_button.setObjectName("captionModeButton")
        self.mode_chat_button.setToolTip(
            "View AI chat conversation without overwriting your frame caption."
        )
        self.mode_chat_button.clicked.connect(lambda: self.set_view_mode("chat"))

        layout.addWidget(self.provider_label)
        layout.addWidget(self.provider_selector)
        layout.addWidget(self.model_label)
        layout.addWidget(self.model_selector, 1)
        layout.addWidget(self.configure_models_button)
        layout.addSpacing(4)
        layout.addWidget(self.mode_caption_button)
        layout.addWidget(self.mode_preview_button)
        layout.addWidget(self.mode_chat_button)

        self.provider_selector.currentIndexChanged.connect(self.on_provider_changed)
        self.model_selector.currentIndexChanged.connect(self.on_model_changed)
        self.model_selector.editTextChanged.connect(self.on_model_text_edited)
        return layout

    def _build_status_banner(self) -> QtWidgets.QFrame:
        banner = QtWidgets.QFrame(self)
        banner.setObjectName("captionStatusBanner")
        banner.setProperty("level", "info")
        banner.setVisible(False)
        row = QHBoxLayout(banner)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(8)

        self.status_label = QLabel("", banner)
        self.status_label.setObjectName("captionStatusLabel")
        self.status_label.setWordWrap(True)
        row.addWidget(self.status_label, 1)

        self.stop_button = QPushButton("Stop", banner)
        self.stop_button.setObjectName("captionStopButton")
        self.stop_button.setVisible(False)
        self.stop_button.setToolTip("Cancel the active operation.")
        self.stop_button.clicked.connect(self.cancel_active_operations)
        row.addWidget(self.stop_button)

        self.status_banner = banner
        return banner

    def _build_content_stack(self) -> QtWidgets.QStackedWidget:
        self._content_stack = QtWidgets.QStackedWidget(self)

        # Page 0: Editable caption editor
        self.text_edit = self._build_caption_editor()
        self._content_stack.addWidget(self.text_edit)

        # Page 1: Rendered Markdown + LaTeX preview
        self.preview_browser = QtWidgets.QTextBrowser(self)
        self.preview_browser.setObjectName("captionPreviewBrowser")
        self.preview_browser.setOpenExternalLinks(True)
        self.preview_browser.setReadOnly(True)
        self._content_stack.addWidget(self.preview_browser)

        # Page 2: Isolated AI Chat view + quick action bar
        chat_page = QtWidgets.QWidget(self)
        chat_layout = QVBoxLayout(chat_page)
        chat_layout.setContentsMargins(0, 0, 0, 0)
        chat_layout.setSpacing(4)

        self.chat_view = QtWidgets.QTextBrowser(chat_page)
        self.chat_view.setObjectName("captionChatView")
        self.chat_view.setOpenExternalLinks(True)
        self.chat_view.setReadOnly(True)
        self.chat_view.setPlaceholderText(
            "Ask a question below to chat with the model about this image/canvas."
        )
        chat_layout.addWidget(self.chat_view, 1)

        chat_actions = QHBoxLayout()
        chat_actions.setContentsMargins(0, 0, 0, 0)
        chat_actions.setSpacing(6)
        self.use_reply_as_caption_button = QPushButton(
            "Use Reply as Caption", chat_page
        )
        self.use_reply_as_caption_button.setObjectName("captionPrimaryButton")
        self.use_reply_as_caption_button.setEnabled(False)
        self.use_reply_as_caption_button.setToolTip(
            "Copy the latest assistant response into the frame caption (Undo-able with Ctrl+Z)."
        )
        self.use_reply_as_caption_button.clicked.connect(
            self._use_last_reply_as_caption
        )
        chat_actions.addWidget(self.use_reply_as_caption_button)

        self.clear_chat_button = QPushButton("Clear Chat", chat_page)
        self.clear_chat_button.setObjectName("captionSecondaryButton")
        self.clear_chat_button.clicked.connect(self.clear_chat_history)
        chat_actions.addWidget(self.clear_chat_button)
        chat_actions.addStretch(1)
        chat_layout.addLayout(chat_actions)

        self._content_stack.addWidget(chat_page)
        return self._content_stack

    def _build_caption_editor(self) -> QTextEdit:
        text_edit = QTextEdit(self)
        text_edit.setObjectName("captionTextEdit")
        text_edit.setReadOnly(False)
        text_edit.setAcceptRichText(False)
        text_edit.setPlaceholderText(
            "Write a caption (supports Markdown and LaTeX like $E=mc^2$) or use Describe / Record…"
        )
        text_edit.copyAvailable.connect(self._update_read_label_for_selection)
        return text_edit

    def _build_action_buttons(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(10)

        self.record_button = self.create_button(
            icon_name="microphone",
            color="#e5484d",
            hover_color="#cf222e",
        )
        self.record_button.setToolTip("Record voice dictation into the caption.")
        record_layout, self.record_label = self._stack_button_with_label(
            self.record_button, "Record"
        )

        self.improve_button = self.create_button(
            icon_name="draw-arrow-forward",
            color="#6366f1",
            hover_color="#4f46e5",
        )
        self.improve_button.setToolTip(
            "Refine the current caption using the selected AI model (Ctrl+Z to undo).\n"
            "Right-click for presets (Concise, Detailed, Fix Grammar, or Append Comparison)."
        )
        self.improve_button.setContextMenuPolicy(Qt.CustomContextMenu)
        self.improve_button.customContextMenuRequested.connect(
            self._show_improve_context_menu
        )
        improve_layout, self.improve_label = self._stack_button_with_label(
            self.improve_button, "Improve"
        )

        self.describe_button = self.create_button(
            icon_name="view-preview",
            color="#2563eb",
            hover_color="#1d4ed8",
        )
        self.describe_button.setToolTip(
            "Generate a caption describing the current image/canvas with the selected model."
        )
        describe_layout, self.describe_label = self._stack_button_with_label(
            self.describe_button, "Describe"
        )

        self.behavior_widget = BehaviorDescribeWidget(self)

        self.read_button = self.create_button(
            icon_name="media-playback-start",
            color="#16a34a",
            hover_color="#15803d",
        )
        self.read_button.setToolTip(
            "Read the selected text (or the full caption) aloud. Click again to stop."
        )
        read_layout, self.read_label = self._stack_button_with_label(
            self.read_button, "Read"
        )

        self.copy_button = self.create_button(
            icon_name="edit-copy",
            color="#475569",
            hover_color="#334155",
        )
        self.copy_button.setToolTip("Copy caption text to clipboard.")
        copy_layout, self.copy_label = self._stack_button_with_label(
            self.copy_button, "Copy"
        )

        self.clear_button = self.create_button(
            icon_name="edit-clear",
            color="#ea580c",
            hover_color="#c2410c",
        )
        self.clear_button.setToolTip("Clear the current caption.")
        clear_layout, self.clear_label = self._stack_button_with_label(
            self.clear_button, "Clear"
        )

        self.record_button.clicked.connect(self.toggle_recording)
        self.improve_button.clicked.connect(self.improve_caption_async)
        self.describe_button.clicked.connect(self.on_describe_clicked)
        self.read_button.clicked.connect(self.read_caption_async)
        self.copy_button.clicked.connect(self.copy_caption_to_clipboard)
        self.clear_button.clicked.connect(self.clear_caption)

        layout.addStretch(1)
        for sub_layout in (record_layout, describe_layout, improve_layout):
            layout.addLayout(sub_layout)
        layout.addWidget(self.behavior_widget)
        for sub_layout in (read_layout, copy_layout, clear_layout):
            layout.addLayout(sub_layout)
        layout.addStretch(1)
        return layout

    def _build_prompt_controls(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(4)

        prompt_row = QHBoxLayout()
        prompt_row.setSpacing(6)
        self.prompt_text_edit = QtWidgets.QLineEdit(self)
        self.prompt_text_edit.setPlaceholderText(
            "Ask about this frame, or type 'image: ...' to generate an image…"
        )
        self.prompt_text_edit.setClearButtonEnabled(True)
        self.prompt_text_edit.returnPressed.connect(self.chat_with_model)
        prompt_row.addWidget(self.prompt_text_edit, 1)

        self.chat_button = QPushButton("Chat", self)
        self.chat_button.setObjectName("captionPrimaryButton")
        self.chat_button.clicked.connect(self.chat_with_model)
        prompt_row.addWidget(self.chat_button)
        layout.addLayout(prompt_row)

        share_row = QHBoxLayout()
        share_row.setSpacing(8)
        self.attach_canvas_checkbox = QtWidgets.QCheckBox(
            "Attach canvas snapshot", self
        )
        self.attach_canvas_checkbox.setChecked(True)
        share_row.addWidget(self.attach_canvas_checkbox)

        self.attach_window_checkbox = QtWidgets.QCheckBox("Attach Annolid window", self)
        self.attach_window_checkbox.setChecked(False)
        share_row.addWidget(self.attach_window_checkbox)

        self.share_canvas_button = QPushButton("Share Canvas", self)
        self.share_canvas_button.setObjectName("captionSecondaryButton")
        self.share_canvas_button.clicked.connect(self._share_canvas_now)
        share_row.addWidget(self.share_canvas_button)

        self.share_window_button = QPushButton("Share Window", self)
        self.share_window_button.setObjectName("captionSecondaryButton")
        self.share_window_button.clicked.connect(self._share_window_now)
        share_row.addWidget(self.share_window_button)
        share_row.addStretch(1)
        layout.addLayout(share_row)
        return layout

    def _build_footer_bar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(2, 0, 2, 0)
        row.setSpacing(8)

        self.shared_image_label = QLabel("Image: none", self)
        self.shared_image_label.setObjectName("captionSubtleLabel")
        row.addWidget(self.shared_image_label, 1)

        self.stats_label = QLabel("0 words · 0 chars", self)
        self.stats_label.setObjectName("captionSubtleLabel")
        self.stats_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.stats_label)
        return row

    def _wire_caption_signals(self) -> None:
        self.text_edit.textChanged.connect(self._on_editor_text_changed)
        self.readCaptionFinished.connect(self.on_read_caption_finished)
        self._update_read_label_for_selection()

    def _setup_shortcuts(self) -> None:
        # Scoped with WidgetWithChildrenShortcut so main-window shortcuts are never hijacked.
        self._preview_shortcut = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+Shift+P"), self
        )
        self._preview_shortcut.setContext(Qt.WidgetWithChildrenShortcut)
        self._preview_shortcut.activated.connect(self.toggle_preview_mode)

    def _stack_button_with_label(
        self, button: QPushButton, label_text: str
    ) -> Tuple[QVBoxLayout, QLabel]:
        label = QLabel(label_text, self)
        label.setObjectName("captionActionLabel")
        label.setAlignment(Qt.AlignCenter)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(button, alignment=Qt.AlignCenter)
        layout.addWidget(label, alignment=Qt.AlignCenter)
        return layout, label

    def create_button(
        self, icon_name: str, color: str, hover_color: str
    ) -> QPushButton:
        """Create a crisp circular icon button with cross-platform vector icons."""
        button = QPushButton(self)
        button.setFixedSize(28, 28)
        button.setCursor(QtGui.QCursor(Qt.PointingHandCursor))
        button.setIcon(build_caption_icon(icon_name, color="#ffffff", size=16))
        button.setIconSize(QtCore.QSize(15, 15))
        button.setStyleSheet(
            f"""
            QPushButton {{
                border: none;
                background-color: {color};
                border-radius: 14px;
            }}
            QPushButton:hover {{
                background-color: {hover_color};
            }}
            QPushButton:disabled {{
                background-color: #94a3b8;
            }}
            """
        )
        return button

    # ------------------------------------------------------------ theme & modes
    def _apply_theme_styles(self) -> None:
        if self._applying_theme:
            return
        self._applying_theme = True
        try:
            self._is_dark = is_dark_palette(self)
            self.setStyleSheet(build_caption_widget_stylesheet(self._is_dark))
            self._apply_editor_style()
            if self._view_mode == "preview":
                self._refresh_preview_browser()
            elif self._chat_entries:
                self._render_chat_messages()
        finally:
            self._applying_theme = False

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if event is not None and event.type() in (
            QtCore.QEvent.PaletteChange,
            QtCore.QEvent.ApplicationPaletteChange,
            QtCore.QEvent.StyleChange,
        ):
            self._apply_theme_styles()

    def set_view_mode(self, mode: str) -> None:
        """Switch between ``caption`` (edit), ``preview`` (Markdown/LaTeX), and ``chat``."""
        target = str(mode or "caption").strip().lower()
        if target not in {"caption", "preview", "chat"}:
            target = "caption"
        self._view_mode = target
        self._chat_mode_active = target == "chat"

        page_index = {"caption": 0, "preview": 1, "chat": 2}[target]
        self._content_stack.setCurrentIndex(page_index)

        for key, btn in (
            ("caption", self.mode_caption_button),
            ("preview", self.mode_preview_button),
            ("chat", self.mode_chat_button),
        ):
            btn.setProperty("active", key == target)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if target == "preview":
            self._refresh_preview_browser()
        elif target == "chat":
            self._render_chat_messages()

    def toggle_preview_mode(self) -> None:
        """Toggle between Caption edit mode and Markdown/LaTeX Preview mode."""
        self.set_view_mode("caption" if self._view_mode == "preview" else "preview")

    def _refresh_preview_browser(self) -> None:
        text = self.get_caption()
        if not text.strip():
            t = caption_theme_tokens(self._is_dark)
            self.preview_browser.setHtml(
                f'<p style="color:{t["subtitle_fg"]};font-style:italic;">'
                "No caption yet. Switch to Caption to write or click Describe."
                "</p>"
            )
            return
        self._apply_editor_style()
        rendered = self._rich_text_from_markdown(text)
        self.preview_browser.setHtml(rendered)

    # ------------------------------------------------------------ status banner
    def show_status(
        self,
        message: str,
        *,
        level: str = "info",
        busy: bool = False,
        auto_clear_ms: int = 0,
    ) -> None:
        """Display a non-destructive status or error banner without overwriting captions."""
        self._status_clear_timer.stop()
        text = str(message or "").strip()
        if not text:
            self.clear_status()
            return
        effective_level = (
            "busy"
            if busy
            else (level if level in {"info", "error", "busy"} else "info")
        )
        self.status_banner.setProperty("level", effective_level)
        self.status_banner.style().unpolish(self.status_banner)
        self.status_banner.style().polish(self.status_banner)
        self.status_label.setText(text)
        self.stop_button.setVisible(bool(busy or self._has_active_operations()))
        self.status_banner.setVisible(True)
        if auto_clear_ms > 0 and not busy:
            self._status_clear_timer.start(int(auto_clear_ms))

    def clear_status(self) -> None:
        self._status_clear_timer.stop()
        self.status_label.setText("")
        self.stop_button.setVisible(False)
        self.status_banner.setVisible(False)

    def _clear_transient_status(self) -> None:
        if not self._has_active_operations():
            self.clear_status()

    def _has_active_operations(self) -> bool:
        return bool(
            self._active_describe_task is not None
            or self._active_improve_task is not None
            or self._active_read_task is not None
            or self._active_chat_task is not None
            or self._active_image_task is not None
            or self.is_recording
            or (
                self.behavior_widget is not None
                and getattr(self.behavior_widget, "is_running", lambda: False)()
            )
        )

    def cancel_active_operations(self) -> None:
        """Cooperatively cancel any active describe, improve, read, chat, or behavior tasks."""
        cancelled_any = False
        for task in (
            self._active_describe_task,
            self._active_improve_task,
            self._active_read_task,
            self._active_image_task,
        ):
            if task is not None and hasattr(task, "request_cancel"):
                task.request_cancel()
                cancelled_any = True

        if self._active_read_task is not None:
            stop_audio_playback()

        if self._active_chat_task is not None:
            cancel_fn = getattr(self._active_chat_task, "request_cancel", None)
            if callable(cancel_fn):
                cancel_fn()
                cancelled_any = True

        if self.is_recording:
            self.stop_recording()
            cancelled_any = True

        if self.behavior_widget is not None:
            cancel_behavior = getattr(self.behavior_widget, "cancel_active_run", None)
            if callable(cancel_behavior) and cancel_behavior():
                cancelled_any = True

        if cancelled_any:
            self.show_status(
                "Cancelling…", level="info", busy=False, auto_clear_ms=2500
            )

    # ------------------------------------------------------------ providers
    def _determine_image_model(self) -> str:
        """Choose an appropriate Gemini model for image generation."""
        if self.selected_provider == "gemini" and self.selected_model:
            return self.selected_model
        preferred = self.llm_settings.get("gemini", {}).get("preferred_models", [])
        if preferred:
            return preferred[0]
        return "gemini-flash-latest"

    def _determine_openai_image_model(self) -> str:
        """Pick the best-suited OpenAI image model."""
        openai_settings = self.llm_settings.get("openai", {})
        preferred_images = openai_settings.get("preferred_image_models") or []
        fallback_order = [
            "gpt-image-1",
            "gpt-image-1-mini",
            "dall-e-3",
            "dall-e-2",
        ]
        for model in preferred_images:
            if model:
                return model
        for model in fallback_order:
            if model:
                return model
        return "gpt-image-1"

    def _has_gemini_api_key(self) -> bool:
        gemini_settings = self.llm_settings.get("gemini", {})
        return bool(
            gemini_settings.get("api_key")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )

    def _has_openai_api_key(self) -> bool:
        openai_settings = self.llm_settings.get("openai", {})
        return bool(openai_settings.get("api_key") or os.environ.get("OPENAI_API_KEY"))

    def _should_generate_image(self, prompt: str) -> bool:
        prompt_lower = (prompt or "").strip().lower()
        model_lower = (self.selected_model or "").lower()

        if prompt_lower.startswith("image:"):
            return True

        if self.selected_provider == "gemini" and (
            "image" in model_lower or model_lower.endswith("-live")
        ):
            return True

        if self.selected_provider == "openai":
            if "gpt-image" in model_lower:
                return True
            if "gpt-5" in model_lower and "image" in prompt_lower:
                return True

        return False

    def _sanitize_image_prompt(self, prompt: str) -> str:
        stripped = (prompt or "").strip()
        if stripped.lower().startswith("image:"):
            return stripped.split(":", 1)[1].strip()
        return stripped

    def _persist_state(self) -> None:
        """Save the current provider and last selected models."""
        self._providers.set_current_provider(self.selected_provider)
        self._providers.remember_last_model(self.selected_provider, self.selected_model)

    def _populate_provider_selector(self) -> None:
        self.provider_labels = self._providers.labels()
        self.provider_selector.blockSignals(True)
        try:
            self.provider_selector.clear()
            for key, label in self.provider_labels.items():
                self.provider_selector.addItem(label, userData=key)
        finally:
            self.provider_selector.blockSignals(False)

    def _update_model_selector(self) -> None:
        """Refresh the model selector combo box contents."""
        self._suppress_model_updates = True
        try:
            self.model_selector.blockSignals(True)
            self.model_selector.clear()
            if self.available_models:
                self.model_selector.addItems(self.available_models)
            if self.selected_model:
                self.model_selector.setCurrentText(self.selected_model)
        finally:
            self.model_selector.blockSignals(False)
            self._suppress_model_updates = False

    def _refresh_runtime_llm_settings(self) -> None:
        """Reload LLM settings so provider/model updates apply on next action."""
        refresh_runtime_provider_settings(self)

    def _ensure_provider_ready(self) -> bool:
        """Validate that required credentials are present for the selected provider."""
        ready, _reason = is_caption_provider_ready(
            self.llm_settings, self.selected_provider
        )
        if not ready:
            label = self.provider_labels.get(
                self.selected_provider, self.selected_provider
            )
            QtWidgets.QMessageBox.warning(
                self,
                f"{label} API key required",
                f"Please add your {label} API key in the AI Model Settings dialog.",
            )
            return False
        return True

    def on_model_changed(self, index: int) -> None:
        """Update the selected model when the combo box changes."""
        if self._suppress_model_updates:
            return
        self.selected_model = self.model_selector.itemText(index).strip()
        self._persist_state()
        logger.debug("CaptionWidget selected model changed to: %s", self.selected_model)

    def on_model_text_edited(self, text: str) -> None:
        """Capture manual edits to the model combo box."""
        if self._suppress_model_updates:
            return
        self.selected_model = text.strip()
        self._persist_state()

    def on_provider_changed(self, index: int) -> None:
        """Handle provider selection changes."""
        if self._suppress_provider_updates:
            return
        provider = self.provider_selector.itemData(index)
        if not provider:
            return
        self.selected_provider = provider
        self._providers.set_current_provider(provider)
        self.available_models = self._providers.available_models(provider)
        if self.selected_model not in self.available_models:
            self.selected_model = self._providers.resolve_initial_model(
                provider, self.available_models
            )
        self._update_model_selector()
        self._persist_state()

    def set_provider_and_model(self, provider: str, model: str = "") -> None:
        """Programmatically select provider/model while keeping settings in sync."""
        provider = (provider or "").strip().lower()
        if not provider:
            return

        provider_index = self.provider_selector.findData(provider)
        if provider_index != -1:
            self.provider_selector.setCurrentIndex(provider_index)
        else:
            self.selected_provider = provider
            self._providers.set_current_provider(provider)
            self.available_models = self._providers.available_models(provider)

        if model:
            model = model.strip()
            if model and model not in self.available_models:
                self.available_models.append(model)
            self.selected_model = model
            self._update_model_selector()
            self.model_selector.setCurrentText(model)
        self._persist_state()

    def set_default_visual_share_mode(
        self, *, attach_canvas: bool = True, attach_window: bool = False
    ) -> None:
        if hasattr(self, "attach_canvas_checkbox"):
            self.attach_canvas_checkbox.setChecked(bool(attach_canvas))
        if hasattr(self, "attach_window_checkbox"):
            self.attach_window_checkbox.setChecked(bool(attach_window))

    def open_llm_settings_dialog(self) -> None:
        """Open the settings dialog for configuring providers and models."""
        dialog = LLMSettingsDialog(self, settings=dict(self.llm_settings))
        if dialog.exec_() == QtWidgets.QDialog.Accepted:
            apply_llm_settings_to_chat_owner(self, dialog.get_settings())

    # ------------------------------------------------------------ caption state
    def _rich_text_from_markdown(self, text: str) -> str:
        """Render Markdown with LaTeX support into theme-aware styled HTML."""
        return self._renderer.render(text, dark_mode=self._is_dark)

    def escape_html(self, text: Optional[str]) -> str:
        """Escape HTML special characters to prevent rendering issues."""
        return self._renderer.escape_html(text)

    def _apply_editor_style(self) -> None:
        """Apply theme-aware CSS stylesheet to preview and chat QTextDocuments."""
        css = build_caption_document_css(self._is_dark)
        for doc_owner in (
            getattr(self, "preview_browser", None),
            getattr(self, "chat_view", None),
            getattr(self, "text_edit", None),
        ):
            if doc_owner is None:
                continue
            try:
                doc_owner.document().setDefaultStyleSheet(css)
            except (AttributeError, RuntimeError, TypeError):
                logger.debug(
                    "Could not apply caption editor stylesheet to %r",
                    doc_owner,
                    exc_info=True,
                )

    def _update_stats_label(self) -> None:
        if not hasattr(self, "stats_label"):
            return
        stats = compute_caption_stats(self._current_caption_raw)
        word_unit = "word" if stats.words == 1 else "words"
        char_unit = "char" if stats.chars == 1 else "chars"
        badge = " · Markdown/LaTeX" if stats.has_rich_markup else ""
        self.stats_label.setText(
            f"{stats.words} {word_unit} · {stats.chars} {char_unit}{badge}"
        )

    def _replace_editor_text_undoable(self, new_text: str) -> None:
        """Replace caption text in a single Undo-able QTextCursor edit block."""
        cleaned = sanitize_caption_text(new_text)
        cursor = self.text_edit.textCursor()
        cursor.beginEditBlock()
        cursor.select(QtGui.QTextCursor.Document)
        cursor.insertText(cleaned)
        cursor.endEditBlock()
        self.text_edit.setTextCursor(cursor)

    def set_caption(
        self, caption_text: Optional[str], *, mark_dirty: bool = False
    ) -> None:
        """Programmatically set the caption text and synchronize ``captionChanged``.

        By default (``mark_dirty=False``), programmatic loads (e.g., frame switches)
        update the editor and sync the canvas without emitting ``charInserted`` /
        ``charDeleted`` so unchanged files are not falsely marked dirty. Pass
        ``mark_dirty=True`` for user-initiated content mutations.
        """
        cleaned = sanitize_caption_text(caption_text)
        current_editor_text = sanitize_caption_text(self.text_edit.toPlainText())

        if mark_dirty:
            if current_editor_text != cleaned:
                self._replace_editor_text_undoable(cleaned)
            else:
                self._sync_caption_value(cleaned, emit_dirty_if_changed=False)
            return

        # Fast no-op guard for video playback / scrubbing
        if (
            cleaned == self._current_caption_raw
            and current_editor_text == cleaned
            and self._last_emitted_caption == cleaned
        ):
            return

        self._is_programmatic_update = True
        try:
            self.text_edit.blockSignals(True)
            if current_editor_text != cleaned:
                self.text_edit.setPlainText(cleaned)
            self._current_caption_raw = cleaned
            self._last_nonempty_caption = cleaned if cleaned.strip() else ""
            self.previous_text = cleaned
            self._allow_empty_caption = False
        finally:
            self.text_edit.blockSignals(False)
            self._is_programmatic_update = False

        if self._view_mode == "preview":
            self._refresh_preview_browser()
        self._update_stats_label()
        self._update_read_label_for_selection()

        if cleaned != self._last_emitted_caption:
            self._last_emitted_caption = cleaned
            self.captionChanged.emit(cleaned)

    def _sync_caption_value(
        self, new_text: str, *, emit_dirty_if_changed: bool
    ) -> None:
        prev = self._current_caption_raw
        cleaned = sanitize_caption_text(new_text)
        if cleaned == prev and cleaned == self._last_emitted_caption:
            return

        self._current_caption_raw = cleaned
        self._last_nonempty_caption = cleaned if cleaned.strip() else ""
        self._allow_empty_caption = False

        if emit_dirty_if_changed and cleaned != prev:
            if len(cleaned) < len(prev):
                deleted = prev[len(cleaned) :] or prev
                self.charDeleted.emit(deleted)
            else:
                inserted = cleaned[-1] if cleaned else " "
                self.charInserted.emit(inserted)

        self.previous_text = cleaned
        self._update_stats_label()
        if self._view_mode == "preview":
            self._refresh_preview_browser()

        if cleaned != self._last_emitted_caption:
            self._last_emitted_caption = cleaned
            self.captionChanged.emit(cleaned)

    def _on_editor_text_changed(self) -> None:
        if self._is_programmatic_update or self._is_restoring_caption:
            return
        current_plain = sanitize_caption_text(self.text_edit.toPlainText())
        self._sync_caption_value(current_plain, emit_dirty_if_changed=True)

    def emit_caption_changed(self) -> None:
        """Backward-compatible slot that synchronizes current editor text."""
        self._on_editor_text_changed()

    def monitor_text_change(self) -> None:
        """Backward-compatible helper retained for external callers."""
        self._on_editor_text_changed()

    def get_caption(self) -> str:
        """Return the current plain/Markdown caption text."""
        return sanitize_caption_text(self.text_edit.toPlainText())

    def clear_caption(self) -> None:
        """Clear the caption (Undo-able with Ctrl+Z and marks document dirty)."""
        self._allow_empty_caption = True
        if self.get_caption():
            self._replace_editor_text_undoable("")
        else:
            self.set_caption("")
        self.clear_label.setText("Clear")
        self.show_status("Caption cleared (Ctrl+Z to undo).", auto_clear_ms=2500)

    def copy_caption_to_clipboard(self) -> None:
        """Copy the current caption text to the system clipboard."""
        text = self.get_caption()
        if not text.strip():
            self.show_status("Caption is empty — nothing to copy.", auto_clear_ms=2000)
            return
        clipboard = QtWidgets.QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self.show_status("Caption copied to clipboard.", auto_clear_ms=2000)

    # ------------------------------------------------------------ media context
    def set_canvas(self, canvas: Optional[QtWidgets.QWidget]) -> None:
        """Attach the canvas widget so snapshots can be captured on demand."""
        self.canvas_widget = canvas

    def set_host_window(self, window: Optional[QtWidgets.QWidget]) -> None:
        """Attach the main Annolid window for full-UI screenshot sharing."""
        self.host_window_widget = window

    def set_image_path(self, image_path: Optional[str]) -> None:
        """Set the active image path, cancel stale frame tasks, and clean snapshots."""
        normalized = str(image_path or "")
        if normalized == self.image_path and normalized:
            return

        switched_real_image = (
            normalized != self.image_path
            and normalized not in self._canvas_snapshot_paths
            and self.image_path not in self._canvas_snapshot_paths
        )
        if switched_real_image:
            self._invalidate_frame_bound_tasks()

        if normalized and normalized not in self._canvas_snapshot_paths:
            self._cleanup_canvas_snapshots()
        self.image_path = normalized
        self._update_shared_image_label(normalized)

    def _invalidate_frame_bound_tasks(self) -> None:
        """Cancel in-flight describe/improve tasks so results never leak onto a new frame."""
        if self._active_describe_task is not None:
            self._active_describe_task.request_cancel()
            self._active_describe_task = None
            self._active_describe_run_id = None
            self._describe_run_id += 1
            self._describe_render_timer.stop()
            self._description_buffer = ""
            self.describe_button.setEnabled(True)
            self.describe_label.setText("Describe")

        if self._active_improve_task is not None:
            self._active_improve_task.request_cancel()
            self._active_improve_task = None
            self._active_improve_run_id = None
            self._improve_run_id += 1
            self.improve_button.setEnabled(True)
            self.improve_label.setText("Improve")

        if not self._has_active_operations():
            self.clear_status()

    def set_video_context(
        self,
        video_path: Optional[str],
        fps: Optional[float],
        num_frames: Optional[int],
    ) -> None:
        """Provide video metadata so behavior segments can access multiple frames."""
        new_context = (video_path, fps, num_frames)
        if new_context == self._video_context:
            return
        self._video_context = new_context
        logger.info(
            "CaptionWidget video context set: path=%s fps=%s frames=%s",
            video_path,
            fps,
            num_frames,
        )
        if self.behavior_widget is not None:
            self.behavior_widget.set_video_context(video_path, fps, num_frames)

    def set_video_segments(self, segments: Optional[Sequence[TrackingSegment]]) -> None:
        if self.behavior_widget is not None:
            self.behavior_widget.set_video_segments(segments)

    def video_context(self) -> Tuple[Optional[str], Optional[float], Optional[int]]:
        return self._video_context

    def get_image_path(self) -> str:
        """Return the best available image path (stored file or latest snapshot)."""
        if self.image_path and os.path.exists(self.image_path):
            return self.image_path
        for path in reversed(self._canvas_snapshot_paths):
            if os.path.exists(path):
                return path
        return self.image_path

    def _stop_audio_playback(self) -> None:
        stop_audio_playback()

    def _chunk_text_for_speech(self, text: str) -> Any:
        return chunk_text_for_speech(text)

    def _play_audio_buffer(
        self, samples: Any, sample_rate: int, *, blocking: bool = True
    ) -> bool:
        return bool(play_audio_buffer(samples, sample_rate, blocking=blocking))

    # ------------------------------------------------------------ lifecycle
    def shutdown(self) -> None:
        """Cancel active tasks, stop timers, and remove temporary snapshot files."""
        self._closed = True
        self._describe_render_timer.stop()
        self._chat_render_timer.stop()
        self._status_clear_timer.stop()
        self.cancel_active_operations()
        self._cleanup_canvas_snapshots()
        if self.behavior_widget is not None:
            cleanup = getattr(self.behavior_widget, "shutdown", None)
            if callable(cleanup):
                try:
                    cleanup()
                except (RuntimeError, OSError, AttributeError, TypeError):
                    logger.debug(
                        "Behavior widget shutdown failed during CaptionWidget teardown",
                        exc_info=True,
                    )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self.shutdown()
        super().closeEvent(event)


__all__ = [
    "CaptionWidget",
    "DescribeImageTask",
    "GeminiImageGenerationTask",
    "ImproveCaptionTask",
    "OpenAIImageGenerationTask",
    "ReadCaptionTask",
]
