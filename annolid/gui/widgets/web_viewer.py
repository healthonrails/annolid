from __future__ import annotations

import contextlib
import os
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_threads import safe_single_shot
from annolid.gui.widgets.bot_explain import (
    explain_image_with_annolid_bot,
    explain_selection_with_annolid_bot,
)
from annolid.gui.widgets.dictionary_lookup import DictionaryLookupTask
from annolid.gui.widgets.web_viewer_dom import (
    build_click_script,
    build_context_menu_hit_test_script,
    build_find_forms_script,
    build_page_text_script,
    build_scroll_script,
    build_type_script,
)
from annolid.gui.widgets.web_viewer_helpers import (
    _LOCAL_MARKDOWN_SUFFIXES,
    _MAX_CONTEXT_MENU_IMAGE_BYTES,
    _MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS,
    _MAX_CONTEXT_MENU_IMAGE_PIXELS,
    _MAX_CONTEXT_MENU_IMAGE_URL_CHARS,
    _MAX_CONTEXT_MENU_TEXT_CHARS,
    _THIRD_PARTY_AD_ANALYTICS_DOMAINS,
    _build_local_markdown_view_html,
    _build_unique_output_path,
    _clamp_text,
    _console_source_domain,
    _decode_data_url,
    _extract_single_word,
    _fetch_remote_context_image,
    _format_suppressed_console_summary,
    _is_ignorable_js_console_message,
    _is_local_markdown_path,
    _is_pdf_url as _helper_is_pdf_url,
    _is_safe_external_browser_url,
    _is_saveable_pdf_url as _helper_is_saveable_pdf_url,
    _is_third_party_ad_or_analytics_source,
    _mime_to_suffix,
    _prune_stale_web_images,
    _render_markdown_document,
    _resolve_case_insensitive_local_file,
    _resolve_existing_local_file,
    _resolve_omnibox_input,
    _resolve_pdf_download_url as _helper_resolve_pdf_download_url,
    _sanitize_context_menu_image_src,
    _sanitize_image_data_url,
    _should_allow_webengine_navigation,
    _write_private_web_image,
)
from annolid.gui.widgets.web_viewer_page import (
    build_annolid_request_interceptor_class,
    build_annolid_webengine_page_class,
)
from annolid.gui.widgets.web_viewer_tasks import (
    _FetchContextImageTask,
    _SavePdfTask,
    _SpeakToken,
    _WebSpeakTask,
)
from annolid.gui.widgets.webengine_lifecycle import (
    create_ephemeral_web_profile,
    release_webengine_view,
    run_javascript_json,
    try_load_qtwebengine_widgets,
)
from annolid.infrastructure.agent_workspace import get_agent_workspace_path
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.citations import (
    BibEntry,
    load_bibtex,
    parse_bibtex,
    save_bibtex,
    upsert_entry,
)
from annolid.utils.logger import logger

try:
    from qtpy import QtWebEngineWidgets  # type: ignore

    _WEBENGINE_AVAILABLE = True
except Exception:
    QtWebEngineWidgets = None  # type: ignore
    _WEBENGINE_AVAILABLE = False

_AnnolidWebEnginePage = None


def _build_annolid_webengine_page_class():
    return build_annolid_webengine_page_class(QtWebEngineWidgets)


def _ensure_webengine_loaded() -> bool:
    global QtWebEngineWidgets, _WEBENGINE_AVAILABLE, _AnnolidWebEnginePage
    if (
        _WEBENGINE_AVAILABLE
        and QtWebEngineWidgets is not None
        and _AnnolidWebEnginePage is not None
    ):
        return True
    loaded = try_load_qtwebengine_widgets()
    if loaded is None:
        QtWebEngineWidgets = None  # type: ignore
        _WEBENGINE_AVAILABLE = False
        return False
    QtWebEngineWidgets = loaded
    _WEBENGINE_AVAILABLE = True
    if _AnnolidWebEnginePage is None:
        _AnnolidWebEnginePage = _build_annolid_webengine_page_class()
    return True


if _WEBENGINE_AVAILABLE and QtWebEngineWidgets is not None:
    _AnnolidWebEnginePage = _build_annolid_webengine_page_class()


def _create_ephemeral_web_profile(
    parent: Optional[QtCore.QObject],
) -> Optional[QtCore.QObject]:
    del parent
    if not _WEBENGINE_AVAILABLE:
        return None
    return create_ephemeral_web_profile(QtWebEngineWidgets)


class WebViewerWidget(QtWidgets.QWidget):
    """Embedded browser for opening web pages and local docs in the canvas stack."""

    status_changed = QtCore.Signal(str)
    close_requested = QtCore.Signal()
    _ZOOM_MIN = 0.25
    _ZOOM_MAX = 5.0
    _ZOOM_STEP = 0.1

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._web_view = None
        self._current_url = ""
        self._source_url = ""
        self._is_loading = False
        self._load_progress = 0
        self._thread_pool = QtCore.QThreadPool.globalInstance()
        self._save_in_progress = False
        self._pending_save_download_url = ""
        self._saved_pdf_by_url: dict[str, str] = {}
        self._last_saved_path = ""
        self._last_saved_kind = ""
        self._speaking = False
        self._active_speak_token: Optional[_SpeakToken] = None
        self._dictionary_lookup_id = ""
        self._dictionary_popup_pos: Optional[QtCore.QPoint] = None
        self._active_dictionary_dialog: Optional[QtWidgets.QDialog] = None
        self._js_running = False
        self._closing = False
        self._active_event_loops: set[QtCore.QEventLoop] = set()
        self._active_timers: set[QtCore.QTimer] = set()
        self._shortcuts: list[QtWidgets.QShortcut] = []
        self._web_profile = None
        self._request_interceptor = None
        _ensure_webengine_loaded()
        self._build_ui()

    @property
    def webengine_available(self) -> bool:
        return bool(_WEBENGINE_AVAILABLE and self._web_view is not None)

    @staticmethod
    def _apply_nav_icon(
        button: QtWidgets.QToolButton, theme_icon: str, fallback: str
    ) -> None:
        """Apply navigation icon to button using theme or fallback."""
        icon = QtGui.QIcon.fromTheme(theme_icon)
        if icon.isNull():
            button.setIcon(QtGui.QIcon())
            button.setText(fallback)
            font = button.font()
            font.setPointSize(14)
            button.setFont(font)
        else:
            button.setText("")
            button.setIcon(icon)
            button.setIconSize(QtCore.QSize(18, 18))

    def _update_security_indicator(self, url: str) -> None:
        if not hasattr(self, "security_icon"):
            return
        raw = str(url or "").strip()
        lowered = raw.lower()
        if not raw or lowered == "about:blank":
            self.security_icon.setText("")
            self.security_icon.setToolTip("")
            self.security_icon.setVisible(False)
            return
        self.security_icon.setVisible(True)
        if lowered.startswith("https://"):
            self.security_icon.setText("🔒")
            self.security_icon.setToolTip("Connection is secure (HTTPS)")
        elif lowered.startswith("http://"):
            self.security_icon.setText("⚠")
            self.security_icon.setToolTip("Connection is not secure (HTTP)")
        elif lowered.startswith("file://") or _resolve_existing_local_file(raw):
            self.security_icon.setText("📄")
            self.security_icon.setToolTip("Local file")
        else:
            self.security_icon.setText("ℹ")
            self.security_icon.setToolTip("Page information")

    def _update_reload_button_state(self) -> None:
        if not hasattr(self, "reload_button"):
            return
        if self._is_loading:
            self.reload_button.setToolTip("Stop loading this page (Esc)")
            self._apply_nav_icon(self.reload_button, "process-stop", "⏹")
        else:
            self.reload_button.setToolTip("Reload this page (Ctrl+R)")
            self._apply_nav_icon(self.reload_button, "view-refresh", "↻")

    def _update_nav_buttons(self) -> None:
        """Update navigation button states based on history and current page."""
        if self._web_view is not None:
            self.back_button.setEnabled(self._web_view.history().canGoBack())
            self.forward_button.setEnabled(self._web_view.history().canGoForward())

        url = str(self._current_url or "").strip()
        has_page = bool(url) and url.lower() != "about:blank"
        if hasattr(self, "save_pdf_button"):
            self.save_pdf_button.setVisible(has_page)
            self.save_pdf_button.setEnabled(has_page and (not self._save_in_progress))

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        if not _WEBENGINE_AVAILABLE:
            placeholder = QtWidgets.QLabel(
                "Qt WebEngine is unavailable. Embedded browser is disabled.", self
            )
            placeholder.setAlignment(QtCore.Qt.AlignCenter)
            placeholder.setWordWrap(True)
            root.addWidget(placeholder, 1)
            return

        # Theme-aware browser toolbar using Qt palette roles so light and dark
        # themes stay legible without hardcoded light-only backgrounds.
        toolbar = QtWidgets.QWidget(self)
        toolbar.setObjectName("webViewerToolbar")
        toolbar_layout = QtWidgets.QHBoxLayout(toolbar)
        toolbar_layout.setContentsMargins(8, 4, 8, 4)
        toolbar_layout.setSpacing(4)

        nav_button_style = """
            QToolButton {
                background-color: transparent;
                border: none;
                border-radius: 4px;
                padding: 4px;
                color: palette(window-text);
            }
            QToolButton:hover {
                background-color: palette(midlight);
            }
            QToolButton:pressed {
                background-color: palette(mid);
            }
            QToolButton:disabled {
                color: palette(mid);
            }
        """

        self.back_button = QtWidgets.QToolButton(toolbar)
        self.back_button.setToolTip("Go back (Alt+Left)")
        self.back_button.setEnabled(False)
        self._apply_nav_icon(self.back_button, "go-previous", "←")
        self.back_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.back_button)

        self.forward_button = QtWidgets.QToolButton(toolbar)
        self.forward_button.setToolTip("Go forward (Alt+Right)")
        self.forward_button.setEnabled(False)
        self._apply_nav_icon(self.forward_button, "go-next", "→")
        self.forward_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.forward_button)

        self.reload_button = QtWidgets.QToolButton(toolbar)
        self.reload_button.setStyleSheet(nav_button_style)
        self._update_reload_button_state()
        toolbar_layout.addWidget(self.reload_button)

        self.url_edit = QtWidgets.QLineEdit(toolbar)
        self.url_edit.setPlaceholderText("Search or enter URL (Ctrl+L)")
        self.url_edit.setObjectName("webViewerUrlEdit")
        self.url_edit.setClearButtonEnabled(True)
        address_bar_style = """
            QLineEdit {
                background-color: palette(alternate-base);
                border: 1px solid palette(mid);
                border-radius: 8px;
                padding: 6px 12px;
                font-size: 13px;
                color: palette(text);
            }
            QLineEdit:focus {
                background-color: palette(base);
                border: 2px solid palette(highlight);
                padding: 5px 11px;
            }
        """
        self.url_edit.setStyleSheet(address_bar_style)
        toolbar_layout.addWidget(self.url_edit, 1)

        self.security_icon = QtWidgets.QLabel(toolbar)
        self.security_icon.setStyleSheet("padding: 2px;")
        self.security_icon.setVisible(False)
        toolbar_layout.addWidget(self.security_icon)

        self.find_button = QtWidgets.QToolButton(toolbar)
        self.find_button.setToolTip("Find in page (Ctrl+F)")
        self._apply_nav_icon(self.find_button, "edit-find", "🔍")
        self.find_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.find_button)

        self.open_in_browser_button = QtWidgets.QToolButton(toolbar)
        self.open_in_browser_button.setToolTip("Open in default browser")
        self._apply_nav_icon(self.open_in_browser_button, "external-browser", "↗")
        self.open_in_browser_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.open_in_browser_button)

        self.save_pdf_button = QtWidgets.QToolButton(toolbar)
        self.save_pdf_button.setToolTip("Save current PDF/HTML content to workspace")
        self._apply_nav_icon(self.save_pdf_button, "document-save", "📥")
        self.save_pdf_button.setStyleSheet(nav_button_style)
        self.save_pdf_button.setVisible(False)
        toolbar_layout.addWidget(self.save_pdf_button)

        self.close_button = QtWidgets.QToolButton(toolbar)
        self.close_button.setToolTip("Close this tab")
        self._apply_nav_icon(self.close_button, "window-close", "✕")
        self.close_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.close_button)

        root.addWidget(toolbar, 0)

        # Thin page-load progress bar directly below the navigation toolbar.
        self.load_progress_bar = QtWidgets.QProgressBar(self)
        self.load_progress_bar.setObjectName("webViewerLoadProgress")
        self.load_progress_bar.setTextVisible(False)
        self.load_progress_bar.setRange(0, 100)
        self.load_progress_bar.setValue(0)
        self.load_progress_bar.setFixedHeight(3)
        self.load_progress_bar.setStyleSheet(
            """
            QProgressBar {
                border: none;
                background: transparent;
            }
            QProgressBar::chunk {
                background-color: palette(highlight);
            }
            """
        )
        self.load_progress_bar.setVisible(False)
        root.addWidget(self.load_progress_bar, 0)

        # Inline Find-in-Page bar (opened on demand with Ctrl+F).
        self.find_bar = QtWidgets.QWidget(self)
        self.find_bar.setObjectName("webViewerFindBar")
        find_layout = QtWidgets.QHBoxLayout(self.find_bar)
        find_layout.setContentsMargins(8, 4, 8, 4)
        find_layout.setSpacing(4)

        self.find_input = QtWidgets.QLineEdit(self.find_bar)
        self.find_input.setObjectName("webViewerFindInput")
        self.find_input.setPlaceholderText("Find in page…")
        self.find_input.setClearButtonEnabled(True)
        find_layout.addWidget(self.find_input, 1)

        self.find_prev_button = QtWidgets.QToolButton(self.find_bar)
        self.find_prev_button.setToolTip("Previous match (Shift+Enter)")
        self._apply_nav_icon(self.find_prev_button, "go-up", "↑")
        self.find_prev_button.setStyleSheet(nav_button_style)
        find_layout.addWidget(self.find_prev_button)

        self.find_next_button = QtWidgets.QToolButton(self.find_bar)
        self.find_next_button.setToolTip("Next match (Enter)")
        self._apply_nav_icon(self.find_next_button, "go-down", "↓")
        self.find_next_button.setStyleSheet(nav_button_style)
        find_layout.addWidget(self.find_next_button)

        self.find_close_button = QtWidgets.QToolButton(self.find_bar)
        self.find_close_button.setToolTip("Close find bar (Esc)")
        self._apply_nav_icon(self.find_close_button, "window-close", "✕")
        self.find_close_button.setStyleSheet(nav_button_style)
        find_layout.addWidget(self.find_close_button)

        self.find_bar.setVisible(False)
        root.addWidget(self.find_bar, 0)

        self._web_view = QtWebEngineWidgets.QWebEngineView(self)
        try:
            self._web_profile = _create_ephemeral_web_profile(self._web_view)
            if self._web_profile is not None:
                self._configure_web_profile_guards(self._web_profile)
                self._web_view.setPage(
                    _AnnolidWebEnginePage(
                        self._web_view,
                        profile=self._web_profile,
                        open_url_callback=self._open_url_from_page,
                    )
                )
            else:
                self._web_view.setPage(
                    _AnnolidWebEnginePage(
                        self._web_view,
                        open_url_callback=self._open_url_from_page,
                    )
                )
        except (RuntimeError, TypeError, ValueError, AttributeError):
            logger.debug(
                "Failed configuring custom ephemeral QtWebEngine page", exc_info=True
            )
        # Enable Chromium built-in PDF viewer and apply restrictive WebEngine defaults.
        try:
            settings = self._web_view.settings()
            settings_cls = QtWebEngineWidgets.QWebEngineSettings
            attr_enum = getattr(settings_cls, "WebAttribute", settings_cls)

            def _set_web_attr(attr_name: str, enabled: bool) -> None:
                attr = getattr(settings_cls, attr_name, None)
                if attr is None:
                    attr = getattr(attr_enum, attr_name, None)
                if attr is not None:
                    settings.setAttribute(attr, enabled)

            _set_web_attr("PluginsEnabled", True)
            _set_web_attr("PdfViewerEnabled", True)
            _set_web_attr("LocalContentCanAccessRemoteUrls", False)
            _set_web_attr("LocalContentCanAccessFileUrls", False)
            _set_web_attr("JavascriptCanAccessClipboard", False)
            _set_web_attr("AllowRunningInsecureContent", False)
            _set_web_attr("AllowGeolocationOnInsecureOrigins", False)
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed applying restrictive QtWebEngine settings", exc_info=True
            )
        root.addWidget(self._web_view, 1)

        self.back_button.clicked.connect(self._go_back)
        self.forward_button.clicked.connect(self._go_forward)
        self.reload_button.clicked.connect(self._on_reload_or_stop_clicked)
        self.url_edit.returnPressed.connect(self._on_url_entered)
        self.find_button.clicked.connect(self._show_find_bar)
        self.open_in_browser_button.clicked.connect(self.open_current_in_browser)
        self.save_pdf_button.clicked.connect(self._on_save_current_clicked)
        self.close_button.clicked.connect(self.close_requested.emit)
        self.find_input.textChanged.connect(lambda _text: self._find_in_page())
        self.find_input.returnPressed.connect(
            lambda: self._find_in_page(backward=False)
        )
        self.find_next_button.clicked.connect(
            lambda: self._find_in_page(backward=False)
        )
        self.find_prev_button.clicked.connect(lambda: self._find_in_page(backward=True))
        self.find_close_button.clicked.connect(self._hide_find_bar)
        self._web_view.urlChanged.connect(self._on_url_changed)
        self._web_view.loadStarted.connect(self._on_load_started)
        self._web_view.loadProgress.connect(self._on_load_progress)
        self._web_view.loadFinished.connect(self._on_load_finished)
        self._web_view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self._web_view.customContextMenuRequested.connect(self._show_context_menu)
        self._setup_shortcuts()

    def _configure_web_profile_guards(self, profile: QtCore.QObject) -> None:
        """Attach SSRF subresource interceptor and drive-by download blocker."""
        try:
            from qtpy import QtWebEngineCore  # type: ignore

            interceptor_cls = build_annolid_request_interceptor_class(QtWebEngineCore)
            set_interceptor = getattr(profile, "setUrlRequestInterceptor", None)
            if interceptor_cls is not None and callable(set_interceptor):
                interceptor = interceptor_cls(self)
                set_interceptor(interceptor)
                self._request_interceptor = interceptor
        except Exception:
            logger.debug(
                "Failed installing QtWebEngine URL request interceptor",
                exc_info=True,
            )
        try:
            download_signal = getattr(profile, "downloadRequested", None)
            if download_signal is not None and hasattr(download_signal, "connect"):
                download_signal.connect(self._on_download_requested)
        except Exception:
            logger.debug(
                "Failed connecting QtWebEngine downloadRequested guard",
                exc_info=True,
            )

    def _on_download_requested(self, download_item: object) -> None:
        """Cancel unsolicited drive-by browser downloads and notify the user."""
        file_name = ""
        with contextlib.suppress(Exception):
            suggested = getattr(download_item, "suggestedFileName", None)
            if callable(suggested):
                file_name = str(suggested() or "").strip()
        cancel_fn = getattr(download_item, "cancel", None)
        if callable(cancel_fn):
            with contextlib.suppress(Exception):
                cancel_fn()
        label = f" ({file_name})" if file_name else ""
        self.status_changed.emit(
            f"Blocked automatic download{label}. Use Save to download PDFs or pages safely."
        )

    def _open_url_from_page(self, url: str) -> None:
        target = str(url or "").strip()
        if not target:
            return
        parsed = urllib.parse.urlparse(target)
        if str(parsed.scheme or "").strip().lower() not in {"http", "https"}:
            return
        if not _should_allow_webengine_navigation(
            target,
            current_url=str(self._current_url or "").strip(),
            is_user_typed=False,
            is_main_frame=True,
        ):
            self.status_changed.emit("Blocked unsafe popup navigation.")
            return
        self.load_url(target)

    def _set_loaded_source_url(self, source_url: str) -> None:
        value = str(source_url or "").strip()
        self._current_url = value
        self._source_url = value
        self.url_edit.setText(value)
        self._update_security_indicator(value)
        self._update_nav_buttons()

    def _load_markdown_source(self, path: Path) -> bool:
        if self._web_view is None:
            return False
        try:
            markdown_text = path.read_text(encoding="utf-8")
        except Exception as exc:
            self.status_changed.emit(f"Failed to read markdown: {exc}")
            return False

        html_text = _build_local_markdown_view_html(
            source_path=path,
            markdown_text=markdown_text,
        )
        try:
            base_url = QtCore.QUrl.fromLocalFile(
                str(path.expanduser().resolve().parent)
            )
            page = self._web_view.page()
            if page is not None and hasattr(page, "setHtml"):
                page.setHtml(html_text, base_url)
            else:
                self._web_view.setHtml(html_text, base_url)
            self._set_loaded_source_url(str(path.resolve()))
            return True
        except Exception as exc:
            self.status_changed.emit(f"Failed to render markdown: {exc}")
            return False

    def _go_back(self) -> None:
        if self._web_view is None:
            return
        history = self._web_view.history()
        if history.canGoBack():
            self._web_view.back()
            safe_single_shot(self, 0, self._update_nav_buttons)
            return
        self.status_changed.emit("No previous page.")
        self._update_nav_buttons()

    def _go_forward(self) -> None:
        if self._web_view is None:
            return
        history = self._web_view.history()
        if history.canGoForward():
            self._web_view.forward()
            safe_single_shot(self, 0, self._update_nav_buttons)
            return
        self.status_changed.emit("No next page.")
        self._update_nav_buttons()

    def _reload_page(self) -> None:
        if self._web_view is None:
            return
        self._web_view.reload()
        safe_single_shot(self, 0, self._update_nav_buttons)

    def _stop_loading(self) -> None:
        if self._web_view is None:
            return
        with contextlib.suppress(Exception):
            self._web_view.stop()
        self._is_loading = False
        self._load_progress = 0
        if hasattr(self, "load_progress_bar"):
            self.load_progress_bar.setVisible(False)
            self.load_progress_bar.setValue(0)
        self._update_reload_button_state()
        self.status_changed.emit("Stopped loading.")

    def _on_reload_or_stop_clicked(self) -> None:
        if self._is_loading:
            self._stop_loading()
        else:
            self._reload_page()

    def _focus_url_bar(self) -> None:
        if hasattr(self, "url_edit"):
            self.url_edit.setFocus()
            self.url_edit.selectAll()

    def _show_find_bar(self) -> None:
        if not hasattr(self, "find_bar"):
            return
        self.find_bar.setVisible(True)
        self.find_input.setFocus()
        self.find_input.selectAll()

    def _hide_find_bar(self) -> None:
        if hasattr(self, "find_bar"):
            self.find_bar.setVisible(False)
        if self._web_view is not None:
            with contextlib.suppress(Exception):
                self._web_view.findText("")
            with contextlib.suppress(Exception):
                self._web_view.setFocus()

    def _find_in_page(self, *, backward: bool = False) -> None:
        if self._web_view is None or not hasattr(self, "find_input"):
            return
        query = str(self.find_input.text() or "")
        if not query:
            with contextlib.suppress(Exception):
                self._web_view.findText("")
            return
        flags = None
        if backward and QtWebEngineWidgets is not None:
            page_cls = getattr(QtWebEngineWidgets, "QWebEnginePage", None)
            flag_enum = getattr(page_cls, "FindFlag", page_cls)
            flags = getattr(
                flag_enum,
                "FindBackward",
                getattr(page_cls, "FindBackward", None),
            )
        with contextlib.suppress(Exception):
            if flags is not None:
                self._web_view.findText(query, flags)
            else:
                self._web_view.findText(query)

    def _handle_escape_shortcut(self) -> None:
        if hasattr(self, "find_bar") and self.find_bar.isVisible():
            self._hide_find_bar()
            return
        if self._is_loading:
            self._stop_loading()

    def _setup_shortcuts(self) -> None:
        if self._web_view is None:
            return

        def _add_shortcut(sequence: QtGui.QKeySequence, callback) -> None:
            shortcut = QtWidgets.QShortcut(sequence, self)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

        _add_shortcut(QtGui.QKeySequence.ZoomIn, self._zoom_in)
        _add_shortcut(QtGui.QKeySequence.ZoomOut, self._zoom_out)
        _add_shortcut(QtGui.QKeySequence("Ctrl+="), self._zoom_in)
        _add_shortcut(QtGui.QKeySequence("Meta+="), self._zoom_in)
        _add_shortcut(QtGui.QKeySequence("Ctrl+0"), self._reset_zoom)
        _add_shortcut(QtGui.QKeySequence("Meta+0"), self._reset_zoom)
        _add_shortcut(QtGui.QKeySequence.Find, self._show_find_bar)
        _add_shortcut(QtGui.QKeySequence("Ctrl+L"), self._focus_url_bar)
        _add_shortcut(QtGui.QKeySequence("Meta+L"), self._focus_url_bar)
        _add_shortcut(QtGui.QKeySequence("Ctrl+R"), self._reload_page)
        _add_shortcut(QtGui.QKeySequence("F5"), self._reload_page)
        _add_shortcut(QtGui.QKeySequence("Alt+Left"), self._go_back)
        _add_shortcut(QtGui.QKeySequence("Alt+Right"), self._go_forward)
        _add_shortcut(QtGui.QKeySequence("Escape"), self._handle_escape_shortcut)

    def _adjust_zoom(self, delta: float) -> None:
        if self._web_view is None:
            return
        current = float(self._web_view.zoomFactor())
        next_zoom = max(self._ZOOM_MIN, min(self._ZOOM_MAX, current + delta))
        if abs(next_zoom - current) < 1e-9:
            return
        self._web_view.setZoomFactor(next_zoom)
        self.status_changed.emit(f"Zoom: {int(round(next_zoom * 100))}%")

    def _zoom_in(self) -> None:
        self._adjust_zoom(self._ZOOM_STEP)

    def _zoom_out(self) -> None:
        self._adjust_zoom(-self._ZOOM_STEP)

    def _reset_zoom(self) -> None:
        if self._web_view is None:
            return
        self._web_view.setZoomFactor(1.0)
        self.status_changed.emit("Zoom: 100%")

    def _normalize_url(self, url: str) -> QtCore.QUrl:
        value = str(url or "").strip()
        if not value or "\x00" in value:
            return QtCore.QUrl()
        if value.lower() == "about:blank":
            return QtCore.QUrl("about:blank")
        try:
            local_path = Path(value).expanduser()
            if local_path.exists() and local_path.is_file():
                return QtCore.QUrl.fromLocalFile(str(local_path.resolve()))
        except (OSError, ValueError):
            pass
        if "://" not in value:
            value = f"https://{value}"
        parsed = QtCore.QUrl(value)
        scheme = parsed.scheme().lower()
        if scheme not in {"http", "https", "file"}:
            return QtCore.QUrl()
        if scheme in {"http", "https"} and not str(parsed.host() or "").strip():
            return QtCore.QUrl()
        return parsed

    def load_url(self, url: str) -> bool:
        if self._web_view is None:
            return False
        value = str(url or "").strip()
        if not value or "\x00" in value:
            return False
        local_path = _resolve_existing_local_file(value)
        if local_path is not None:
            if _is_local_markdown_path(local_path):
                return self._load_markdown_source(local_path)
            parsed = QtCore.QUrl.fromLocalFile(str(local_path))
            self._current_url = parsed.toString()
            self._source_url = ""
            self.url_edit.setText(self._current_url)
            self._update_security_indicator(self._current_url)
            self._update_nav_buttons()
            self._web_view.setUrl(parsed)
            return True
        parsed = self._normalize_url(value)
        if not parsed.isValid() or parsed.isEmpty():
            return False
        target = parsed.toString()
        if not _should_allow_webengine_navigation(
            target,
            current_url=str(self._current_url or "").strip(),
            is_user_typed=True,
            is_main_frame=True,
        ):
            self.status_changed.emit("Blocked unsafe navigation URL.")
            return False
        self._current_url = target
        self._source_url = ""
        self.url_edit.setText(self._current_url)
        self._update_security_indicator(self._current_url)
        self._update_nav_buttons()
        self._web_view.setUrl(parsed)
        return True

    def open_current_in_browser(self) -> None:
        target = (
            str(self.url_edit.text() or "").strip()
            or self._source_url
            or self._current_url
        )
        parsed = self._normalize_url(target)
        if not parsed.isValid() or parsed.isEmpty():
            self.status_changed.emit("Invalid URL.")
            return
        target_str = str(parsed.toString() or "").strip()
        if not _is_safe_external_browser_url(target_str, allow_local_docs=True):
            self.status_changed.emit("Blocked unsafe URL for external browser.")
            return
        QtGui.QDesktopServices.openUrl(parsed)
        self.status_changed.emit(f"Opened in system browser: {target_str}")

    def _current_target_url(self) -> str:
        return (
            str(self.url_edit.text() or "").strip()
            or str(self._source_url or "").strip()
            or str(self._current_url or "").strip()
        )

    def _build_html_output_path(self, source_url: str) -> Path:
        output_dir = get_agent_workspace_path() / "downloads" / "web_pages"
        output_dir.mkdir(parents=True, exist_ok=True)
        parsed = urllib.parse.urlparse(str(source_url or "").strip())
        name = Path(urllib.parse.unquote(parsed.path or "")).name
        stem = Path(name).stem if name else ""
        return _build_unique_output_path(output_dir, stem, ".html", default_stem="page")

    def _build_pdf_output_path(self, source_url: str) -> Path:
        output_dir = get_agent_workspace_path() / "downloads"
        output_dir.mkdir(parents=True, exist_ok=True)
        parsed = urllib.parse.urlparse(str(source_url or "").strip())
        name = Path(urllib.parse.unquote(parsed.path or "")).name
        stem = Path(name).stem if name else ""
        if not stem:
            page = self._web_view.page() if self._web_view is not None else None
            title = ""
            if page is not None:
                with contextlib.suppress(Exception):
                    title = str(page.title() or "").strip()
            stem = title or "download"
        return _build_unique_output_path(
            output_dir, stem, ".pdf", default_stem="download"
        )

    def _start_pdf_download(self, *, source_url: str, download_url: str) -> dict:
        output_dir = get_agent_workspace_path() / "downloads"
        self._save_in_progress = True
        self._pending_save_download_url = str(download_url or "").strip()
        if hasattr(self, "save_pdf_button"):
            self.save_pdf_button.setEnabled(False)
        self.status_changed.emit("Downloading PDF…")
        self._thread_pool.start(
            _SavePdfTask(
                self,
                source_url=source_url,
                download_url=download_url,
                output_dir=output_dir,
            )
        )
        return {
            "ok": True,
            "queued": True,
            "kind": "pdf",
            "mode": "download",
            "source_url": source_url,
            "download_url": download_url,
        }

    def _try_save_pdf_from_viewer(
        self, *, source_url: str, download_url: str
    ) -> dict | None:
        if not self._is_inline_pdf_context() or self._web_view is None:
            return None
        page = self._web_view.page()
        if page is None or not hasattr(page, "printToPdf"):
            return None
        signal = getattr(page, "pdfPrintingFinished", None)
        if signal is None or not hasattr(signal, "connect"):
            return None

        output_path = self._build_pdf_output_path(download_url or source_url)
        output_text = str(output_path)
        self._save_in_progress = True
        self._pending_save_download_url = str(download_url or "").strip()
        if hasattr(self, "save_pdf_button"):
            self.save_pdf_button.setEnabled(False)
        self.status_changed.emit("Saving rendered PDF from viewer…")

        disconnected = False
        watchdog = QtCore.QTimer(self)
        watchdog.setSingleShot(True)

        def _cleanup_viewer_print() -> None:
            nonlocal disconnected
            if not disconnected:
                disconnected = True
                if hasattr(signal, "disconnect"):
                    with contextlib.suppress(Exception):
                        signal.disconnect(_on_finished)
            if hasattr(self, "_active_timers"):
                self._active_timers.discard(watchdog)
            with contextlib.suppress(Exception):
                watchdog.stop()
                watchdog.deleteLater()

        def _fallback_to_download(notice: str) -> None:
            self._save_in_progress = False
            self._pending_save_download_url = ""
            if hasattr(self, "save_pdf_button"):
                self.save_pdf_button.setEnabled(True)
            self.status_changed.emit(notice)
            self._start_pdf_download(source_url=source_url, download_url=download_url)

        def _on_finished(file_path: str, success: bool) -> None:
            if disconnected:
                return
            _cleanup_viewer_print()
            if self._closing:
                self._save_in_progress = False
                self._pending_save_download_url = ""
                return
            saved = str(file_path or output_text).strip()
            if success and saved and Path(saved).exists():
                self._on_pdf_saved_from_web(
                    saved,
                    f"Saved PDF: {Path(saved).name}",
                    "",
                    download_url,
                )
                return
            _fallback_to_download(
                "Viewer save failed; falling back to direct download."
            )

        def _on_timeout() -> None:
            if disconnected:
                return
            _cleanup_viewer_print()
            if self._closing:
                self._save_in_progress = False
                self._pending_save_download_url = ""
                return
            _fallback_to_download(
                "Viewer PDF export timed out; falling back to direct download."
            )

        try:
            signal.connect(_on_finished)
            watchdog.timeout.connect(_on_timeout)
            if hasattr(self, "_active_timers"):
                self._active_timers.add(watchdog)
            watchdog.start(30_000)
            page.printToPdf(output_text)
        except Exception:
            _cleanup_viewer_print()
            self._save_in_progress = False
            self._pending_save_download_url = ""
            if hasattr(self, "save_pdf_button"):
                self.save_pdf_button.setEnabled(True)
            return None
        return {
            "ok": True,
            "queued": True,
            "kind": "pdf",
            "mode": "viewer",
            "source_url": source_url,
            "download_url": download_url,
            "output_path": output_text,
        }

    def _export_current_html(self, timeout_ms: int = 6000) -> tuple[str, str]:
        if self._closing or self._web_view is None:
            return "", "Embedded web view is unavailable."
        page = self._web_view.page()
        if page is None:
            return "", "Web page object is unavailable."
        loop = QtCore.QEventLoop(self)
        timer = QtCore.QTimer(self)
        timer.setSingleShot(True)
        state: dict[str, object] = {"done": False, "html": "", "error": ""}

        def _finish(html_text: object) -> None:
            if bool(state.get("done")):
                return
            state["done"] = True
            if self._closing or self._web_view is None:
                state["error"] = "Embedded web view was closed."
            else:
                state["html"] = str(html_text or "")
            if loop.isRunning():
                loop.quit()

        def _timeout() -> None:
            if bool(state.get("done")):
                return
            state["done"] = True
            state["error"] = "Timed out while extracting HTML."
            if loop.isRunning():
                loop.quit()

        timer.timeout.connect(_timeout)
        self._active_event_loops.add(loop)
        try:
            page.toHtml(_finish)
            timer.start(max(250, int(timeout_ms)))
            loop.exec_()
        finally:
            self._active_event_loops.discard(loop)
            timer.stop()
            timer.deleteLater()
            loop.deleteLater()
        error = str(state.get("error") or "").strip()
        html_text = str(state.get("html") or "")
        if error:
            return "", error
        if not html_text.strip():
            return "", "Current page has no HTML content to save."
        return html_text, ""

    def _save_current_html_snapshot(self, source_url: str) -> dict:
        html_text, error = self._export_current_html()
        if error:
            return {"ok": False, "error": error}
        output_path = self._build_html_output_path(source_url)
        try:
            atomic_write_text(output_path, html_text, encoding="utf-8")
        except Exception as exc:
            return {"ok": False, "error": f"Failed to save HTML: {exc}"}
        self._last_saved_path = str(output_path)
        self._last_saved_kind = "html"
        return {
            "ok": True,
            "saved_path": str(output_path),
            "kind": "html",
            "message": f"Saved HTML: {output_path.name}",
        }

    def _on_save_current_clicked(self) -> dict:
        target = (
            str(self.url_edit.text() or "").strip()
            or str(self._source_url or "").strip()
            or str(self._current_url or "").strip()
        )
        if self._save_in_progress:
            self.status_changed.emit("Save already in progress.")
            return {"ok": False, "error": "Save already in progress."}
        parsed = self._normalize_url(target)
        if not parsed.isValid() or parsed.isEmpty():
            self.status_changed.emit("Invalid URL.")
            return {"ok": False, "error": "Invalid URL."}

        source_url = parsed.toString()
        download_url = self._resolve_pdf_download_url(source_url)
        if not self._is_saveable_pdf_url(download_url):
            html_payload = self._save_current_html_snapshot(source_url)
            if not bool(html_payload.get("ok")):
                self.status_changed.emit(
                    str(html_payload.get("error") or "Failed to save HTML.")
                )
                return dict(html_payload)
            self.status_changed.emit(str(html_payload.get("message") or "Saved HTML."))
            return dict(html_payload)

        cached_path = str(self._saved_pdf_by_url.get(download_url) or "").strip()
        if cached_path and Path(cached_path).exists():
            self._last_saved_path = cached_path
            self._last_saved_kind = "pdf"
            host = self.window()
            open_pdf = getattr(host, "show_pdf_in_viewer", None)
            if callable(open_pdf):
                with contextlib.suppress(Exception):
                    open_pdf(cached_path)
            self.status_changed.emit(f"Saved PDF: {Path(cached_path).name}")
            return {
                "ok": True,
                "queued": False,
                "saved_path": cached_path,
                "kind": "pdf",
                "message": f"Saved PDF: {Path(cached_path).name}",
            }

        viewer_payload = self._try_save_pdf_from_viewer(
            source_url=source_url,
            download_url=download_url,
        )
        if isinstance(viewer_payload, dict) and bool(viewer_payload.get("ok")):
            return viewer_payload

        return self._start_pdf_download(
            source_url=source_url,
            download_url=download_url,
        )

    def save_current_page(self) -> dict:
        payload = self._on_save_current_clicked()
        if not isinstance(payload, dict):
            return {"ok": False, "error": "Save action returned invalid payload."}
        result = dict(payload)
        state = self.get_state()
        if "last_saved_path" not in result:
            result["last_saved_path"] = str(state.get("last_saved_path") or "")
        if "last_saved_kind" not in result:
            result["last_saved_kind"] = str(state.get("last_saved_kind") or "")
        if "queued" not in result:
            result["queued"] = bool(state.get("save_in_progress"))
        if "url" not in result:
            result["url"] = str(state.get("url") or "")
        return result

    # Backward-compatible alias for existing signal tests/callers.
    def _on_save_pdf_clicked(self) -> None:
        self._on_save_current_clicked()

    @QtCore.Slot(str, str, str)
    @QtCore.Slot(str, str, str, str)
    def _on_pdf_saved_from_web(
        self,
        saved_path: str,
        message: str,
        error: str,
        download_url: str = "",
    ) -> None:
        pending_url = str(
            download_url
            or getattr(self, "_pending_save_download_url", "")
            or self._current_target_url()
        ).strip()
        self._save_in_progress = False
        self._pending_save_download_url = ""
        if hasattr(self, "save_pdf_button"):
            self.save_pdf_button.setEnabled(True)
        if error:
            self.status_changed.emit(str(error))
            return
        if not saved_path:
            self.status_changed.emit("Failed to save PDF.")
            return
        resolved_source = self._resolve_pdf_download_url(pending_url)
        if resolved_source:
            self._saved_pdf_by_url[resolved_source] = str(saved_path)
        self._last_saved_path = str(saved_path)
        self._last_saved_kind = "pdf"

        host = self.window()
        open_pdf = getattr(host, "show_pdf_in_viewer", None)
        if callable(open_pdf):
            try:
                open_pdf(str(saved_path))
                self.status_changed.emit(message or "Saved PDF and opened in viewer.")
                return
            except Exception as exc:
                self.status_changed.emit(f"Saved PDF, but failed to open viewer: {exc}")
                return
        self.status_changed.emit(message or "Saved PDF.")

    def clear(self) -> None:
        if self._web_view is None:
            return
        self._current_url = ""
        self._source_url = ""
        self._is_loading = False
        self._load_progress = 0
        if hasattr(self, "load_progress_bar"):
            self.load_progress_bar.setVisible(False)
            self.load_progress_bar.setValue(0)
        if hasattr(self, "find_bar") and self.find_bar.isVisible():
            self.find_bar.setVisible(False)
        self.url_edit.clear()
        self._update_security_indicator("")
        self._update_reload_button_state()
        self._update_nav_buttons()
        self._web_view.setUrl(QtCore.QUrl("about:blank"))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Release WebEngine page/profile in deterministic order."""
        self._closing = True
        self._save_in_progress = False
        self._pending_save_download_url = ""
        self._is_loading = False
        if self._active_speak_token is not None:
            self._active_speak_token.cancelled = True
            with contextlib.suppress(Exception):
                from annolid.utils.audio_playback import stop_audio_playback

                stop_audio_playback()
        for active_timer in list(self._active_timers):
            with contextlib.suppress(Exception):
                active_timer.stop()
                active_timer.deleteLater()
        self._active_timers.clear()
        for active_loop in list(self._active_event_loops):
            with contextlib.suppress(Exception):
                if active_loop.isRunning():
                    active_loop.quit()
        self._active_event_loops.clear()
        try:
            view = self._web_view
            profile = self._web_profile
            self._web_view = None
            self._web_profile = None
            if profile is not None:
                with contextlib.suppress(Exception):
                    set_interceptor = getattr(profile, "setUrlRequestInterceptor", None)
                    if callable(set_interceptor):
                        set_interceptor(None)
                with contextlib.suppress(Exception):
                    download_signal = getattr(profile, "downloadRequested", None)
                    if download_signal is not None and hasattr(
                        download_signal, "disconnect"
                    ):
                        download_signal.disconnect(self._on_download_requested)
            self._request_interceptor = None
            release_webengine_view(view, profile)
        finally:
            super().closeEvent(event)

    def get_state(self) -> dict:
        if self._web_view is None:
            return {
                "ok": False,
                "webengine_available": bool(_WEBENGINE_AVAILABLE),
                "has_page": False,
                "url": "",
                "title": "",
                "loading": False,
                "load_progress": 0,
            }
        page = self._web_view.page()
        title = ""
        if page is not None:
            try:
                title = str(page.title() or "").strip()
            except Exception:
                title = ""
        current_url = ""
        try:
            current_url = str(self._web_view.url().toString() or "").strip()
        except Exception:
            current_url = str(self._current_url or "").strip()
        if not current_url:
            current_url = str(self._current_url or "").strip()
        has_page = bool(current_url) and current_url.lower() != "about:blank"
        return {
            "ok": True,
            "webengine_available": bool(_WEBENGINE_AVAILABLE),
            "has_page": bool(has_page),
            "url": str(self._source_url or current_url),
            "title": title,
            "loading": bool(self._is_loading),
            "load_progress": int(self._load_progress),
            "save_in_progress": bool(self._save_in_progress),
            "last_saved_path": str(self._last_saved_path or ""),
            "last_saved_kind": str(self._last_saved_kind or ""),
            "can_save": bool(has_page),
        }

    @staticmethod
    def _web_screenshot_dir() -> Path:
        return get_agent_workspace_path() / "screenshots" / "web"

    def capture_screenshot(self, max_width: int = 1600) -> dict:
        if self._web_view is None:
            return {"ok": False, "error": "Embedded web view is unavailable."}
        state = self.get_state()
        if not bool(state.get("has_page")):
            return {"ok": False, "error": "No active embedded web page to capture."}
        try:
            pixmap = self._web_view.grab()
        except Exception as exc:
            return {"ok": False, "error": f"Failed to grab web screenshot: {exc}"}
        if pixmap.isNull():
            return {"ok": False, "error": "Web screenshot returned empty image."}

        width_limit = max(320, min(int(max_width or 1600), 4096))
        if pixmap.width() > width_limit:
            pixmap = pixmap.scaledToWidth(
                width_limit,
                QtCore.Qt.SmoothTransformation,
            )

        screenshot_dir = self._web_screenshot_dir()
        try:
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(screenshot_dir, 0o700)
            _prune_stale_web_images(screenshot_dir, prefix="web_view_")
        except Exception as exc:
            return {"ok": False, "error": f"Failed to prepare screenshot dir: {exc}"}

        ts_ms = int(time.time() * 1000)
        file_name = f"web_view_{ts_ms}_{uuid.uuid4().hex[:8]}.png"
        image_path = screenshot_dir / file_name
        try:
            saved = bool(pixmap.save(str(image_path), "PNG"))
        except Exception as exc:
            return {"ok": False, "error": f"Failed to save screenshot: {exc}"}
        if not saved:
            return {"ok": False, "error": "Failed to save screenshot image."}
        with contextlib.suppress(OSError):
            os.chmod(image_path, 0o600)
        return {
            "ok": True,
            "image_path": str(image_path),
            "width": int(pixmap.width()),
            "height": int(pixmap.height()),
            "url": str(state.get("url") or ""),
            "title": str(state.get("title") or ""),
            "max_width": width_limit,
        }

    def describe_current_view(self, max_width: int = 1600) -> dict:
        payload = self.capture_screenshot(max_width=max_width)
        if not bool(payload.get("ok")):
            return payload
        image_path = str(payload.get("image_path") or "").strip()
        if not image_path:
            return {"ok": False, "error": "Screenshot path is unavailable."}
        ok, message = explain_image_with_annolid_bot(
            self,
            image_path,
            source_hint=str(self._current_url or "").strip(),
        )
        response = dict(payload)
        response["describe_ok"] = bool(ok)
        response["describe_message"] = str(message or "")
        if not ok:
            response["ok"] = False
            response["error"] = str(message or "Failed to request image description.")
            return response
        self.status_changed.emit(message or "Sent screenshot to Annolid Bot.")
        return response

    def _run_js_sync(self, script: str, *, timeout_ms: int = 5000) -> object:
        if self._closing or self._web_view is None:
            return {"error": "Embedded web view is unavailable."}
        if self._js_running:
            return {"error": "Another JavaScript task is already running."}
        page = self._web_view.page()
        if page is None:
            return {"error": "Web page object is unavailable."}

        self._js_running = True
        loop = QtCore.QEventLoop(self)
        timer = QtCore.QTimer(self)
        timer.setSingleShot(True)
        result: dict[str, object] = {"done": False, "value": None}

        def _finish(value: object) -> None:
            if bool(result.get("done")):
                return
            result["done"] = True
            if self._closing or self._web_view is None:
                result["value"] = {"error": "Embedded web view was closed."}
            else:
                result["value"] = value
            if loop.isRunning():
                loop.quit()

        timer.timeout.connect(lambda: _finish({"error": "JavaScript timed out."}))
        self._active_event_loops.add(loop)
        try:
            run_javascript_json(page, script, _finish)
            timer.start(max(100, int(timeout_ms)))
            loop.exec_()
        finally:
            self._active_event_loops.discard(loop)
            timer.stop()
            timer.deleteLater()
            loop.deleteLater()
            self._js_running = False
        return result.get("value")

    def get_page_text(self, max_chars: int = 8000) -> dict:
        if self._web_view is None:
            return {"ok": False, "error": "Embedded web view is unavailable."}

        limit = max(200, min(int(max_chars or 8000), 200000))
        payload = self._run_js_sync(build_page_text_script(limit))
        if not isinstance(payload, dict):
            return {"ok": False, "error": "Failed to read page text."}
        if payload.get("error"):
            return {"ok": False, "error": str(payload.get("error") or "")}
        text = str(payload.get("text") or "")
        js_truncated = bool(payload.get("truncated", False))
        py_truncated = len(text) > limit
        if py_truncated:
            text = text[:limit]
        return {
            "ok": True,
            "url": str(payload.get("url") or self._source_url or self._current_url),
            "title": str(payload.get("title") or ""),
            "text": text,
            "length": int(payload.get("length") or len(text)),
            "truncated": bool(js_truncated or py_truncated),
        }

    def click_selector(self, selector: str) -> dict:
        value = str(selector or "").strip()
        if not value:
            return {"ok": False, "error": "selector is required"}
        payload = self._run_js_sync(build_click_script(value))
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to click selector."}

    def type_selector(self, selector: str, text: str, submit: bool = False) -> dict:
        selector_value = str(selector or "").strip()
        if not selector_value:
            return {"ok": False, "error": "selector is required"}
        payload = self._run_js_sync(
            build_type_script(selector_value, str(text or ""), submit=bool(submit))
        )
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to type into selector."}

    def scroll_by(self, delta_y: int = 800) -> dict:
        payload = self._run_js_sync(build_scroll_script(int(delta_y or 0)))
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to scroll page."}

    def find_forms(self) -> dict:
        payload = self._run_js_sync(build_find_forms_script())
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to inspect forms."}

    def _on_url_entered(self) -> None:
        text = str(self.url_edit.text() or "").strip()
        resolved = _resolve_omnibox_input(text)
        if not resolved or not self.load_url(resolved):
            self.status_changed.emit("Invalid URL.")

    def _on_url_changed(self, url: QtCore.QUrl) -> None:
        text = url.toString()
        self._current_url = text
        if self._source_url and (not text or text == "about:blank"):
            self.url_edit.setText(self._source_url)
            self._update_security_indicator(self._source_url)
            self._update_nav_buttons()
            return
        self._source_url = ""
        self.url_edit.setText(text)
        self._update_security_indicator(text)
        self._update_nav_buttons()

    def _on_load_started(self) -> None:
        self._is_loading = True
        self._load_progress = 5
        if hasattr(self, "load_progress_bar"):
            self.load_progress_bar.setValue(5)
            self.load_progress_bar.setVisible(True)
        self._update_reload_button_state()
        safe_single_shot(self, 0, self._update_nav_buttons)

    def _on_load_progress(self, progress: int) -> None:
        clamped = max(0, min(100, int(progress or 0)))
        self._load_progress = clamped
        self._is_loading = 0 < clamped < 100
        if hasattr(self, "load_progress_bar"):
            self.load_progress_bar.setValue(clamped)
            self.load_progress_bar.setVisible(self._is_loading)
        self._update_reload_button_state()

    def _is_pdf_url(self, url: str) -> bool:
        return _helper_is_pdf_url(url)

    def _is_saveable_pdf_url(self, url: str) -> bool:
        return _helper_is_saveable_pdf_url(url)

    @staticmethod
    def _resolve_pdf_download_url(url: str) -> str:
        return _helper_resolve_pdf_download_url(url)

    def _on_load_finished(self, ok: bool) -> None:
        self._is_loading = False
        self._load_progress = 100 if ok else 0
        if hasattr(self, "load_progress_bar"):
            self.load_progress_bar.setVisible(False)
            self.load_progress_bar.setValue(0)
        self._update_reload_button_state()
        safe_single_shot(self, 0, self._update_nav_buttons)

        url = self._current_url
        if self._is_saveable_pdf_url(url):
            self.status_changed.emit(
                "PDF loaded. Use Save to download and open in Annolid PDF Viewer."
            )
            return

        if not ok:
            self.status_changed.emit("Failed to load page.")
            return

        self.status_changed.emit(f"Loaded: {url}")

    def _build_web_context_menu(self) -> QtWidgets.QMenu:
        if self._web_view is None:
            return QtWidgets.QMenu(self)
        page = self._web_view.page()
        try:
            if hasattr(page, "createStandardContextMenu"):
                menu = page.createStandardContextMenu()
                if menu is not None:
                    return menu
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed creating standard context menu from WebEngine page",
                exc_info=True,
            )
        try:
            if hasattr(self._web_view, "createStandardContextMenu"):
                menu = self._web_view.createStandardContextMenu()
                if menu is not None:
                    return menu
        except (RuntimeError, TypeError, AttributeError):
            logger.debug(
                "Failed creating standard context menu from WebEngine view",
                exc_info=True,
            )
        return QtWidgets.QMenu(self)

    def _is_inline_pdf_context(self) -> bool:
        return self._is_saveable_pdf_url(str(self._current_url or "").strip())

    def _resolve_context_selection(
        self,
        selected_text: str,
        callback,
        *,
        empty_message: str = "No selection detected.",
    ) -> None:
        cleaned = _clamp_text(selected_text, max_chars=_MAX_CONTEXT_MENU_TEXT_CHARS)
        if cleaned:
            callback(cleaned)
            return
        if not self._is_inline_pdf_context() or self._web_view is None:
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), empty_message, self)
            return
        try:
            clipboard = QtWidgets.QApplication.clipboard()
        except Exception:
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), empty_message, self)
            return

        original = clipboard.text()
        copy_action = getattr(
            getattr(QtWebEngineWidgets, "QWebEnginePage", None),
            "Copy",
            None,
        )
        if copy_action is None and _ensure_webengine_loaded():
            copy_action = getattr(
                getattr(QtWebEngineWidgets, "QWebEnginePage", None),
                "Copy",
                None,
            )
        if copy_action is None:
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), empty_message, self)
            return
        try:
            self._web_view.page().triggerAction(copy_action)
        except Exception:
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), empty_message, self)
            return

        def consume() -> None:
            text = _clamp_text(clipboard.text(), max_chars=_MAX_CONTEXT_MENU_TEXT_CHARS)
            try:
                if text and text != original:
                    callback(text)
                else:
                    QtWidgets.QToolTip.showText(
                        QtGui.QCursor.pos(),
                        empty_message,
                        self,
                    )
            finally:
                if original is not None:
                    clipboard.setText(original)

        safe_single_shot(self, 120, consume)

    @QtCore.Slot(QtCore.QPoint)
    def _show_context_menu(self, position: QtCore.QPoint) -> None:
        if self._web_view is None:
            return
        page = self._web_view.page()
        if page is None:
            return
        global_pos = self._web_view.mapToGlobal(position)

        def show_menu(selection: object) -> None:
            if self._closing or self._web_view is None:
                return
            payload = selection if isinstance(selection, dict) else {}
            selected_text = _clamp_text(
                payload.get("selectedText") if payload else "",
                max_chars=_MAX_CONTEXT_MENU_TEXT_CHARS,
            )
            if not selected_text:
                try:
                    selected_text = _clamp_text(
                        self._web_view.selectedText(),
                        max_chars=_MAX_CONTEXT_MENU_TEXT_CHARS,
                    )
                except Exception:
                    selected_text = ""
            image_src = _sanitize_context_menu_image_src(
                payload.get("imageSrc") if payload else ""
            )
            image_data_url = _sanitize_image_data_url(
                payload.get("imageDataUrl") if payload else ""
            )
            can_resolve_pdf_selection = self._is_inline_pdf_context()
            menu = self._build_web_context_menu()
            try:
                menu.insertSeparator(menu.actions()[0] if menu.actions() else None)

                lookup_action = QtWidgets.QAction("Look up in dictionary…", menu)
                lookup_action.setEnabled(
                    bool(self._extract_single_word(selected_text))
                    or can_resolve_pdf_selection
                )
                lookup_action.triggered.connect(
                    lambda: self._resolve_context_selection(
                        selected_text,
                        lambda text: self._request_dictionary_lookup(
                            text, global_pos=global_pos
                        ),
                        empty_message="Select exactly one word to look up.",
                    )
                )
                menu.insertAction(
                    menu.actions()[0] if menu.actions() else None, lookup_action
                )

                explain_action = QtWidgets.QAction("Explain with Annolid Bot", menu)
                explain_action.setEnabled(
                    bool(selected_text) or can_resolve_pdf_selection
                )
                explain_action.triggered.connect(
                    lambda: self._resolve_context_selection(
                        selected_text,
                        self._request_bot_explanation,
                    )
                )
                menu.insertAction(
                    menu.actions()[0] if menu.actions() else None, explain_action
                )

                bib_entries = self._extract_bibtex_entries(selected_text)
                add_citation_action = QtWidgets.QAction(
                    "Add Citation to BibTeX File", menu
                )
                add_citation_action.setEnabled(
                    bool(bib_entries) or can_resolve_pdf_selection
                )
                add_citation_action.triggered.connect(
                    lambda: self._resolve_context_selection(
                        selected_text,
                        self._add_selected_citation_to_bib,
                        empty_message="No selected citation text detected.",
                    )
                )
                menu.insertAction(
                    menu.actions()[0] if menu.actions() else None, add_citation_action
                )

                describe_image_action = QtWidgets.QAction(
                    "Describe image with Annolid Bot", menu
                )
                describe_image_action.setEnabled(bool(image_src or image_data_url))
                describe_image_action.triggered.connect(
                    lambda: self._request_bot_image_description(
                        image_src=image_src,
                        image_data_url=image_data_url,
                    )
                )
                menu.insertAction(
                    menu.actions()[0] if menu.actions() else None, describe_image_action
                )

                speak_action = QtWidgets.QAction("Speak selection", menu)
                speak_action.setEnabled(
                    (bool(selected_text) or can_resolve_pdf_selection)
                    and not self._speaking
                )
                speak_action.triggered.connect(
                    lambda: self._resolve_context_selection(
                        selected_text,
                        self._speak_selected_text,
                    )
                )
                menu.insertAction(
                    menu.actions()[0] if menu.actions() else None, speak_action
                )

                if self._speaking:
                    stop_action = QtWidgets.QAction("Stop speaking", menu)
                    stop_action.triggered.connect(self._cancel_speaking)
                    menu.insertAction(
                        menu.actions()[0] if menu.actions() else None, stop_action
                    )

                menu.exec_(global_pos)
            finally:
                with contextlib.suppress(RuntimeError, AttributeError):
                    menu.deleteLater()

        try:
            run_javascript_json(
                page,
                build_context_menu_hit_test_script(
                    position.x(),
                    position.y(),
                    max_image_pixels=_MAX_CONTEXT_MENU_IMAGE_PIXELS,
                    max_data_url_chars=_MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS,
                ),
                show_menu,
            )
        except Exception:
            show_menu(None)

    @staticmethod
    def _extract_single_word(text: str) -> str:
        return _extract_single_word(text)

    def _request_dictionary_lookup(
        self, selected_text: str, *, global_pos: Optional[QtCore.QPoint] = None
    ) -> None:
        word = self._extract_single_word(selected_text)
        if not word:
            QtWidgets.QToolTip.showText(
                QtGui.QCursor.pos(),
                "Select exactly one word to look up.",
                self,
            )
            return
        self._dictionary_lookup_id = uuid.uuid4().hex
        self._dictionary_popup_pos = global_pos
        QtWidgets.QToolTip.showText(
            QtGui.QCursor.pos(),
            f'Looking up "{word}"…',
            self,
        )
        self._thread_pool.start(
            DictionaryLookupTask(
                widget=self,
                request_id=self._dictionary_lookup_id,
                word=word,
            )
        )

    @QtCore.Slot(str, str, str, str)
    def _on_dictionary_lookup_finished(
        self,
        request_id: str,
        word: str,
        html: str,
        error: str,
    ) -> None:
        if request_id != self._dictionary_lookup_id:
            return
        self._show_dictionary_popup(
            word,
            html=html,
            error=error,
            global_pos=self._dictionary_popup_pos,
        )

    def _show_dictionary_popup(
        self,
        word: str,
        *,
        html: str = "",
        error: str = "",
        global_pos: Optional[QtCore.QPoint] = None,
    ) -> None:
        if self._active_dictionary_dialog is not None:
            with contextlib.suppress(Exception):
                self._active_dictionary_dialog.close()
            self._active_dictionary_dialog = None

        dialog = QtWidgets.QDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        dialog.setWindowTitle(f"Dictionary: {word}")
        dialog.setModal(False)
        dialog.resize(520, 420)

        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        view = QtWidgets.QTextBrowser(dialog)
        view.setOpenExternalLinks(False)
        view.setOpenLinks(False)
        view.anchorClicked.connect(self._open_safe_dictionary_link)
        if error:
            view.setPlainText(str(error))
        else:
            view.setHtml(html or "")
        layout.addWidget(view, 1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Close, parent=dialog
        )
        buttons.rejected.connect(dialog.close)
        buttons.accepted.connect(dialog.close)
        layout.addWidget(buttons, 0)

        anchor = global_pos if global_pos is not None else QtGui.QCursor.pos()
        with contextlib.suppress(Exception):
            dialog.move(anchor + QtCore.QPoint(12, 12))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._active_dictionary_dialog = dialog

    def _open_safe_dictionary_link(self, url: QtCore.QUrl) -> None:
        target = str(url.toString() if url is not None else "").strip()
        if not _is_safe_external_browser_url(target, allow_local_docs=False):
            self.status_changed.emit("Blocked unsafe external link in dictionary.")
            return
        QtGui.QDesktopServices.openUrl(url)

    def _request_bot_explanation(self, selected_text: str) -> None:
        ok, message = explain_selection_with_annolid_bot(
            self,
            selected_text,
            source_hint=str(self._current_url or "").strip(),
        )
        if message:
            self.status_changed.emit(message if ok else f"Explain failed: {message}")

    @staticmethod
    def _extract_bibtex_entries(selected_text: str) -> list[BibEntry]:
        text = str(selected_text or "").strip()
        if not text:
            return []
        try:
            return parse_bibtex(text)
        except Exception:
            return []

    @staticmethod
    def _default_citation_bib_path() -> Path:
        return get_agent_workspace_path() / "citations.bib"

    def _add_selected_citation_to_bib(self, selected_text: str) -> None:
        entries = self._extract_bibtex_entries(selected_text)
        if not entries:
            self.status_changed.emit("No valid BibTeX citation found in selected text.")
            return

        bib_path = self._default_citation_bib_path()
        try:
            existing = load_bibtex(bib_path)
            created = 0
            updated = 0
            for entry in entries:
                existing, is_created = upsert_entry(existing, entry)
                if is_created:
                    created += 1
                else:
                    updated += 1
            save_bibtex(bib_path, existing, sort_keys=True)
        except Exception as exc:
            self.status_changed.emit(f"Failed to save citation(s): {exc}")
            return

        if len(entries) == 1:
            action = "Added" if created == 1 else "Updated"
            self.status_changed.emit(
                f"{action} citation '{entries[0].key}' in {bib_path.name}."
            )
            return
        self.status_changed.emit(
            f"Saved {len(entries)} citation(s) to {bib_path.name} "
            f"({created} added, {updated} updated)."
        )

    @staticmethod
    def _decode_data_url(data_url: str) -> tuple[bytes, str]:
        return _decode_data_url(data_url)

    @staticmethod
    def _mime_to_suffix(mime: str) -> str:
        return _mime_to_suffix(mime)

    @staticmethod
    def _write_temp_image_bytes(raw: bytes, mime: str) -> tuple[str, str]:
        return _write_private_web_image(raw, mime)

    def _save_image_from_context(
        self, *, image_src: str, image_data_url: str
    ) -> tuple[str, str]:
        if image_data_url:
            raw, mime = _decode_data_url(image_data_url)
            if raw:
                if len(raw) > _MAX_CONTEXT_MENU_IMAGE_BYTES:
                    return "", "Selected image is too large to process safely."
                return WebViewerWidget._write_temp_image_bytes(raw, mime)

        src = str(image_src or "").strip()
        if not src:
            return "", "No image found at the clicked location."
        if src.startswith("data:"):
            raw, mime = _decode_data_url(_sanitize_image_data_url(src))
            if not raw:
                return "", "Failed to decode selected image data."
            if len(raw) > _MAX_CONTEXT_MENU_IMAGE_BYTES:
                return "", "Selected image is too large to process safely."
            return WebViewerWidget._write_temp_image_bytes(raw, mime)

        return _fetch_remote_context_image(
            src,
            urlopen_func=urllib.request.urlopen,
        )

    @QtCore.Slot(str, str, str, str)
    def _on_context_image_fetched(
        self,
        image_path: str,
        image_src: str,
        source_url: str,
        error: str,
    ) -> None:
        if error or not image_path:
            self.status_changed.emit(
                f"Describe image failed: {error or 'No image downloaded.'}"
            )
            return
        ok, message = explain_image_with_annolid_bot(
            self,
            image_path,
            source_hint=source_url or str(self._current_url or "").strip(),
            image_url=str(image_src or "").strip(),
        )
        if message:
            self.status_changed.emit(
                message if ok else f"Describe image failed: {message}"
            )

    def _request_bot_image_description(
        self, *, image_src: str = "", image_data_url: str = ""
    ) -> None:
        if image_data_url or str(image_src or "").strip().startswith("data:"):
            image_path, error = self._save_image_from_context(
                image_src=image_src,
                image_data_url=image_data_url,
            )
            self._on_context_image_fetched(
                image_path,
                str(image_src or "").strip(),
                str(self._current_url or "").strip(),
                error,
            )
            return

        src = str(image_src or "").strip()
        if not src:
            self.status_changed.emit(
                "Describe image failed: No image found at the clicked location."
            )
            return
        parsed = urllib.parse.urlparse(src)
        scheme = str(parsed.scheme or "").strip().lower()
        if scheme not in {"http", "https"}:
            self.status_changed.emit(
                f"Describe image failed: Unsupported image URL scheme: {scheme or 'unknown'}"
            )
            return

        self.status_changed.emit("Fetching image for Annolid Bot…")
        self._thread_pool.start(
            _FetchContextImageTask(
                self,
                image_src=src,
                source_url=str(self._current_url or "").strip(),
            )
        )

    def _speak_selected_text(self, text: str) -> None:
        cleaned = " ".join(str(text or "").strip().split())
        if not cleaned:
            self.status_changed.emit("No selected text to speak.")
            return
        if self._speaking:
            self.status_changed.emit("Already speaking. Use 'Stop speaking' first.")
            return

        settings = self._tts_settings_snapshot()
        token = _SpeakToken()
        self._active_speak_token = token
        self._speaking = True
        self.status_changed.emit("Speaking selected text…")
        self._thread_pool.start(_WebSpeakTask(self, cleaned, settings, token))

    def _cancel_speaking(self) -> None:
        if self._active_speak_token is not None:
            self._active_speak_token.cancelled = True
            with contextlib.suppress(Exception):
                from annolid.utils.audio_playback import stop_audio_playback

                stop_audio_playback()
            self.status_changed.emit("Stopping speech…")

    @staticmethod
    def _tts_settings_snapshot() -> Dict[str, object]:
        from annolid.utils.tts_settings import get_tts_settings_snapshot

        return get_tts_settings_snapshot()

    @QtCore.Slot(str)
    def _on_speak_status(self, message: str) -> None:
        text = str(message or "").strip()
        if text:
            self.status_changed.emit(text)

    @QtCore.Slot()
    def _on_speak_finished(self) -> None:
        self._speaking = False
        self._active_speak_token = None


__all__ = [
    "QtWebEngineWidgets",
    "WebViewerWidget",
    "_AnnolidWebEnginePage",
    "_FetchContextImageTask",
    "_LOCAL_MARKDOWN_SUFFIXES",
    "_MAX_CONTEXT_MENU_IMAGE_BYTES",
    "_MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS",
    "_MAX_CONTEXT_MENU_IMAGE_PIXELS",
    "_MAX_CONTEXT_MENU_IMAGE_URL_CHARS",
    "_MAX_CONTEXT_MENU_TEXT_CHARS",
    "_SavePdfTask",
    "_SpeakToken",
    "_THIRD_PARTY_AD_ANALYTICS_DOMAINS",
    "_WEBENGINE_AVAILABLE",
    "_WebSpeakTask",
    "_build_local_markdown_view_html",
    "_clamp_text",
    "_console_source_domain",
    "_create_ephemeral_web_profile",
    "_ensure_webengine_loaded",
    "_format_suppressed_console_summary",
    "_is_ignorable_js_console_message",
    "_is_local_markdown_path",
    "_is_third_party_ad_or_analytics_source",
    "_render_markdown_document",
    "_resolve_case_insensitive_local_file",
    "_resolve_existing_local_file",
    "_resolve_omnibox_input",
    "_sanitize_context_menu_image_src",
    "_sanitize_image_data_url",
]
