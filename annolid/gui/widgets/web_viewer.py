from __future__ import annotations

import contextlib
import json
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
from annolid.gui.widgets.web_viewer_helpers import (
    _LOCAL_MARKDOWN_SUFFIXES,
    _MAX_CONTEXT_MENU_IMAGE_BYTES,
    _MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS,
    _MAX_CONTEXT_MENU_IMAGE_PIXELS,
    _MAX_CONTEXT_MENU_IMAGE_URL_CHARS,
    _MAX_CONTEXT_MENU_TEXT_CHARS,
    _THIRD_PARTY_AD_ANALYTICS_DOMAINS,
    _build_local_markdown_view_html,
    _clamp_text,
    _console_source_domain,
    _decode_data_url,
    _extract_single_word,
    _format_suppressed_console_summary,
    _is_ignorable_js_console_message,
    _is_local_markdown_path,
    _is_pdf_url as _helper_is_pdf_url,
    _is_safe_external_browser_url,
    _is_saveable_pdf_url as _helper_is_saveable_pdf_url,
    _is_third_party_ad_or_analytics_source,
    _mime_to_suffix,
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
from annolid.utils.safe_http import (
    build_http_request,
    read_bounded,
    safe_urlopen,
)

try:
    from qtpy import QtWebEngineWidgets  # type: ignore

    _WEBENGINE_AVAILABLE = True
except Exception:
    QtWebEngineWidgets = None  # type: ignore
    _WEBENGINE_AVAILABLE = False

_AnnolidWebEnginePage = None


def _build_annolid_webengine_page_class():
    class _Page(QtWebEngineWidgets.QWebEnginePage):
        """Embedded browser page with compatibility helpers and noise filtering."""

        def __init__(
            self,
            parent: Optional[QtCore.QObject] = None,
            profile: Optional[QtCore.QObject] = None,
            open_url_callback=None,
        ) -> None:
            if profile is not None:
                try:
                    super().__init__(profile, parent)
                except Exception:
                    super().__init__(parent)
            else:
                super().__init__(parent)
            self._open_url_callback = open_url_callback
            self._console_seen: dict[str, int] = {}
            self._console_suppressed_by_domain: dict[str, int] = {}
            self._console_last_cleanup = time.monotonic()
            self._console_last_suppressed_emit = time.monotonic()
            self._install_compat_scripts()
            with contextlib.suppress(Exception):
                self.featurePermissionRequested.connect(
                    self._on_feature_permission_requested
                )

        def _on_feature_permission_requested(
            self,
            security_origin: QtCore.QUrl,
            feature: object,
        ) -> None:
            page_cls = QtWebEngineWidgets.QWebEnginePage
            policy_enum = getattr(page_cls, "PermissionPolicy", page_cls)
            denied_policy = getattr(
                policy_enum,
                "PermissionDeniedByUser",
                getattr(page_cls, "PermissionDeniedByUser", None),
            )
            if denied_policy is None:
                return
            with contextlib.suppress(Exception):
                self.setFeaturePermission(security_origin, feature, denied_policy)

        def acceptNavigationRequest(  # noqa: N802 - Qt override
            self,
            url: QtCore.QUrl,
            navigationType: "QtWebEngineWidgets.QWebEnginePage.NavigationType",
            isMainFrame: bool,
        ) -> bool:
            target = str(url.toString() if url is not None else "").strip()
            current_url = ""
            with contextlib.suppress(Exception):
                current_qurl = self.url()
                current_url = str(
                    current_qurl.toString() if current_qurl is not None else ""
                ).strip()
            page_cls = QtWebEngineWidgets.QWebEnginePage
            nav_enum = getattr(page_cls, "NavigationType", page_cls)
            typed_value = getattr(
                nav_enum,
                "NavigationTypeTyped",
                getattr(page_cls, "NavigationTypeTyped", None),
            )
            is_user_typed = bool(
                typed_value is not None and navigationType == typed_value
            )
            if not _should_allow_webengine_navigation(
                target,
                current_url=current_url,
                is_user_typed=is_user_typed,
                is_main_frame=bool(isMainFrame),
            ):
                logger.warning(
                    "QtWebEngine navigation blocked: %s (from %s)",
                    target,
                    current_url or "none",
                )
                return False
            return super().acceptNavigationRequest(url, navigationType, isMainFrame)

        def _install_compat_scripts(self) -> None:
            # Add minimal polyfills for older QtWebEngine Chromium builds.
            compat_js = r"""
(() => {
  // Polyfill crypto.randomUUID() for older Chromium builds used by QtWebEngine.
  try {
    const c = (typeof globalThis !== "undefined" && globalThis.crypto) ? globalThis.crypto : null;
    if (c && typeof c.getRandomValues === "function" && typeof c.randomUUID !== "function") {
      c.randomUUID = function randomUUID() {
        const bytes = new Uint8Array(16);
        c.getRandomValues(bytes);
        bytes[6] = (bytes[6] & 0x0f) | 0x40; // RFC 4122 version 4
        bytes[8] = (bytes[8] & 0x3f) | 0x80; // RFC 4122 variant
        const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
        return (
          hex.slice(0, 8) + "-" +
          hex.slice(8, 12) + "-" +
          hex.slice(12, 16) + "-" +
          hex.slice(16, 20) + "-" +
          hex.slice(20)
        );
      };
    }
  } catch (e) {}

  // Polyfill .at() used by modern bundles.
  const defineAt = (proto) => {
    if (!proto || Object.prototype.hasOwnProperty.call(proto, "at")) return;
    Object.defineProperty(proto, "at", {
      value: function at(index) {
        const len = this == null ? 0 : this.length >>> 0;
        if (!len) return undefined;
        let i = Number(index) || 0;
        if (Number.isNaN(i)) i = 0;
        if (i < 0) i += len;
        if (i < 0 || i >= len) return undefined;
        return this[i];
      },
      writable: true,
      enumerable: false,
      configurable: true
    });
  };
  try {
    defineAt(Array.prototype);
    defineAt(String.prototype);
    if (typeof Int8Array !== "undefined") defineAt(Int8Array.prototype);
    if (typeof Uint8Array !== "undefined") defineAt(Uint8Array.prototype);
    if (typeof Uint8ClampedArray !== "undefined") defineAt(Uint8ClampedArray.prototype);
    if (typeof Int16Array !== "undefined") defineAt(Int16Array.prototype);
    if (typeof Uint16Array !== "undefined") defineAt(Uint16Array.prototype);
    if (typeof Int32Array !== "undefined") defineAt(Int32Array.prototype);
    if (typeof Uint32Array !== "undefined") defineAt(Uint32Array.prototype);
    if (typeof Float32Array !== "undefined") defineAt(Float32Array.prototype);
    if (typeof Float64Array !== "undefined") defineAt(Float64Array.prototype);
    if (typeof BigInt64Array !== "undefined") defineAt(BigInt64Array.prototype);
    if (typeof BigUint64Array !== "undefined") defineAt(BigUint64Array.prototype);
  } catch (e) {}

  // Fallback for unsupported :modal selector in older selector engines.
  try {
    const proto = (typeof Element !== "undefined" && Element.prototype) ? Element.prototype : null;
    const nativeMatches = proto && (proto.matches || proto.msMatchesSelector || proto.webkitMatchesSelector);
    if (proto && typeof nativeMatches === "function" && !proto.__annolidModalCompatPatched) {
      Object.defineProperty(proto, "__annolidModalCompatPatched", {
        value: true, writable: false, enumerable: false, configurable: true
      });
      proto.matches = function patchedMatches(selector) {
        try {
          return nativeMatches.call(this, selector);
        } catch (err) {
          const raw = String(selector || "");
          if (!raw || raw.indexOf(":modal") < 0) throw err;
          const hasNotModal = /:not\(\s*:modal\s*\)/.test(raw);
          const sanitized = raw
            .replace(/:not\(\s*:modal\s*\)/g, "")
            .replace(/:modal\b/g, "")
            .trim();
          if (!sanitized) {
            return hasNotModal;
          }
          try {
            const base = !!nativeMatches.call(this, sanitized);
            if (!base) return false;
            // We cannot reliably detect top-layer modal state on older engines.
            // Treat :modal as false and :not(:modal) as true after base selector match.
            return hasNotModal;
          } catch (innerErr) {
            throw err;
          }
        }
      };
    }
  } catch (e) {}
})();
            """.strip()
            try:
                script = QtWebEngineWidgets.QWebEngineScript()
                script.setName("annolid_polyfills")
                script.setSourceCode(compat_js)
                script.setInjectionPoint(
                    QtWebEngineWidgets.QWebEngineScript.DocumentCreation
                )
                script.setWorldId(QtWebEngineWidgets.QWebEngineScript.MainWorld)
                script.setRunsOnSubFrames(True)
                self.scripts().insert(script)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed installing QtWebEngine compatibility polyfill script",
                    exc_info=True,
                )

        def createWindow(  # noqa: N802 - Qt override
            self,
            windowType: "QtWebEngineWidgets.QWebEnginePage.WebWindowType",
        ) -> "QtWebEngineWidgets.QWebEnginePage":
            del windowType
            try:
                page = _AnnolidWebEnginePage(
                    parent=self,
                    profile=self.profile(),
                    open_url_callback=self._open_url_callback,
                )
            except Exception:
                page = _AnnolidWebEnginePage(
                    parent=self,
                    open_url_callback=self._open_url_callback,
                )

            disposed = {"done": False}

            def _dispose_popup() -> None:
                if disposed["done"]:
                    return
                disposed["done"] = True
                with contextlib.suppress(Exception):
                    page.deleteLater()

            def _forward_url(url: QtCore.QUrl) -> None:
                if disposed["done"]:
                    return
                scheme = str(url.scheme() if url is not None else "").strip().lower()
                target = str(url.toString() if url is not None else "").strip()
                if not target or target.lower() == "about:blank":
                    return
                origin_url = ""
                with contextlib.suppress(Exception):
                    current_qurl = self.url()
                    origin_url = str(
                        current_qurl.toString() if current_qurl is not None else ""
                    ).strip()
                # Only forward safe http(s) popup navigations; prevent remote
                # pages from escalating popups to file://, metadata, or internal hosts.
                if scheme in {"http", "https"} and _should_allow_webengine_navigation(
                    target,
                    current_url=origin_url,
                    is_user_typed=False,
                    is_main_frame=True,
                ):
                    callback = getattr(self, "_open_url_callback", None)
                    if callable(callback):
                        with contextlib.suppress(Exception):
                            callback(target)
                from annolid.gui.qt_threads import safe_single_shot

                safe_single_shot(page, 0, _dispose_popup)

            with contextlib.suppress(Exception):
                page.urlChanged.connect(_forward_url)
            # Reap orphan blank popups if urlChanged never fires.
            with contextlib.suppress(Exception):
                from annolid.gui.qt_threads import safe_single_shot

                safe_single_shot(page, 5000, _dispose_popup)
            return page

        def _cleanup_console_seen(self) -> None:
            now = time.monotonic()
            if now - self._console_last_cleanup < 120:
                return
            if len(self._console_seen) > 500:
                self._console_seen.clear()
            if len(self._console_suppressed_by_domain) > 200:
                self._console_suppressed_by_domain.clear()
            self._console_last_cleanup = now

        def _record_suppressed_console_message(self, source_id: str) -> None:
            domain = _console_source_domain(source_id)
            self._console_suppressed_by_domain[domain] = (
                self._console_suppressed_by_domain.get(domain, 0) + 1
            )
            now = time.monotonic()
            total = sum(self._console_suppressed_by_domain.values())
            should_emit = total >= 50 or (
                total >= 10 and (now - self._console_last_suppressed_emit) >= 90
            )
            if not should_emit:
                return
            summary = _format_suppressed_console_summary(
                self._console_suppressed_by_domain
            )
            if summary:
                logger.info(
                    "QtWebEngine js: suppressed noisy console messages (top domains): %s",
                    summary,
                )
            self._console_suppressed_by_domain.clear()
            self._console_last_suppressed_emit = now

        def javaScriptConsoleMessage(  # noqa: N802 - Qt override
            self,
            level: "QtWebEngineWidgets.QWebEnginePage.JavaScriptConsoleMessageLevel",
            message: str,
            lineNumber: int,
            sourceID: str,
        ) -> None:
            msg = str(message or "").strip()
            if _is_ignorable_js_console_message(msg, sourceID):
                self._record_suppressed_console_message(sourceID)
                return

            self._cleanup_console_seen()
            count = self._console_seen.get(msg, 0) + 1
            self._console_seen[msg] = count
            if count > 3:
                if count == 4:
                    logger.info("QtWebEngine js: suppressing repeated message: %s", msg)
                return

            try:
                info_level = getattr(
                    QtWebEngineWidgets.QWebEnginePage, "InfoMessageLevel", None
                )
                warning_level = getattr(
                    QtWebEngineWidgets.QWebEnginePage, "WarningMessageLevel", None
                )
                if warning_level is not None and level == warning_level:
                    logger.warning(
                        "QtWebEngine js: %s (%s:%s)", msg, sourceID, lineNumber
                    )
                elif info_level is not None and level == info_level:
                    logger.info("QtWebEngine js: %s (%s:%s)", msg, sourceID, lineNumber)
                else:
                    logger.error(
                        "QtWebEngine js: %s (%s:%s)", msg, sourceID, lineNumber
                    )
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed logging QtWebEngine JS console message", exc_info=True
                )

    _Page.__name__ = "_AnnolidWebEnginePage"
    return _Page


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
    """Simple embedded browser for opening web pages inside the shared canvas stack."""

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
        self._thread_pool = QtCore.QThreadPool.globalInstance()
        self._save_in_progress = False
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
        self._shortcuts: list[QtWidgets.QShortcut] = []
        self._web_profile = None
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
            button.setText(fallback)
            font = button.font()
            font.setPointSize(14)
            button.setFont(font)
        else:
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

    def _update_nav_buttons(self) -> None:
        """Update navigation button states based on history."""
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

        # Create Chrome-style toolbar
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
                color: #5f6368;
            }
            QToolButton:hover {
                background-color: #e8eaed;
            }
            QToolButton:pressed {
                background-color: #dfe0e0;
            }
            QToolButton:disabled {
                color: #9aa0a6;
            }
        """

        self.back_button = QtWidgets.QToolButton(toolbar)
        self.back_button.setToolTip("Go back")
        self.back_button.setEnabled(False)
        self._apply_nav_icon(self.back_button, "go-previous", "←")
        self.back_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.back_button)

        self.forward_button = QtWidgets.QToolButton(toolbar)
        self.forward_button.setToolTip("Go forward")
        self.forward_button.setEnabled(False)
        self._apply_nav_icon(self.forward_button, "go-next", "→")
        self.forward_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.forward_button)

        self.reload_button = QtWidgets.QToolButton(toolbar)
        self.reload_button.setToolTip("Reload this page")
        self._apply_nav_icon(self.reload_button, "view-refresh", "↻")
        self.reload_button.setStyleSheet(nav_button_style)
        toolbar_layout.addWidget(self.reload_button)

        self.url_edit = QtWidgets.QLineEdit(toolbar)
        self.url_edit.setPlaceholderText("Search or enter URL")
        self.url_edit.setObjectName("webViewerUrlEdit")
        address_bar_style = """
            QLineEdit {
                background-color: #f1f3f4;
                border: none;
                border-radius: 8px;
                padding: 8px 12px;
                font-size: 13px;
                color: #202124;
            }
            QLineEdit:focus {
                background-color: #ffffff;
                border: 2px solid #4285f4;
                padding: 6px 10px;
            }
            QLineEdit:hover {
                background-color: #e8eaed;
            }
        """
        self.url_edit.setStyleSheet(address_bar_style)
        toolbar_layout.addWidget(self.url_edit, 1)

        self.security_icon = QtWidgets.QLabel(toolbar)
        self.security_icon.setStyleSheet("padding: 2px;")
        self.security_icon.setVisible(False)
        toolbar_layout.addWidget(self.security_icon)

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

        self._web_view = QtWebEngineWidgets.QWebEngineView(self)
        try:
            self._web_profile = _create_ephemeral_web_profile(self._web_view)
            if self._web_profile is not None:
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
        self.reload_button.clicked.connect(self._reload_page)
        self.url_edit.returnPressed.connect(self._on_url_entered)
        self.open_in_browser_button.clicked.connect(self.open_current_in_browser)
        self.save_pdf_button.clicked.connect(self._on_save_current_clicked)
        self.close_button.clicked.connect(self.close_requested.emit)
        self._web_view.urlChanged.connect(self._on_url_changed)
        self._web_view.loadFinished.connect(self._on_load_finished)
        self._web_view.loadStarted.connect(
            lambda: safe_single_shot(self, 0, self._update_nav_buttons)
        )
        self._web_view.loadFinished.connect(
            lambda _ok=False: safe_single_shot(self, 0, self._update_nav_buttons)
        )
        self._web_view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self._web_view.customContextMenuRequested.connect(self._show_context_menu)
        self._web_view.urlChanged.connect(self._update_nav_buttons)
        self._setup_shortcuts()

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
        if not value:
            return QtCore.QUrl()
        local_path = Path(value).expanduser()
        if local_path.exists() and local_path.is_file():
            return QtCore.QUrl.fromLocalFile(str(local_path.resolve()))
        if "://" not in value:
            value = f"https://{value}"
        parsed = QtCore.QUrl(value)
        if parsed.scheme().lower() not in {"http", "https", "file"}:
            return QtCore.QUrl()
        return parsed

    def load_url(self, url: str) -> bool:
        if self._web_view is None:
            return False
        value = str(url or "").strip()
        if not value:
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
            self._web_view.setUrl(parsed)
            return True
        parsed = self._normalize_url(value)
        if not parsed.isValid() or parsed.isEmpty():
            return False
        self._current_url = parsed.toString()
        self._source_url = ""
        self.url_edit.setText(self._current_url)
        self._update_security_indicator(self._current_url)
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
        safe_stem = "".join(
            ch if (ch.isalnum() or ch in {"-", "_"}) else "_"
            for ch in str(stem or "page")
        ).strip("._")
        if not safe_stem:
            safe_stem = "page"
        file_name = f"{safe_stem}.html"
        path = output_dir / file_name
        if not path.exists():
            return path
        for idx in range(2, 1000):
            candidate = output_dir / f"{safe_stem}_{idx}.html"
            if not candidate.exists():
                return candidate
        return path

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
        safe_stem = "".join(
            ch if (ch.isalnum() or ch in {"-", "_"}) else "_"
            for ch in str(stem or "download")
        ).strip("._")
        if not safe_stem:
            safe_stem = "download"
        path = output_dir / f"{safe_stem}.pdf"
        if not path.exists():
            return path
        for idx in range(2, 1000):
            candidate = output_dir / f"{safe_stem}_{idx}.pdf"
            if not candidate.exists():
                return candidate
        return path

    def _start_pdf_download(self, *, source_url: str, download_url: str) -> dict:
        output_dir = get_agent_workspace_path() / "downloads"
        self._save_in_progress = True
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

        output_path = self._build_pdf_output_path(download_url or source_url)
        output_text = str(output_path)
        self._save_in_progress = True
        self.save_pdf_button.setEnabled(False)
        self.status_changed.emit("Saving rendered PDF from viewer…")

        signal = getattr(page, "pdfPrintingFinished", None)
        disconnected = False

        def _disconnect_finished() -> None:
            nonlocal disconnected
            if disconnected:
                return
            disconnected = True
            if signal is not None and hasattr(signal, "disconnect"):
                with contextlib.suppress(Exception):
                    signal.disconnect(_on_finished)

        def _on_finished(file_path: str, success: bool) -> None:
            _disconnect_finished()
            saved = str(file_path or output_text).strip()
            if success and saved and Path(saved).exists():
                self._on_pdf_saved_from_web(
                    saved,
                    f"Saved PDF: {Path(saved).name}",
                    "",
                )
                return
            self._save_in_progress = False
            if hasattr(self, "save_pdf_button"):
                self.save_pdf_button.setEnabled(True)
            self.status_changed.emit(
                "Viewer save failed; falling back to direct download."
            )
            self._start_pdf_download(source_url=source_url, download_url=download_url)

        try:
            if signal is not None and hasattr(signal, "connect"):
                signal.connect(_on_finished)
            page.printToPdf(output_text)
        except Exception:
            _disconnect_finished()
            self._save_in_progress = False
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
    def _on_pdf_saved_from_web(self, saved_path: str, message: str, error: str) -> None:
        self._save_in_progress = False
        if hasattr(self, "save_pdf_button"):
            self.save_pdf_button.setEnabled(True)
        if error:
            self.status_changed.emit(str(error))
            return
        if not saved_path:
            self.status_changed.emit("Failed to save PDF.")
            return
        resolved_source = self._resolve_pdf_download_url(self._current_target_url())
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
        self.url_edit.clear()
        self._update_security_indicator("")
        self._web_view.setUrl(QtCore.QUrl("about:blank"))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Release WebEngine page/profile in deterministic order."""
        self._closing = True
        if self._active_speak_token is not None:
            self._active_speak_token.cancelled = True
            with contextlib.suppress(Exception):
                from annolid.utils.audio_playback import stop_audio_playback

                stop_audio_playback()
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
        # Read DOM in a single pass and batch `annolid-idx` writes afterward to
        # prevent forced synchronous layout thrashing on complex pages.
        script = f"""
(() => {{
  try {{
    const interactiveTags = new Set(["A", "BUTTON", "INPUT", "TEXTAREA", "SELECT"]);
    const skipTags = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "SVG", "TEMPLATE"]);
    const blockTags = new Set([
      "DIV", "P", "H1", "H2", "H3", "H4", "H5", "H6", "LI", "TR",
      "ARTICLE", "SECTION", "NAV", "HEADER", "FOOTER", "MAIN", "ASIDE", "PRE"
    ]);
    const isInteractive = (el) => {{
      const tag = el.tagName;
      if (interactiveTags.has(tag)) return true;
      const role = el.getAttribute("role");
      if (role === "button" || role === "link" || role === "menuitem") return true;
      if (el.onclick != null || el.getAttribute("tabindex") != null) return true;
      return false;
    }};

    let nextId = 1;
    const parts = [];
    const pendingIdx = [];

    const isVisible = (el) => {{
      const style = window.getComputedStyle(el);
      if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") return false;
      if (style.display !== "contents" && el.offsetWidth === 0 && el.offsetHeight === 0) return false;
      return true;
    }};

    const traverse = (node) => {{
      if (node.nodeType === Node.TEXT_NODE) {{
        const val = node.textContent.replace(/\\s+/g, " ").trim();
        if (val) parts.push(val + " ");
        return;
      }}
      if (node.nodeType !== Node.ELEMENT_NODE) return;

      const tag = node.tagName;
      if (skipTags.has(tag)) return;
      if (!isVisible(node)) return;

      const interactive = isInteractive(node);
      if (interactive) {{
        const idx = nextId++;
        pendingIdx.push([node, String(idx)]);
        let roleDesc = tag.toLowerCase();
        if (tag === "INPUT" || tag === "BUTTON") {{
          const type = node.getAttribute("type");
          if (type) roleDesc += ` type=${{type}}`;
        }}
        parts.push(`\\n[${{idx}}: ${{roleDesc}}] `);
      }} else if (blockTags.has(tag)) {{
        parts.push("\\n");
      }}

      for (let child = node.firstChild; child; child = child.nextSibling) {{
        traverse(child);
      }}

      if (interactive) {{
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {{
          const val = node.value || "";
          const ph = node.getAttribute("placeholder") || "";
          if (val) parts.push(` (value: "${{val}}")`);
          else if (ph) parts.push(` (placeholder: "${{ph}}")`);
        }}
        parts.push("\\n");
      }} else if (blockTags.has(tag)) {{
        parts.push("\\n");
      }}
    }};

    if (document.body) traverse(document.body);

    for (let i = 0; i < pendingIdx.length; i++) {{
      const [el, idxStr] = pendingIdx[i];
      if (el.getAttribute("annolid-idx") !== idxStr) {{
        el.setAttribute("annolid-idx", idxStr);
      }}
    }}

    const rawText = parts.join("").replace(/\\n{{3,}}/g, "\\n\\n").trim();
    const title = String((document && document.title) || "");
    const href = String((window && window.location && window.location.href) || "");
    const truncated = rawText.length > {limit};
    const part = truncated ? rawText.slice(0, {limit}) : rawText;

    return {{ ok: true, text: part, title, url: href, length: rawText.length, truncated }};
  }} catch (e) {{
    return {{ ok: false, error: String(e) }};
  }}
}})()
        """.strip()
        payload = self._run_js_sync(script)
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
        selector_js = json.dumps(value)
        script = f"""
(() => {{
  let selector = {selector_js};
  if (/^\\d+$/.test(selector)) {{
    selector = `[annolid-idx="${{selector}}"]`;
  }}
  let el = null;
  try {{
    el = document.querySelector(selector);
  }} catch (err) {{
    return {{ ok: false, error: "Invalid selector: " + String(err), selector }};
  }}
  if (!el) return {{ ok: false, error: "Element not found", selector }};
  try {{ el.scrollIntoView({{ behavior: "instant", block: "center" }}); }} catch (e) {{}}
  try {{
    if (typeof el.click === "function") {{
      el.click();
    }} else {{
      el.dispatchEvent(new MouseEvent("click", {{ bubbles: true, cancelable: true, view: window }}));
    }}
  }} catch (err) {{
    return {{ ok: false, error: String(err), selector }};
  }}
  const tag = String(el.tagName || "").toLowerCase();
  const text = String(el.innerText || el.textContent || "").trim();
  return {{ ok: true, selector, tag, text: text.slice(0, 200) }};
}})()
        """.strip()
        payload = self._run_js_sync(script)
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to click selector."}

    def type_selector(self, selector: str, text: str, submit: bool = False) -> dict:
        selector_value = str(selector or "").strip()
        if not selector_value:
            return {"ok": False, "error": "selector is required"}
        selector_js = json.dumps(selector_value)
        text_js = json.dumps(str(text or ""))
        submit_js = "true" if bool(submit) else "false"
        script = f"""
(() => {{
  let selector = {selector_js};
  if (/^\\d+$/.test(selector)) {{
    selector = `[annolid-idx="${{selector}}"]`;
  }}
  const value = {text_js};
  const submit = {submit_js};
  let el = null;
  try {{
    el = document.querySelector(selector);
  }} catch (err) {{
    return {{ ok: false, error: "Invalid selector: " + String(err), selector }};
  }}
  if (!el) return {{ ok: false, error: "Element not found", selector }};
  try {{ el.focus(); }} catch (e) {{}}

  const isInputLike = (
    el instanceof HTMLInputElement ||
    el instanceof HTMLTextAreaElement ||
    el.isContentEditable
  );
  if (!isInputLike) {{
    return {{ ok: false, error: "Element is not input-like", selector }};
  }}

  if (el instanceof HTMLInputElement) {{
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
  }} else if (el instanceof HTMLTextAreaElement) {{
    const setter = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")?.set;
    if (setter) setter.call(el, value);
    else el.value = value;
  }} else if (el.isContentEditable) {{
    el.textContent = value;
  }}
  el.dispatchEvent(new Event("input", {{ bubbles: true }}));
  el.dispatchEvent(new Event("change", {{ bubbles: true }}));

  let submitted = false;
  if (submit) {{
    const form = (el.form || el.closest("form"));
    if (form) {{
      try {{ form.requestSubmit ? form.requestSubmit() : form.submit(); submitted = true; }} catch (e) {{}}
    }} else {{
      try {{
        el.dispatchEvent(new KeyboardEvent("keydown", {{ key: "Enter", bubbles: true }}));
        el.dispatchEvent(new KeyboardEvent("keyup", {{ key: "Enter", bubbles: true }}));
      }} catch (e) {{}}
    }}
  }}
  return {{ ok: true, selector, typedChars: value.length, submitted }};
}})()
        """.strip()
        payload = self._run_js_sync(script)
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to type into selector."}

    def scroll_by(self, delta_y: int = 800) -> dict:
        amount = int(delta_y or 0)
        script = f"""
(() => {{
  const deltaY = {amount};
  window.scrollBy(0, deltaY);
  const y = Number(window.scrollY || window.pageYOffset || 0);
  const total = Number(
    (document && document.documentElement && document.documentElement.scrollHeight) ||
    (document && document.body && document.body.scrollHeight) || 0
  );
  return {{ ok: true, deltaY, scrollY: y, scrollHeight: total }};
}})()
        """.strip()
        payload = self._run_js_sync(script)
        if isinstance(payload, dict):
            return dict(payload)
        return {"ok": False, "error": "Failed to scroll page."}

    def find_forms(self) -> dict:
        script = """
(() => {
  const forms = Array.from(document.forms || []).slice(0, 50).map((form, i) => {
    const fields = Array.from(form.elements || []).slice(0, 200).map((el) => ({
      name: String(el.name || ""),
      id: String(el.id || ""),
      type: String(el.type || el.tagName || "").toLowerCase(),
      placeholder: String(el.placeholder || ""),
      required: !!el.required
    }));
    return {
      index: i,
      id: String(form.id || ""),
      name: String(form.name || ""),
      method: String(form.method || "get").toLowerCase(),
      action: String(form.action || ""),
      fieldCount: fields.length,
      fields
    };
  });
  return { ok: true, count: forms.length, forms };
})()
        """.strip()
        payload = self._run_js_sync(script)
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
            return
        self._source_url = ""
        self.url_edit.setText(text)
        self._update_security_indicator(text)

    def _is_pdf_url(self, url: str) -> bool:
        return _helper_is_pdf_url(url)

    def _is_saveable_pdf_url(self, url: str) -> bool:
        return _helper_is_saveable_pdf_url(url)

    @staticmethod
    def _resolve_pdf_download_url(url: str) -> str:
        return _helper_resolve_pdf_download_url(url)

    def _on_load_finished(self, ok: bool) -> None:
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

        from annolid.gui.qt_threads import safe_single_shot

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
            if self._web_view is None:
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
            menu.insertSeparator(menu.actions()[0] if menu.actions() else None)

            lookup_action = QtWidgets.QAction("Look up in dictionary…", self)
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

            explain_action = QtWidgets.QAction("Explain with Annolid Bot", self)
            explain_action.setEnabled(bool(selected_text) or can_resolve_pdf_selection)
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
            add_citation_action = QtWidgets.QAction("Add Citation to BibTeX File", self)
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
                "Describe image with Annolid Bot", self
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

            speak_action = QtWidgets.QAction("Speak selection", self)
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
                stop_action = QtWidgets.QAction("Stop speaking", self)
                stop_action.triggered.connect(self._cancel_speaking)
                menu.insertAction(
                    menu.actions()[0] if menu.actions() else None, stop_action
                )

            menu.exec_(global_pos)

        try:
            run_javascript_json(
                page,
                f"""(() => {{
  const x = {int(position.x())};
  const y = {int(position.y())};
  const sel = window.getSelection ? window.getSelection() : null;
  const selectedText = (!sel || sel.isCollapsed) ? '' : String(sel.toString() || '');
  let imageSrc = '';
  let imageDataUrl = '';
  try {{
    let el = document.elementFromPoint(x, y);
    if (el) {{
      if (el.tagName !== 'IMG' && typeof el.closest === 'function') {{
        el = el.closest('img');
      }}
      if (el && el.tagName === 'IMG') {{
        const img = el;
        imageSrc = String(img.currentSrc || img.src || '').trim();
        try {{
          const w = Number(img.naturalWidth || img.width || 0);
          const h = Number(img.naturalHeight || img.height || 0);
          if (w > 0 && h > 0) {{
            if ((w * h) > {_MAX_CONTEXT_MENU_IMAGE_PIXELS}) {{
              return {{ selectedText, imageSrc, imageDataUrl }};
            }}
            const canvas = document.createElement('canvas');
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext('2d');
            if (ctx) {{
              ctx.drawImage(img, 0, 0, w, h);
              imageDataUrl = String(canvas.toDataURL('image/png') || '');
              if (imageDataUrl.length > {_MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS}) {{
                imageDataUrl = '';
              }}
            }}
          }}
        }} catch (e) {{}}
      }}
    }}
  }} catch (e) {{}}
  return {{ selectedText, imageSrc, imageDataUrl }};
}})()""",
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
        view.setOpenExternalLinks(True)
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

        try:
            parsed = urllib.parse.urlparse(src)
        except Exception:
            return "", "Selected image URL is invalid."
        scheme = str(parsed.scheme or "").strip().lower()
        if scheme not in {"http", "https"}:
            return "", f"Unsupported image URL scheme: {scheme or 'unknown'}"

        try:
            req = build_http_request(
                src,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    )
                },
                allow_private=False,
            )
            with safe_urlopen(
                req,
                timeout=30,
                allow_private=False,
                urlopen_func=urllib.request.urlopen,
            ) as response:
                content_type = (
                    str(response.headers.get("content-type") or "")
                    .split(";", 1)[0]
                    .strip()
                    .lower()
                )
                raw = read_bounded(
                    response,
                    _MAX_CONTEXT_MENU_IMAGE_BYTES,
                    label="Selected image",
                )
            if not raw:
                return "", "Selected image URL returned no data."
            if content_type and not content_type.startswith("image/"):
                return "", "Selected URL did not return an image."
            return WebViewerWidget._write_temp_image_bytes(raw, content_type)
        except ValueError as exc:
            return "", str(exc)
        except Exception as exc:
            return "", f"Failed to fetch selected image: {exc}"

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
