"""QtWebEngine and PDF.js viewer bridge helpers and mixin for PdfViewerWidget."""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from qtpy import QtCore, QtGui, QtWidgets

try:
    from qtpy import QtWebEngineWidgets  # type: ignore

    _WEBENGINE_AVAILABLE = True
except Exception:
    QtWebEngineWidgets = None  # type: ignore
    _WEBENGINE_AVAILABLE = False

try:
    from qtpy import QtWebChannel  # type: ignore

    _WEBCHANNEL_AVAILABLE = True
except Exception:
    QtWebChannel = None  # type: ignore
    _WEBCHANNEL_AVAILABLE = False

from annolid.gui.widgets.pdf_user_state import serialize_pdf_state_for_js
from annolid.gui.widgets.pdf_viewer_bridge import _PdfReaderBridge
from annolid.gui.widgets.webengine_lifecycle import (
    create_ephemeral_web_profile,
    run_javascript_json,
)
from annolid.services.speech_highlighting import group_web_spans_into_sentences
from annolid.utils.logger import logger

_AnnolidWebEnginePage = None

_PDFJS_BENIGN_CONSOLE_PATTERNS = (
    'loadfont - translatefont failed: "formaterror: invalid font name"',
    "error during font loading: invalid font name",
)


def _js_literal(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _build_pdfjs_viewer_html(
    *,
    asset_base_url: str,
    pdf_key: str,
    initial_state: dict[str, object],
    pdf_url: str,
    pdf_b64: str,
    pdf_title: str,
    reader_enabled: bool = True,
    ocr_assist_enabled: bool = True,
    initial_ocr_pages: Optional[dict[str, object]] = None,
    skip_fillers: bool = True,
) -> str:
    asset_base = str(asset_base_url or "").rstrip("/")
    css_url = f"{asset_base}/pdfjs/annolid_viewer.css"
    polyfills_url = f"{asset_base}/pdfjs/annolid_viewer_polyfills.js"
    qwebchannel_url = f"{asset_base}/pdfjs/qwebchannel.js"
    pdfjs_url = f"{asset_base}/pdfjs/pdf.min.js"
    speech_url = f"{asset_base}/pdfjs/annolid_pdf_speech.js"
    viewer_url = f"{asset_base}/pdfjs/annolid_viewer.js"
    try:
        bootstrap_js = _js_literal(
            {
                "assetBaseUrl": asset_base,
                "pdfKey": pdf_key,
                "initialUserState": initial_state,
                "pdfUrl": pdf_url,
                "pdfBase64": pdf_b64,
                "pdfTitle": pdf_title,
                "readerEnabled": bool(reader_enabled),
                "ocrAssistEnabled": bool(ocr_assist_enabled),
                "skipFillers": bool(skip_fillers),
                "initialOcrPages": (
                    initial_ocr_pages if isinstance(initial_ocr_pages, dict) else {}
                ),
            }
        )
    except Exception:
        bootstrap_js = '{"assetBaseUrl":"","pdfKey":"","initialUserState":{},"pdfUrl":"","pdfBase64":"","pdfTitle":"","readerEnabled":true,"ocrAssistEnabled":true,"skipFillers":true,"initialOcrPages":{}}'
    return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <link rel="stylesheet" href="{css_url}" />
  <script src="{polyfills_url}"></script>
  <script>
    (() => {{
      const bootstrap = {bootstrap_js};
      window.__annolidAssetBaseUrl = bootstrap.assetBaseUrl || "";
      window.__annolidPdfKey = bootstrap.pdfKey;
      window.__annolidInitialUserState = bootstrap.initialUserState || {{}};
      window.__annolidPdfUrl = bootstrap.pdfUrl;
      window.__annolidPdfBase64 = bootstrap.pdfBase64;
      window.__annolidPdfTitle = bootstrap.pdfTitle;
      window.__annolidReaderEnabled = bootstrap.readerEnabled !== false;
      window.__annolidOcrAssistEnabled = bootstrap.ocrAssistEnabled !== false;
      window.__annolidSkipFillers = bootstrap.skipFillers !== false;
      window.__annolidOcrPages = (bootstrap.initialOcrPages && typeof bootstrap.initialOcrPages === "object") ? bootstrap.initialOcrPages : {{}};
    }})();
  </script>
  <script src="{qwebchannel_url}"></script>
  <script src="{pdfjs_url}"></script>
  <script src="{speech_url}"></script>
  <script src="{viewer_url}"></script>
</head>
<body>
  <div id="annolidToolbar">
    <div class="annolid-toolbar-left">
      <button id="annolidMenuBtn" title="Menu" class="annolid-icon-btn">☰</button>
      <button id="annolidOutlineBtn" title="Table of Contents" class="annolid-icon-btn">📑</button>
      <div id="annolidMenuPanel">
        <button data-action="resume" id="annolidResumeBtn" class="annolid-hidden">Resume reading</button>
        <button data-action="panel-reader">Reader &amp; OCR settings</button>
        <button data-action="panel-voice">Voice &amp; TTS settings</button>
        <button data-action="panel-view">Page &amp; View controls</button>
        <button data-action="panel-log">Reading log</button>
        <button data-action="panel-files">Recent PDFs</button>
        <span class="annolid-sep"></span>
        <button data-action="first-page">Go to first page</button>
        <button data-action="fit">Fit width</button>
        <button data-action="reset">Reset zoom</button>
        <button data-action="print">Print</button>
        <span class="annolid-sep"></span>
        <button data-action="clear-state" id="annolidClearStateBtn" class="annolid-hidden">Clear saved data</button>
      </div>
      <div class="annolid-title" id="annolidTitle">PDF</div>
    </div>
    <div class="annolid-nav">
      <button id="annolidPrevPage" title="Previous page">◀</button>
      <input id="annolidPageInput" type="number" value="1" min="1" />
      <button id="annolidNextPage" title="Next page">▶</button>
      <button id="annolidBookmarkBtn" title="Bookmark this page">☆</button>
      <span class="annolid-page-total">/ <span id="annolidTotalPages">-</span></span>
      <span class="annolid-sep"></span>
      <button id="annolidZoomOut" title="Zoom out">−</button>
      <div id="annolidZoomLabel">125%</div>
      <button id="annolidZoomIn" title="Zoom in">+</button>
      <button id="annolidZoomReset" title="Reset zoom">100%</button>
      <button id="annolidZoomFit" title="Fit width">Fit</button>
      <button id="annolidRotate" title="Rotate 90°">⟳</button>
      <button id="annolidFindBtn" title="Find in document (Ctrl+F)">🔍</button>
      <button id="annolidReadPageBtn" class="annolid-primary-btn annolid-read-btn" data-reader-state="idle" title="Read aloud from the current page"><svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M4 2.75a.75.75 0 0 1 1.14-.64l8.25 5.25a.75.75 0 0 1 0 1.28l-8.25 5.25A.75.75 0 0 1 4 13.25V2.75z"/></svg><span>Read</span></button>
      <button id="annolidPauseReadBtn" class="annolid-icon-btn annolid-hidden" title="Pause reading"><svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><rect fill="currentColor" x="3.2" y="2.6" width="3.4" height="10.8" rx="1"/><rect fill="currentColor" x="9.4" y="2.6" width="3.4" height="10.8" rx="1"/></svg></button>
      <button id="annolidPrint" title="Print PDF">Print</button>
    </div>
    <div class="annolid-actions" id="annolidActionRow">
      <div class="annolid-group annolid-settings-group" id="annolidSettingsGroup">
        <button id="annolidReaderPanelBtn" class="annolid-panel-btn" data-panel="reader" title="Reader, Highlights &amp; OCR Settings"><svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M7.07 1.5h1.86l.35 1.72a4.9 4.9 0 0 1 1.18.49l1.48-.97 1.32 1.32-.97 1.48c.2.37.37.76.49 1.18l1.72.35v1.86l-1.72.35c-.12.42-.29.81-.49 1.18l.97 1.48-1.32 1.32-1.48-.97c-.37.2-.76.37-1.18.49l-.35 1.72H7.07l-.35-1.72a4.9 4.9 0 0 1-1.18-.49l-1.48.97-1.32-1.32.97-1.48a4.9 4.9 0 0 1-.49-1.18L1.5 8.93V7.07l1.72-.35c.12-.42.29-.81.49-1.18l-.97-1.48 1.32-1.32 1.48.97c.37-.2.76-.37 1.18-.49l.35-1.72zM8 5.6a2.4 2.4 0 1 0 0 4.8 2.4 2.4 0 0 0 0-4.8z"/></svg></button>
        <button id="annolidVoicePanelBtn" class="annolid-panel-btn" data-panel="voice" title="Voice &amp; TTS Settings"><svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M2 6h2.7L8.4 3v10L4.7 10H2V6zm8.2-.9a.75.75 0 0 1 1.06 0 4.1 4.1 0 0 1 0 5.8.75.75 0 1 1-1.06-1.06 2.6 2.6 0 0 0 0-3.68.75.75 0 0 1 0-1.06zm2.1-2.1a.75.75 0 0 1 1.06 0 7 7 0 0 1 0 10 .75.75 0 1 1-1.06-1.06 5.5 5.5 0 0 0 0-7.88.75.75 0 0 1 0-1.06z"/></svg></button>
        <button id="annolidLogPanelBtn" class="annolid-panel-btn" data-panel="log" title="Reading Log"><svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M8 1.75a6.25 6.25 0 1 0 0 12.5 6.25 6.25 0 0 0 0-12.5zM8 3.25a4.75 4.75 0 1 1 0 9.5 4.75 4.75 0 0 1 0-9.5zm-.65 1.75v3.35l2.45 1.45.7-.95-1.85-1.1V5h-1.3z"/></svg></button>
        <button id="annolidFilesPanelBtn" class="annolid-panel-btn" data-panel="files" title="Recent PDFs"><svg class="annolid-btn-svg" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path fill="currentColor" d="M1.75 3A1.25 1.25 0 0 1 3 1.75h3.2c.4 0 .78.19 1.02.52l.73.98H13A1.25 1.25 0 0 1 14.25 4.5v7.75A1.25 1.25 0 0 1 13 13.5H3a1.25 1.25 0 0 1-1.25-1.25V3z"/></svg></button>
      </div>
      <div class="annolid-group" data-overflow="auto" id="annolidMetaGroup">
        <button id="annolidNotesBtn" title="Notes and bookmarks">Notes</button>
      </div>
      <div class="annolid-group" data-overflow="auto" id="annolidToolsGroup">
        <button id="annolidToolSelect" class="annolid-active" title="Select">Select</button>
        <button id="annolidToolPen" title="Pen">Pen</button>
        <button id="annolidToolHighlighter" title="Marker">Mark</button>
      </div>
      <div class="annolid-group" data-overflow="auto" id="annolidEditGroup">
        <button id="annolidUndo" title="Undo">⟲</button>
        <button id="annolidClear" title="Clear all">✕</button>
      </div>
      <div class="annolid-group annolid-mark-options" data-overflow="auto" id="annolidMarkOptions">
        <button id="annolidHighlightSelection" title="Highlight selection">Highlight</button>
        <span class="annolid-option-label">Color</span>
        <input id="annolidColorInline" type="color" value="#ffb300" title="Stroke color" />
        <span class="annolid-option-label">Size</span>
        <input id="annolidSizeInline" type="range" min="2" max="24" value="10" title="Stroke size" />
      </div>
    </div>
  </div>
  <div id="annolidFindBar" role="search" aria-label="Find in PDF">
    <input id="annolidFindInput" type="search" placeholder="Find in document…" autocomplete="off" />
    <span id="annolidFindCount" class="annolid-find-count"></span>
    <button id="annolidFindPrev" title="Previous match (Shift+Enter)">▲</button>
    <button id="annolidFindNext" title="Next match (Enter)">▼</button>
    <button id="annolidFindClose" title="Close find (Esc)">✕</button>
  </div>
  <aside id="annolidOutlineDrawer" aria-label="Table of Contents">
    <div class="annolid-outline-header">
      <span>Contents</span>
      <button id="annolidOutlineClose" title="Close contents">✕</button>
    </div>
    <div id="annolidOutlineList" class="annolid-outline-list"></div>
  </aside>
  <div id="viewerContainer"></div>
  <div class="annolid-modal" id="annolidPreviewModal" role="dialog" aria-modal="true">
    <div class="annolid-modal-content" role="document">
      <div class="annolid-modal-header">
        <div class="annolid-modal-title" id="annolidPreviewTitle">Preview</div>
        <div class="annolid-modal-actions">
          <button id="annolidPreviewZoomOut" title="Zoom out">-</button>
          <button id="annolidPreviewZoomIn" title="Zoom in">+</button>
          <button id="annolidPreviewZoomReset" title="Reset zoom">100%</button>
          <button id="annolidPreviewClose" title="Close">Close</button>
        </div>
      </div>
      <div class="annolid-modal-body" id="annolidPreviewBody">
        <div class="annolid-preview-grid" id="annolidPreviewGrid">
          <div class="annolid-preview-text" id="annolidPreviewText"><span class="annolid-muted">Hover a citation like [41] to preview the reference.</span></div>
          <div class="annolid-modal-canvas-wrap" id="annolidPreviewCanvasWrap">
            <canvas id="annolidPreviewCanvas"></canvas>
            <div id="annolidPreviewHighlight"></div>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div class="annolid-popup" id="annolidNotesModal" role="dialog" aria-label="Notes &amp; Bookmarks">
    <div class="annolid-modal-content" role="document">
      <div class="annolid-modal-header">
        <div class="annolid-modal-title" id="annolidNotesTitle">Notes &amp; Bookmarks</div>
        <div class="annolid-modal-actions">
          <button id="annolidNoteAdd" title="Add note from selection">Add</button>
          <button id="annolidNoteDelete" title="Delete selected note">Delete</button>
          <button id="annolidNoteSave" title="Save note">Save</button>
          <button id="annolidNoteClose" title="Close">Close</button>
        </div>
      </div>
      <div class="annolid-modal-body">
        <div class="annolid-notes-grid">
          <div class="annolid-notes-left">
            <input id="annolidNotesSearch" class="annolid-notes-search" type="search" placeholder="Search notes…" />
            <div class="annolid-notes-section">
              <div class="annolid-notes-section-title">Bookmarks</div>
              <div id="annolidBookmarksList" class="annolid-notes-list"></div>
            </div>
            <div class="annolid-notes-section">
              <div class="annolid-notes-section-title">Notes</div>
              <div id="annolidNotesList" class="annolid-notes-list"></div>
            </div>
          </div>
          <div class="annolid-notes-right">
            <div id="annolidNoteMeta" class="annolid-notes-meta annolid-muted">Select a note to view/edit.</div>
            <textarea id="annolidNoteEditor" class="annolid-notes-editor" placeholder="Write a comment…"></textarea>
          </div>
        </div>
      </div>
    </div>
  </div>
  <div class="annolid-cite-popover" id="annolidCitePopover" role="tooltip">
    <div class="annolid-cite-card">
      <div class="annolid-cite-title" id="annolidCiteTitle">Reference</div>
      <div class="annolid-cite-body" id="annolidCiteBody"></div>
    </div>
  </div>
</body>
</html>
    """.strip()


def _is_benign_pdfjs_console_message(message: str) -> bool:
    value = str(message or "").strip().lower()
    if not value:
        return False
    return any(pattern in value for pattern in _PDFJS_BENIGN_CONSOLE_PATTERNS)


def _build_annolid_webengine_page_class():
    # type: ignore[misc]
    class _Page(QtWebEngineWidgets.QWebEnginePage):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._console_seen: dict[str, int] = {}

        def _should_open_url_externally(self, url: QtCore.QUrl) -> bool:
            try:
                if not url.isValid():
                    return False
                scheme = (url.scheme() or "").lower()
                if not scheme:
                    return False
                if scheme in {"http", "https"}:
                    host = (url.host() or "").lower()
                    if host in {"127.0.0.1", "localhost"}:
                        return False
                    return True
                if scheme in {"mailto", "tel"}:
                    return True
            except Exception:
                return False
            return False

        def acceptNavigationRequest(  # noqa: N802 - Qt override
            self,
            url: QtCore.QUrl,
            # type: ignore[name-defined]
            navType: "QtWebEngineWidgets.QWebEnginePage.NavigationType",
            isMainFrame: bool,
        ) -> bool:
            try:
                if isMainFrame and self._should_open_url_externally(url):
                    QtGui.QDesktopServices.openUrl(url)
                    return False
            except Exception:
                return True
            return super().acceptNavigationRequest(url, navType, isMainFrame)

        def createWindow(  # noqa: N802 - Qt override
            self,
            # type: ignore[name-defined]
            windowType: "QtWebEngineWidgets.QWebEnginePage.WebWindowType",
        ) -> "QtWebEngineWidgets.QWebEnginePage":
            parent_page = self

            class _ExternalBrowserPage(QtWebEngineWidgets.QWebEnginePage):
                def acceptNavigationRequest(  # noqa: N802 - Qt override
                    self,
                    url: QtCore.QUrl,
                    # type: ignore[name-defined]
                    navType: "QtWebEngineWidgets.QWebEnginePage.NavigationType",
                    isMainFrame: bool,
                ) -> bool:
                    try:
                        if isMainFrame and url.isValid():
                            if parent_page._should_open_url_externally(url):
                                QtGui.QDesktopServices.openUrl(url)
                                from annolid.gui.qt_threads import safe_single_shot

                                safe_single_shot(self, 0, self.deleteLater)
                                return False
                    except Exception:
                        from annolid.gui.qt_threads import safe_single_shot

                        safe_single_shot(self, 0, self.deleteLater)
                        return False
                    # No in-app tabs/windows for the PDF viewer; drop the request.
                    from annolid.gui.qt_threads import safe_single_shot

                    safe_single_shot(self, 0, self.deleteLater)
                    return False

            try:
                return _ExternalBrowserPage(parent_page.profile(), self)
            except Exception:
                return _ExternalBrowserPage(self)

        def javaScriptConsoleMessage(  # noqa: N802 - Qt override
            self,
            # type: ignore[name-defined]
            level: "QtWebEngineWidgets.QWebEnginePage.JavaScriptConsoleMessageLevel",
            message: str,
            lineNumber: int,
            sourceID: str,
        ) -> None:
            msg = str(message or "").strip()
            if _is_benign_pdfjs_console_message(msg):
                count = self._console_seen.get(msg, 0) + 1
                self._console_seen[msg] = count
                if count == 1:
                    logger.info(
                        "QtWebEngine js: benign PDF.js warning (suppressing repeats): %s (%s:%s)",
                        msg,
                        sourceID,
                        lineNumber,
                    )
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
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Failed logging QtWebEngine JS console message: %s", exc)

    _Page.__name__ = "_AnnolidWebEnginePage"
    return _Page


_WEBENGINE_SYNC_LISTENERS: dict[str, Callable[[Any, Any, bool, bool, Any], None]] = {}


def _register_webengine_sync_listener(
    listener: Callable[[Any, Any, bool, bool, Any], None],
    *,
    key: Optional[str] = None,
) -> None:
    """Register a callback invoked whenever WebEngine globals are lazily updated."""
    listener_key = key or f"{listener.__module__}.{listener.__qualname__}"
    _WEBENGINE_SYNC_LISTENERS[listener_key] = listener


def _sync_compat_webengine_globals() -> None:
    for listener in tuple(_WEBENGINE_SYNC_LISTENERS.values()):
        listener(
            QtWebEngineWidgets,
            QtWebChannel,
            _WEBENGINE_AVAILABLE,
            _WEBCHANNEL_AVAILABLE,
            _AnnolidWebEnginePage,
        )


def _ensure_webengine_loaded() -> bool:
    global \
        QtWebEngineWidgets, \
        QtWebChannel, \
        _WEBENGINE_AVAILABLE, \
        _WEBCHANNEL_AVAILABLE, \
        _AnnolidWebEnginePage
    if (
        _WEBENGINE_AVAILABLE
        and QtWebEngineWidgets is not None
        and _AnnolidWebEnginePage is not None
    ):
        if not _WEBCHANNEL_AVAILABLE or QtWebChannel is None:
            try:
                from qtpy import QtWebChannel as _qwc  # type: ignore

                QtWebChannel = _qwc
                _WEBCHANNEL_AVAILABLE = True
            except Exception as exc:
                logger.debug(
                    "Optional QtWebChannel unavailable during lazy load: %s", exc
                )
        _sync_compat_webengine_globals()
        return True
    try:
        importlib.invalidate_caches()
        for mod_name in ("qtpy.QtWebEngineWidgets", "qtpy.QtWebChannel"):
            if sys.modules.get(mod_name) is None:
                sys.modules.pop(mod_name, None)
        from annolid.infrastructure.runtime import (
            configure_qtwebengine_chromium_flags,
            configure_qtwebengine_resource_paths,
        )

        configure_qtwebengine_resource_paths()
        configure_qtwebengine_chromium_flags()
    except Exception as exc:
        logger.debug("Failed configuring QtWebEngine runtime paths/flags: %s", exc)
    try:
        from qtpy import QtWebEngineWidgets as _qwe  # type: ignore

        QtWebEngineWidgets = _qwe
        _WEBENGINE_AVAILABLE = True
        if _AnnolidWebEnginePage is None:
            _AnnolidWebEnginePage = _build_annolid_webengine_page_class()
    except Exception:
        QtWebEngineWidgets = None  # type: ignore
        _WEBENGINE_AVAILABLE = False
        _sync_compat_webengine_globals()
        return False
    if not _WEBCHANNEL_AVAILABLE or QtWebChannel is None:
        try:
            from qtpy import QtWebChannel as _qwc  # type: ignore

            QtWebChannel = _qwc
            _WEBCHANNEL_AVAILABLE = True
        except Exception:
            QtWebChannel = None  # type: ignore
            _WEBCHANNEL_AVAILABLE = False
    _sync_compat_webengine_globals()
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


class PdfWebBridgeMixin:
    """WebEngine/PDF.js view lifecycle, JS bridge, and external citation helpers."""

    def _init_web_view(self) -> None:
        """Create and configure the embedded QtWebEngine view when available."""
        if not _WEBENGINE_AVAILABLE or QtWebEngineWidgets is None:
            return
        self._web_view = QtWebEngineWidgets.QWebEngineView(self)
        try:
            self._web_profile = _create_ephemeral_web_profile(self._web_view)
            if self._web_profile is not None:
                self._web_view.setPage(
                    _AnnolidWebEnginePage(self._web_profile, self._web_view)
                )
            else:
                self._web_view.setPage(_AnnolidWebEnginePage(self._web_view))
        except Exception as exc:
            logger.debug("Failed installing custom QtWebEngine page/profile: %s", exc)
        if _WEBCHANNEL_AVAILABLE and QtWebChannel is not None:
            try:
                self._web_channel = QtWebChannel.QWebChannel(self._web_view.page())
                self._reader_bridge = _PdfReaderBridge(self)
                self._web_channel.registerObject("annolidBridge", self._reader_bridge)
                self._web_view.page().setWebChannel(self._web_channel)
            except Exception as exc:
                logger.info("QtWebChannel unavailable: %s", exc)
                self._web_channel = None
                self._reader_bridge = None
        self._web_view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self._web_view.customContextMenuRequested.connect(self._show_web_context_menu)
        try:
            settings = self._web_view.settings()
            pdf_attr = getattr(
                QtWebEngineWidgets.QWebEngineSettings, "PdfViewerEnabled", None
            )
            plugins_attr = getattr(
                QtWebEngineWidgets.QWebEngineSettings, "PluginsEnabled", None
            )
            local_remote_attr = getattr(
                QtWebEngineWidgets.QWebEngineSettings,
                "LocalContentCanAccessRemoteUrls",
                None,
            )
            local_file_attr = getattr(
                QtWebEngineWidgets.QWebEngineSettings,
                "LocalContentCanAccessFileUrls",
                None,
            )
            if plugins_attr is not None:
                settings.setAttribute(plugins_attr, True)
            if pdf_attr is not None:
                settings.setAttribute(pdf_attr, True)
                self._web_pdf_capable = settings.testAttribute(pdf_attr)
            if local_remote_attr is not None:
                settings.setAttribute(local_remote_attr, True)
            if local_file_attr is not None:
                settings.setAttribute(local_file_attr, True)
            logger.info(
                "QtWebEngine settings: "
                f"PluginsEnabled={settings.testAttribute(plugins_attr) if plugins_attr else 'n/a'} "
                f"PdfViewerEnabled={settings.testAttribute(pdf_attr) if pdf_attr else 'n/a'} "
                f"LocalContentCanAccessRemoteUrls={settings.testAttribute(local_remote_attr) if local_remote_attr else 'n/a'} "
                f"LocalContentCanAccessFileUrls={settings.testAttribute(local_file_attr) if local_file_attr else 'n/a'}"
            )
        except Exception:
            self._web_pdf_capable = False
        self._web_view.loadFinished.connect(self._on_web_load_finished)
        self._web_view.loadStarted.connect(
            lambda: logger.info("QtWebEngine load started")
        )
        try:
            self._web_view.renderProcessTerminated.connect(
                lambda *_: logger.warning("QtWebEngine render process terminated")
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed connecting renderProcessTerminated signal: %s", exc)
        self._web_container = QtWidgets.QWidget(self)
        web_layout = QtWidgets.QVBoxLayout(self._web_container)
        web_layout.setContentsMargins(0, 0, 0, 0)
        web_layout.setSpacing(0)
        web_layout.addWidget(self._web_view)
        self._stack.addWidget(self._web_container)

    def _load_web_embed_pdf(self, path: Path) -> None:
        """Load a PDF in WebEngine via an HTML wrapper <embed>."""
        if self._web_view is None:
            return
        base_url = QtCore.QUrl.fromLocalFile(str(path.parent) + "/")
        pdf_url = QtCore.QUrl.fromLocalFile(str(path)).toString()
        html = f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    html, body {{ margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:#202124; }}
    #pdf {{ width:100%; height:100%; border:0; }}
  </style>
</head>
<body>
  <embed id="pdf" src="{pdf_url}" type="application/pdf" />
</body>
</html>
        """.strip()
        self._web_view.setHtml(html, base_url)

    def _on_web_load_finished(self, ok: bool) -> None:
        """Check web load result; retry with PDF.js or report error on failure."""
        path = self._web_loading_path
        source_path = self._web_loading_source_path or path
        if path is None:
            return
        if not ok and not self._pdfjs_active:
            self._fallback_from_web(
                path, "loadFinished returned False", source_path=source_path
            )
            self._web_loading_path = None
            self._web_loading_source_path = None
            return

        if self._pdfjs_active:
            # Verify PDF.js actually rendered; otherwise fall back.
            # Allow extra time for larger PDFs to parse.
            def probe_pdfjs(attempts_left: int = 120) -> None:
                def _after_pdfjs_probe(result: object) -> None:
                    # Abort if another PDF load started meanwhile.
                    if (
                        self._web_loading_path is not None
                        and self._web_loading_path != path
                    ):
                        return

                    err = ""
                    spans = 0
                    rendered_pages = 0
                    pdf_loaded = False
                    pdfjs_ready = False
                    has_pdfjs = False
                    ready_state = ""
                    try:
                        if isinstance(result, dict):
                            err = str(result.get("err", "") or "")
                            spans = int(result.get("spans", 0))
                            rendered_pages = int(result.get("renderedPages", 0) or 0)
                            pdf_loaded = bool(result.get("pdfLoaded", False))
                            pdfjs_ready = bool(result.get("ready", False))
                            has_pdfjs = bool(result.get("hasPdfjs", False))
                            ready_state = str(result.get("state", "") or "")
                    except Exception:
                        err = ""
                        spans = 0
                        rendered_pages = 0
                        pdf_loaded = False
                        pdfjs_ready = False
                        has_pdfjs = False
                        ready_state = ""
                    if err:
                        self._fallback_from_web(
                            path, f"PDF.js error: {err}", source_path=source_path
                        )
                        return
                    if not pdfjs_ready and attempts_left > 0:
                        QtCore.QTimer.singleShot(
                            250, lambda: probe_pdfjs(attempts_left - 1)
                        )
                        return
                    if not pdfjs_ready:
                        logger.warning(
                            "PDF.js probe inconclusive for %s "
                            "(readyState=%r hasPdfjs=%s); keeping WebEngine active.",
                            path,
                            ready_state,
                            has_pdfjs,
                        )
                        self._pdf_path = source_path
                        self._web_loading_path = None
                        self._web_loading_source_path = None
                        self._apply_reader_enabled_to_web()
                        self._emit_reader_availability()
                        return
                    if not pdf_loaded and attempts_left > 0:
                        QtCore.QTimer.singleShot(
                            250, lambda: probe_pdfjs(attempts_left - 1)
                        )
                        return
                    # If the document loaded successfully, consider PDF.js
                    # active even if rendering is still in progress.
                    if not pdf_loaded:
                        logger.warning(
                            "PDF.js load still pending for %s "
                            "(readyState=%r spans=%s renderedPages=%s); keeping WebEngine active.",
                            path,
                            ready_state,
                            spans,
                            rendered_pages,
                        )
                        self._pdf_path = source_path
                        self._web_loading_path = None
                        self._web_loading_source_path = None
                        self._apply_reader_enabled_to_web()
                        self._emit_reader_availability()
                        return
                    self._pdf_path = source_path
                    self._web_loading_path = None
                    self._web_loading_source_path = None
                    logger.info(f"QtWebEngine PDF.js viewer active for {path}")
                    self._apply_reader_enabled_to_web()
                    self._apply_ocr_assist_enabled_to_web()
                    self._apply_keyword_config_to_web()
                    self.fit_to_width()
                    self._emit_reader_availability()

                try:
                    if self._web_view is None or not self._pdfjs_active:
                        return
                    run_javascript_json(
                        self._web_view.page(),
                        """(() => {
  const err = document.body ? (document.body.getAttribute("data-pdfjs-error") || "") : "";
  const spans = (window.__annolidSpans || []).length;
  const renderedPages = (window.__annolidRenderedPages || 0);
  const pdfLoaded = !!window.__annolidPdfLoaded;
  const ready = !!window.__annolidPdfjsReady;
  const hasPdfjs = (typeof pdfjsLib !== 'undefined') && !!pdfjsLib;
  const state = document && document.readyState ? document.readyState : '';
  return {err, spans, renderedPages, pdfLoaded, ready, hasPdfjs, state};
})()""",
                        _after_pdfjs_probe,
                    )
                except Exception:
                    self._fallback_from_web(
                        path, "PDF.js probe failed", source_path=source_path
                    )

            probe_pdfjs()
            return

        def _after_probe(result: object) -> None:
            ok_result = False
            try:
                if isinstance(result, dict):
                    ok_result = bool(result.get("hasPdf", False))
                    plugins = str(result.get("plugins", ""))
                    ua = str(result.get("ua", ""))
                    logger.info(
                        "QtWebEngine PDF probe: "
                        f"hasPdf={ok_result} plugins={plugins!r} ua={ua!r}"
                    )
                else:
                    ok_result = bool(result)
            except Exception:
                ok_result = False
            if not ok_result:
                self._fallback_from_web(
                    path,
                    "PDF mimeType not available in WebEngine",
                    source_path=source_path,
                )
                return
            self._pdf_path = source_path
            self._web_loading_path = None
            self._web_loading_source_path = None
            logger.info(f"QtWebEngine PDF plugin detected for {path}")
            self._emit_reader_availability()

        try:
            run_javascript_json(
                self._web_view.page(),
                """(() => {
  const mt = (navigator.mimeTypes && navigator.mimeTypes['application/pdf']) ? true : false;
  const plugins = navigator.plugins ? Array.from(navigator.plugins).map(p => p.name).join('|') : '';
  const hasPdf = mt || /pdf/i.test(plugins);
  return {hasPdf, plugins, ua: navigator.userAgent};
})()""",
                _after_probe,
            )
        except Exception:
            self._fallback_from_web(
                path, "JS mimeType probe threw", source_path=source_path
            )

    def _fallback_from_web(
        self, path: Path, reason: str, *, source_path: Optional[Path] = None
    ) -> None:
        """Retry with bundled PDF.js when switching from embed mode, else report error."""
        source_path = source_path or path
        if "invalid pdf structure" in str(reason or "").lower():
            repaired = self._attempt_repair_pdf(path, reason="pdfjs-invalid-structure")
            if repaired is not None:
                path = repaired
        # Try an in-place PDF.js viewer when switching away from the Chromium PDF plugin.
        if self._web_view is not None and not self._pdfjs_active:
            pdfjs_loaded = self._load_pdfjs_viewer(path)
            if pdfjs_loaded:
                logger.warning(
                    f"QtWebEngine PDF plugin missing; using PDF.js viewer for {path} ({reason})"
                )
                self._pdf_path = source_path
                self._web_loading_path = None
                self._web_loading_source_path = None
                self._use_web_engine = True
                self._pdfjs_active = True
                self._set_controls_for_web(True)
                self._stack.setCurrentWidget(self._web_container)
                self._apply_reader_enabled_to_web()
                self._emit_reader_availability()
                return
        self._use_web_engine = False
        self._pdfjs_active = False
        try:
            detail = (
                f"Unable to open PDF:\n{source_path.name}\n\n"
                f"Reason: {reason}\n\n"
                "QtWebEngine is required to view PDF files.\n"
                'Install it with: pip install "annolid[webengine]" (PySide6-WebEngine).'
            )
            if hasattr(self, "_show_webengine_unavailable"):
                self._show_webengine_unavailable(detail)
            else:
                stack = getattr(self, "_stack", None)
                if stack is not None:
                    stack.setCurrentIndex(0)
                self._set_controls_for_web(False)
            logger.error("WebEngine PDF viewer failed for %s: %s", path, reason)
            try:
                QtWidgets.QMessageBox.warning(
                    self,
                    "PDF Open Failed",
                    f"Unable to open PDF:\n{source_path.name}\n\nReason: {reason}",
                )
            except (RuntimeError, TypeError) as exc:
                logger.debug("Skipping PDF failure message box: %s", exc)
        finally:
            self._web_loading_path = None
            self._web_loading_source_path = None

    def _build_web_context_menu(self) -> QtWidgets.QMenu:
        if self._web_view is None:
            return QtWidgets.QMenu(self)
        page = self._web_view.page()
        try:
            if hasattr(page, "createStandardContextMenu"):
                menu = page.createStandardContextMenu()
                if menu is not None:
                    return menu
        except Exception as exc:
            logger.debug("Failed creating QWebEnginePage context menu: %s", exc)
        try:
            if hasattr(self._web_view, "createStandardContextMenu"):
                menu = self._web_view.createStandardContextMenu()
                if menu is not None:
                    return menu
        except Exception as exc:
            logger.debug("Failed creating QWebEngineView context menu: %s", exc)
        return QtWidgets.QMenu(self)

    @QtCore.Slot(QtCore.QPoint)
    def _show_web_context_menu(self, position: QtCore.QPoint) -> None:
        if self._web_view is None:
            return
        page = self._web_view.page()
        global_pos = self._web_view.mapToGlobal(position)

        def show_menu(selection: object) -> None:
            selected_text = (str(selection) if selection is not None else "").strip()
            if not selected_text:
                selected_text = (self._web_view.selectedText() or "").strip()
            if selected_text:
                self._update_selection_cache(selected_text)
            else:
                self._clear_selection_cache()
            menu = self._build_web_context_menu()
            menu.insertSeparator(menu.actions()[0] if menu.actions() else None)
            lookup_action = QtWidgets.QAction("Look up in dictionary…", self)
            lookup_action.setEnabled(bool(self._extract_single_word(selected_text)))
            lookup_action.triggered.connect(
                lambda: self._request_dictionary_lookup(
                    selected_text, global_pos=global_pos
                )
            )
            menu.insertAction(
                menu.actions()[0] if menu.actions() else None, lookup_action
            )
            lookup_save_action = QtWidgets.QAction("Look up and save to notes", self)
            lookup_save_action.setEnabled(
                bool(self._extract_single_word(selected_text))
            )
            lookup_save_action.triggered.connect(
                lambda: self._request_dictionary_lookup(
                    selected_text, global_pos=global_pos, save_to_notes=True
                )
            )
            menu.insertAction(
                menu.actions()[0] if menu.actions() else None, lookup_save_action
            )
            explain_action = QtWidgets.QAction("Explain with Annolid Bot", self)
            explain_action.setEnabled(bool(selected_text))
            explain_action.triggered.connect(
                lambda: self._request_bot_explanation(selected_text)
            )
            menu.insertAction(
                menu.actions()[0] if menu.actions() else None, explain_action
            )
            speak_action = QtWidgets.QAction("Speak selection", self)
            speak_action.setEnabled(not self._speaking)
            speak_action.triggered.connect(
                lambda: self._speak_web_selection(selected_text)
            )
            menu.insertAction(
                menu.actions()[0] if menu.actions() else None, speak_action
            )
            menu.exec_(global_pos)

        # Use DOM selection for PDF.js (QWebEngineView.selectedText can be empty).
        try:
            page.runJavaScript(
                """(() => {
  const sel = window.getSelection ? window.getSelection() : null;
  if (!sel || sel.isCollapsed) return '';
  return sel.toString();
})()""",
                show_menu,
            )
        except Exception:
            show_menu(None)

    def _speak_web_selection(self, selected_text: str = "") -> None:
        if self._speaking:
            return
        if self._web_view is None:
            return

        def start_with_chunks(payload: object) -> None:
            raw_texts: list[str] = []
            raw_indices: list[int] = []
            if isinstance(payload, dict):
                maybe_texts = payload.get("texts") or []
                maybe_indices = payload.get("indices") or []
                try:
                    raw_texts = [str(t) for t in maybe_texts]
                    raw_indices = [int(i) for i in maybe_indices]
                except Exception:
                    raw_texts = []
                    raw_indices = []
            if raw_texts and raw_indices and len(raw_texts) == len(raw_indices):
                groups, sentences, span_text_map = group_web_spans_into_sentences(
                    raw_texts, raw_indices
                )
                if groups and sentences and len(groups) == len(sentences):
                    # Reset click-to-read offsets so selection speech always starts at index 0.
                    self._reader_chunk_base = 0
                    self._reader_queue_offset = 0
                    self._reader_queue = list(sentences)
                    self._reader_pages = [int(self._current_page) + 1] * len(sentences)
                    self._reader_spans = [list(g) for g in groups]
                    self._web_selected_span_text = span_text_map
                    self._web_sentence_span_groups = groups
                    self._web_sentence_span_slices = []
                    self._highlight_mode = "web-sentence"
                    self._speak_text(" ".join(sentences), chunks=sentences)
                    return
            # Fallback: speak selection as a whole.
            self._highlight_mode = "web"
            cleaned = (selected_text or "").strip()
            if cleaned:
                self._speak_text(cleaned)
                return
            if (
                self._selection_cache
                and (time.monotonic() - self._selection_cache_time) < 2.0
            ):
                self._speak_text(self._selection_cache)
                return
            self._speak_from_clipboard()

        try:
            run_javascript_json(
                self._web_view.page(),
                """(() => {
  const result = {texts: [], indices: []};
  const spans = window.__annolidSpans || [];
  const sel = window.getSelection ? window.getSelection() : null;
  if (!sel || sel.isCollapsed || !spans.length) return result;
  const ranges = [];
  for (let i = 0; i < sel.rangeCount; i++) ranges.push(sel.getRangeAt(i));
  spans.forEach((span, idx) => {
    for (const r of ranges) {
      if (r.intersectsNode(span)) {
        const text = span.textContent || "";
        if (text.trim().length) {
          result.texts.push(text);
          result.indices.push(idx);
        }
        break;
      }
    }
  });
  return result;
})()""",
                start_with_chunks,
            )
        except Exception:
            start_with_chunks({})

    def _speak_from_clipboard(self) -> None:
        if self._web_view is None:
            return
        try:
            clipboard = QtWidgets.QApplication.clipboard()
        except Exception:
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
            return
        try:
            self._web_view.page().triggerAction(copy_action)
        except Exception:
            return

        def consume() -> None:
            text = (clipboard.text() or "").strip()
            if text and text != original:
                self._update_selection_cache(text)
                self._speak_text(text)
            else:
                QtWidgets.QToolTip.showText(
                    QtGui.QCursor.pos(),
                    "No selection detected.",
                )
            # Restore clipboard to reduce surprises.
            if original is not None:
                clipboard.setText(original)

        from annolid.gui.qt_threads import safe_single_shot

        safe_single_shot(self, 120, consume)

    def _apply_reader_enabled_to_web(self) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        enabled_value = "true" if self._reader_enabled else "false"
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidSetReaderEnabled && "
                f"window.__annolidSetReaderEnabled({enabled_value});"
            )
        except Exception as exc:
            logger.debug("Failed applying reader_enabled to PDF.js: %s", exc)

    def _apply_ocr_assist_enabled_to_web(self) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        enabled_value = (
            "true" if bool(getattr(self, "_ocr_assist_enabled", True)) else "false"
        )
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidSetOcrAssistEnabled && "
                f"window.__annolidSetOcrAssistEnabled({enabled_value});"
            )
        except Exception as exc:
            logger.debug("Failed applying ocr_assist_enabled to PDF.js: %s", exc)

    def _apply_skip_fillers_to_web(self) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        enabled_value = (
            "true" if bool(getattr(self, "_skip_fillers", True)) else "false"
        )
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidSetSkipFillers && "
                f"window.__annolidSetSkipFillers({enabled_value});"
            )
        except Exception as exc:
            logger.debug("Failed applying skip_fillers to PDF.js: %s", exc)

    def _sync_reader_state_to_web(
        self, state: str, current: int = 0, total: int = 0
    ) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        state_js = _js_literal(str(state or "idle"))
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidSetReaderState && "
                f"window.__annolidSetReaderState({state_js}, {int(current)}, {int(total)});"
            )
        except Exception as exc:
            logger.debug("Failed syncing reader state to PDF.js: %s", exc)

    def _request_web_page_ocr(
        self, page_num: Optional[int] = None, *, force: bool = True
    ) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        target = int(page_num) if page_num is not None and int(page_num) > 0 else 0
        force_js = "true" if force else "false"
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidRequestOcrForPage && "
                f"window.__annolidRequestOcrForPage({target}, {force_js});"
            )
        except Exception as exc:
            logger.debug("Failed requesting PDF.js page OCR capture: %s", exc)

    def _handle_web_page_changed(self, current_page: int, total_pages: int) -> None:
        """Sync page state reported from the PDF.js viewer back to Python."""
        total = max(0, int(total_pages or 0))
        page_idx = max(0, int(current_page or 1) - 1)
        if total > 0:
            page_idx = min(page_idx, total - 1)
        changed = (page_idx != self._current_page) or (total != self._web_total_pages)
        self._current_page = page_idx
        self._web_total_pages = total
        if changed and total > 0:
            try:
                self.page_changed.emit(self._current_page, self._web_total_pages)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed emitting page_changed for web view: %s", exc)

    def _handle_web_zoom_changed(self, zoom_percent: int) -> None:
        """Sync zoom percentage reported from PDF.js back to Python controls."""
        pct = max(25, min(400, int(zoom_percent or 100)))
        self._zoom = pct / 100.0
        sig = getattr(self, "zoom_changed", None)
        if sig is not None:
            try:
                sig.emit(pct)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed emitting zoom_changed for web view: %s", exc)

    def _scroll_pdfjs_to_page(self, page_num: int) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidScrollToPage && "
                f"window.__annolidScrollToPage({int(page_num)})"
            )
        except Exception as exc:
            logger.debug("Failed scrolling PDF.js to page %s: %s", page_num, exc)

    def _push_user_state_to_web(self) -> None:
        if self._web_view is None:
            return
        if not self._use_web_engine:
            return
        state_js = serialize_pdf_state_for_js(self._pdf_user_state)
        if state_js is None:
            return
        try:
            self._web_view.page().runJavaScript(
                f"(() => {{ window.__annolidUserState = {state_js}; }})()"
            )
        except Exception as exc:
            logger.debug("Failed pushing PDF user state to web view: %s", exc)

    def _open_notes_and_select_web(self, note_id: str) -> None:
        if not note_id:
            return
        if self._web_view is None:
            return
        if not self._use_web_engine:
            return
        try:
            note_id_js = json.dumps(str(note_id), ensure_ascii=False)
        except (TypeError, ValueError):
            return
        try:
            self._web_view.page().runJavaScript(
                f"window.__annolidOpenNotesAndSelect && window.__annolidOpenNotesAndSelect({note_id_js});"
            )
        except Exception as exc:
            logger.debug("Failed opening notes panel for %s: %s", note_id, exc)

    def _open_scholar_citations(self, payload: object) -> None:
        if not _WEBENGINE_AVAILABLE:
            return
        if QtWebEngineWidgets is None:
            return

        data = payload if isinstance(payload, dict) else {}
        raw_items = data.get("items") if isinstance(data, dict) else None
        items: list[dict[str, str]] = []
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                url = str(entry.get("url") or "").strip()
                if not url:
                    continue
                title = str(entry.get("title") or "").strip()
                number = str(entry.get("number") or "").strip()
                query = str(entry.get("query") or "").strip()
                items.append(
                    {
                        "url": url,
                        "title": title,
                        "number": number,
                        "query": query,
                    }
                )
        if not items:
            return

        group_label = str(data.get("groupLabel") or "").strip()
        active_index = 0
        try:
            active_index = int(data.get("activeIndex") or 0)
        except Exception:
            active_index = 0
        active_index = max(0, min(active_index, len(items) - 1))

        self._scholar_items = items
        self._scholar_index = active_index
        self._scholar_group_label = group_label

        dialog = self._scholar_dialog
        if dialog is None:
            dialog = QtWidgets.QDialog(self)
            dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
            dialog.setModal(False)
            dialog.resize(980, 720)
            dialog.setWindowTitle("Google Scholar")

            layout = QtWidgets.QVBoxLayout(dialog)
            layout.setContentsMargins(10, 10, 10, 10)
            layout.setSpacing(8)

            header = QtWidgets.QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(8)

            label = QtWidgets.QLabel(dialog)
            label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            label.setStyleSheet("font-weight: 600;")
            counter = QtWidgets.QLabel(dialog)
            counter.setStyleSheet("color: #666;")

            prev_btn = QtWidgets.QToolButton(dialog)
            prev_btn.setText("‹")
            prev_btn.setAutoRaise(True)
            next_btn = QtWidgets.QToolButton(dialog)
            next_btn.setText("›")
            next_btn.setAutoRaise(True)

            open_btn = QtWidgets.QToolButton(dialog)
            open_btn.setText("Open in browser")
            open_btn.setAutoRaise(True)

            close_btn = QtWidgets.QToolButton(dialog)
            close_btn.setText("✕")
            close_btn.setAutoRaise(True)

            header.addWidget(label, 1)
            header.addWidget(counter, 0)
            header.addWidget(prev_btn, 0)
            header.addWidget(next_btn, 0)
            header.addWidget(open_btn, 0)
            header.addWidget(close_btn, 0)
            layout.addLayout(header, 0)

            web_view = QtWebEngineWidgets.QWebEngineView(dialog)
            layout.addWidget(web_view, 1)

            def cleanup() -> None:
                self._scholar_dialog = None
                self._scholar_web_view = None
                self._scholar_label = None
                self._scholar_counter = None
                self._scholar_prev_btn = None
                self._scholar_next_btn = None
                self._scholar_open_btn = None

            dialog.destroyed.connect(lambda *_: cleanup())

            def nav(delta: int) -> None:
                if not self._scholar_items:
                    return
                self._scholar_index = max(
                    0,
                    min(self._scholar_index + int(delta), len(self._scholar_items) - 1),
                )
                self._update_scholar_dialog()

            def open_in_browser() -> None:
                url = self._current_scholar_url()
                if not url:
                    return
                try:
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))
                except Exception:
                    return

            prev_btn.clicked.connect(lambda: nav(-1))
            next_btn.clicked.connect(lambda: nav(1))
            open_btn.clicked.connect(open_in_browser)
            close_btn.clicked.connect(dialog.close)

            self._scholar_dialog = dialog
            self._scholar_web_view = web_view
            self._scholar_label = label
            self._scholar_counter = counter
            self._scholar_prev_btn = prev_btn
            self._scholar_next_btn = next_btn
            self._scholar_open_btn = open_btn

        self._update_scholar_dialog()
        try:
            self._scholar_dialog.show()
            self._scholar_dialog.raise_()
            self._scholar_dialog.activateWindow()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing Google Scholar dialog: %s", exc)

    def _current_scholar_url(self) -> str:
        try:
            if not self._scholar_items:
                return ""
            idx = max(0, min(int(self._scholar_index), len(self._scholar_items) - 1))
            return str(self._scholar_items[idx].get("url") or "")
        except Exception:
            return ""

    def _update_scholar_dialog(self) -> None:
        if self._scholar_dialog is None:
            return
        items = self._scholar_items
        if not items:
            try:
                self._scholar_dialog.close()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed closing empty Scholar dialog: %s", exc)
            return
        idx = max(0, min(int(self._scholar_index), len(items) - 1))
        item = items[idx]
        label_text = self._scholar_group_label or ""
        if not label_text:
            nums = [str(it.get("number") or "").strip() for it in items]
            nums = [n for n in nums if n]
            label_text = "[" + ", ".join(nums) + "]" if nums else "Citation"
        title = str(item.get("title") or "").strip()
        if title:
            label_text = f"{label_text}  —  {title}"
        if self._scholar_label is not None:
            try:
                self._scholar_label.setText(label_text)
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating Scholar dialog label: %s", exc)
        if self._scholar_counter is not None:
            try:
                self._scholar_counter.setText(f"{idx + 1} / {len(items)}")
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating Scholar dialog counter: %s", exc)
        if self._scholar_prev_btn is not None:
            try:
                self._scholar_prev_btn.setEnabled(idx > 0)
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating Scholar previous button: %s", exc)
        if self._scholar_next_btn is not None:
            try:
                self._scholar_next_btn.setEnabled(idx + 1 < len(items))
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed updating Scholar next button: %s", exc)
        url = str(item.get("url") or "").strip()
        if url and self._scholar_web_view is not None:
            try:
                self._scholar_web_view.load(QtCore.QUrl(url))
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed loading Scholar URL %s: %s", url, exc)


__all__ = [
    "PdfWebBridgeMixin",
    "QtWebChannel",
    "QtWebEngineWidgets",
    "_AnnolidWebEnginePage",
    "_PDFJS_BENIGN_CONSOLE_PATTERNS",
    "_WEBCHANNEL_AVAILABLE",
    "_WEBENGINE_AVAILABLE",
    "_build_annolid_webengine_page_class",
    "_build_pdfjs_viewer_html",
    "_create_ephemeral_web_profile",
    "_ensure_webengine_loaded",
    "_is_benign_pdfjs_console_message",
    "_js_literal",
]
