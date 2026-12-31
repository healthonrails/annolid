"""PDF viewer implementation.

The public entrypoint is `annolid.gui.widgets.pdf_viewer.PdfViewerWidget`.
QtWebEngine/PDF.js helpers live in `annolid.gui.widgets.pdf_web_bridge` and
highlight/selection/bookmark/note/reading-anchor helpers live in
`annolid.gui.widgets.pdf_annotation_overlay`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets.pdf_annotation_overlay import PdfAnnotationOverlayMixin
from annolid.gui.widgets.pdf_speech_controller import (
    _SpeakTextTask,
    build_tts_settings_snapshot,
)
from annolid.gui.widgets.pdf_user_state import (
    MAX_READING_LOG_ENTRIES,
    STATE_VERSION,
    build_keyword_highlight_state_update,
    build_note_entry,
    build_reading_stopped_update,
    deep_merge_pdf_state,
    delete_pdf_state,
    extract_keyword_highlight_state,
    extract_reading_position,
    extract_stopped_reading_anchor,
    load_pdf_state,
    merge_incoming_pdf_user_state,
    normalize_reading_log_entries,
    normalize_reading_log_event,
    pdf_state_dir,
    pdf_state_key,
    pdf_state_path,
    prepend_pdf_note,
    save_pdf_state,
    serialize_pdf_state_for_js,
    toggle_page_bookmark,
)
from annolid.gui.widgets.pdf_viewer_bridge import (
    _OcrPdfPageTask,
    _PdfReaderBridge,
    _SpeakToken,
)
from annolid.gui.widgets.pdf_viewer_server import (
    _ensure_pdfjs_http_server,
    _register_pdfjs_http_pdf,
    _register_pdfjs_http_viewer_html,
)
from annolid.gui.widgets.pdf_web_bridge import (
    PdfWebBridgeMixin,
    QtWebChannel,
    QtWebEngineWidgets,
    _AnnolidWebEnginePage,
    _PDFJS_BENIGN_CONSOLE_PATTERNS,
    _WEBCHANNEL_AVAILABLE,
    _WEBENGINE_AVAILABLE,
    _build_annolid_webengine_page_class,
    _build_pdfjs_viewer_html,
    _create_ephemeral_web_profile,
    _ensure_webengine_loaded,
    _is_benign_pdfjs_console_message,
    _js_literal,
    _register_webengine_sync_listener,
)
from annolid.gui.widgets.webengine_lifecycle import release_webengine_view
from annolid.services.pdf_parsing import pdf_needs_repair_hint, repair_pdf
from annolid.services.speech_highlighting import (
    TimedHighlightUnit,
    is_speakable_text,
    normalize_speech_text,
)
from annolid.utils.logger import logger

# Keep compatibility imports referenced cleanly for downstream tests/callers.
_COMPAT_WEB_BRIDGE_EXPORTS = (
    _AnnolidWebEnginePage,
    _PDFJS_BENIGN_CONSOLE_PATTERNS,
    _PdfReaderBridge,
    _create_ephemeral_web_profile,
    _js_literal,
    QtWebChannel,
    QtWebEngineWidgets,
)


def _sync_webengine_compat_globals(
    webengine_widgets: object,
    webchannel: object,
    webengine_available: bool,
    webchannel_available: bool,
    annolid_page_cls: object,
) -> None:
    global \
        QtWebEngineWidgets, \
        QtWebChannel, \
        _WEBENGINE_AVAILABLE, \
        _WEBCHANNEL_AVAILABLE, \
        _AnnolidWebEnginePage
    QtWebEngineWidgets = webengine_widgets  # type: ignore[assignment]
    QtWebChannel = webchannel  # type: ignore[assignment]
    _WEBENGINE_AVAILABLE = webengine_available
    _WEBCHANNEL_AVAILABLE = webchannel_available
    _AnnolidWebEnginePage = annolid_page_cls


_register_webengine_sync_listener(
    _sync_webengine_compat_globals,
    key=__name__,
)


# NOTE: The PDF.js HTTP server and the Qt WebChannel bridge are implemented in
# `annolid.gui.widgets.pdf_viewer_server` and `annolid.gui.widgets.pdf_viewer_bridge`.
class PdfViewerWidget(PdfWebBridgeMixin, PdfAnnotationOverlayMixin, QtWidgets.QWidget):
    """PDF viewer powered by embedded QtWebEngine and PDF.js."""

    _WEBENGINE_UNAVAILABLE_MESSAGE = (
        "QtWebEngine is required to view PDF files.\n"
        'Install it with: pip install "annolid[webengine]" (PySide6-WebEngine).'
    )

    selection_ready = QtCore.Signal(str)
    page_changed = QtCore.Signal(int, int)
    zoom_changed = QtCore.Signal(int)
    controls_enabled_changed = QtCore.Signal(bool)
    bookmarks_changed = QtCore.Signal(list)
    reader_state_changed = QtCore.Signal(str, int, int)
    reader_sentence_changed = QtCore.Signal(str)
    reader_availability_changed = QtCore.Signal(bool, str)
    reading_log_event = QtCore.Signal(dict)
    keyword_config_changed = QtCore.Signal(list, bool, bool)
    ocr_status_changed = QtCore.Signal(str)
    panel_toggle_requested = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.text_view: Optional[QtWidgets.QTextEdit] = None
        self._pdf_path: Optional[Path] = None
        self._pdf_key: str = ""
        self._pdf_user_state: dict[str, object] = {}
        self._pdf_user_state_pending: Optional[dict[str, object]] = None
        self._pdf_user_state_timer = QtCore.QTimer(self)
        self._pdf_user_state_timer.setSingleShot(True)
        self._pdf_user_state_timer.timeout.connect(self._flush_pdf_user_state_to_disk)
        self._reading_log: list[dict[str, object]] = []
        self._current_page = 0
        self._web_total_pages = 0
        self._zoom = 1.25
        self._rotation = 0
        self._thread_pool = QtCore.QThreadPool(self)
        self._web_view = None
        self._web_profile = None
        self._web_container = None
        self._web_loading_path: Optional[Path] = None
        self._web_loading_source_path: Optional[Path] = None
        self._web_pdf_capable = False
        self._use_web_engine = False
        self._pdfjs_active = False
        self._web_mode_active = False
        self._speaking = False
        self._speak_session_id = 0
        self._selection_cache = ""
        self._selection_cache_time = 0.0
        self._dictionary_lookup_id = ""
        self._dictionary_popup_pos: Optional[QtCore.QPoint] = None
        self._dictionary_save_to_notes = False
        self._dictionary_note_anchor: Optional[dict[str, float]] = None
        self._active_dictionary_dialog: Optional[QtWidgets.QDialog] = None
        self._scholar_dialog: Optional[QtWidgets.QDialog] = None
        self._scholar_web_view = None
        self._scholar_items: list[dict[str, str]] = []
        self._scholar_index = 0
        self._scholar_group_label = ""
        self._scholar_label = None
        self._scholar_counter = None
        self._scholar_prev_btn = None
        self._scholar_next_btn = None
        self._scholar_open_btn = None
        self._highlight_mode: Optional[str] = None
        self._selection_anchor_start: Optional[int] = None
        self._selection_anchor_end: Optional[int] = None
        self._text_sentence_spans: list[tuple[int, int]] = []
        self._web_sentence_span_groups: list[list[int]] = []
        self._web_sentence_span_slices: list[list[dict[str, int]]] = []
        self._web_selected_span_text: Dict[int, str] = {}
        self._word_highlight_timer: Optional[QtCore.QTimer] = None
        self._word_highlight_units: list[object] = []
        self._word_highlight_durations_ms: list[int] = []
        self._word_highlight_index = 0
        self._word_highlight_schedule: list[TimedHighlightUnit] = []
        self._word_highlight_started_at = 0.0
        self._word_highlight_active_idx = -1
        self._active_text_sentence_span: Optional[tuple[int, int]] = None
        self._active_text_keyword_spans: list[tuple[int, int]] = []
        self._highlight_keywords: list[str] = []
        self._keyword_highlighting_enabled = True
        self._auto_keyword_highlighting_enabled = False
        # Prefer PDF.js by default (Chromium <embed> is not scriptable).
        self._force_pdfjs = True
        self._bookmarks: list[dict[str, object]] = []
        self._web_channel = None
        self._reader_bridge = None
        self._reader_enabled = True
        self._skip_fillers = True
        self._ocr_assist_enabled = True
        self._ocr_generation = 0
        self._ocr_in_flight: set[tuple[int, int]] = set()
        self._ocr_pending_queue: list[dict[str, object]] = []
        self._ocr_runtime_unavailable = False
        self._ocr_pages_cache: dict[int, dict[str, object]] = {}
        self._ocr_status_text = ""
        self._pdf_repair_attempted: set[str] = set()
        self._reader_state = "idle"
        self._reader_current_sentence = ""
        self._reader_queue: list[str] = []
        self._reader_spans: list[list[int]] = []
        self._reader_pages: list[int] = []
        self._reader_queue_offset = 0
        self._reader_current_index = 0
        self._reader_total = 0
        self._reader_chunk_base = 0
        self._reader_pause_requested = False
        self._reader_stop_requested = False
        self._reader_pending_restart: Optional[int] = None
        self._active_speak_token: Optional[_SpeakToken] = None
        self._last_reader_stop_log_ts = 0.0
        _ensure_webengine_loaded()
        self._build_ui()
        logger.info(
            f"QtWebEngine available={bool(_WEBENGINE_AVAILABLE)}, "
            f"pdf_capable={bool(self._web_pdf_capable)}"
        )

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self._stack = QtWidgets.QStackedWidget(self)

        # Placeholder shown when QtWebEngine is unavailable or fails to load.
        unavailable_container = QtWidgets.QWidget(self)
        unavailable_layout = QtWidgets.QVBoxLayout(unavailable_container)
        unavailable_layout.setContentsMargins(16, 16, 16, 16)
        unavailable_layout.addStretch(1)

        self._unavailable_label = QtWidgets.QLabel(
            self._WEBENGINE_UNAVAILABLE_MESSAGE, self
        )
        self._unavailable_label.setAlignment(QtCore.Qt.AlignCenter)
        self._unavailable_label.setWordWrap(True)
        self._unavailable_label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        unavailable_layout.addWidget(self._unavailable_label)
        unavailable_layout.addStretch(1)

        self._stack.addWidget(unavailable_container)

        # Embedded web-based PDF viewer (Chromium / PDF.js).
        self._init_web_view()

        layout.addWidget(self._stack, 1)
        # Even when Chromium's built-in PDF plugin is unavailable, we can still
        # render PDFs via the bundled PDF.js viewer.
        self._use_web_engine = bool(_WEBENGINE_AVAILABLE and self._web_view is not None)
        if _WEBENGINE_AVAILABLE and not self._web_pdf_capable:
            logger.info(
                "QtWebEngine PDF plugin support appears disabled; PDF.js will be used instead."
            )
        if self._use_web_engine and self._web_container is not None:
            self._stack.setCurrentWidget(self._web_container)
        self._emit_reader_availability()

    def _show_webengine_unavailable(self, message: Optional[str] = None) -> None:
        text = str(message or self._WEBENGINE_UNAVAILABLE_MESSAGE)
        label = getattr(self, "_unavailable_label", None)
        if label is not None:
            try:
                label.setText(text)
            except (AttributeError, RuntimeError):
                pass
        stack = getattr(self, "_stack", None)
        if stack is not None:
            try:
                stack.setCurrentIndex(0)
            except (AttributeError, RuntimeError):
                pass
        self._set_controls_for_web(False)
        self._emit_reader_availability()

    def load_pdf(self, pdf_path: str) -> None:
        """Load a PDF file and render it in QtWebEngine / PDF.js."""
        source_path = Path(pdf_path)
        if not source_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        # Stop any active TTS reading / highlight session before switching documents.
        self._stop_speech_for_transition()
        path = self._maybe_repair_pdf(source_path, reason="load")

        self._rotation = 0
        self._current_page = 0
        self._web_total_pages = 0
        self._pdf_path = source_path
        self._ocr_generation = int(getattr(self, "_ocr_generation", 0) or 0) + 1
        self._ocr_in_flight = set()
        self._ocr_pending_queue = []
        self._ocr_runtime_unavailable = False
        self._ocr_pages_cache = {}
        try:
            self._pdf_key = pdf_state_key(source_path)
        except Exception:
            self._pdf_key = ""
        try:
            from annolid.services.pdf_viewer_ocr import load_pdf_ocr_cache

            self._ocr_pages_cache = load_pdf_ocr_cache(
                source_path,
                cache_dir=pdf_state_dir() / "ocr_cache",
                pdf_key=self._pdf_key,
            )
        except Exception as exc:
            logger.debug("Failed loading cached PDF OCR pages: %s", exc)
            self._ocr_pages_cache = {}
        if self._ocr_pages_cache:
            self._emit_ocr_status(
                f"Loaded OCR layer for {len(self._ocr_pages_cache)} cached page(s)."
            )
        else:
            self._emit_ocr_status("")
        try:
            self._pdf_user_state = load_pdf_state(source_path)
        except Exception:
            self._pdf_user_state = {}
        self._restore_keyword_highlight_state()
        self._reading_log = normalize_reading_log_entries(
            self._pdf_user_state.get("log")
            if isinstance(self._pdf_user_state, dict)
            else None,
            limit=500,
        )

        self._append_reading_log_event(
            {
                "type": "open",
                "label": f"Opened {source_path.name}",
            }
        )

        if self._use_web_engine and self._web_view is not None:
            self._stack.setCurrentWidget(self._web_container)
            self._set_controls_for_web(True)
            self._web_loading_path = path
            self._web_loading_source_path = source_path
            if self._web_pdf_capable and not self._force_pdfjs:
                logger.info(f"Loading PDF with QtWebEngine plugin: {path}")
                self._pdfjs_active = False
                self._set_controls_for_web(True)
                self._load_web_embed_pdf(path)
                self._load_bookmarks_from_path(path)
                self._emit_reader_availability()
            else:
                logger.info(f"Loading PDF with PDF.js viewer: {path}")
                self._pdfjs_active = True
                self._set_controls_for_web(True)
                loaded = self._load_pdfjs_viewer(path)
                if not loaded:
                    logger.error("Failed to load PDF.js viewer for %s.", path)
                    self._use_web_engine = False
                    self._pdfjs_active = False
                    self._clear_bookmarks()
                    self._web_loading_path = None
                    self._web_loading_source_path = None
                    error_msg = f"Failed to load PDF.js viewer for {source_path.name}."
                    self._show_webengine_unavailable(error_msg)
                    raise RuntimeError(error_msg)
                self._clear_bookmarks()
                self._emit_reader_availability()
            return

        self._pdfjs_active = False
        self._clear_bookmarks()
        self._show_webengine_unavailable()
        raise RuntimeError(self._WEBENGINE_UNAVAILABLE_MESSAGE.replace("\n", " "))

    def _pdf_needs_repair_hint(self, path: Path) -> bool:
        return pdf_needs_repair_hint(path)

    def _attempt_repair_pdf(self, path: Path, *, reason: str) -> Optional[Path]:
        key = str(path.resolve())
        if key in self._pdf_repair_attempted:
            return None
        self._pdf_repair_attempted.add(key)
        return repair_pdf(path, reason=reason)

    def _maybe_repair_pdf(self, path: Path, *, reason: str) -> Path:
        if not self._pdf_needs_repair_hint(path):
            return path
        repaired = self._attempt_repair_pdf(path, reason=reason)
        return repaired or path

    def _load_pdfjs_viewer(self, path: Path) -> bool:
        """Load a lightweight PDF.js viewer into the web view."""
        if self._web_view is None:
            return False
        # Serve the entire viewer shell over local HTTP so the document, assets,
        # and target PDF all share one real origin. This is more robust in
        # QtWebEngine than mixing setHtml() with HTTP subresources.
        _ensure_pdfjs_http_server()
        pdf_url = _register_pdfjs_http_pdf(path)
        pdf_b64 = ""
        pdf_key = self._pdf_key or ""
        initial_state = (
            self._pdf_user_state if isinstance(self._pdf_user_state, dict) else {}
        )
        initial_ocr_pages = {
            str(page_num): payload
            for page_num, payload in (
                getattr(self, "_ocr_pages_cache", None) or {}
            ).items()
        }
        html = _build_pdfjs_viewer_html(
            asset_base_url=_ensure_pdfjs_http_server(),
            pdf_key=pdf_key,
            initial_state=initial_state,
            pdf_url=pdf_url,
            pdf_b64=pdf_b64,
            pdf_title=path.name,
            reader_enabled=bool(getattr(self, "_reader_enabled", True)),
            ocr_assist_enabled=bool(getattr(self, "_ocr_assist_enabled", True)),
            initial_ocr_pages=initial_ocr_pages,
            skip_fillers=bool(getattr(self, "_skip_fillers", True)),
        )
        try:
            viewer_url = _register_pdfjs_http_viewer_html(html)
            self._web_view.load(QtCore.QUrl(viewer_url))
            return True
        except Exception as exc:
            logger.info(f"Failed to load PDF.js viewer: {exc}")
            return False

    def fit_to_width(self) -> None:
        """Fit the current PDF view to the available width."""
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidZoomFitWidth && window.__annolidZoomFitWidth();"
                )
            except Exception as exc:
                logger.debug("Failed triggering PDF.js fit-to-width: %s", exc)

    def go_to_page(self, page_num: int) -> None:
        """Navigate to a 1-based page number inside PDF.js."""
        target = max(1, int(page_num or 1))
        total = self.page_count()
        if total > 0:
            target = min(target, total)
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidGoToPage && window.__annolidGoToPage({target});"
                )
            except Exception as exc:
                logger.debug("Failed navigating PDF.js to page %s: %s", target, exc)

    def _change_page(self, delta: int) -> None:
        step = int(delta or 0)
        if step == 0:
            return
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidChangePage && window.__annolidChangePage({step});"
                )
            except Exception as exc:
                logger.debug("Failed changing PDF.js page by %s: %s", step, exc)

    def _set_zoom_factor(self, factor: float) -> None:
        self._zoom = max(0.25, min(4.0, float(factor)))
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidSetZoom && window.__annolidSetZoom({self._zoom:.4f});"
                )
            except Exception as exc:
                logger.debug("Failed setting PDF.js zoom to %s: %s", self._zoom, exc)

    def _reset_zoom(self) -> None:
        self._zoom = 1.0
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidZoomReset && window.__annolidZoomReset();"
                )
            except Exception as exc:
                logger.debug("Failed resetting PDF.js zoom: %s", exc)

    def read_current_page(self) -> None:
        """Start reading aloud from the top of the currently visible PDF page."""
        if not self._reader_enabled:
            self.set_reader_enabled(True)
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidReadCurrentPage && window.__annolidReadCurrentPage();"
                )
            except Exception as exc:
                logger.debug("Failed triggering PDF.js read_current_page: %s", exc)

    def toggle_find_bar(self, open_bar: Optional[bool] = None) -> None:
        """Open, close, or toggle the in-document PDF.js Find bar."""
        if self._web_view is not None and self._pdfjs_active:
            arg = "" if open_bar is None else ("true" if open_bar else "false")
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidToggleFind && window.__annolidToggleFind({arg});"
                )
            except Exception as exc:
                logger.debug("Failed toggling PDF.js find bar: %s", exc)

    def toggle_outline_panel(self, open_panel: Optional[bool] = None) -> None:
        """Open, close, or toggle the PDF.js Table of Contents drawer."""
        if self._web_view is not None and self._pdfjs_active:
            arg = "" if open_panel is None else ("true" if open_panel else "false")
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidToggleOutline && window.__annolidToggleOutline({arg});"
                )
            except Exception as exc:
                logger.debug("Failed toggling PDF.js outline drawer: %s", exc)

    def skip_fillers_enabled(self) -> bool:
        return bool(getattr(self, "_skip_fillers", True))

    def set_skip_fillers_enabled(self, enabled: bool) -> None:
        self._skip_fillers = bool(enabled)
        self._apply_skip_fillers_to_web()

    def current_reader_sentence(self) -> str:
        return str(getattr(self, "_reader_current_sentence", "") or "")

    def _handle_panel_toggle_request(self, panel_key: str) -> None:
        key = str(panel_key or "reader").strip().lower() or "reader"
        sig = getattr(self, "panel_toggle_requested", None)
        if sig is not None:
            try:
                sig.emit(key)
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed emitting panel_toggle_requested: %s", exc)

    def set_active_panel_indicator(self, panel_key: str) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        key_js = _js_literal(str(panel_key or "").strip().lower())
        try:
            self._web_view.page().runJavaScript(
                f"window.__annolidSetActivePanel && window.__annolidSetActivePanel({key_js});"
            )
        except Exception as exc:
            logger.debug("Failed syncing active panel indicator to PDF.js: %s", exc)

    # ---- Reader controls -------------------------------------------------
    def reader_availability(self) -> tuple[bool, str]:
        if not (self._use_web_engine and self._web_view is not None):
            return False, "Reader requires the embedded web view."
        if not self._pdfjs_active:
            return False, "Reader requires PDF.js mode."
        if not (_WEBCHANNEL_AVAILABLE and self._web_channel is not None):
            return False, "Qt WebChannel is unavailable."
        return True, ""

    def reader_state(self) -> tuple[str, int, int]:
        return self._reader_state, self._reader_current_index, self._reader_total

    def reader_enabled(self) -> bool:
        return bool(self._reader_enabled)

    def _emit_reader_availability(self) -> None:
        available, reason = self.reader_availability()
        try:
            self.reader_availability_changed.emit(available, reason)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting reader_availability_changed: %s", exc)

    def set_reader_enabled(self, enabled: bool) -> None:
        self._reader_enabled = bool(enabled)
        if not self._reader_enabled:
            self.stop_reader()
        self._apply_reader_enabled_to_web()

    def toggle_reader_pause_resume(self) -> None:
        if self._reader_state == "reading":
            self._pause_reader()
        elif self._reader_state == "paused":
            self._resume_reader()

    def stop_reader(self) -> None:
        if self._reader_state in {"reading", "paused"}:
            self._log_reader_stop_event()
            self._reader_stop_requested = True
            self._reader_pause_requested = False
            self._cancel_speaking()
            if not self._speaking:
                self._clear_highlight()
                self._reset_reader_state()
        else:
            if self._speaking or self._active_speak_token is not None:
                self._reader_stop_requested = True
                self._reader_pause_requested = False
                self._cancel_speaking()
                self._speaking = False
                self._active_speak_token = None
                self._clear_highlight()
            self._reset_reader_state()

    def reader_next_sentence(self) -> None:
        """Advance to the next sentence in the reader queue."""
        if not self._reader_queue:
            return
        self._jump_reader_to_index(self._reader_current_index + 1)

    def reader_prev_sentence(self) -> None:
        """Go back to the previous sentence in the reader queue."""
        if not self._reader_queue:
            return
        self._jump_reader_to_index(self._reader_current_index - 1)

    def _jump_reader_to_index(self, global_index: int) -> None:
        """Seek to an absolute reader index and restart playback."""
        if not self._reader_queue:
            return
        max_global = self._reader_queue_offset + len(self._reader_queue) - 1
        clamped = max(self._reader_queue_offset, min(max_global, int(global_index)))
        local_index = clamped - self._reader_queue_offset
        self._start_reader_from_local_index(local_index)

    def _pause_reader(self) -> None:
        if self._reader_state != "reading":
            return
        if not self._speaking:
            self._reader_state = "paused"
            self._reader_pause_requested = False
            self._log_reader_stop_event(kind="reader_pause", label="Reader paused")
            try:
                self.reader_state_changed.emit(
                    self._reader_state,
                    self._reader_current_index,
                    self._reader_total,
                )
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug("Failed emitting reader_state_changed on pause: %s", exc)
            self._sync_reader_state_to_web(
                self._reader_state,
                self._reader_current_index,
                self._reader_total,
            )
            return
        self._reader_pause_requested = True
        self._reader_stop_requested = False
        self._cancel_speaking()

    def _resume_reader(self) -> None:
        if self._reader_state != "paused":
            return
        self._append_reading_log_event(
            {"type": "reader_resume", "label": "Reader resumed"}
        )
        local_index = max(0, self._reader_current_index - self._reader_queue_offset)
        self._start_reader_from_local_index(local_index)

    def _cancel_speaking(self) -> None:
        if self._active_speak_token is not None:
            self._active_speak_token.cancelled = True
        try:
            from annolid.utils.audio_playback import stop_audio_playback

            stop_audio_playback()
        except Exception as exc:
            logger.debug("Failed stopping audio playback during TTS cancel: %s", exc)

    def _stop_speech_for_transition(self) -> None:
        """Cancel active speech and clear highlights before switching or closing PDFs."""
        self._speak_session_id = int(getattr(self, "_speak_session_id", 0) or 0) + 1
        self._reader_pending_restart = None
        self._reader_stop_requested = True
        self._reader_pause_requested = False
        self._cancel_speaking()
        self._speaking = False
        self._active_speak_token = None
        self._clear_highlight()
        self._reset_reader_state()

    def _reset_reader_state(self) -> None:
        self._reader_state = "idle"
        self._reader_current_sentence = ""
        self._reader_queue = []
        self._reader_spans = []
        self._reader_pages = []
        self._reader_queue_offset = 0
        self._reader_current_index = 0
        self._reader_total = 0
        self._reader_chunk_base = 0
        self._reader_pause_requested = False
        self._reader_stop_requested = False
        self._reader_pending_restart = None
        self._web_sentence_span_groups = []
        self._web_sentence_span_slices = []
        try:
            self.reader_state_changed.emit(
                self._reader_state, self._reader_current_index, self._reader_total
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting reader_state_changed on reset: %s", exc)
        self._sync_reader_state_to_web(
            self._reader_state, self._reader_current_index, self._reader_total
        )
        sig = getattr(self, "reader_sentence_changed", None)
        if sig is not None:
            try:
                sig.emit("")
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed emitting reader_sentence_changed on reset: %s", exc
                )

    def _handle_reader_click(self, payload: object) -> None:
        if not self._reader_enabled:
            return
        available, reason = self.reader_availability()
        if not available:
            QtWidgets.QToolTip.showText(
                QtGui.QCursor.pos(),
                reason or "Reader is unavailable.",
            )
            return
        if not isinstance(payload, dict):
            return
        raw_sentences = payload.get("sentences")
        use_sentences = isinstance(raw_sentences, list) and len(raw_sentences) > 0
        items = raw_sentences if use_sentences else payload.get("paragraphs")
        if not isinstance(items, list):
            return
        skip_fillers = bool(getattr(self, "_skip_fillers", True))
        raw_local_start = 0
        if use_sentences:
            try:
                raw_local_start = int(payload.get("sentenceLocalStartIndex", 0) or 0)
            except Exception:
                raw_local_start = 0
        texts: list[str] = []
        spans_list: list[list[int]] = []
        slices_list: list[list[dict[str, int]]] = []
        pages: list[int] = []
        adjusted_local_start: Optional[int] = None
        for raw_idx, entry in enumerate(items):
            if not isinstance(entry, dict):
                continue
            text = normalize_speech_text(
                str(entry.get("text", "")), strip_fillers=skip_fillers
            )
            if not text or not is_speakable_text(text):
                continue
            if adjusted_local_start is None and raw_idx >= raw_local_start:
                adjusted_local_start = len(texts)
            texts.append(text)
            raw_spans = entry.get("spans") or []
            spans: list[int] = []
            if isinstance(raw_spans, list):
                for item in raw_spans:
                    try:
                        spans.append(int(item))
                    except Exception:
                        continue
            spans_list.append(spans)
            raw_slices = entry.get("spanSlices") or []
            slices: list[dict[str, int]] = []
            if isinstance(raw_slices, list):
                for sl in raw_slices:
                    if not isinstance(sl, dict):
                        continue
                    try:
                        slice_entry: dict[str, int] = {
                            "idx": int(sl.get("idx", -1)),
                            "startOffset": max(0, int(sl.get("startOffset", 0) or 0)),
                        }
                        if sl.get("endOffset") is not None:
                            slice_entry["endOffset"] = max(
                                slice_entry["startOffset"],
                                int(sl.get("endOffset", 0) or 0),
                            )
                        if slice_entry["idx"] >= 0:
                            slices.append(slice_entry)
                    except Exception:
                        continue
            slices_list.append(slices)
            try:
                pages.append(int(entry.get("pageNum", 0)))
            except Exception:
                pages.append(0)

        if not texts:
            return

        try:
            start_index = int(
                payload.get("sentenceStartIndex" if use_sentences else "startIndex", 0)
            )
        except Exception:
            start_index = 0
        local_start_index = (
            max(0, min(adjusted_local_start, len(texts) - 1))
            if (use_sentences and adjusted_local_start is not None)
            else 0
        )
        total = len(texts) if use_sentences else 0
        if not use_sentences:
            try:
                total = int(payload.get("total", 0))
            except Exception:
                total = 0
            if total <= 0:
                total = start_index + len(texts)

        self._reader_queue = texts
        self._reader_spans = spans_list
        self._reader_pages = pages
        self._reader_queue_offset = max(0, start_index) if not use_sentences else 0
        self._reader_total = max(total, self._reader_queue_offset + len(texts))
        self._reader_current_index = self._reader_queue_offset + max(
            0, local_start_index
        )
        self._reader_chunk_base = 0
        self._reader_pause_requested = False
        self._reader_stop_requested = False
        self._reader_pending_restart = None
        self._web_sentence_span_groups = spans_list if use_sentences else []
        self._web_sentence_span_slices = slices_list if use_sentences else []
        self._reader_state = "reading"
        try:
            self.reader_state_changed.emit(
                self._reader_state, self._reader_current_index, self._reader_total
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting reader_state_changed on click: %s", exc)
        self._sync_reader_state_to_web(
            self._reader_state, self._reader_current_index, self._reader_total
        )
        self._highlight_mode = "web-sentence" if use_sentences else "web-paragraph"
        start_local = 0
        if use_sentences:
            start_local = max(0, min(local_start_index, len(self._reader_queue) - 1))
        self._start_reader_from_local_index(start_local)

    def _start_reader_from_local_index(self, local_index: int) -> None:
        if local_index < 0 or local_index >= len(self._reader_queue):
            self._reset_reader_state()
            return
        if self._speaking:
            self._reader_pending_restart = local_index
            self._cancel_speaking()
            return
        self._reader_chunk_base = local_index
        self._reader_current_index = self._reader_queue_offset + local_index
        self._reader_state = "reading"
        self._reader_pause_requested = False
        self._reader_stop_requested = False
        chunks = self._reader_queue[local_index:]
        self._highlight_mode = (
            "web-sentence" if self._web_sentence_span_groups else "web-paragraph"
        )
        self._speak_text(" ".join(chunks), chunks=chunks)
        # Pre-scroll and highlight target sentence/page immediately with the active session ID.
        if self._web_view is not None and self._pdfjs_active:
            if self._web_sentence_span_groups:
                self._highlight_web_sentence_chunk(0, duration_ms=0)
            else:
                try:
                    page_num = (
                        self._reader_pages[local_index]
                        if 0 <= local_index < len(self._reader_pages)
                        else 0
                    )
                    if page_num > 0:
                        self._web_view.page().runJavaScript(
                            "window.__annolidEnsureRenderedThrough && "
                            f"window.__annolidEnsureRenderedThrough({int(page_num)});"
                        )
                        self._scroll_pdfjs_to_page(page_num)
                except Exception as exc:
                    logger.debug("Failed scrolling PDF.js for reader start: %s", exc)
        try:
            self.reader_state_changed.emit(
                self._reader_state, self._reader_current_index, self._reader_total
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting reader_state_changed on start: %s", exc)
        self._sync_reader_state_to_web(
            self._reader_state, self._reader_current_index, self._reader_total
        )

    def _speak_text(self, text: str, *, chunks: Optional[list[str]] = None) -> None:
        """Kick off background speech for the provided text."""
        skip_fillers = bool(getattr(self, "_skip_fillers", True))
        cleaned = normalize_speech_text(text, strip_fillers=skip_fillers)
        if not cleaned or not is_speakable_text(cleaned):
            return
        if self._speaking:
            return
        merged = build_tts_settings_snapshot()
        if str(merged.get("engine", "") or "").strip().lower() == "neutts":
            from annolid.gui.widgets.tts_controls import ensure_neutts_gui_ready

            if not ensure_neutts_gui_ready(self, merged):
                self._reset_reader_state()
                return
        self._speaking = True
        self._speak_session_id = int(getattr(self, "_speak_session_id", 0) or 0) + 1
        token = _SpeakToken(session_id=self._speak_session_id)
        self._active_speak_token = token
        if self._highlight_mode in {"text", "web"}:
            self._start_highlight()
        # Keep the public signal for downstream integrations if needed.
        self.selection_ready.emit(cleaned)
        normalized_chunks = (
            [normalize_speech_text(c, strip_fillers=skip_fillers) for c in chunks]
            if chunks is not None
            else None
        )
        self._thread_pool.start(
            _SpeakTextTask(
                self,
                cleaned,
                merged,
                chunks=normalized_chunks,
                token=token,
                strip_fillers=skip_fillers,
            )
        )

    # ---- OCR assistance for PDF.js reading & highlighting --------------------
    def ocr_assist_enabled(self) -> bool:
        return bool(getattr(self, "_ocr_assist_enabled", True))

    def set_ocr_assist_enabled(self, enabled: bool) -> None:
        self._ocr_assist_enabled = bool(enabled)
        self._apply_ocr_assist_enabled_to_web()

    def ocr_status_text(self) -> str:
        return str(getattr(self, "_ocr_status_text", "") or "")

    def _emit_ocr_status(self, message: str) -> None:
        text = str(message or "").strip()
        self._ocr_status_text = text
        try:
            self.ocr_status_changed.emit(text)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting ocr_status_changed: %s", exc)

    def ocr_current_page(self, *, force: bool = True) -> None:
        """Request OCRia-nano-1 text & word-box extraction for the active PDF.js page."""
        if not (
            self._use_web_engine and self._web_view is not None and self._pdfjs_active
        ):
            return
        page_num = int(self._current_page) + 1
        self._emit_ocr_status(f"Capturing page {page_num} for OCR…")
        self._request_web_page_ocr(page_num, force=force)

    def _handle_ocr_page_request(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        force = bool(payload.get("force", False))
        background = bool(payload.get("background", False))
        if not force and not self.ocr_assist_enabled():
            return
        if (
            background
            and not force
            and bool(getattr(self, "_ocr_runtime_unavailable", False))
        ):
            return
        req_key = str(payload.get("pdfKey") or "").strip()
        if req_key and self._pdf_key and req_key != self._pdf_key:
            return
        try:
            page_num = int(payload.get("pageNum") or 0)
        except (TypeError, ValueError):
            return
        if page_num <= 0:
            return
        image_data_url = str(payload.get("imageDataUrl") or "").strip()
        if not image_data_url:
            return

        generation = int(getattr(self, "_ocr_generation", 0) or 0)
        if not hasattr(self, "_ocr_in_flight") or self._ocr_in_flight is None:
            self._ocr_in_flight = set()
        if not hasattr(self, "_ocr_pending_queue") or self._ocr_pending_queue is None:
            self._ocr_pending_queue = []

        key = (generation, page_num)
        if key in self._ocr_in_flight:
            return

        priority = int(
            payload.get("priority")
            if payload.get("priority") is not None
            else (0 if force else (10 if background else 2))
        )
        replace_existing = bool(
            payload.get("replaceExisting")
            if payload.get("replaceExisting") is not None
            else True
        )
        enable_layout = bool(
            payload.get("enableLayout")
            if payload.get("enableLayout") is not None
            else True
        )
        item: dict[str, object] = {
            "generation": generation,
            "pageNum": page_num,
            "imageDataUrl": image_data_url,
            "replaceExisting": replace_existing,
            "enableLayout": enable_layout,
            "background": background,
            "force": force,
            "priority": priority,
            "reason": str(payload.get("reason") or "").strip(),
        }

        # Deduplicate queued pages (upgrade priority if a higher-priority request arrives).
        for idx, queued in enumerate(self._ocr_pending_queue):
            if (
                int(queued.get("generation", -1)) == generation
                and int(queued.get("pageNum", -1)) == page_num
            ):
                if priority < int(queued.get("priority", 99)):
                    self._ocr_pending_queue[idx] = item
                return

        if len(self._ocr_in_flight) >= 1:
            self._ocr_pending_queue.append(item)
            cur_page = int(getattr(self, "_current_page", 0) or 0) + 1
            self._ocr_pending_queue.sort(
                key=lambda q: (
                    int(q.get("priority", 10)),
                    abs(int(q.get("pageNum", 1)) - cur_page),
                    int(q.get("pageNum", 1)),
                )
            )
            # Keep pending queue bounded to the 12 highest-priority pages.
            if len(self._ocr_pending_queue) > 12:
                self._ocr_pending_queue = self._ocr_pending_queue[:12]
            return

        self._start_ocr_page_item(item)

    def _start_ocr_page_item(self, item: dict[str, object]) -> None:
        generation = int(item.get("generation", 0) or 0)
        page_num = int(item.get("pageNum", 0) or 0)
        if page_num <= 0 or generation != int(getattr(self, "_ocr_generation", 0) or 0):
            return
        if not hasattr(self, "_ocr_in_flight") or self._ocr_in_flight is None:
            self._ocr_in_flight = set()
        key = (generation, page_num)
        if key in self._ocr_in_flight:
            return
        self._ocr_in_flight.add(key)

        reason = str(item.get("reason") or "").strip()
        is_bg = bool(item.get("background", False))
        if is_bg and reason == "background-layout":
            self._emit_ocr_status(f"Analyzing layout on page {page_num} in background…")
        else:
            status_suffix = f" ({reason})" if reason and reason != "manual" else ""
            self._emit_ocr_status(f"Running OCR on page {page_num}{status_suffix}…")

        cache_dir: Optional[Path] = None
        try:
            cache_dir = pdf_state_dir() / "ocr_cache"
        except Exception:
            cache_dir = None

        task = _OcrPdfPageTask(
            self,
            generation=generation,
            page_num=page_num,
            image_data_url=str(item.get("imageDataUrl") or ""),
            pdf_path=self._pdf_path,
            pdf_key=self._pdf_key,
            cache_dir=cache_dir,
            replace_existing=bool(item.get("replaceExisting", True)),
            enable_layout=bool(item.get("enableLayout", True)),
            max_long_side=1600 if is_bg else 2000,
        )
        self._thread_pool.start(task)

    def _dispatch_next_queued_ocr(self) -> None:
        queue = getattr(self, "_ocr_pending_queue", None)
        if not isinstance(queue, list) or not queue:
            return
        in_flight = getattr(self, "_ocr_in_flight", None)
        if isinstance(in_flight, set) and len(in_flight) >= 1:
            return
        current_gen = int(getattr(self, "_ocr_generation", 0) or 0)
        cur_page = int(getattr(self, "_current_page", 0) or 0) + 1
        queue.sort(
            key=lambda q: (
                int(q.get("priority", 10)),
                abs(int(q.get("pageNum", 1)) - cur_page),
                int(q.get("pageNum", 1)),
            )
        )
        while queue:
            nxt = queue.pop(0)
            if int(nxt.get("generation", -1)) != current_gen:
                continue
            self._start_ocr_page_item(nxt)
            return

    @QtCore.Slot(int, int, str)
    def _on_ocr_page_ready(
        self, generation: int, page_num: int, payload_json: str
    ) -> None:
        in_flight = getattr(self, "_ocr_in_flight", None)
        if isinstance(in_flight, set):
            in_flight.discard((int(generation), int(page_num)))
        if int(generation) != int(getattr(self, "_ocr_generation", 0) or 0):
            return
        try:
            payload = json.loads(payload_json)
        except Exception as exc:
            logger.debug("Invalid OCR payload JSON for page %s: %s", page_num, exc)
            self._dispatch_next_queued_ocr()
            return
        if not isinstance(payload, dict):
            self._dispatch_next_queued_ocr()
            return
        lines = payload.get("lines")
        line_count = len(lines) if isinstance(lines, list) else 0
        blocks = payload.get("layoutBlocks")
        block_count = len(blocks) if isinstance(blocks, list) else 0
        if not hasattr(self, "_ocr_pages_cache") or self._ocr_pages_cache is None:
            self._ocr_pages_cache = {}
        self._ocr_pages_cache[int(page_num)] = payload
        if self._web_view is not None and self._pdfjs_active:
            try:
                js_payload = _js_literal(payload)
                self._web_view.page().runJavaScript(
                    "window.__annolidApplyOcrPage && "
                    f"window.__annolidApplyOcrPage({int(page_num)}, {js_payload});"
                )
            except Exception as exc:
                logger.debug("Failed pushing OCR page %s to PDF.js: %s", page_num, exc)
        if line_count > 0:
            conf_pct = int(round(float(payload.get("meanConfidence") or 0.0) * 100.0))
            block_suffix = f", {block_count} blocks" if block_count > 0 else ""
            if payload.get("replaceExisting") is False:
                self._emit_ocr_status(
                    f"Layout ready for page {page_num} ({block_count or line_count} blocks, {conf_pct}%)"
                )
            else:
                self._emit_ocr_status(
                    f"OCR enhanced page {page_num} ({line_count} lines{block_suffix}, {conf_pct}%)"
                )
        else:
            self._emit_ocr_status(f"OCR found no text on page {page_num}.")
        self._dispatch_next_queued_ocr()

    @QtCore.Slot(int, int, str)
    def _on_ocr_page_error(self, generation: int, page_num: int, message: str) -> None:
        in_flight = getattr(self, "_ocr_in_flight", None)
        if isinstance(in_flight, set):
            in_flight.discard((int(generation), int(page_num)))
        if int(generation) != int(getattr(self, "_ocr_generation", 0) or 0):
            return
        detail = str(message or "").strip() or "OCR error"
        lowered = detail.lower()
        runtime_missing = (
            "onnxruntime" in lowered
            or "not installed" in lowered
            or "no module named" in lowered
        )
        if runtime_missing:
            self._ocr_runtime_unavailable = True
            queue = getattr(self, "_ocr_pending_queue", None)
            if isinstance(queue, list):
                queue.clear()
        if self._web_view is not None and self._pdfjs_active:
            disable_bg_js = "true" if runtime_missing else "false"
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidOnOcrPageFailed && "
                    f"window.__annolidOnOcrPageFailed({int(page_num)}, {disable_bg_js});"
                )
            except Exception as exc:
                logger.debug(
                    "Failed notifying PDF.js of OCR error on page %s: %s", page_num, exc
                )
        self._emit_ocr_status(f"OCR page {page_num} failed: {detail[:120]}")
        if not runtime_missing:
            self._dispatch_next_queued_ocr()

    # ---- Public helpers for external controls ---------------------------------
    def next_page(self) -> None:
        self._change_page(1)

    def previous_page(self) -> None:
        self._change_page(-1)

    def page_count(self) -> int:
        return max(0, int(getattr(self, "_web_total_pages", 0) or 0))

    def current_page_index(self) -> int:
        return int(self._current_page)

    def current_pdf_path(self) -> str:
        if self._pdf_path is None:
            return ""
        return str(self._pdf_path)

    def set_zoom_percent(self, percent: float) -> None:
        self._set_zoom_factor(float(percent) / 100.0)

    def current_zoom_percent(self) -> int:
        return int(round(self._zoom * 100))

    def reset_zoom(self) -> None:
        self._reset_zoom()

    def rotate_clockwise(self) -> None:
        if self._use_web_engine and self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    "if (window.__annolidRotate) { window.__annolidRotate(90); }"
                )
            except Exception as exc:
                logger.debug("Failed rotating PDF.js viewer clockwise: %s", exc)

    def pdfjs_active(self) -> bool:
        return bool(self._pdfjs_active)

    def web_pdf_capable(self) -> bool:
        return bool(self._web_pdf_capable)

    def force_pdfjs_enabled(self) -> bool:
        return bool(self._force_pdfjs)

    def set_force_pdfjs(self, enabled: bool) -> None:
        desired = bool(enabled)
        if desired == self._force_pdfjs:
            return
        self._force_pdfjs = desired
        if self._pdf_path is not None:
            try:
                self.load_pdf(str(self._pdf_path))
            except Exception as exc:
                logger.debug(
                    "Failed reloading PDF %s after toggling PDF.js: %s",
                    self._pdf_path,
                    exc,
                )

    def controls_enabled(self) -> bool:
        if self._web_mode_active:
            return bool(self._pdfjs_active)
        return False

    def is_web_mode(self) -> bool:
        return bool(self._use_web_engine and self._web_mode_active)

    def closeEvent(
        self, event: QtGui.QCloseEvent
    ) -> None:  # pragma: no cover - GUI cleanup
        try:
            self._stop_speech_for_transition()
        except Exception as exc:
            logger.debug("Failed stopping speech during PDF viewer close: %s", exc)
        self._ocr_generation = int(getattr(self, "_ocr_generation", 0) or 0) + 1
        pending_ocr = getattr(self, "_ocr_pending_queue", None)
        if isinstance(pending_ocr, list):
            pending_ocr.clear()
        in_flight_ocr = getattr(self, "_ocr_in_flight", None)
        if isinstance(in_flight_ocr, set):
            in_flight_ocr.clear()
        pool = getattr(self, "_thread_pool", None)
        if pool is not None:
            clear_fn = getattr(pool, "clear", None)
            if callable(clear_fn):
                try:
                    clear_fn()
                except RuntimeError as exc:
                    logger.debug(
                        "Failed clearing PDF thread pool during close: %s", exc
                    )
            wait_fn = getattr(pool, "waitForDone", None)
            if callable(wait_fn):
                try:
                    wait_fn(500)
                except (RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed waiting for PDF thread pool during close: %s", exc
                    )
        try:
            timer = getattr(self, "_pdf_user_state_timer", None)
            if timer is not None and timer.isActive():
                timer.stop()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed stopping PDF user state timer during close: %s", exc)
        for aux_attr in ("_active_dictionary_dialog", "_scholar_dialog"):
            dlg = getattr(self, aux_attr, None)
            if dlg is not None:
                try:
                    dlg.close()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed closing %s during PDF viewer close: %s", aux_attr, exc
                    )
                setattr(self, aux_attr, None)
        scholar_view = getattr(self, "_scholar_web_view", None)
        if scholar_view is not None:
            try:
                release_webengine_view(scholar_view, None)
            except Exception as exc:
                logger.debug(
                    "Failed releasing Scholar QWebEngineView during PDF viewer close: %s",
                    exc,
                )
            self._scholar_web_view = None
        try:
            self._record_stop_event()
        except Exception as exc:
            logger.debug("Failed recording stop event during PDF viewer close: %s", exc)
        try:
            self._flush_pdf_user_state_to_disk()
        except Exception as exc:
            logger.debug(
                "Failed flushing PDF user state during PDF viewer close: %s", exc
            )
        try:
            view = getattr(self, "_web_view", None)
            profile = getattr(self, "_web_profile", None)
            release_webengine_view(
                view,
                profile,
                before_page_delete=lambda page: page.setWebChannel(None),
            )
        except Exception as exc:
            logger.debug(
                "Failed releasing QWebEngineView during PDF viewer close: %s", exc
            )
        self._web_view = None
        self._web_channel = None
        self._reader_bridge = None
        self._web_profile = None
        super().closeEvent(event)

    def _set_controls_for_web(self, web_mode: bool) -> None:
        """Inform listeners whether PDF navigation/zoom controls are interactive."""
        self._web_mode_active = bool(web_mode)
        try:
            self.controls_enabled_changed.emit(self.controls_enabled())
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting controls_enabled_changed: %s", exc)


__all__ = [
    "MAX_READING_LOG_ENTRIES",
    "PdfAnnotationOverlayMixin",
    "PdfViewerWidget",
    "PdfWebBridgeMixin",
    "STATE_VERSION",
    "_SpeakTextTask",
    "_build_annolid_webengine_page_class",
    "_build_pdfjs_viewer_html",
    "_ensure_webengine_loaded",
    "_is_benign_pdfjs_console_message",
    "build_keyword_highlight_state_update",
    "build_note_entry",
    "build_reading_stopped_update",
    "deep_merge_pdf_state",
    "delete_pdf_state",
    "extract_keyword_highlight_state",
    "extract_reading_position",
    "extract_stopped_reading_anchor",
    "load_pdf_state",
    "merge_incoming_pdf_user_state",
    "normalize_reading_log_entries",
    "normalize_reading_log_event",
    "pdf_state_dir",
    "pdf_state_key",
    "pdf_state_path",
    "prepend_pdf_note",
    "save_pdf_state",
    "serialize_pdf_state_for_js",
    "toggle_page_bookmark",
]
