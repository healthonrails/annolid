"""PDF viewer implementation.

The public entrypoint is `annolid.gui.widgets.pdf_viewer.PdfViewerWidget`.
QtWebEngine/PDF.js helpers live in `annolid.gui.widgets.pdf_web_bridge` and
highlight/selection/bookmark/note/reading-anchor helpers live in
`annolid.gui.widgets.pdf_annotation_overlay`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from qtpy import QtCore, QtGui, QtWidgets
from annolid.gui.qt_threads import safe_single_shot

from annolid.gui.qt_compat import palette_color_role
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
from annolid.gui.widgets.pdf_viewer_bridge import _PdfReaderBridge, _SpeakToken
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
    """PDF viewer that prefers an embedded browser (if available) with fallback rendering."""

    selection_ready = QtCore.Signal(str)
    page_changed = QtCore.Signal(int, int)
    controls_enabled_changed = QtCore.Signal(bool)
    bookmarks_changed = QtCore.Signal(list)
    reader_state_changed = QtCore.Signal(str, int, int)
    reader_availability_changed = QtCore.Signal(bool, str)
    reading_log_event = QtCore.Signal(dict)
    keyword_config_changed = QtCore.Signal(list, bool, bool)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._doc = None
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
        self._zoom = 1.5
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
        self._pdf_repair_attempted: set[str] = set()
        self._reader_state = "idle"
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

        # Fallback: PyMuPDF-rendered pages + selectable text.
        fallback_container = QtWidgets.QWidget(self)
        fallback_layout = QtWidgets.QVBoxLayout(fallback_container)
        fallback_layout.setContentsMargins(0, 0, 0, 0)
        fallback_layout.setSpacing(6)

        self.image_label = QtWidgets.QLabel(self)
        self.image_label.setAlignment(QtCore.Qt.AlignCenter)
        self.image_label.setBackgroundRole(palette_color_role("Base"))
        self.image_label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.image_label.setMinimumSize(200, 200)

        image_scroll = QtWidgets.QScrollArea(self)
        image_scroll.setWidgetResizable(True)
        image_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        image_scroll.setWidget(self.image_label)
        self._image_scroll = image_scroll
        fallback_layout.addWidget(image_scroll, 3)

        self.text_view = QtWidgets.QTextEdit(self)
        self.text_view.setReadOnly(True)
        self.text_view.setPlaceholderText(
            "Select text on this page, then right-click to speak it."
        )
        self.text_view.selectionChanged.connect(self._on_text_selection_changed)
        self.text_view.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.text_view.customContextMenuRequested.connect(self._show_context_menu)
        fallback_layout.addWidget(self.text_view, 1)

        self._stack.addWidget(fallback_container)

        # Preferred: embedded web-based PDF viewer (Chromium).
        self._init_web_view()

        layout.addWidget(self._stack, 1)
        # Even when Chromium's built-in PDF plugin is unavailable, we can still
        # render PDFs via the bundled PDF.js viewer.
        self._use_web_engine = bool(_WEBENGINE_AVAILABLE and self._web_view is not None)
        if _WEBENGINE_AVAILABLE and not self._web_pdf_capable:
            logger.info(
                "QtWebEngine PDF plugin support appears disabled; PDF.js will be used instead."
            )
        self._emit_reader_availability()

    def load_pdf(self, pdf_path: str) -> None:
        """Load a PDF file and render the first page."""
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
        try:
            self._pdf_key = pdf_state_key(source_path)
        except Exception:
            self._pdf_key = ""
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

        # Preferred: QtWebEngine <embed> plugin when available; fallback to PDF.js.
        if self._use_web_engine and self._web_view is not None:
            self._stack.setCurrentWidget(self._web_container)
            self._set_controls_for_web(True)
            self._web_loading_path = path
            self._web_loading_source_path = source_path
            if self._web_pdf_capable and not self._force_pdfjs:
                logger.info(f"Loading PDF with QtWebEngine plugin: {path}")
                self._pdfjs_active = False
                self._load_web_embed_pdf(path)
                self._load_bookmarks_from_path(path)
                self._emit_reader_availability()
            else:
                logger.info(f"Loading PDF with PDF.js viewer: {path}")
                self._pdfjs_active = True
                loaded = self._load_pdfjs_viewer(path)
                if not loaded:
                    logger.warning(
                        "Failed to load PDF.js viewer; falling back to PyMuPDF."
                    )
                    self._use_web_engine = False
                    self._pdfjs_active = False
                    self._clear_bookmarks()
                    self._open_with_pymupdf(path, source_path=source_path)
                    self._web_loading_path = None
                    self._web_loading_source_path = None
                    return
                self._clear_bookmarks()
                self._emit_reader_availability()
            if self._doc is not None:
                self._doc.close()
                self._doc = None
            return

        # Fallback: PyMuPDF rendering.
        logger.info(f"Loading PDF with PyMuPDF fallback: {path}")
        self._pdfjs_active = False
        self._clear_bookmarks()
        self._open_with_pymupdf(path, source_path=source_path)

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
        html = _build_pdfjs_viewer_html(
            asset_base_url=_ensure_pdfjs_http_server(),
            pdf_key=pdf_key,
            initial_state=initial_state,
            pdf_url=pdf_url,
            pdf_b64=pdf_b64,
            pdf_title=path.name,
        )
        try:
            viewer_url = _register_pdfjs_http_viewer_html(html)
            self._web_view.load(QtCore.QUrl(viewer_url))
            return True
        except Exception as exc:
            logger.info(f"Failed to load PDF.js viewer: {exc}")
            return False

    def _open_with_pymupdf(
        self, path: Path, *, source_path: Optional[Path] = None
    ) -> None:
        """Render PDF pages using PyMuPDF fallback."""
        try:
            import fitz  # type: ignore[import]
        except ImportError as exc:  # pragma: no cover - user-facing dialog
            raise RuntimeError(
                "PyMuPDF (pymupdf) is required to view PDF files."
            ) from exc
        try:
            tools = getattr(fitz, "TOOLS", None)
            if tools is not None:
                disable_errors = getattr(tools, "mupdf_display_errors", None)
                disable_warnings = getattr(tools, "mupdf_display_warnings", None)
                if callable(disable_errors):
                    disable_errors(False)
                if callable(disable_warnings):
                    disable_warnings(False)
        except Exception as exc:
            logger.debug("Failed silencing PyMuPDF display warnings/errors: %s", exc)

        if self._doc is not None:
            self._doc.close()
            self._doc = None

        open_path = path
        try:
            self._doc = fitz.open(str(open_path))
        except Exception as first_exc:
            repair_base = source_path or path
            repaired = self._attempt_repair_pdf(
                repair_base, reason="pymupdf-open-failure"
            )
            if repaired is None:
                raise RuntimeError(
                    f"Unable to open PDF via PyMuPDF: {first_exc}"
                ) from first_exc
            open_path = repaired
            try:
                self._doc = fitz.open(str(open_path))
            except Exception as second_exc:
                raise RuntimeError(
                    "Unable to open PDF via PyMuPDF after repair "
                    f"(first={first_exc}; repaired={second_exc})"
                ) from second_exc
        if self._doc.page_count == 0:
            self._doc.close()
            self._doc = None
            raise ValueError("The selected PDF does not contain any pages.")

        self._pdf_path = source_path or path
        if not self._pdf_key:
            try:
                self._pdf_key = pdf_state_key(self._pdf_path)
            except Exception:
                self._pdf_key = ""
        if not self._pdf_user_state:
            try:
                self._pdf_user_state = load_pdf_state(self._pdf_path)
            except Exception:
                self._pdf_user_state = {}

        self._current_page = 0
        self._stack.setCurrentIndex(0)
        self._set_controls_for_web(False)
        self._emit_reader_availability()
        restored_zoom = self._restore_pymupdf_reading_state()
        if not restored_zoom:
            safe_single_shot(self, 0, self.fit_to_width)
        self._render_current_page()

    def fit_to_width(self) -> None:
        """Fit the current PDF view to the available width."""
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidZoomFitWidth && window.__annolidZoomFitWidth();"
                )
            except Exception as exc:
                logger.debug("Failed triggering PDF.js fit-to-width: %s", exc)
            return
        if self._doc is None:
            return
        scroll = getattr(self, "_image_scroll", None)
        if scroll is None:
            return
        viewport = scroll.viewport()
        if viewport is None:
            return
        view_w = max(0, int(viewport.width()))
        if view_w <= 0:
            safe_single_shot(self, 0, self.fit_to_width)
            return
        try:
            page = self._doc.load_page(self._current_page)
            rect = page.rect
            page_w = float(rect.width)
            page_h = float(rect.height)
            if self._rotation % 180:
                page_w = page_h
            gutter = 24.0
            target = max(1.0, float(view_w) - gutter)
            if page_w <= 0:
                return
            scale = target / page_w
            self._zoom = max(0.5, min(3.0, float(scale)))
            self._render_current_page()
        except Exception:
            return

    def _render_current_page(self) -> None:
        """Render the current page and update text/labels."""
        if self._doc is None:
            return

        # Only used in fallback mode.
        page = self._doc.load_page(self._current_page)
        try:
            import fitz  # type: ignore[import]

            matrix = fitz.Matrix(self._zoom, self._zoom)
            if self._rotation:
                matrix = matrix.prerotate(self._rotation)
            pix = page.get_pixmap(matrix=matrix)
        except Exception:
            pix = page.get_pixmap()

        fmt = QtGui.QImage.Format_RGBA8888 if pix.alpha else QtGui.QImage.Format_RGB888
        image = QtGui.QImage(pix.samples, pix.width, pix.height, pix.stride, fmt).copy()
        self.image_label.setPixmap(QtGui.QPixmap.fromImage(image))

        text = (page.get_text("text") or "").strip()
        self.text_view.setPlainText(text)
        self.text_view.moveCursor(QtGui.QTextCursor.Start)
        self._apply_idle_text_keyword_highlights()
        self.page_changed.emit(self._current_page, self._doc.page_count)
        self._schedule_pdf_user_state_save(
            {
                "reading": {
                    "page": int(self._current_page),
                    "zoom": float(self._zoom),
                    "rotation": int(self._rotation),
                }
            }
        )

    def _change_page(self, delta: int) -> None:
        if self._doc is None:
            return
        target = self._current_page + delta
        if target < 0 or target >= self._doc.page_count:
            return
        self._current_page = target
        self._render_current_page()

    def _set_zoom_factor(self, factor: float) -> None:
        if self._use_web_engine and self._stack.currentWidget() is self._web_container:
            return
        self._zoom = max(0.5, min(3.0, factor))
        self._render_current_page()

    def _reset_zoom(self) -> None:
        self._set_zoom_factor(1.5)

    def _on_text_selection_changed(self) -> None:
        pass

    def _show_context_menu(self, position: QtCore.QPoint) -> None:
        menu = self.text_view.createStandardContextMenu()
        menu.insertSeparator(menu.actions()[0] if menu.actions() else None)
        selected_text = self._selected_text()
        lookup_action = QtWidgets.QAction("Look up in dictionary…", self)
        lookup_action.setEnabled(bool(self._extract_single_word(selected_text)))
        lookup_action.triggered.connect(
            lambda: self._request_dictionary_lookup(
                selected_text, global_pos=self.text_view.mapToGlobal(position)
            )
        )
        menu.insertAction(menu.actions()[0] if menu.actions() else None, lookup_action)
        lookup_save_action = QtWidgets.QAction("Look up and save to notes", self)
        lookup_save_action.setEnabled(bool(self._extract_single_word(selected_text)))
        lookup_save_action.triggered.connect(
            lambda: self._request_dictionary_lookup(
                selected_text,
                global_pos=self.text_view.mapToGlobal(position),
                save_to_notes=True,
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
        menu.insertAction(menu.actions()[0] if menu.actions() else None, explain_action)
        speak_action = QtWidgets.QAction("Speak selection", self)
        speak_action.setEnabled(self._has_selection() and not self._speaking)
        speak_action.triggered.connect(self._request_speak_selection)
        menu.insertAction(menu.actions()[0] if menu.actions() else None, speak_action)
        bookmark_action = QtWidgets.QAction("Bookmark this page", self)
        bookmark_action.triggered.connect(self._toggle_fallback_bookmark)
        menu.insertAction(
            menu.actions()[0] if menu.actions() else None, bookmark_action
        )
        note_action = QtWidgets.QAction("Add note…", self)
        note_action.setEnabled(True)
        note_action.triggered.connect(self._add_fallback_note)
        menu.insertAction(menu.actions()[0] if menu.actions() else None, note_action)
        menu.exec_(self.text_view.mapToGlobal(position))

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
        texts: list[str] = []
        spans_list: list[list[int]] = []
        slices_list: list[list[dict[str, int]]] = []
        pages: list[int] = []
        for entry in items:
            if not isinstance(entry, dict):
                continue
            text = normalize_speech_text(str(entry.get("text", "")))
            if not text:
                continue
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
        local_start_index = 0
        if use_sentences:
            try:
                local_start_index = int(payload.get("sentenceLocalStartIndex", 0) or 0)
            except Exception:
                local_start_index = 0
        try:
            total = int(payload.get("sentenceTotal" if use_sentences else "total", 0))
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
        # Pre-scroll and highlight target sentence/page immediately while TTS synthesizes.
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
        chunks = self._reader_queue[local_index:]
        self._highlight_mode = (
            "web-sentence" if self._web_sentence_span_groups else "web-paragraph"
        )
        self._speak_text(" ".join(chunks), chunks=chunks)

    def _speak_text(self, text: str, *, chunks: Optional[list[str]] = None) -> None:
        """Kick off background speech for the provided text."""
        cleaned = normalize_speech_text(text)
        if not cleaned:
            return
        if self._speaking:
            return
        self._speaking = True
        self._speak_session_id = int(getattr(self, "_speak_session_id", 0) or 0) + 1
        token = _SpeakToken(session_id=self._speak_session_id)
        self._active_speak_token = token
        if self._highlight_mode in {"text", "web"}:
            self._start_highlight()
        # Keep the public signal for downstream integrations if needed.
        self.selection_ready.emit(cleaned)
        merged = build_tts_settings_snapshot()
        normalized_chunks = (
            [normalize_speech_text(c) for c in chunks] if chunks is not None else None
        )
        self._thread_pool.start(
            _SpeakTextTask(self, cleaned, merged, chunks=normalized_chunks, token=token)
        )

    # ---- Public helpers for external controls ---------------------------------
    def next_page(self) -> None:
        self._change_page(1)

    def previous_page(self) -> None:
        self._change_page(-1)

    def page_count(self) -> int:
        if self._doc is not None:
            try:
                return int(self._doc.page_count)
            except Exception:
                return 0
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
            return
        if self._doc is None:
            return
        self._rotation = (self._rotation + 90) % 360
        self._render_current_page()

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
        return not self._web_mode_active

    def is_web_mode(self) -> bool:
        return bool(self._use_web_engine and self._web_mode_active)

    def closeEvent(
        self, event: QtGui.QCloseEvent
    ) -> None:  # pragma: no cover - GUI cleanup
        try:
            self._stop_speech_for_transition()
        except Exception as exc:
            logger.debug("Failed stopping speech during PDF viewer close: %s", exc)
        try:
            timer = getattr(self, "_pdf_user_state_timer", None)
            if timer is not None and timer.isActive():
                timer.stop()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed stopping PDF user state timer during close: %s", exc)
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
        doc = getattr(self, "_doc", None)
        if doc is not None:
            doc.close()
        self._doc = None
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
        """Inform listeners whether fallback controls should be enabled."""
        self._web_mode_active = bool(web_mode)
        try:
            self.controls_enabled_changed.emit(not self._web_mode_active)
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
