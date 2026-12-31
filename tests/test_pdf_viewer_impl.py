from __future__ import annotations

import json
import re
from pathlib import Path

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.pdf_viewer_impl import (
    PdfViewerWidget,
    _build_pdfjs_viewer_html,
)
from annolid.gui.widgets.pdf_viewer_bridge import _PdfReaderBridge


class _DummyStack:
    def __init__(self) -> None:
        self.index = -1

    def setCurrentIndex(self, index: int) -> None:  # noqa: N802 - Qt-style
        self.index = int(index)


class _DummyLabel:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:  # noqa: N802 - Qt-style
        self.text = str(text)


class _DummyPage:
    def __init__(self, payload: object) -> None:
        self.payload = payload

    def runJavaScript(self, _script: str, callback) -> None:  # noqa: N802
        callback(self.payload)


class _DummyWebView:
    def __init__(self, payload: object) -> None:
        self._page = _DummyPage(payload)
        self.html: str | None = None
        self.base_url = None
        self.loaded_url = None

    def page(self) -> _DummyPage:
        return self._page

    def setHtml(self, html: str, base_url) -> None:  # noqa: N802 - Qt-style
        self.html = html
        self.base_url = base_url

    def load(self, url) -> None:  # noqa: N802 - Qt-style
        self.loaded_url = url


class _MenuCapableWebView(_DummyWebView):
    def createStandardContextMenu(self):  # noqa: N802 - Qt-style
        return QtWidgets.QMenu()


class _DummyBridgeViewer(QtCore.QObject):
    def _handle_reader_click(self, _payload) -> None:
        pass

    def _get_pdf_user_state(self, _pdf_key: str):
        return {}

    def _handle_pdf_user_state_save(self, _payload) -> None:
        pass

    def _clear_pdf_user_state(self, _pdf_key: str) -> None:
        pass

    def _handle_pdf_log_event(self, _payload) -> None:
        pass

    def _open_scholar_citations(self, _payload) -> None:
        pass


def test_maybe_repair_pdf_skips_repair_when_no_hint(
    monkeypatch, tmp_path: Path
) -> None:
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    path = tmp_path / "valid.pdf"
    path.write_bytes(b"%PDF-1.7\n%%EOF\n")

    monkeypatch.setattr(
        widget,
        "_pdf_needs_repair_hint",
        lambda _path: False,
    )
    monkeypatch.setattr(
        widget,
        "_attempt_repair_pdf",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("repair should not be attempted")
        ),
    )

    out = widget._maybe_repair_pdf(path, reason="test")
    assert out == path


def test_fallback_from_web_reports_webengine_error_without_pymupdf(
    monkeypatch, tmp_path: Path
) -> None:
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    warnings: list[tuple[str, str]] = []

    source = tmp_path / "source.pdf"
    source.write_bytes(b"%PDF-1.7\n%%EOF\n")
    repaired = tmp_path / "source.repaired.pdf"
    repaired.write_bytes(b"%PDF-1.7\n%%EOF\n")

    widget._web_view = None
    widget._pdfjs_active = False
    widget._use_web_engine = True
    widget._stack = _DummyStack()
    widget._unavailable_label = _DummyLabel()
    widget._web_loading_path = repaired
    widget._web_loading_source_path = source
    widget._load_pdfjs_viewer = lambda _path: False
    widget._set_controls_for_web = lambda _web_mode: None
    widget._emit_reader_availability = lambda: None
    widget._attempt_repair_pdf = lambda _path, reason="": None

    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_web_bridge.QtWidgets.QMessageBox.warning",
        lambda _parent, title, text: warnings.append((str(title), str(text))),
    )

    widget._fallback_from_web(repaired, "PDF.js error", source_path=source)

    assert not hasattr(widget, "_open_with_pymupdf")
    assert widget._use_web_engine is False
    assert widget._pdfjs_active is False
    assert widget._stack.index == 0
    assert "source.pdf" in widget._unavailable_label.text
    assert "PySide6-WebEngine" in widget._unavailable_label.text
    assert warnings == [
        (
            "PDF Open Failed",
            "Unable to open PDF:\nsource.pdf\n\nReason: PDF.js error",
        )
    ]
    assert widget._web_loading_path is None
    assert widget._web_loading_source_path is None


def test_load_pdf_requires_qtwebengine_without_pymupdf_fallback(
    monkeypatch, tmp_path: Path
) -> None:
    import pytest

    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    pdf_path = tmp_path / "notes.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n%%EOF\n")

    widget._pdf_path = None
    widget._web_view = None
    widget._use_web_engine = False
    widget._pdfjs_active = False
    widget._stack = _DummyStack()
    widget._unavailable_label = _DummyLabel()
    widget._bookmarks = []
    widget._reading_log = []
    widget._pdf_user_state = {}
    widget._pdf_user_state_pending = None
    widget._pdf_repair_attempted = set()
    widget._highlight_keywords = []
    widget._keyword_highlighting_enabled = True
    widget._auto_keyword_highlighting_enabled = False
    widget._stop_speech_for_transition = lambda: None
    widget._maybe_repair_pdf = lambda p, reason: p
    widget._restore_keyword_highlight_state = lambda: None
    widget._append_reading_log_event = lambda _event: None
    widget._set_controls_for_web = lambda _web_mode: None
    widget._emit_reader_availability = lambda: None
    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl.load_pdf_state", lambda _p: {}
    )

    with pytest.raises(RuntimeError, match="annolid\\[webengine\\]"):
        widget.load_pdf(str(pdf_path))

    assert widget._stack.index == 0
    assert "PySide6-WebEngine" in widget._unavailable_label.text


def test_on_web_load_finished_pdfjs_success_sets_source_path(tmp_path: Path) -> None:
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.7\n%%EOF\n")
    repaired = tmp_path / "paper.repaired.pdf"
    repaired.write_bytes(b"%PDF-1.7\n%%EOF\n")

    widget._web_loading_path = repaired
    widget._web_loading_source_path = source
    widget._pdfjs_active = True
    widget._web_view = _DummyWebView(
        {
            "err": "",
            "spans": 0,
            "renderedPages": 0,
            "pdfLoaded": True,
            "ready": True,
            "hasPdfjs": True,
            "state": "complete",
        }
    )
    widget._pdf_path = None
    widget._apply_reader_enabled_to_web = lambda: None
    widget.fit_to_width = lambda: None
    widget._emit_reader_availability = lambda: None
    widget._fallback_from_web = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("fallback should not be called on success")
    )

    widget._on_web_load_finished(True)

    assert widget._pdf_path == source
    assert widget._web_loading_path is None
    assert widget._web_loading_source_path is None


def test_on_web_load_finished_pdfjs_decodes_json_envelope_for_pyside6(
    tmp_path: Path,
) -> None:
    from annolid.gui.widgets.webengine_lifecycle import _JS_JSON_ENVELOPE_PREFIX

    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.7\n%%EOF\n")

    captured_scripts: list[str] = []

    class _JsonEnvelopePage:
        def runJavaScript(self, script: str, callback) -> None:  # noqa: N802
            captured_scripts.append(script)
            payload = {
                "err": "",
                "spans": 12,
                "renderedPages": 1,
                "pdfLoaded": True,
                "ready": True,
                "hasPdfjs": True,
                "state": "complete",
            }
            callback(_JS_JSON_ENVELOPE_PREFIX + json.dumps(payload))

    class _JsonEnvelopeWebView:
        def __init__(self) -> None:
            self._page = _JsonEnvelopePage()

        def page(self) -> _JsonEnvelopePage:
            return self._page

    widget._web_loading_path = source
    widget._web_loading_source_path = source
    widget._pdfjs_active = True
    widget._web_view = _JsonEnvelopeWebView()
    widget._pdf_path = None
    keyword_calls: list[bool] = []
    fit_calls: list[bool] = []
    widget._apply_reader_enabled_to_web = lambda: None
    widget._apply_keyword_config_to_web = lambda: keyword_calls.append(True)
    widget.fit_to_width = lambda: fit_calls.append(True)
    widget._emit_reader_availability = lambda: None
    widget._fallback_from_web = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("fallback should not be called on valid JSON probe")
    )

    widget._on_web_load_finished(True)

    assert len(captured_scripts) == 1
    assert _JS_JSON_ENVELOPE_PREFIX in captured_scripts[0]
    assert widget._pdf_path == source
    assert widget._web_loading_path is None
    assert widget._web_loading_source_path is None
    assert keyword_calls == [True]
    assert fit_calls == [True]


def test_on_web_load_finished_pdfjs_inconclusive_keeps_web_view(
    monkeypatch, tmp_path: Path
) -> None:
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    source = tmp_path / "paper.pdf"
    source.write_bytes(b"%PDF-1.7\n%%EOF\n")
    repaired = tmp_path / "paper.repaired.pdf"
    repaired.write_bytes(b"%PDF-1.7\n%%EOF\n")

    widget._web_loading_path = repaired
    widget._web_loading_source_path = source
    widget._pdfjs_active = True
    widget._web_view = _DummyWebView(
        {
            "err": "",
            "spans": 0,
            "renderedPages": 0,
            "pdfLoaded": False,
            "ready": False,
            "hasPdfjs": False,
            "state": "",
        }
    )
    widget._pdf_path = None
    widget._apply_reader_enabled_to_web = lambda: None
    widget._emit_reader_availability = lambda: None
    widget._fallback_from_web = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("fallback should not be called on inconclusive PDF.js probe")
    )

    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl.QtCore.QTimer.singleShot",
        lambda _ms, fn: fn(),
    )

    widget._on_web_load_finished(True)

    assert widget._pdf_path == source
    assert widget._web_loading_path is None
    assert widget._web_loading_source_path is None


def test_load_pdfjs_viewer_escapes_bootstrap_values(
    monkeypatch, tmp_path: Path
) -> None:
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    pdf_path = tmp_path / 'paper "draft".pdf'
    pdf_path.write_bytes(b"%PDF-1.7\n%%EOF\n")
    web_view = _DummyWebView(payload={})

    widget._web_view = web_view
    widget._pdf_key = 'key "quoted" </script>'
    widget._pdf_user_state = {"note": 'line "one" </script>'}

    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl._ensure_pdfjs_http_server",
        lambda: "http://127.0.0.1:9999",
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl._register_pdfjs_http_pdf",
        lambda _path: 'http://127.0.0.1:9999/pdf?id="x"&name=</script>',
    )
    captured_html: dict[str, str] = {}

    def _capture_viewer_html(html: str) -> str:
        captured_html["html"] = html
        return "http://127.0.0.1:9999/viewer/test"

    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl._register_pdfjs_http_viewer_html",
        _capture_viewer_html,
    )

    assert widget._load_pdfjs_viewer(pdf_path) is True
    html = captured_html["html"]
    assert str(web_view.loaded_url.toString()) == "http://127.0.0.1:9999/viewer/test"
    assert 'window.__annolidAssetBaseUrl = bootstrap.assetBaseUrl || "";' in html
    assert "window.__annolidPdfUrl = bootstrap.pdfUrl;" in html
    assert "window.__annolidPdfTitle = bootstrap.pdfTitle;" in html
    assert 'src="http://127.0.0.1:9999/pdfjs/pdf.min.js"' in html
    assert 'src="http://127.0.0.1:9999/pdfjs/annolid_viewer.js"' in html
    assert 'href="http://127.0.0.1:9999/pdfjs/annolid_viewer.css"' in html
    assert "\\u003c/script\\u003e" in html
    assert "\\u0026name=\\u003c/script\\u003e" in html
    assert 'http://127.0.0.1:9999/pdf?id="x"&name=</script>' not in html
    bootstrap_match = re.search(r"const bootstrap = (\{.*?\});", html)
    assert bootstrap_match is not None
    bootstrap_raw = bootstrap_match.group(1)
    assert "</script>" not in bootstrap_raw.lower()
    bootstrap = json.loads(bootstrap_raw)
    assert bootstrap["pdfKey"] == 'key "quoted" </script>'
    assert bootstrap["initialUserState"] == {"note": 'line "one" </script>'}
    assert bootstrap["pdfUrl"] == 'http://127.0.0.1:9999/pdf?id="x"&name=</script>'
    assert bootstrap["pdfTitle"] == 'paper "draft".pdf'


def test_build_pdfjs_viewer_html_uses_absolute_asset_urls() -> None:
    html = _build_pdfjs_viewer_html(
        asset_base_url="http://127.0.0.1:9999",
        pdf_key="k",
        initial_state={},
        pdf_url="http://127.0.0.1:9999/pdf/abc",
        pdf_b64="",
        pdf_title="paper.pdf",
        reader_enabled=True,
    )

    assert 'href="http://127.0.0.1:9999/pdfjs/annolid_viewer.css"' in html
    assert 'src="http://127.0.0.1:9999/pdfjs/annolid_viewer_polyfills.js"' in html
    assert 'src="http://127.0.0.1:9999/pdfjs/qwebchannel.js"' in html
    assert 'src="qrc:///qtwebchannel/qwebchannel.js"' not in html
    assert 'src="http://127.0.0.1:9999/pdfjs/pdf.min.js"' in html
    assert 'src="http://127.0.0.1:9999/pdfjs/annolid_viewer.js"' in html
    assert 'href="pdfjs/annolid_viewer.css"' not in html
    assert '"readerEnabled": true' in html
    assert "window.__annolidReaderEnabled = bootstrap.readerEnabled !== false;" in html


def test_pdfjs_server_serves_same_origin_qwebchannel_js_in_process() -> None:
    import io

    from annolid.gui.widgets.pdf_viewer_server import (
        _ALLOWED_PDFJS_ASSETS,
        _PdfJsHttpRequestHandler,
        _load_qwebchannel_js_bytes,
    )

    assert "qwebchannel.js" in _ALLOWED_PDFJS_ASSETS
    data = _load_qwebchannel_js_bytes()
    assert data is not None
    assert b"QWebChannel" in data

    handler = _PdfJsHttpRequestHandler.__new__(_PdfJsHttpRequestHandler)
    handler.path = "/pdfjs/qwebchannel.js"
    handler.headers = {}
    handler.wfile = io.BytesIO()
    status_box: list[int] = []
    headers_out: dict[str, str] = {}

    handler.send_response = lambda code, message=None: status_box.append(int(code))
    handler.send_error = lambda code, message=None, explain=None: status_box.append(
        int(code)
    )
    handler.send_header = lambda k, v: headers_out.__setitem__(k.lower(), str(v))
    handler.end_headers = lambda: None
    handler.do_GET()

    assert status_box == [200]
    assert headers_out["content-type"] == "application/javascript"
    body = handler.wfile.getvalue()
    assert body == data
    assert b"QWebChannel" in body


def test_pdf_reader_bridge_click_triggers_speech_pipeline() -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget._use_web_engine = True
    widget._web_view = object()
    widget._pdfjs_active = True
    widget._web_channel = object()
    widget._reader_enabled = True
    widget._speaking = False
    widget._reader_state = "idle"
    widget._reader_queue = []
    widget._reader_spans = []
    widget._reader_pages = []
    widget._reader_queue_offset = 0
    widget._reader_current_index = 0
    widget._reader_total = 0
    widget._reader_chunk_base = 0
    widget._reader_pause_requested = False
    widget._reader_stop_requested = False
    widget._reader_pending_restart = None
    widget._web_sentence_span_groups = []
    widget._web_sentence_span_slices = []
    widget._highlight_mode = None
    widget._highlight_web_sentence_chunk = lambda *_args, **_kwargs: None

    spoken: list[tuple[str, list[str] | None]] = []
    widget._speak_text = lambda text, *, chunks=None: spoken.append((text, chunks))

    bridge = _PdfReaderBridge(widget)
    bridge.onParagraphClicked(
        {
            "startIndex": 0,
            "total": 1,
            "paragraphs": [
                {
                    "text": "First sentence. Second sentence.",
                    "spans": [0],
                    "pageNum": 1,
                }
            ],
            "sentences": [
                {"text": "First sentence.", "spans": [0], "pageNum": 1},
                {"text": "Second sentence.", "spans": [0], "pageNum": 1},
            ],
            "sentenceStartIndex": 0,
            "sentenceLocalStartIndex": 0,
            "sentenceTotal": 2,
        }
    )

    assert spoken == [
        (
            "First sentence. Second sentence.",
            ["First sentence.", "Second sentence."],
        )
    ]
    assert widget._reader_state == "reading"


def test_build_pdfjs_viewer_html_respects_reader_enabled_flag() -> None:
    html_disabled = _build_pdfjs_viewer_html(
        asset_base_url="http://127.0.0.1:9999",
        pdf_key="k",
        initial_state={},
        pdf_url="http://127.0.0.1:9999/pdf/abc",
        pdf_b64="",
        pdf_title="paper.pdf",
        reader_enabled=False,
    )
    assert '"readerEnabled": false' in html_disabled


def test_build_web_context_menu_falls_back_to_view_menu() -> None:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _ = app
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    widget._web_view = _MenuCapableWebView(payload={})

    menu = widget._build_web_context_menu()

    assert isinstance(menu, QtWidgets.QMenu)


def test_pdf_reader_bridge_exposes_qvariant_slots() -> None:
    bridge = _PdfReaderBridge(_DummyBridgeViewer())
    meta = bridge.metaObject()

    assert meta.indexOfSlot("saveUserState(QVariant)") >= 0
    assert meta.indexOfSlot("logEvent(QVariant)") >= 0
    assert meta.indexOfSlot("openScholarCitations(QVariant)") >= 0
