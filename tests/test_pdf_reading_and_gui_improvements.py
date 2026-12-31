from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest
from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.pdf_controls import PdfControlsWidget
from annolid.gui.widgets.pdf_manager import PdfManager
from annolid.gui.widgets.pdf_reader_controls import PdfReaderControlsWidget
from annolid.gui.widgets.pdf_reading_log import PdfReadingLogWidget
from annolid.gui.widgets.pdf_speech_controller import _SpeakTextTask
from annolid.gui.widgets.pdf_viewer_bridge import _PdfReaderBridge, _SpeakToken
from annolid.gui.widgets.pdf_viewer_impl import (
    PdfViewerWidget,
    _build_pdfjs_viewer_html,
)
from annolid.services.pdf_parsing import (
    extract_pdf_text,
    is_section_heading_candidate,
    normalize_pdf_text,
)
from annolid.services.speech_highlighting import (
    chunk_speech_text,
    expand_pdf_ligatures,
    group_web_spans_into_sentences,
    is_speakable_text,
    normalize_speech_text,
    split_text_into_sentences,
    strip_speech_filler_runs,
)

_SPEECH_JS = Path("annolid/gui/assets/pdfjs/annolid_pdf_speech.js")
_VIEWER_JS = Path("annolid/gui/assets/pdfjs/annolid_viewer.js")


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _find_jsc() -> str | None:
    return shutil.which("jsc") or (
        "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
        if Path(
            "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
        ).is_file()
        else None
    )


class _RecordingPage:
    def __init__(self) -> None:
        self.scripts: list[str] = []

    def runJavaScript(self, script: str, callback=None) -> None:  # noqa: N802
        self.scripts.append(script)
        if callable(callback):
            callback({})


class _RecordingWebView:
    def __init__(self) -> None:
        self._page = _RecordingPage()

    def page(self) -> _RecordingPage:
        return self._page


def test_speech_cleaning_skips_dot_leaders_and_dividers_while_keeping_real_text() -> (
    None
):
    assert (
        expand_pdf_ligatures("ﬁgure ﬂow ﬀ ﬃ ﬄ \u200btest")
        == "figure flow ff ffi ffl test"
    )
    assert (
        normalize_speech_text("1. Introduction . . . . . . . . . . 4")
        == "1. Introduction 4"
    )
    assert (
        normalize_speech_text("2.3 Compactness ........................ 18")
        == "2.3 Compactness 18"
    )
    assert (
        normalize_speech_text("Section 4 ········ 42  Appendix A ……… 98")
        == "Section 4 42 Appendix A 98"
    )
    assert normalize_speech_text("____________________") == ""
    assert normalize_speech_text("------------") == ""
    assert normalize_speech_text("............") == ""
    assert normalize_speech_text(". . . . . .") == ""
    assert not is_speakable_text("....")
    assert not is_speakable_text(" — · · · ")
    assert is_speakable_text("42")
    assert is_speakable_text("小鼠")

    # Preserve decimals, abbreviations, single periods, and normal hyphenated compounds.
    scientific = (
        "As shown by Smith et al., 2024 (Fig. 2, p < 0.05), "
        "non-linear accuracy reached 3.14."
    )
    assert normalize_speech_text(scientific) == scientific
    assert strip_speech_filler_runs("Keep 3.14 and Fig. 1 intact.") == (
        "Keep 3.14 and Fig. 1 intact."
    )


def test_sentence_splitting_handles_toc_numbered_items_and_skips_filler_only_chunks() -> (
    None
):
    toc = "1. Introduction . . . . . . 4\n2. Methods ............ 12"
    lines = [split_text_into_sentences(line) for line in toc.splitlines()]
    assert lines == [["1. Introduction 4"], ["2. Methods 12"]]

    numbered = "1. First item explains setup. 2. Second item reports results."
    assert split_text_into_sentences(numbered) == [
        "1. First item explains setup.",
        "2. Second item reports results.",
    ]

    assert split_text_into_sentences("........  . . . .  ______") == []
    assert chunk_speech_text("............  -----  . . . .") == []

    # group_web_spans_into_sentences skips pure dot-leader/divider spans without losing real spans.
    groups, sentences, _ = group_web_spans_into_sentences(
        ["Chapter 1", "............", "12.", "_______", "Real body text."],
        [10, 11, 12, 13, 14],
    )
    assert sentences == ["Chapter 1 12.", "Real body text."]
    assert groups[0] == [10, 12]
    assert groups[1] == [14]


def test_pdf_parsing_rejects_toc_dot_leaders_and_reads_all_pages(
    tmp_path: Path,
) -> None:
    assert not is_section_heading_candidate("1. Introduction ............ 4")
    assert not is_section_heading_candidate("2.3 Setup . . . . . 18")
    assert not is_section_heading_candidate("Chapter 4 ······· 52")
    assert is_section_heading_candidate("1. Introduction")
    assert is_section_heading_candidate("2.3 Experimental Setup")

    cleaned = normalize_pdf_text(
        "1. Introduction ............ 4\n\nﬁrst paragraph\n________\nSecond paragraph.",
        preserve_paragraphs=True,
        strip_dot_leaders=True,
    )
    assert "...." not in cleaned
    assert "____" not in cleaned
    assert "1. Introduction 4" in cleaned
    assert "first paragraph" in cleaned
    assert "Second paragraph." in cleaned

    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "multipage.pdf"
    doc = pymupdf.open()
    for page_idx in range(1, 5):
        p = doc.new_page()
        p.insert_text(
            (72, 72),
            f"Section {page_idx} ............ {page_idx}\n"
            f"Substantive text on page {page_idx}.",
        )
    doc.save(str(pdf_path))
    doc.close()

    full_text, pages_read, total_pages, _backend = extract_pdf_text(
        pdf_path,
        start_index=0,
        pages_limit=None,
        dehyphenate=True,
        strip_dot_leaders=True,
    )
    assert pages_read == 4
    assert total_pages == 4
    assert "...." not in full_text
    for page_idx in range(1, 5):
        assert f"Substantive text on page {page_idx}." in full_text


def test_speak_text_task_skips_dot_only_chunks_and_surfaces_real_tts_errors(
    monkeypatch,
) -> None:
    app = _app()

    class _Receiver(QtCore.QObject):
        def __init__(self) -> None:
            super().__init__()
            self.chunk_indices: list[int] = []
            self.errors: list[str] = []
            self.finished: list[int] = []

        @QtCore.Slot(int, int, int, str)
        def _on_speak_chunk_aligned(
            self, _sid: int, index: int, _dur: int, _segs: str
        ) -> None:
            self.chunk_indices.append(index)

        @QtCore.Slot(int)
        def _on_speak_finished_for_session(self, sid: int) -> None:
            self.finished.append(sid)

        @QtCore.Slot(int, str)
        def _on_speak_error(self, _sid: int, message: str) -> None:
            self.errors.append(message)

    spoken_texts: list[str] = []
    sr = 8000
    dummy_pcm = [0.2] * 800

    def _fake_synth(chunk: str, _settings: dict) -> tuple[list[float], int] | None:
        spoken_texts.append(chunk)
        if chunk == "Unvoiced symbol":
            return None
        return dummy_pcm, sr

    receiver = _Receiver()
    monkeypatch.setattr("annolid.agents.tts_router.synthesize_tts", _fake_synth)
    monkeypatch.setattr("annolid.agents.tts_router.get_last_tts_error", lambda: "")
    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_speech_controller.play_audio_buffer",
        lambda _s, _sr, blocking=True: True,
    )

    chunks = [
        "1. Intro ........ 4",
        "............",
        ". . . . .",
        "Unvoiced symbol",
        "Final sentence read cleanly.",
    ]
    task = _SpeakTextTask(
        receiver,  # type: ignore[arg-type]
        " ".join(chunks),
        {"engine": "kokoro"},
        chunks=chunks,
        token=_SpeakToken(session_id=3),
    )
    task.run()
    app.processEvents()

    assert receiver.errors == []
    assert spoken_texts == [
        "1. Intro 4",
        "Unvoiced symbol",
        "Final sentence read cleanly.",
    ]
    # Original chunk indices 0 and 4 are preserved despite skipping 1, 2, and unvoiced 3!
    assert receiver.chunk_indices == [0, 4]
    assert receiver.finished == [3]

    # When TTS router records a real engine error, surface it clearly.
    err_receiver = _Receiver()
    monkeypatch.setattr("annolid.agents.tts_router.synthesize_tts", lambda _c, _s: None)
    monkeypatch.setattr(
        "annolid.agents.tts_router.get_last_tts_error",
        lambda: "NeuTTS voice weights missing",
    )
    err_task = _SpeakTextTask(
        err_receiver,  # type: ignore[arg-type]
        "Real text.",
        {"engine": "neutts"},
        chunks=["Real text."],
        token=_SpeakToken(session_id=4),
    )
    err_task.run()
    app.processEvents()
    assert err_receiver.errors == ["NeuTTS voice weights missing"]


def test_pdf_viewer_reader_click_filters_dot_leaders_and_remaps_start_index() -> None:
    _app()
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget._use_web_engine = True
    widget._web_view = _RecordingWebView()
    widget._pdfjs_active = True
    widget._web_channel = object()
    widget._reader_enabled = True
    widget._skip_fillers = True
    widget._speaking = False
    widget._reader_state = "idle"
    widget._reader_current_sentence = ""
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

    # Index 0 is pure dot leaders (dropped); user clicked index 2 ("Target sentence.")
    widget._handle_reader_click(
        {
            "sentences": [
                {"text": "............", "spans": [0], "pageNum": 1},
                {"text": "1. Intro . . . . . 4", "spans": [1], "pageNum": 1},
                {"text": "Target sentence.", "spans": [2], "pageNum": 1},
                {"text": "Closing sentence.", "spans": [3], "pageNum": 2},
            ],
            "sentenceStartIndex": 0,
            "sentenceLocalStartIndex": 2,
            "sentenceTotal": 4,
        }
    )

    assert widget._reader_queue == [
        "1. Intro 4",
        "Target sentence.",
        "Closing sentence.",
    ]
    # Adjusted local start index must be 1 ("Target sentence."), not stale 2!
    assert widget._reader_chunk_base == 1
    assert spoken == [
        (
            "Target sentence. Closing sentence.",
            ["Target sentence.", "Closing sentence."],
        )
    ]
    widget.close()


def test_pdf_viewer_navigation_zoom_find_outline_and_bridge_slots() -> None:
    _app()
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    web = _RecordingWebView()
    widget._use_web_engine = True
    widget._web_view = web
    widget._pdfjs_active = True
    widget._web_mode_active = True
    widget._web_total_pages = 12
    widget._current_page = 2
    widget._zoom = 1.25
    widget._reader_enabled = False
    widget._skip_fillers = True

    assert widget.controls_enabled() is True

    widget.go_to_page(7)
    widget.next_page()
    widget.previous_page()
    widget.set_zoom_percent(150)
    widget.reset_zoom()
    widget.fit_to_width()
    widget.toggle_find_bar(True)
    widget.toggle_outline_panel(True)
    widget.set_skip_fillers_enabled(False)
    widget.read_current_page()

    joined = "\n".join(web.page().scripts)
    assert "__annolidGoToPage(7)" in joined
    assert "__annolidChangePage(1)" in joined
    assert "__annolidChangePage(-1)" in joined
    assert "__annolidSetZoom(1.5000)" in joined
    assert "__annolidZoomReset()" in joined
    assert "__annolidZoomFitWidth()" in joined
    assert "__annolidToggleFind(true)" in joined
    assert "__annolidToggleOutline(true)" in joined
    assert "__annolidSetSkipFillers(false)" in joined
    assert "__annolidReadCurrentPage()" in joined
    assert widget.reader_enabled() is True

    zoom_events: list[int] = []
    widget.zoom_changed.connect(zoom_events.append)
    bridge = _PdfReaderBridge(widget)
    assert bridge.metaObject().indexOfSlot("onZoomChanged(int)") >= 0
    bridge.onZoomChanged(175)
    assert zoom_events == [175]
    assert widget.current_zoom_percent() == 175
    widget.close()


def test_pdf_gui_widgets_and_tabified_docks_layout() -> None:
    _app()

    # 1) PdfReaderControlsWidget
    reader_ctrl = PdfReaderControlsWidget()
    read_clicks: list[bool] = []
    filler_toggles: list[bool] = []
    reader_ctrl.read_page_requested.connect(lambda: read_clicks.append(True))
    reader_ctrl.skip_fillers_changed.connect(filler_toggles.append)
    reader_ctrl.set_reader_available(True)
    reader_ctrl.read_page_button.click()
    reader_ctrl.skip_fillers_checkbox.setChecked(False)
    reader_ctrl.set_reader_state("reading", 2, 10)
    reader_ctrl.set_current_sentence("Dopamine modulates social exploration.")
    assert read_clicks == [True]
    assert filler_toggles == [False]
    assert reader_ctrl.progress_bar.maximum() == 10
    assert reader_ctrl.progress_bar.value() == 3
    assert "Dopamine modulates" in reader_ctrl.current_sentence_label.text()
    reader_ctrl.close()

    # 2) PdfControlsWidget
    page_ctrl = PdfControlsWidget()
    page_jumps: list[int] = []
    fit_clicks: list[bool] = []
    find_clicks: list[bool] = []
    outline_clicks: list[bool] = []
    page_ctrl.page_requested.connect(page_jumps.append)
    page_ctrl.fit_width_requested.connect(lambda: fit_clicks.append(True))
    page_ctrl.find_requested.connect(lambda: find_clicks.append(True))
    page_ctrl.outline_requested.connect(lambda: outline_clicks.append(True))
    page_ctrl.set_controls_enabled(True)
    page_ctrl.set_page_info(0, 8)
    assert page_ctrl.prev_button.isEnabled() is False
    assert page_ctrl.next_button.isEnabled() is True
    page_ctrl.page_spinbox.setValue(5)
    page_ctrl.page_spinbox.editingFinished.emit()
    page_ctrl.fit_width_button.click()
    page_ctrl.find_button.click()
    page_ctrl.outline_button.click()
    assert page_jumps == [5]
    assert fit_clicks == [True]
    assert find_clicks == [True]
    assert outline_clicks == [True]
    page_ctrl.close()

    # 3) PdfReadingLogWidget
    log_widget = PdfReadingLogWidget()
    assert log_widget.empty_label.isHidden() is False
    assert log_widget.count_label.text() == "0 events"
    log_widget.add_entry(
        {
            "ts": 1700000000.0,
            "type": "dblclick_read",
            "label": "Read (double click)",
            "pageNum": 3,
            "snippet": "Compactness is preserved under continuous maps.",
        }
    )
    assert log_widget.empty_label.isHidden() is True
    assert log_widget.count_label.text() == "1 event"
    row_text = log_widget.list_widget.item(0).text()
    assert "p.3" in row_text
    assert "Compactness is preserved" in row_text
    log_widget.close()

    # 4) PdfManager._organize_pdf_docks tabifies all 4 PDF docks with Reader raised
    win = QtWidgets.QMainWindow()
    stack = QtWidgets.QStackedWidget(win)
    win.setCentralWidget(stack)
    manager = PdfManager(win, stack)  # type: ignore[arg-type]
    manager.ensure_pdf_reader_dock()
    manager.ensure_pdf_tts_dock()
    manager.ensure_pdf_controls_dock()
    manager.ensure_pdf_log_dock()
    manager._organize_pdf_docks()

    tabified = win.tabifiedDockWidgets(manager.pdf_reader_dock)
    assert manager.pdf_tts_dock in tabified
    assert manager.pdf_controls_dock in tabified
    assert manager.pdf_log_dock in tabified
    assert isinstance(manager.pdf_reader_dock.widget(), QtWidgets.QScrollArea)
    assert isinstance(manager.pdf_controls_dock.widget(), QtWidgets.QScrollArea)
    win.close()


def test_build_pdfjs_viewer_html_contains_find_outline_and_read_controls() -> None:
    html = _build_pdfjs_viewer_html(
        asset_base_url="http://127.0.0.1:9999",
        pdf_key="k",
        initial_state={},
        pdf_url="http://127.0.0.1:9999/pdf/abc",
        pdf_b64="",
        pdf_title="notes.pdf",
        skip_fillers=True,
    )
    assert 'id="annolidOutlineBtn"' in html
    assert 'id="annolidFindBtn"' in html
    assert 'id="annolidReadPageBtn"' in html
    assert 'id="annolidPauseReadBtn"' in html
    assert 'id="annolidReaderPanelBtn"' in html
    assert 'id="annolidVoicePanelBtn"' in html
    assert 'id="annolidLogPanelBtn"' in html
    assert 'id="annolidFilesPanelBtn"' in html
    assert "annolid-btn-svg" in html
    assert 'id="annolidFindBar"' in html
    assert 'id="annolidOutlineDrawer"' in html
    assert '"skipFillers": true' in html


def test_js_pdf_speech_and_viewer_dot_leaders_read_page_find_and_outline() -> None:
    jsc = _find_jsc()
    if not jsc:
        pytest.skip("JavaScriptCore jsc unavailable")

    script = rf"""
let nowMs = 1000;
const performance = {{ now: () => nowMs }};
function requestAnimationFrame(cb) {{ return 1; }}
function cancelAnimationFrame(_id) {{}}
function setTimeout(cb, ms) {{
  if ((Number(ms) || 0) <= 20) {{
    Promise.resolve().then(cb);
    return 0;
  }}
  return 0;
}}
function clearTimeout(_id) {{}}

class MockCtx {{
  constructor() {{ this.ops = []; this.fillStyle = ""; this.strokeStyle = ""; this.lineWidth = 1; this._path = []; }}
  save() {{}} restore() {{}} setTransform() {{}} clearRect() {{}}
  fillRect() {{}} beginPath() {{ this._path = []; }}
  moveTo(x, y) {{ this._path.push({{ x, y }}); }}
  lineTo(x, y) {{ this._path.push({{ x, y }}); }}
  quadraticCurveTo(_cx, _cy, x, y) {{ this._path.push({{ x, y }}); }}
  closePath() {{}}
  fill() {{ this.ops.push({{ op: "fill", fillStyle: this.fillStyle }}); }}
  stroke() {{ this.ops.push({{ op: "stroke", strokeStyle: this.strokeStyle }}); }}
}}
class MockClassList {{
  constructor(el) {{ this._el = el; this._set = new Set(); }}
  add(...n) {{ n.forEach((x) => this._set.add(x)); }}
  remove(...n) {{ n.forEach((x) => this._set.delete(x)); }}
  toggle(n, f) {{ const on = (f == null) ? !this._set.has(n) : !!f; if (on) this._set.add(n); else this._set.delete(n); return on; }}
  contains(n) {{ return this._set.has(n); }}
}}
class MockTextNode {{
  constructor(v, p) {{ this.nodeType = 3; this.nodeValue = String(v || ""); this.parentNode = p || null; }}
}}
class MockElement {{
  constructor(tag) {{
    this.tagName = String(tag || "div").toUpperCase();
    this.nodeType = 1;
    this.children = [];
    this.childNodes = [];
    this.parentNode = null;
    this.dataset = {{}};
    this.style = {{}};
    this._attrs = {{}};
    this._listeners = {{}};
    this.classList = new MockClassList(this);
    this._textContent = "";
    this._rect = {{ left: 0, top: 0, width: 600, height: 800, right: 600, bottom: 800 }};
    this.clientWidth = 600; this.clientHeight = 800; this.scrollHeight = 1600; this.scrollTop = 0; this.offsetTop = 0;
    this._ctx = null;
    this.value = "";
  }}
  get className() {{ return Array.from(this.classList._set).join(" "); }}
  set className(v) {{ this.classList._set = new Set(String(v || "").split(/\s+/).filter(Boolean)); }}
  get textContent() {{
    if (this.childNodes.length) return this.childNodes.map((n) => (n.nodeType === 3 ? n.nodeValue : n.textContent)).join("");
    return this._textContent;
  }}
  set textContent(v) {{ this._textContent = String(v || ""); this.children = []; this.childNodes = [new MockTextNode(this._textContent, this)]; }}
  set innerHTML(v) {{ this.children = []; this.childNodes = []; this._textContent = ""; }}
  setAttribute(k, v) {{ this._attrs[k] = String(v); }}
  getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this._attrs, k) ? this._attrs[k] : null; }}
  appendChild(c) {{
    if (c && c._isFragment) {{
      for (let i = 0; i < c.children.length; i++) this.appendChild(c.children[i]);
      return c;
    }}
    c.parentNode = this;
    this.childNodes.push(c);
    if (c.nodeType === 1) this.children.push(c);
    return c;
  }}
  addEventListener(t, fn) {{ (this._listeners[t] = this._listeners[t] || []).push(fn); }}
  dispatchEvent(t, ev) {{ (this._listeners[t] || []).forEach((fn) => fn(ev || {{ target: this, preventDefault() {{}}, stopPropagation() {{}} }})); }}
  getBoundingClientRect() {{ return Object.assign({{}}, this._rect); }}
  getClientRects() {{ return [this.getBoundingClientRect()]; }}
  getContext() {{ if (!this._ctx) this._ctx = new MockCtx(); return this._ctx; }}
  focus() {{}} select() {{}}
  closest(sel) {{
    let cur = this;
    while (cur) {{ if (sel === ".page" && cur.classList.contains("page")) return cur; cur = cur.parentNode; }}
    return null;
  }}
  querySelectorAll(sel) {{
    const out = [];
    const walk = (n) => {{
      for (let i = 0; i < n.children.length; i++) {{
        const c = n.children[i];
        if (sel === "span" && c.tagName === "SPAN") out.push(c);
        else if (sel === ".textLayer span" && c.tagName === "SPAN" && c.parentNode && c.parentNode.classList.contains("textLayer")) out.push(c);
        else if (sel === ".page" && c.classList.contains("page")) out.push(c);
        walk(c);
      }}
    }};
    walk(this);
    return out;
  }}
  querySelector(sel) {{
    const m = /^\.page\[data-page-number=["'](\d+)["']\]$/.exec(sel);
    if (m) {{
      return this.querySelectorAll(".page").find((p) => p.getAttribute("data-page-number") === m[1]) || null;
    }}
    const all = this.querySelectorAll(sel);
    return all.length ? all[0] : null;
  }}
}}

const viewerContainer = new MockElement("div");
const findBar = new MockElement("div");
const findInput = new MockElement("input");
const findCount = new MockElement("span");
const outlineDrawer = new MockElement("aside");
const outlineList = new MockElement("div");
const elementsById = {{
  viewerContainer,
  annolidFindBar: findBar,
  annolidFindInput: findInput,
  annolidFindCount: findCount,
  annolidOutlineDrawer: outlineDrawer,
  annolidOutlineList: outlineList,
}};
const docListeners = {{}};
const NodeFilter = {{ SHOW_TEXT: 4 }};
const document = {{
  body: new MockElement("body"),
  documentElement: {{ clientWidth: 800, clientHeight: 900 }},
  readyState: "complete",
  baseURI: "http://127.0.0.1:9999/viewer/tok",
  createElement(tag) {{ return new MockElement(tag); }},
  createDocumentFragment() {{ return {{ _isFragment: true, children: [], appendChild(c) {{ this.children.push(c); return c; }} }}; }},
  getElementById(id) {{ return elementsById[id] || null; }},
  querySelector(sel) {{ return viewerContainer.querySelector(sel); }},
  querySelectorAll(sel) {{ return viewerContainer.querySelectorAll(sel); }},
  addEventListener(t, fn) {{ (docListeners[t] = docListeners[t] || []).push(fn); }},
  createTreeWalker(root) {{
    const nodes = [];
    const walk = (n) => {{ (n.childNodes || []).forEach((c) => {{ if (c.nodeType === 3) nodes.push(c); else walk(c); }}); }};
    walk(root);
    let idx = 0;
    return {{ nextNode() {{ return idx < nodes.length ? nodes[idx++] : null; }} }};
  }},
  createRange() {{
    const r = {{ _s: null, _so: 0, _e: null, _eo: 0 }};
    r.setStart = (n, o) => {{ r._s = n; r._so = o; }};
    r.setEnd = (n, o) => {{ r._e = n; r._eo = o; }};
    r.getClientRects = () => {{
      const sp = r._s && r._s.parentNode;
      if (!sp) return [];
      const sr = sp.getBoundingClientRect();
      return [{{ left: sr.left, top: sr.top, width: Math.max(4, sr.width * 0.4), height: sr.height }}];
    }};
    return r;
  }},
}};
document.body.appendChild(viewerContainer);

const clickedPayloads = [];
const zoomEvents = [];
const mockBridge = {{
  onParagraphClicked(p) {{ clickedPayloads.push(p); }},
  onPageChanged() {{}},
  onZoomChanged(z) {{ zoomEvents.push(z); }},
  getUserState(_k, cb) {{ if (cb) cb({{}}); }},
  saveUserState() {{}},
  clearUserState() {{}},
  logEvent() {{}},
}};
function QWebChannel(_t, cb) {{ cb({{ objects: {{ annolidBridge: mockBridge }} }}); }}
const window = {{
  __annolidAssetBaseUrl: "http://127.0.0.1:9999",
  __annolidPdfUrl: "http://127.0.0.1:9999/pdf/mock",
  __annolidPdfBase64: "",
  __annolidPdfTitle: "toc.pdf",
  __annolidPdfKey: "",
  __annolidReaderEnabled: true,
  __annolidSkipFillers: true,
  qt: {{ webChannelTransport: {{}} }},
  devicePixelRatio: 1,
  innerWidth: 800,
  innerHeight: 900,
  addEventListener() {{}},
  getSelection() {{ return {{ rangeCount: 0, isCollapsed: true, toString: () => "" }}; }},
}};
const localStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
const navigator = {{ userAgent: "MockJSC" }};
const console = {{ log() {{}}, warn() {{}}, error() {{}} }};

const pageTexts = {{
  1: [
    {{ str: "1. Introduction . . . . . . . . 2", x: 40, y: 100, w: 340, h: 14 }},
    {{ str: "2. Methods .................... 3", x: 40, y: 120, w: 340, h: 14 }},
    {{ str: "__________________", x: 40, y: 150, w: 340, h: 12 }},
  ],
  2: [
    {{ str: "All substantive text on page two is read.", x: 40, y: 100, w: 340, h: 14 }},
  ],
  3: [
    {{ str: "Final page three mentions freezing dynamics.", x: 40, y: 100, w: 360, h: 14 }},
  ],
}};
const pdfjsLib = {{
  GlobalWorkerOptions: {{}},
  getDocument() {{
    return {{
      promise: Promise.resolve({{
        numPages: 3,
        getOutline() {{
          return Promise.resolve([
            {{ title: "1. Introduction", dest: [1] }},
            {{ title: "2. Methods", dest: [2] }},
          ]);
        }},
        getPage(pageNum) {{
          const items = pageTexts[pageNum] || [];
          return Promise.resolve({{
            getViewport({{ scale, rotation }}) {{
              const s = scale || 1;
              return {{ width: 600 * s, height: 800 * s, scale: s, rotation: rotation || 0 }};
            }},
            render() {{ return {{ promise: Promise.resolve() }}; }},
            getAnnotations() {{ return Promise.resolve([]); }},
            getTextContent() {{
              return Promise.resolve({{
                items: items.map((it) => ({{
                  str: it.str,
                  width: it.w,
                  height: it.h,
                  transform: [1, 0, 0, it.h, it.x, 800 - it.y],
                }})),
              }});
            }},
          }});
        }},
      }}),
    }};
  }},
  renderTextLayer({{ textContent, container, viewport }}) {{
    const s = (viewport && viewport.scale) ? viewport.scale : 1;
    for (const it of (textContent.items || [])) {{
      const sp = document.createElement("span");
      sp.textContent = it.str;
      const x = it.transform[4] * s;
      const y = (800 - it.transform[5]) * s;
      sp._rect = {{ left: x, top: y, width: it.width * s, height: it.height * s }};
      container.appendChild(sp);
    }}
    return {{ promise: Promise.resolve() }};
  }},
}};

load({json.dumps(str(_SPEECH_JS.resolve()))});
load({json.dumps(str(_VIEWER_JS.resolve()))});

async function run() {{
  await (docListeners["DOMContentLoaded"] || [])[0]();

  // 1) Read Current Page reads ALL 3 pages while stripping dot leaders and skipping divider line!
  const okRead = await window.__annolidReadCurrentPage(1);
  if (!okRead) throw new Error("readCurrentPage returned false");
  if (!clickedPayloads.length) throw new Error("Expected onParagraphClicked payload");
  const texts = clickedPayloads[0].sentences.map((s) => s.text);
  const expected = [
    "1. Introduction 2",
    "2. Methods 3",
    "All substantive text on page two is read.",
    "Final page three mentions freezing dynamics.",
  ];
  if (JSON.stringify(texts) !== JSON.stringify(expected)) {{
    throw new Error("Unexpected spoken sentences: " + JSON.stringify(texts));
  }}

  // 2) Similarity matches cleaned spoken TOC sentence back to raw DOM TOC line!
  const sim = window.AnnolidPdfSpeech.scoreTextSimilarity(
    "1. Introduction 2",
    "1. Introduction . . . . . . . . 2"
  );
  if (sim < 0.99) throw new Error("Expected similarity 1.0 for cleaned TOC line, got " + sim);

  // 3) In-document Find locates text on lazily unrendered page 3!
  window.__annolidToggleFind(true);
  await window.__annolidRunFind("freezing");
  if (findCount.textContent !== "1 / 1") {{
    throw new Error("Expected find count '1 / 1', got " + findCount.textContent);
  }}
  if (!window.__annolidPages["3"]) {{
    throw new Error("Expected Find jump to lazily render page 3");
  }}

  // 4) Table of Contents drawer populates from pdf.getOutline()
  window.__annolidToggleOutline(true);
  await Promise.resolve();
  await Promise.resolve();
  if (outlineList.children.length !== 2) {{
    throw new Error("Expected 2 outline items, got " + outlineList.children.length);
  }}
  if (outlineList.children[0].textContent !== "1. Introduction") {{
    throw new Error("Bad outline label: " + outlineList.children[0].textContent);
  }}

  // 5) __annolidHighlightParagraphByText no longer throws ReferenceError
  await window.__annolidHighlightParagraphByText(2, "All substantive text on page two is read.");
  if (!zoomEvents.length) throw new Error("Expected onZoomChanged to fire");

  print("PDF_READING_AND_GUI_JS_OK");
}}

let done = false;
let err = null;
run().then(() => {{ done = true; }}).catch((e) => {{ err = e; done = true; }});
if (typeof drainMicrotasks === "function") drainMicrotasks();
if (err) throw err;
if (!done) throw new Error("Async JS assertions did not finish");
"""
    proc = subprocess.run(
        [jsc, "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PDF_READING_AND_GUI_JS_OK" in proc.stdout


def test_layout_block_xy_cut_orders_two_column_three_column_and_spanning_papers() -> (
    None
):
    from annolid.core.models.adapters.ocria_layout_onnx import (
        order_layout_blocks_for_reading,
    )
    from annolid.domain.ocr import OCRLayoutBlock, OCRLine, OCRPageResult
    from annolid.services.pdf_viewer_ocr import ocr_result_to_viewer_payload

    # 2-column academic paper with PageHeader, Title, upper 2 cols, mid-page Figure Caption,
    # lower 2 cols, Footnote, and PageFooter — deliberately supplied out of order!
    blocks = [
        OCRLayoutBlock("PageFooter", (400, 960, 600, 985), "Page 3", (8,)),
        OCRLayoutBlock("Text", (530, 260, 920, 420), "Right upper col", (3,)),
        OCRLayoutBlock("Footnote", (80, 890, 480, 935), "1 Footnote text", (7,)),
        OCRLayoutBlock("Text", (80, 250, 470, 410), "Left upper col", (2,)),
        OCRLayoutBlock("Caption", (90, 480, 910, 560), "Figure 1 spanning", (4,)),
        OCRLayoutBlock("Text", (530, 610, 920, 830), "Right lower col", (6,)),
        OCRLayoutBlock("Text", (80, 600, 470, 820), "Left lower col", (5,)),
        OCRLayoutBlock("Title", (100, 90, 900, 170), "Paper Title", (1,)),
        OCRLayoutBlock("PageHeader", (100, 20, 900, 48), "Journal Header", (0,)),
    ]
    ordered = order_layout_blocks_for_reading(blocks)
    assert [b.text for b in ordered] == [
        "Journal Header",
        "Paper Title",
        "Left upper col",
        "Right upper col",
        "Figure 1 spanning",
        "Left lower col",
        "Right lower col",
        "1 Footnote text",
        "Page 3",
    ]

    # Verify ocr_result_to_viewer_payload emits lines & layoutBlocks in exact reading order.
    lines = tuple(
        OCRLine(
            text=b.text,
            bbox=b.bbox,
            confidence=0.95,
            layout_class=b.layout_class,
        )
        for b in sorted(blocks, key=lambda x: x.line_indices[0])
    )
    page_result = OCRPageResult(
        source_type="image",
        source_path=None,
        width=1000,
        height=1000,
        lines=lines,
        text="",
        markdown="",
        backend="ocria-nano-onnx+layoutnet",
        model_id="llamaindex/OCRia-nano-1",
        used_ocr=True,
        layout_blocks=tuple(blocks),
    )
    payload = ocr_result_to_viewer_payload(page_result, page_num=3)
    assert payload["hasLayoutBlocks"] is True
    assert [ln["text"] for ln in payload["lines"]] == [
        "Journal Header",
        "Paper Title",
        "Left upper col",
        "Right upper col",
        "Figure 1 spanning",
        "Left lower col",
        "Right lower col",
        "1 Footnote text",
        "Page 3",
    ]

    # 3-column layout: Col 1 top->bottom, then Col 2, then Col 3
    three_col = [
        OCRLayoutBlock("Text", (680, 100, 950, 260), "Col3-A", (4,)),
        OCRLayoutBlock("Text", (370, 300, 630, 460), "Col2-B", (3,)),
        OCRLayoutBlock("Text", (50, 100, 310, 260), "Col1-A", (0,)),
        OCRLayoutBlock("Text", (680, 300, 950, 460), "Col3-B", (5,)),
        OCRLayoutBlock("Text", (50, 300, 310, 460), "Col1-B", (1,)),
        OCRLayoutBlock("Text", (370, 100, 630, 260), "Col2-A", (2,)),
    ]
    assert [b.text for b in order_layout_blocks_for_reading(three_col)] == [
        "Col1-A",
        "Col1-B",
        "Col2-A",
        "Col2-B",
        "Col3-A",
        "Col3-B",
    ]


def test_ocr_pdf_viewer_page_enables_layout_downscales_and_falls_back_gracefully(
    monkeypatch,
) -> None:
    import numpy as np

    from annolid.domain.ocr import OCRLine, OCRPageResult
    from annolid.services import pdf_viewer_ocr

    seen_shapes: list[tuple[int, ...]] = []
    seen_layout_flags: list[bool] = []

    def _fake_get_engine(opts):
        seen_layout_flags.append(bool(opts.enable_layout))
        if opts.enable_layout:
            raise FileNotFoundError("tablenet.onnx missing offline")
        return object()

    def _fake_ocr_image(rgb, *, options=None, engine=None):
        _ = (options, engine)
        seen_shapes.append(tuple(rgb.shape))
        h, w = rgb.shape[:2]
        return OCRPageResult(
            source_type="image",
            source_path=None,
            width=w,
            height=h,
            lines=(
                OCRLine("Right col line", (w * 0.55, h * 0.1, w * 0.92, h * 0.15), 0.9),
                OCRLine("Left col line", (w * 0.08, h * 0.1, w * 0.45, h * 0.15), 0.9),
            ),
            text="Left col line\nRight col line",
            markdown="",
            backend="ocria-nano-onnx",
            model_id="llamaindex/OCRia-nano-1",
            used_ocr=True,
        )

    monkeypatch.setattr(
        "annolid.services.ocr_service.get_cached_ocria_engine", _fake_get_engine
    )
    monkeypatch.setattr("annolid.services.ocr_service.ocr_image", _fake_ocr_image)

    big_img = np.full((3200, 2400, 3), 255, dtype=np.uint8)
    payload = pdf_viewer_ocr.ocr_pdf_viewer_page(
        big_img, page_num=1, max_long_side=1600
    )
    # Default requested enable_layout=True, fell back smoothly to False when offline!
    assert seen_layout_flags == [True, False]
    assert max(seen_shapes[0][:2]) == 1600
    # Geometric multi-column fallback still ordered Left before Right and built blocks!
    assert [ln["text"] for ln in payload["lines"]] == [
        "Left col line",
        "Right col line",
    ]
    assert len(payload["layoutBlocks"]) == 2


def test_pdf_viewer_prioritized_background_ocr_queue_and_play_stop_controls() -> None:
    _app()
    web = _RecordingWebView()
    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget._pdf_path = None
    widget._pdf_key = "doc1"
    widget._use_web_engine = True
    widget._pdfjs_active = True
    widget._web_view = web
    widget._ocr_assist_enabled = True
    widget._ocr_generation = 1
    widget._ocr_in_flight = set()
    widget._ocr_pending_queue = []
    widget._ocr_runtime_unavailable = False
    widget._ocr_pages_cache = {}
    widget._ocr_status_text = ""
    widget._current_page = 0
    started_pages: list[tuple[int, bool, bool]] = []
    widget._thread_pool = type(
        "_Pool",
        (),
        {
            "start": staticmethod(
                lambda task: started_pages.append(
                    (task._page_num, task._replace_existing, task._enable_layout)
                )
            )
        },
    )()

    bridge = _PdfReaderBridge(widget)
    assert bridge.metaObject().indexOfSlot("stopReader()") >= 0
    assert bridge.metaObject().indexOfSlot("togglePauseResume()") >= 0

    # Queue page 1 (starts immediately), then background page 5 (prio 10), then manual page 2 (prio 0).
    sample_img = "data:image/png;base64,iVBORw0KGgo="
    bridge.requestPageOcr(
        {
            "pdfKey": "doc1",
            "pageNum": 1,
            "imageDataUrl": sample_img,
            "background": True,
            "replaceExisting": False,
            "priority": 4,
            "reason": "background-layout",
        }
    )
    bridge.requestPageOcr(
        {
            "pdfKey": "doc1",
            "pageNum": 5,
            "imageDataUrl": sample_img,
            "background": True,
            "replaceExisting": False,
            "priority": 10,
            "reason": "background-layout",
        }
    )
    bridge.requestPageOcr(
        {
            "pdfKey": "doc1",
            "pageNum": 2,
            "imageDataUrl": sample_img,
            "force": True,
            "replaceExisting": True,
            "priority": 0,
            "reason": "manual",
        }
    )

    # Only 1 OCR worker active at a time!
    assert started_pages == [(1, False, True)]
    assert len(widget._ocr_pending_queue) == 2

    # Finishing page 1 dispatches high-priority page 2 BEFORE low-priority page 5!
    widget._on_ocr_page_ready(
        1,
        1,
        json.dumps(
            {
                "pageNum": 1,
                "replaceExisting": False,
                "meanConfidence": 0.92,
                "layoutBlocks": [{"blockId": 0, "bbox": [0.1, 0.1, 0.9, 0.2]}],
                "lines": [{"lineId": 0, "text": "Title", "bbox": [0.1, 0.1, 0.9, 0.2]}],
            }
        ),
    )
    assert started_pages == [(1, False, True), (2, True, True)]

    # Missing onnxruntime disables background spam and notifies PDF.js with disableBackground=true.
    widget._on_ocr_page_error(1, 2, "ONNX Runtime is not installed")
    assert widget._ocr_runtime_unavailable is True
    assert widget._ocr_pending_queue == []
    assert any("__annolidOnOcrPageFailed(2, true)" in s for s in web.page().scripts)

    # Play / Stop primary button toggles smoothly on PdfReaderControlsWidget
    ctrl = PdfReaderControlsWidget()
    read_hits: list[bool] = []
    stop_hits: list[bool] = []
    ctrl.read_page_requested.connect(lambda: read_hits.append(True))
    ctrl.stop_requested.connect(lambda: stop_hits.append(True))
    ctrl.set_reader_available(True)

    ctrl.set_reader_state("idle", 0, 0)
    assert ctrl.read_page_button.property("readingActive") is False
    assert "Read" in ctrl.read_page_button.text()
    ctrl.read_page_button.click()
    assert read_hits == [True] and stop_hits == []

    ctrl.set_reader_state("reading", 1, 5)
    assert ctrl.read_page_button.property("readingActive") is True
    assert "Stop" in ctrl.read_page_button.text()
    ctrl.read_page_button.click()
    assert stop_hits == [True]

    ctrl.close()
    widget.close()


def test_js_multicolumn_layout_enrichment_background_ocr_and_play_stop_svg() -> None:
    jsc = _find_jsc()
    if not jsc:
        pytest.skip("JavaScriptCore jsc unavailable")

    script = rf"""
const performance = {{ now: () => 1000 }};
function requestAnimationFrame() {{ return 1; }}
function cancelAnimationFrame() {{}}
function setTimeout(cb, ms) {{
  if ((Number(ms) || 0) <= 20) Promise.resolve().then(cb);
  return 0;
}}
function clearTimeout() {{}}

class MockCtx {{
  constructor() {{ this.ops = []; this.fillStyle = ""; }}
  save() {{}} restore() {{}} setTransform() {{}} clearRect() {{}}
  fillRect() {{}} beginPath() {{}} moveTo() {{}} lineTo() {{}} quadraticCurveTo() {{}} closePath() {{}}
  fill() {{}} stroke() {{}}
}}
class MockClassList {{
  constructor() {{ this._set = new Set(); }}
  add(...n) {{ n.forEach((x) => this._set.add(x)); }}
  remove(...n) {{ n.forEach((x) => this._set.delete(x)); }}
  toggle(n, f) {{ const on = (f == null) ? !this._set.has(n) : !!f; if (on) this._set.add(n); else this._set.delete(n); return on; }}
  contains(n) {{ return this._set.has(n); }}
}}
class MockTextNode {{
  constructor(v, p) {{ this.nodeType = 3; this.nodeValue = String(v || ""); this.parentNode = p || null; }}
}}
class MockElement {{
  constructor(tag) {{
    this.tagName = String(tag || "div").toUpperCase();
    this.nodeType = 1;
    this.children = [];
    this.childNodes = [];
    this.parentNode = null;
    this.dataset = {{}};
    this.style = {{}};
    this._attrs = {{}};
    this._listeners = {{}};
    this.classList = new MockClassList();
    this._textContent = "";
    this._innerHTML = "";
    this._rect = {{ left: 0, top: 0, width: 600, height: 800, right: 600, bottom: 800 }};
    this.clientWidth = 600; this.clientHeight = 800; this.scrollHeight = 800; this.scrollTop = 0; this.offsetTop = 0;
    this._ctx = null;
  }}
  get className() {{ return Array.from(this.classList._set).join(" "); }}
  set className(v) {{ this.classList._set = new Set(String(v || "").split(/\s+/).filter(Boolean)); }}
  get innerHTML() {{ return this._innerHTML; }}
  set innerHTML(v) {{ this._innerHTML = String(v || ""); this.children = []; this.childNodes = []; }}
  get textContent() {{
    if (this.childNodes.length) return this.childNodes.map((n) => (n.nodeType === 3 ? n.nodeValue : n.textContent)).join("");
    return this._textContent;
  }}
  set textContent(v) {{ this._textContent = String(v || ""); this.children = []; this.childNodes = [new MockTextNode(this._textContent, this)]; }}
  setAttribute(k, v) {{ this._attrs[k] = String(v); }}
  getAttribute(k) {{ return Object.prototype.hasOwnProperty.call(this._attrs, k) ? this._attrs[k] : null; }}
  appendChild(c) {{ c.parentNode = this; this.childNodes.push(c); if (c.nodeType === 1) this.children.push(c); return c; }}
  addEventListener(t, fn) {{ (this._listeners[t] = this._listeners[t] || []).push(fn); }}
  dispatchEvent(t, ev) {{ (this._listeners[t] || []).forEach((fn) => fn(ev || {{ target: this, preventDefault() {{}}, stopPropagation() {{}} }})); }}
  getBoundingClientRect() {{ return Object.assign({{}}, this._rect); }}
  getClientRects() {{ return [this.getBoundingClientRect()]; }}
  getContext() {{ if (!this._ctx) this._ctx = new MockCtx(); return this._ctx; }}
  toDataURL() {{ return "data:image/jpeg;base64,/9j/4AAQ"; }}
  closest(sel) {{
    let cur = this;
    while (cur) {{ if (sel === ".page" && cur.classList.contains("page")) return cur; cur = cur.parentNode; }}
    return null;
  }}
  querySelectorAll(sel) {{
    const out = [];
    const walk = (n) => {{
      for (let i = 0; i < n.children.length; i++) {{
        const c = n.children[i];
        if (sel === "span" && c.tagName === "SPAN") out.push(c);
        else if (sel === ".textLayer span" && c.tagName === "SPAN" && c.parentNode && c.parentNode.classList.contains("textLayer")) out.push(c);
        else if (sel === ".page" && c.classList.contains("page")) out.push(c);
        walk(c);
      }}
    }};
    walk(this);
    return out;
  }}
  querySelector(sel) {{
    const m = /^\.page\[data-page-number=["'](\d+)["']\]$/.exec(sel);
    if (m) return this.querySelectorAll(".page").find((p) => p.getAttribute("data-page-number") === m[1]) || null;
    const all = this.querySelectorAll(sel);
    return all.length ? all[0] : null;
  }}
}}

const viewerContainer = new MockElement("div");
const readBtn = new MockElement("button");
const pauseBtn = new MockElement("button");
const elementsById = {{
  viewerContainer,
  annolidReadPageBtn: readBtn,
  annolidPauseReadBtn: pauseBtn,
}};
const docListeners = {{}};
const NodeFilter = {{ SHOW_TEXT: 4 }};
const document = {{
  body: new MockElement("body"),
  documentElement: {{ clientWidth: 800, clientHeight: 900 }},
  readyState: "complete",
  baseURI: "http://127.0.0.1:9999/viewer/tok",
  createElement(tag) {{ return new MockElement(tag); }},
  getElementById(id) {{ return elementsById[id] || null; }},
  querySelector(sel) {{ return viewerContainer.querySelector(sel); }},
  querySelectorAll(sel) {{ return viewerContainer.querySelectorAll(sel); }},
  addEventListener(t, fn) {{ (docListeners[t] = docListeners[t] || []).push(fn); }},
  createTreeWalker() {{ return {{ nextNode() {{ return null; }} }}; }},
  createRange() {{ return {{ setStart() {{}}, setEnd() {{}}, getClientRects: () => [] }}; }},
}};
document.body.appendChild(viewerContainer);

const ocrRequests = [];
let stopCalled = 0;
let pauseCalled = 0;
const clickedPayloads = [];
const mockBridge = {{
  requestPageOcr(p) {{ ocrRequests.push(p); }},
  stopReader() {{ stopCalled += 1; }},
  togglePauseResume() {{ pauseCalled += 1; }},
  onParagraphClicked(p) {{ clickedPayloads.push(p); }},
  onPageChanged() {{}},
  onZoomChanged() {{}},
  getUserState(_k, cb) {{ if (cb) cb({{}}); }},
  saveUserState() {{}},
  clearUserState() {{}},
  logEvent() {{}},
}};
function QWebChannel(_t, cb) {{ cb({{ objects: {{ annolidBridge: mockBridge }} }}); }}
const window = {{
  __annolidAssetBaseUrl: "http://127.0.0.1:9999",
  __annolidPdfUrl: "http://127.0.0.1:9999/pdf/mock",
  __annolidPdfBase64: "",
  __annolidPdfTitle: "twocol.pdf",
  __annolidPdfKey: "doc2",
  __annolidReaderEnabled: true,
  __annolidOcrAssistEnabled: true,
  qt: {{ webChannelTransport: {{}} }},
  devicePixelRatio: 1,
  innerWidth: 800,
  innerHeight: 900,
  addEventListener() {{}},
  getSelection() {{ return {{ rangeCount: 0, isCollapsed: true, toString: () => "" }}; }},
}};
const localStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
const navigator = {{ userAgent: "MockJSC" }};
const console = {{ log() {{}}, warn() {{}}, error() {{}} }};

// 2-column paper with full-width Title + Left col + Right col + Mid-page Figure Caption
const itemsP1 = [
  {{ str: "Neural Dynamics of Social Behavior Across Columns", x: 40, y: 40, w: 500, h: 16 }},
  {{ str: "Left column paragraph one starts here.", x: 40, y: 120, w: 230, h: 12 }},
  {{ str: "Right column paragraph one starts here.", x: 320, y: 120, w: 230, h: 12 }},
  {{ str: "Left column paragraph two continues below.", x: 40, y: 160, w: 230, h: 12 }},
  {{ str: "Right column paragraph two continues below.", x: 320, y: 160, w: 230, h: 12 }},
  {{ str: "Figure 1 Full width summary figure spanning columns.", x: 40, y: 260, w: 500, h: 12 }},
  {{ str: "Left lower column text.", x: 40, y: 340, w: 230, h: 12 }},
  {{ str: "Right lower column text.", x: 320, y: 340, w: 230, h: 12 }},
];
const pdfjsLib = {{
  GlobalWorkerOptions: {{}},
  getDocument() {{
    return {{
      promise: Promise.resolve({{
        numPages: 1,
        getPage() {{
          return Promise.resolve({{
            getViewport({{ scale, rotation }}) {{
              const s = scale || 1;
              return {{ width: 600 * s, height: 800 * s, scale: s, rotation: rotation || 0 }};
            }},
            render() {{ return {{ promise: Promise.resolve() }}; }},
            getAnnotations() {{ return Promise.resolve([]); }},
            getTextContent() {{
              return Promise.resolve({{
                items: itemsP1.map((it) => ({{
                  str: it.str,
                  width: it.w,
                  height: it.h,
                  transform: [1, 0, 0, it.h, it.x, 800 - it.y],
                }})),
              }});
            }},
          }});
        }},
      }}),
    }};
  }},
  renderTextLayer({{ textContent, container, viewport }}) {{
    const s = (viewport && viewport.scale) ? viewport.scale : 1;
    for (const it of (textContent.items || [])) {{
      const sp = document.createElement("span");
      sp.textContent = it.str;
      const x = it.transform[4] * s;
      const y = (800 - it.transform[5]) * s;
      sp._rect = {{ left: x, top: y, width: it.width * s, height: it.height * s }};
      container.appendChild(sp);
    }}
    return {{ promise: Promise.resolve() }};
  }},
}};

load({json.dumps(str(_SPEECH_JS.resolve()))});
load({json.dumps(str(_VIEWER_JS.resolve()))});

async function run() {{
  await (docListeners["DOMContentLoaded"] || [])[0]();

  // 1) Trigger background OCR pump on born-digital page 1 -> sends replaceExisting:false + enableLayout:true!
  await window.__annolidPumpBackgroundOcr();
  if (ocrRequests.length !== 1) throw new Error("Expected 1 bg OCR request, got " + ocrRequests.length);
  if (ocrRequests[0].background !== true || ocrRequests[0].replaceExisting !== false || ocrRequests[0].enableLayout !== true) {{
    throw new Error("Unexpected bg OCR payload: " + JSON.stringify(ocrRequests[0]));
  }}

  // 2) Apply layout-only OCR payload (replaceExisting: false) -> enriches native DOM spans without replacing them!
  const beforeSpanCount = window.__annolidPages["1"].pageDiv.querySelectorAll(".textLayer span").length;
  await window.__annolidApplyOcrPage(1, {{
    pageNum: 1,
    replaceExisting: false,
    layoutBlocks: [
      {{ blockId: 0, layoutClass: "Title", bbox: [0.05, 0.04, 0.92, 0.08] }},
      {{ blockId: 1, layoutClass: "Text", bbox: [0.05, 0.14, 0.46, 0.24] }},
      {{ blockId: 2, layoutClass: "Text", bbox: [0.52, 0.14, 0.93, 0.24] }},
      {{ blockId: 3, layoutClass: "Caption", bbox: [0.05, 0.31, 0.92, 0.35] }},
      {{ blockId: 4, layoutClass: "Text", bbox: [0.05, 0.41, 0.46, 0.46] }},
      {{ blockId: 5, layoutClass: "Text", bbox: [0.52, 0.41, 0.93, 0.46] }},
    ],
    lines: [{{ lineId: 0, text: "Title", bbox: [0.05, 0.04, 0.92, 0.08] }}],
  }});
  const afterSpanCount = window.__annolidPages["1"].pageDiv.querySelectorAll(".textLayer span").length;
  if (afterSpanCount !== beforeSpanCount) throw new Error("Layout enrichment should keep native spans intact");

  await window.__annolidReadCurrentPage(1);
  const spoken = clickedPayloads[0].sentences.map((s) => s.text);
  const expected = [
    "Neural Dynamics of Social Behavior Across Columns",
    "Left column paragraph one starts here.",
    "Left column paragraph two continues below.",
    "Right column paragraph one starts here.",
    "Right column paragraph two continues below.",
    "Figure 1 Full width summary figure spanning columns.",
    "Left lower column text.",
    "Right lower column text.",
  ];
  if (JSON.stringify(spoken) !== JSON.stringify(expected)) {{
    throw new Error("Multi-column layout order mismatch: " + JSON.stringify(spoken));
  }}

  // 3) Play / Stop / Pause SVG toolbar state transitions
  if (readBtn.classList.contains("annolid-reading-active")) throw new Error("Read btn should start idle");
  if (!pauseBtn.classList.contains("annolid-hidden")) throw new Error("Pause btn should start hidden");

  window.__annolidSetReaderState("reading", 0, 8);
  if (!readBtn.classList.contains("annolid-reading-active") || readBtn.innerHTML.indexOf("Stop") < 0) {{
    throw new Error("Expected active Stop button, got: " + readBtn.innerHTML);
  }}
  if (pauseBtn.classList.contains("annolid-hidden")) throw new Error("Pause btn should show when reading");

  readBtn.dispatchEvent("click");
  pauseBtn.dispatchEvent("click");
  if (stopCalled !== 1 || pauseCalled !== 1) {{
    throw new Error("Expected stopCalled=1 & pauseCalled=1, got " + stopCalled + "/" + pauseCalled);
  }}

  window.__annolidSetReaderState("idle", 0, 0);
  if (readBtn.classList.contains("annolid-reading-active") || readBtn.innerHTML.indexOf("Read") < 0) {{
    throw new Error("Expected Play Read button back on idle");
  }}

  print("MULTICOL_BG_OCR_PLAY_STOP_OK");
}}

let done = false;
let err = null;
run().then(() => {{ done = true; }}).catch((e) => {{ err = e; done = true; }});
if (typeof drainMicrotasks === "function") drainMicrotasks();
if (err) throw err;
if (!done) throw new Error("Async JS assertions did not settle");
"""
    proc = subprocess.run(
        [jsc, "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "MULTICOL_BG_OCR_PLAY_STOP_OK" in proc.stdout


def test_pdf_floating_settings_popover_hides_sidebar_by_default_and_toggles_cleanly(
    tmp_path: Path,
) -> None:
    _app()
    win = QtWidgets.QMainWindow()
    win.resize(1200, 800)
    stack = QtWidgets.QStackedWidget(win)
    win.setCentralWidget(stack)
    win._set_active_view = lambda _view: None  # type: ignore[attr-defined]
    file_dock = QtWidgets.QDockWidget("Files", win)
    win.addDockWidget(QtCore.Qt.RightDockWidgetArea, file_dock)
    file_dock.show()
    win.file_dock = file_dock  # type: ignore[attr-defined]

    manager = PdfManager(win, stack)  # type: ignore[arg-type]
    web = _RecordingWebView()
    viewer = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(viewer, win)
    viewer._use_web_engine = True
    viewer._web_view = web
    viewer._pdfjs_active = True
    viewer._web_mode_active = True
    viewer._web_total_pages = 5
    viewer._current_page = 0
    viewer._zoom = 1.25
    viewer._reader_enabled = True
    viewer._skip_fillers = True
    viewer._ocr_assist_enabled = True
    viewer._ocr_status_text = ""
    viewer._reader_state = "idle"
    viewer._reader_current_index = 0
    viewer._reader_total = 0
    viewer._reader_current_sentence = ""
    viewer._highlight_keywords = []
    viewer._keyword_highlighting_enabled = True
    viewer._auto_keyword_highlighting_enabled = False
    viewer._force_pdfjs = True
    viewer._pdf_path = None
    viewer._reading_log = []
    viewer._web_channel = object()
    manager.pdf_viewer = viewer
    viewer.panel_toggle_requested.connect(manager.toggle_pdf_panel)

    # 1) Default PDF view hides file_dock and creates NO visible sidebar docks; popover starts hidden.
    manager._close_unrelated_docks_for_pdf()
    popover = manager.ensure_pdf_settings_popover()
    assert file_dock.isHidden() is True
    assert manager.pdf_reader_dock is None
    assert manager.pdf_tts_dock is None
    assert manager.pdf_controls_dock is None
    assert manager.pdf_log_dock is None
    assert popover.isVisible() is False
    assert manager.pdf_reader_controls is not None
    assert manager.pdf_tts_controls is not None
    assert manager.pdf_controls_widget is not None
    assert manager.pdf_log_widget is not None

    # 2) Clicking toolbar settings icon via _PdfReaderBridge opens popover & highlights active button.
    bridge = _PdfReaderBridge(viewer)
    assert bridge.metaObject().indexOfSlot("togglePanel(QString)") >= 0
    bridge.togglePanel("voice")
    assert popover.isVisible() is True
    assert popover.active_tab() == "voice"
    assert any('__annolidSetActivePanel("voice")' in s for s in web.page().scripts)

    # Clicking another toolbar icon switches directly to that tab without closing.
    bridge.togglePanel("reader")
    assert popover.isVisible() is True
    assert popover.active_tab() == "reader"
    assert any('__annolidSetActivePanel("reader")' in s for s in web.page().scripts)

    # Re-clicking the active toolbar icon dismisses the popover & clears toolbar highlight.
    bridge.togglePanel("reader")
    assert popover.isVisible() is False
    assert any('__annolidSetActivePanel("")' in s for s in web.page().scripts)

    # 3) Recent files panel lists existing PDFs cleanly.
    sample_pdf = tmp_path / "lecture.pdf"
    sample_pdf.write_bytes(b"%PDF-1.7\n%%EOF\n")
    manager._pdf_files = [str(sample_pdf)]
    manager._sync_recent_files_panel()
    assert manager.pdf_recent_files_panel is not None
    assert manager.pdf_recent_files_panel.list_widget.count() == 1
    assert manager.pdf_recent_files_panel.list_widget.item(0).text() == "lecture.pdf"

    # 4) Closing PDF closes any open popover and restores hidden file_dock.
    manager.open_pdf_panel("log")
    assert popover.isVisible() is True
    manager.close_pdf()
    assert popover.isVisible() is False
    assert file_dock.isHidden() is False
    win.close()


def test_js_toolbar_settings_buttons_invoke_toggle_panel_and_highlight() -> None:
    jsc = _find_jsc()
    if not jsc:
        pytest.skip("JavaScriptCore jsc unavailable")

    script = rf"""
const performance = {{ now: () => 1000 }};
function requestAnimationFrame() {{ return 1; }}
function cancelAnimationFrame() {{}}
function setTimeout(cb, ms) {{
  if ((Number(ms) || 0) <= 20) Promise.resolve().then(cb);
  return 0;
}}
function clearTimeout() {{}}
class MockCtx {{
  save() {{}} restore() {{}} setTransform() {{}} clearRect() {{}}
  fillRect() {{}} beginPath() {{}} moveTo() {{}} lineTo() {{}} quadraticCurveTo() {{}} closePath() {{}}
  fill() {{}} stroke() {{}}
}}
class MockClassList {{
  constructor() {{ this._set = new Set(); }}
  add(...n) {{ n.forEach((x) => this._set.add(x)); }}
  remove(...n) {{ n.forEach((x) => this._set.delete(x)); }}
  toggle(n, f) {{ const on = (f == null) ? !this._set.has(n) : !!f; if (on) this._set.add(n); else this._set.delete(n); return on; }}
  contains(n) {{ return this._set.has(n); }}
}}
class MockElement {{
  constructor(tag) {{
    this.tagName = String(tag || "div").toUpperCase();
    this.nodeType = 1;
    this.children = [];
    this.childNodes = [];
    this.dataset = {{}};
    this.style = {{}};
    this._attrs = {{}};
    this._listeners = {{}};
    this.classList = new MockClassList();
    this.clientWidth = 600; this.clientHeight = 800; this.scrollHeight = 800; this.scrollTop = 0; this.offsetTop = 0;
  }}
  setAttribute(k, v) {{ this._attrs[k] = String(v); }}
  getAttribute(k) {{ return this._attrs[k] || null; }}
  appendChild(c) {{ this.children.push(c); return c; }}
  addEventListener(t, fn) {{ (this._listeners[t] = this._listeners[t] || []).push(fn); }}
  dispatchEvent(t, ev) {{ (this._listeners[t] || []).forEach((fn) => fn(ev || {{ target: this, preventDefault() {{}}, stopPropagation() {{}} }})); }}
  getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 600, height: 800 }}; }}
  getContext() {{ return new MockCtx(); }}
  querySelectorAll() {{ return []; }}
  querySelector() {{ return null; }}
}}
const viewerContainer = new MockElement("div");
const readerBtn = new MockElement("button");
const voiceBtn = new MockElement("button");
const logBtn = new MockElement("button");
const filesBtn = new MockElement("button");
const elementsById = {{
  viewerContainer,
  annolidReaderPanelBtn: readerBtn,
  annolidVoicePanelBtn: voiceBtn,
  annolidLogPanelBtn: logBtn,
  annolidFilesPanelBtn: filesBtn,
}};
const docListeners = {{}};
const document = {{
  body: new MockElement("body"),
  documentElement: {{ clientWidth: 800, clientHeight: 900 }},
  readyState: "complete",
  baseURI: "http://127.0.0.1:9999/viewer/tok",
  createElement(t) {{ return new MockElement(t); }},
  getElementById(id) {{ return elementsById[id] || null; }},
  querySelector() {{ return null; }},
  querySelectorAll() {{ return []; }},
  addEventListener(t, fn) {{ (docListeners[t] = docListeners[t] || []).push(fn); }},
}};
const toggledPanels = [];
const mockBridge = {{
  togglePanel(k) {{ toggledPanels.push(k); }},
  onPageChanged() {{}}, onZoomChanged() {{}},
  getUserState(_k, cb) {{ if (cb) cb({{}}); }},
  saveUserState() {{}}, clearUserState() {{}}, logEvent() {{}},
}};
function QWebChannel(_t, cb) {{ cb({{ objects: {{ annolidBridge: mockBridge }} }}); }}
const window = {{
  __annolidAssetBaseUrl: "http://127.0.0.1:9999",
  __annolidPdfUrl: "http://127.0.0.1:9999/pdf/mock",
  __annolidPdfBase64: "",
  __annolidPdfTitle: "doc.pdf",
  __annolidPdfKey: "",
  __annolidOcrAssistEnabled: false,
  qt: {{ webChannelTransport: {{}} }},
  devicePixelRatio: 1,
  innerWidth: 800, innerHeight: 900,
  addEventListener() {{}},
  getSelection() {{ return {{ rangeCount: 0, isCollapsed: true, toString: () => "" }}; }},
}};
const localStorage = {{ getItem: () => null, setItem() {{}}, removeItem() {{}} }};
const navigator = {{ userAgent: "MockJSC" }};
const console = {{ log() {{}}, warn() {{}}, error() {{}} }};
const pdfjsLib = {{
  GlobalWorkerOptions: {{}},
  getDocument() {{
    return {{
      promise: Promise.resolve({{
        numPages: 1,
        getPage() {{
          return Promise.resolve({{
            getViewport({{ scale }}) {{ return {{ width: 600 * (scale || 1), height: 800 * (scale || 1) }}; }},
            render() {{ return {{ promise: Promise.resolve() }}; }},
            getAnnotations() {{ return Promise.resolve([]); }},
            getTextContent() {{ return Promise.resolve({{ items: [] }}); }},
          }});
        }},
      }}),
    }};
  }},
  renderTextLayer() {{ return {{ promise: Promise.resolve() }}; }},
}};

load({json.dumps(str(_SPEECH_JS.resolve()))});
load({json.dumps(str(_VIEWER_JS.resolve()))});

async function run() {{
  await (docListeners["DOMContentLoaded"] || [])[0]();
  readerBtn.dispatchEvent("click");
  voiceBtn.dispatchEvent("click");
  logBtn.dispatchEvent("click");
  filesBtn.dispatchEvent("click");
  if (JSON.stringify(toggledPanels) !== JSON.stringify(["reader", "voice", "log", "files"])) {{
    throw new Error("Unexpected toggled panels: " + JSON.stringify(toggledPanels));
  }}
  window.__annolidSetActivePanel("voice");
  if (!voiceBtn.classList.contains("annolid-active") || readerBtn.classList.contains("annolid-active")) {{
    throw new Error("Expected only voiceBtn active");
  }}
  window.__annolidSetActivePanel("");
  if (voiceBtn.classList.contains("annolid-active")) {{
    throw new Error("Expected active panel highlight cleared");
  }}
  print("TOOLBAR_SETTINGS_POPOVER_JS_OK");
}}

let done = false; let err = null;
run().then(() => {{ done = true; }}).catch((e) => {{ err = e; done = true; }});
if (typeof drainMicrotasks === "function") drainMicrotasks();
if (err) throw err;
if (!done) throw new Error("Async JS assertions did not settle");
"""
    proc = subprocess.run(
        [jsc, "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "TOOLBAR_SETTINGS_POPOVER_JS_OK" in proc.stdout


def test_pdf_speak_and_ocr_tasks_release_thread_pool_promptly_on_stop_and_close(
    monkeypatch,
) -> None:
    import threading
    import time

    import numpy as np
    from qtpy import QtCore, QtWidgets

    from annolid.gui.widgets.pdf_speech_controller import _SpeakTextTask
    from annolid.gui.widgets.pdf_viewer_bridge import _OcrPdfPageTask, _SpeakToken
    from annolid.gui.widgets.pdf_viewer_impl import PdfViewerWidget
    from annolid.utils import audio_playback

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl._ensure_webengine_loaded", lambda: None
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_viewer_impl._WEBENGINE_AVAILABLE", False
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_web_bridge._ensure_webengine_loaded", lambda: None
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.pdf_web_bridge._WEBENGINE_AVAILABLE", False
    )

    viewer = PdfViewerWidget()

    play_started = threading.Event()
    play_stopped = threading.Event()
    lookahead_started = threading.Event()
    release_slow_workers = threading.Event()
    ocr_started = threading.Event()

    class _FakeSD:
        def query_devices(self, *_a, **_k):
            return [{"max_output_channels": 2, "default_samplerate": 24_000.0}]

        def play(self, _arr, _sr, blocking=False):
            play_started.set()
            if blocking:
                play_stopped.wait(timeout=10.0)

        def stop(self):
            play_stopped.set()

    synth_calls = [0]

    def _slow_synth(_chunk, _settings):
        synth_calls[0] += 1
        if synth_calls[0] == 1:
            return (np.zeros(24_000, dtype=np.float32), 24_000)
        lookahead_started.set()
        release_slow_workers.wait(timeout=10.0)
        return (np.zeros(24_000, dtype=np.float32), 24_000)

    def _slow_ocr(*_args, **_kwargs):
        ocr_started.set()
        release_slow_workers.wait(timeout=10.0)
        return {"pageNum": 1, "lines": []}

    audio_playback.reset_audio_availability_cache()
    monkeypatch.setattr(audio_playback, "_linux_has_audio_device", lambda: True)
    monkeypatch.setattr(audio_playback, "sd", _FakeSD())
    monkeypatch.setattr("annolid.agents.tts_router.synthesize_tts", _slow_synth)
    monkeypatch.setattr(
        "annolid.services.pdf_viewer_ocr.ocr_pdf_viewer_page", _slow_ocr
    )

    try:
        token = _SpeakToken(session_id=1)
        viewer._active_speak_token = token
        viewer._speaking = True
        viewer._reader_state = "reading"
        viewer._thread_pool.start(
            _SpeakTextTask(
                viewer,
                "First sentence. Second sentence.",
                {"engine": "neutts"},
                chunks=["First sentence.", "Second sentence."],
                token=token,
            )
        )
        viewer._thread_pool.start(
            _OcrPdfPageTask(
                viewer,
                generation=viewer._ocr_generation,
                page_num=1,
                image_data_url="data:image/png;base64,AAAA",
                pdf_path=None,
                pdf_key="test-key",
                cache_dir=None,
            )
        )

        assert play_started.wait(3.0), "Blocking playback did not start"
        assert lookahead_started.wait(3.0), "Lookahead synthesis did not start"
        assert ocr_started.wait(3.0), "Background OCR task did not start"

        t0 = time.perf_counter()
        viewer.stop_reader()
        viewer.close()
        close_elapsed = time.perf_counter() - t0

        assert close_elapsed < 1.5, f"PDF stop + close hung for {close_elapsed:.2f}s"
        assert token.cancelled is True
        assert viewer._thread_pool.waitForDone(500) is True
        # Ensure no non-daemon background threads were leaked that would block exit.
        live_non_daemon = [
            t.name
            for t in threading.enumerate()
            if not t.daemon and t is not threading.main_thread()
        ]
        assert live_non_daemon == []
    finally:
        release_slow_workers.set()
        play_stopped.set()
        audio_playback.stop_audio_playback()
        audio_playback.reset_audio_availability_cache()
        QtCore.QCoreApplication.processEvents()


def test_pdf_manager_shutdown_and_lifecycle_cleanup_dispose_popover_and_tts_workers(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.lifecycle_mixin import LifecycleMixin
    from annolid.gui.widgets.pdf_manager import PdfManager
    from annolid.gui.widgets.pdf_viewer_server import _PdfJsHttpServer
    from annolid.utils import audio_playback

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    assert _PdfJsHttpServer.daemon_threads is True
    assert _PdfJsHttpServer.allow_reuse_address is True

    class _DummyWindow(LifecycleMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.settings = QtCore.QSettings("AnnolidTest", "PdfShutdownTest")
            self.viewer_stack = QtWidgets.QStackedWidget(self)
            self.setCentralWidget(self.viewer_stack)
            self.pdf_manager = PdfManager(self, self.viewer_stack)

    win = _DummyWindow()
    popover = win.pdf_manager.ensure_pdf_settings_popover()
    assert popover.testAttribute(QtCore.Qt.WA_QuitOnClose) is False

    shutdown_calls: list[int] = []
    viewer_closed: list[bool] = []
    audio_stopped: list[bool] = []

    assert win.pdf_manager.pdf_tts_controls is not None
    monkeypatch.setattr(
        win.pdf_manager.pdf_tts_controls,
        "shutdown_workers",
        lambda timeout_ms=1500: shutdown_calls.append(int(timeout_ms)),
    )
    win.pdf_manager.pdf_viewer = SimpleNamespace(
        close=lambda: viewer_closed.append(True)
    )
    monkeypatch.setattr(
        audio_playback,
        "stop_audio_playback",
        lambda: audio_stopped.append(True),
    )

    popover.open_tab("voice")
    assert popover.isVisible() is True

    win.clean_up()

    assert shutdown_calls == [500]
    assert viewer_closed == [True]
    assert audio_stopped == [True]
    assert win.pdf_manager.pdf_settings_popover is None
    assert popover.isVisible() is False
    win.close()
