from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from qtpy import QtWidgets

from annolid.domain.ocr import OCRLayoutBlock, OCRLine, OCRPageResult, OCRWord
from annolid.gui.widgets.pdf_reader_controls import PdfReaderControlsWidget
from annolid.gui.widgets.pdf_viewer_bridge import _OcrPdfPageTask, _PdfReaderBridge
from annolid.gui.widgets.pdf_viewer_impl import (
    PdfViewerWidget,
    _build_pdfjs_viewer_html,
)
from annolid.services import pdf_viewer_ocr


_SPEECH_JS = Path("annolid/gui/assets/pdfjs/annolid_pdf_speech.js")


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_png_data_url(width: int = 120, height: int = 40) -> str:
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _run_jsc(snippet: str) -> dict:
    jsc = shutil.which("jsc") or (
        "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
        if Path(
            "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc"
        ).is_file()
        else None
    )
    if not jsc:
        pytest.skip("JavaScriptCore jsc unavailable")
    script = (
        "var window = globalThis;\n"
        + _SPEECH_JS.read_text(encoding="utf-8")
        + "\n"
        + snippet
        + "\n"
    )
    proc = subprocess.run(
        [jsc, "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"jsc failed:\n{proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout.strip())


def test_decode_canvas_data_url_rgb_valid_and_security_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_url = _make_png_data_url(64, 32)
    rgb = pdf_viewer_ocr.decode_canvas_data_url_rgb(data_url)
    assert rgb.shape == (32, 64, 3)
    assert rgb.dtype == np.uint8

    with pytest.raises(ValueError, match="Unsupported OCR image format"):
        pdf_viewer_ocr.decode_canvas_data_url_rgb("data:image/svg+xml;base64,PHN2Zz4=")

    with pytest.raises(ValueError, match="Malformed base64"):
        pdf_viewer_ocr.decode_canvas_data_url_rgb("data:image/png;base64,ABC")

    monkeypatch.setattr(pdf_viewer_ocr, "MAX_OCR_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="exceed safety limit"):
        pdf_viewer_ocr.decode_canvas_data_url_rgb(data_url)


def test_ocr_result_to_viewer_payload_normalizes_ctc_and_fallback_words() -> None:
    line_ctc = OCRLine(
        text="Mouse tracking",
        bbox=(100.0, 200.0, 500.0, 240.0),
        confidence=0.96,
        words=(
            OCRWord(text="Mouse", bbox=(100.0, 200.0, 260.0, 240.0)),
            OCRWord(text="tracking", bbox=(280.0, 200.0, 500.0, 240.0)),
        ),
        script="latin",
        layout_class="Title",
    )
    line_no_words = OCRLine(
        text="Second line here",
        bbox=(100.0, 280.0, 700.0, 320.0),
        confidence=0.88,
        words=(),
        script="latin",
        layout_class="Text",
    )
    result = OCRPageResult(
        source_type="image",
        source_path=None,
        width=1000,
        height=1000,
        lines=(line_ctc, line_no_words),
        text="Mouse tracking\nSecond line here",
        markdown="Mouse tracking\nSecond line here",
        backend="ocria-nano-onnx",
        model_id="llamaindex/OCRia-nano-1",
        used_ocr=True,
        layout_blocks=(
            OCRLayoutBlock(
                layout_class="Title",
                bbox=(100.0, 200.0, 500.0, 240.0),
                text="Mouse tracking",
                line_indices=(0,),
            ),
            OCRLayoutBlock(
                layout_class="Text",
                bbox=(100.0, 280.0, 700.0, 320.0),
                text="Second line here",
                line_indices=(1,),
            ),
        ),
    )

    payload = pdf_viewer_ocr.ocr_result_to_viewer_payload(result, page_num=3)
    assert payload["pageNum"] == 3
    assert payload["coordSpace"] == "normalized"
    assert payload["lineCount"] == 2
    assert payload["wordCount"] == 5

    first = payload["lines"][0]
    assert first["blockId"] == 0
    assert first["layoutClass"] == "Title"
    assert first["bbox"] == [0.1, 0.2, 0.5, 0.24]
    assert first["words"] == [
        {"text": "Mouse", "bbox": [0.1, 0.2, 0.26, 0.24]},
        {"text": "tracking", "bbox": [0.28, 0.2, 0.5, 0.24]},
    ]

    second = payload["lines"][1]
    assert second["blockId"] == 1
    assert second["layoutClass"] == "Text"
    assert [w["text"] for w in second["words"]] == ["Second", "line", "here"]
    assert second["words"][0]["bbox"][0] == pytest.approx(0.1, abs=1e-4)
    assert second["words"][-1]["bbox"][2] == pytest.approx(0.7, abs=1e-4)
    # Monotonic non-overlapping horizontal progression
    assert second["words"][0]["bbox"][2] < second["words"][1]["bbox"][0]
    assert second["words"][1]["bbox"][2] < second["words"][2]["bbox"][0]


def test_pdf_ocr_cache_roundtrip_and_fingerprint_invalidation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\noriginal\n%%EOF\n")
    cache_dir = tmp_path / "ocr_cache"

    sample_payload = {
        "schemaVersion": pdf_viewer_ocr.OCR_CACHE_SCHEMA_VERSION,
        "pageNum": 1,
        "lines": [{"lineId": 0, "text": "Hello", "bbox": [0.1, 0.1, 0.3, 0.2]}],
    }
    saved = pdf_viewer_ocr.save_pdf_ocr_page_cache(
        pdf_path, 1, sample_payload, cache_dir=cache_dir
    )
    assert saved.is_file()

    loaded = pdf_viewer_ocr.load_pdf_ocr_cache(pdf_path, cache_dir=cache_dir)
    assert 1 in loaded
    assert loaded[1]["lines"][0]["text"] == "Hello"

    # Modifying the PDF invalidates the cached OCR automatically.
    pdf_path.write_bytes(b"%PDF-1.7\nupdated content longer\n%%EOF\n")
    assert pdf_viewer_ocr.load_pdf_ocr_cache(pdf_path, cache_dir=cache_dir) == {}


def test_ocr_service_load_rgb_array_accepts_raw_png_bytes() -> None:
    from annolid.services.ocr_service import _load_rgb_array

    img = Image.new("RGB", (48, 24), color=(12, 34, 56))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    rgb, src = _load_rgb_array(buf.getvalue())
    assert src is None
    assert rgb.shape == (24, 48, 3)
    assert tuple(int(v) for v in rgb[0, 0]) == (12, 34, 56)


def test_pdf_speech_js_quality_assessment_ocr_lines_columns_and_unicode() -> None:
    out = _run_jsc(
        """
        const S = AnnolidPdfSpeech;

        const qEmpty = S.assessTextContentQuality({ items: [] });
        const qSparse = S.assessTextContentQuality({ items: [{ str: "12" }] });
        const qGarbled = S.assessTextContentQuality({
          items: [{ str: "\\uFFFD\\uE001\\uE002\\uFFFD\\uE003\\uFFFD\\uE004\\uE005\\uFFFD\\uE006" }]
        });
        const qGood = S.assessTextContentQuality({
          items: [{ str: "Dopamine signaling regulates social exploration across behavioral trials." }]
        });

        // Unified de-hyphenation + soft hyphen offset mapping
        const joined = S.buildJoinedSpanModel([
          { idx: 10, rawText: "  syner\\u00adgis- ", startOffset: 0, endOffset: 12 },
          { idx: 11, rawText: "tic tracking. ", startOffset: 0, endOffset: 14 },
        ]);
        const sent = S.splitParagraphEntriesIntoSentences([
          { idx: 10, rawText: "  syner\\u00adgis- " },
          { idx: 11, rawText: "tic tracking. " },
        ], 1);

        // OCR line preservation + layout block paragraph breaks
        const ocrLines = S.buildLinesFromDomEntries([
          { idx: 0, text: "Introduction", x: 50, y: 40, w: 120, h: 18, ocrLineId: 0, ocrBlockId: 0, layoutClass: "Title" },
          { idx: 1, text: "Mice", x: 50, y: 66, w: 40, h: 12, ocrLineId: 1, ocrBlockId: 1, layoutClass: "Text" },
          { idx: 2, text: "explore.", x: 96, y: 66, w: 55, h: 12, ocrLineId: 1, ocrBlockId: 1, layoutClass: "Text" },
        ]);
        const ocrParas = S.linesToParagraphs(ocrLines, 1, true);

        // Unbalanced last-page 2-column layout (full left col, short right col)
        const leftLines = [];
        for (let i = 0; i < 10; i++) {
          leftLines.push({ xMin: 40, xMax: 280, yMin: 50 + i * 24, yMax: 66 + i * 24, yCenter: 58 + i * 24, h: 16, text: "L" + i });
        }
        const rightLines = [];
        for (let i = 0; i < 3; i++) {
          rightLines.push({ xMin: 340, xMax: 560, yMin: 50 + i * 24, yMax: 66 + i * 24, yCenter: 58 + i * 24, h: 16, text: "R" + i });
        }
        const colGroups = S.groupLinesIntoColumns(leftLines.concat(rightLines), 600, true);

        // Unicode word tokenization (Greek + Arabic + CJK + Latin)
        const uniTokens = S.tokenizeWords("Alpha αβγ مرحبا 小鼠", []);

        print(JSON.stringify({
          qEmpty,
          qSparse,
          qGarbled,
          qGood,
          joinedCombined: joined.combined,
          sentText: sent[0] ? sent[0].text : "",
          ocrLineCount: ocrLines.length,
          ocrParaCount: ocrParas.length,
          ocrParaTexts: ocrParas.map((p) => p.text),
          colGroupCount: colGroups.length,
          colGroupLengths: colGroups.map((g) => g.length),
          uniTokenTexts: uniTokens.map((t) => t.text),
        }));
        """
    )

    assert out["qEmpty"]["status"] == "empty"
    assert out["qEmpty"]["needsOcr"] is True
    assert out["qSparse"]["status"] == "sparse"
    assert out["qSparse"]["needsOcr"] is True
    assert out["qGarbled"]["status"] == "garbled"
    assert out["qGarbled"]["needsOcr"] is True
    assert out["qGood"]["status"] == "good"
    assert out["qGood"]["needsOcr"] is False

    assert out["joinedCombined"] == "synergistic tracking."
    assert out["sentText"] == "synergistic tracking."
    assert out["ocrLineCount"] == 2
    assert out["ocrParaCount"] == 2
    assert out["ocrParaTexts"] == ["Introduction", "Mice explore."]
    assert out["colGroupCount"] == 2
    assert out["colGroupLengths"] == [10, 3]
    assert out["uniTokenTexts"] == ["Alpha", "αβγ", "مرحبا", "小", "鼠"]


def test_pdf_viewer_ocr_bridge_worker_stale_guard_and_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    pdf_path = tmp_path / "scan.pdf"
    pdf_path.write_bytes(b"%PDF-1.7\n%%EOF\n")

    scripts_run: list[str] = []
    statuses: list[str] = []

    class _FakePage:
        def runJavaScript(self, script: str, callback=None) -> None:  # noqa: N802
            scripts_run.append(script)
            if callable(callback):
                callback(None)

    widget = PdfViewerWidget.__new__(PdfViewerWidget)
    QtWidgets.QWidget.__init__(widget)
    widget._pdf_path = pdf_path
    widget._pdf_key = "abc123"
    widget._use_web_engine = True
    widget._pdfjs_active = True
    widget._web_view = SimpleNamespace(page=lambda: _FakePage())
    widget._ocr_assist_enabled = True
    widget._ocr_generation = 2
    widget._ocr_in_flight = set()
    widget._ocr_pages_cache = {}
    widget._ocr_status_text = ""
    widget._current_page = 0
    started_tasks: list[_OcrPdfPageTask] = []
    widget._thread_pool = SimpleNamespace(start=lambda t: started_tasks.append(t))
    widget.ocr_status_changed.connect(statuses.append)

    bridge = _PdfReaderBridge(widget)
    meta = bridge.metaObject()
    assert meta.indexOfSlot("requestPageOcr(QVariant)") >= 0

    # Wrong pdfKey is ignored cleanly.
    bridge.requestPageOcr(
        {"pdfKey": "other", "pageNum": 1, "imageDataUrl": _make_png_data_url()}
    )
    assert not started_tasks

    # Matching request schedules one task and deduplicates repeats while in flight.
    data_url = _make_png_data_url()
    bridge.requestPageOcr(
        {
            "pdfKey": "abc123",
            "pageNum": 1,
            "imageDataUrl": data_url,
            "reason": "no embedded text layer",
        }
    )
    bridge.requestPageOcr({"pdfKey": "abc123", "pageNum": 1, "imageDataUrl": data_url})
    assert len(started_tasks) == 1
    assert (2, 1) in widget._ocr_in_flight

    payload = {
        "schemaVersion": 1,
        "pageNum": 1,
        "meanConfidence": 0.94,
        "lines": [
            {
                "lineId": 0,
                "text": "Scanned text",
                "bbox": [0.1, 0.2, 0.5, 0.25],
                "words": [
                    {"text": "Scanned", "bbox": [0.1, 0.2, 0.3, 0.25]},
                    {"text": "text", "bbox": [0.32, 0.2, 0.5, 0.25]},
                ],
            }
        ],
    }

    # Stale generation result is ignored without injecting into PDF.js.
    widget._on_ocr_page_ready(1, 1, json.dumps(payload))
    assert not scripts_run

    # Active generation pushes window.__annolidApplyOcrPage and updates status.
    widget._on_ocr_page_ready(2, 1, json.dumps(payload))
    assert (2, 1) not in widget._ocr_in_flight
    assert any("__annolidApplyOcrPage(1," in s for s in scripts_run)
    assert "OCR enhanced page 1 (1 lines, 94%)" in statuses[-1]

    # Manual OCR trigger sends __annolidRequestOcrForPage.
    scripts_run.clear()
    widget.ocr_current_page(force=True)
    assert any("__annolidRequestOcrForPage(1, true)" in s for s in scripts_run)

    # Bootstrap HTML includes ocrAssistEnabled & initialOcrPages cleanly.
    html = _build_pdfjs_viewer_html(
        asset_base_url="http://127.0.0.1:9999",
        pdf_key="abc123",
        initial_state={},
        pdf_url="http://127.0.0.1:9999/pdf/x",
        pdf_b64="",
        pdf_title="scan.pdf",
        ocr_assist_enabled=True,
        initial_ocr_pages={"1": payload},
    )
    assert '"ocrAssistEnabled": true' in html
    assert '"initialOcrPages": {"1":' in html
    assert "window.__annolidOcrPages =" in html

    # Reader controls expose OCR toggle, manual button, and status label.
    controls = PdfReaderControlsWidget()
    toggled: list[bool] = []
    manual_clicks: list[bool] = []
    controls.ocr_assist_changed.connect(toggled.append)
    controls.ocr_current_page_requested.connect(lambda: manual_clicks.append(True))
    controls.set_reader_available(True)
    controls.ocr_assist_checkbox.setChecked(False)
    controls.ocr_page_button.click()
    controls.set_ocr_status("OCR enhanced page 1 (1 lines, 94%)")
    assert toggled == [False]
    assert manual_clicks == [True]
    assert "OCR enhanced page 1" in controls.ocr_status_label.text()

    controls.close()
    widget.close()
