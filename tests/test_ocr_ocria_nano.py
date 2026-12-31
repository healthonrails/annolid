"""Deterministic unit, CLI, PDF, video, agent-tool, and GUI tests for OCRia-nano-1."""

from __future__ import annotations

import asyncio
import csv
import json
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
import pytest

from annolid.core.models.adapters import ocria_nano_onnx as ocria
from annolid.domain.ocr import (
    OCRDocumentResult,
    OCRIA_NANO_MODEL_ID,
    OCRLine,
    OCROptions,
    OCRPageResult,
    OCRWord,
    build_labelme_document,
    build_video_timeline_events,
    document_to_csv_rows,
    document_to_srt,
    format_lines_as_markdown,
    format_lines_as_text,
    format_timestamp_srt,
    lines_to_labelme_shapes,
    parse_roi,
)
from annolid.services import ocr_cli, ocr_service, pdf_parsing
from annolid.utils.cancellation import InferenceCancelledError


# ---------------------------------------------------------------------------
# Synthetic ONNX sessions for deterministic offline testing
# ---------------------------------------------------------------------------


class _FakeDetSession:
    """Synthetic det.onnx returning high-probability horizontal text bands."""

    def __init__(self, bands: list[tuple[float, float, float, float]]) -> None:
        # Normalized (x0, y0, x1, y1) in [0, 1]
        self._bands = bands

    def run(
        self, output_names: list[str], inputs: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        assert output_names == ["prob"]
        x = inputs["x"]
        assert x.ndim == 4 and x.shape[1] == 3
        h, w = int(x.shape[2]), int(x.shape[3])
        ph, pw = max(4, h // 4), max(4, w // 4)
        prob = np.zeros((1, 1, ph, pw), dtype=np.float32)
        for bx0, by0, bx1, by1 in self._bands:
            x0 = max(0, min(pw - 1, int(round(bx0 * pw))))
            x1 = max(x0 + 1, min(pw, int(round(bx1 * pw))))
            y0 = max(0, min(ph - 1, int(round(by0 * ph))))
            y1 = max(y0 + 1, min(ph, int(round(by1 * ph))))
            prob[0, 0, y0:y1, x0:x1] = 0.92
        return [prob]


class _FakeRouterSession:
    """Synthetic router.onnx predicting script logits and upside-down logits."""

    def __init__(self, *, group_idx: int = 0, upside_down: bool = False) -> None:
        self._group_idx = int(group_idx)
        self._upside_down = bool(upside_down)

    def run(
        self, output_names: list[str], inputs: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        assert output_names == ["group", "flip"]
        x = inputs["x"]
        assert (
            x.ndim == 4 and x.shape[1] == 1 and x.shape[2] == 32 and x.shape[3] == 512
        )
        b = int(x.shape[0])
        g = np.full((b, 4), -4.0, dtype=np.float32)
        g[:, self._group_idx] = 6.0
        f = np.zeros((b, 2), dtype=np.float32)
        if self._upside_down:
            f[:, 1] = 6.0
        else:
            f[:, 0] = 6.0
        return [g, f]


class _FakeRecSession:
    """Synthetic rec_*.onnx emitting CTC token IDs and confidences."""

    def __init__(
        self, charset: list[str], text_sequence: list[str], conf: float = 0.95
    ) -> None:
        self._char_to_id = {ch: idx + 1 for idx, ch in enumerate(charset)}
        self._texts = list(text_sequence)
        self._conf = float(conf)
        self._call_idx = 0

    def run(
        self, output_names: list[str], inputs: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        x = inputs["x"]
        b, _, _, w = x.shape
        t = max(1, int(w) // 4)
        if output_names == ["ids"]:
            # Stride probe run
            return [np.zeros((b, t), dtype=np.int64)]
        ids = np.zeros((b, t), dtype=np.int64)
        conf = np.zeros((b, t), dtype=np.float32)
        for row in range(b):
            text = self._texts[self._call_idx % len(self._texts)]
            self._call_idx += 1
            pos = 1
            for ch in text:
                if pos >= t:
                    break
                cid = self._char_to_id.get(ch, 0)
                if cid > 0:
                    ids[row, pos] = cid
                    conf[row, pos] = self._conf
                    pos += 2  # leave blank gap between repeated chars
        return [ids, conf]


def _make_fake_engine(
    texts: list[str],
    *,
    bands: list[tuple[float, float, float, float]] | None = None,
    options: OCROptions | None = None,
    group_idx: int = 0,
    upside_down: bool = False,
) -> ocria.OcriaNanoOnnxEngine:
    charset = list(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 :.-_/|,"
    )
    active_bands = bands or [(0.05, 0.32, 0.95, 0.35)]
    det = ocria._OcriaDetector(
        _FakeDetSession(active_bands),
        long_side=640,
        thresh=0.55,
        merge=0.6,
        adaptive=False,
        faint=False,
    )
    router = ocria._OcriaRouter(
        _FakeRouterSession(group_idx=group_idx, upside_down=upside_down)
    )
    rec = ocria._OcriaRecognizer(_FakeRecSession(charset, texts), charset)
    return ocria.OcriaNanoOnnxEngine(
        detector=det,
        router=router,
        recognizers=[rec, rec, rec, rec],
        options=options
        or OCROptions(
            adaptive_small_print=False,
            split_gutters=False,
            auto_orient=True,
            script_rescue=False,
            detect_faint=False,
        ),
    )


def _create_sample_video(path: Path, *, num_frames: int = 6, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 180))
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((180, 320, 3), 245, dtype=np.uint8)
            cv2.putText(
                frame,
                f"TRIAL {i:02d}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (15, 15, 15),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()


# ---------------------------------------------------------------------------
# 1. Domain contracts, formatting, SRT, CSV, and LabelMe conversion
# ---------------------------------------------------------------------------


def test_parse_roi_valid_and_invalid() -> None:
    assert parse_roi(None) is None
    assert parse_roi("") is None
    assert parse_roi("10, 20, 300, 80") == (10, 20, 300, 80)
    assert parse_roi([0.4, 5.6, 100.2, 40.9]) == (0, 6, 100, 41)

    with pytest.raises(ValueError):
        parse_roi("10,20,30")
    with pytest.raises(ValueError):
        parse_roi("100,20,50,80")
    with pytest.raises(ValueError):
        parse_roi("-1,0,20,20")


def test_format_lines_as_markdown_tables_headings_and_paragraphs() -> None:
    lines = [
        OCRLine(text="Experiment Summary", bbox=(20, 10, 300, 50), confidence=0.98),
        OCRLine(text="Metric", bbox=(20, 80, 120, 98), confidence=0.95),
        OCRLine(text="Value", bbox=(220, 80, 300, 98), confidence=0.96),
        OCRLine(text="FPS", bbox=(20, 105, 80, 123), confidence=0.97),
        OCRLine(text="30.0", bbox=(220, 105, 280, 123), confidence=0.99),
        OCRLine(text="Notes after gap.", bbox=(20, 200, 260, 218), confidence=0.94),
    ]
    text = format_lines_as_text(lines)
    md = format_lines_as_markdown(lines)
    assert "Experiment Summary" in text
    assert "## Experiment Summary" in md
    assert "| Metric | Value |" in md
    assert "| FPS | 30.0 |" in md
    assert "Notes after gap." in md


def test_video_timeline_dedup_srt_csv_and_labelme_merge() -> None:
    pages = (
        OCRPageResult(
            source_type="video_frame",
            source_path="/tmp/demo.mp4",
            frame_index=0,
            timestamp_s=0.0,
            width=320,
            height=180,
            lines=(
                OCRLine(
                    text="00:00:01 TRIAL A",
                    bbox=(10, 10, 180, 36),
                    confidence=0.94,
                    polygon=((10, 10), (180, 10), (180, 36), (10, 36)),
                    words=(
                        OCRWord(text="00:00:01", bbox=(10, 10, 90, 36)),
                        OCRWord(text="TRIAL", bbox=(95, 10, 150, 36)),
                    ),
                ),
            ),
            text="00:00:01 TRIAL A",
            markdown="00:00:01 TRIAL A",
            backend="ocria-nano-onnx",
        ),
        OCRPageResult(
            source_type="video_frame",
            source_path="/tmp/demo.mp4",
            frame_index=10,
            timestamp_s=1.0,
            width=320,
            height=180,
            lines=(
                OCRLine(
                    text="00:00:01 TRIAL A",
                    bbox=(10, 10, 180, 36),
                    confidence=0.96,
                ),
            ),
            text="00:00:01 TRIAL A",
            markdown="00:00:01 TRIAL A",
            backend="ocria-nano-onnx",
        ),
        OCRPageResult(
            source_type="video_frame",
            source_path="/tmp/demo.mp4",
            frame_index=20,
            timestamp_s=2.0,
            width=320,
            height=180,
            lines=(
                OCRLine(
                    text="00:00:02 TRIAL B",
                    bbox=(10, 10, 180, 36),
                    confidence=0.91,
                ),
            ),
            text="00:00:02 TRIAL B",
            markdown="00:00:02 TRIAL B",
            backend="ocria-nano-onnx",
        ),
    )
    events = build_video_timeline_events(pages, fps=10.0, step_frames=10)
    assert len(events) == 2
    assert events[0].start_frame == 0 and events[0].end_frame == 10
    assert events[0].frame_count == 2
    assert events[1].start_frame == 20 and events[1].text == "00:00:02 TRIAL B"

    doc = OCRDocumentResult(
        source_type="video",
        source_path="/tmp/demo.mp4",
        pages=pages,
        text="demo",
        markdown="demo",
        backend="ocria-nano-onnx",
        timeline_events=events,
        metadata={"fps": 10.0, "step": 10},
    )
    srt = document_to_srt(doc)
    assert format_timestamp_srt(1.25) == "00:00:01,250"
    assert "00:00:00,000 --> 00:00:02,000" in srt
    assert "00:00:01 TRIAL A" in srt
    assert "00:00:02 TRIAL B" in srt

    rows = document_to_csv_rows(doc)
    assert len(rows) == 3
    assert rows[0]["frame_index"] == 0 and rows[0]["text"] == "00:00:01 TRIAL A"

    shapes_rect = lines_to_labelme_shapes(
        pages[0].lines, label_mode="text", shape_type="rectangle"
    )
    assert len(shapes_rect) == 1
    assert shapes_rect[0]["shape_type"] == "rectangle"
    assert shapes_rect[0]["points"] == [[10.0, 10.0], [180.0, 36.0]]
    assert shapes_rect[0]["label"] == "00:00:01 TRIAL A"

    existing = {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {"label": "mouse_1", "points": [[1, 1], [5, 1], [5, 5]], "flags": {}},
            {
                "label": "ocr_text",
                "points": [[0, 0], [10, 10]],
                "flags": {"ocr": True},
            },
        ],
        "imagePath": "frame.png",
        "imageWidth": 320,
        "imageHeight": 180,
    }
    merged = build_labelme_document(
        pages[0], existing_doc=existing, replace_existing_ocr=True
    )
    labels = [s["label"] for s in merged["shapes"]]
    assert "mouse_1" in labels
    assert labels.count("ocr_text") == 1


# ---------------------------------------------------------------------------
# 2. OCRia-nano-1 adapter algorithms & synthetic end-to-end ONNX execution
# ---------------------------------------------------------------------------


def test_clean_latin_and_junk_and_quad_helpers() -> None:
    assert ocria.clean_latin("pt6а-42 Привет") == "pt6a-42 Привет"
    assert ocria.clean_latin("REPՍBLQՍE FRANÇAISE") == "REPUBLQUE FRANÇAISE"
    assert ocria.clean_latin("KLAR 08 (UA०८ SHIP TERM") == "KLAR 08 (UA08 SHIP TERM"
    assert (
        ocria.clean_latin("significant at α = 0.05 level")
        == "significant at α = 0.05 level"
    )
    assert ocria.clean_latin("Привет мир, как дела") == "Привет мир, как дела"
    assert ocria.is_junk("---", 0.99)
    assert ocria.is_junk("x", 0.5)
    assert not ocria.is_junk("x", 0.95)
    assert ocria.is_short_token(" 12 ")
    assert not ocria.is_short_token("1 2")

    # Collinear merge joins two horizontal pieces separated by a small gap
    q1 = np.array([[10, 20], [100, 20], [100, 40], [10, 40]], dtype=np.float32)
    q2 = np.array([[108, 20], [200, 20], [200, 40], [108, 40]], dtype=np.float32)
    merged = ocria.merge_collinear([q1, q2], gap=0.6)
    assert len(merged) == 1
    assert float(merged[0][:, 0].min()) == pytest.approx(10.0, abs=1.0)
    assert float(merged[0][:, 0].max()) == pytest.approx(200.0, abs=1.0)


def test_synthetic_engine_recognizes_image_and_maps_roi_coords() -> None:
    engine = _make_fake_engine(["Mouse 01 Trial 42"])
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    page = engine.recognize_page(img, source_type="image", roi=(50, 40, 350, 140))

    assert page.width == 400 and page.height == 240
    assert len(page.lines) == 1
    line = page.lines[0]
    assert line.text == "Mouse 01 Trial 42"
    assert line.confidence == pytest.approx(0.95, abs=1e-3)
    # Coordinates shifted back into full image space by ROI offset (+50, +40)
    assert line.bbox[0] >= 50
    assert line.bbox[1] >= 40
    assert line.bbox[2] <= 350
    assert line.bbox[3] <= 140
    assert len(line.words) == 4
    assert [w.text for w in line.words] == ["Mouse", "01", "Trial", "42"]


def test_download_ocria_models_checksum_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = tmp_path / "ocria_models"
    fake_payloads: dict[str, bytes] = {}
    pinned: list[ocria.PinnedOcriaArtifact] = []
    for name, group in (
        ("det.onnx", "core"),
        ("det.meta.json", "core"),
        ("router.onnx", "core"),
        ("rec_latin.onnx", "latin"),
        ("rec_latin.charset.json", "latin"),
    ):
        data = f"payload:{name}".encode("utf-8")
        fake_payloads[name] = data
        pinned.append(
            ocria.PinnedOcriaArtifact(
                name=name,
                size=len(data),
                sha256=ocria.compute_sha256_bytes(data),
                group=group,
            )
        )

    monkeypatch.setattr(ocria, "OCRIA_NANO_OCR_ARTIFACTS", tuple(pinned))

    def _fake_download(url: str, dest: Path) -> str:
        fname = url.rsplit("/", 1)[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fake_payloads[fname])
        return str(dest)

    monkeypatch.setattr(ocria, "_http_chunked_download", _fake_download)

    status = ocria.download_ocria_models(model_dir, scripts=("latin",))
    assert status["ready"] is True
    assert status["all_requested_installed"] is True
    assert len(status["downloaded_files"]) == 5

    # Second call reuses verified files without re-downloading
    status2 = ocria.download_ocria_models(model_dir, scripts=("latin",))
    assert status2["downloaded_files"] == []
    assert len(status2["reused_files"]) == 5

    # Corrupted download is rejected and unlinked
    def _bad_download(url: str, dest: Path) -> str:
        dest.write_bytes(b"corrupted")
        return str(dest)

    monkeypatch.setattr(ocria, "_http_chunked_download", _bad_download)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ocria.download_ocria_models(model_dir, scripts=("latin",), force=True)


# ---------------------------------------------------------------------------
# 3. Service layer: images, PDFs (digital + scanned), video, exports, fallback
# ---------------------------------------------------------------------------


def test_ocr_pdf_auto_and_ocr_only_and_pdf_parsing_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()
    # Page 1: born-digital text layer
    p1 = doc.new_page(width=400, height=300)
    p1.insert_text(
        (36, 60),
        "Digital page header with enough text for direct PyMuPDF extraction.",
    )
    # Page 2: scanned raster image only (no text layer)
    p2 = doc.new_page(width=400, height=300)
    scan_img = np.full((240, 320, 3), 250, dtype=np.uint8)
    cv2.putText(
        scan_img, "SCANNED NOTE", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2
    )
    ok, png_bytes = cv2.imencode(".png", scan_img)
    assert ok
    p2.insert_image(pymupdf.Rect(20, 20, 380, 260), stream=png_bytes.tobytes())
    doc.save(str(pdf_path))
    doc.close()

    fake_engine = _make_fake_engine(["SCANNED LAB NOTEBOOK PAGE 2"])
    monkeypatch.setattr(
        ocr_service, "get_cached_ocria_engine", lambda *a, **kw: fake_engine
    )
    monkeypatch.setattr(ocria, "get_cached_ocria_engine", lambda *a, **kw: fake_engine)

    # Auto mode: page 1 digital, page 2 OCRia-nano-1
    auto_res = ocr_service.ocr_pdf(pdf_path, mode="auto", dpi=150)
    assert len(auto_res.pages) == 2
    assert auto_res.pages[0].used_ocr is False
    assert "Digital page header" in auto_res.pages[0].text
    assert auto_res.pages[1].used_ocr is True
    assert "SCANNED LAB NOTEBOOK PAGE 2" in auto_res.pages[1].text
    assert auto_res.backend == "pymupdf+ocria-nano-onnx"

    # Forced OCR-only mode runs OCRia-nano-1 on both pages
    forced_res = ocr_service.ocr_pdf(pdf_path, mode="ocr_only", dpi=150)
    assert all(p.used_ocr for p in forced_res.pages)

    # pdf_parsing.extract_pdf_text(..., ocr_fallback=True) seamlessly reads scanned page 2
    txt, pages_read, total_pages, backend = pdf_parsing.extract_pdf_text(
        pdf_path, start_index=0, pages_limit=2, ocr_fallback=True
    )
    assert pages_read == 2 and total_pages == 2
    assert backend == "pymupdf+ocria-nano"
    assert "SCANNED LAB NOTEBOOK PAGE 2" in txt


def test_ocr_video_sampling_roi_cancellation_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "trial.mp4"
    _create_sample_video(video_path, num_frames=6, fps=10.0)
    fake_engine = _make_fake_engine(["TRIAL 00", "TRIAL 00", "TRIAL 04"])
    monkeypatch.setattr(
        ocr_service, "get_cached_ocria_engine", lambda *a, **kw: fake_engine
    )

    res = ocr_service.ocr_video(
        video_path,
        start_frame=0,
        end_frame=-1,
        step=2,
        roi=(0, 0, 260, 120),
        deduplicate=True,
    )
    assert res.source_type == "video"
    assert [p.frame_index for p in res.pages] == [0, 2, 4]
    assert len(res.timeline_events) == 2
    assert res.timeline_events[0].text == "TRIAL 00"
    assert res.timeline_events[1].text == "TRIAL 04"

    # Test atomic exports (srt, csv, json, markdown, labelme dir)
    srt_p = tmp_path / "out.srt"
    csv_p = tmp_path / "out.csv"
    json_p = tmp_path / "out.json"
    lm_dir = tmp_path / "labelme_out"
    ocr_service.export_ocr_result(res, srt_p, fmt="srt")
    ocr_service.export_ocr_result(res, csv_p, fmt="csv")
    ocr_service.export_ocr_result(res, json_p, fmt="json")
    written_lm = ocr_service.export_ocr_result(res, lm_dir, fmt="labelme")

    assert "TRIAL 00" in srt_p.read_text(encoding="utf-8")
    with csv_p.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    parsed_json = json.loads(json_p.read_text(encoding="utf-8"))
    assert parsed_json["total_lines"] == 3
    assert len(written_lm) == 3

    # Test stop_event cancellation
    stop = threading.Event()
    stop.set()
    with pytest.raises(InferenceCancelledError):
        ocr_service.ocr_video(video_path, stop_event=stop)


# ---------------------------------------------------------------------------
# 4. CLI & Agent Tool integration (including path sandboxing)
# ---------------------------------------------------------------------------


def test_ocr_cli_status_and_run_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    img_path = tmp_path / "plate.png"
    img = np.full((160, 320, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(img_path), img)
    out_md = tmp_path / "plate.md"

    fake_engine = _make_fake_engine(["CAGE A14"])
    monkeypatch.setattr(
        ocr_service, "get_cached_ocria_engine", lambda *a, **kw: fake_engine
    )
    monkeypatch.setenv("ANNOLID_OCRIA_MODEL_DIR", str(tmp_path / "empty_models"))

    rc_status = ocr_cli.main(["status", "--json"])
    assert rc_status == 0
    status_data = json.loads(capsys.readouterr().out)
    assert status_data["model_id"] == OCRIA_NANO_MODEL_ID

    rc_run = ocr_cli.main(["run", str(img_path), "--output", str(out_md), "--json"])
    assert rc_run == 0
    run_data = json.loads(capsys.readouterr().out)
    assert run_data["total_lines"] == 1
    assert "CAGE A14" in out_md.read_text(encoding="utf-8")


def test_agent_run_ocr_tool_and_workspace_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools import OcrStatusTool, RunOcrTool

    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside.png"
    inside = workspace / "inside.png"
    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    cv2.imwrite(str(outside), img)
    cv2.imwrite(str(inside), img)

    fake_engine = _make_fake_engine(["BEHAVIOR LOG 01"])
    monkeypatch.setenv("ANNOLID_OCRIA_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(
        ocr_service, "get_cached_ocria_engine", lambda *a, **kw: fake_engine
    )

    status_tool = OcrStatusTool()
    status_res = json.loads(asyncio.run(status_tool.execute()))
    assert status_res["model_id"] == OCRIA_NANO_MODEL_ID

    run_tool = RunOcrTool(allowed_dir=workspace)
    # Blocked outside allowed_dir
    blocked = json.loads(asyncio.run(run_tool.execute(path=str(outside))))
    assert "error" in blocked

    # Allowed inside workspace with output export
    out_file = workspace / "result.md"
    ok_res = json.loads(
        asyncio.run(
            run_tool.execute(
                path=str(inside),
                output_path=str(out_file),
                output_format="markdown",
            )
        )
    )
    assert ok_res["total_lines"] == 1
    assert "BEHAVIOR LOG 01" in ok_res["markdown"]
    assert out_file.is_file()


# ---------------------------------------------------------------------------
# 5. Headless PySide6 GUI Studio smoke test
# ---------------------------------------------------------------------------


def test_ocr_studio_dialog_headless_ui_and_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qtpy = pytest.importorskip("qtpy")
    from qtpy import QtWidgets

    from annolid.gui.widgets.ocr_studio_dialog import OcrStudioDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    monkeypatch.setenv("ANNOLID_OCRIA_MODEL_DIR", str(tmp_path / "models"))
    applied: list[tuple[list[dict[str, Any]], bool]] = []
    jumped: list[int] = []

    dlg = OcrStudioDialog(
        current_image_getter=lambda: np.full((120, 240, 3), 255, dtype=np.uint8),
        current_roi_getter=lambda: (10, 12, 200, 80),
        current_video_getter=lambda: str(tmp_path / "demo.mp4"),
        current_pdf_getter=lambda: str(tmp_path / "paper.pdf"),
        apply_shapes_callback=lambda shapes, replace: (
            applied.append((list(shapes), bool(replace))) or len(shapes)
        ),
    )
    dlg.studio.jumpToFrameRequested.connect(jumped.append)

    assert dlg.studio.video_path_edit.text().endswith("demo.mp4")
    assert dlg.studio.pdf_path_edit.text().endswith("paper.pdf")
    # 12 OCR artifacts + tablenet.onnx LayoutNet
    assert (
        dlg.studio.artifacts_table.rowCount() == len(ocria.OCRIA_NANO_OCR_ARTIFACTS) + 1
    )

    # Toggling LayoutNet syncs Frame & PDF checkboxes and updates CLI preview
    dlg.studio.enable_layout_cb.setChecked(True)
    assert dlg.studio.pdf_layout_cb.isChecked() is True
    assert dlg.studio.include_layout_download_cb.isChecked() is True
    assert "--layout" in dlg.studio.cli_preview_edit.text()

    # Populate ROI from canvas selection
    dlg.studio._fill_roi_from_selection(dlg.studio.frame_roi_edit)
    assert dlg.studio.frame_roi_edit.text() == "10,12,200,80"

    # Populate synthetic frame result & add OCR boxes to canvas
    sample_page = OCRPageResult(
        source_type="image",
        source_path=None,
        width=240,
        height=120,
        lines=(
            OCRLine(
                text="MOUSE 7",
                bbox=(12, 14, 150, 44),
                confidence=0.97,
                polygon=((12, 14), (150, 14), (150, 44), (12, 44)),
            ),
        ),
        text="MOUSE 7",
        markdown="MOUSE 7",
        backend="ocria-nano-onnx",
    )
    dlg.studio._last_frame_result = sample_page
    dlg.studio._populate_frame_result(sample_page)
    assert dlg.studio.frame_lines_table.rowCount() == 1
    assert dlg.studio.add_shapes_btn.isEnabled()

    dlg.studio._on_add_shapes_to_canvas()
    assert len(applied) == 1
    assert applied[0][0][0]["description"] == "MOUSE 7"
    assert applied[0][1] is True

    # Populate synthetic video result & double-click frame row -> jump signal
    vid_doc = OCRDocumentResult(
        source_type="video",
        source_path=str(tmp_path / "demo.mp4"),
        pages=(
            OCRPageResult(
                source_type="video_frame",
                source_path=str(tmp_path / "demo.mp4"),
                frame_index=42,
                timestamp_s=1.4,
                width=240,
                height=120,
                lines=sample_page.lines,
                text="MOUSE 7",
                markdown="MOUSE 7",
                backend="ocria-nano-onnx",
            ),
        ),
        text="MOUSE 7",
        markdown="MOUSE 7",
        backend="ocria-nano-onnx",
    )
    dlg.studio._populate_video_result(vid_doc)
    dlg.studio._on_video_row_double_clicked(0, 0)
    assert jumped == [42]

    dlg.close()
    del qtpy


# ---------------------------------------------------------------------------
# 6. Residual-risk regression tests (LayoutNet, 16-bit, RTL BiDi, NDJSON, etc.)
# ---------------------------------------------------------------------------


class _FakeLayoutSession:
    """Synthetic tablenet.onnx emitting node, 5-head pair, and 13-class logits."""

    def __init__(
        self,
        node: np.ndarray,
        pair: np.ndarray,
        cls: np.ndarray,
        *,
        feat_dim: int = 68,
    ) -> None:
        self._node = node.astype(np.float32)
        self._pair = pair.astype(np.float32)
        self._cls = cls.astype(np.float32)
        self._feat_dim = int(feat_dim)

    def get_inputs(self) -> list[Any]:
        class _Inp:
            def __init__(self, name: str, shape: list[Any]) -> None:
                self.name = name
                self.shape = shape

        return [_Inp("feats", [1, "N", self._feat_dim])]

    def run(
        self, output_names: list[str], inputs: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        assert output_names == ["node", "pair", "cls"]
        n = int(self._node.shape[0])
        assert inputs["feats"].shape == (1, n, self._feat_dim)
        assert inputs["mask"].shape == (1, n) and inputs["mask"].dtype == bool
        assert inputs["pairf"].shape == (1, n, n, 2)
        assert inputs["image"].shape == (1, 1, 1024, 1024)
        assert inputs["boxes"].shape == (1, n, 4)
        assert inputs["valid"].shape == (1, 2)
        return [self._node[None, ...], self._pair[None, ...], self._cls[None, ...]]


def test_layoutnet_spanning_table_and_semantic_blocks() -> None:
    from annolid.core.models.adapters.ocria_layout_onnx import OcriaLayoutNetOnnx
    from annolid.domain.ocr import (
        OCRIA_LAYOUT_CLASSES,
        OCRTable,
        OCRTableCell,
        format_layout_as_markdown,
    )

    # 7 lines: Title, spanning header (colspan=2), 2x2 data rows, Footnote
    lines = [
        OCRLine(text="Quarterly Metrics", bbox=(40, 20, 340, 52), confidence=0.99),
        OCRLine(text="Summary", bbox=(40, 90, 360, 112), confidence=0.98),
        OCRLine(text="Mouse A", bbox=(40, 130, 150, 152), confidence=0.96),
        OCRLine(text="95.2%", bbox=(230, 130, 340, 152), confidence=0.97),
        OCRLine(text="Mouse B", bbox=(40, 168, 150, 190), confidence=0.95),
        OCRLine(text="98.1%", bbox=(230, 168, 340, 190), confidence=0.96),
        OCRLine(text="N = 20 animals.", bbox=(40, 240, 260, 258), confidence=0.94),
    ]
    n = len(lines)
    node = np.full((n, 2), -6.0, dtype=np.float32)
    # Lines 1..5 in table; line 1 is header
    node[1:6, 0] = 6.0
    node[1, 1] = 6.0

    pair = np.full((5, n, n), -6.0, dtype=np.float32)
    # Head 0: same_table for lines 1..5
    for i in range(1, 6):
        for j in range(1, 6):
            pair[0, i, j] = 6.0
    # Head 1: same_row -> (1), (2,3), (4,5)
    for row_grp in ([1], [2, 3], [4, 5]):
        for i in row_grp:
            for j in row_grp:
                pair[1, i, j] = 6.0
    # Head 2: same_col -> col0={1,2,4}, col1={1,3,5} (line 1 spans both!)
    for col_grp in ([1, 2, 4], [1, 3, 5]):
        for i in col_grp:
            for j in col_grp:
                pair[2, i, j] = 6.0
    # Head 3: same_cell -> each line is its own cell
    for i in range(n):
        pair[3, i, i] = 6.0
    # Head 4: same_block -> Title(0), Table(1..5), Footnote(6)
    pair[4, 0, 0] = 6.0
    pair[4, 6, 6] = 6.0
    for i in range(1, 6):
        for j in range(1, 6):
            pair[4, i, j] = 6.0

    cls = np.full((n, len(OCRIA_LAYOUT_CLASSES)), -5.0, dtype=np.float32)
    cls[0, OCRIA_LAYOUT_CLASSES.index("Title")] = 6.0
    cls[1:6, OCRIA_LAYOUT_CLASSES.index("Table")] = 6.0
    cls[6, OCRIA_LAYOUT_CLASSES.index("Footnote")] = 6.0

    # White image with a horizontal ruling line below the header to exercise detect_ruling_lines
    img = np.full((320, 420, 3), 255, dtype=np.uint8)
    img[118:120, 35:370] = 20

    layout_net = OcriaLayoutNetOnnx(_FakeLayoutSession(node, pair, cls))
    annotated, tables, blocks = layout_net.analyze(img, lines, dpi=150.0)

    assert annotated[0].layout_class == "Title"
    assert annotated[1].layout_class == "Table"
    assert annotated[6].layout_class == "Footnote"
    assert len(tables) == 1
    tbl = tables[0]
    assert tbl.n_rows == 3 and tbl.n_cols == 2
    assert tbl.has_spans is True
    assert 0 in tbl.header_rows
    hdr_cell = next(c for c in tbl.cells if c.row == 0 and c.col == 0)
    assert hdr_cell.text == "Summary"
    assert hdr_cell.colspan == 2
    assert hdr_cell.is_header is True
    assert 'colspan="2"' in tbl.to_html()
    assert "<table" in tbl.to_markdown()  # spanning table falls back to HTML

    md = format_layout_as_markdown(annotated, tables, blocks)
    assert "# Quarterly Metrics" in md
    assert "<table" in md
    assert "*N = 20 animals.*" in md

    # Non-spanning table renders clean GFM Markdown pipe syntax
    simple_tbl = OCRTable(
        n_rows=2,
        n_cols=2,
        cells=(
            OCRTableCell(row=0, col=0, text="Metric", is_header=True),
            OCRTableCell(row=0, col=1, text="Score", is_header=True),
            OCRTableCell(row=1, col=0, text="F1"),
            OCRTableCell(row=1, col=1, text="0.97"),
        ),
        header_rows=(0,),
    )
    assert simple_tbl.has_spans is False
    assert "| Metric | Score |" in simple_tbl.to_markdown()
    assert "| F1 | 0.97 |" in simple_tbl.to_markdown()

    # HTML table preserves empty-cell placeholders so columns never shift left
    sparse_span_tbl = OCRTable(
        n_rows=3,
        n_cols=3,
        cells=(
            OCRTableCell(row=0, col=0, text="Cohort", is_header=True),
            OCRTableCell(row=0, col=1, colspan=2, text="Metrics", is_header=True),
            OCRTableCell(row=1, col=1, text="Precision", is_header=True),
            OCRTableCell(row=1, col=2, text="Recall", is_header=True),
            OCRTableCell(row=2, col=0, text="Mouse A"),
            OCRTableCell(row=2, col=1, text="0.96"),
            OCRTableCell(row=2, col=2, text="0.94"),
        ),
        header_rows=(0, 1),
    )
    sparse_html = sparse_span_tbl.to_html()
    assert '<tr><th>Cohort</th><th colspan="2">Metrics</th></tr>' in sparse_html
    assert "<tr><th></th><th>Precision</th><th>Recall</th></tr>" in sparse_html

    # LabelMe shapes propagate ocr_layout_class when present
    shapes = lines_to_labelme_shapes(annotated)
    assert shapes[0]["ocr_layout_class"] == "Title"
    assert shapes[6]["ocr_layout_class"] == "Footnote"


def test_high_bit_depth_and_float_image_normalization(tmp_path: Path) -> None:
    # 16-bit scientific grayscale TIFF saved to disk
    img16 = np.full((64, 128), 60000, dtype=np.uint16)
    img16[20:40, 20:100] = 1000
    tiff_path = tmp_path / "scientific_16bit.tif"
    assert cv2.imwrite(str(tiff_path), img16)

    rgb16, loaded_path = ocr_service._load_rgb_array(tiff_path)
    assert loaded_path == str(tiff_path)
    assert rgb16.dtype == np.uint8 and rgb16.shape == (64, 128, 3)
    assert int(rgb16.min()) < 20
    assert int(rgb16.max()) > 220

    # 12-bit camera frame in uint16 numpy array
    img12 = np.full((48, 80), 4000, dtype=np.uint16)
    img12[10:30, 10:60] = 100
    rgb12, _ = ocr_service._load_rgb_array(img12)
    assert rgb12.dtype == np.uint8 and rgb12.shape == (48, 80, 3)
    assert int(rgb12.min()) < 20 and int(rgb12.max()) > 240

    # Float32 [0, 1] RGB array
    img_f = np.full((48, 80, 3), 0.95, dtype=np.float32)
    img_f[10:30, 10:60] = 0.05
    rgb_f, _ = ocr_service._load_rgb_array(img_f)
    assert rgb_f.dtype == np.uint8 and rgb_f.shape == (48, 80, 3)
    assert int(rgb_f.min()) < 25 and int(rgb_f.max()) > 235


def test_rtl_bidi_bracket_mirroring_and_embedded_ltr_phrases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def _block_bidi(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "bidi" or name.startswith("bidi."):
            raise ImportError("python-bidi not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_bidi)

    # Visual left-to-right strings emitted by rec_rtl.onnx -> logical RTL order:
    # paired brackets mirrored properly, multi-word LTR phrase order preserved.
    assert (
        ocria._visual_to_logical_rtl("hello world (12) םולש") == "שלום (12) hello world"
    )
    assert ocria._visual_to_logical_rtl("(ןחבמ) םולש") == "שלום (מבחן)"


def test_export_ndjson_annotation_store_merge_and_path_traversal_guard(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    store_path = tmp_path / "session_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse_1",
                    "points": [[5.0, 5.0], [20.0, 20.0]],
                    "shape_type": "rectangle",
                    "flags": {},
                },
                {
                    "label": "ocr_text",
                    "points": [[0.0, 0.0], [50.0, 20.0]],
                    "shape_type": "rectangle",
                    "flags": {"ocr": True},
                    "description": "OLD OCR",
                },
            ],
            "imagePath": "session_000000000.png",
            "imageWidth": 320,
            "imageHeight": 180,
        },
    )

    doc = OCRDocumentResult(
        source_type="video",
        source_path=str(tmp_path / "session.mp4"),
        pages=(
            OCRPageResult(
                source_type="video_frame",
                source_path=str(tmp_path / "session.mp4"),
                frame_index=0,
                timestamp_s=0.0,
                width=320,
                height=180,
                lines=(
                    OCRLine(
                        text="NEW TS 00:00",
                        bbox=(10, 10, 140, 32),
                        confidence=0.98,
                    ),
                ),
                text="NEW TS 00:00",
                markdown="NEW TS 00:00",
                backend="ocria-nano-onnx",
            ),
            OCRPageResult(
                source_type="video_frame",
                source_path=str(tmp_path / "session.mp4"),
                frame_index=30,
                timestamp_s=1.0,
                width=320,
                height=180,
                lines=(
                    OCRLine(
                        text="NEW TS 00:01",
                        bbox=(10, 10, 140, 32),
                        confidence=0.97,
                    ),
                ),
                text="NEW TS 00:01",
                markdown="NEW TS 00:01",
                backend="ocria-nano-onnx",
            ),
        ),
        text="NEW TS 00:00\nNEW TS 00:01",
        markdown="NEW TS 00:00\nNEW TS 00:01",
        backend="ocria-nano-onnx",
    )

    # Auto format infers "ndjson" from .ndjson suffix and preserves manual shapes
    written = ocr_service.export_ocr_result(
        doc, store_path, fmt="auto", replace_existing_ocr=True
    )
    assert written == [store_path]
    rec0 = AnnotationStore(store_path).get_frame(0)
    rec30 = AnnotationStore(store_path).get_frame(30)
    assert rec0 is not None and rec30 is not None
    labels0 = [s["label"] for s in rec0["shapes"]]
    assert "mouse_1" in labels0
    assert labels0.count("ocr_text") == 1
    ocr_shape0 = next(s for s in rec0["shapes"] if s["label"] == "ocr_text")
    assert ocr_shape0["description"] == "NEW TS 00:00"
    assert rec30["shapes"][0]["description"] == "NEW TS 00:01"

    # Path-traversal source_path in multi-file LabelMe export stays strictly inside out_dir
    out_dir = tmp_path / "safe_labelme"
    evil_doc = OCRDocumentResult(
        source_type="image_dir",
        source_path="../../evil/dir",
        pages=(
            OCRPageResult(
                source_type="image",
                source_path="../../outside/escape.png",
                width=100,
                height=60,
                lines=(OCRLine(text="SAFE", bbox=(5, 5, 50, 25), confidence=0.9),),
                text="SAFE",
                markdown="SAFE",
                backend="ocria-nano-onnx",
            ),
            OCRPageResult(
                source_type="image",
                source_path="..\\..\\win_escape.png",
                width=100,
                height=60,
                lines=(OCRLine(text="SAFE2", bbox=(5, 5, 50, 25), confidence=0.9),),
                text="SAFE2",
                markdown="SAFE2",
                backend="ocria-nano-onnx",
            ),
        ),
        text="SAFE",
        markdown="SAFE",
        backend="ocria-nano-onnx",
    )
    lm_written = ocr_service.export_ocr_result(evil_doc, out_dir, fmt="labelme")
    assert len(lm_written) == 2
    for p in lm_written:
        assert p.resolve().is_relative_to(out_dir.resolve())
        assert p.is_file()


def test_cli_rejects_negative_frames_and_supports_layout_and_ndjson(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ocr_cli._parse_frame_list("0,-1,5")

    vid_path = tmp_path / "clip.mp4"
    _create_sample_video(vid_path, num_frames=4, fps=10.0)
    rc_bad = ocr_cli.main(["video", str(vid_path), "--frames=-2,1"])
    assert rc_bad == 2
    assert "non-negative" in capsys.readouterr().err

    monkeypatch.setenv("ANNOLID_OCRIA_MODEL_DIR", str(tmp_path / "empty_models"))
    rc_status = ocr_cli.main(["status", "--with-layout", "--json"])
    assert rc_status == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert "layout_ready" in status_payload
    assert status_payload["layout_ready"] is False

    seen_opts: list[OCROptions] = []
    fake_engine = _make_fake_engine(["LAYOUT OK"])

    def _capture_engine(opts: OCROptions, **kwargs: Any) -> ocria.OcriaNanoOnnxEngine:
        del kwargs
        seen_opts.append(opts)
        return fake_engine

    monkeypatch.setattr(ocr_service, "get_cached_ocria_engine", _capture_engine)
    img_path = tmp_path / "page.png"
    cv2.imwrite(str(img_path), np.full((120, 240, 3), 255, dtype=np.uint8))
    ndjson_out = tmp_path / "page_annotations.ndjson"
    rc_run = ocr_cli.main(
        [
            "run",
            str(img_path),
            "--layout",
            "--output",
            str(ndjson_out),
            "--format",
            "ndjson",
            "--json",
        ]
    )
    assert rc_run == 0
    assert seen_opts and seen_opts[0].enable_layout is True
    assert ndjson_out.is_file()


def test_pdf_parsing_fallback_logs_unexpected_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakePix:
        height = 10
        width = 10
        n = 3
        samples = bytes([255] * (10 * 10 * 3))

    class _FakePage:
        def get_pixmap(self, *, dpi: int, alpha: bool) -> _FakePix:
            del dpi, alpha
            return _FakePix()

    warnings: list[str] = []
    debugs: list[str] = []
    monkeypatch.setattr(
        pdf_parsing.logger,
        "warning",
        lambda msg, *a: warnings.append(msg % a if a else str(msg)),
    )
    monkeypatch.setattr(
        pdf_parsing.logger,
        "debug",
        lambda msg, *a: debugs.append(msg % a if a else str(msg)),
    )

    def _boom(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise RuntimeError("corrupted onnx graph")

    monkeypatch.setattr(ocria, "get_cached_ocria_engine", _boom)
    res = pdf_parsing._try_ocria_fallback_on_fitz_page(_FakePage(), dpi=150)
    assert res == ""
    assert any("corrupted onnx graph" in m for m in warnings)

    # Missing optional dependency logs debug (not warning)
    warnings.clear()
    debugs.clear()

    def _missing_dep(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise ImportError("onnxruntime missing")

    monkeypatch.setattr(ocria, "get_cached_ocria_engine", _missing_dep)
    res2 = pdf_parsing._try_ocria_fallback_on_fitz_page(_FakePage(), dpi=150)
    assert res2 == ""
    assert warnings == []
    assert any("onnxruntime missing" in m for m in debugs)


def test_ocr_studio_dialog_stale_frame_guard_and_close_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtWidgets

    from annolid.gui.widgets.ocr_studio_dialog import OcrStudioDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    monkeypatch.setenv("ANNOLID_OCRIA_MODEL_DIR", str(tmp_path / "models"))
    current_token = {"val": ("session.mp4", "session.mp4", 10)}
    applied: list[int] = []
    warnings: list[str] = []

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text: warnings.append(f"{title}: {text}"),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda _parent, title, text: warnings.append(f"CRITICAL:{title}: {text}"),
    )

    dlg = OcrStudioDialog(
        frame_token_getter=lambda: current_token["val"],
        apply_shapes_callback=lambda shapes, _replace: (
            applied.append(len(shapes)) or len(shapes)
        ),
    )
    dlg.studio._last_frame_result = OCRPageResult(
        source_type="video_frame",
        source_path=None,
        frame_index=10,
        width=200,
        height=100,
        lines=(OCRLine(text="FRAME 10", bbox=(5, 5, 90, 30), confidence=0.95),),
        text="FRAME 10",
        markdown="FRAME 10",
        backend="ocria-nano-onnx",
    )
    dlg.studio._last_frame_token = ("session.mp4", "session.mp4", 10)
    dlg.studio._last_frame_from_canvas = True

    # Simulate user switching to frame 25 before clicking Add OCR Boxes
    current_token["val"] = ("session.mp4", "session.mp4", 25)
    dlg.studio._on_add_shapes_to_canvas()
    assert applied == []
    assert any("Canvas Frame Changed" in w for w in warnings)

    # Switch back to frame 10 -> applies cleanly
    current_token["val"] = ("session.mp4", "session.mp4", 10)
    dlg.studio._on_add_shapes_to_canvas()
    assert applied == [1]

    # Closing dialog sets _closing guard and ignores late worker callbacks safely
    warnings.clear()
    dlg.studio.shutdown_workers()
    assert dlg.studio._closing is True
    dlg.studio._on_job_progress(1, 2, "late progress")
    dlg.studio._on_job_failed("late error should not popup")
    dlg.studio._on_job_cancelled()
    assert warnings == []
    dlg.close()


# ---------------------------------------------------------------------------
# 7. AI dropdown + Cutie-style video Pred workflow & canvas OCR rendering
# ---------------------------------------------------------------------------


def test_ai_dropdown_registers_ocria_nano_and_identity_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.model_manager import AIModelManager, RECOMMENDED_AI_MODEL_NAMES
    from annolid.gui.models_registry import (
        MODEL_REGISTRY,
        get_model_description,
        validate_model_registry_entries,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    monkeypatch.setenv("ANNOLID_OCRIA_MODEL_DIR", str(tmp_path / "models"))

    valid, errors, _warnings = validate_model_registry_entries(MODEL_REGISTRY)
    assert valid, errors
    ocr_entries = [m for m in MODEL_REGISTRY if m.identifier == "ocria_nano_ocr"]
    assert len(ocr_entries) == 1
    assert ocr_entries[0].display_name == "OCRia-nano-1 (ONNX OCR)"
    assert "OCRia-nano-1 (ONNX OCR)" in RECOMMENDED_AI_MODEL_NAMES
    assert "OCRia-nano-1" in get_model_description(ocr_entries[0])

    settings = QtCore.QSettings(
        str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat
    )
    parent = QtWidgets.QWidget()
    combo = QtWidgets.QComboBox(parent)
    mgr = AIModelManager(
        parent=parent,
        combo=combo,
        settings=settings,
        base_config={"ai": {"default": "Cutie"}},
        canvas_getter=lambda: None,
    )
    mgr.initialize()
    idx = combo.findText("OCRia-nano-1 (ONNX OCR)")
    assert idx >= 0
    model_obj = combo.model()
    item = model_obj.item(idx) if hasattr(model_obj, "item") else None
    assert item is None or item.isEnabled()

    assert ModelIdentityMixin._is_ocr_model("ocria_nano_ocr", "OCRIA_NANO_ONNX")
    assert not ModelIdentityMixin._is_yolo_model("ocria_nano_ocr", "OCRIA_NANO_ONNX")
    assert not ModelIdentityMixin._is_yolo_model("ocria_nano_1", "det.onnx")


def test_ocria_video_processor_saves_cutie_store_preserves_manual_shapes_and_supports_stop(
    tmp_path: Path,
) -> None:
    from annolid.utils.annotation_store import AnnotationStore

    video_path = tmp_path / "demo.mp4"
    _create_sample_video(video_path, num_frames=6, fps=10.0)
    results_dir = tmp_path / "demo"
    results_dir.mkdir()

    # Pre-seed frame 0 with a manual Cutie shape and manual caption
    store = AnnotationStore.for_frame_path(results_dir / "demo_000000000.json")
    store.put_frame(
        0,
        {
            "version": "5.0.1",
            "flags": {},
            "caption": "Manual trial note",
            "shapes": [
                {
                    "label": "mouse_1",
                    "points": [[10.0, 10.0], [40.0, 10.0], [40.0, 40.0]],
                    "shape_type": "polygon",
                    "flags": {},
                }
            ],
            "imagePath": "demo_000000000.png",
            "imageWidth": 320,
            "imageHeight": 180,
        },
    )

    progress_updates: list[int] = []

    class _FakeWorker:
        def __init__(self, stop_after: int | None = None) -> None:
            self._stop_after = stop_after
            self._calls = 0

        def is_stopped(self) -> bool:
            if self._stop_after is None:
                return False
            self._calls += 1
            return self._calls > self._stop_after

        def report_progress(self, pct: int) -> None:
            progress_updates.append(int(pct))

    fake_engine = _make_fake_engine(["TRIAL 00", "TRIAL 02", "TRIAL 04"])
    proc = ocr_service.OcriaVideoProcessor(
        video_path=video_path,
        results_folder=results_dir,
        engine=fake_engine,
        persist_json=False,
    )
    worker = _FakeWorker()
    proc.set_pred_worker(worker)
    msg = proc.process_video_frames(start_frame=0, end_frame=-1, step=2)

    assert "OCR completed" in msg
    assert proc.last_frames_processed == 3
    assert proc.last_total_lines == 3
    assert progress_updates and progress_updates[-1] == 100

    # Cutie-compatible AnnotationStore has frames 0, 2, 4 and preserves mouse_1 + manual caption
    reloaded = AnnotationStore.for_frame_path(results_dir / "demo_000000000.json")
    rec0 = reloaded.get_frame(0)
    rec2 = reloaded.get_frame(2)
    rec4 = reloaded.get_frame(4)
    assert rec0 is not None and rec2 is not None and rec4 is not None
    labels0 = [s["label"] for s in rec0["shapes"]]
    assert "mouse_1" in labels0 and "ocr_text" in labels0
    assert rec0["caption"] == "Manual trial note"
    assert rec2["caption"] == "TRIAL 02"
    assert (results_dir / "demo_ocr.csv").is_file()
    assert (results_dir / "demo_ocr.srt").is_file()
    assert (results_dir / "demo_ocr.json").is_file()
    assert (results_dir / "demo_ocr.md").is_file()

    # Cooperative stop aborts early and returns "Stopped"
    stop_worker = _FakeWorker(stop_after=1)
    proc2 = ocr_service.OcriaVideoProcessor(
        video_path=video_path,
        results_folder=results_dir,
        engine=_make_fake_engine(["STOPPED 00", "STOPPED 02"]),
    )
    proc2.set_pred_worker(stop_worker)
    stop_msg = proc2.process_video_frames(start_frame=0, end_frame=-1, step=2)
    assert stop_msg == "Stopped"
    assert proc2.last_frames_processed == 1


def test_shape_ocr_badge_and_predict_mixin_video_ocr_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.model_identity_mixin import ModelIdentityMixin
    from annolid.gui.mixins.prediction_execution_mixin import PredictionExecutionMixin
    from annolid.gui.models_registry import ModelConfig
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.step_size_widget import StepSizeWidget
    from annolid.utils.annotation_store import AnnotationStore

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Shape displays recognized OCR text badge even for compact timestamp boxes
    ocr_shp = Shape(
        label="ocr_text",
        shape_type="polygon",
        flags={"ocr": True},
        description="00:01:23 TRIAL 4",
    )
    ocr_shp.points = [
        QtCore.QPointF(10, 10),
        QtCore.QPointF(90, 10),
        QtCore.QPointF(90, 30),
        QtCore.QPointF(10, 30),
    ]
    assert ocr_shp._format_canvas_label_text() == "00:01:23 TRIAL 4"
    assert ocr_shp.should_draw_label(1920, 1080) is True

    # 2. End-to-end PredictionExecutionMixin harness for OCRia-nano-1 Pred button
    video_path = tmp_path / "cage.mp4"
    _create_sample_video(video_path, num_frames=5, fps=10.0)
    results_dir = tmp_path / "cage"
    results_dir.mkdir()

    fake_engine = _make_fake_engine(["CAGE 01", "CAGE 02", "CAGE 03"])
    monkeypatch.setattr(
        ocr_service, "get_cached_ocria_engine", lambda *a, **kw: fake_engine
    )
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", lambda *a, **kw: None)

    class _DummyCanvas:
        def __init__(self) -> None:
            self.shapes: list[Any] = []

    class _DummyHost(
        QtWidgets.QMainWindow, ModelIdentityMixin, PredictionExecutionMixin
    ):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _DummyCanvas()
            self.stepSizeWidget = StepSizeWidget(value=2)
            self.step_size = 2
            self.video_file = str(video_path)
            self.video_results_folder = results_dir
            self.video_loader = object()
            self.num_frames = 5
            self.frame_number = 0
            self.dirty = False
            self.pred_worker = None
            self.stop_prediction_flag = False
            self.seg_pred_thread = None
            self.tracker_runtime_config = None
            self.caches_cleared = 0
            self.reloaded_frames: list[int] = []
            self.tracking_csv_called = 0
            self.finalized_msgs: list[str] = []

        def _get_current_model_config(self) -> ModelConfig:
            return ModelConfig(
                "OCRia-nano-1 (ONNX OCR)", "ocria_nano_ocr", "OCRIA_NANO_ONNX"
            )

        def _current_text_prompt(self) -> str:
            return ""

        def _ensure_ocr_runtime_for_prediction(self) -> bool:
            return True

        def _scan_prediction_folder(self, _folder: str) -> None:
            pass

        def _setup_prediction_folder_watcher(
            self, _folder: str, start_frame: int | None = None
        ) -> None:
            del start_frame

        def _update_progress_bar(self, _progress: int) -> None:
            pass

        def _cleanup_prediction_worker(self) -> None:
            self.pred_worker = None
            self.seg_pred_thread = None

        def _finalize_prediction_progress(self, msg: str = "") -> None:
            self.finalized_msgs.append(msg)

        def _clear_frame_annotation_caches(self) -> None:
            self.caches_cleared += 1

        def _show_frame_on_canvas(self, frame_idx: int) -> None:
            self.reloaded_frames.append(int(frame_idx))

        def convert_json_to_tracked_csv(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            self.tracking_csv_called += 1

    host = _DummyHost()
    # Verify ROI extraction from ocr_roi shape and prompt fallback
    assert host._extract_ocr_roi_from_canvas("10,20,200,80") == (10, 20, 200, 80)
    assert host._extract_ocr_roi_from_canvas("mouse") is None
    roi_shp = Shape(label="ocr_roi", shape_type="rectangle")
    roi_shp.points = [QtCore.QPointF(5, 6), QtCore.QPointF(120, 50)]
    host.canvas.shapes.append(roi_shp)
    assert host._extract_ocr_roi_from_canvas("") == (5, 6, 120, 50)
    host.canvas.shapes.clear()

    # Click Pred with zero labeled shapes on canvas -> runs video OCR and reloads canvas
    import time

    host.predict_from_next_frame()
    thread = host.seg_pred_thread
    assert thread is not None
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        app.processEvents()
        try:
            running = thread.isRunning()
        except RuntimeError:
            running = False
        if host.reloaded_frames and not running:
            break
        time.sleep(0.02)
    try:
        assert thread.wait(2000)
    except RuntimeError:
        pass
    app.processEvents()

    assert host.caches_cleared >= 1
    assert host.reloaded_frames == [0]
    assert host.tracking_csv_called == 0  # does not clobber Cutie tracking CSV
    assert host.stepSizeWidget.predict_button.text() == "Pred"

    store = AnnotationStore.for_frame_path(results_dir / "cage_000000000.json")
    rec0 = store.get_frame(0)
    rec2 = store.get_frame(2)
    rec4 = store.get_frame(4)
    assert rec0 is not None and rec2 is not None and rec4 is not None
    assert rec0["shapes"][0]["description"] == "CAGE 01"
    assert (results_dir / "cage_ocr.csv").is_file()
    assert (results_dir / "cage_ocr.srt").is_file()
    host.close()
