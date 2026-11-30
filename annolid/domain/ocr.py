"""Framework-agnostic domain contracts and formatters for OCRia-nano-1 OCR."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from statistics import median
from typing import Any, Literal, Mapping, Sequence

OCRIA_NANO_MODEL_ID = "llamaindex/OCRia-nano-1"
OCRIA_NANO_REVISION = "v1.0.0"
OCRIA_SCRIPT_GROUPS: tuple[str, ...] = ("latin", "cjk", "rtl", "world")
OCRIA_LAYOUT_CLASSES: tuple[str, ...] = (
    "Text",
    "Heading",
    "Title",
    "PageHeader",
    "PageFooter",
    "List",
    "Table",
    "Caption",
    "Footnote",
    "Formula",
    "Code",
    "FigureText",
    "KeyValue",
)

OCRBackendName = Literal["auto", "onnx", "liteparse"]
OCRLabelMode = Literal["fixed", "text", "prefix"]
OCRShapeType = Literal["polygon", "rectangle"]
OCRPdfMode = Literal["auto", "ocr_only", "hybrid"]

_WHITESPACE_RE = re.compile(r"\s+")


def parse_roi(
    roi: str | Sequence[int | float] | None,
) -> tuple[int, int, int, int] | None:
    """Parse an ROI specification ``(x1, y1, x2, y2)`` or ``"x1,y1,x2,y2"``.

    Returns normalized integer coordinates ``(x1, y1, x2, y2)`` with ``x2 > x1``
    and ``y2 > y1``, or ``None`` if ``roi`` is empty.
    """
    if roi is None:
        return None
    if isinstance(roi, str):
        raw = roi.strip()
        if not raw:
            return None
        parts = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        parts = list(roi)
    if len(parts) != 4:
        raise ValueError(
            f"ROI must contain exactly 4 coordinates (x1,y1,x2,y2), got {roi!r}."
        )
    try:
        vals = [int(round(float(item))) for item in parts]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid ROI coordinate values: {roi!r}.") from exc
    x1, y1, x2, y2 = vals
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Invalid ROI bounds {(x1, y1, x2, y2)}: require 0 <= x1 < x2 and 0 <= y1 < y2."
        )
    return (x1, y1, x2, y2)


@dataclass(frozen=True)
class OCROptions:
    """Configuration for OCRia-nano-1 OCR runs across images, videos, and PDFs."""

    model_dir: str | Path | None = None
    backend: OCRBackendName = "auto"
    scripts: tuple[str, ...] = OCRIA_SCRIPT_GROUPS
    det_long_side: int = 1600
    det_thresh: float | None = None
    det_merge: float | None = None
    adaptive_small_print: bool = True
    split_gutters: bool = True
    auto_orient: bool = True
    script_rescue: bool = True
    filter_junk: bool = True
    detect_faint: bool = True
    enable_tiling: bool = False
    enable_layout: bool = False
    min_confidence: float = 0.0
    threads: int = 0
    roi: tuple[int, int, int, int] | None = None
    auto_download: bool = True
    verify_checksums: bool = True

    def normalized_scripts(self) -> tuple[str, ...]:
        """Return validated script names, always guaranteeing ``latin`` is present."""
        valid = set(OCRIA_SCRIPT_GROUPS)
        chosen: list[str] = []
        for raw in self.scripts or OCRIA_SCRIPT_GROUPS:
            key = str(raw or "").strip().lower()
            if key in valid and key not in chosen:
                chosen.append(key)
        if "latin" not in chosen:
            chosen.insert(0, "latin")
        return tuple(chosen)


@dataclass(frozen=True)
class OCRWord:
    """Single word detected inside an OCR line with pixel bounding box."""

    text: str
    bbox: tuple[float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "bbox": [round(float(v), 2) for v in self.bbox],
        }


@dataclass(frozen=True)
class OCRLine:
    """Single recognized text line with bounding box, optional quad, and words."""

    text: str
    bbox: tuple[float, float, float, float]
    confidence: float
    polygon: tuple[tuple[float, float], ...] | None = None
    words: tuple[OCRWord, ...] = ()
    script: str = "latin"
    faint: bool = False
    layout_class: str | None = None

    @property
    def width(self) -> float:
        return max(0.0, float(self.bbox[2]) - float(self.bbox[0]))

    @property
    def height(self) -> float:
        return max(0.0, float(self.bbox[3]) - float(self.bbox[1]))

    def shifted(self, dx: float, dy: float) -> OCRLine:
        """Return a copy with bbox, polygon, and word boxes shifted by ``(dx, dy)``."""
        x1, y1, x2, y2 = self.bbox
        shifted_poly = (
            tuple((float(px) + dx, float(py) + dy) for px, py in self.polygon)
            if self.polygon is not None
            else None
        )
        shifted_words = tuple(
            OCRWord(
                text=word.text,
                bbox=(
                    float(word.bbox[0]) + dx,
                    float(word.bbox[1]) + dy,
                    float(word.bbox[2]) + dx,
                    float(word.bbox[3]) + dy,
                ),
            )
            for word in self.words
        )
        return OCRLine(
            text=self.text,
            bbox=(float(x1) + dx, float(y1) + dy, float(x2) + dx, float(y2) + dy),
            confidence=self.confidence,
            polygon=shifted_poly,
            words=shifted_words,
            script=self.script,
            faint=self.faint,
            layout_class=self.layout_class,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "text": self.text,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "confidence": round(float(self.confidence), 4),
            "script": self.script,
            "faint": bool(self.faint),
        }
        if self.layout_class:
            payload["layout_class"] = self.layout_class
        if self.polygon is not None:
            payload["polygon"] = [
                [round(float(px), 2), round(float(py), 2)] for px, py in self.polygon
            ]
        if self.words:
            payload["words"] = [w.to_dict() for w in self.words]
        return payload


@dataclass(frozen=True)
class OCRTableCell:
    """Single table cell decoded by OCRia-nano-1 LayoutNet (``tablenet.onnx``)."""

    row: int
    col: int
    rowspan: int = 1
    colspan: int = 1
    text: str = ""
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    is_header: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": int(self.row),
            "col": int(self.col),
            "rowspan": int(self.rowspan),
            "colspan": int(self.colspan),
            "text": self.text,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "is_header": bool(self.is_header),
        }


@dataclass(frozen=True)
class OCRTable:
    """Structured table decoded by LayoutNet with row/column spans and headers."""

    n_rows: int
    n_cols: int
    cells: tuple[OCRTableCell, ...]
    header_rows: tuple[int, ...] = ()
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @property
    def has_spans(self) -> bool:
        return any(c.rowspan > 1 or c.colspan > 1 for c in self.cells)

    def to_markdown(self) -> str:
        """Render as a GitHub-Flavored Markdown table (or HTML if spanning cells exist)."""
        if self.n_rows <= 0 or self.n_cols <= 0 or not self.cells:
            return ""
        if self.has_spans:
            return self.to_html()
        grid = [["" for _ in range(self.n_cols)] for _ in range(self.n_rows)]
        for cell in self.cells:
            if 0 <= cell.row < self.n_rows and 0 <= cell.col < self.n_cols:
                grid[cell.row][cell.col] = _escape_md_cell(cell.text)
        header_idx = self.header_rows[0] if self.header_rows else 0
        header = grid[header_idx]
        lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in range(self.n_cols)) + " |",
        ]
        for r_idx, row in enumerate(grid):
            if r_idx == header_idx:
                continue
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def to_html(self) -> str:
        """Render as clean semantic HTML ``<table>`` preserving rowspan/colspan and empty cells."""
        if self.n_rows <= 0 or self.n_cols <= 0 or not self.cells:
            return ""
        from html import escape

        cell_at: dict[tuple[int, int], OCRTableCell] = {}
        covered = [[False] * self.n_cols for _ in range(self.n_rows)]
        for cell in self.cells:
            if not (0 <= cell.row < self.n_rows and 0 <= cell.col < self.n_cols):
                continue
            cell_at[(cell.row, cell.col)] = cell
            r_end = min(self.n_rows, cell.row + max(1, int(cell.rowspan)))
            c_end = min(self.n_cols, cell.col + max(1, int(cell.colspan)))
            for rr in range(cell.row, r_end):
                for cc in range(cell.col, c_end):
                    if rr != cell.row or cc != cell.col:
                        covered[rr][cc] = True

        head_set = set(self.header_rows)
        parts: list[str] = ["<table>"]
        if head_set:
            parts.append("<thead>")
            for r in sorted(head_set):
                if 0 <= r < self.n_rows:
                    parts.append(
                        self._render_html_row(
                            r, self.n_cols, cell_at, covered, "th", escape
                        )
                    )
            parts.append("</thead>")
        body_rows = [r for r in range(self.n_rows) if r not in head_set]
        if body_rows:
            parts.append("<tbody>")
            for r in body_rows:
                parts.append(
                    self._render_html_row(
                        r, self.n_cols, cell_at, covered, "td", escape
                    )
                )
            parts.append("</tbody>")
        parts.append("</table>")
        return "\n".join(parts)

    @staticmethod
    def _render_html_row(
        row_idx: int,
        n_cols: int,
        cell_at: Mapping[tuple[int, int], OCRTableCell],
        covered: Sequence[Sequence[bool]],
        tag: str,
        escape_fn: Any,
    ) -> str:
        out = ["  <tr>"]
        for col_idx in range(n_cols):
            cell = cell_at.get((row_idx, col_idx))
            if cell is not None:
                attrs = ""
                if cell.rowspan > 1:
                    attrs += f' rowspan="{int(cell.rowspan)}"'
                if cell.colspan > 1:
                    attrs += f' colspan="{int(cell.colspan)}"'
                out.append(f"<{tag}{attrs}>{escape_fn(cell.text)}</{tag}>")
            elif not covered[row_idx][col_idx]:
                out.append(f"<{tag}></{tag}>")
        out.append("</tr>")
        return "".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": int(self.n_rows),
            "n_cols": int(self.n_cols),
            "header_rows": [int(r) for r in self.header_rows],
            "bbox": [round(float(v), 2) for v in self.bbox],
            "has_spans": self.has_spans,
            "cells": [c.to_dict() for c in self.cells],
            "markdown": self.to_markdown(),
            "html": self.to_html(),
        }


@dataclass(frozen=True)
class OCRLayoutBlock:
    """Semantic layout block emitted by LayoutNet (Heading, List, Table, etc.)."""

    layout_class: str
    bbox: tuple[float, float, float, float]
    text: str
    line_indices: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_class": self.layout_class,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "text": self.text,
            "line_indices": [int(i) for i in self.line_indices],
        }


@dataclass(frozen=True)
class OCRPageResult:
    """OCR result for one image, video frame, or PDF page."""

    source_type: Literal["image", "video_frame", "pdf_page"]
    source_path: str | None
    width: int
    height: int
    lines: tuple[OCRLine, ...]
    text: str
    markdown: str
    backend: str
    model_id: str = OCRIA_NANO_MODEL_ID
    page_index: int | None = None  # 1-based page number for PDFs/batches
    frame_index: int | None = None  # 0-based frame index for videos
    timestamp_s: float | None = None
    duration_ms: float = 0.0
    used_ocr: bool = True
    tables: tuple[OCRTable, ...] = ()
    layout_blocks: tuple[OCRLayoutBlock, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def mean_confidence(self) -> float:
        if not self.lines:
            return 0.0
        total_w = 0.0
        weighted = 0.0
        for line in self.lines:
            w = float(max(1, len(line.text.strip())))
            weighted += float(line.confidence) * w
            total_w += w
        return weighted / total_w if total_w > 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_type": self.source_type,
            "source_path": self.source_path,
            "page_index": self.page_index,
            "frame_index": self.frame_index,
            "timestamp_s": (
                round(float(self.timestamp_s), 4)
                if self.timestamp_s is not None
                else None
            ),
            "width": int(self.width),
            "height": int(self.height),
            "line_count": len(self.lines),
            "mean_confidence": round(self.mean_confidence, 4),
            "used_ocr": bool(self.used_ocr),
            "backend": self.backend,
            "model_id": self.model_id,
            "duration_ms": round(float(self.duration_ms), 2),
            "text": self.text,
            "markdown": self.markdown,
            "lines": [line.to_dict() for line in self.lines],
            "metadata": dict(self.metadata),
        }
        if self.tables:
            payload["tables"] = [tbl.to_dict() for tbl in self.tables]
        if self.layout_blocks:
            payload["layout_blocks"] = [blk.to_dict() for blk in self.layout_blocks]
        return payload


@dataclass(frozen=True)
class OCRTimelineEvent:
    """Deduplicated span of consecutive video frames sharing the same OCR text."""

    start_frame: int
    end_frame: int
    start_s: float
    end_s: float
    text: str
    frame_count: int
    mean_confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "start_s": round(float(self.start_s), 4),
            "end_s": round(float(self.end_s), 4),
            "text": self.text,
            "frame_count": int(self.frame_count),
            "mean_confidence": round(float(self.mean_confidence), 4),
        }


@dataclass(frozen=True)
class OCRDocumentResult:
    """Aggregated OCR result for an image, image folder, PDF, or video."""

    source_type: Literal["image", "image_dir", "pdf", "video"]
    source_path: str | None
    pages: tuple[OCRPageResult, ...]
    text: str
    markdown: str
    backend: str
    model_id: str = OCRIA_NANO_MODEL_ID
    timeline_events: tuple[OCRTimelineEvent, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_lines(self) -> int:
        return sum(len(page.lines) for page in self.pages)

    @property
    def mean_confidence(self) -> float:
        all_lines = [line for page in self.pages for line in page.lines]
        if not all_lines:
            return 0.0
        total_w = 0.0
        weighted = 0.0
        for line in all_lines:
            w = float(max(1, len(line.text.strip())))
            weighted += float(line.confidence) * w
            total_w += w
        return weighted / total_w if total_w > 0.0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source_type": self.source_type,
            "source_path": self.source_path,
            "backend": self.backend,
            "model_id": self.model_id,
            "page_count": len(self.pages),
            "total_lines": self.total_lines,
            "mean_confidence": round(self.mean_confidence, 4),
            "text": self.text,
            "markdown": self.markdown,
            "pages": [page.to_dict() for page in self.pages],
            "metadata": dict(self.metadata),
        }
        if self.timeline_events:
            payload["timeline_events"] = [ev.to_dict() for ev in self.timeline_events]
        return payload


# ---------------------------------------------------------------------------
# Reading-order text & Markdown layout formatting
# ---------------------------------------------------------------------------


def _row_band_group(lines: Sequence[OCRLine]) -> list[list[OCRLine]]:
    """Group OCR lines into visual horizontal rows sorted top-to-bottom."""
    if not lines:
        return []
    ordered = sorted(
        lines,
        key=lambda item: (
            (float(item.bbox[1]) + float(item.bbox[3])) * 0.5,
            float(item.bbox[0]),
        ),
    )
    rows: list[list[OCRLine]] = []
    row_bounds: list[tuple[float, float]] = []
    for line in ordered:
        y0, y1 = float(line.bbox[1]), float(line.bbox[3])
        h = max(1.0, y1 - y0)
        placed = False
        for idx, (ry0, ry1) in enumerate(row_bounds):
            overlap = min(y1, ry1) - max(y0, ry0)
            min_h = min(h, max(1.0, ry1 - ry0))
            if overlap >= 0.45 * min_h:
                rows[idx].append(line)
                row_bounds[idx] = (min(ry0, y0), max(ry1, y1))
                placed = True
                break
        if not placed:
            rows.append([line])
            row_bounds.append((y0, y1))
    for row in rows:
        row.sort(key=lambda item: float(item.bbox[0]))
    rows.sort(key=lambda r: min(float(item.bbox[1]) for item in r))
    return rows


def _row_has_distinct_columns(row: Sequence[OCRLine], median_h: float) -> bool:
    if len(row) < 2:
        return False
    gap_thresh = max(14.0, 1.35 * median_h)
    for left, right in zip(row, row[1:]):
        if float(right.bbox[0]) - float(left.bbox[2]) < gap_thresh:
            return False
    return True


def _escape_md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_lines_as_text(lines: Sequence[OCRLine]) -> str:
    """Format recognized OCR lines into reading-order plain text."""
    clean = [line for line in lines if line.text.strip()]
    if not clean:
        return ""
    rows = _row_band_group(clean)
    heights = [max(1.0, line.height) for line in clean]
    med_h = float(median(heights)) if heights else 16.0

    out_lines: list[str] = []
    prev_bottom: float | None = None
    for row in rows:
        row_top = min(float(item.bbox[1]) for item in row)
        row_bottom = max(float(item.bbox[3]) for item in row)
        if prev_bottom is not None and (row_top - prev_bottom) > 1.65 * med_h:
            out_lines.append("")
        parts: list[str] = []
        for idx, item in enumerate(row):
            if idx > 0:
                gap = float(item.bbox[0]) - float(row[idx - 1].bbox[2])
                parts.append("    " if gap >= max(16.0, 1.5 * med_h) else " ")
            parts.append(item.text.strip())
        out_lines.append("".join(parts).strip())
        prev_bottom = row_bottom
    return "\n".join(out_lines).strip()


def format_lines_as_markdown(lines: Sequence[OCRLine]) -> str:
    """Format recognized OCR lines into clean structured Markdown.

    Detects aligned multi-column blocks as Markdown tables, tall standalone
    titles as headings when body text is present, and preserves paragraph gaps.
    """
    clean = [line for line in lines if line.text.strip()]
    if not clean:
        return ""
    rows = _row_band_group(clean)
    heights = [max(1.0, line.height) for line in clean]
    med_h = float(median(heights)) if heights else 16.0
    has_body_scale = len(clean) >= 4

    blocks: list[str] = []
    idx = 0
    n_rows = len(rows)
    prev_bottom: float | None = None

    while idx < n_rows:
        row = rows[idx]
        # Detect contiguous aligned multi-column table block (>= 2 rows, same col count >= 2)
        if _row_has_distinct_columns(row, med_h):
            col_count = len(row)
            table_rows: list[list[OCRLine]] = [row]
            scan = idx + 1
            while scan < n_rows:
                nxt = rows[scan]
                if len(nxt) == col_count and _row_has_distinct_columns(nxt, med_h):
                    prev_bot = max(float(item.bbox[3]) for item in table_rows[-1])
                    nxt_top = min(float(item.bbox[1]) for item in nxt)
                    if (nxt_top - prev_bot) <= 3.0 * med_h:
                        table_rows.append(nxt)
                        scan += 1
                        continue
                break
            if len(table_rows) >= 2:
                header = [_escape_md_cell(c.text) for c in table_rows[0]]
                sep = ["---"] * col_count
                md_lines = [
                    "| " + " | ".join(header) + " |",
                    "| " + " | ".join(sep) + " |",
                ]
                for trow in table_rows[1:]:
                    md_lines.append(
                        "| " + " | ".join(_escape_md_cell(c.text) for c in trow) + " |"
                    )
                if blocks and blocks[-1] != "":
                    blocks.append("")
                blocks.append("\n".join(md_lines))
                blocks.append("")
                prev_bottom = max(float(item.bbox[3]) for item in table_rows[-1])
                idx = scan
                continue

        row_top = min(float(item.bbox[1]) for item in row)
        row_bottom = max(float(item.bbox[3]) for item in row)
        row_h = max(item.height for item in row)
        joined = " ".join(item.text.strip() for item in row if item.text.strip())
        if prev_bottom is not None and (row_top - prev_bottom) > 1.65 * med_h:
            if blocks and blocks[-1] != "":
                blocks.append("")
        if (
            has_body_scale
            and len(row) == 1
            and row_h >= 1.65 * med_h
            and len(joined) <= 120
            and not joined.endswith(".")
        ):
            if blocks and blocks[-1] != "":
                blocks.append("")
            blocks.append(f"## {joined}")
            blocks.append("")
        else:
            blocks.append(joined)
        prev_bottom = row_bottom
        idx += 1

    # Collapse duplicate blank lines.
    collapsed: list[str] = []
    for line in blocks:
        if line == "" and (not collapsed or collapsed[-1] == ""):
            continue
        collapsed.append(line)
    return "\n".join(collapsed).strip()


def format_layout_as_markdown(
    lines: Sequence[OCRLine],
    tables: Sequence[OCRTable],
    blocks: Sequence[OCRLayoutBlock],
) -> str:
    """Render LayoutNet semantic blocks and decoded tables into structured Markdown."""
    if not blocks and not tables:
        return format_lines_as_markdown(lines)

    # Interleave non-table layout blocks and decoded tables in top-to-bottom reading order.
    items: list[tuple[float, float, str]] = []
    for tbl in tables:
        rendered = tbl.to_markdown()
        if rendered:
            items.append((float(tbl.bbox[1]), float(tbl.bbox[0]), rendered))

    def _block_covered_by_tables(blk: OCRLayoutBlock) -> bool:
        bx0, by0, bx1, by1 = blk.bbox
        b_area = max(1e-6, (bx1 - bx0) * (by1 - by0))
        for tbl in tables:
            tx0, ty0, tx1, ty1 = tbl.bbox
            inter_w = max(0.0, min(bx1, tx1) - max(bx0, tx0))
            inter_h = max(0.0, min(by1, ty1) - max(by0, ty0))
            if (inter_w * inter_h) / b_area >= 0.5:
                return True
        return False

    for blk in blocks:
        if tables and (blk.layout_class == "Table" or _block_covered_by_tables(blk)):
            # Already rendered inside a structured OCRTable above.
            continue
        text = blk.text.strip()
        if not text:
            continue
        cls = blk.layout_class
        if cls == "Title":
            rendered = f"# {text}"
        elif cls == "Heading":
            rendered = f"## {text}"
        elif cls == "List":
            list_lines = [
                (
                    ln
                    if ln.lstrip().startswith(("-", "*", "•"))
                    or re.match(r"^\d+[.)]\s", ln.lstrip())
                    else f"- {ln}"
                )
                for ln in text.splitlines()
                if ln.strip()
            ]
            rendered = "\n".join(list_lines)
        elif cls == "Code":
            rendered = f"```\n{text}\n```"
        elif cls == "Formula":
            rendered = f"$$\n{text}\n$$"
        elif cls in {"Caption", "Footnote"}:
            rendered = f"*{text}*"
        elif cls in {"PageHeader", "PageFooter"}:
            rendered = f"<!-- {cls}: {text} -->"
        else:
            rendered = text
        items.append((float(blk.bbox[1]), float(blk.bbox[0]), rendered))

    items.sort(key=lambda it: (it[0], it[1]))
    return "\n\n".join(it[2] for it in items if it[2]).strip()


# ---------------------------------------------------------------------------
# Video timeline deduplication & SRT export
# ---------------------------------------------------------------------------


def _normalize_dedup_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", str(text or "").strip())


def build_video_timeline_events(
    pages: Sequence[OCRPageResult],
    *,
    fps: float | None = None,
    step_frames: int = 1,
) -> tuple[OCRTimelineEvent, ...]:
    """Group consecutive video-frame OCR results with identical text into timeline spans."""
    events: list[OCRTimelineEvent] = []
    default_step_s = (
        float(max(1, int(step_frames))) / float(fps)
        if fps is not None and float(fps) > 0.0
        else 1.0
    )

    cur_norm = ""
    cur_text = ""
    cur_start_frame = 0
    cur_end_frame = 0
    cur_start_s = 0.0
    cur_end_s = 0.0
    cur_count = 0
    cur_conf_sum = 0.0

    def _flush() -> None:
        if not cur_text:
            return
        end_s = cur_end_s
        if end_s <= cur_start_s:
            end_s = cur_start_s + default_step_s
        events.append(
            OCRTimelineEvent(
                start_frame=cur_start_frame,
                end_frame=cur_end_frame,
                start_s=cur_start_s,
                end_s=end_s,
                text=cur_text,
                frame_count=cur_count,
                mean_confidence=cur_conf_sum / max(1, cur_count),
            )
        )

    for idx, page in enumerate(pages):
        norm = _normalize_dedup_text(page.text)
        frame_idx = int(page.frame_index) if page.frame_index is not None else idx
        ts = (
            float(page.timestamp_s)
            if page.timestamp_s is not None
            else (
                float(frame_idx) / float(fps)
                if fps is not None and float(fps) > 0.0
                else float(idx)
            )
        )
        if not norm:
            _flush()
            cur_norm = ""
            cur_text = ""
            continue
        if norm == cur_norm and cur_text:
            cur_end_frame = frame_idx
            cur_end_s = ts + default_step_s
            cur_count += 1
            cur_conf_sum += float(page.mean_confidence)
        else:
            _flush()
            cur_norm = norm
            cur_text = page.text.strip()
            cur_start_frame = frame_idx
            cur_end_frame = frame_idx
            cur_start_s = ts
            cur_end_s = ts + default_step_s
            cur_count = 1
            cur_conf_sum = float(page.mean_confidence)

    _flush()
    return tuple(events)


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS,mmm`` for SubRip (`.srt`) files."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000.0))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour:02d}:{minute:02d}:{sec:02d},{ms:03d}"


def document_to_srt(doc: OCRDocumentResult) -> str:
    """Render an OCRDocumentResult (typically from video OCR) as `.srt` captions."""
    events = doc.timeline_events
    if not events:
        fps_raw = doc.metadata.get("fps")
        fps = (
            float(fps_raw)
            if isinstance(fps_raw, (int, float)) and fps_raw > 0
            else None
        )
        step_raw = doc.metadata.get("step", 1)
        step = int(step_raw) if isinstance(step_raw, int) and step_raw > 0 else 1
        events = build_video_timeline_events(doc.pages, fps=fps, step_frames=step)

    entries: list[str] = []
    for idx, ev in enumerate(events, start=1):
        start_ts = format_timestamp_srt(ev.start_s)
        end_ts = format_timestamp_srt(max(ev.end_s, ev.start_s + 0.2))
        entries.append(f"{idx}\n{start_ts} --> {end_ts}\n{ev.text.strip()}\n")
    return "\n".join(entries).strip() + ("\n" if entries else "")


# ---------------------------------------------------------------------------
# Tabular CSV & LabelMe shape serialization
# ---------------------------------------------------------------------------


def document_to_csv_rows(doc: OCRDocumentResult) -> list[dict[str, Any]]:
    """Flatten all OCR lines across pages/frames into CSV-friendly dictionaries."""
    rows: list[dict[str, Any]] = []
    for page in doc.pages:
        for line_idx, line in enumerate(page.lines):
            rows.append(
                {
                    "source_path": page.source_path or doc.source_path or "",
                    "source_type": page.source_type,
                    "page_index": ""
                    if page.page_index is None
                    else int(page.page_index),
                    "frame_index": (
                        "" if page.frame_index is None else int(page.frame_index)
                    ),
                    "timestamp_s": (
                        ""
                        if page.timestamp_s is None
                        else round(float(page.timestamp_s), 4)
                    ),
                    "line_index": line_idx,
                    "text": line.text,
                    "confidence": round(float(line.confidence), 4),
                    "script": line.script,
                    "faint": bool(line.faint),
                    "x1": round(float(line.bbox[0]), 2),
                    "y1": round(float(line.bbox[1]), 2),
                    "x2": round(float(line.bbox[2]), 2),
                    "y2": round(float(line.bbox[3]), 2),
                    "used_ocr": bool(page.used_ocr),
                    "backend": page.backend,
                }
            )
    return rows


def _sanitize_label_text(text: str, max_len: int = 64) -> str:
    compact = _WHITESPACE_RE.sub(" ", str(text or "").strip())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def lines_to_labelme_shapes(
    lines: Sequence[OCRLine],
    *,
    label_mode: OCRLabelMode = "fixed",
    label_prefix: str = "ocr_text",
    shape_type: OCRShapeType = "polygon",
    min_confidence: float = 0.0,
    model_id: str = OCRIA_NANO_MODEL_ID,
) -> list[dict[str, Any]]:
    """Convert recognized OCR lines into canonical LabelMe shape dicts."""
    shapes: list[dict[str, Any]] = []
    prefix = str(label_prefix or "ocr_text").strip() or "ocr_text"
    min_conf = float(min_confidence or 0.0)
    use_rect = str(shape_type or "polygon").strip().lower() == "rectangle"

    for idx, line in enumerate(lines):
        if float(line.confidence) < min_conf:
            continue
        text = line.text.strip()
        if not text:
            continue

        x1, y1, x2, y2 = (float(v) for v in line.bbox)
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue

        if use_rect:
            points = [[x1, y1], [x2, y2]]
            resolved_type = "rectangle"
        elif line.polygon and len(line.polygon) >= 3:
            points = [[float(px), float(py)] for px, py in line.polygon]
            resolved_type = "polygon"
        else:
            points = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            resolved_type = "polygon"

        if label_mode == "text":
            label = _sanitize_label_text(text)
        elif label_mode == "prefix":
            label = f"{prefix}:{_sanitize_label_text(text, max_len=48)}"
        else:
            label = prefix

        shape_dict: dict[str, Any] = {
            "label": label,
            "points": points,
            "group_id": idx + 1,
            "shape_type": resolved_type,
            "flags": {"ocr": True},
            "visible": True,
            "description": text,
            "ocr_text": text,
            "ocr_confidence": round(float(line.confidence), 4),
            "ocr_script": line.script,
            "ocr_model": model_id,
        }
        if line.layout_class:
            shape_dict["ocr_layout_class"] = line.layout_class
        if line.words:
            shape_dict["ocr_words"] = [w.to_dict() for w in line.words]
        shapes.append(shape_dict)
    return shapes


def build_labelme_document(
    page: OCRPageResult,
    *,
    image_path: str | None = None,
    label_mode: OCRLabelMode = "fixed",
    label_prefix: str = "ocr_text",
    shape_type: OCRShapeType = "polygon",
    min_confidence: float = 0.0,
    existing_doc: Mapping[str, Any] | None = None,
    replace_existing_ocr: bool = False,
) -> dict[str, Any]:
    """Build (or non-destructively merge into) a LabelMe JSON annotation payload."""
    new_shapes = lines_to_labelme_shapes(
        page.lines,
        label_mode=label_mode,
        label_prefix=label_prefix,
        shape_type=shape_type,
        min_confidence=min_confidence,
        model_id=page.model_id,
    )
    if existing_doc is not None:
        doc: dict[str, Any] = dict(existing_doc)
        prior = list(doc.get("shapes") or [])
        if replace_existing_ocr:
            prior = [
                s
                for s in prior
                if not (
                    isinstance(s, Mapping)
                    and (
                        bool((s.get("flags") or {}).get("ocr"))
                        or bool(s.get("ocr_model"))
                    )
                )
            ]
        doc["shapes"] = prior + new_shapes
        if not doc.get("imageWidth") and page.width:
            doc["imageWidth"] = int(page.width)
        if not doc.get("imageHeight") and page.height:
            doc["imageHeight"] = int(page.height)
        return doc

    resolved_image_path = image_path or (
        Path(page.source_path).name if page.source_path else ""
    )
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": new_shapes,
        "imagePath": resolved_image_path,
        "imageData": None,
        "imageHeight": int(page.height),
        "imageWidth": int(page.width),
        "ocr": {
            "model_id": page.model_id,
            "backend": page.backend,
            "text": page.text,
            "markdown": page.markdown,
            "mean_confidence": round(page.mean_confidence, 4),
        },
    }


__all__ = [
    "OCRBackendName",
    "OCRDocumentResult",
    "OCRIA_LAYOUT_CLASSES",
    "OCRIA_NANO_MODEL_ID",
    "OCRIA_NANO_REVISION",
    "OCRIA_SCRIPT_GROUPS",
    "OCRLabelMode",
    "OCRLayoutBlock",
    "OCRLine",
    "OCROptions",
    "OCRPageResult",
    "OCRPdfMode",
    "OCRShapeType",
    "OCRTable",
    "OCRTableCell",
    "OCRTimelineEvent",
    "OCRWord",
    "build_labelme_document",
    "build_video_timeline_events",
    "document_to_csv_rows",
    "document_to_srt",
    "format_layout_as_markdown",
    "format_lines_as_markdown",
    "format_lines_as_text",
    "format_timestamp_srt",
    "lines_to_labelme_shapes",
    "parse_roi",
]
