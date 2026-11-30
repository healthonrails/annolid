"""Annolid Bot function tools for local OCR powered by ``llamaindex/OCRia-nano-1``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from annolid.domain.ocr import OCRIA_SCRIPT_GROUPS, OCROptions, parse_roi
from annolid.services.ocr_service import (
    export_ocr_result,
    ocr_path,
    ocr_status,
)

from .common import _normalize, _resolve_read_path, _resolve_write_path
from .function_base import FunctionTool


class OcrStatusTool(FunctionTool):
    """Report OCRia-nano-1 ONNX model installation and runtime readiness."""

    @property
    def name(self) -> str:
        return "ocr_status"

    @property
    def description(self) -> str:
        return (
            "Check whether llamaindex/OCRia-nano-1 ONNX models and local OCR "
            "runtimes (ONNX Runtime, PyMuPDF, optional LiteParse) are ready."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "latin_only": {
                    "type": "boolean",
                    "description": "Check only the compact Latin model subset.",
                },
                "include_layout": {
                    "type": "boolean",
                    "description": "Also check LayoutNet (tablenet.onnx) table/layout weights.",
                },
                "verify_checksums": {
                    "type": "boolean",
                    "description": "Verify SHA-256 digests of cached model files.",
                },
            },
        }

    async def execute(
        self,
        latin_only: bool = False,
        include_layout: bool = False,
        verify_checksums: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        scripts = ("latin",) if bool(latin_only) else OCRIA_SCRIPT_GROUPS
        info = ocr_status(
            scripts=scripts,
            include_layout=bool(include_layout),
            verify_checksums=bool(verify_checksums),
        )
        return json.dumps(info, ensure_ascii=False)


class RunOcrTool(FunctionTool):
    """Run llamaindex/OCRia-nano-1 OCR on local images, video frames, PDFs, or image folders."""

    def __init__(
        self,
        allowed_dir: Path | None = None,
        default_max_chars: int = 80000,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._default_max_chars = max(1000, int(default_max_chars))
        self._allowed_read_roots = tuple(allowed_read_roots or ())

    @property
    def name(self) -> str:
        return "run_ocr"

    @property
    def description(self) -> str:
        return (
            "Run local CPU OCR using llamaindex/OCRia-nano-1 on an image, "
            "image folder, PDF (including scanned pages), or video frames, "
            "with optional ROI crop, LayoutNet spanning-cell table/layout "
            "parsing, and Markdown/JSON/CSV/SRT/LabelMe/NDJSON export."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Local path to an image, PDF, video, or image directory.",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional output file/directory path to save exported OCR results.",
                },
                "output_format": {
                    "type": "string",
                    "enum": [
                        "auto",
                        "markdown",
                        "txt",
                        "json",
                        "csv",
                        "srt",
                        "labelme",
                        "ndjson",
                    ],
                },
                "start_page": {"type": "integer", "minimum": 1},
                "end_page": {"type": "integer", "minimum": 1},
                "max_pages": {"type": "integer", "minimum": 1},
                "dpi": {"type": "integer", "minimum": 72, "maximum": 600},
                "pdf_mode": {
                    "type": "string",
                    "enum": ["auto", "ocr_only", "hybrid"],
                },
                "start_frame": {"type": "integer", "minimum": 0},
                "end_frame": {"type": "integer"},
                "step": {"type": "integer", "minimum": 1},
                "frame_indices": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0},
                },
                "roi": {
                    "type": "string",
                    "description": "Optional crop box x1,y1,x2,y2 (e.g. '0,0,420,60' for video timestamps).",
                },
                "min_confidence": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "latin_only": {"type": "boolean"},
                "tiling": {"type": "boolean"},
                "enable_layout": {
                    "type": "boolean",
                    "description": "Run native ONNX LayoutNet (tablenet.onnx) for structured tables and semantic layout blocks.",
                },
                "auto_download": {"type": "boolean"},
                "max_chars": {"type": "integer", "minimum": 100},
            },
            "required": ["path"],
        }

    async def execute(
        self,
        path: str,
        output_path: str | None = None,
        output_format: str = "auto",
        start_page: int = 1,
        end_page: int | None = None,
        max_pages: int | None = 20,
        dpi: int = 200,
        pdf_mode: str = "auto",
        start_frame: int = 0,
        end_frame: int = -1,
        step: int = 30,
        frame_indices: Sequence[int] | None = None,
        roi: str | None = None,
        min_confidence: float = 0.0,
        latin_only: bool = False,
        tiling: bool = False,
        enable_layout: bool = False,
        auto_download: bool = True,
        max_chars: int | None = None,
        **kwargs: Any,
    ) -> str:
        del kwargs
        try:
            source_path = _resolve_read_path(
                path,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            if not source_path.exists():
                return json.dumps({"error": f"Path not found: {path}", "path": path})

            resolved_out: Path | None = None
            if output_path and str(output_path).strip():
                resolved_out = _resolve_write_path(
                    output_path, allowed_dir=self._allowed_dir
                )

            scripts = ("latin",) if bool(latin_only) else OCRIA_SCRIPT_GROUPS
            opts = OCROptions(
                scripts=scripts,
                enable_tiling=bool(tiling),
                enable_layout=bool(enable_layout),
                min_confidence=float(min_confidence or 0.0),
                roi=parse_roi(roi),
                auto_download=bool(auto_download),
            )
            doc = ocr_path(
                source_path,
                options=opts,
                start_page=int(start_page or 1),
                end_page=int(end_page) if end_page is not None else None,
                max_pages=int(max_pages) if max_pages is not None else None,
                dpi=int(dpi or 200),
                pdf_mode=pdf_mode,  # type: ignore[arg-type]
                start_frame=int(start_frame or 0),
                end_frame=int(end_frame),
                step=max(1, int(step or 30)),
                frame_indices=list(frame_indices)
                if frame_indices is not None
                else None,
            )

            written: list[str] = []
            if resolved_out is not None:
                written_paths = export_ocr_result(
                    doc,
                    resolved_out,
                    fmt=output_format,
                    min_confidence=float(min_confidence or 0.0),
                )
                written = [str(p) for p in written_paths]

            limit = max(100, int(max_chars or self._default_max_chars))
            md = _normalize(doc.markdown or doc.text)
            truncated = len(md) > limit
            if truncated:
                md = md[:limit]

            all_tables = [t.to_dict() for p in doc.pages for t in p.tables]
            response: dict[str, Any] = {
                "path": str(source_path),
                "source_type": doc.source_type,
                "backend": doc.backend,
                "model_id": doc.model_id,
                "page_count": len(doc.pages),
                "total_lines": doc.total_lines,
                "table_count": len(all_tables),
                "mean_confidence": round(doc.mean_confidence, 4),
                "truncated": truncated,
                "markdown": md,
                "metadata": dict(doc.metadata),
            }
            if all_tables:
                response["tables"] = all_tables[:50]
            if doc.timeline_events:
                response["timeline_events"] = [
                    ev.to_dict() for ev in doc.timeline_events[:100]
                ]
            if written:
                response["written_paths"] = written
            return json.dumps(response, ensure_ascii=False)
        except PermissionError as exc:
            return json.dumps({"error": str(exc), "path": path})
        except Exception as exc:
            return json.dumps({"error": str(exc), "path": path})


__all__ = ["OcrStatusTool", "RunOcrTool"]
