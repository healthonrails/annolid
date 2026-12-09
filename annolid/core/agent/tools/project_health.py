"""Sandboxed Annolid Bot tools for project health diagnostics, NDJSON compaction, and run diffs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Sequence

from annolid.core.agent.tools.common import (
    _resolve_read_path,
    _resolve_write_path,
)
from annolid.core.agent.tools.function_base import FunctionTool

__all__ = [
    "AnnolidCompactAnnotationsTool",
    "AnnolidDiffAnnotationRunsTool",
    "AnnolidProjectDoctorTool",
]


class AnnolidProjectDoctorTool(FunctionTool):
    """Audit an Annolid project or results folder for dual-storage integrity and optional safe repair."""

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = allowed_read_roots

    @property
    def name(self) -> str:
        return "project_doctor"

    @property
    def description(self) -> str:
        return (
            "Audit an Annolid project/results folder (.json and *_annotations.ndjson) "
            "for corruption, geometry errors, missing image paths, and dual-storage drift, "
            "with optional atomic safe repair."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Project directory, results folder, LabelMe JSON, or *_annotations.ndjson store.",
                },
                "fix": {
                    "type": "boolean",
                    "description": "Apply safe atomic repairs (salvage corrupt NDJSON rows, migrate frameless rows, compact duplicates).",
                },
                "compact": {
                    "type": "boolean",
                    "description": "Compact redundant superseded rows in *_annotations.ndjson stores.",
                },
                "backup": {
                    "type": "boolean",
                    "description": "Create timestamped .bak backups before modifying NDJSON stores (default: true).",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Scan subdirectories recursively (default: true).",
                },
                "check_images": {
                    "type": "boolean",
                    "description": "Verify referenced imagePath files exist on disk (default: true).",
                },
                "max_issues": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "description": "Maximum number of issues returned in detail (default: 100).",
                },
                "output": {
                    "type": "string",
                    "description": "Optional JSON output path within the writable workspace.",
                },
            },
            "required": ["path"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_path = str(kwargs.get("path") or "").strip()
        if not raw_path:
            return json.dumps({"ok": False, "error": "A non-empty path is required."})
        fix = bool(kwargs.get("fix", False))
        compact = bool(kwargs.get("compact", False))
        backup = bool(kwargs.get("backup", True))
        recursive = bool(kwargs.get("recursive", True))
        check_images = bool(kwargs.get("check_images", True))
        max_issues = max(1, min(2000, int(kwargs.get("max_issues", 100))))
        raw_output = str(kwargs.get("output") or "").strip()

        try:
            target = _resolve_read_path(
                raw_path,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            if fix or compact:
                target = _resolve_write_path(str(target), allowed_dir=self._allowed_dir)
            output_path = (
                _resolve_write_path(raw_output, allowed_dir=self._allowed_dir)
                if raw_output
                else None
            )
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import atomic_write_json
        from annolid.services.project_doctor import run_project_doctor

        report = await asyncio.to_thread(
            run_project_doctor,
            target,
            fix=fix,
            compact=compact,
            backup=backup,
            recursive=recursive,
            max_issues=max_issues,
            check_images=check_images,
        )
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(atomic_write_json, output_path, report.to_dict())

        return json.dumps(
            {
                "ok": True,
                "report": report.to_dict(),
                "summary_text": report.format_text(),
                "output_path": str(output_path) if output_path is not None else None,
            },
            indent=2,
        )


class AnnolidCompactAnnotationsTool(FunctionTool):
    """Compact superseded rows in *_annotations.ndjson stores atomically."""

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = allowed_read_roots

    @property
    def name(self) -> str:
        return "compact_annotations"

    @property
    def description(self) -> str:
        return (
            "Preview or atomically compact superseded frame rows in *_annotations.ndjson "
            "annotation stores (defaults to dry_run=true for safety)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Annotation store file (*_annotations.ndjson) or directory to scan.",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview compaction savings without modifying files (default: true).",
                },
                "backup": {
                    "type": "boolean",
                    "description": "Create a timestamped .bak backup before rewriting (default: true).",
                },
                "sort_by_frame": {
                    "type": "boolean",
                    "description": "Sort compacted records by frame number (default: true).",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Scan subdirectories recursively (default: true).",
                },
                "salvage_corrupt": {
                    "type": "boolean",
                    "description": "Drop corrupt/truncated NDJSON lines while compacting valid rows (default: false).",
                },
                "min_redundant_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Minimum redundant rows required before rewriting (default: 1).",
                },
            },
            "required": ["path"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_path = str(kwargs.get("path") or "").strip()
        if not raw_path:
            return json.dumps({"ok": False, "error": "A non-empty path is required."})
        dry_run = bool(kwargs.get("dry_run", True))
        backup = bool(kwargs.get("backup", True))
        sort_by_frame = bool(kwargs.get("sort_by_frame", True))
        recursive = bool(kwargs.get("recursive", True))
        salvage_corrupt = bool(kwargs.get("salvage_corrupt", False))
        min_redundant_lines = max(0, int(kwargs.get("min_redundant_lines", 1)))

        try:
            target = _resolve_read_path(
                raw_path,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            if not dry_run:
                target = _resolve_write_path(str(target), allowed_dir=self._allowed_dir)
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import AnnotationStoreError
        from annolid.services.annotation_ops import (
            compact_annotation_stores,
            format_compaction_results,
        )

        try:
            results = await asyncio.to_thread(
                compact_annotation_stores,
                target,
                dry_run=dry_run,
                backup=backup,
                sort_by_frame=sort_by_frame,
                recursive=recursive,
                salvage_corrupt=salvage_corrupt,
                min_redundant_lines=min_redundant_lines,
            )
        except (AnnotationStoreError, FileNotFoundError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "results": [item.to_dict() for item in results],
                "summary_text": format_compaction_results(results),
            },
            indent=2,
        )


class AnnolidDiffAnnotationRunsTool(FunctionTool):
    """Compare two dual-storage annotation/tracking runs (IoU, OKS, top divergent frames)."""

    def __init__(
        self,
        *,
        allowed_dir: Path | None = None,
        allowed_read_roots: Sequence[str | Path] | None = None,
    ) -> None:
        self._allowed_dir = allowed_dir
        self._allowed_read_roots = allowed_read_roots

    @property
    def name(self) -> str:
        return "diff_annotation_runs"

    @property
    def description(self) -> str:
        return (
            "Compare two dual-storage annotation or tracking runs (folders, JSON, or "
            "*_annotations.ndjson), reporting per-label bbox/mask IoU, keypoint distance/OKS, "
            "and top divergent frames."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_a": {
                    "type": "string",
                    "description": "Baseline run directory, JSON file, or *_annotations.ndjson store.",
                },
                "run_b": {
                    "type": "string",
                    "description": "Candidate run directory, JSON file, or *_annotations.ndjson store.",
                },
                "iou_threshold": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Spatial agreement threshold below which frames are marked divergent (default: 0.5).",
                },
                "keypoint_sigma_px": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "description": "Gaussian sigma in pixels for keypoint OKS similarity (default: 10.0).",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "description": "Maximum number of top divergent frames to return (default: 25).",
                },
                "labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of labels to compare.",
                },
                "bbox_only": {
                    "type": "boolean",
                    "description": "Skip polygon mask rasterization and compare bounding-box IoU only (default: false).",
                },
                "review_csv": {
                    "type": "string",
                    "description": "Optional CSV path within the writable workspace for top divergent frames.",
                },
                "output": {
                    "type": "string",
                    "description": "Optional JSON report path within the writable workspace.",
                },
            },
            "required": ["run_a", "run_b"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_a = str(kwargs.get("run_a") or "").strip()
        raw_b = str(kwargs.get("run_b") or "").strip()
        if not raw_a or not raw_b:
            return json.dumps(
                {"ok": False, "error": "Both run_a and run_b paths are required."}
            )
        iou_threshold = float(kwargs.get("iou_threshold", 0.5))
        keypoint_sigma_px = float(kwargs.get("keypoint_sigma_px", 10.0))
        top_k = max(1, min(500, int(kwargs.get("top_k", 25))))
        raw_labels = kwargs.get("labels")
        labels = (
            [str(lbl).strip() for lbl in raw_labels if str(lbl).strip()]
            if isinstance(raw_labels, list)
            else None
        )
        bbox_only = bool(kwargs.get("bbox_only", False))
        raw_review_csv = str(kwargs.get("review_csv") or "").strip()
        raw_output = str(kwargs.get("output") or "").strip()

        try:
            path_a = _resolve_read_path(
                raw_a,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            path_b = _resolve_read_path(
                raw_b,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            review_csv_path = (
                _resolve_write_path(raw_review_csv, allowed_dir=self._allowed_dir)
                if raw_review_csv
                else None
            )
            output_path = (
                _resolve_write_path(raw_output, allowed_dir=self._allowed_dir)
                if raw_output
                else None
            )
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import AnnotationStoreError, atomic_write_json
        from annolid.services.annotation_ops import (
            diff_annotation_runs,
            write_diff_review_csv,
        )

        try:
            report = await asyncio.to_thread(
                diff_annotation_runs,
                path_a,
                path_b,
                iou_threshold=iou_threshold,
                keypoint_sigma_px=keypoint_sigma_px,
                top_k=top_k,
                labels=labels,
                compute_mask_iou=not bbox_only,
            )
        except (AnnotationStoreError, FileNotFoundError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        if review_csv_path is not None:
            await asyncio.to_thread(write_diff_review_csv, report, review_csv_path)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(atomic_write_json, output_path, report.to_dict())

        return json.dumps(
            {
                "ok": True,
                "report": report.to_dict(),
                "summary_text": report.format_text(),
                "review_csv_path": (
                    str(review_csv_path) if review_csv_path is not None else None
                ),
                "output_path": str(output_path) if output_path is not None else None,
            },
            indent=2,
        )
