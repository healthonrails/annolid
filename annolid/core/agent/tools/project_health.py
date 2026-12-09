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
    "AnnolidMaterializeAnnotationsTool",
    "AnnolidMergeAnnotationsTool",
    "AnnolidProjectDoctorTool",
    "AnnolidRelabelAnnotationsTool",
    "AnnolidRestoreAnnotationsTool",
    "AnnolidSnapshotAnnotationsTool",
    "AnnolidSplitDatasetTool",
]


def _combined_read_roots(
    allowed_dir: Path | None,
    allowed_read_roots: Sequence[str | Path] | None,
) -> list[Path] | None:
    roots: list[Path] = []
    if allowed_dir is not None:
        roots.append(Path(allowed_dir).expanduser().resolve())
    if allowed_read_roots:
        for raw in allowed_read_roots:
            txt = str(raw or "").strip()
            if txt:
                cand = Path(txt).expanduser().resolve()
                if cand not in roots:
                    roots.append(cand)
    return roots or None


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
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview planned fixes without modifying files when fix or compact is true (default: false).",
                },
                "training_ready": {
                    "type": "boolean",
                    "description": "Run pre-training dataset readiness checks (class imbalance, rare classes, source-group leakage).",
                },
                "min_class_examples": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Minimum examples per class for training_ready warnings (default: 5).",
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
        dry_run = bool(kwargs.get("dry_run", False))
        backup = bool(kwargs.get("backup", True))
        recursive = bool(kwargs.get("recursive", True))
        check_images = bool(kwargs.get("check_images", True))
        training_ready = bool(kwargs.get("training_ready", False))
        min_class_examples = max(1, int(kwargs.get("min_class_examples", 5)))
        max_issues = max(1, min(2000, int(kwargs.get("max_issues", 100))))
        raw_output = str(kwargs.get("output") or "").strip()

        try:
            target = _resolve_read_path(
                raw_path,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            if (fix or compact) and not dry_run:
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

        try:
            report = await asyncio.to_thread(
                run_project_doctor,
                target,
                fix=fix,
                compact=compact,
                dry_run=dry_run,
                backup=backup,
                recursive=recursive,
                max_issues=max_issues,
                check_images=check_images,
                training_ready=training_ready,
                min_class_examples=min_class_examples,
                allowed_read_roots=_combined_read_roots(
                    self._allowed_dir, self._allowed_read_roots
                ),
            )
        except (PermissionError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})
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
                "report_html": {
                    "type": "string",
                    "description": "Optional HTML report path within the writable workspace.",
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
        raw_report_html = str(kwargs.get("report_html") or "").strip()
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
            report_html_path = (
                _resolve_write_path(raw_report_html, allowed_dir=self._allowed_dir)
                if raw_report_html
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
            write_diff_report_html,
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
        if report_html_path is not None:
            await asyncio.to_thread(write_diff_report_html, report, report_html_path)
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
                "report_html_path": (
                    str(report_html_path) if report_html_path is not None else None
                ),
                "output_path": str(output_path) if output_path is not None else None,
            },
            indent=2,
        )


class AnnolidMaterializeAnnotationsTool(FunctionTool):
    """Losslessly sync between *_annotations.ndjson and per-frame LabelMe .json files."""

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
        return "materialize_annotations"

    @property
    def description(self) -> str:
        return (
            "Losslessly sync between *_annotations.ndjson stores and per-frame LabelMe .json "
            "files (defaults to dry_run=true for safety)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Source NDJSON store or folder of LabelMe JSON files.",
                },
                "direction": {
                    "type": "string",
                    "enum": ["to-json", "to-ndjson"],
                    "description": "Sync direction: 'to-json' or 'to-ndjson' (default: 'to-json').",
                },
                "output": {
                    "type": "string",
                    "description": "Optional destination directory or NDJSON file within the writable workspace.",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Overwrite existing frame files/records (default: false).",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview frame counts without modifying files (default: true).",
                },
                "backup": {
                    "type": "boolean",
                    "description": "Create timestamped .bak copy before modifying an existing NDJSON store (default: true).",
                },
            },
            "required": ["source"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_source = str(kwargs.get("source") or "").strip()
        if not raw_source:
            return json.dumps(
                {"ok": False, "error": "A non-empty source path is required."}
            )
        direction = str(kwargs.get("direction") or "to-json").strip().lower()
        raw_output = str(kwargs.get("output") or "").strip()
        overwrite = bool(kwargs.get("overwrite", False))
        dry_run = bool(kwargs.get("dry_run", True))
        backup = bool(kwargs.get("backup", True))

        try:
            src_path = _resolve_read_path(
                raw_source,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            out_path: Path | None = None
            if raw_output:
                out_path = _resolve_write_path(
                    raw_output, allowed_dir=self._allowed_dir
                )
            elif not dry_run:
                _resolve_write_path(str(src_path), allowed_dir=self._allowed_dir)
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import AnnotationStoreError
        from annolid.services.annotation_ops import (
            format_materialize_result,
            materialize_annotation_store,
        )

        try:
            result = await asyncio.to_thread(
                materialize_annotation_store,
                src_path,
                direction=direction,
                output_path=out_path,
                overwrite=overwrite,
                dry_run=dry_run,
                backup=backup,
            )
        except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "result": result.to_dict(),
                "summary_text": format_materialize_result(result),
            },
            indent=2,
        )


class AnnolidMergeAnnotationsTool(FunctionTool):
    """Merge two dual-storage annotation runs with explicit conflict resolution."""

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
        return "merge_annotation_runs"

    @property
    def description(self) -> str:
        return (
            "Merge two dual-storage annotation runs (folders or *_annotations.ndjson) with "
            "strategy prefer-a, prefer-b, or union (defaults to dry_run=true for safety)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_a": {"type": "string", "description": "Baseline run path."},
                "run_b": {"type": "string", "description": "Candidate run path."},
                "output": {
                    "type": "string",
                    "description": "Destination directory or *_annotations.ndjson path inside the writable workspace.",
                },
                "strategy": {
                    "type": "string",
                    "enum": ["prefer-a", "prefer-b", "union"],
                    "description": "Conflict resolution strategy (default: 'prefer-a').",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["auto", "ndjson", "json"],
                    "description": "Destination storage format (default: 'auto').",
                },
                "labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of labels to merge.",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview merge counts and conflicts without writing output (default: true).",
                },
                "backup": {
                    "type": "boolean",
                    "description": "Create .bak backup if target NDJSON store exists (default: true).",
                },
            },
            "required": ["run_a", "run_b", "output"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_a = str(kwargs.get("run_a") or "").strip()
        raw_b = str(kwargs.get("run_b") or "").strip()
        raw_out = str(kwargs.get("output") or "").strip()
        if not raw_a or not raw_b or not raw_out:
            return json.dumps(
                {"ok": False, "error": "run_a, run_b, and output are required."}
            )
        strategy = str(kwargs.get("strategy") or "prefer-a").strip().lower()
        output_format = str(kwargs.get("output_format") or "auto").strip().lower()
        raw_labels = kwargs.get("labels")
        labels = (
            [str(lbl).strip() for lbl in raw_labels if str(lbl).strip()]
            if isinstance(raw_labels, list)
            else None
        )
        dry_run = bool(kwargs.get("dry_run", True))
        backup = bool(kwargs.get("backup", True))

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
            out_path = _resolve_write_path(raw_out, allowed_dir=self._allowed_dir)
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import AnnotationStoreError
        from annolid.services.annotation_ops import (
            format_merge_result,
            merge_annotation_runs,
        )

        try:
            result = await asyncio.to_thread(
                merge_annotation_runs,
                path_a,
                path_b,
                out_path,
                strategy=strategy,
                output_format=output_format,
                labels=labels,
                dry_run=dry_run,
                backup=backup,
            )
        except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "result": result.to_dict(),
                "summary_text": format_merge_result(result),
            },
            indent=2,
        )


class AnnolidRelabelAnnotationsTool(FunctionTool):
    """Atomically rename a shape label across LabelMe .json and *_annotations.ndjson stores."""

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
        return "relabel_annotations"

    @property
    def description(self) -> str:
        return (
            "Preview or atomically rename a shape label across LabelMe .json and "
            "*_annotations.ndjson files (defaults to dry_run=true for safety)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Root folder containing LabelMe .json and/or *_annotations.ndjson stores.",
                },
                "old_label": {
                    "type": "string",
                    "description": "Source label name to rename.",
                },
                "new_label": {"type": "string", "description": "Target label name."},
                "include_json_files": {
                    "type": "boolean",
                    "description": "Update standalone LabelMe .json files (default: true).",
                },
                "include_annotation_stores": {
                    "type": "boolean",
                    "description": "Update *_annotations.ndjson stores (default: true).",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview matching counts without modifying files (default: true).",
                },
                "backup": {
                    "type": "boolean",
                    "description": "Create timestamped .bak backups before modifying files (default: true).",
                },
            },
            "required": ["path", "old_label", "new_label"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_path = str(kwargs.get("path") or "").strip()
        old_label = str(kwargs.get("old_label") or "").strip()
        new_label = str(kwargs.get("new_label") or "").strip()
        if not raw_path or not old_label or not new_label:
            return json.dumps(
                {"ok": False, "error": "path, old_label, and new_label are required."}
            )
        dry_run = bool(kwargs.get("dry_run", True))
        backup = bool(kwargs.get("backup", True))
        include_json = bool(kwargs.get("include_json_files", True))
        include_store = bool(kwargs.get("include_annotation_stores", True))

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

        from annolid.annotation.batch_relabel import (
            format_batch_relabel_result,
            run_batch_relabel,
        )
        from annolid.infrastructure import AnnotationStoreError

        try:
            result = await asyncio.to_thread(
                run_batch_relabel,
                root=target,
                old_label=old_label,
                new_label=new_label,
                include_json_files=include_json,
                include_annotation_stores=include_store,
                dry_run=dry_run,
                backup=backup,
            )
        except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "result": result.to_dict(),
                "summary_text": format_batch_relabel_result(result),
            },
            indent=2,
        )


class AnnolidSnapshotAnnotationsTool(FunctionTool):
    """Create a SHA-256 checksummed zip snapshot of project annotations."""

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
        return "snapshot_annotations"

    @property
    def description(self) -> str:
        return (
            "Create a SHA-256 checksummed zip snapshot of LabelMe .json files, "
            "*_annotations.ndjson stores, and project.annolid.json manifests."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Project folder, LabelMe .json file, or *_annotations.ndjson store.",
                },
                "output": {
                    "type": "string",
                    "description": "Optional destination .zip path inside the writable workspace.",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Include nested folders (default: true).",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview matched files without writing the zip archive (default: false).",
                },
            },
            "required": ["source"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_source = str(kwargs.get("source") or "").strip()
        if not raw_source:
            return json.dumps({"ok": False, "error": "source path is required."})
        raw_output = str(kwargs.get("output") or "").strip()
        recursive = bool(kwargs.get("recursive", True))
        dry_run = bool(kwargs.get("dry_run", False))

        try:
            source_path = _resolve_read_path(
                raw_source,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            if raw_output:
                output_path: Path | None = _resolve_write_path(
                    raw_output, allowed_dir=self._allowed_dir
                )
            else:
                if not dry_run:
                    _resolve_write_path(str(source_path), allowed_dir=self._allowed_dir)
                output_path = None
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import AnnotationStoreError
        from annolid.services.annotation_snapshots import (
            create_annotation_snapshot,
            format_snapshot_result,
        )

        try:
            result = await asyncio.to_thread(
                create_annotation_snapshot,
                source_path,
                output_path=output_path,
                recursive=recursive,
                dry_run=dry_run,
            )
        except (AnnotationStoreError, FileNotFoundError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "result": result.to_dict(),
                "summary_text": format_snapshot_result(result),
            },
            indent=2,
        )


class AnnolidRestoreAnnotationsTool(FunctionTool):
    """Verify SHA-256 checksums and atomically restore an annotation snapshot zip."""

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
        return "restore_annotations"

    @property
    def description(self) -> str:
        return (
            "Verify SHA-256 checksums and restore an annotation snapshot archive into a "
            "workspace directory (defaults to dry_run=true and overwrite=false for safety)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "archive": {
                    "type": "string",
                    "description": "Path to the snapshot .zip archive.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Destination directory inside the writable workspace.",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Overwrite existing files (default: false).",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Verify checksums and preview restored/skipped files without writing (default: true).",
                },
                "backup": {
                    "type": "boolean",
                    "description": "Create timestamped .bak backups when overwriting existing files (default: true).",
                },
            },
            "required": ["archive", "output_dir"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_archive = str(kwargs.get("archive") or "").strip()
        raw_output_dir = str(kwargs.get("output_dir") or "").strip()
        if not raw_archive or not raw_output_dir:
            return json.dumps(
                {"ok": False, "error": "archive and output_dir are required."}
            )
        overwrite = bool(kwargs.get("overwrite", False))
        dry_run = bool(kwargs.get("dry_run", True))
        backup = bool(kwargs.get("backup", True))

        try:
            archive_path = _resolve_read_path(
                raw_archive,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            output_dir = _resolve_write_path(
                raw_output_dir, allowed_dir=self._allowed_dir
            )
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.infrastructure import AnnotationStoreError
        from annolid.services.annotation_snapshots import (
            format_restore_result,
            restore_annotation_snapshot,
        )
        import zipfile

        try:
            result = await asyncio.to_thread(
                restore_annotation_snapshot,
                archive_path,
                output_dir,
                overwrite=overwrite,
                dry_run=dry_run,
                backup=backup,
                verify_checksums=True,
            )
        except (
            AnnotationStoreError,
            FileNotFoundError,
            ValueError,
            OSError,
            zipfile.BadZipFile,
        ) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "result": result.to_dict(),
                "summary_text": format_restore_result(result),
            },
            indent=2,
        )


class AnnolidSplitDatasetTool(FunctionTool):
    """Create a reproducible, leakage-free group-aware train/val[/test] dataset split."""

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
        return "split_dataset_by_group"

    @property
    def description(self) -> str:
        return (
            "Preview or create a reproducible, leakage-free group-aware train/val[/test] "
            "split for YOLO, COCO, or LabelMe datasets (defaults to dry_run=true for safety)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "YOLO data.yaml / folder, COCO annotations.json / folder, or LabelMe directory.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Distinct destination directory inside the writable workspace.",
                },
                "val_ratio": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "exclusiveMaximum": 1.0,
                    "description": "Target validation split fraction (default: 0.2).",
                },
                "test_ratio": {
                    "type": "number",
                    "minimum": 0.0,
                    "exclusiveMaximum": 1.0,
                    "description": "Optional test split fraction (default: 0.0).",
                },
                "seed": {
                    "type": "integer",
                    "description": "Deterministic random seed (default: 42).",
                },
                "link_mode": {
                    "type": "string",
                    "enum": ["copy", "hardlink", "symlink"],
                    "description": "File materialization mode (default: 'copy').",
                },
                "group_regex": {
                    "type": "string",
                    "description": "Optional regex (uses group 1 if present) to extract source group from image paths/stems.",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Preview group assignments without writing files (default: true).",
                },
            },
            "required": ["source", "output_dir"],
        }

    async def execute(self, **kwargs: Any) -> str:
        raw_source = str(kwargs.get("source") or "").strip()
        raw_output_dir = str(kwargs.get("output_dir") or "").strip()
        if not raw_source or not raw_output_dir:
            return json.dumps(
                {"ok": False, "error": "source and output_dir are required."}
            )
        try:
            val_ratio = float(kwargs.get("val_ratio", 0.2))
            test_ratio = float(kwargs.get("test_ratio", 0.0))
            seed = int(kwargs.get("seed", 42))
        except (TypeError, ValueError) as exc:
            return json.dumps({"ok": False, "error": f"Invalid split parameter: {exc}"})
        link_mode = str(kwargs.get("link_mode") or "copy").strip().lower()
        group_regex = str(kwargs.get("group_regex") or "").strip() or None
        dry_run = bool(kwargs.get("dry_run", True))

        try:
            source_path = _resolve_read_path(
                raw_source,
                allowed_dir=self._allowed_dir,
                allowed_read_roots=self._allowed_read_roots,
            )
            output_dir = _resolve_write_path(
                raw_output_dir, allowed_dir=self._allowed_dir
            )
        except PermissionError as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        from annolid.services.dataset_split import (
            format_split_result,
            split_dataset_by_group,
        )

        try:
            result = await asyncio.to_thread(
                split_dataset_by_group,
                source_path,
                output_dir,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
                link_mode=link_mode,
                dry_run=dry_run,
                group_regex=group_regex,
                allowed_read_roots=_combined_read_roots(
                    self._allowed_dir, self._allowed_read_roots
                ),
            )
        except (PermissionError, FileNotFoundError, ValueError, OSError) as exc:
            return json.dumps({"ok": False, "error": str(exc)})

        return json.dumps(
            {
                "ok": True,
                "result": result.to_dict(),
                "summary_text": format_split_result(result),
            },
            indent=2,
        )
