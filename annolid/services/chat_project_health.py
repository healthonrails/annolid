"""Service facade for chat slash commands /doctor, /compact, and /diff."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from annolid.infrastructure import AnnotationStoreError
from annolid.services.annotation_ops import (
    compact_annotation_stores,
    diff_annotation_runs,
    format_compaction_results,
    format_materialize_result,
    format_merge_result,
    materialize_annotation_store,
    merge_annotation_runs,
)
from annolid.services.project_doctor import run_project_doctor

__all__ = [
    "run_chat_compact_slash_tool",
    "run_chat_diff_slash_tool",
    "run_chat_doctor_slash_tool",
    "run_chat_materialize_slash_tool",
    "run_chat_merge_slash_tool",
]


def _normalize_workspace_alias(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return text
    normalized = text.replace("\\", "/")
    home_ws = str(Path.home() / ".annolid" / "workspace").replace("\\", "/")
    if normalized.startswith(".annolid/workspace/"):
        return str(Path.home() / normalized)
    if normalized.startswith("./.annolid/workspace/"):
        return str(Path.home() / normalized[2:])
    if "/.annolid/workspace/" in normalized and not normalized.startswith(home_ws):
        suffix = normalized.split("/.annolid/workspace/", 1)[1]
        return str(Path.home() / ".annolid" / "workspace" / suffix)
    return text


def _resolve_target_path(
    raw_path: str,
    *,
    default_source: Optional[Path],
) -> Optional[Path]:
    text = _normalize_workspace_alias(raw_path)
    if text:
        return Path(text).expanduser()
    if default_source is None:
        return None
    src = Path(default_source).expanduser()
    if src.is_dir():
        return src
    if src.is_file():
        sibling_results = src.parent / f"{src.stem}_results"
        if sibling_results.is_dir():
            return sibling_results
        return src.parent
    return src


def _is_within_any(path: Path, roots: Sequence[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _enforce_path_policy(
    path: Path,
    *,
    write: bool,
    allowed_dir: Optional[Path],
    allowed_read_roots: Optional[Sequence[str | Path]],
) -> Path:
    resolved = path.expanduser().resolve()
    if write and allowed_dir is not None:
        writable_root = Path(allowed_dir).expanduser().resolve()
        if not _is_within_any(resolved, (writable_root,)):
            raise PermissionError(
                f"Path {path} is outside writable workspace {writable_root}."
            )
        return resolved

    read_roots: list[Path] = []
    if allowed_dir is not None:
        read_roots.append(Path(allowed_dir).expanduser().resolve())
    if allowed_read_roots:
        for raw in allowed_read_roots:
            txt = str(raw or "").strip()
            if txt:
                cand = Path(txt).expanduser().resolve()
                if cand not in read_roots:
                    read_roots.append(cand)
    if read_roots and not _is_within_any(resolved, read_roots):
        allowed = ", ".join(str(r) for r in read_roots)
        raise PermissionError(
            f"Path {path} is outside allowed read roots: [{allowed}]."
        )
    return resolved


def run_chat_doctor_slash_tool(
    *,
    path: str = "",
    fix: bool = False,
    compact: bool = False,
    dry_run: bool = False,
    training_ready: bool = False,
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    target = _resolve_target_path(path, default_source=default_source)
    if target is None:
        return {
            "ok": False,
            "error": (
                "No target folder found. Usage: /doctor /path/to/project "
                "[fix=true] [compact=true] [dry_run=true] [training_ready=true]"
            ),
        }
    try:
        resolved = _enforce_path_policy(
            target,
            write=bool((fix or compact) and not dry_run),
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        report = run_project_doctor(
            resolved,
            fix=bool(fix),
            compact=bool(compact),
            dry_run=bool(dry_run),
            training_ready=bool(training_ready),
        )
    except (PermissionError, AnnotationStoreError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "report": report.to_dict(),
        "summary_text": report.format_text(),
    }


def run_chat_compact_slash_tool(
    *,
    path: str = "",
    dry_run: bool = True,
    salvage_corrupt: bool = False,
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    target = _resolve_target_path(path, default_source=default_source)
    if target is None:
        return {
            "ok": False,
            "error": "No target folder found. Usage: /compact /path/to/results [apply=true] [salvage_corrupt=true]",
        }
    try:
        resolved = _enforce_path_policy(
            target,
            write=not bool(dry_run),
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        results = compact_annotation_stores(
            resolved,
            dry_run=bool(dry_run),
            salvage_corrupt=bool(salvage_corrupt),
        )
    except (PermissionError, AnnotationStoreError, FileNotFoundError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "results": [item.to_dict() for item in results],
        "summary_text": format_compaction_results(results),
    }


def run_chat_diff_slash_tool(
    *,
    run_a: str = "",
    run_b: str = "",
    iou_threshold: float = 0.5,
    top_k: int = 25,
    labels: str = "",
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    path_a = _resolve_target_path(run_a, default_source=default_source)
    path_b = _resolve_target_path(run_b, default_source=None)
    if path_a is None or path_b is None:
        return {
            "ok": False,
            "error": "Usage: /diff <run_a> <run_b> [iou=0.5] [top_k=25] [labels=mouse,nose]",
        }
    label_list = (
        [tok.strip() for tok in str(labels).split(",") if tok.strip()]
        if str(labels or "").strip()
        else None
    )
    try:
        res_a = _enforce_path_policy(
            path_a,
            write=False,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        res_b = _enforce_path_policy(
            path_b,
            write=False,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        report = diff_annotation_runs(
            res_a,
            res_b,
            iou_threshold=float(iou_threshold),
            top_k=max(1, int(top_k)),
            labels=label_list,
        )
    except (PermissionError, AnnotationStoreError, FileNotFoundError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "report": report.to_dict(),
        "summary_text": report.format_text(),
    }


def run_chat_materialize_slash_tool(
    *,
    source: str = "",
    direction: str = "to-json",
    output: str = "",
    overwrite: bool = False,
    dry_run: bool = True,
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    src = _resolve_target_path(source, default_source=default_source)
    if src is None:
        return {
            "ok": False,
            "error": (
                "No source folder found. Usage: /materialize /path/to/results "
                "[--to-json|--to-ndjson] [output=/path/to/out] [--apply] [--overwrite]"
            ),
        }
    out_raw = _normalize_workspace_alias(output)
    out_path = Path(out_raw).expanduser() if out_raw else None
    try:
        res_src = _enforce_path_policy(
            src,
            write=bool((not dry_run) and out_path is None),
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        res_out = (
            _enforce_path_policy(
                out_path,
                write=not bool(dry_run),
                allowed_dir=allowed_dir,
                allowed_read_roots=allowed_read_roots,
            )
            if out_path is not None
            else None
        )
        result = materialize_annotation_store(
            res_src,
            direction=str(direction or "to-json"),
            output_path=res_out,
            overwrite=bool(overwrite),
            dry_run=bool(dry_run),
        )
    except (
        PermissionError,
        AnnotationStoreError,
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "result": result.to_dict(),
        "summary_text": format_materialize_result(result),
    }


def run_chat_merge_slash_tool(
    *,
    run_a: str = "",
    run_b: str = "",
    output: str = "",
    strategy: str = "prefer-a",
    output_format: str = "auto",
    labels: str = "",
    dry_run: bool = True,
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    path_a = _resolve_target_path(run_a, default_source=default_source)
    path_b = _resolve_target_path(run_b, default_source=None)
    out_raw = _normalize_workspace_alias(output)
    out_path = Path(out_raw).expanduser() if out_raw else None
    if path_a is None or path_b is None or out_path is None:
        return {
            "ok": False,
            "error": (
                "Usage: /merge <run_a> <run_b> output=<path> "
                "[strategy=prefer-a|prefer-b|union] [format=ndjson|json] [--apply]"
            ),
        }
    label_list = (
        [tok.strip() for tok in str(labels).split(",") if tok.strip()]
        if str(labels or "").strip()
        else None
    )
    try:
        res_a = _enforce_path_policy(
            path_a,
            write=False,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        res_b = _enforce_path_policy(
            path_b,
            write=False,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        res_out = _enforce_path_policy(
            out_path,
            write=not bool(dry_run),
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        result = merge_annotation_runs(
            res_a,
            res_b,
            res_out,
            strategy=str(strategy or "prefer-a"),
            output_format=str(output_format or "auto"),
            labels=label_list,
            dry_run=bool(dry_run),
        )
    except (
        PermissionError,
        AnnotationStoreError,
        FileNotFoundError,
        ValueError,
        OSError,
    ) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "result": result.to_dict(),
        "summary_text": format_merge_result(result),
    }
