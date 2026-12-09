"""Service facade for chat slash commands /doctor, /compact, and /diff."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from annolid.infrastructure import AnnotationStoreError
from annolid.services.annotation_ops import (
    compact_annotation_stores,
    create_annotation_snapshot,
    diff_annotation_runs,
    format_compaction_results,
    format_materialize_result,
    format_merge_result,
    format_restore_result,
    format_snapshot_result,
    materialize_annotation_store,
    merge_annotation_runs,
    restore_annotation_snapshot,
)
from annolid.services.dataset_split import (
    format_split_result,
    split_dataset_by_group,
)
from annolid.services.project_doctor import run_project_doctor

__all__ = [
    "run_chat_compact_slash_tool",
    "run_chat_diff_slash_tool",
    "run_chat_doctor_slash_tool",
    "run_chat_materialize_slash_tool",
    "run_chat_merge_slash_tool",
    "run_chat_snapshot_slash_tool",
    "run_chat_split_slash_tool",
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


def _effective_read_roots(
    allowed_dir: Optional[Path],
    allowed_read_roots: Optional[Sequence[str | Path]],
) -> Optional[list[Path]]:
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
            allowed_read_roots=_effective_read_roots(allowed_dir, allowed_read_roots),
        )
    except (PermissionError, AnnotationStoreError, ValueError, OSError) as exc:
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


def run_chat_snapshot_slash_tool(
    *,
    action: str = "create",
    source: str = "",
    output: str = "",
    recursive: bool = True,
    overwrite: bool = False,
    dry_run: bool = True,
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    import zipfile

    normalized_action = str(action or "create").strip().lower()
    if normalized_action not in {"create", "restore"}:
        return {
            "ok": False,
            "error": (
                f"Unsupported snapshot action {normalized_action!r}. "
                "Use '/snapshot [source] [output=/path/to/snap.zip] [--apply]' or "
                "'/snapshot restore <archive.zip> output=/path/to/dest [--overwrite] [--apply]'."
            ),
        }

    if normalized_action == "create":
        src = _resolve_target_path(source, default_source=default_source)
        if src is None:
            return {
                "ok": False,
                "error": (
                    "No source path found. Usage: /snapshot /path/to/project "
                    "[output=/path/to/backup.zip] [--apply]"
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
            result = create_annotation_snapshot(
                res_src,
                output_path=res_out,
                recursive=bool(recursive),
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
            "action": "create",
            "result": result.to_dict(),
            "summary_text": format_snapshot_result(result),
        }

    # normalized_action == "restore"
    archive_path = _resolve_target_path(source, default_source=None)
    out_raw = _normalize_workspace_alias(output)
    dest_path = (
        Path(out_raw).expanduser()
        if out_raw
        else (Path(default_source).expanduser() if default_source is not None else None)
    )
    if archive_path is None or dest_path is None:
        return {
            "ok": False,
            "error": (
                "Usage: /snapshot restore <archive.zip> output=/path/to/dest "
                "[--overwrite] [--apply]"
            ),
        }
    try:
        res_archive = _enforce_path_policy(
            archive_path,
            write=False,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        res_dest = _enforce_path_policy(
            dest_path,
            write=True,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        restore_res = restore_annotation_snapshot(
            res_archive,
            res_dest,
            overwrite=bool(overwrite),
            dry_run=bool(dry_run),
            backup=True,
            verify_checksums=True,
        )
    except (
        PermissionError,
        AnnotationStoreError,
        FileNotFoundError,
        ValueError,
        OSError,
        zipfile.BadZipFile,
    ) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "action": "restore",
        "result": restore_res.to_dict(),
        "summary_text": format_restore_result(restore_res),
    }


def run_chat_split_slash_tool(
    *,
    source: str = "",
    output: str = "",
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
    link_mode: str = "copy",
    group_regex: str = "",
    dry_run: bool = True,
    default_source: Optional[Path] = None,
    allowed_dir: Optional[Path] = None,
    allowed_read_roots: Optional[Sequence[str | Path]] = None,
) -> Dict[str, Any]:
    src = _resolve_target_path(source, default_source=default_source)
    out_raw = _normalize_workspace_alias(output)
    out_path = Path(out_raw).expanduser() if out_raw else None
    if src is None or out_path is None:
        return {
            "ok": False,
            "error": (
                "Usage: /split <source> output=<dest_dir> "
                "[val_ratio=0.2] [test_ratio=0.0] [seed=42] "
                "[mode=copy|hardlink|symlink] [group_regex=<pattern>] [--apply]"
            ),
        }
    try:
        res_src = _enforce_path_policy(
            src,
            write=False,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        res_out = _enforce_path_policy(
            out_path,
            write=True,
            allowed_dir=allowed_dir,
            allowed_read_roots=allowed_read_roots,
        )
        result = split_dataset_by_group(
            res_src,
            res_out,
            val_ratio=float(val_ratio),
            test_ratio=float(test_ratio),
            seed=int(seed),
            link_mode=str(link_mode or "copy"),
            dry_run=bool(dry_run),
            group_regex=str(group_regex or "").strip() or None,
            allowed_read_roots=_effective_read_roots(allowed_dir, allowed_read_roots),
        )
    except (PermissionError, FileNotFoundError, ValueError, OSError) as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "result": result.to_dict(),
        "summary_text": format_split_result(result),
    }
