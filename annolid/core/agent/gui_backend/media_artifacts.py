"""Extract newly generated image and video artifacts from Annolid Bot tool outputs."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence
from urllib.parse import unquote, urlparse

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_VIDEO_EXTS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"})
_ALL_MEDIA_EXTS = _IMAGE_EXTS | _VIDEO_EXTS

# Tools whose outputs represent generated, rendered, or captured media that
# should be displayed inline in chat and auto-loaded onto the Annolid canvas.
_AUTO_LOAD_MEDIA_TOOLS = frozenset(
    {
        "gui_generate_image",
        "gui_open_image",
        "gui_open_video",
        "annolid_explainer_video",
        "annolid_tutorial_video",
        "annolid_video_studio",
        "video_ffmpeg_process",
        "video_segment_frame_grid",
        "video_sample_frames",
        "camera_snapshot",
        "gui_check_stream_source",
        "gui_web_capture_screenshot",
    }
)

# Pure read/inspection tools whose returned file paths should NOT trigger
# auto-display or auto-loading of unrelated input files.
_SKIP_TOOL_NAMES = frozenset(
    {
        "read_file",
        "list_dir",
        "code_search",
        "code_explain",
        "video_info",
        "gui_context",
        "gui_shared_image_path",
        "gui_list_pdfs",
        "gui_list_logs",
        "gui_list_log_files",
        "annolid_dataset_inspect",
        "memory_search",
        "memory_get",
    }
)

_MEDIA_KEYS = frozenset(
    {
        "image_path",
        "video_path",
        "output_path",
        "output_video",
        "output_image",
        "mp4_path",
        "rendered_video",
        "snapshot_path",
        "snapshot_path_intercepted",
        "grid_path",
        "preview_path",
        "contact_sheet_path",
        "still_path",
        "thumbnail_path",
        "poster_path",
        "plot_path",
        "figure_path",
        "file_path",
        "path",
        "images",
        "videos",
        "paths",
        "artifacts",
        "files",
        "outputs",
        "contact_sheets",
        "stills",
    }
)

_PATH_TOKEN_RE = re.compile(
    r"""(?:`([^`\n]+)`|"([^"\n]+)"|'([^'\n]+)'|((?:file://|/|~\/|[A-Za-z]:\\)[^\s<>\]\[)'"`]+))"""
)


def classify_media_kind(path: Path | str) -> str:
    ext = Path(str(path or "")).suffix.lower()
    if ext in _IMAGE_EXTS:
        return "image"
    if ext in _VIDEO_EXTS:
        return "video"
    return ""


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _resolve_existing_media_path(
    raw: str,
    *,
    workspace: Optional[Path],
    allowed_roots: Sequence[Path],
) -> Optional[Path]:
    text = str(raw or "").strip().strip(".,;:!?)")
    if not text or len(text) > 1024:
        return None
    if text.lower().startswith("file://"):
        parsed = urlparse(text)
        if parsed.scheme.lower() != "file":
            return None
        text = unquote(parsed.path or "")
    elif "://" in text:
        return None
    if not classify_media_kind(text):
        return None
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        if workspace is None:
            return None
        candidate = workspace / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.exists() or not resolved.is_file():
        return None
    if allowed_roots and not any(
        _is_within_root(resolved, root) for root in allowed_roots
    ):
        return None
    return resolved


def _walk_payload_for_media(
    obj: Any,
    *,
    key_hint: str = "",
) -> Iterable[str]:
    if isinstance(obj, str):
        if key_hint in _MEDIA_KEYS and classify_media_kind(obj):
            yield obj
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            k_norm = str(k or "").strip().lower()
            if isinstance(v, str):
                if k_norm in _MEDIA_KEYS and classify_media_kind(v):
                    yield v
            elif isinstance(v, (Mapping, list, tuple)):
                yield from _walk_payload_for_media(v, key_hint=k_norm)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            if isinstance(item, str):
                if classify_media_kind(item):
                    yield item
            elif isinstance(item, (Mapping, list, tuple)):
                yield from _walk_payload_for_media(item, key_hint=key_hint)


def _extract_paths_from_text(text: str) -> List[str]:
    found: List[str] = []
    for match in _PATH_TOKEN_RE.finditer(str(text or "")):
        raw = next((g for g in match.groups() if g), "")
        if raw and classify_media_kind(raw):
            found.append(raw)
    return found


_TEMP_SNAPSHOT_PREFIXES = ("annolid_canvas_", "annolid_window_")


def _is_internal_temp_snapshot(path: Path, tempdir: Path) -> bool:
    if not _is_within_root(path, tempdir):
        return False
    name = path.name.lower()
    return any(name.startswith(prefix) for prefix in _TEMP_SNAPSHOT_PREFIXES)


def _default_agent_artifact_roots() -> List[Path]:
    """Return trusted artifact directories used by external CLI runtimes (e.g. agy)."""
    roots: List[Path] = []
    home = Path.home()
    for candidate in (
        home / ".gemini" / "antigravity-cli" / "brain",
        home / ".gemini" / "antigravity" / "brain",
    ):
        try:
            expanded = candidate.expanduser()
            if expanded.exists():
                roots.append(expanded.resolve())
        except OSError:
            continue
    return roots


def extract_generated_media_from_tool_runs(
    tool_runs: Sequence[Any],
    *,
    final_text: str = "",
    workspace: Optional[Path | str] = None,
    allowed_read_roots: Sequence[str | Path] = (),
    exclude_paths: Sequence[str | Path] = (),
    extra_media_paths: Sequence[str | Path] = (),
    turn_started_at: Optional[float] = None,
    max_items: int = 8,
) -> List[Dict[str, Any]]:
    """Extract existing generated image/video artifacts from tool runs and final text."""
    ws = Path(workspace).expanduser().resolve() if workspace else None
    tempdir = Path(tempfile.gettempdir()).resolve()
    brain_roots = _default_agent_artifact_roots()
    allowed_roots: List[Path] = [tempdir, *brain_roots]
    if ws is not None:
        allowed_roots.append(ws)
    for root in allowed_read_roots or ():
        root_text = str(root or "").strip()
        if root_text:
            allowed_roots.append(Path(root_text).expanduser().resolve())

    excluded_resolved: set[str] = set()
    for raw_excl in exclude_paths or ():
        excl_text = str(raw_excl or "").strip()
        if not excl_text:
            continue
        try:
            excluded_resolved.add(str(Path(excl_text).expanduser().resolve()))
        except OSError:
            continue

    items: List[Dict[str, Any]] = []
    seen: set[str] = set()

    def _is_fresh_for_turn(resolved: Path) -> bool:
        if turn_started_at is None:
            return True
        try:
            return float(resolved.stat().st_mtime) >= float(turn_started_at) - 2.0
        except OSError:
            return False

    def _add_candidate(
        raw_path: str,
        *,
        source_tool: str,
        auto_load: bool,
        require_fresh: bool = False,
    ) -> None:
        if len(items) >= max_items:
            return
        resolved = _resolve_existing_media_path(
            raw_path,
            workspace=ws,
            allowed_roots=allowed_roots,
        )
        if resolved is None:
            return
        if _is_internal_temp_snapshot(resolved, tempdir):
            return
        key = str(resolved)
        if key in seen or key in excluded_resolved:
            return
        if require_fresh and not _is_fresh_for_turn(resolved):
            return
        kind = classify_media_kind(resolved)
        if not kind:
            return
        seen.add(key)
        items.append(
            {
                "path": key,
                "kind": kind,
                "label": resolved.name,
                "source_tool": source_tool,
                "auto_load": bool(auto_load),
            }
        )

    for run in tool_runs or ():
        tool_name = str(getattr(run, "name", "") or "").strip().lower()
        if not tool_name or tool_name in _SKIP_TOOL_NAMES:
            continue
        is_explicit_media_tool = tool_name in _AUTO_LOAD_MEDIA_TOOLS
        auto_load = is_explicit_media_tool
        require_fresh = not is_explicit_media_tool
        raw_result = getattr(run, "result", "")
        parsed: Any = None
        if isinstance(raw_result, (dict, list)):
            parsed = raw_result
        elif isinstance(raw_result, str) and raw_result.strip():
            stripped = raw_result.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    parsed = None
        if parsed is not None:
            if isinstance(parsed, Mapping) and parsed.get("ok") is False:
                continue
            for cand in _walk_payload_for_media(parsed):
                _add_candidate(
                    cand,
                    source_tool=tool_name,
                    auto_load=auto_load,
                    require_fresh=require_fresh,
                )
        elif isinstance(raw_result, str) and raw_result.strip():
            for cand in _extract_paths_from_text(raw_result):
                _add_candidate(
                    cand,
                    source_tool=tool_name,
                    auto_load=auto_load,
                    require_fresh=require_fresh,
                )

    # Capture explicit artifacts reported by external CLI runtimes (e.g. Antigravity CLI).
    for raw_extra in extra_media_paths or ():
        extra_str = str(raw_extra or "").strip()
        if not extra_str:
            continue
        _add_candidate(
            extra_str,
            source_tool="cli_runtime",
            auto_load=True,
            require_fresh=False,
        )

    # Also capture explicit generated media paths cited in final_text (e.g., from exec/scripts/CLI).
    if final_text and len(items) < max_items:
        has_mutating_or_exec_tool = any(
            str(getattr(r, "name", "") or "").strip().lower() not in _SKIP_TOOL_NAMES
            for r in (tool_runs or ())
        )
        for cand in _extract_paths_from_text(final_text):
            resolved = _resolve_existing_media_path(
                cand, workspace=ws, allowed_roots=allowed_roots
            )
            if resolved is None or _is_internal_temp_snapshot(resolved, tempdir):
                continue
            in_generated_dir = (
                "generated_media" in resolved.parts
                or ("videos" in resolved.parts and "output" in resolved.parts)
                or any(_is_within_root(resolved, br) for br in brain_roots)
            )
            is_fresh_turn_artifact = turn_started_at is not None and _is_fresh_for_turn(
                resolved
            )
            if has_mutating_or_exec_tool or in_generated_dir or is_fresh_turn_artifact:
                _add_candidate(
                    str(resolved),
                    source_tool="assistant",
                    auto_load=bool(
                        in_generated_dir
                        or has_mutating_or_exec_tool
                        or is_fresh_turn_artifact
                    ),
                    require_fresh=not in_generated_dir,
                )

    return items


def select_primary_media_for_canvas(
    items: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Choose the best newly generated media item to load onto the canvas automatically."""
    candidates = [dict(item) for item in (items or ()) if item.get("auto_load")]
    if not candidates:
        return None
    # Prefer final video (e.g., rendered explainer/tutorial MP4) over preview stills.
    for item in candidates:
        if item.get("kind") == "video":
            return item
    return candidates[0]


__all__ = [
    "classify_media_kind",
    "extract_generated_media_from_tool_runs",
    "select_primary_media_for_canvas",
]
