from __future__ import annotations

import contextlib
from contextvars import ContextVar, Token
import html
import os
import re
from pathlib import Path
from typing import Sequence
from urllib.parse import urlparse

_TURN_TOOL_CONTEXT: ContextVar[tuple[str, str] | None] = ContextVar(
    "annolid_turn_tool_context",
    default=None,
)


def get_turn_tool_context() -> tuple[str, str] | None:
    return _TURN_TOOL_CONTEXT.get()


def set_turn_tool_context(channel: str, chat_id: str) -> Token[tuple[str, str] | None]:
    return _TURN_TOOL_CONTEXT.set((str(channel or ""), str(chat_id or "")))


def reset_turn_tool_context(token: Token[tuple[str, str] | None]) -> None:
    _TURN_TOOL_CONTEXT.reset(token)


WORKSPACE_BOUNDARY_NOTE = (
    " This is a hard policy boundary, not a transient failure; do not retry "
    "with shell tricks, symlinks, base64 piping, alternative tools, or "
    "working_dir overrides. If the resource is genuinely required, ask the "
    "user how to proceed."
)


def _normalize_workspace_alias_path(path: str) -> str:
    raw = str(path or "").strip()
    if not raw:
        return raw
    normalized = raw.replace("\\", "/")
    home_workspace_prefix = str((Path.home() / ".annolid" / "workspace")).replace(
        "\\", "/"
    )

    if normalized.startswith(".annolid/workspace/"):
        return str(Path.home() / normalized)
    if normalized.startswith("./.annolid/workspace/"):
        return str(Path.home() / normalized[2:])
    if "/.annolid/workspace/" in normalized and not normalized.startswith(
        home_workspace_prefix
    ):
        suffix = normalized.split("/.annolid/workspace/", 1)[1]
        return str(Path.home() / ".annolid" / "workspace" / suffix)
    return raw


def _resolve_path(path: str, allowed_dir: Path | None = None) -> Path:
    resolved = Path(path).expanduser().resolve()
    if allowed_dir and not _is_within_root(resolved, Path(allowed_dir).resolve()):
        raise PermissionError(
            f"Path {path} is outside allowed directory {allowed_dir}."
            f"{WORKSPACE_BOUNDARY_NOTE}"
        )
    return resolved


def _normalize_allowed_read_roots(
    allowed_dir: Path | None, allowed_read_roots: Sequence[str | Path] | None
) -> tuple[Path, ...]:
    roots: list[Path] = []
    if allowed_dir is not None:
        roots.append(Path(allowed_dir).expanduser().resolve())
    if allowed_read_roots:
        for raw in allowed_read_roots:
            text = str(raw).strip()
            if not text:
                continue
            with contextlib.suppress(Exception):
                candidate = Path(text).expanduser().resolve()
                if candidate not in roots:
                    roots.append(candidate)
    return tuple(roots)


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_read_path(
    path: str,
    *,
    allowed_dir: Path | None = None,
    allowed_read_roots: Sequence[str | Path] | None = None,
) -> Path:
    roots = _normalize_allowed_read_roots(allowed_dir, allowed_read_roots)
    direct = Path(str(path or "").strip()).expanduser().resolve()
    if roots and any(_is_within_root(direct, root) for root in roots):
        return direct
    normalized_path = _normalize_workspace_alias_path(path)
    resolved = Path(normalized_path).expanduser().resolve()
    if roots and not any(_is_within_root(resolved, root) for root in roots):
        allowed = ", ".join(str(root) for root in roots)
        raise PermissionError(
            f"Path {path} is outside allowed read roots: [{allowed}]."
            f"{WORKSPACE_BOUNDARY_NOTE}"
        )
    return resolved


def _resolve_write_path(path: str, *, allowed_dir: Path | None = None) -> Path:
    resolved = Path(path).expanduser().resolve()
    if allowed_dir is not None and not _is_within_root(
        resolved, Path(allowed_dir).expanduser().resolve()
    ):
        raise PermissionError(
            f"Path {path} is outside allowed directory {allowed_dir}."
            f"{WORKSPACE_BOUNDARY_NOTE}"
        )
    return resolved


def _resolve_input_path(
    value: str,
    *,
    allowed_dir: Path | None,
    allowed_read_roots: Sequence[str | Path] | None,
    required: bool = True,
) -> str:
    text = str(value or "").strip()
    if not text:
        if required:
            raise ValueError("A non-empty path is required.")
        return ""
    resolved = _resolve_read_path(
        text,
        allowed_dir=allowed_dir,
        allowed_read_roots=allowed_read_roots,
    )
    if required and not resolved.exists():
        raise FileNotFoundError(f"Path not found: {text}")
    return str(resolved)


def _resolve_weights_arg(
    value: str,
    *,
    allowed_dir: Path | None,
    allowed_read_roots: Sequence[str | Path] | None,
    working_dir: Path | None = None,
    required: bool = False,
    required_message: str = "Weights are required.",
) -> str:
    text = str(value or "").strip()
    if not text:
        if required:
            raise ValueError(required_message)
        return ""
    looks_like_path = any(sep in text for sep in ("/", "\\")) or text.startswith(
        (".", "~")
    )
    if not looks_like_path:
        base_dir = (working_dir or Path.cwd()).resolve()
        cwd_cand = base_dir / text
        if not (cwd_cand.exists() or cwd_cand.is_symlink()):
            from annolid.yolo.runtime import _looks_like_ultralytics_asset_weight

            if allowed_dir is None or _looks_like_ultralytics_asset_weight(text):
                return text
        if working_dir is not None and not Path(text).is_absolute():
            text = str(cwd_cand)
    resolved = _resolve_read_path(
        text,
        allowed_dir=allowed_dir,
        allowed_read_roots=allowed_read_roots,
    )
    if not resolved.exists():
        raise FileNotFoundError(f"Weights path not found: {text}")
    return str(resolved)


def _sanitize_filename_stem(base_name: str, *, default: str = "report") -> str:
    raw = str(base_name or "").strip()
    if not raw:
        return default
    if "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(
            "report_basename must be a plain filename stem without path separators or '..'."
        )
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("._")
    if not cleaned:
        raise ValueError("report_basename must contain alphanumeric characters.")
    return cleaned


def _iter_text_files(root: Path, *, include_hidden: bool = False) -> Sequence[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        if not include_hidden:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for filename in filenames:
            if not include_hidden and filename.startswith("."):
                continue
            files.append(Path(dirpath) / filename)
    return files


def _is_probably_text_file(path: Path, *, probe_bytes: int = 2048) -> bool:
    try:
        with path.open("rb") as fh:
            data = fh.read(max(0, int(probe_bytes)))
    except Exception:
        return False
    if not data:
        return True
    if b"\x00" in data:
        return False
    return True


def _strip_tags(text: str) -> str:
    text = re.sub(
        r"<(script|style|noscript|template|svg)\b[\s\S]*?</\1>",
        "",
        text,
        flags=re.I,
    )
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(("script", "style", "noscript", "template", "svg")):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
    except ImportError:
        text = re.sub(r"<[^>]+>", "", text)
    return html.unescape(text).strip()


def _normalize(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _validate_url(url: str) -> tuple[bool, str]:
    try:
        p = urlparse(url)
        if p.scheme not in ("http", "https"):
            return False, f"Only http/https allowed, got '{p.scheme or 'none'}'"
        if not p.netloc:
            return False, "Missing domain"
        return True, ""
    except Exception as exc:
        return False, str(exc)
