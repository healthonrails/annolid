"""Persistence and state-normalization helpers for PDF reader user state."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from qtpy import QtCore

from annolid.services.speech_highlighting import parse_keywords
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger


STATE_VERSION = 1
MAX_READING_LOG_ENTRIES = 600


def pdf_state_key(pdf_path: Path) -> str:
    try:
        resolved = str(pdf_path.expanduser().resolve())
    except (OSError, RuntimeError, ValueError):
        resolved = str(pdf_path)
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()
    return digest[:32]


def pdf_state_dir() -> Path:
    root = ""
    try:
        root = str(
            QtCore.QStandardPaths.writableLocation(
                QtCore.QStandardPaths.AppDataLocation
            )
        )
    except (AttributeError, RuntimeError, TypeError) as exc:
        logger.debug("Failed resolving QStandardPaths AppDataLocation: %s", exc)
        root = ""
    if not root:
        root = str(Path.home() / ".annolid")
    base = Path(root) / "pdf_states"
    try:
        base.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.debug("Failed creating PDF state directory %s: %s", base, exc)
    return base


def pdf_state_path(pdf_path: Path) -> Path:
    return pdf_state_dir() / f"{pdf_state_key(pdf_path)}.json"


def load_pdf_state(pdf_path: Path) -> Dict[str, Any]:
    path = pdf_state_path(pdf_path)
    if not path.exists():
        return {}
    try:
        data = path.read_text(encoding="utf-8")
        obj = json.loads(data)
        if isinstance(obj, dict):
            return obj
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        logger.debug("Failed to load PDF state %s: %s", path, exc)
    return {}


def save_pdf_state(pdf_path: Path, state: Dict[str, Any]) -> None:
    path = pdf_state_path(pdf_path)
    payload = dict(state or {})
    payload.setdefault("version", STATE_VERSION)
    payload.setdefault("updatedAt", time.time())
    try:
        payload.setdefault("pdf", {})
        pdf_meta = payload.get("pdf")
        if isinstance(pdf_meta, dict):
            try:
                stat = pdf_path.stat()
                pdf_meta.setdefault("path", str(pdf_path))
                pdf_meta.setdefault("size", int(stat.st_size))
                pdf_meta.setdefault("mtime", float(stat.st_mtime))
            except OSError:
                pdf_meta.setdefault("path", str(pdf_path))
    except (OSError, TypeError, ValueError) as exc:
        logger.debug("Failed populating PDF state metadata for %s: %s", pdf_path, exc)

    try:
        atomic_write_json(path, payload, indent=2, ensure_ascii=False)
    except (OSError, TypeError, ValueError) as exc:
        logger.debug("Failed to save PDF state %s: %s", path, exc)


def delete_pdf_state(pdf_path: Path) -> None:
    path = pdf_state_path(pdf_path)
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.debug("Failed to delete PDF state %s: %s", path, exc)


def deep_merge_pdf_state(
    dst: dict[str, object], src: dict[str, object]
) -> dict[str, object]:
    for key, value in (src or {}).items():
        if (
            isinstance(value, dict)
            and isinstance(dst.get(key), dict)
            and dst.get(key) is not None
        ):
            dst[key] = deep_merge_pdf_state(  # type: ignore[arg-type]
                dict(dst.get(key) or {}),  # type: ignore[arg-type]
                dict(value),
            )
        else:
            dst[key] = value  # type: ignore[assignment]
    return dst


def extract_reading_position(
    state: object, *, page_count: int | None = None
) -> tuple[int, int, Optional[float]]:
    """Extract normalized `(page_index, rotation_deg, zoom_factor)` from saved state."""
    root = state if isinstance(state, dict) else {}
    reading = root.get("reading") if isinstance(root.get("reading"), dict) else {}

    try:
        page = reading.get("page", 0)
        page_index = 0 if page is None else int(page)
    except (TypeError, ValueError):
        page_index = 0

    try:
        rotation = int(reading.get("rotation", 0) or 0) % 360
    except (TypeError, ValueError):
        rotation = 0

    zoom = reading.get("zoom", None)
    zoom_factor: Optional[float] = None
    try:
        if zoom is not None:
            zoom_factor = max(0.5, min(3.0, float(zoom)))
    except (TypeError, ValueError):
        zoom_factor = None

    if page_count is not None:
        try:
            page_index = max(0, min(page_index, int(page_count) - 1))
        except (TypeError, ValueError):
            page_index = max(0, page_index)
    return page_index, rotation, zoom_factor


def build_keyword_highlight_state_update(
    keywords: Sequence[str], *, enabled: bool, auto_keywords: bool
) -> dict[str, object]:
    return {
        "speechKeywords": {
            "keywords": list(keywords),
            "enabled": bool(enabled),
            "autoKeywords": bool(auto_keywords),
        }
    }


def extract_keyword_highlight_state(
    state: object,
    *,
    current_keywords: Sequence[str] = (),
    current_enabled: bool = True,
    current_auto: bool = False,
) -> tuple[list[str], bool, bool]:
    keywords = list(current_keywords)
    enabled = bool(current_enabled)
    auto_enabled = bool(current_auto)
    root = state if isinstance(state, dict) else {}
    kw_state = root.get("speechKeywords")
    if isinstance(kw_state, dict):
        keywords = parse_keywords(kw_state.get("keywords") or [])
        if "enabled" in kw_state:
            enabled = bool(kw_state.get("enabled"))
        if "autoKeywords" in kw_state:
            auto_enabled = bool(kw_state.get("autoKeywords"))
    return keywords, enabled, auto_enabled


def normalize_reading_log_entries(
    entries: object, *, limit: int = MAX_READING_LOG_ENTRIES
) -> list[dict[str, object]]:
    if not isinstance(entries, list):
        return []
    return [entry for entry in entries if isinstance(entry, dict)][: max(0, int(limit))]


def normalize_reading_log_event(
    event: dict[str, object],
    *,
    default_page_num: int = 0,
    now: float | None = None,
) -> dict[str, object]:
    payload = dict(event or {})
    payload.setdefault("id", "evt:" + uuid.uuid4().hex)
    payload.setdefault("ts", float(time.time() if now is None else now))
    if "pageNum" not in payload:
        try:
            payload["pageNum"] = int(default_page_num)
        except (TypeError, ValueError):
            payload["pageNum"] = 0
    else:
        try:
            payload["pageNum"] = int(payload.get("pageNum") or 0)
        except (TypeError, ValueError) as exc:
            logger.debug("Invalid pageNum in PDF reading log event: %s", exc)
    if "offsetFrac" not in payload:
        payload["offsetFrac"] = 0.0
    else:
        try:
            payload["offsetFrac"] = float(payload.get("offsetFrac") or 0.0)
        except (TypeError, ValueError) as exc:
            logger.debug("Invalid offsetFrac in PDF reading log event: %s", exc)
    return payload


def build_reading_stopped_update(
    *,
    page_num: int,
    offset_frac: float,
    snippet: str = "",
    now: float | None = None,
) -> dict[str, object]:
    clamped_offset = max(0.0, min(1.0, float(offset_frac or 0.0)))
    return {
        "readingStopped": {
            "pageNum": int(page_num),
            "offsetFrac": clamped_offset,
            "ts": float(time.time() if now is None else now),
            "snippet": str(snippet or ""),
        }
    }


def extract_stopped_reading_anchor(
    state: object, *, fallback_page_num: int, fallback_offset: float
) -> tuple[int, float]:
    page_num = int(fallback_page_num)
    offset = float(fallback_offset)
    root = state if isinstance(state, dict) else {}
    stopped = root.get("readingStopped")
    if isinstance(stopped, dict):
        try:
            page_num = int(stopped.get("pageNum") or page_num)
            offset = float(stopped.get("offsetFrac") or offset)
        except (TypeError, ValueError) as exc:
            logger.debug("Invalid readingStopped anchor in PDF user state: %s", exc)
    return page_num, offset


def merge_incoming_pdf_user_state(
    payload: object,
    *,
    expected_pdf_key: str,
    existing_state: object,
    reading_log: Sequence[dict[str, object]],
    log_limit: int = MAX_READING_LOG_ENTRIES,
) -> tuple[dict[str, object], list[dict[str, object]]] | None:
    if not isinstance(payload, dict):
        return None
    pdf_key = payload.get("pdfKey")
    if pdf_key and str(pdf_key) != (expected_pdf_key or ""):
        return None
    state = payload.get("state", payload)
    if not isinstance(state, dict):
        return None
    merged = dict(state)
    current_state = existing_state if isinstance(existing_state, dict) else {}
    if "log" not in merged and reading_log:
        merged["log"] = list(reading_log)
    if "speechKeywords" not in merged and "speechKeywords" in current_state:
        merged["speechKeywords"] = current_state.get("speechKeywords")
    if "readingStopped" not in merged and "readingStopped" in current_state:
        merged["readingStopped"] = current_state.get("readingStopped")
    incoming_log = merged.get("log")
    if isinstance(incoming_log, list):
        next_log = normalize_reading_log_entries(incoming_log, limit=log_limit)
    else:
        next_log = list(reading_log)
    return merged, next_log


def _bookmark_page_num(entry: object) -> int:
    if not isinstance(entry, dict):
        return 0
    if "pageNum" in entry and entry.get("pageNum") is not None:
        return int(entry.get("pageNum") or 0)
    raw_page = entry.get("page", -1)
    return int(raw_page) + 1 if raw_page is not None else 0


def toggle_page_bookmark(
    state: object, page_num: int, *, now: float | None = None
) -> tuple[list[dict[str, object]], bool]:
    """Toggle a page bookmark in `state` and return `(sorted_bookmarks, added)`."""
    target_page = int(page_num)
    root = state if isinstance(state, dict) else {}
    raw_bookmarks = (
        list(root.get("bookmarks")) if isinstance(root.get("bookmarks"), list) else []
    )
    existing = -1
    for idx, entry in enumerate(raw_bookmarks):
        try:
            if isinstance(entry, dict) and _bookmark_page_num(entry) == target_page:
                existing = idx
                break
        except (TypeError, ValueError):
            continue

    if existing >= 0:
        raw_bookmarks.pop(existing)
        added = False
    else:
        raw_bookmarks.append(
            {
                "pageNum": target_page,
                "page": max(0, target_page - 1),
                "title": f"Page {target_page}",
                "createdAt": float(time.time() if now is None else now),
            }
        )
        added = True

    def _sort_key(entry: object) -> int:
        try:
            return int(entry.get("pageNum", 0)) if isinstance(entry, dict) else 0
        except (TypeError, ValueError):
            return 0

    raw_bookmarks.sort(key=_sort_key)
    return raw_bookmarks, added


def build_note_entry(
    *,
    page_num: int,
    text: str,
    snippet: str = "",
    offset_frac: float = 0.0,
    note_id: str | None = None,
    now: float | None = None,
    max_snippet_len: int = 400,
    max_text_len: int | None = None,
) -> dict[str, object]:
    ts = float(time.time() if now is None else now)
    body = str(text or "")
    if max_text_len is not None and len(body) > max_text_len:
        body = body[: max(0, max_text_len - 3)] + "…"
    page = int(page_num)
    return {
        "id": note_id or ("note:" + uuid.uuid4().hex),
        "pageNum": page,
        "page": max(0, page - 1),
        "offsetFrac": max(0.0, min(1.0, float(offset_frac or 0.0))),
        "snippet": str(snippet or "")[: max(0, int(max_snippet_len))],
        "text": body,
        "createdAt": ts,
        "updatedAt": ts,
    }


def prepend_pdf_note(
    state: object, note_entry: dict[str, object]
) -> list[dict[str, object]]:
    root = state if isinstance(state, dict) else {}
    existing = list(root.get("notes")) if isinstance(root.get("notes"), list) else []
    return [note_entry, *existing]


def serialize_pdf_state_for_js(state: object) -> str | None:
    payload = state if isinstance(state, dict) else {}
    try:
        return json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    except (TypeError, ValueError) as exc:
        logger.debug("Failed serializing PDF user state for web view: %s", exc)
        return None


__all__ = [
    "MAX_READING_LOG_ENTRIES",
    "STATE_VERSION",
    "build_keyword_highlight_state_update",
    "build_note_entry",
    "build_reading_stopped_update",
    "deep_merge_pdf_state",
    "delete_pdf_state",
    "extract_keyword_highlight_state",
    "extract_reading_position",
    "extract_stopped_reading_anchor",
    "load_pdf_state",
    "merge_incoming_pdf_user_state",
    "normalize_reading_log_entries",
    "normalize_reading_log_event",
    "pdf_state_dir",
    "pdf_state_key",
    "pdf_state_path",
    "prepend_pdf_note",
    "save_pdf_state",
    "serialize_pdf_state_for_js",
    "toggle_page_bookmark",
]
