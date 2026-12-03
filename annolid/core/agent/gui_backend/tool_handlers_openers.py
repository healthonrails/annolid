from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Awaitable, Callable, Dict, List, Optional
from urllib.parse import urlparse

from annolid.core.agent.gui_backend.heuristics import (
    _BARE_DOMAIN_RE,
    _is_probable_bare_domain,
    strip_unbalanced_url_trailing_chars,
)
from annolid.core.agent.security_network import validate_public_url_target

logger = logging.getLogger(__name__)

_ARXIV_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})


def extract_first_web_url(
    text: str,
    *,
    extract_web_urls: Callable[[str], List[str]],
) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    candidates = extract_web_urls(raw)
    if raw.lower().startswith(("http://", "https://")) and raw not in candidates:
        candidates.insert(0, strip_unbalanced_url_trailing_chars(raw))
    if not candidates:
        for domain_match in _BARE_DOMAIN_RE.finditer(raw):
            domain_url = strip_unbalanced_url_trailing_chars(domain_match.group(0))
            if domain_url and _is_probable_bare_domain(domain_url):
                return f"https://{domain_url}"
        return ""
    return str(candidates[0] or "").strip()


async def open_url_tool(
    url: str,
    *,
    extract_first_web_url_fn: Callable[[str], str],
    emit_progress: Callable[[str], None],
    run_arxiv_search: Callable[[str], Awaitable[None]],
    invoke_open_url: Callable[[str], bool],
    resolve_local_file: Callable[[str], Optional[Path]] | None = None,
) -> Dict[str, object]:
    raw_text = str(url or "").strip()
    if raw_text.lower().startswith("file://"):
        return {
            "ok": False,
            "error": "Only http(s) URLs or existing local files are supported. file:// URLs are blocked for safety.",
            "url": raw_text,
        }
    target_url = ""
    candidate = raw_text
    lowered = candidate.lower()
    for prefix in ("open url ", "open file ", "open ", "load ", "show "):
        if lowered.startswith(prefix):
            candidate = candidate[len(prefix) :].strip()
            break
    if resolve_local_file is not None:
        try:
            candidate_path = resolve_local_file(candidate)
        except PermissionError as exc:
            return {"ok": False, "error": str(exc)}
        if candidate_path is not None:
            target_url = str(candidate_path)
    if not target_url:
        target_url = extract_first_web_url_fn(raw_text)

    if not target_url:
        return {
            "ok": False,
            "error": "URL or permitted local file path not found in provided text.",
            "input": raw_text,
            "hint": (
                "Provide a public URL (e.g. example.org) or an existing file "
                "inside the configured workspace/read roots."
            ),
        }

    lower_target = target_url.lower()
    is_web_url = lower_target.startswith(("http://", "https://"))
    if is_web_url:
        ok, error = await asyncio.to_thread(validate_public_url_target, target_url)
        if not ok:
            return {
                "ok": False,
                "error": f"URL validation failed: {error}",
            }

    candidate_url = target_url
    parsed_candidate = urlparse(candidate_url)
    candidate_host = str(parsed_candidate.hostname or "").strip().lower().rstrip(".")
    arxiv_match = (
        re.match(
            r"^/(?:pdf|abs)/(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?/?$",
            str(parsed_candidate.path or ""),
            flags=re.IGNORECASE,
        )
        if candidate_host in _ARXIV_HOSTS
        else None
    )
    if arxiv_match:
        arxiv_id = arxiv_match.group(1)
        emit_progress(f"arXiv: {arxiv_id}")
        await run_arxiv_search(f"id:{arxiv_id}")
        return {
            "ok": True,
            "url": f"https://arxiv.org/abs/{arxiv_id}",
            "id": arxiv_id,
        }

    if not is_web_url and resolve_local_file is None:
        return {
            "ok": False,
            "error": (
                "Local file opening requires configured workspace/read-root validation."
            ),
        }
    if not invoke_open_url(target_url):
        return {"ok": False, "error": "Failed to queue GUI URL open action"}
    return {"ok": True, "queued": True, "url": target_url}


def open_in_browser_tool(
    url: str,
    *,
    extract_first_web_url_fn: Callable[[str], str],
    invoke_open_in_browser: Callable[[str], bool],
) -> Dict[str, object]:
    target_url = extract_first_web_url_fn(url)
    if not target_url:
        return {
            "ok": False,
            "error": "URL not found in provided text.",
            "input": str(url or "").strip(),
            "hint": "Provide a URL, for example google.com or https://example.org.",
        }
    ok, error = validate_public_url_target(target_url)
    if not ok:
        return {"ok": False, "error": f"URL validation failed: {error}"}
    if not invoke_open_in_browser(target_url):
        return {"ok": False, "error": "Failed to queue browser open action"}
    return {"ok": True, "queued": True, "url": target_url}


async def open_pdf_tool(
    path: str,
    *,
    extract_pdf_path_candidates: Callable[[str], List[str]],
    extract_web_urls: Callable[[str], List[str]],
    download_pdf: Callable[[str], Awaitable[Optional[Path]]],
    resolve_pdf_path: Callable[[str], Optional[Path]],
    list_available_pdfs: Callable[[int], List[Path]],
    invoke_open_pdf: Callable[[Path], bool],
    get_pdf_state: Optional[Callable[[], Dict[str, object]]] = None,
) -> Dict[str, object]:
    path_text = str(path or "").strip()
    path_candidates = extract_pdf_path_candidates(path_text) if path_text else []
    generic_url_candidates = extract_web_urls(path_text) if path_text else []
    has_explicit_pdf_path = bool(path_candidates)
    resolved_path: Optional[Path] = None

    if has_explicit_pdf_path or generic_url_candidates:
        url_candidate = next(
            (
                candidate
                for candidate in path_candidates
                if str(candidate).lower().startswith(("http://", "https://"))
            ),
            "",
        )
        if not url_candidate and generic_url_candidates:
            url_candidate = str(generic_url_candidates[0] or "").strip()
        if url_candidate:
            resolved_path = await download_pdf(url_candidate)
        if resolved_path is None:
            resolved_path = resolve_pdf_path(path_text)

    if (has_explicit_pdf_path or generic_url_candidates) and resolved_path is None:
        return {
            "ok": False,
            "error": "PDF not found or URL did not resolve to a PDF.",
            "input": path_text,
            "hint": (
                "Provide an absolute/local PDF path, or a URL that serves application/pdf."
            ),
        }

    if resolved_path is None:
        available = list_available_pdfs(8)
        if not available:
            return {
                "ok": False,
                "error": (
                    "No PDF files found in workspace/read-roots. "
                    "Download a PDF first or provide a path."
                ),
            }
        if len(available) > 1:
            choices = [str(item) for item in available]
            return {
                "ok": False,
                "error": "Multiple PDFs are available. Please specify which PDF to open.",
                "choices": choices,
            }
        resolved_path = available[0]

    active_state = get_pdf_state() if callable(get_pdf_state) else {}
    active_path_text = ""
    if (
        isinstance(active_state, dict)
        and bool(active_state.get("ok"))
        and bool(active_state.get("has_pdf"))
    ):
        active_path_text = str(active_state.get("path") or "").strip()
    if active_path_text:
        try:
            active_resolved = Path(active_path_text).expanduser().resolve()
            target_resolved = Path(resolved_path).expanduser().resolve()
            if active_resolved == target_resolved:
                return {
                    "ok": True,
                    "queued": False,
                    "already_open": True,
                    "path": str(target_resolved),
                }
        except (OSError, RuntimeError, ValueError, TypeError):
            # If normalization fails, continue with open request.
            logger.debug(
                "Failed normalizing active/target PDF paths for deduplication",
                exc_info=True,
            )

    if not invoke_open_pdf(resolved_path):
        return {"ok": False, "error": "Failed to queue GUI PDF open action"}
    return {"ok": True, "queued": True, "path": str(resolved_path)}
