"""Compatibility re-export shim; canonical facade lives in ``annolid.services.chat.tools``."""

from __future__ import annotations

from annolid.services.chat.tools import (
    arxiv_search_tool,
    list_local_pdfs,
    safe_run_arxiv_search,
)

__all__ = [
    "arxiv_search_tool",
    "list_local_pdfs",
    "safe_run_arxiv_search",
]
