"""Compatibility re-export shim; canonical facade lives in ``annolid.services.chat.tools``."""

from __future__ import annotations

from annolid.services.chat.tools import (
    add_citation_raw_tool,
    citation_fields_from_pdf_state,
    citation_fields_from_web_state,
    extract_doi,
    extract_year,
    list_citations_tool,
    normalize_citation_key,
    resolve_bib_output_path,
    save_citation_tool,
    verify_citations_tool,
)

__all__ = [
    "add_citation_raw_tool",
    "citation_fields_from_pdf_state",
    "citation_fields_from_web_state",
    "extract_doi",
    "extract_year",
    "list_citations_tool",
    "normalize_citation_key",
    "resolve_bib_output_path",
    "save_citation_tool",
    "verify_citations_tool",
]
