"""Compatibility re-export shim; canonical facade lives in ``annolid.services.chat.tools``."""

from __future__ import annotations

from annolid.services.chat.tools import rename_file_tool

__all__ = ["rename_file_tool"]
