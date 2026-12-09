"""Compatibility re-export shim; canonical facade lives in ``annolid.services.chat.tools``."""

from __future__ import annotations

from annolid.services.chat.tools import (
    delete_shapes_in_annotation_tool,
    list_shapes_in_annotation_tool,
    relabel_shapes_in_annotation_tool,
)

__all__ = [
    "delete_shapes_in_annotation_tool",
    "list_shapes_in_annotation_tool",
    "relabel_shapes_in_annotation_tool",
]
