"""Compatibility re-export shim; canonical facade lives in ``annolid.services.chat.tools``."""

from __future__ import annotations

from annolid.services.chat.tools import (
    delete_selected_shapes_tool,
    list_shapes_tool,
    select_shapes_tool,
    set_selected_shape_label_tool,
)

__all__ = [
    "delete_selected_shapes_tool",
    "list_shapes_tool",
    "select_shapes_tool",
    "set_selected_shape_label_tool",
]
