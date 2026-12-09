"""Organized chat services namespace (PEP 562 lazy subpackage facade).

Groups Annolid's GUI chat service facades under ``annolid.services.chat`` while
preserving all legacy ``annolid.services.chat_*`` module paths as compatibility
shims.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_SUBMODULES: dict[str, str] = {
    "agent_core": "annolid.services.chat_agent_core",
    "arxiv": "annolid.services.chat_arxiv",
    "backend_support": "annolid.services.chat_backend_support",
    "bus": "annolid.services.chat_bus",
    "citations": "annolid.services.chat_citations",
    "context": "annolid.services.chat_context",
    "controls": "annolid.services.chat_controls",
    "devtools": "annolid.services.chat_devtools",
    "dreaming": "annolid.services.chat_dreaming",
    "filesystem": "annolid.services.chat_filesystem",
    "manager_runtime": "annolid.services.chat_manager_runtime",
    "media_probe": "annolid.services.chat_media_probe",
    "provider_runtime": "annolid.services.chat_provider_runtime",
    "realtime": "annolid.services.chat_realtime",
    "research": "annolid.services.chat_research",
    "runtime": "annolid.services.chat_runtime",
    "session": "annolid.services.chat_session",
    "shape_files": "annolid.services.chat_shape_files",
    "shapes": "annolid.services.chat_shapes",
    "tools": "annolid.services.chat.tools",
    "tracking_correction": "annolid.services.chat_tracking_correction",
    "tracking_stats": "annolid.services.chat_tracking_stats",
    "video": "annolid.services.chat_video",
    "web_pdf": "annolid.services.chat_web_pdf",
    "widget_bridge": "annolid.services.chat_widget_bridge",
}


def __getattr__(name: str) -> Any:
    target = _SUBMODULES.get(name)
    if target is not None:
        module = import_module(target)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *_SUBMODULES])


__all__ = [
    "agent_core",
    "arxiv",
    "backend_support",
    "bus",
    "citations",
    "context",
    "controls",
    "devtools",
    "dreaming",
    "filesystem",
    "manager_runtime",
    "media_probe",
    "provider_runtime",
    "realtime",
    "research",
    "runtime",
    "session",
    "shape_files",
    "shapes",
    "tools",
    "tracking_correction",
    "tracking_stats",
    "video",
    "web_pdf",
    "widget_bridge",
]
