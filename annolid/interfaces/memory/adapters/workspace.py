"""Compatibility interface shim for WorkspaceMemoryAdapter."""

from __future__ import annotations

from annolid.domain.memory.settings_model import (
    SettingsProfile as SettingsProfile,
    SettingsSnapshot as SettingsSnapshot,
)
from annolid.interfaces.memory.registry import get_memory_service, get_retrieval_service
from annolid.services.memory.workspace import (
    WorkspaceMemoryAdapter as _ServiceWorkspaceMemoryAdapter,
)


class WorkspaceMemoryAdapter(_ServiceWorkspaceMemoryAdapter):
    """Interface-layer compatibility adapter preserving module-level service hooks."""

    def _memory_service(self):
        return get_memory_service()

    def _retrieval_service(self):
        return get_retrieval_service()


__all__ = [
    "SettingsProfile",
    "SettingsSnapshot",
    "WorkspaceMemoryAdapter",
    "get_memory_service",
    "get_retrieval_service",
]
