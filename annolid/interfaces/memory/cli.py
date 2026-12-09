"""Interface-layer compatibility shim for the Annolid Memory CLI."""

from __future__ import annotations

import sys
import types

from annolid.services.memory import cli as _service_cli
from annolid.services.memory.cli import (
    cleanup_command as cleanup_command,
    delete_command as delete_command,
    distill_command as distill_command,
    get_memory_backend as get_memory_backend,
    get_memory_service as get_memory_service,
    get_retrieval_service as get_retrieval_service,
    main as main,
    search_command as search_command,
    stats_command as stats_command,
)

__all__ = [
    "cleanup_command",
    "delete_command",
    "distill_command",
    "get_memory_backend",
    "get_memory_service",
    "get_retrieval_service",
    "main",
    "search_command",
    "stats_command",
]

_PROXIED_ATTRS = frozenset(__all__)


class _MemoryCliCompatModule(types.ModuleType):
    """Forward monkeypatches on ``annolid.interfaces.memory.cli`` to the service module."""

    def __getattr__(self, name: str):
        return getattr(_service_cli, name)

    def __setattr__(self, name: str, value) -> None:
        super().__setattr__(name, value)
        if name in _PROXIED_ATTRS:
            setattr(_service_cli, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name in _PROXIED_ATTRS and hasattr(_service_cli, name):
            delattr(_service_cli, name)


sys.modules[__name__].__class__ = _MemoryCliCompatModule


if __name__ == "__main__":
    raise SystemExit(main())
