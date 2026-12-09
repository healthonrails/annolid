"""Shared helpers for Annolid CLI command handlers."""

from __future__ import annotations

from typing import Any, Callable


def resolve_cli_callable(
    cli_module: Any,
    name: str,
    fallback: Callable[..., Any],
) -> Callable[..., Any]:
    """Resolve a CLI handler callable, honoring monkeypatched overrides on ``annolid.engine.cli``."""
    target = cli_module
    if target is None:
        from annolid.engine import cli as target
    if target is not None:
        candidate = getattr(target, name, None)
        if callable(candidate):
            return candidate
    return fallback


__all__ = ["resolve_cli_callable"]
