"""Shared lazy controller resolution for GUI window mixins."""

from __future__ import annotations

import logging
from typing import Any, Callable, TypeVar

logger = logging.getLogger(__name__)

__all__ = ["resolve_window_controller"]

T = TypeVar("T")


def resolve_window_controller(
    host: Any,
    *,
    mixin_cls: type,
    prop_name: str,
    cache_attr: str,
    factory: Callable[[Any], T],
) -> T:
    """Resolve a lazy per-window controller safely for bound and unbound mixin calls.

    Supports:
    - Real ``AnnolidWindow`` / mixin subclass instances (including subclasses that
      override ``prop_name`` with a custom property or attribute).
    - Unbound mixin calls such as ``SomeMixin._method(SimpleNamespace(...))``,
      honoring explicit ``prop_name`` or ``cache_attr`` overrides when present.
    - Read-only / ``__slots__`` hosts where caching ``cache_attr`` raises
      ``AttributeError`` or ``TypeError``.
    """
    if isinstance(host, mixin_cls):
        host_attr = getattr(type(host), prop_name, None)
        mixin_attr = getattr(mixin_cls, prop_name, None)
        if host_attr is not mixin_attr:
            return getattr(host, prop_name)
    else:
        existing = getattr(host, prop_name, None)
        if existing is not None:
            return existing

    controller = getattr(host, cache_attr, None)
    if controller is None:
        controller = factory(host)
        try:
            setattr(host, cache_attr, controller)
        except (AttributeError, TypeError):
            logger.debug(
                "Unable to cache %s on %s instance; using transient controller",
                cache_attr,
                type(host).__name__,
            )
    return controller
