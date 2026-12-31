"""Shared lazy controller resolution and window-controller base helpers."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, TypeVar

if TYPE_CHECKING:
    from qtpy import QtCore, QtWidgets

logger = logging.getLogger(__name__)

__all__ = ["WindowControllerBase", "resolve_window_controller"]

T = TypeVar("T")


class WindowControllerBase:
    """Shared base class for window-bound GUI controllers.

    Provides uniform, partial-host-safe helpers for accessing the owning window
    (including non-Qt test doubles and destroyed ``QObject`` hosts).
    """

    def __init__(self, window: Any) -> None:
        self._window = window

    def _tr(self, text: str) -> str:
        tr_fn = getattr(self._window, "tr", None)
        if callable(tr_fn):
            try:
                return str(tr_fn(text))
            except Exception:
                logger.debug("Fallback translation for %r", text, exc_info=True)
        return text

    def _parent_widget(self) -> QtWidgets.QWidget | None:
        from qtpy import QtWidgets

        return self._window if isinstance(self._window, QtWidgets.QWidget) else None

    def _parent_qobject(self) -> QtCore.QObject | None:
        from qtpy import QtCore

        return self._window if isinstance(self._window, QtCore.QObject) else None

    def _is_window_alive(self) -> bool:
        win = self._window
        if win is None:
            return False
        from qtpy import QtCore

        if isinstance(win, QtCore.QObject):
            try:
                win.objectName()
            except RuntimeError:
                return False
        return True

    def _win_method(self, name: str, fallback: Any) -> Any:
        fn = getattr(self._window, name, None)
        return fn if callable(fn) else fallback

    def _show_status_message(self, message: str, timeout_ms: int | None = 4000) -> None:
        status_bar_fn = getattr(self._window, "statusBar", None)
        if not callable(status_bar_fn):
            return
        try:
            bar = status_bar_fn()
            if bar is not None and hasattr(bar, "showMessage"):
                if timeout_ms is None:
                    bar.showMessage(message)
                else:
                    bar.showMessage(message, int(timeout_ms))
        except (AttributeError, RuntimeError, TypeError):
            logger.debug("Failed showing status bar message", exc_info=True)

    def _show_status(self, message: str, timeout_ms: int | None = None) -> None:
        self._show_status_message(message, timeout_ms=timeout_ms)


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
