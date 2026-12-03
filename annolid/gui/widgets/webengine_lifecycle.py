from __future__ import annotations

import contextlib
import importlib
import logging
import sys
from typing import Any, Callable, Optional

from qtpy import QtCore

logger = logging.getLogger(__name__)


def try_load_qtwebengine_widgets() -> Optional[Any]:
    """Configure QtWebEngine paths/flags and attempt to import QtWebEngineWidgets."""
    try:
        importlib.invalidate_caches()
        if sys.modules.get("qtpy.QtWebEngineWidgets") is None:
            sys.modules.pop("qtpy.QtWebEngineWidgets", None)
        from annolid.infrastructure.runtime import (
            configure_qtwebengine_chromium_flags,
            configure_qtwebengine_resource_paths,
        )

        configure_qtwebengine_resource_paths()
        configure_qtwebengine_chromium_flags()
    except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError):
        logger.debug(
            "Failed to preconfigure QtWebEngine runtime environment",
            exc_info=True,
        )
    try:
        from qtpy import QtWebEngineWidgets as _qwe  # type: ignore

        return _qwe
    except Exception:
        return None


def create_ephemeral_web_profile(
    webengine_widgets: Optional[Any] = None,
) -> Optional[QtCore.QObject]:
    """Create an unmanaged off-the-record QWebEngineProfile.

    Leaving the profile unmanaged by a QWidget parent allows close-event
    teardown in :func:`release_webengine_view` to guarantee that pages are
    destroyed before the profile.
    """
    try:
        qwe = webengine_widgets
        if qwe is None:
            from qtpy import QtWebEngineWidgets as _qwe  # type: ignore

            qwe = _qwe
        profile_cls = getattr(qwe, "QWebEngineProfile", None)
        if profile_cls is None:
            from qtpy import QtWebEngineCore  # type: ignore

            profile_cls = getattr(QtWebEngineCore, "QWebEngineProfile", None)
        if profile_cls is None:
            return None
        profile = profile_cls()
        cookie_policy = getattr(profile_cls, "NoPersistentCookies", None)
        if cookie_policy is not None:
            profile.setPersistentCookiesPolicy(cookie_policy)
        cache_kind = getattr(profile_cls, "MemoryHttpCache", None)
        if cache_kind is not None:
            profile.setHttpCacheType(cache_kind)
        return profile
    except Exception:
        return None


def release_webengine_view(
    view,
    profile,
    *,
    page=None,
    blank_url: str = "about:blank",
    before_page_delete: Optional[Callable[[object], None]] = None,
) -> None:
    """Tear down a WebEngine view/page/profile in a safe order.

    The key invariant is that a custom QWebEngineProfile must outlive any
    QWebEnginePage using it. Deleting the profile in the same close event as the
    page can trigger Qt warnings because `deleteLater()` is deferred.
    """
    if view is not None:
        with contextlib.suppress(Exception):
            view.stop()
        with contextlib.suppress(Exception):
            view.setUrl(QtCore.QUrl(blank_url))
        if page is None:
            with contextlib.suppress(Exception):
                page = view.page()
    elif page is not None:
        with contextlib.suppress(Exception):
            page.setUrl(QtCore.QUrl(blank_url))

    if page is not None and before_page_delete is not None:
        with contextlib.suppress(Exception):
            before_page_delete(page)

    if page is not None and profile is not None:
        with contextlib.suppress(Exception):
            # Detach parent ownership so profile lifetime is controlled solely
            # by page-destroy ordering below.
            profile.setParent(None)

        def _delete_profile_later(*_args) -> None:
            with contextlib.suppress(Exception):
                profile.deleteLater()

        with contextlib.suppress(Exception):
            page.destroyed.connect(_delete_profile_later)

    if view is not None:
        with contextlib.suppress(Exception):
            view.setPage(None)  # type: ignore[arg-type]

    if page is not None:
        with contextlib.suppress(Exception):
            page.deleteLater()

    if view is not None:
        with contextlib.suppress(Exception):
            view.deleteLater()

    if profile is not None and page is None:
        with contextlib.suppress(Exception):
            profile.deleteLater()
