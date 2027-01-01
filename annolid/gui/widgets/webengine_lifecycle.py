from __future__ import annotations

import contextlib
import importlib
import json
import logging
import sys
from typing import Any, Callable, Optional

from qtpy import QtCore

logger = logging.getLogger(__name__)

_JS_JSON_ENVELOPE_PREFIX = "__annolid_json__:"
_EPHEMERAL_HTTP_CACHE_MAX_BYTES = 50 * 1024 * 1024


def wrap_js_expression_as_json(expression: str) -> str:
    """Wrap a JS expression so structured values cross ``runJavaScript`` as JSON.

    In PySide6 6.10+, ``QWebEnginePage.runJavaScript`` drops JS objects and
    arrays (``QVariantMap`` / ``QVariantList``) to ``""`` instead of Python
    ``dict`` / ``list`` values. Serializing the expression result into a tagged
    JSON string preserves structured data across PySide6 and PyQt.
    """
    expr = str(expression or "").strip().rstrip(";")
    prefix_js = json.dumps(_JS_JSON_ENVELOPE_PREFIX)
    return (
        "(() => {\n"
        "  try {\n"
        "    const __annolidVal = (\n"
        f"{expr}\n"
        "    );\n"
        f"    if (__annolidVal === undefined) return {prefix_js} + 'null';\n"
        "    const __annolidJson = JSON.stringify(__annolidVal);\n"
        f"    if (typeof __annolidJson !== 'string') return {prefix_js} + 'null';\n"
        f"    return {prefix_js} + __annolidJson;\n"
        "  } catch (_err) {\n"
        "    return '';\n"
        "  }\n"
        "})()"
    )


def decode_js_json_result(value: object) -> object:
    """Decode a tagged JSON result from :func:`wrap_js_expression_as_json`.

    Unprefixed values (including already-parsed dicts/lists from test stubs or
    other bindings) pass through unchanged.
    """
    if isinstance(value, str) and value.startswith(_JS_JSON_ENVELOPE_PREFIX):
        raw = value[len(_JS_JSON_ENVELOPE_PREFIX) :]
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return None
    return value


def run_javascript_json(
    page: Any,
    expression: str,
    callback: Callable[[object], None],
) -> None:
    """Run ``expression`` on ``page`` and deliver the decoded Python value to ``callback``."""
    wrapped = wrap_js_expression_as_json(expression)

    def _on_result(raw: object) -> None:
        callback(decode_js_json_result(raw))

    page.runJavaScript(wrapped, _on_result)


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
        set_cache_max = getattr(profile, "setHttpCacheMaximumSize", None)
        if callable(set_cache_max):
            set_cache_max(_EPHEMERAL_HTTP_CACHE_MAX_BYTES)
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


__all__ = [
    "create_ephemeral_web_profile",
    "decode_js_json_result",
    "release_webengine_view",
    "run_javascript_json",
    "try_load_qtwebengine_widgets",
    "wrap_js_expression_as_json",
]
