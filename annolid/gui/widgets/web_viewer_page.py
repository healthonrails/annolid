"""Custom QWebEnginePage factory with navigation guards, polyfills, and noise filtering."""

from __future__ import annotations

import contextlib
import time
from typing import Any, Optional

from qtpy import QtCore

from annolid.gui.qt_threads import safe_single_shot
from annolid.gui.widgets.web_viewer_helpers import (
    _console_source_domain,
    _format_suppressed_console_summary,
    _is_ignorable_js_console_message,
    _should_allow_webengine_navigation,
    _should_allow_webengine_request,
)
from annolid.utils.logger import logger

_WEBENGINE_COMPAT_POLYFILL_JS = r"""
(() => {
  // Polyfill crypto.randomUUID() for older Chromium builds used by QtWebEngine.
  try {
    const c = (typeof globalThis !== "undefined" && globalThis.crypto) ? globalThis.crypto : null;
    if (c && typeof c.getRandomValues === "function" && typeof c.randomUUID !== "function") {
      c.randomUUID = function randomUUID() {
        const bytes = new Uint8Array(16);
        c.getRandomValues(bytes);
        bytes[6] = (bytes[6] & 0x0f) | 0x40; // RFC 4122 version 4
        bytes[8] = (bytes[8] & 0x3f) | 0x80; // RFC 4122 variant
        const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
        return (
          hex.slice(0, 8) + "-" +
          hex.slice(8, 12) + "-" +
          hex.slice(12, 16) + "-" +
          hex.slice(16, 20) + "-" +
          hex.slice(20)
        );
      };
    }
  } catch (e) {}

  // Polyfill .at() used by modern bundles.
  const defineAt = (proto) => {
    if (!proto || Object.prototype.hasOwnProperty.call(proto, "at")) return;
    Object.defineProperty(proto, "at", {
      value: function at(index) {
        const len = this == null ? 0 : this.length >>> 0;
        if (!len) return undefined;
        let i = Number(index) || 0;
        if (Number.isNaN(i)) i = 0;
        if (i < 0) i += len;
        if (i < 0 || i >= len) return undefined;
        return this[i];
      },
      writable: true,
      enumerable: false,
      configurable: true
    });
  };
  try {
    defineAt(Array.prototype);
    defineAt(String.prototype);
    if (typeof Int8Array !== "undefined") defineAt(Int8Array.prototype);
    if (typeof Uint8Array !== "undefined") defineAt(Uint8Array.prototype);
    if (typeof Uint8ClampedArray !== "undefined") defineAt(Uint8ClampedArray.prototype);
    if (typeof Int16Array !== "undefined") defineAt(Int16Array.prototype);
    if (typeof Uint16Array !== "undefined") defineAt(Uint16Array.prototype);
    if (typeof Int32Array !== "undefined") defineAt(Int32Array.prototype);
    if (typeof Uint32Array !== "undefined") defineAt(Uint32Array.prototype);
    if (typeof Float32Array !== "undefined") defineAt(Float32Array.prototype);
    if (typeof Float64Array !== "undefined") defineAt(Float64Array.prototype);
    if (typeof BigInt64Array !== "undefined") defineAt(BigInt64Array.prototype);
    if (typeof BigUint64Array !== "undefined") defineAt(BigUint64Array.prototype);
  } catch (e) {}

  // Fallback for unsupported :modal selector in older selector engines.
  try {
    const proto = (typeof Element !== "undefined" && Element.prototype) ? Element.prototype : null;
    const nativeMatches = proto && (proto.matches || proto.msMatchesSelector || proto.webkitMatchesSelector);
    if (proto && typeof nativeMatches === "function" && !proto.__annolidModalCompatPatched) {
      Object.defineProperty(proto, "__annolidModalCompatPatched", {
        value: true, writable: false, enumerable: false, configurable: true
      });
      proto.matches = function patchedMatches(selector) {
        try {
          return nativeMatches.call(this, selector);
        } catch (err) {
          const raw = String(selector || "");
          if (!raw || raw.indexOf(":modal") < 0) throw err;
          const hasNotModal = /:not\(\s*:modal\s*\)/.test(raw);
          const sanitized = raw
            .replace(/:not\(\s*:modal\s*\)/g, "")
            .replace(/:modal\b/g, "")
            .trim();
          if (!sanitized) {
            return hasNotModal;
          }
          try {
            const base = !!nativeMatches.call(this, sanitized);
            if (!base) return false;
            return hasNotModal;
          } catch (innerErr) {
            throw err;
          }
        }
      };
    }
  } catch (e) {}
})();
""".strip()


def build_annolid_webengine_page_class(webengine_widgets: Any) -> type:
    """Create the ``_AnnolidWebEnginePage`` subclass for ``webengine_widgets``."""
    qwe = webengine_widgets

    class _Page(qwe.QWebEnginePage):
        """Embedded browser page with compatibility helpers and noise filtering."""

        def __init__(
            self,
            parent: Optional[QtCore.QObject] = None,
            profile: Optional[QtCore.QObject] = None,
            open_url_callback=None,
        ) -> None:
            if profile is not None:
                try:
                    super().__init__(profile, parent)
                except Exception:
                    super().__init__(parent)
            else:
                super().__init__(parent)
            self._open_url_callback = open_url_callback
            self._allow_next_set_html = False
            self._console_seen: dict[str, int] = {}
            self._console_suppressed_by_domain: dict[str, int] = {}
            self._console_last_cleanup = time.monotonic()
            self._console_last_suppressed_emit = time.monotonic()
            self._install_compat_scripts()
            with contextlib.suppress(Exception):
                self.featurePermissionRequested.connect(
                    self._on_feature_permission_requested
                )
            with contextlib.suppress(Exception):
                cert_signal = getattr(self, "certificateError", None)
                if cert_signal is not None and hasattr(cert_signal, "connect"):
                    cert_signal.connect(self._on_certificate_error)

        def setHtml(  # noqa: N802 - Qt override
            self,
            html: str,
            baseUrl: Optional[QtCore.QUrl] = None,
        ) -> None:
            # Arm a strict one-shot flag so Chromium's internal data:text/html
            # navigation created by trusted setHtml() is allowed without opening
            # remote/untrusted data:text/html navigations.
            self._allow_next_set_html = True
            super().setHtml(html, QtCore.QUrl() if baseUrl is None else baseUrl)

        def setUrl(self, url: QtCore.QUrl) -> None:  # noqa: N802 - Qt override
            self._allow_next_set_html = False
            super().setUrl(url)

        def _on_certificate_error(self, error: Any) -> None:
            url_text = ""
            with contextlib.suppress(Exception):
                url_obj = error.url() if callable(getattr(error, "url", None)) else None
                url_text = str(url_obj.toString() if url_obj is not None else "")
            logger.warning(
                "QtWebEngine rejected invalid TLS certificate for %s",
                url_text or "unknown host",
            )
            reject_fn = getattr(error, "rejectCertificate", None)
            if callable(reject_fn):
                with contextlib.suppress(Exception):
                    reject_fn()

        def _on_feature_permission_requested(
            self,
            security_origin: QtCore.QUrl,
            feature: object,
        ) -> None:
            page_cls = qwe.QWebEnginePage
            policy_enum = getattr(page_cls, "PermissionPolicy", page_cls)
            denied_policy = getattr(
                policy_enum,
                "PermissionDeniedByUser",
                getattr(page_cls, "PermissionDeniedByUser", None),
            )
            if denied_policy is None:
                return
            with contextlib.suppress(Exception):
                self.setFeaturePermission(security_origin, feature, denied_policy)

        def acceptNavigationRequest(  # noqa: N802 - Qt override
            self,
            url: QtCore.QUrl,
            navigationType: Any,
            isMainFrame: bool,
        ) -> bool:
            target = str(url.toString() if url is not None else "").strip()
            current_url = ""
            with contextlib.suppress(Exception):
                current_qurl = self.url()
                current_url = str(
                    current_qurl.toString() if current_qurl is not None else ""
                ).strip()
            page_cls = qwe.QWebEnginePage
            nav_enum = getattr(page_cls, "NavigationType", page_cls)
            typed_value = getattr(
                nav_enum,
                "NavigationTypeTyped",
                getattr(page_cls, "NavigationTypeTyped", None),
            )
            is_user_typed = bool(
                typed_value is not None and navigationType == typed_value
            )
            allow_set_html = bool(self._allow_next_set_html)
            if allow_set_html:
                self._allow_next_set_html = False
                if (
                    bool(isMainFrame)
                    and is_user_typed
                    and target.lower().startswith("data:text/html")
                ):
                    return super().acceptNavigationRequest(
                        url, navigationType, isMainFrame
                    )
            if not _should_allow_webengine_navigation(
                target,
                current_url=current_url,
                is_user_typed=is_user_typed,
                is_main_frame=bool(isMainFrame),
            ):
                logger.warning(
                    "QtWebEngine navigation blocked: %s (from %s)",
                    target,
                    current_url or "none",
                )
                return False
            return super().acceptNavigationRequest(url, navigationType, isMainFrame)

        def _install_compat_scripts(self) -> None:
            try:
                script_cls = getattr(qwe, "QWebEngineScript", None)
                if script_cls is None:
                    return
                script = script_cls()
                script.setName("annolid_polyfills")
                script.setSourceCode(_WEBENGINE_COMPAT_POLYFILL_JS)
                script.setInjectionPoint(script_cls.DocumentCreation)
                script.setWorldId(script_cls.MainWorld)
                script.setRunsOnSubFrames(True)
                self.scripts().insert(script)
            except (RuntimeError, TypeError, AttributeError):
                logger.debug(
                    "Failed installing QtWebEngine compatibility polyfill script",
                    exc_info=True,
                )

        def createWindow(self, windowType: Any) -> Any:  # noqa: N802 - Qt override
            del windowType
            page_cls = type(self)
            try:
                page = page_cls(
                    parent=self,
                    profile=self.profile(),
                    open_url_callback=self._open_url_callback,
                )
            except Exception:
                page = page_cls(
                    parent=self,
                    open_url_callback=self._open_url_callback,
                )

            disposed = {"done": False}

            def _dispose_popup() -> None:
                if disposed["done"]:
                    return
                disposed["done"] = True
                with contextlib.suppress(Exception):
                    page.deleteLater()

            def _forward_url(url: QtCore.QUrl) -> None:
                if disposed["done"]:
                    return
                scheme = str(url.scheme() if url is not None else "").strip().lower()
                target = str(url.toString() if url is not None else "").strip()
                if not target or target.lower() == "about:blank":
                    return
                origin_url = ""
                with contextlib.suppress(Exception):
                    current_qurl = self.url()
                    origin_url = str(
                        current_qurl.toString() if current_qurl is not None else ""
                    ).strip()
                # Only forward safe http(s) popup navigations; prevent remote
                # pages from escalating popups to file://, metadata, or internal hosts.
                if scheme in {"http", "https"} and _should_allow_webengine_navigation(
                    target,
                    current_url=origin_url,
                    is_user_typed=False,
                    is_main_frame=True,
                ):
                    callback = getattr(self, "_open_url_callback", None)
                    if callable(callback):
                        with contextlib.suppress(Exception):
                            callback(target)
                safe_single_shot(page, 0, _dispose_popup)

            with contextlib.suppress(Exception):
                page.urlChanged.connect(_forward_url)
            # Reap orphan blank popups if urlChanged never fires.
            with contextlib.suppress(Exception):
                safe_single_shot(page, 5000, _dispose_popup)
            return page

        def _cleanup_console_seen(self) -> None:
            now = time.monotonic()
            if now - self._console_last_cleanup < 120:
                return
            if len(self._console_seen) > 500:
                self._console_seen.clear()
            if len(self._console_suppressed_by_domain) > 200:
                self._console_suppressed_by_domain.clear()
            self._console_last_cleanup = now

        def _record_suppressed_console_message(self, source_id: str) -> None:
            domain = _console_source_domain(source_id)
            self._console_suppressed_by_domain[domain] = (
                self._console_suppressed_by_domain.get(domain, 0) + 1
            )
            now = time.monotonic()
            total = sum(self._console_suppressed_by_domain.values())
            should_emit = total >= 50 or (
                total >= 10 and (now - self._console_last_suppressed_emit) >= 90
            )
            if not should_emit:
                return
            summary = _format_suppressed_console_summary(
                self._console_suppressed_by_domain
            )
            if summary:
                logger.info(
                    "QtWebEngine js: suppressed noisy console messages (top domains): %s",
                    summary,
                )
            self._console_suppressed_by_domain.clear()
            self._console_last_suppressed_emit = now

        def javaScriptConsoleMessage(  # noqa: N802 - Qt override
            self,
            level: Any,
            message: str,
            lineNumber: int,
            sourceID: str,
        ) -> None:
            msg = str(message or "").strip()
            if _is_ignorable_js_console_message(msg, sourceID):
                self._record_suppressed_console_message(sourceID)
                return

            self._cleanup_console_seen()
            count = self._console_seen.get(msg, 0) + 1
            self._console_seen[msg] = count
            if count > 3:
                if count == 4:
                    logger.info("QtWebEngine js: suppressing repeated message: %s", msg)
                return

            try:
                info_level = getattr(qwe.QWebEnginePage, "InfoMessageLevel", None)
                warning_level = getattr(qwe.QWebEnginePage, "WarningMessageLevel", None)
                if warning_level is not None and level == warning_level:
                    logger.warning(
                        "QtWebEngine js: %s (%s:%s)", msg, sourceID, lineNumber
                    )
                elif info_level is not None and level == info_level:
                    logger.info("QtWebEngine js: %s (%s:%s)", msg, sourceID, lineNumber)
                else:
                    logger.error(
                        "QtWebEngine js: %s (%s:%s)", msg, sourceID, lineNumber
                    )
            except (RuntimeError, TypeError, ValueError, AttributeError):
                logger.debug(
                    "Failed logging QtWebEngine JS console message", exc_info=True
                )

    _Page.__name__ = "_AnnolidWebEnginePage"
    return _Page


def build_annolid_request_interceptor_class(webengine_core: Any) -> Optional[type]:
    """Create a ``QWebEngineUrlRequestInterceptor`` enforcing SSRF subresource policy."""
    base_cls = getattr(webengine_core, "QWebEngineUrlRequestInterceptor", None)
    if not isinstance(base_cls, type):
        return None

    class _Interceptor(base_cls):
        """Block subresource requests to cloud metadata and private internal hosts."""

        def interceptRequest(self, info: Any) -> None:  # noqa: N802 - Qt override
            try:
                req_qurl = info.requestUrl()
                first_party_qurl = info.firstPartyUrl()
                target_url = str(
                    req_qurl.toString() if req_qurl is not None else ""
                ).strip()
                first_party_url = str(
                    first_party_qurl.toString() if first_party_qurl is not None else ""
                ).strip()
            except Exception:
                return
            if not _should_allow_webengine_request(
                target_url,
                first_party_url=first_party_url,
            ):
                logger.warning(
                    "QtWebEngine subresource request blocked: %s (first-party %s)",
                    target_url,
                    first_party_url or "none",
                )
                with contextlib.suppress(Exception):
                    info.block(True)

    _Interceptor.__name__ = "_AnnolidUrlRequestInterceptor"
    return _Interceptor


__all__ = [
    "build_annolid_request_interceptor_class",
    "build_annolid_webengine_page_class",
]
