from __future__ import annotations

import contextlib
import html
import json
import time
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import parse_qs, urlparse

from qtpy import QtCore, QtGui, QtWidgets


# os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")

try:
    from qtpy import QtWebEngineWidgets  # type: ignore

    _WEBENGINE_AVAILABLE = True
except Exception:
    QtWebEngineWidgets = None  # type: ignore
    _WEBENGINE_AVAILABLE = False

try:
    from qtpy import QtWebEngineCore  # type: ignore
except Exception:
    QtWebEngineCore = None  # type: ignore

from annolid.gui.qt_threads import safe_single_shot
from annolid.gui.threejs_support import supports_threejs_canvas
from annolid.gui.widgets.threejs_viewer_server import (
    _ensure_threejs_http_server,
    _register_threejs_http_model,
    _unregister_threejs_http_model,
)
from annolid.gui.widgets.web_viewer_helpers import (
    _is_safe_external_browser_url,
    _should_allow_webengine_navigation,
)
from annolid.gui.widgets.web_viewer_page import (
    build_annolid_request_interceptor_class,
)
from annolid.gui.widgets.webengine_lifecycle import (
    create_ephemeral_web_profile,
    release_webengine_view,
    try_load_qtwebengine_widgets,
)
from annolid.utils.logger import logger

_ThreeJsWebEnginePage = None
_ThreeJsUrlRequestInterceptor = None

_THREEJS_LOCAL_IMPORTMAP = json.dumps(
    {
        "imports": {
            "three": "./threejs/three.module.min.js",
            "three/addons/controls/OrbitControls.js": "./threejs/three_orbit_controls.min.js",
            "three/examples/jsm/controls/OrbitControls.js": "./threejs/three_orbit_controls.min.js",
            "three/addons/environments/RoomEnvironment.js": "./threejs/three_room_environment.min.js",
            "three/examples/jsm/environments/RoomEnvironment.js": "./threejs/three_room_environment.min.js",
            "three/addons/renderers/CSS2DRenderer.js": "./threejs/three_css2d_renderer.min.js",
            "three/examples/jsm/renderers/CSS2DRenderer.js": "./threejs/three_css2d_renderer.min.js",
            "three/": "https://esm.sh/three@0.182.0/",
        }
    }
)
_THREEJS_LOCAL_ROOT_IMPORTMAP = json.dumps(
    {
        "imports": {
            "three": "/threejs/three.module.min.js",
            "three/addons/controls/OrbitControls.js": "/threejs/three_orbit_controls.min.js",
            "three/examples/jsm/controls/OrbitControls.js": "/threejs/three_orbit_controls.min.js",
            "three/addons/environments/RoomEnvironment.js": "/threejs/three_room_environment.min.js",
            "three/examples/jsm/environments/RoomEnvironment.js": "/threejs/three_room_environment.min.js",
            "three/addons/renderers/CSS2DRenderer.js": "/threejs/three_css2d_renderer.min.js",
            "three/examples/jsm/renderers/CSS2DRenderer.js": "/threejs/three_css2d_renderer.min.js",
            "three/": "https://esm.sh/three@0.182.0/",
        }
    }
)
_THREEJS_IMPORTMAP = json.dumps(
    {
        "imports": {
            "three": "https://esm.sh/three@0.182.0",
            "three/": "https://esm.sh/three@0.182.0/",
        }
    }
)

_REALTIME_INFLIGHT_WATCHDOG_S = 1.5


def _classify_threejs_navigation(
    target_url: str,
    current_url: str,
    *,
    is_main_frame: bool = True,
    is_user_typed: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Classify a Three.js WebEngine navigation request without requiring QtWebEngine.

    Returns ``(decision, payload)`` where ``decision`` is one of:
    - ``"allow"``: delegate to normal WebEngine navigation
    - ``"block"``: reject navigation (e.g., ``file://``, SSRF, or untrusted ``annolid://``)
    - ``"flybody"``: emit ``flybody_command_requested(action, behavior)`` and reject nav
    - ``"brain3d"``: emit ``region_picked(region_id)`` and reject nav
    """
    raw_target = str(target_url or "").strip()
    if "\0" in raw_target:
        return ("block", ())
    parsed = urlparse(raw_target)
    scheme = (parsed.scheme or "").lower()
    if scheme == "annolid":
        cur_url = urlparse(str(current_url or ""))
        cur_host = (cur_url.hostname or "").lower()
        trusted_origin = (cur_url.scheme or "").lower() in {
            "",
            "about",
            "data",
        } or cur_host in {"127.0.0.1", "localhost", "::1"}
        if not trusted_origin:
            logger.warning(
                "Blocked annolid:// IPC navigation from untrusted origin: %s",
                cur_url.netloc,
            )
            return ("block", ())
        if parsed.netloc == "flybody-live":
            query = parse_qs(parsed.query or "")
            behavior = str(
                query.get("behavior", ["walk_imitation"])[0] or "walk_imitation"
            )
            action = parsed.path.strip("/") or "start"
            return ("flybody", (action, behavior))
        if parsed.netloc == "brain3d-select":
            query = parse_qs(parsed.query or "")
            region_id = str(query.get("region_id", [""])[0] or "")
            if region_id:
                return ("brain3d", (region_id,))
            return ("block", ())
        return ("block", ())
    if scheme == "file":
        logger.warning("Blocked direct file:// navigation in Three.js viewer")
        return ("block", ())
    if not _should_allow_webengine_navigation(
        raw_target,
        current_url=str(current_url or ""),
        is_user_typed=bool(is_user_typed),
        is_main_frame=bool(is_main_frame),
    ):
        logger.warning(
            "Blocked unsafe navigation in Three.js viewer: %s (from %s)",
            raw_target,
            current_url or "none",
        )
        return ("block", ())
    return ("allow", ())


def _build_threejs_webengine_page_class():
    class _Page(QtWebEngineWidgets.QWebEnginePage):
        flybody_command_requested = QtCore.Signal(str, str)
        region_picked = QtCore.Signal(str)

        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._allow_next_set_html = False
            self._install_threejs_importmap_injector()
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
            html_content: str,
            baseUrl: Optional[QtCore.QUrl] = None,
        ) -> None:
            # Arm a one-shot guard so Chromium's internal data:text/html
            # navigation created by trusted setHtml() succeeds without opening
            # arbitrary data:text/html navigations.
            self._allow_next_set_html = True
            super().setHtml(html_content, QtCore.QUrl() if baseUrl is None else baseUrl)

        def setUrl(self, url: QtCore.QUrl) -> None:  # noqa: N802 - Qt override
            self._allow_next_set_html = False
            super().setUrl(url)

        def _on_certificate_error(self, error: Any) -> None:
            url_text = ""
            with contextlib.suppress(Exception):
                url_obj = error.url() if callable(getattr(error, "url", None)) else None
                url_text = str(url_obj.toString() if url_obj is not None else "")
            logger.warning(
                "Three.js QtWebEngine rejected invalid TLS certificate for %s",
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
            page_cls = QtWebEngineWidgets.QWebEnginePage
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

        def _install_threejs_importmap_injector(self) -> None:
            """Inject a local-first import map so HTML can resolve bare `three` imports."""
            try:
                script = QtWebEngineWidgets.QWebEngineScript()
                script.setName("annolid_threejs_importmap")
                script.setSourceCode(
                    f"""
(() => {{
  try {{
    const hasImportMap = !!document.querySelector('script[type="importmap"]');
    if (hasImportMap) return;
    const host = (window.location && window.location.hostname || '').toLowerCase();
    const isLocal = host === '127.0.0.1' || host === 'localhost' || host === '::1' || host === '[::1]';
    const script = document.createElement('script');
    script.type = 'importmap';
    script.textContent = isLocal ? {json.dumps(_THREEJS_LOCAL_ROOT_IMPORTMAP)} : {json.dumps(_THREEJS_IMPORTMAP)};
    const head = document.head || document.documentElement;
    if (!head) return;
    head.insertBefore(script, head.firstChild);
  }} catch (e) {{}}
}})();
                    """.strip()
                )
                script.setInjectionPoint(
                    QtWebEngineWidgets.QWebEngineScript.DocumentCreation
                )
                script.setWorldId(QtWebEngineWidgets.QWebEngineScript.MainWorld)
                script.setRunsOnSubFrames(True)
                self.scripts().insert(script)
            except (RuntimeError, TypeError, AttributeError, ValueError):
                logger.debug(
                    "Failed installing Three.js importmap injector script",
                    exc_info=True,
                )

        def createWindow(
            self, windowType: QtWebEngineWidgets.QWebEnginePage.WebWindowType
        ) -> QtWebEngineWidgets.QWebEnginePage:
            del windowType
            try:
                page = _ThreeJsWebEnginePage(self.profile(), self)
            except Exception:
                page = _ThreeJsWebEnginePage(self)

            disposed = {"done": False}

            def _dispose_popup() -> None:
                if disposed["done"]:
                    return
                disposed["done"] = True
                try:
                    page.deleteLater()
                except (RuntimeError, AttributeError):
                    logger.debug(
                        "Failed deleting Three.js popup WebEngine page",
                        exc_info=True,
                    )

            def handle_url_changed(url: QtCore.QUrl) -> None:
                if disposed["done"]:
                    return
                if url is None or not url.isValid() or url.isEmpty():
                    return
                target = str(url.toString() or "").strip()
                if not target or target.lower() == "about:blank":
                    return
                origin_url = ""
                with contextlib.suppress(Exception):
                    current_qurl = self.url()
                    origin_url = str(
                        current_qurl.toString() if current_qurl is not None else ""
                    ).strip()
                if _is_safe_external_browser_url(
                    target
                ) and _should_allow_webengine_navigation(
                    target,
                    current_url=origin_url,
                    is_user_typed=False,
                    is_main_frame=True,
                ):
                    QtGui.QDesktopServices.openUrl(url)
                else:
                    logger.warning(
                        "Blocked unsafe popup URL in Three.js viewer: %s", target
                    )
                safe_single_shot(page, 0, _dispose_popup)

            page.urlChanged.connect(handle_url_changed)
            safe_single_shot(page, 5000, _dispose_popup)
            return page

        def acceptNavigationRequest(  # noqa: N802 - Qt override
            self,
            url: QtCore.QUrl,
            nav_type,
            is_main_frame: bool,
        ) -> bool:
            try:
                target = str(url.toString() if url is not None else "").strip()
                current_url = ""
                with contextlib.suppress(Exception):
                    current_qurl = self.url()
                    current_url = str(
                        current_qurl.toString() if current_qurl is not None else ""
                    ).strip()
                page_cls = QtWebEngineWidgets.QWebEnginePage
                nav_enum = getattr(page_cls, "NavigationType", page_cls)
                typed_value = getattr(
                    nav_enum,
                    "NavigationTypeTyped",
                    getattr(page_cls, "NavigationTypeTyped", None),
                )
                is_user_typed = bool(
                    typed_value is not None and nav_type == typed_value
                )
                allow_set_html = bool(self._allow_next_set_html)
                if allow_set_html:
                    self._allow_next_set_html = False
                    if (
                        bool(is_main_frame)
                        and is_user_typed
                        and target.lower().startswith("data:text/html")
                    ):
                        return super().acceptNavigationRequest(
                            url, nav_type, is_main_frame
                        )
                decision, payload = _classify_threejs_navigation(
                    target,
                    current_url,
                    is_main_frame=bool(is_main_frame),
                    is_user_typed=is_user_typed,
                )
                if decision == "flybody":
                    self.flybody_command_requested.emit(payload[0], payload[1])
                    return False
                if decision == "brain3d":
                    self.region_picked.emit(payload[0])
                    return False
                if decision == "block":
                    return False
            except (ValueError, TypeError, RuntimeError, AttributeError):
                logger.debug(
                    "Failed inspecting Three.js navigation request URL",
                    exc_info=True,
                )
            return super().acceptNavigationRequest(url, nav_type, is_main_frame)

    _Page.__name__ = "_ThreeJsWebEnginePage"
    return _Page


def _ensure_webengine_loaded() -> bool:
    global QtWebEngineWidgets, QtWebEngineCore, _WEBENGINE_AVAILABLE
    global _ThreeJsWebEnginePage, _ThreeJsUrlRequestInterceptor
    if (
        _WEBENGINE_AVAILABLE
        and QtWebEngineWidgets is not None
        and _ThreeJsWebEnginePage is not None
    ):
        return True
    loaded = try_load_qtwebengine_widgets()
    if loaded is None:
        QtWebEngineWidgets = None  # type: ignore
        _WEBENGINE_AVAILABLE = False
        return False
    QtWebEngineWidgets = loaded
    if QtWebEngineCore is None:
        with contextlib.suppress(Exception):
            from qtpy import QtWebEngineCore as _qwe_core  # type: ignore

            QtWebEngineCore = _qwe_core
    _WEBENGINE_AVAILABLE = True
    if _ThreeJsWebEnginePage is None:
        _ThreeJsWebEnginePage = _build_threejs_webengine_page_class()
    if _ThreeJsUrlRequestInterceptor is None and QtWebEngineCore is not None:
        _ThreeJsUrlRequestInterceptor = build_annolid_request_interceptor_class(
            QtWebEngineCore
        )
    return True


if _WEBENGINE_AVAILABLE and QtWebEngineWidgets is not None:
    _ThreeJsWebEnginePage = _build_threejs_webengine_page_class()
    if QtWebEngineCore is not None:
        _ThreeJsUrlRequestInterceptor = build_annolid_request_interceptor_class(
            QtWebEngineCore
        )


def _create_ephemeral_web_profile(
    parent: Optional[QtCore.QObject],
) -> Optional[QtCore.QObject]:
    del parent
    if not _WEBENGINE_AVAILABLE:
        return None
    return create_ephemeral_web_profile(QtWebEngineWidgets)


def _apply_threejs_webengine_security_settings(settings: Any) -> None:
    """Disable high-risk QtWebEngine attributes across Qt5 and Qt6 enums."""
    if settings is None or QtWebEngineWidgets is None:
        return
    settings_cls = getattr(QtWebEngineWidgets, "QWebEngineSettings", None)
    if settings_cls is None:
        return
    attr_enum = getattr(settings_cls, "WebAttribute", settings_cls)
    for attr_name in (
        "LocalContentCanAccessRemoteUrls",
        "LocalContentCanAccessFileUrls",
        "JavascriptCanAccessClipboard",
        "AllowRunningInsecureContent",
        "AllowGeolocationOnInsecureOrigins",
    ):
        attr = getattr(attr_enum, attr_name, getattr(settings_cls, attr_name, None))
        if attr is not None:
            with contextlib.suppress(Exception):
                settings.setAttribute(attr, False)


class ThreeJsViewerWidget(QtWidgets.QWidget):
    """Embedded Three.js viewer for mesh and point-cloud files."""

    status_changed = QtCore.Signal(str)
    flybody_command_requested = QtCore.Signal(str, str)
    region_picked = QtCore.Signal(str)

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._web_view = None
        self._web_profile = None
        self._url_request_interceptor = None
        self._current_path: Optional[Path] = None
        self._active_model_url: Optional[str] = None
        self._load_generation: int = 0
        self._closing: bool = False
        self._realtime_frame_inflight: bool = False
        self._realtime_frame_sent_at: float = 0.0
        _ensure_webengine_loaded()
        self._build_ui()

    @property
    def webengine_available(self) -> bool:
        return bool(_WEBENGINE_AVAILABLE and self._web_view is not None)

    @staticmethod
    def _js_literal(value: object) -> str:
        """Encode JSON safely for embedding inside an HTML ``<script>`` tag."""
        return (
            json.dumps(value, ensure_ascii=False)
            .replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )

    def _build_viewer_html(
        self,
        *,
        title: str,
        model_url: str,
        model_ext: str,
        status_text: str,
        hints_text: str,
        enable_eye_control: bool = False,
        enable_hand_control: bool = False,
        pick_mode: str = "",
        object_region_map: dict[str, str] | None = None,
    ) -> str:
        escaped_title = self._js_literal(title)
        escaped_url = self._js_literal(model_url)
        escaped_ext = self._js_literal(model_ext)
        escaped_pick_mode = self._js_literal(str(pick_mode or ""))
        escaped_object_region_map = self._js_literal(dict(object_region_map or {}))
        safe_status_text = html.escape(str(status_text or ""), quote=True)
        safe_hints_text = html.escape(str(hints_text or ""), quote=True)
        return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <link rel="stylesheet" href="threejs/annolid_threejs_viewer.css" />
  <script type="importmap">
    {_THREEJS_LOCAL_IMPORTMAP}
  </script>
  <script>
    window.__annolidThreeTitle = {escaped_title};
    window.__annolidThreeModelUrl = {escaped_url};
    window.__annolidThreeModelExt = {escaped_ext};
    window.__annolidEnableEyeControl = {str(enable_eye_control).lower()};
    window.__annolidEnableHandControl = {str(enable_hand_control).lower()};
    window.__annolidThreePickMode = {escaped_pick_mode};
    window.__annolidThreeObjectRegionMap = {escaped_object_region_map};
  </script>
</head>
<body>
  <div id="annolidThreeRoot">
    <canvas id="annolidThreeCanvas"></canvas>
  </div>

  <details id="annolidThreeToolbar" open>
    <summary>3D controls</summary>
    <div class="tool-rows">
      <div class="tool-group" role="group" aria-label="View">
        <span aria-hidden="true">View</span>
        <button class="tool-btn" id="btnHome" aria-label="Reset Camera" title="Reset Camera">
          <svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M10 20v-6h4v6h5v-8h3L12 3 2 12h3v8h5z"/></svg>
        </button>
        <button class="tool-btn" id="btnViewX" aria-label="Sagittal (X) View" title="Sagittal (X) View">X</button>
        <button class="tool-btn" id="btnViewY" aria-label="Coronal (Y) View" title="Coronal (Y) View">Y</button>
        <button class="tool-btn" id="btnViewZ" aria-label="Axial (Z) View" title="Axial (Z) View">Z</button>
      </div>
      <div class="tool-group" role="group" aria-label="Flip">
        <span aria-hidden="true">Flip</span>
        <button class="tool-btn" id="btnFlipX" aria-label="Flip X" title="Flip X">X</button>
        <button class="tool-btn" id="btnFlipY" aria-label="Flip Y" title="Flip Y">Y</button>
        <button class="tool-btn" id="btnFlipZ" aria-label="Flip Z" title="Flip Z">Z</button>
      </div>
      <div class="tool-group" role="group" aria-label="Turn 90°">
        <span aria-hidden="true">Turn 90°</span>
        <button class="tool-btn" id="btnRotateX" aria-label="Rotate X 90°" title="Rotate X 90°">X</button>
        <button class="tool-btn" id="btnRotateY" aria-label="Rotate Y 90°" title="Rotate Y 90°">Y</button>
        <button class="tool-btn" id="btnRotateZ" aria-label="Rotate Z 90°" title="Rotate Z 90°">Z</button>
      </div>
      <div class="tool-group" id="toolGroupObjectTransform" role="group" aria-label="Position">
        <span aria-hidden="true">Position</span>
        <button class="tool-btn" id="btnToggleMoveMode" aria-pressed="false" title="Move mode (or hold Shift while dragging)" aria-label="Toggle move mode">
          <svg viewBox="0 0 24 24" width="18" height="18">
            <path fill="currentColor" d="M12 2l3 3h-2v4h4V7l3 3-3 3v-2h-4v4h2l-3 3-3-3h2v-4H7v2l-3-3 3-3v2h4V5H9l3-3z"/>
          </svg>
        </button>
        <button class="tool-btn" id="btnCenterObject" title="Center loaded object" aria-label="Center object">
          <svg viewBox="0 0 24 24" width="18" height="18">
            <path fill="currentColor" d="M11 3v2.07A7.002 7.002 0 005.07 11H3v2h2.07A7.002 7.002 0 0011 18.93V21h2v-2.07A7.002 7.002 0 0018.93 13H21v-2h-2.07A7.002 7.002 0 0013 5.07V3h-2zm1 4a5 5 0 110 10 5 5 0 010-10zm0 3a2 2 0 100 4 2 2 0 000-4z"/>
          </svg>
        </button>
        <button class="tool-btn" id="btnResetObjectMove" title="Reset object translation" aria-label="Reset object move">
          <svg viewBox="0 0 24 24" width="18" height="18">
            <path fill="currentColor" d="M12 5V2L7 7l5 5V9c2.76 0 5 2.24 5 5a5 5 0 01-8.66 3.54l-1.42 1.42A7 7 0 1019 14c0-3.87-3.13-7-7-7z"/>
          </svg>
        </button>
      </div>
      <div class="tool-group" role="group" aria-label="Display">
        <span aria-hidden="true">Display</span>
        <button class="tool-btn" id="btnToggleAxes" aria-pressed="false" aria-label="Toggle Axes" title="Toggle Axes">
          <svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M13 1.07V9h7c.55 0 1 .45 1 1v2c0 .55-.45 1-1 1h-7v7.93c0 .55-.45 1-1 1h-2c-.55 0-1-.45-1-1V13H3c-.55 0-1-.45-1-1v-2c0-.55.45-1 1-1h7V1.07c0-.55.45-1 1-1h2c.55 0 1 .45 1 1z"/></svg>
        </button>
        <button class="tool-btn" id="btnToggleTheme" aria-pressed="false" aria-label="Light theme" title="Toggle Theme">
          <svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M12 22c5.52 0 10-4.48 10-10S17.52 2 12 2 2 6.48 2 12s4.48 10 10 10zm1-17.93c3.94.49 7 3.85 7 7.93s-3.06 7.44-7 7.93V4.07z"/></svg>
        </button>
        <button class="tool-btn" id="btnToggleAutoRotate" aria-pressed="false" aria-label="Auto Rotate" title="Auto Rotate">
          <svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M12 4V1L8 5l4 4V6c3.31 0 6 2.69 6 6 0 1.01-.25 1.97-.7 2.8l1.46 1.46A7.93 7.93 0 0020 12c0-4.42-3.58-8-8-8zm0 14c-3.31 0-6-2.69-6-6 0-1.01.25-1.97.7-2.8L5.24 7.74A7.93 7.93 0 004 12c0 4.42 3.58 8 8 8v3l4-4-4-4v3z"/></svg>
        </button>
        <button class="tool-btn" id="btnToggleRealtime" aria-pressed="true" aria-label="Toggle Real-time Updates" title="Toggle Real-time Updates">
        <svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-1 14H9V8h2v8zm4 0h-2V8h2v8z"/></svg>
      </button>
      </div>
      <div class="tool-group" role="group" aria-label="Inspect">
        <span aria-hidden="true">Inspect</span>
        <button class="tool-btn" id="btnToggleWireframe" aria-pressed="false" aria-label="Toggle Mesh Wireframe (W)" title="Toggle Mesh Wireframe (W)" hidden>Wire</button>
        <button class="tool-btn" id="btnPointSizeDown" aria-label="Decrease Point Size ([)" title="Decrease Point Size ([)" hidden>P-</button>
        <button class="tool-btn" id="btnPointSizeUp" aria-label="Increase Point Size (])" title="Increase Point Size (])" hidden>P+</button>
        <button class="tool-btn" id="btnToggleVolumePanel" aria-pressed="false" aria-label="Volume Look" title="Volume Look" hidden>
        <svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M4 7h10v2H4V7Zm0 8h16v2H4v-2Zm0-4h16v2H4v-2Zm12-5h4v4h-4V6Zm-6 8h4v4h-4v-4Z"/></svg>
      </button>
      </div>
    </div>
  </details>

  <div id="annolidThreeIndicators">
    <div class="indicator" id="indRotate">Rotating</div>
    <div class="indicator" id="indPan">Panning</div>
    <div class="indicator" id="indZoom">Zooming</div>
  </div>

  <div id="annolidThreeTimeline" hidden>
    <button class="timeline-btn" id="btnSimulationPlay" title="Play or pause simulation">Play</button>
    <input id="simulationFrameSlider" type="range" min="0" max="0" step="1" value="0" />
    <span id="simulationFrameLabel">Frame 0 / 0</span>
  </div>
  <div id="annolidThreeMeta" hidden></div>
  <div id="annolidThreeFlybodyControls" hidden></div>
  <div id="annolidThreeLegend" hidden></div>
  <div id="annolidThreeCategoryPanel" hidden></div>
  <div id="annolidThreeVolumePanel" hidden></div>

  <div id="annolidThreeStatus">{safe_status_text}</div>
  <div id="annolidThreeHints">{safe_hints_text}</div>
  <script type="module" src="threejs/annolid_threejs_viewer.js"></script>
</body>
</html>
        """.strip()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        if not _WEBENGINE_AVAILABLE:
            placeholder = QtWidgets.QLabel(
                "Qt WebEngine is unavailable. Three.js canvas is disabled.", self
            )
            placeholder.setWordWrap(True)
            placeholder.setAlignment(QtCore.Qt.AlignCenter)
            layout.addWidget(placeholder, 1)
            return

        self._web_view = QtWebEngineWidgets.QWebEngineView(self)
        try:
            self._web_profile = _create_ephemeral_web_profile(self._web_view)
            if self._web_profile is not None:
                self._attach_profile_security_guards(self._web_profile)
                page = _ThreeJsWebEnginePage(self._web_profile, self._web_view)
            else:
                page = _ThreeJsWebEnginePage(self._web_view)
            page.flybody_command_requested.connect(self.flybody_command_requested.emit)
            page.region_picked.connect(self.region_picked.emit)
            self._web_view.setPage(page)
        except (RuntimeError, TypeError, AttributeError, ValueError):
            logger.debug(
                "Failed attaching custom Three.js WebEngine page",
                exc_info=True,
            )
        try:
            _apply_threejs_webengine_security_settings(self._web_view.settings())
        except (RuntimeError, TypeError, AttributeError, ValueError):
            logger.debug(
                "Failed configuring Three.js WebEngine security attributes",
                exc_info=True,
            )
        layout.addWidget(self._web_view, 1)

    def _attach_profile_security_guards(self, profile: Any) -> None:
        """Install SSRF request interceptor and block drive-by downloads on the profile."""
        if _ThreeJsUrlRequestInterceptor is not None:
            setter = getattr(profile, "setUrlRequestInterceptor", None)
            if callable(setter):
                try:
                    interceptor = _ThreeJsUrlRequestInterceptor(profile)
                    setter(interceptor)
                    self._url_request_interceptor = interceptor
                except Exception:
                    logger.debug(
                        "Failed attaching Three.js URL request interceptor",
                        exc_info=True,
                    )
        dl_signal = getattr(profile, "downloadRequested", None)
        if dl_signal is not None and hasattr(dl_signal, "connect"):
            with contextlib.suppress(Exception):
                dl_signal.connect(self._on_download_requested)

    @staticmethod
    def _on_download_requested(download: Any) -> None:
        url_text = ""
        with contextlib.suppress(Exception):
            url_obj = (
                download.url() if callable(getattr(download, "url", None)) else None
            )
            url_text = str(url_obj.toString() if url_obj is not None else "")
        logger.warning(
            "Blocked unexpected download in Three.js viewer: %s",
            url_text or "unknown URL",
        )
        cancel_fn = getattr(download, "cancel", None)
        if callable(cancel_fn):
            with contextlib.suppress(Exception):
                cancel_fn()

    def _release_active_model_token(self, *, keep_url: Optional[str] = None) -> None:
        old_url = getattr(self, "_active_model_url", None)
        if old_url and old_url != keep_url:
            _unregister_threejs_http_model(old_url)
        if keep_url is None:
            self._active_model_url = None

    def _bump_load_generation(self) -> int:
        gen = int(getattr(self, "_load_generation", 0)) + 1
        self._load_generation = gen
        return gen

    def _run_js(self, code: str, callback=None) -> None:
        web_view = getattr(self, "_web_view", None)
        if getattr(self, "_closing", False) or web_view is None:
            return
        try:
            page = web_view.page()
            if page is None:
                return
            if callback is None:
                page.runJavaScript(code)
            else:
                page.runJavaScript(code, callback)
        except (RuntimeError, AttributeError):
            logger.debug(
                "Ignored Three.js runJavaScript during teardown", exc_info=True
            )

    def set_viewer_active(self, active: bool) -> None:
        """Pause or resume the embedded Three.js render loop to save GPU/CPU when hidden."""
        flag = "true" if active else "false"
        js_code = f"if (window.__annolidSetViewerActive) window.__annolidSetViewerActive({flag});"
        run_js = getattr(self, "_run_js", None)
        if callable(run_js):
            run_js(js_code)
        else:
            ThreeJsViewerWidget._run_js(self, js_code)

    def showEvent(self, event: QtGui.QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self.set_viewer_active(True)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:  # noqa: N802 - Qt override
        self.set_viewer_active(False)
        super().hideEvent(event)

    def _set_viewer_html(
        self,
        html_content: str,
        base_url: Optional[QtCore.QUrl] = None,
    ) -> None:
        """Load trusted HTML through ``page.setHtml`` so the Python override runs."""
        if self._web_view is None:
            return
        page = None
        page_fn = getattr(self._web_view, "page", None)
        if callable(page_fn):
            with contextlib.suppress(Exception):
                page = page_fn()
        if page is not None and callable(getattr(page, "setHtml", None)):
            if base_url is None:
                page.setHtml(html_content)
            else:
                page.setHtml(html_content, base_url)
            return
        if base_url is None:
            self._web_view.setHtml(html_content)
        else:
            self._web_view.setHtml(html_content, base_url)

    def _set_viewer_url(self, qurl: QtCore.QUrl) -> None:
        """Navigate through ``page.setUrl`` when available so guards stay synchronized."""
        if self._web_view is None:
            return
        page = None
        page_fn = getattr(self._web_view, "page", None)
        if callable(page_fn):
            with contextlib.suppress(Exception):
                page = page_fn()
        if page is not None and callable(getattr(page, "setUrl", None)):
            page.setUrl(qurl)
            return
        self._web_view.setUrl(qurl)

    def init_viewer(
        self, enable_eye_control: bool = False, enable_hand_control: bool = False
    ) -> None:
        """Initialize the Three.js viewer HTML without loading a model."""
        if getattr(self, "_closing", False) or self._web_view is None:
            return
        if self._current_path is not None:
            # If model is already loaded, just update control states
            self.set_eye_control(enable_eye_control)
            self.set_hand_control(enable_hand_control)
            return

        self._release_active_model_token()
        self._bump_load_generation()
        base = _ensure_threejs_http_server()
        base_url = QtCore.QUrl(base + "/")
        viewer_html = self._build_viewer_html(
            title="Real-time",
            model_url="",
            model_ext="",
            status_text="Starting real-time viewer…",
            hints_text="Real-time inference mode active.",
            enable_eye_control=enable_eye_control,
            enable_hand_control=enable_hand_control,
        )
        self._set_viewer_html(viewer_html, base_url)
        logger.info("Initialized empty Three.js viewer for real-time mode")

    def update_realtime_data(
        self, qimage: QtGui.QImage, detections: List[dict]
    ) -> None:
        """Stream base64-encoded frame and detections to the Three.js canvas."""
        if getattr(self, "_closing", False) or self._web_view is None:
            return

        import base64
        from qtpy.QtCore import QBuffer, QIODevice

        has_image = qimage is not None and not qimage.isNull()
        now = time.monotonic()
        if has_image and getattr(self, "_realtime_frame_inflight", False):
            sent_at = float(getattr(self, "_realtime_frame_sent_at", 0.0))
            if (now - sent_at) < _REALTIME_INFLIGHT_WATCHDOG_S:
                # Drop intermediate JPEG frame while the previous IPC decode is in flight.
                return
            self._realtime_frame_inflight = False

        base64_data = ""
        frame_width = 0
        frame_height = 0
        if has_image:
            # Convert QImage to base64 JPEG
            frame_width = int(qimage.width())
            frame_height = int(qimage.height())
            buffer = QBuffer()
            try:
                buffer.open(QIODevice.WriteOnly)
                qimage.save(buffer, "JPG", 80)
                base64_data = base64.b64encode(buffer.data().data()).decode("utf-8")
            finally:
                buffer.close()

        # Prepare detections JSON
        # We only pass keys that Three.js logic expects: behavior, confidence, keypoints, keypoints_pixels
        minimal_detections = []
        for det in detections:
            minimal_detections.append(
                {
                    "behavior": det.get("behavior"),
                    "confidence": det.get("confidence"),
                    "keypoints": det.get("keypoints"),
                    "keypoints_pixels": det.get("keypoints_pixels"),
                    "metadata": det.get("metadata", {}),
                }
            )

        js_code = (
            "if (window.updateRealtimeData) { "
            f"window.updateRealtimeData({self._js_literal(base64_data)}, "
            f"{self._js_literal(minimal_detections)}, {frame_width}, {frame_height});"
            "}"
        )
        if base64_data:
            self._realtime_frame_inflight = True
            self._realtime_frame_sent_at = now

            def _mark_done(_result: object = None) -> None:
                self._realtime_frame_inflight = False

            self._run_js(js_code, _mark_done)
        else:
            self._run_js(js_code)

    def zoom_view(self, factor: float) -> None:
        """Apply toolbar zoom to the embedded Three.js camera."""
        try:
            value = max(0.1, min(10.0, float(factor)))
        except Exception:
            value = 1.0
        js_code = f"if (window.annolidZoomView) window.annolidZoomView({value});"
        run_js = getattr(self, "_run_js", None)
        if callable(run_js):
            run_js(js_code)
        else:
            ThreeJsViewerWidget._run_js(self, js_code)

    def reset_view(self) -> None:
        """Reset the embedded Three.js camera for toolbar fit/original actions."""
        js_code = "if (window.annolidResetView) window.annolidResetView();"
        run_js = getattr(self, "_run_js", None)
        if callable(run_js):
            run_js(js_code)
        else:
            ThreeJsViewerWidget._run_js(self, js_code)

    def set_eye_control(self, enabled: bool) -> None:
        """Dynamically enable/disable eye control in the JS viewer."""
        js_code = f"window.__annolidEnableEyeControl = {str(enabled).lower()};"
        run_js = getattr(self, "_run_js", None)
        if callable(run_js):
            run_js(js_code)
        else:
            ThreeJsViewerWidget._run_js(self, js_code)

    def set_hand_control(self, enabled: bool) -> None:
        """Dynamically enable/disable hand control in the JS viewer."""
        js_code = f"window.__annolidEnableHandControl = {str(enabled).lower()};"
        run_js = getattr(self, "_run_js", None)
        if callable(run_js):
            run_js(js_code)
        else:
            ThreeJsViewerWidget._run_js(self, js_code)

    def load_model(
        self,
        model_path: str | Path,
        *,
        pick_mode: str = "",
        object_region_map: dict[str, str] | None = None,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"3D model not found: {path}")
        if not supports_threejs_canvas(path):
            raise ValueError(
                f"Unsupported Three.js canvas format: {path.suffix.lower() or '<none>'}"
            )
        if getattr(self, "_closing", False) or self._web_view is None:
            raise RuntimeError("Qt WebEngine is unavailable")

        self._current_path = path
        self._bump_load_generation()
        started = time.perf_counter()
        base = _ensure_threejs_http_server()
        model_url = _register_threejs_http_model(path)
        self._release_active_model_token(keep_url=model_url)
        self._active_model_url = model_url
        base_url = QtCore.QUrl(base + "/")
        viewer_html = self._build_viewer_html(
            title=path.name,
            model_url=model_url,
            model_ext=path.suffix.lower(),
            status_text=f"Loading {path.name}…",
            hints_text="Drag: rotate | Wheel: zoom | Right-drag: pan",
            pick_mode=pick_mode,
            object_region_map=object_region_map,
        )
        self._set_viewer_html(viewer_html, base_url)
        self.status_changed.emit(f"Loaded 3D model: {path.name}")
        logger.info(
            "Loading Three.js canvas model: %s (%.1fms)",
            path,
            (time.perf_counter() - started) * 1000.0,
        )

    def load_simulation_payload(
        self,
        payload_path: str | Path,
        *,
        title: str,
        asset_roots: dict[str, str | Path] | None = None,
    ) -> None:
        path = Path(payload_path)
        if not path.exists():
            raise FileNotFoundError(f"Simulation payload not found: {path}")
        if getattr(self, "_closing", False) or self._web_view is None:
            raise RuntimeError("Qt WebEngine is unavailable")

        started = time.perf_counter()
        self._current_path = path
        self._bump_load_generation()
        base = _ensure_threejs_http_server()
        model_url = _register_threejs_http_model(path, asset_roots=asset_roots)
        self._release_active_model_token(keep_url=model_url)
        self._active_model_url = model_url
        base_url = QtCore.QUrl(base + "/")
        viewer_html = self._build_viewer_html(
            title=title,
            model_url=model_url,
            model_ext=".json",
            status_text=f"Loading simulation {title}…",
            hints_text="Play: animate frames | Slider: scrub | Drag: rotate | Wheel: zoom",
        )
        self._set_viewer_html(viewer_html, base_url)
        self.status_changed.emit(f"Loaded simulation: {title}")
        logger.info(
            "Loading Three.js simulation payload: %s (prepared in %.1fms)",
            path,
            (time.perf_counter() - started) * 1000.0,
        )

    def update_simulation_payload(
        self,
        payload_path: str | Path,
        *,
        title: str,
        asset_roots: dict[str, str | Path] | None = None,
    ) -> None:
        path = Path(payload_path)
        if not path.exists():
            raise FileNotFoundError(f"Simulation payload not found: {path}")
        if getattr(self, "_closing", False) or self._web_view is None:
            raise RuntimeError("Qt WebEngine is unavailable")

        self._current_path = path
        generation = self._bump_load_generation()
        model_url = _register_threejs_http_model(path, asset_roots=asset_roots)
        self._release_active_model_token(keep_url=model_url)
        self._active_model_url = model_url
        page = self._web_view.page()

        def _apply_update(ready: object) -> None:
            if (
                getattr(self, "_closing", False)
                or self._web_view is None
                or int(getattr(self, "_load_generation", 0)) != generation
            ):
                return
            if ready is True:
                js_code = (
                    "window.__annolidLoadSimulationPayloadFromUrl && "
                    f"window.__annolidLoadSimulationPayloadFromUrl({self._js_literal(model_url)}, {self._js_literal(title)});"
                )
                try:
                    page.runJavaScript(js_code)
                except (RuntimeError, AttributeError):
                    return
                self.status_changed.emit(f"Updated simulation: {title}")
                return
            self.load_simulation_payload(path, title=title, asset_roots=asset_roots)

        page.runJavaScript(
            "typeof window.__annolidLoadSimulationPayloadFromUrl === 'function';",
            _apply_update,
        )

    def current_model_path(self) -> Optional[str]:
        if self._current_path is None:
            return None
        return str(self._current_path)

    def load_url(self, url: str) -> None:
        if getattr(self, "_closing", False) or self._web_view is None:
            raise RuntimeError("Qt WebEngine is unavailable")
        target = str(url or "").strip()
        decision, _payload = _classify_threejs_navigation(
            target,
            "",
            is_main_frame=True,
            is_user_typed=True,
        )
        if not target or decision != "allow":
            raise ValueError(f"Blocked unsafe URL in Three.js viewer: {target}")
        self._current_path = None
        self._release_active_model_token()
        self._bump_load_generation()
        self._set_viewer_url(QtCore.QUrl(target))
        self.status_changed.emit(f"Loading URL: {target}")

    @staticmethod
    def build_3d_pose_skeleton_html(
        skeleton_payload: dict,
        *,
        title: str = "Annolid 3D Pose Skeleton",
    ) -> str:
        """Build self-contained Three.js HTML to animate triangulated 3D animal skeletons."""
        safe_title = html.escape(str(title or "Annolid 3D Pose Skeleton"))
        payload_js = (
            json.dumps(skeleton_payload, ensure_ascii=False)
            .replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
        local_importmap = json.dumps(
            {
                "imports": {
                    "three": "./threejs/three.module.min.js",
                    "three/examples/jsm/controls/OrbitControls.js": "./threejs/three_orbit_controls.min.js",
                }
            }
        )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  html, body {{ margin: 0; height: 100%; overflow: hidden; background: #0f172a; color: #f8fafc; font-family: system-ui, sans-serif; }}
  #hud {{ position: fixed; top: 10px; left: 12px; z-index: 10; background: rgba(15,23,42,0.82); padding: 8px 12px; border-radius: 8px; border: 1px solid #334155; display: flex; gap: 10px; align-items: center; }}
  #hud button {{ background: #2563eb; color: #fff; border: none; border-radius: 4px; padding: 4px 10px; cursor: pointer; }}
</style>
<script type="importmap">{local_importmap}</script>
</head>
<body>
<div id="hud">
  <strong>{safe_title}</strong>
  <button id="playBtn">Play</button>
  <input id="scrubber" type="range" min="0" max="0" value="0" />
  <span id="frameLbl">Frame 0</span>
</div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/examples/jsm/controls/OrbitControls.js';

const DATA = {payload_js};
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0f172a);
const camera = new THREE.PerspectiveCamera(50, window.innerWidth / window.innerHeight, 0.1, 2000);
const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
scene.add(new THREE.GridHelper(60, 20, 0x334155, 0x1e293b));
scene.add(new THREE.AxesHelper(10));
scene.add(new THREE.AmbientLight(0xffffff, 0.9));

// Right-handed Z-up (x, y, z) -> Three.js Y-up (x, z, -y) with det = +1
const center = (DATA.bounds && DATA.bounds.center) ? DATA.bounds.center : [0, 0, 0];
camera.position.set(center[0] + 30, center[2] + 25, -center[1] + 30);
controls.target.set(center[0], center[2], -center[1]);
controls.update();

const kpCount = (DATA.keypoints || []).length;
const spheres = [];
const sphereGeo = new THREE.SphereGeometry(0.45, 12, 12);
for (let i = 0; i < kpCount; i++) {{
  const mat = new THREE.MeshStandardMaterial({{ color: new THREE.Color().setHSL(i / Math.max(1, kpCount), 0.85, 0.6) }});
  const mesh = new THREE.Mesh(sphereGeo, mat);
  scene.add(mesh);
  spheres.push(mesh);
}}
const edgePairs = DATA.edges || [];
const lineGeo = new THREE.BufferGeometry();
const linePositions = new Float32Array(Math.max(1, edgePairs.length) * 6);
lineGeo.setAttribute('position', new THREE.BufferAttribute(linePositions, 3));
const boneLines = new THREE.LineSegments(lineGeo, new THREE.LineBasicMaterial({{ color: 0x38bdf8 }}));
scene.add(boneLines);

const scrubber = document.getElementById('scrubber');
const frameLbl = document.getElementById('frameLbl');
const playBtn = document.getElementById('playBtn');
const frames = DATA.frames || [];
scrubber.max = Math.max(0, frames.length - 1);
let curIdx = 0;
let playing = false;

function renderPoseFrame(idx) {{
  if (!frames.length) return;
  curIdx = Math.max(0, Math.min(frames.length - 1, idx));
  scrubber.value = String(curIdx);
  const fr = frames[curIdx];
  frameLbl.textContent = `Frame ${{fr.frame}} (${{(fr.time_s || 0).toFixed(2)}}s)`;
  const pts = fr.points || [];
  for (let i = 0; i < kpCount; i++) {{
    const p = pts[i];
    if (p && p.length >= 3) {{
      spheres[i].visible = true;
      spheres[i].position.set(p[0], p[2], -p[1]);
    }} else {{
      spheres[i].visible = false;
    }}
  }}
  let ptr = 0;
  for (const [a, b] of edgePairs) {{
    const pa = pts[a], pb = pts[b];
    if (pa && pb) {{
      linePositions[ptr++] = pa[0]; linePositions[ptr++] = pa[2]; linePositions[ptr++] = -pa[1];
      linePositions[ptr++] = pb[0]; linePositions[ptr++] = pb[2]; linePositions[ptr++] = -pb[1];
    }} else {{
      for (let k = 0; k < 6; k++) linePositions[ptr++] = 0;
    }}
  }}
  lineGeo.attributes.position.needsUpdate = true;
}}

scrubber.addEventListener('input', () => renderPoseFrame(parseInt(scrubber.value, 10) || 0));
playBtn.addEventListener('click', () => {{ playing = !playing; playBtn.textContent = playing ? 'Pause' : 'Play'; }});
renderPoseFrame(0);

let lastTick = performance.now();
const fps = Math.max(1, Number(DATA.fps) || 30);
let rafId = 0;
let viewerActive = true;

function onResize() {{
  const width = Math.max(1, window.innerWidth || 800);
  const height = Math.max(1, window.innerHeight || 600);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
}}
window.addEventListener('resize', onResize);

function animate(now) {{
  rafId = 0;
  if (!viewerActive || document.hidden) return;
  if (playing && frames.length > 1 && (now - lastTick) >= (1000 / fps)) {{
    lastTick = now;
    renderPoseFrame((curIdx + 1) % frames.length);
  }}
  controls.update();
  renderer.render(scene, camera);
  rafId = requestAnimationFrame(animate);
}}

function syncRenderLoop() {{
  if (!viewerActive || document.hidden) {{
    if (rafId) {{
      cancelAnimationFrame(rafId);
      rafId = 0;
    }}
    return;
  }}
  if (!rafId) {{
    lastTick = performance.now();
    rafId = requestAnimationFrame(animate);
  }}
}}

window.__annolidSetViewerActive = (active) => {{
  viewerActive = active !== false;
  syncRenderLoop();
}};
document.addEventListener('visibilitychange', syncRenderLoop);

window.addEventListener('beforeunload', () => {{
  viewerActive = false;
  if (rafId) cancelAnimationFrame(rafId);
  window.removeEventListener('resize', onResize);
  document.removeEventListener('visibilitychange', syncRenderLoop);
  controls.dispose();
  sphereGeo.dispose();
  for (const s of spheres) s.material?.dispose?.();
  lineGeo.dispose();
  boneLines.material?.dispose?.();
}}, {{ once: true }});

syncRenderLoop();
</script>
</body>
</html>"""

    def load_3d_pose_skeleton(
        self,
        skeleton_payload: dict | str | Path,
        *,
        title: str = "Annolid 3D Pose Skeleton",
    ) -> str:
        """Stream a triangulated 3D pose skeleton payload directly into the Three.js viewer."""
        if isinstance(skeleton_payload, (str, Path)):
            p = Path(skeleton_payload).expanduser().resolve()
            payload = json.loads(p.read_text(encoding="utf-8"))
            self._current_path = p
        else:
            payload = dict(skeleton_payload)
        viewer_html = self.build_3d_pose_skeleton_html(payload, title=title)
        if not getattr(self, "_closing", False) and self._web_view is not None:
            self._release_active_model_token()
            self._bump_load_generation()
            base = _ensure_threejs_http_server()
            self._set_viewer_html(viewer_html, QtCore.QUrl(base + "/"))
            self.status_changed.emit(f"Loaded 3D pose skeleton: {title}")
        return viewer_html

    def clear_model(self) -> None:
        self._current_path = None
        self._release_active_model_token()
        self._bump_load_generation()
        self._realtime_frame_inflight = False
        if not getattr(self, "_closing", False) and self._web_view is not None:
            try:
                self._set_viewer_html("")
            except (RuntimeError, AttributeError):
                logger.debug(
                    "Failed clearing Three.js WebEngine HTML",
                    exc_info=True,
                )

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Release WebEngine page/profile in deterministic order."""
        self._closing = True
        self._bump_load_generation()
        self._realtime_frame_inflight = False
        self._release_active_model_token()
        try:
            view = self._web_view
            profile = self._web_profile
            self._web_view = None
            self._web_profile = None
            self._url_request_interceptor = None
            release_webengine_view(view, profile)
        finally:
            super().closeEvent(event)
