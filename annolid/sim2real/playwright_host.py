"""Three.js static HTTP server and Playwright headless WebGL capture lifecycle.

Centralizes the localhost static asset server and headless Chromium capture loop
shared across 3D Three.js synthetic dataset generators (Mouse 3D, Rat NCAP 3D).
Playwright is imported lazily inside :func:`capture_threejs_scenarios` so lean
Annolid installs can import this module without optional browser dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import http.server
import importlib.util
import logging
from pathlib import Path
import socketserver
import threading
from typing import Any, Callable, Mapping, Optional, Sequence
from urllib.parse import urlencode

import cv2
import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "CHROMIUM_WEBGL_ARGS",
    "CapturedThreeJSFrame",
    "DEFAULT_DATASET_READY_SELECTOR",
    "DEFAULT_PAGE_TIMEOUT_MS",
    "capture_threejs_scenarios",
    "is_playwright_available",
    "start_static_server",
]

CHROMIUM_WEBGL_ARGS: tuple[str, ...] = (
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-unsafe-swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
)
DEFAULT_DATASET_READY_SELECTOR = "#c[data-dataset-ready='true']"
DEFAULT_PAGE_TIMEOUT_MS = 120_000


@dataclass(frozen=True)
class CapturedThreeJSFrame:
    """Raw frame outputs captured from a Three.js dataset scene via Playwright."""

    scenario_index: int
    scenario: str
    frame_index: int
    global_frame_index: int
    payload: dict[str, Any]
    seg_payload: dict[str, Any]
    bgr: np.ndarray


class _QuietHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _ThreadingTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_static_server(
    root_dir: Path,
) -> tuple[_ThreadingTCPServer, str, threading.Thread]:
    """Start a localhost-only threaded HTTP server scoped strictly to ``root_dir``."""
    handler = functools.partial(_QuietHTTPRequestHandler, directory=str(root_dir))
    server = _ThreadingTCPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", thread


start_static_server = _start_static_server


def is_playwright_available() -> bool:
    """Return True when the optional ``playwright`` package is importable."""
    return importlib.util.find_spec("playwright") is not None


def capture_threejs_scenarios(
    *,
    root_dir: Path,
    scene_name: str,
    scenarios: Sequence[str],
    frames_per_scenario: int,
    width: int,
    height: int,
    build_query: Callable[[int, str], Mapping[str, Any]],
    on_frame: Callable[[CapturedThreeJSFrame], None],
    on_scenario_start: Optional[Callable[[int, str], None]] = None,
    ready_selector: str = DEFAULT_DATASET_READY_SELECTOR,
    timeout_ms: int = DEFAULT_PAGE_TIMEOUT_MS,
    cancel_event: Optional[threading.Event] = None,
    server_factory: Optional[
        Callable[[], tuple[_ThreadingTCPServer, str, threading.Thread]]
    ] = None,
) -> None:
    """Host ``root_dir`` over localhost and capture Three.js WebGL frames via Playwright."""
    from playwright.sync_api import sync_playwright

    server, base_url, _thread = (
        server_factory()
        if server_factory is not None
        else _start_static_server(root_dir)
    )
    global_frame_idx = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=list(CHROMIUM_WEBGL_ARGS),
            )
            page = None
            try:
                page = browser.new_page(
                    viewport={"width": int(width), "height": int(height)}
                )
                # Restrict Chromium subresources strictly to the local asset server.
                allowed_prefix = base_url.rstrip("/") + "/"
                try:
                    page.route(
                        "**/*",
                        lambda route: (
                            route.continue_()
                            if str(route.request.url).startswith(
                                (allowed_prefix, "data:", "blob:", "about:")
                            )
                            else route.abort()
                        ),
                    )
                except Exception as exc:
                    logger.debug(
                        "Unable to register Playwright localhost route guard: %s", exc
                    )
                for s_idx, scenario in enumerate(scenarios):
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Three.js dataset capture cancelled.")
                    query_dict = dict(build_query(s_idx, scenario))
                    url = f"{base_url}/{scene_name}?{urlencode(query_dict)}"
                    if on_scenario_start is not None:
                        on_scenario_start(s_idx, scenario)
                    page.goto(url, wait_until="load", timeout=int(timeout_ms))
                    page.wait_for_selector(ready_selector, timeout=int(timeout_ms))

                    for f_idx in range(int(frames_per_scenario)):
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError(
                                "Three.js dataset capture cancelled."
                            )
                        cur_global_idx = global_frame_idx
                        global_frame_idx += 1
                        payload = page.evaluate(
                            "idx => window.annolidPoseDataset.setFrame(idx)",
                            f_idx,
                        )
                        seg_payload = page.evaluate(
                            "() => window.annolidPoseDataset.captureSegmentationMasks()"
                        )
                        png_bytes = page.screenshot(type="png")
                        img_arr = np.frombuffer(png_bytes, dtype=np.uint8)
                        bgr = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
                        if bgr is None:
                            continue
                        on_frame(
                            CapturedThreeJSFrame(
                                scenario_index=s_idx,
                                scenario=scenario,
                                frame_index=f_idx,
                                global_frame_index=cur_global_idx,
                                payload=payload if isinstance(payload, dict) else {},
                                seg_payload=(
                                    seg_payload if isinstance(seg_payload, dict) else {}
                                ),
                                bgr=bgr,
                            )
                        )
            finally:
                if page is not None:
                    try:
                        page.close()
                    except Exception as exc:
                        logger.debug("Ignoring Playwright page close error: %s", exc)
                try:
                    browser.close()
                except Exception as exc:
                    logger.debug("Ignoring Playwright browser close error: %s", exc)
    finally:
        server.shutdown()
        server.server_close()
        if _thread is not None and hasattr(_thread, "join"):
            _thread.join(timeout=2.0)
