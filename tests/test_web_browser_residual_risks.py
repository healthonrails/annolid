from __future__ import annotations

import asyncio
import json
import os
import sys
import types
from pathlib import Path

import pytest

from annolid.core.agent.tools import mcp_browser as mcp_browser_mod
from annolid.gui.widgets.web_viewer import WebViewerWidget


def test_webengine_subresource_request_policy_and_interceptor() -> None:
    from qtpy import QtCore

    from annolid.gui.widgets.web_viewer_helpers import _should_allow_webengine_request
    from annolid.gui.widgets.web_viewer_page import (
        build_annolid_request_interceptor_class,
    )

    # Cloud metadata is blocked unconditionally regardless of first-party origin.
    assert (
        _should_allow_webengine_request(
            "http://169.254.169.254/latest/meta-data/",
            first_party_url="https://example.org/",
        )
        is False
    )
    assert (
        _should_allow_webengine_request(
            "http://169.254.169.254/latest/meta-data/",
            first_party_url="http://127.0.0.1:6006/",
        )
        is False
    )
    # Public pages cannot issue subresource requests to private/loopback/file targets.
    assert (
        _should_allow_webengine_request(
            "http://127.0.0.1:8080/api/secret",
            first_party_url="https://example.org/page",
        )
        is False
    )
    assert (
        _should_allow_webengine_request(
            "ws://localhost:9222/devtools/browser",
            first_party_url="https://example.org/page",
        )
        is False
    )
    assert (
        _should_allow_webengine_request(
            "file:///etc/passwd",
            first_party_url="https://example.org/page",
        )
        is False
    )
    # Localhost and local file documents may load their own local assets and public URLs.
    assert (
        _should_allow_webengine_request(
            "http://127.0.0.1:6006/data/scalars",
            first_party_url="http://127.0.0.1:6006/",
        )
        is True
    )
    assert (
        _should_allow_webengine_request(
            "file:///tmp/docs/fig.png",
            first_party_url="file:///tmp/docs/",
        )
        is True
    )
    assert (
        _should_allow_webengine_request(
            "https://cdn.example.org/app.js",
            first_party_url="https://example.org/page",
        )
        is True
    )

    class _BaseInterceptor:
        def __init__(self, parent=None) -> None:
            self.parent = parent

    interceptor_cls = build_annolid_request_interceptor_class(
        types.SimpleNamespace(QWebEngineUrlRequestInterceptor=_BaseInterceptor)
    )
    assert interceptor_cls is not None
    interceptor = interceptor_cls()

    class _FakeInfo:
        def __init__(self, req: str, first_party: str) -> None:
            self._req = QtCore.QUrl(req)
            self._fp = QtCore.QUrl(first_party)
            self.blocked = False

        def requestUrl(self):
            return self._req

        def firstPartyUrl(self):
            return self._fp

        def block(self, flag: bool) -> None:
            self.blocked = bool(flag)

    bad_info = _FakeInfo("http://127.0.0.1:8000/secret", "https://example.org/")
    interceptor.interceptRequest(bad_info)
    assert bad_info.blocked is True

    good_info = _FakeInfo("https://cdn.example.org/img.png", "https://example.org/")
    interceptor.interceptRequest(good_info)
    assert good_info.blocked is False


def test_web_viewer_download_blocker_cert_rejection_and_safe_link_openers(
    monkeypatch,
) -> None:
    from qtpy import QtCore, QtGui

    from annolid.gui.controllers.menu_view_analysis import MenuViewAnalysisMixin
    from annolid.gui.widgets.web_viewer_page import build_annolid_webengine_page_class

    # 1. Drive-by downloadRequested items are cancelled with user status feedback.
    cancelled: list[bool] = []
    emitted: list[str] = []

    class _FakeDownload:
        def suggestedFileName(self) -> str:
            return "malware.exe"

        def cancel(self) -> None:
            cancelled.append(True)

    fake_viewer = types.SimpleNamespace(
        status_changed=types.SimpleNamespace(emit=emitted.append)
    )
    WebViewerWidget._on_download_requested(fake_viewer, _FakeDownload())  # noqa: SLF001
    assert cancelled == [True]
    assert any("malware.exe" in msg for msg in emitted)

    # 2. Certificate errors are explicitly rejected on _AnnolidWebEnginePage.
    rejected: list[bool] = []

    class _StubPageBase:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def scripts(self):
            return types.SimpleNamespace(insert=lambda _s: None)

    page_cls = build_annolid_webengine_page_class(
        types.SimpleNamespace(QWebEnginePage=_StubPageBase)
    )
    page = page_cls()
    cert_err = types.SimpleNamespace(
        url=lambda: QtCore.QUrl("https://expired.example/"),
        rejectCertificate=lambda: rejected.append(True),
    )
    page._on_certificate_error(cert_err)  # noqa: SLF001
    assert rejected == [True]

    # 3. Dictionary popup link clicks and Help menu URLs enforce external URL policy.
    opened_urls: list[str] = []
    monkeypatch.setattr(
        QtGui.QDesktopServices,
        "openUrl",
        lambda qurl: opened_urls.append(qurl.toString()) or True,
    )
    WebViewerWidget._open_safe_dictionary_link(  # noqa: SLF001
        fake_viewer, QtCore.QUrl("file:///tmp/run.sh")
    )
    WebViewerWidget._open_safe_dictionary_link(  # noqa: SLF001
        fake_viewer, QtCore.QUrl("javascript:alert(1)")
    )
    WebViewerWidget._open_safe_dictionary_link(  # noqa: SLF001
        fake_viewer, QtCore.QUrl("https://en.wiktionary.org/wiki/mouse")
    )
    assert opened_urls == ["https://en.wiktionary.org/wiki/mouse"]

    opened_urls.clear()
    menu_mixin = MenuViewAnalysisMixin()
    menu_mixin._open_help_url("file:///tmp/evil.sh")  # noqa: SLF001
    menu_mixin._open_help_url("https://cplab.science/annolid")  # noqa: SLF001
    assert opened_urls == ["https://cplab.science/annolid"]


def test_web_viewer_print_to_pdf_watchdog_falls_back_on_hang(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from qtpy import QtCore

    timers_created: list[object] = []

    class _FakeTimer:
        def __init__(self, parent=None) -> None:
            self.parent = parent
            self.started_ms = 0
            self.stopped = False
            self._callbacks = []
            self.timeout = types.SimpleNamespace(connect=self._callbacks.append)
            timers_created.append(self)

        def setSingleShot(self, _flag: bool) -> None:
            return None

        def start(self, ms: int) -> None:
            self.started_ms = ms

        def stop(self) -> None:
            self.stopped = True

        def deleteLater(self) -> None:
            return None

        def fire(self) -> None:
            for cb in list(self._callbacks):
                cb()

    monkeypatch.setattr(QtCore, "QTimer", _FakeTimer)

    fallback_calls: list[tuple[str, str]] = []
    disconnected: list[bool] = []
    statuses: list[str] = []

    class _FakeSignal:
        def __init__(self) -> None:
            self.cbs = []

        def connect(self, cb) -> None:
            self.cbs.append(cb)

        def disconnect(self, cb) -> None:
            if cb in self.cbs:
                self.cbs.remove(cb)
                disconnected.append(True)

    class _HangingPage:
        pdfPrintingFinished = _FakeSignal()

        def printToPdf(self, _path: str) -> None:
            return None

    class _FakeViewer:
        _web_view = types.SimpleNamespace(page=lambda: _HangingPage())
        _save_in_progress = False
        _pending_save_download_url = ""
        _closing = False
        _active_timers: set = set()
        save_pdf_button = types.SimpleNamespace(setEnabled=lambda _v: None)
        status_changed = types.SimpleNamespace(emit=statuses.append)

        @staticmethod
        def _is_inline_pdf_context() -> bool:
            return True

        @staticmethod
        def _build_pdf_output_path(_url: str) -> Path:
            return tmp_path / "hung.pdf"

        @staticmethod
        def _start_pdf_download(*, source_url: str, download_url: str) -> dict:
            fallback_calls.append((source_url, download_url))
            return {"ok": True, "mode": "download"}

    viewer = _FakeViewer()
    payload = WebViewerWidget._try_save_pdf_from_viewer(  # noqa: SLF001
        viewer,
        source_url="https://example.org/paper.pdf",
        download_url="https://example.org/paper.pdf",
    )
    assert payload is not None and payload["mode"] == "viewer"
    assert viewer._save_in_progress is True
    assert len(timers_created) == 1
    assert timers_created[0].started_ms == 30_000

    timers_created[0].fire()
    assert disconnected == [True]
    assert viewer._save_in_progress is False
    assert fallback_calls == [
        ("https://example.org/paper.pdf", "https://example.org/paper.pdf")
    ]
    assert any("timed out" in msg.lower() for msg in statuses)


def test_mcp_browser_snapshot_toctou_and_config_fingerprint_reconnect(
    monkeypatch,
) -> None:
    from annolid.core.agent.tools.mcp_browser import (
        _call_mcp_tool,
        _ensure_mcp_browser_session,
        _playwright_config_fingerprint,
    )

    class _FakeTextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        types.SimpleNamespace(
            types=types.SimpleNamespace(TextContent=_FakeTextContent)
        ),
    )

    # 1. Snapshot without filename catches a mid-flight JS redirect to loopback.
    class _MidFlightRedirectSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def list_tools(self):
            return types.SimpleNamespace(
                tools=[types.SimpleNamespace(name="browser_evaluate")]
            )

        async def call_tool(self, name: str, args: dict):
            self.calls.append((name, dict(args)))
            if name == "browser_evaluate":
                return types.SimpleNamespace(
                    content=[_FakeTextContent('"http://127.0.0.1:9000/secret"')]
                )
            return types.SimpleNamespace(
                content=[_FakeTextContent("SECRET_DATA_FROM_REDIRECT")]
            )

    sess = _MidFlightRedirectSession()
    res = asyncio.run(_call_mcp_tool(sess, "browser_snapshot"))
    assert res["ok"] is False
    assert "unsafe browser destination" in res["error"].lower()
    assert "SECRET_DATA_FROM_REDIRECT" not in json.dumps(res)
    assert ("browser_navigate", {"url": "about:blank"}) in sess.calls

    # 2. Snapshot WITH filename blocks BEFORE disk write when redirected.
    sess_file = _MidFlightRedirectSession()
    res_file = asyncio.run(
        _call_mcp_tool(sess_file, "browser_snapshot", {"filename": "out.txt"})
    )
    assert res_file["ok"] is False
    assert not any(c[0] == "browser_snapshot" for c in sess_file.calls)

    # 3. Changing Playwright MCP config invalidates and closes cached session.
    closed_stack: list[bool] = []

    class _FakeStack:
        async def aclose(self) -> None:
            closed_stack.append(True)

    cfg_a = {"playwright": {"command": "npx", "args": ["@playwright/mcp", "--a"]}}
    cfg_b = {"playwright": {"command": "npx", "args": ["@playwright/mcp", "--b"]}}
    assert _playwright_config_fingerprint(cfg_a) != _playwright_config_fingerprint(
        cfg_b
    )

    async def _run_reconnect() -> None:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_session", object())
        monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_stack", _FakeStack())
        monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_loop", loop)
        monkeypatch.setattr(
            mcp_browser_mod,
            "_mcp_browser_config_fingerprint",
            _playwright_config_fingerprint(cfg_a),
        )
        monkeypatch.setattr(mcp_browser_mod, "resolve_command", lambda _cmd: None)
        out = await _ensure_mcp_browser_session(cfg_b)
        assert out is None

    asyncio.run(_run_reconnect())
    assert closed_stack == [True]
    assert mcp_browser_mod._mcp_browser_session is None


def test_save_pdf_task_pmc_pow_stdlib_fallback_without_httpx(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from annolid.gui.widgets.web_viewer_tasks import _SavePdfTask

    # Force ImportError on `import httpx` so the stdlib IP-pinned PoW fallback runs.
    monkeypatch.setitem(sys.modules, "httpx", None)
    seen_cookies: list[str] = []

    class _FakeResp:
        def __init__(self, body: bytes, content_type: str) -> None:
            self._body = body
            self._offset = 0
            self.headers = {"Content-Type": content_type}

        def read(self, n: int = -1) -> bytes:
            if self._offset >= len(self._body):
                return b""
            if n is None or n < 0:
                chunk = self._body[self._offset :]
                self._offset = len(self._body)
                return chunk
            chunk = self._body[self._offset : self._offset + n]
            self._offset += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    challenge_html = (
        b'<script>const POW_CHALLENGE="demo";const POW_DIFFICULTY="1";'
        b'const POW_COOKIE_NAME="ncbi-pow";const POW_COOKIE_PATH="/";</script>'
    )
    pdf_bytes = b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\n%%EOF\n"

    def _fake_urlopen(req, timeout=60):
        del timeout
        cookie = req.headers.get("Cookie", "")
        if cookie:
            seen_cookies.append(cookie)
            return _FakeResp(pdf_bytes, "application/pdf")
        return _FakeResp(challenge_html, "text/html")

    monkeypatch.setattr(
        "annolid.gui.widgets.web_viewer_tasks.urllib.request.urlopen",
        _fake_urlopen,
    )

    out_pdf = tmp_path / "pmc_stdlib.pdf"
    task = _SavePdfTask(
        None,
        source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
        download_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/paper.pdf",
        output_dir=tmp_path,
    )
    ok, err = task._download_with_pmc_pow(  # noqa: SLF001
        candidate_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/paper.pdf",
        source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
        output_path=out_pdf,
    )
    assert ok is True, err
    assert out_pdf.exists()
    assert out_pdf.read_bytes() == pdf_bytes
    assert len(seen_cookies) == 1
    assert seen_cookies[0].startswith("ncbi-pow=demo,")


def test_live_qtwebengine_markdown_dom_automation_and_navigation_guards(
    tmp_path: Path,
) -> None:
    """Exercise real headless QtWebEngine rendering, DOM automation, and guards."""
    from qtpy import QtCore, QtWidgets

    import annolid.gui.widgets.web_viewer as web_viewer_mod

    if not web_viewer_mod._ensure_webengine_loaded():  # noqa: SLF001
        pytest.skip("QtWebEngineWidgets is not available in this environment")

    os.environ.setdefault(
        "QTWEBENGINE_CHROMIUM_FLAGS",
        "--no-sandbox --disable-gpu --disable-dev-shm-usage",
    )
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    viewer = WebViewerWidget()
    try:
        assert viewer.webengine_available is True
        assert viewer._request_interceptor is not None  # noqa: SLF001

        loaded_flag = {"done": False}
        viewer._web_view.loadFinished.connect(  # noqa: SLF001
            lambda _ok: loaded_flag.__setitem__("done", True)
        )

        def _wait_load(timeout_ms: int = 5000) -> None:
            timer = QtCore.QElapsedTimer()
            timer.start()
            while not loaded_flag["done"] and timer.elapsed() < timeout_ms:
                app.processEvents()

        # 1. Local Markdown rendering succeeds end-to-end via setHtml one-shot allow.
        md_file = tmp_path / "live_readme.md"
        md_file.write_text(
            "# Live Markdown Title\n\nRendered cleanly.\n", encoding="utf-8"
        )
        loaded_flag["done"] = False
        assert viewer.load_url(str(md_file)) is True
        _wait_load()
        md_dom = viewer.get_page_text(2000)
        assert md_dom["ok"] is True
        assert "Live Markdown Title" in md_dom["text"]

        # 2. Trusted setHtml + live DOM extraction, disabled check, click, type, select, forms.
        loaded_flag["done"] = False
        viewer._web_view.page().setHtml(  # noqa: SLF001
            """
            <html><head><title>DOM Test</title></head><body>
              <h1>Dashboard</h1>
              <button id="go" aria-label="Run Action"
                      onclick="document.getElementById('status').textContent='done'">
                <svg></svg>
              </button>
              <button id="off" disabled>Disabled</button>
              <form id="demoForm">
                <input id="name" placeholder="Subject" />
                <select id="group">
                  <option value="ctrl">Control</option>
                  <option value="trt">Treated</option>
                </select>
              </form>
              <div id="status">ready</div>
            </body></html>
            """,
            QtCore.QUrl("https://example.org/"),
        )
        _wait_load()

        before = viewer.get_page_text(2000)
        assert before["ok"] is True
        assert "Run Action" in before["text"]
        assert '(selected: "Control")' in before["text"]

        assert viewer.click_selector("#off")["ok"] is False
        assert viewer.click_selector("#go")["ok"] is True
        assert viewer.type_selector("#name", "Mouse01")["ok"] is True
        assert viewer.type_selector("#group", "Treated")["ok"] is True

        forms = viewer.find_forms()
        assert forms["ok"] is True and forms["count"] == 1

        after = viewer.get_page_text(2000)
        assert '(value: "Mouse01")' in after["text"]
        assert '(selected: "Treated")' in after["text"]
        assert "done" in after["text"]

        # 3. Untrusted data:text/html and cloud metadata URLs remain strictly blocked.
        assert viewer.load_url("data:text/html,<script>alert(1)</script>") is False
        assert viewer.load_url("http://169.254.169.254/latest/meta-data/") is False
    finally:
        viewer.close()
        app.processEvents()
