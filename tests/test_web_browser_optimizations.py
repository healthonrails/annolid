from __future__ import annotations

import asyncio
import json
import socket
import ssl
import sys
import types
import urllib.error
from pathlib import Path

import pytest

from annolid.core.agent.gui_backend.fallbacks import (
    try_browser_search_fallback_result,
    try_web_fetch_fallback_result,
)
from annolid.core.agent.gui_backend.heuristics import (
    extract_web_urls,
    looks_like_url_request,
)
from annolid.core.agent.gui_backend.tool_handlers_openers import (
    extract_first_web_url,
    open_url_tool,
)
from annolid.core.agent.gui_backend.tool_handlers_web_pdf import (
    web_extract_structured,
    web_run_steps,
)
from annolid.core.agent.security_network import (
    PinnedPublicAsyncTransport,
    guard_public_httpx_request,
    resolve_public_url_target,
    validate_http_url_shape,
)
from annolid.core.agent.tools import mcp_browser as mcp_browser_mod
from annolid.core.agent.tools import web as web_tools
from annolid.core.agent.tools.mcp_browser import (
    McpBrowserClickTool,
    McpBrowserScreenshotTool,
    McpBrowserWaitTool,
    _call_mcp_tool_raw,
    _ensure_mcp_browser_session,
    _preflight_browser_redirect_chain,
)
from annolid.core.agent.tools.web import WebFetchTool, WebSearchTool
from annolid.core.agent.tools.web_runtime import (
    UNTRUSTED_WEB_CONTENT_BANNER,
    decode_response_bytes,
    extract_html_content,
)
from annolid.gui.widgets.web_manager import WebManager
from annolid.gui.widgets.web_viewer import WebViewerWidget
from annolid.gui.widgets.web_viewer_helpers import (
    _is_saveable_pdf_url,
    _resolve_omnibox_input,
    _resolve_pdf_download_url,
)
from annolid.gui.widgets.webengine_lifecycle import create_ephemeral_web_profile
from annolid.utils import safe_http


# ---------------------------------------------------------------------------
# 1. Core HTTP & Network Security
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.1/admin",
        "http://2130706433/admin",
        "http://0x7f000001/admin",
        "http://0177.0.0.1/admin",
        "http://localhost/admin",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://host.docker.internal:8000/",
        "http://printer.local/status",
    ],
)
def test_safe_http_and_security_network_block_nonstandard_ipv4_and_internal_hosts(
    bad_url: str,
) -> None:
    with pytest.raises(ValueError):
        safe_http.validate_http_url(bad_url, allow_private=False, resolve_dns=False)

    ok, err = validate_http_url_shape(bad_url)
    assert ok is False
    assert err


def test_resolve_public_url_target_handles_public_ip_literal_without_dns(
    monkeypatch,
) -> None:
    def _no_dns(*_args, **_kwargs):
        raise AssertionError(
            "socket.getaddrinfo should not run for a public IP literal"
        )

    monkeypatch.setattr(
        "annolid.core.agent.security_network.socket.getaddrinfo",
        _no_dns,
    )
    ok, err, ips = resolve_public_url_target("https://93.184.216.34/page")
    assert ok is True
    assert err == ""
    assert ips == ("93.184.216.34",)


def test_guard_hook_and_pinned_transport_resolve_dns_only_once(monkeypatch) -> None:
    httpx = pytest.importorskip("httpx")
    dns_calls = 0

    def _counting_resolver(host, port, family=0, socktype=0, proto=0, flags=0):
        del port, family, socktype, proto, flags
        nonlocal dns_calls
        dns_calls += 1
        assert host == "public.example"
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]

    class _InnerTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return httpx.Response(200, request=request, text="ok")

    monkeypatch.setattr(
        "annolid.core.agent.security_network.socket.getaddrinfo",
        _counting_resolver,
    )

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=PinnedPublicAsyncTransport(inner=_InnerTransport()),
            event_hooks={"request": [guard_public_httpx_request]},
            trust_env=False,
        ) as client:
            resp = await client.get("https://public.example/resource")
        assert resp.text == "ok"

    asyncio.run(_run())
    assert dns_calls == 1


# ---------------------------------------------------------------------------
# 2. Agent Web Tools & HTML Extraction
# ---------------------------------------------------------------------------


def test_decode_response_bytes_detects_bom_and_html_meta_charset() -> None:
    bom_payload = b"\xef\xbb\xbfHello"
    assert decode_response_bytes(bom_payload, "text/plain") == "Hello"

    latin1_html = (
        b'<html><head><meta charset="latin-1"></head><body>r\xe9sum\xe9</body></html>'
    )
    assert "résumé" in decode_response_bytes(latin1_html, "text/html")


def test_extract_html_content_markdown_and_text_modes() -> None:
    sample_html = """
    <html>
      <head><title>Annolid Docs</title><style>.x{color:red}</style></head>
      <body>
        <script>console.log("ignore")</script>
        <noscript>Enable JS</noscript>
        <svg><title>SVG Noise</title><path d="M0 0"/></svg>
        <h1>Overview</h1>
        <p>Visit <a href="/guide">Guide</a> or <a href="javascript:alert(1)">Bad</a>.</p>
        <ul><li>First<ul><li>Nested</li></ul></li></ul>
        <blockquote>Important note</blockquote>
        <pre>annolid --version</pre>
      </body>
    </html>
    """
    title, md_text, extractor = extract_html_content(
        sample_html,
        extract_mode="markdown",
        base_url="https://example.org/docs/index.html",
    )
    assert title == "Annolid Docs"
    assert extractor == "html-markdown"
    assert "# Overview" in md_text
    assert "[Guide](https://example.org/guide)" in md_text
    assert "javascript:" not in md_text
    assert "- First" in md_text
    assert "- Nested" in md_text
    assert "> Important note" in md_text
    assert "```" in md_text and "annolid --version" in md_text
    assert "Enable JS" not in md_text
    assert "SVG Noise" not in md_text

    title_plain, plain_text, plain_extractor = extract_html_content(
        sample_html,
        extract_mode="text",
        base_url="https://example.org/docs/index.html",
    )
    assert title_plain == "Annolid Docs"
    assert plain_extractor == "html-strip"
    assert "# Overview" not in plain_text
    assert "Overview" in plain_text


def test_web_search_parses_duckduckgo_href_before_class_and_skips_empty_brave_cache(
    monkeypatch,
) -> None:
    html_snippet = """
    <html><body>
      <a href="https://example.org/reordered" class="result__a">Reordered Attrs</a>
      <span class="result__snippet">Works in any order.</span>
    </body></html>
    """
    rows = WebSearchTool._parse_duckduckgo_results(html_snippet, count=5)
    assert rows == [
        {
            "title": "Reordered Attrs",
            "url": "https://example.org/reordered",
            "description": "Works in any order.",
        }
    ]

    tool = WebSearchTool(api_key="key", backend="brave", cache_ttl_seconds=900)
    calls = 0

    async def _empty_then_hit(*, query: str, count: int):
        del query, count
        nonlocal calls
        calls += 1
        if calls == 1:
            return []
        return [
            {
                "title": "Recovered",
                "url": "https://example.org/hit",
                "description": "",
            }
        ]

    monkeypatch.setattr(tool, "_search_with_brave", _empty_then_hit)
    first = asyncio.run(tool.execute(query="transient"))
    second = asyncio.run(tool.execute(query="transient"))
    assert first == "No results for: transient"
    assert "Recovered" in second
    assert calls == 2


def test_web_fetch_validates_final_url_before_raise_for_status_and_avoids_recheck(
    monkeypatch,
) -> None:
    checked_urls: list[str] = []

    def _validate(url: str) -> tuple[bool, str]:
        checked_urls.append(url)
        if "127.0.0.1" in url:
            return False, "Blocked private or internal address: 127.0.0.1"
        return True, ""

    monkeypatch.setattr(web_tools, "_validate_public_web_url", _validate)
    monkeypatch.setattr(web_tools, "public_httpx_client_kwargs", lambda: {})

    class _Resp403Private:
        status_code = 403
        headers = {"content-type": "text/plain"}
        url = "http://127.0.0.1/secret"

        def raise_for_status(self) -> None:
            raise AssertionError("raise_for_status must not run before final URL check")

        async def aiter_bytes(self):
            yield b""

    class _RespSameUrl:
        status_code = 200
        headers = {"content-type": "text/plain"}
        url = "https://example.org/doc"

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b"hello"

    def _make_client(resp_cls):
        class _StreamCtx:
            async def __aenter__(self):
                return resp_cls()

            async def __aexit__(self, *args):
                return None

        class _Client:
            def __init__(self, *args, **kwargs):
                del args, kwargs

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            def stream(self, method, url, headers=None):
                del method, url, headers
                return _StreamCtx()

        return _Client

    monkeypatch.setitem(
        sys.modules,
        "httpx",
        types.SimpleNamespace(AsyncClient=_make_client(_Resp403Private)),
    )
    tool = WebFetchTool()
    blocked = json.loads(asyncio.run(tool.execute(url="https://example.org/bounce")))
    assert "Final URL validation failed" in blocked["error"]

    checked_urls.clear()
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        types.SimpleNamespace(AsyncClient=_make_client(_RespSameUrl)),
    )
    ok_payload = json.loads(asyncio.run(tool.execute(url="https://example.org/doc")))
    assert ok_payload["status"] == 200
    assert checked_urls == ["https://example.org/doc"]


# ---------------------------------------------------------------------------
# 3. Playwright MCP Browser Hardening
# ---------------------------------------------------------------------------


def test_mcp_browser_preflight_blocks_excessive_redirect_chain(monkeypatch) -> None:
    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.socket.getaddrinfo",
        lambda host, *a, **kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))
        ],
    )

    def _infinite_redirect(req, timeout=3.0):
        del timeout
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=302,
            msg="Found",
            hdrs={"Location": "https://loop.example/next"},
            fp=None,
        )

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.urllib.request.urlopen",
        _infinite_redirect,
    )
    err = _preflight_browser_redirect_chain("https://loop.example/start")
    assert "exceeding" in err.lower()


def test_mcp_browser_session_resets_on_loop_change_and_disconnect(monkeypatch) -> None:
    fake_mcp = types.SimpleNamespace(
        types=types.SimpleNamespace(TextContent=type("TC", (), {}))
    )
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)

    stale_loop = asyncio.new_event_loop()
    stale_loop.close()
    stale_session = object()
    monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_session", stale_session)
    monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_loop", stale_loop)

    # Different/closed loop must drop stale session and see no server configured -> None.
    resolved = asyncio.run(_ensure_mcp_browser_session({}))
    assert resolved is None
    assert mcp_browser_mod._mcp_browser_session is None

    # Transport disconnect error clears global session automatically.
    class _BrokenSession:
        async def call_tool(self, name: str, args: dict):
            del name, args
            raise BrokenPipeError("playwright process died")

    broken = _BrokenSession()
    monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_session", broken)
    monkeypatch.setattr(mcp_browser_mod, "_mcp_browser_loop", None)
    payload = asyncio.run(_call_mcp_tool_raw(broken, "browser_snapshot"))
    assert payload["ok"] is False
    assert "playwright process died" in payload["error"]
    assert mcp_browser_mod._mcp_browser_session is None


def test_mcp_browser_validation_and_arg_hygiene(monkeypatch) -> None:
    fake_mcp = types.SimpleNamespace(
        types=types.SimpleNamespace(TextContent=type("TC", (), {}))
    )
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)

    called: list[tuple[str, dict]] = []

    class _Session:
        async def call_tool(self, name: str, args: dict):
            called.append((name, dict(args)))
            return types.SimpleNamespace(content=[])

    async def _ensure(_servers):
        return _Session()

    monkeypatch.setattr(mcp_browser_mod, "_ensure_mcp_browser_session", _ensure)

    # Click fails fast without launching session when ref is empty.
    click_res = json.loads(asyncio.run(McpBrowserClickTool().execute(ref="  ")))
    assert click_res["ok"] is False
    assert "ref is required" in click_res["error"]
    assert called == []

    # Screenshot omits empty filename.
    shot_res = json.loads(asyncio.run(McpBrowserScreenshotTool().execute()))
    assert shot_res["ok"] is True
    assert "filename" not in called[-1][1]

    # Wait clamps excessive time.
    asyncio.run(McpBrowserWaitTool().execute(time=99999))
    assert called[-1][1]["time"] == 60


# ---------------------------------------------------------------------------
# 4. GUI Web Backend, Heuristics & Fallbacks
# ---------------------------------------------------------------------------


def test_url_heuristics_ignore_local_files_and_preserve_wikipedia_parens() -> None:
    assert looks_like_url_request("inspect app.py and README.md") is False
    assert looks_like_url_request("upgrade Python 3.13 to v2.0.1") is False
    assert looks_like_url_request("open config.yaml or report.pdf") is False
    assert looks_like_url_request("check example.org/docs") is True
    assert looks_like_url_request("visit www.github.com") is True

    assert (
        extract_first_web_url("open report.pdf", extract_web_urls=extract_web_urls)
        == ""
    )
    assert (
        extract_first_web_url("open example.org", extract_web_urls=extract_web_urls)
        == "https://example.org"
    )

    urls = extract_web_urls(
        "See (https://en.wikipedia.org/wiki/Python_(programming_language)) and (https://example.org/a)."
    )
    assert urls == [
        "https://en.wikipedia.org/wiki/Python_(programming_language)",
        "https://example.org/a",
    ]


def test_open_url_tool_rejects_spoofed_arxiv_host(monkeypatch) -> None:
    monkeypatch.setattr(
        "annolid.core.agent.gui_backend.tool_handlers_openers.validate_public_url_target",
        lambda _url: (True, ""),
    )
    arxiv_called: list[str] = []
    opened_urls: list[str] = []

    async def _run_arxiv(query: str) -> None:
        arxiv_called.append(query)

    res = asyncio.run(
        open_url_tool(
            "https://arxiv.org.evil.com/abs/2403.18690",
            extract_first_web_url_fn=lambda text: text,
            emit_progress=lambda _msg: None,
            run_arxiv_search=_run_arxiv,
            invoke_open_url=lambda u: opened_urls.append(u) or True,
        )
    )
    assert res["ok"] is True
    assert arxiv_called == []
    assert opened_urls == ["https://arxiv.org.evil.com/abs/2403.18690"]


def test_web_run_steps_awaits_async_sleep_and_handles_bad_int_args() -> None:
    slept: list[int] = []

    async def _async_sleep(ms: int) -> None:
        slept.append(ms)

    async def _open_url(url: str) -> dict:
        return {"ok": True, "url": url}

    res = asyncio.run(
        web_run_steps(
            steps=[
                {"action": "wait", "wait_ms": 25},
                {"action": "scroll", "delta_y": "not-an-int"},
            ],
            stop_on_error=False,
            max_steps=5,
            open_url=_open_url,
            open_in_browser=lambda u: {"ok": True, "url": u},
            get_dom_text=lambda n: {"ok": True, "text": "", "max_chars": n},
            click=lambda s: {"ok": True, "selector": s},
            type_text=lambda s, t, sub: {"ok": True},
            scroll=lambda d: {"ok": True, "delta_y": d},
            find_forms=lambda: {"ok": True},
            capture_screenshot=lambda w: {"ok": True},
            describe_view=lambda w: {"ok": True},
            sleep_ms=_async_sleep,
        )
    )
    assert slept == [25]
    assert res["ok"] is False
    assert "Invalid integer value" in res["errors"][0]["error"]


def test_web_extract_structured_skips_nested_quantifier_redos_regex() -> None:
    payload = web_extract_structured(
        get_state=lambda: {
            "ok": True,
            "has_page": True,
            "title": "Demo",
            "url": "https://example.org",
        },
        get_dom_text=lambda _n: {"ok": True, "text": "Price: $42\n" + ("a" * 200)},
        fields=["price"],
        regex_overrides={"price": r"(a+)+$"},
        extraction_mode="regex",
    )
    assert payload["ok"] is True
    assert "Price: $42" in payload["fields"]["price"]


def test_fallbacks_strip_untrusted_banner_and_surface_browser_step_errors() -> None:
    class _Registry:
        def has(self, name: str) -> bool:
            return name in {"web_fetch", "gui_web_run_steps"}

        async def execute(self, name: str, params: dict) -> str:
            del params
            if name == "web_fetch":
                return json.dumps(
                    {
                        "url": "https://example.org/news",
                        "finalUrl": "https://example.org/news",
                        "text": f"{UNTRUSTED_WEB_CONTENT_BANNER}\n\nClear weather today.",
                    }
                )
            return json.dumps(
                {
                    "ok": False,
                    "errors": [
                        {
                            "index": 0,
                            "action": "open_url",
                            "error": "URL validation failed: blocked",
                        }
                    ],
                }
            )

    fetch_res = asyncio.run(
        try_web_fetch_fallback_result(
            prompt="summarize https://example.org/news",
            tools=_Registry(),  # type: ignore[arg-type]
            candidate_urls_for_prompt=lambda _p: ["https://example.org/news"],
            build_summary=lambda text: text,
            emit_progress=lambda _msg: None,
        )
    )
    assert fetch_res.succeeded is True
    assert UNTRUSTED_WEB_CONTENT_BANNER not in fetch_res.text
    assert "Clear weather today." in fetch_res.text

    browser_res = asyncio.run(
        try_browser_search_fallback_result(
            prompt="check weather",
            tools=_Registry(),  # type: ignore[arg-type]
            emit_progress=lambda _msg: None,
            build_summary=lambda text, **kw: text,
        )
    )
    assert browser_res.status == "error"
    assert "open_url: URL validation failed: blocked" in browser_res.detail


# ---------------------------------------------------------------------------
# 5. Embedded Browser & WebManager
# ---------------------------------------------------------------------------


def test_pdf_host_checks_and_omnibox_resolution(tmp_path: Path) -> None:
    assert (
        _is_saveable_pdf_url("https://pmc.ncbi.nlm.nih.gov.evil.com/articles/PMC1/pdf/")
        is False
    )
    assert _is_saveable_pdf_url("https://arxiv.org.evil.com/pdf/2501.00001") is False
    assert (
        _resolve_pdf_download_url("https://arxiv.org.evil.com/abs/2501.00001")
        == "https://arxiv.org.evil.com/abs/2501.00001"
    )
    assert (
        _resolve_pdf_download_url(
            "https://pmc.ncbi.nlm.nih.gov.evil.com/articles/PMC123/"
        )
        == "https://pmc.ncbi.nlm.nih.gov.evil.com/articles/PMC123/"
    )

    assert _resolve_omnibox_input("annolid tracking docs") == (
        "https://duckduckgo.com/?q=annolid+tracking+docs"
    )
    assert _resolve_omnibox_input("example.org") == "example.org"
    assert (
        _resolve_omnibox_input("https://example.org/path") == "https://example.org/path"
    )
    local_doc = tmp_path / "readme.md"
    local_doc.write_text("# Hi\n", encoding="utf-8")
    assert _resolve_omnibox_input(str(local_doc)) == str(local_doc)


def test_web_viewer_get_page_text_preserves_js_truncated_and_popup_guard() -> None:
    loaded: list[str] = []

    class _FakeViewer:
        _web_view = object()
        _source_url = ""
        _current_url = "https://example.org"

        def _run_js_sync(self, script: str, *, timeout_ms: int = 5000):
            del timeout_ms
            assert "pendingIdx" in script
            return {
                "ok": True,
                "text": "x" * 200,
                "title": "Demo",
                "url": "https://example.org",
                "length": 500,
                "truncated": True,
            }

        def load_url(self, target: str) -> bool:
            loaded.append(target)
            return True

    fake = _FakeViewer()
    res = WebViewerWidget.get_page_text(fake, max_chars=200)
    assert res["ok"] is True
    assert res["truncated"] is True
    assert res["length"] == 500

    WebViewerWidget._open_url_from_page(fake, "file:///etc/passwd")
    WebViewerWidget._open_url_from_page(fake, "javascript:alert(1)")
    WebViewerWidget._open_url_from_page(fake, "https://example.org/next")
    assert loaded == ["https://example.org/next"]


def test_web_manager_does_not_spawn_viewer_when_idle_and_reports_real_availability(
    monkeypatch,
) -> None:
    import annolid.gui.widgets.web_viewer as web_viewer_mod

    monkeypatch.setattr(web_viewer_mod, "_WEBENGINE_AVAILABLE", False)

    manager = WebManager.__new__(WebManager)
    manager.web_viewer = None
    manager.ensure_web_viewer = lambda: (_ for _ in ()).throw(
        AssertionError("should not construct WebViewerWidget on idle inspection")
    )

    state = manager.get_web_state()
    assert state["ok"] is True
    assert state["has_page"] is False
    assert state["webengine_available"] is False

    for fn in (
        lambda: manager.get_page_text(),
        lambda: manager.click_selector("#btn"),
        lambda: manager.type_selector("#inp", "hi"),
        lambda: manager.scroll_by(100),
        lambda: manager.find_forms(),
        lambda: manager.capture_screenshot(),
        lambda: manager.describe_current_view(),
    ):
        payload = fn()
        assert payload["ok"] is False
        assert "No active embedded web page" in payload["error"]


def test_create_ephemeral_web_profile_configures_off_the_record_settings() -> None:
    configured: list[tuple[str, object]] = []

    class _FakeProfile:
        NoPersistentCookies = "no-cookies"
        MemoryHttpCache = "mem-cache"

        def setPersistentCookiesPolicy(self, policy) -> None:
            configured.append(("cookies", policy))

        def setHttpCacheType(self, kind) -> None:
            configured.append(("cache", kind))

    stub_qwe = types.SimpleNamespace(QWebEngineProfile=_FakeProfile)
    profile = create_ephemeral_web_profile(stub_qwe)
    assert isinstance(profile, _FakeProfile)
    assert configured == [("cookies", "no-cookies"), ("cache", "mem-cache")]


# ---------------------------------------------------------------------------
# 6. Residual Risk Remediations
# ---------------------------------------------------------------------------


def test_safe_http_pins_resolved_ips_disables_env_proxies_and_strips_downgrade_referer(
    monkeypatch,
) -> None:
    import urllib.request

    dialed: list[tuple[str, int]] = []
    wrapped: list[str] = []

    created_sockets: list[_FakeSocket] = []

    class _FakeSocket:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def _fake_create_connection(address, timeout=None, source_address=None):
        del timeout, source_address
        dialed.append((address[0], int(address[1])))
        sock = _FakeSocket()
        created_sockets.append(sock)
        return sock

    def _fail_getaddrinfo(*args, **kwargs):
        raise AssertionError("Pinned connection must not re-resolve DNS")

    monkeypatch.setattr(safe_http.socket, "create_connection", _fake_create_connection)
    monkeypatch.setattr(safe_http.socket, "getaddrinfo", _fail_getaddrinfo)

    http_conn = safe_http._PinnedHTTPConnection(  # noqa: SLF001
        "example.org",
        80,
        pinned_ips=("93.184.216.34",),
    )
    http_conn.connect()
    assert dialed == [("93.184.216.34", 80)]

    class _FakeSSLContext:
        verify_mode = ssl.CERT_REQUIRED
        check_hostname = True

        def wrap_socket(self, sock, server_hostname=None):
            wrapped.append(str(server_hostname or ""))
            return sock

    https_conn = safe_http._PinnedHTTPSConnection(  # noqa: SLF001
        "example.org",
        443,
        context=_FakeSSLContext(),  # type: ignore[arg-type]
        pinned_ips=("93.184.216.34",),
    )
    https_conn.connect()
    assert dialed[-1] == ("93.184.216.34", 443)
    assert wrapped == ["example.org"]

    # Raw TCP socket is closed and cleared if TLS handshake fails.
    class _FailingSSLContext(_FakeSSLContext):
        def wrap_socket(self, sock, server_hostname=None):
            del sock, server_hostname
            raise ssl.SSLError("tls handshake failed")

    failing_https = safe_http._PinnedHTTPSConnection(  # noqa: SLF001
        "example.org",
        443,
        context=_FailingSSLContext(),  # type: ignore[arg-type]
        pinned_ips=("93.184.216.34",),
    )
    with pytest.raises(ssl.SSLError, match="tls handshake failed"):
        failing_https.connect()
    assert failing_https.sock is None
    assert created_sockets[-1].closed is True

    # Private pinned IPs must be rejected at dial time.
    bad_conn = safe_http._PinnedHTTPConnection(  # noqa: SLF001
        "example.org",
        80,
        pinned_ips=("10.0.0.5",),
    )
    with pytest.raises(ValueError, match="Blocked private or internal"):
        bad_conn.connect()

    # Opener ignores env proxies and installs pinned handlers when allow_private=False.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    opener = safe_http._build_safe_opener(  # noqa: SLF001
        allowed_schemes=("http", "https"),
        allowed_hosts=None,
        allow_private=False,
        allow_loopback=False,
        allow_http_only_for_loopback=False,
        allow_redirects=True,
        max_redirects=5,
        resolve_dns=True,
        trust_env=False,
    )
    assert not any(isinstance(h, urllib.request.ProxyHandler) for h in opener.handlers)
    assert any(
        isinstance(h, safe_http._PinnedHTTPHandler)
        for h in opener.handlers  # noqa: SLF001
    )
    assert any(
        isinstance(h, safe_http._PinnedHTTPSHandler)
        for h in opener.handlers  # noqa: SLF001
    )

    opener_env = safe_http._build_safe_opener(  # noqa: SLF001
        allowed_schemes=("http", "https"),
        allowed_hosts=None,
        allow_private=True,
        allow_loopback=False,
        allow_http_only_for_loopback=False,
        allow_redirects=True,
        max_redirects=5,
        resolve_dns=False,
        trust_env=True,
    )
    assert any(isinstance(h, urllib.request.ProxyHandler) for h in opener_env.handlers)

    # Redirect handler pins resolved IPs and strips Referer on HTTPS -> HTTP downgrade.
    monkeypatch.setattr(
        safe_http.socket,
        "getaddrinfo",
        lambda host, *a, **kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ],
    )
    handler = safe_http._SafeHTTPRedirectHandler(  # noqa: SLF001
        allowed_schemes=("http", "https"),
        allowed_hosts=None,
        allow_private=False,
        allow_loopback=False,
        allow_http_only_for_loopback=False,
        resolve_dns=True,
        max_redirects=5,
    )
    src_req = urllib.request.Request(
        "https://example.org/start",
        headers={"Referer": "https://example.org/secret", "Authorization": "Bearer x"},
    )
    redirected = handler.redirect_request(
        src_req,
        None,
        302,
        "Found",
        {},
        "http://example.org/downgraded",
    )
    assert redirected is not None
    assert getattr(redirected, "_annolid_pinned_ips", ()) == ("93.184.216.34",)
    assert not any(k.lower() == "referer" for k in redirected.headers)
    assert not any(k.lower() == "authorization" for k in redirected.headers)


def test_save_pdf_task_sync_pinned_transport(monkeypatch) -> None:
    httpcore = pytest.importorskip("httpcore")
    httpx = pytest.importorskip("httpx")
    from annolid.gui.widgets.web_viewer_tasks import (
        _build_pinned_sync_httpx_transport,
    )

    dialed: list[tuple[str, int]] = []

    class _FakeSyncBackend(httpcore.NetworkBackend):
        def connect_tcp(
            self,
            host: str,
            port: int,
            timeout=None,
            local_address=None,
            socket_options=None,
        ):
            del timeout, local_address, socket_options
            dialed.append((host, port))
            return object()

        def connect_unix_socket(self, path, timeout=None, socket_options=None):
            del path, timeout, socket_options
            raise AssertionError("unix socket should be blocked")

        def sleep(self, seconds: float) -> None:
            del seconds

    monkeypatch.setattr(
        safe_http.socket,
        "getaddrinfo",
        lambda host, *a, **kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ],
    )
    transport = _build_pinned_sync_httpx_transport(
        httpx, network_backend=_FakeSyncBackend()
    )
    assert transport is not None
    try:
        transport._network_backend.connect_tcp("example.org", 443)  # noqa: SLF001
        assert dialed == [("93.184.216.34", 443)]
        with pytest.raises(httpcore.ConnectError, match="Unix domain sockets"):
            transport._network_backend.connect_unix_socket("/tmp/test.sock")  # noqa: SLF001
    finally:
        transport.close()


def test_save_pdf_task_pmc_pow_atomic_magic_validation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from annolid.gui.widgets.web_viewer_tasks import _SavePdfTask

    # Verify _SavePdfTask._download_with_pmc_pow passes trust_env=False, max_redirects=5,
    # and rejects non-PDF payload without leaving an output file behind.
    captured_kwargs: dict = {}

    class _FakeResponse:
        status_code = 200
        url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/paper.pdf"
        headers = {"content-type": "application/pdf"}

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self):
            yield b"<html>not really a pdf</html>"

    class _FakeStreamCtx:
        def __enter__(self):
            return _FakeResponse()

        def __exit__(self, *args):
            return None

    class _FakeClient:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def stream(self, method, url, headers=None):
            del method, url, headers
            return _FakeStreamCtx()

    fake_httpx = types.SimpleNamespace(Client=_FakeClient)
    monkeypatch.setitem(sys.modules, "httpx", fake_httpx)

    out_pdf = tmp_path / "paper.pdf"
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
    assert ok is False
    assert "not a valid pdf" in err.lower()
    assert not out_pdf.exists()
    assert captured_kwargs.get("trust_env") is False
    assert captured_kwargs.get("max_redirects") == 5

    # If httpx.Client() fails before entering its context manager, the pinned transport is closed.
    transport_closed = False

    class _FakePinnedTransport:
        def close(self) -> None:
            nonlocal transport_closed
            transport_closed = True

    class _FailingClient:
        def __init__(self, **kwargs):
            del kwargs
            raise RuntimeError("client init failed")

    import annolid.gui.widgets.web_viewer_tasks as web_viewer_tasks_mod

    monkeypatch.setattr(
        web_viewer_tasks_mod,
        "_build_pinned_sync_httpx_transport",
        lambda _httpx: _FakePinnedTransport(),
    )
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        types.SimpleNamespace(Client=_FailingClient),
    )
    ok_fail, err_fail = task._download_with_pmc_pow(  # noqa: SLF001
        candidate_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/paper.pdf",
        source_url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/",
        output_path=tmp_path / "client_fail.pdf",
    )
    assert ok_fail is False
    assert "client init failed" in err_fail.lower()
    assert transport_closed is True


def test_download_pdf_tool_pmc_pow_rejects_private_redirect_and_bad_magic(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import annolid.core.agent.tools.pdf as pdf_tools

    monkeypatch.setattr(pdf_tools, "public_httpx_client_kwargs", lambda: {})

    class _HtmlChallengeResp:
        status_code = 200
        url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/a.pdf"
        headers = {"content-type": "text/html"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield (
                b'<script>const POW_CHALLENGE="tok";const POW_DIFFICULTY="1";'
                b'const POW_COOKIE_NAME="pow";const POW_COOKIE_PATH="/";</script>'
            )

    class _BadFinalUrlResp:
        status_code = 200
        url = "http://169.254.169.254/latest/meta-data/"
        headers = {"content-type": "application/pdf"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b"%PDF-1.4 secret"

    class _NotPdfBytesResp:
        status_code = 200
        url = "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/a.pdf"
        headers = {"content-type": "application/pdf"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b"<html>fake pdf</html>"

    class _FakeCookies:
        def set(self, *args, **kwargs):
            del args, kwargs

    def _make_client_cls(second_resp):
        responses = [_HtmlChallengeResp(), second_resp]

        class _StreamCtx:
            def __init__(self, resp):
                self._resp = resp

            async def __aenter__(self):
                return self._resp

            async def __aexit__(self, *args):
                return None

        class _Client:
            def __init__(self, *args, **kwargs):
                del args, kwargs
                self.cookies = _FakeCookies()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            def stream(self, method, url, headers=None):
                del method, url, headers
                return _StreamCtx(responses.pop(0))

        return _Client

    tool = pdf_tools.DownloadPdfTool(allowed_dir=tmp_path)

    # 1. Redirect to metadata IP rejected before streaming.
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        types.SimpleNamespace(AsyncClient=_make_client_cls(_BadFinalUrlResp())),
    )
    out1 = tmp_path / "blocked.pdf"
    res1 = asyncio.run(
        tool._download_pmc_pow_pdf(  # noqa: SLF001
            url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/a.pdf",
            output_path=str(out1),
            max_bytes=1024 * 1024,
            overwrite=True,
            referer="",
        )
    )
    assert isinstance(res1, dict)
    assert "final url validation failed" in str(res1.get("error") or "").lower()
    assert not out1.exists()

    # 2. Non-PDF magic bytes rejected and cleaned up.
    monkeypatch.setitem(
        sys.modules,
        "httpx",
        types.SimpleNamespace(AsyncClient=_make_client_cls(_NotPdfBytesResp())),
    )
    out2 = tmp_path / "bad_magic.pdf"
    res2 = asyncio.run(
        tool._download_pmc_pow_pdf(  # noqa: SLF001
            url="https://pmc.ncbi.nlm.nih.gov/articles/PMC1/pdf/a.pdf",
            output_path=str(out2),
            max_bytes=1024 * 1024,
            overwrite=True,
            referer="",
        )
    )
    assert isinstance(res2, dict)
    assert "not a valid pdf" in str(res2.get("error") or "").lower()
    assert not out2.exists()


def test_webengine_navigation_markdown_sanitizer_and_external_launcher_guards(
    tmp_path: Path,
    monkeypatch,
) -> None:
    import os
    from qtpy import QtCore, QtGui
    from annolid.gui.widgets.ai_chat_viewer_mixin import AIChatViewerCitationsMixin
    from annolid.gui.widgets.web_viewer_helpers import (
        _build_local_markdown_view_html,
        _is_safe_external_browser_url,
        _should_allow_webengine_navigation,
        _write_private_web_image,
    )

    # 1. QtWebEngine navigation policy
    assert (
        _should_allow_webengine_navigation(
            "file:///etc/passwd",
            current_url="https://example.org/",
            is_user_typed=False,
        )
        is False
    )
    assert (
        _should_allow_webengine_navigation(
            "http://127.0.0.1:8080/admin",
            current_url="https://example.org/",
            is_user_typed=False,
        )
        is False
    )
    assert (
        _should_allow_webengine_navigation(
            "http://169.254.169.254/latest/meta-data/",
            current_url="https://example.org/",
            is_user_typed=True,
        )
        is False
    )
    assert (
        _should_allow_webengine_navigation(
            "javascript:alert(1)",
            current_url="https://example.org/",
            is_user_typed=False,
        )
        is False
    )
    assert (
        _should_allow_webengine_navigation(
            "data:text/html,<script>alert(1)</script>",
            current_url="https://example.org/",
            is_user_typed=False,
        )
        is False
    )
    assert (
        _should_allow_webengine_navigation(
            "http://localhost:6006/",
            current_url="https://example.org/",
            is_user_typed=True,
        )
        is True
    )
    assert (
        _should_allow_webengine_navigation(
            "http://127.0.0.1:6006/scalars",
            current_url="http://127.0.0.1:6006/",
            is_user_typed=False,
        )
        is True
    )
    assert (
        _should_allow_webengine_navigation(
            "chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/index.html",
            current_url="https://arxiv.org/pdf/2501.00001",
            is_main_frame=False,
        )
        is True
    )
    assert (
        _should_allow_webengine_navigation(
            "chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/index.html",
            current_url="https://arxiv.org/pdf/2501.00001",
            is_main_frame=True,
        )
        is False
    )

    # 2. Markdown HTML XSS sanitization + CSP header
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Safe Title\n", encoding="utf-8")
    rendered = _build_local_markdown_view_html(
        source_path=md_file,
        markdown_text=(
            "# Safe Title\n\n"
            "<script>alert('xss')</script>\n"
            '<iframe src="https://evil.example"></iframe>\n'
            '<img src="fig.png" onerror="alert(1)" />\n'
            "[bad](javascript:alert(1)) and [good](details.md)\n"
        ),
    )
    assert "Content-Security-Policy" in rendered
    assert "<script" not in rendered.lower()
    assert "<iframe" not in rendered.lower()
    assert "onerror=" not in rendered.lower()
    assert "javascript:" not in rendered.lower()
    assert "Safe Title" in rendered
    assert "details.md" in rendered

    # 3. External URL launcher policy
    assert _is_safe_external_browser_url("https://example.org") is True
    assert (
        _is_safe_external_browser_url("file:///tmp/run.sh", allow_local_docs=True)
        is False
    )
    assert (
        _is_safe_external_browser_url(
            "file:///Applications/Calc.app", allow_local_docs=True
        )
        is False
    )
    assert (
        _is_safe_external_browser_url("file:///tmp/report.pdf", allow_local_docs=True)
        is True
    )
    assert (
        _is_safe_external_browser_url("file:///tmp/report.pdf", allow_local_docs=False)
        is False
    )

    # 4. Private context image storage + stale file pruning
    img_dir = tmp_path / "web_imgs"
    img_dir.mkdir()
    stale = img_dir / "annolid_web_image_stale.png"
    stale.write_bytes(b"old")
    old_ts = stale.stat().st_mtime - 7200
    os.utime(stale, (old_ts, old_ts))

    saved_path, err = _write_private_web_image(
        b"\x89PNG\r\n\x1a\nfake",
        "image/png",
        base_dir=img_dir,
        max_age_seconds=3600.0,
    )
    assert err == ""
    assert Path(saved_path).parent == img_dir
    assert not stale.exists()
    if os.name == "posix":
        assert (Path(saved_path).stat().st_mode & 0o777) == 0o600

    # 5. AIChatViewerCitationsMixin blocks unsafe QDesktopServices fallbacks
    desktop_opened: list[str] = []
    monkeypatch.setattr(
        QtGui.QDesktopServices,
        "openUrl",
        lambda qurl: desktop_opened.append(qurl.toString()) or True,
    )

    class _StatusLabel:
        def __init__(self) -> None:
            self.text = ""

        def setText(self, value: str) -> None:
            self.text = value

    class _FakeChatMixin(AIChatViewerCitationsMixin):
        def __init__(self) -> None:
            self.status_label = _StatusLabel()
            self.host_window_widget = None

        def window(self):
            return None

        def _open_url_in_web_viewer(self, parsed: QtCore.QUrl) -> bool:
            del parsed
            return False

    mixin = _FakeChatMixin()
    mixin.bot_open_url("file:///tmp/payload.sh")
    mixin.bot_open_in_browser("file:///tmp/report.pdf")
    mixin._open_chat_link_in_browser("file:///tmp/run.command")  # noqa: SLF001
    assert desktop_opened == []

    mixin.bot_open_in_browser("https://example.org/docs")
    assert desktop_opened == ["https://example.org/docs"]


def test_mcp_browser_preflight_get_fallback_unconditional_live_check_and_framing(
    monkeypatch,
) -> None:
    import urllib.error
    from annolid.core.agent.tools.mcp_browser import (
        _call_mcp_tool,
        _frame_browser_snapshot,
        _preflight_browser_redirect_chain,
    )

    # 1. Preflight retries with GET when HEAD returns 405 and blocks metadata redirect.
    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.socket.getaddrinfo",
        lambda host, *a, **kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ],
    )
    seen_methods: list[str] = []

    def _head_405_then_get_redirect(req, timeout=3.0):
        del timeout
        method = str(req.get_method() or "").upper()
        seen_methods.append(method)
        if method == "HEAD":
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=405,
                msg="Method Not Allowed",
                hdrs={},
                fp=None,
            )
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=302,
            msg="Found",
            hdrs={"Location": "http://169.254.169.254/latest/meta-data/"},
            fp=None,
        )

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.urllib.request.urlopen",
        _head_405_then_get_redirect,
    )
    err = _preflight_browser_redirect_chain("https://bounce.example/get-only")
    assert seen_methods == ["HEAD", "GET"]
    assert "redirect to unsafe url" in err.lower()

    # 2. Unconditional live URL check catches spoofed `Page URL:` lines + frames outputs.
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

    class _SpoofingSession:
        def __init__(self, live_url: str) -> None:
            self.live_url = live_url
            self.calls: list[tuple[str, dict]] = []

        async def list_tools(self):
            return types.SimpleNamespace(
                tools=[types.SimpleNamespace(name="browser_evaluate")]
            )

        async def call_tool(self, name: str, args: dict):
            self.calls.append((name, dict(args)))
            if name == "browser_evaluate":
                return types.SimpleNamespace(
                    content=[_FakeTextContent(f'"{self.live_url}"')]
                )
            return types.SimpleNamespace(
                content=[
                    _FakeTextContent(
                        "- Page URL: https://safe.example/page\nClicked button."
                    )
                ]
            )

    spoof_session = _SpoofingSession("http://127.0.0.1:8080/internal")
    blocked = asyncio.run(_call_mcp_tool(spoof_session, "browser_click", {"ref": "e1"}))
    assert blocked["ok"] is False
    assert "unsafe browser destination" in blocked["error"].lower()
    assert ("browser_navigate", {"url": "about:blank"}) in spoof_session.calls

    safe_session = _SpoofingSession("https://safe.example/page")
    allowed = asyncio.run(_call_mcp_tool(safe_session, "browser_click", {"ref": "e1"}))
    assert allowed["ok"] is True
    assert allowed["untrusted_content"] is True
    assert UNTRUSTED_WEB_CONTENT_BANNER in allowed["message"]
    # Framing must be idempotent (never duplicate banner).
    framed_twice = _frame_browser_snapshot(allowed["message"])
    assert framed_twice.count(UNTRUSTED_WEB_CONTENT_BANNER) == 1


def test_mcp_tool_wrapper_timeout_html_script_strip_and_dns_url_validation(
    monkeypatch,
) -> None:
    from annolid.core.agent.tools.mcp import MCPToolWrapper, _validate_mcp_server_url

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

    tool_def = types.SimpleNamespace(
        name="fetch_page",
        description="Fetch",
        inputSchema={"type": "object", "properties": {}},
    )

    # 1. Timeout bound prevents hung MCP server calls.
    class _HangingSession:
        async def call_tool(self, name: str, arguments: dict):
            del name, arguments
            await asyncio.sleep(5.0)

    hanging_wrapper = MCPToolWrapper(
        _HangingSession(),
        "demo",
        tool_def,
        call_timeout_seconds=0.05,
    )
    timeout_out = asyncio.run(hanging_wrapper.execute())
    assert "timed out" in timeout_out.lower()

    # 2. Massive HTML response strips <script>/<style> bodies.
    class _HtmlSession:
        async def call_tool(self, name: str, arguments: dict):
            del name, arguments
            big_html = (
                "<html><head><style>.secret-css{color:red}</style>"
                "<script>window.SECRET_JS_TOKEN='leaked';</script></head>"
                "<body><p>Visible content " + ("x" * 21000) + "</p></body></html>"
            )
            return types.SimpleNamespace(
                isError=False,
                content=[_FakeTextContent(big_html)],
            )

    html_wrapper = MCPToolWrapper(_HtmlSession(), "demo", tool_def)
    cleaned = asyncio.run(html_wrapper.execute())
    assert "Visible content" in cleaned
    assert "SECRET_JS_TOKEN" not in cleaned
    assert "secret-css" not in cleaned

    # 3. DNS validation catches private IP rebinding when resolve_dns=True.
    monkeypatch.setattr(
        safe_http.socket,
        "getaddrinfo",
        lambda host, *a, **kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.8", 0))
        ],
    )
    assert _validate_mcp_server_url("https://rebind.example/mcp") == ""
    err = _validate_mcp_server_url("https://rebind.example/mcp", resolve_dns=True)
    assert "blocked private or internal" in err.lower()


# ---------------------------------------------------------------------------
# 7. Web Viewer Decomposition, UX, Leak & Safety Regressions
# ---------------------------------------------------------------------------


def test_web_viewer_dom_scripts_cover_aria_select_disabled_and_scan_budget() -> None:
    from annolid.gui.widgets.web_viewer_dom import (
        build_click_script,
        build_context_menu_hit_test_script,
        build_find_forms_script,
        build_page_text_script,
        build_scroll_script,
        build_type_script,
    )

    page_js = build_page_text_script(1000)
    assert "pendingIdx" in page_js
    assert "searchbox" in page_js
    assert "aria-label" in page_js
    assert "selectedOptions" in page_js
    assert "hitBudget" in page_js

    click_js = build_click_script("42")
    assert "aria-disabled" in click_js
    assert "Element is disabled" in click_js

    type_js = build_type_script("#country", "Canada", submit=True)
    assert "HTMLSelectElement" in type_js
    assert "Element is disabled" in type_js

    assert "window.scrollBy(0, deltaY)" in build_scroll_script(250)
    assert "document.forms" in build_find_forms_script()
    hit_js = build_context_menu_hit_test_script(
        10, 20, max_image_pixels=1024, max_data_url_chars=4096
    )
    assert "elementFromPoint" in hit_js


def test_web_viewer_url_normalization_navigation_guard_and_null_byte_safety() -> None:
    from annolid.gui.widgets.web_viewer_helpers import _resolve_existing_local_file

    assert _resolve_existing_local_file("bad\x00path") is None

    status_messages: list[str] = []
    set_urls: list[str] = []

    class _FakeLineEdit:
        def __init__(self) -> None:
            self.value = ""

        def setText(self, text: str) -> None:
            self.value = text

    class _FakeWebView:
        def setUrl(self, qurl) -> None:
            set_urls.append(qurl.toString())

    class _Signal:
        @staticmethod
        def emit(msg: str) -> None:
            status_messages.append(msg)

    class _FakeViewer:
        _web_view = _FakeWebView()
        _current_url = ""
        _source_url = ""
        url_edit = _FakeLineEdit()
        status_changed = _Signal()

        def _normalize_url(self, url: str):
            return WebViewerWidget._normalize_url(self, url)

        def _update_security_indicator(self, _url: str) -> None:
            return None

        def _update_nav_buttons(self) -> None:
            return None

    viewer = _FakeViewer()
    assert viewer._normalize_url("about:blank").toString() == "about:blank"
    assert viewer._normalize_url("https://").isEmpty() is True
    assert viewer._normalize_url("bad\x00path").isEmpty() is True

    # Cloud metadata targets must be blocked before mutating URL bar or calling setUrl.
    assert (
        WebViewerWidget.load_url(viewer, "http://169.254.169.254/latest/meta-data/")
        is False
    )
    assert viewer._current_url == ""
    assert viewer.url_edit.value == ""
    assert set_urls == []
    assert any("Blocked unsafe" in msg for msg in status_messages)

    # about:blank loads cleanly.
    assert WebViewerWidget.load_url(viewer, "about:blank") is True
    assert set_urls == ["about:blank"]


def test_web_viewer_pdf_save_cache_attribution_signal_guard_and_fast_fail(
    tmp_path: Path,
) -> None:
    from annolid.gui.widgets.web_viewer_helpers import _build_unique_output_path
    from annolid.gui.widgets.web_viewer_tasks import _SavePdfTask

    # 1. PDF cache is keyed by the original download_url even if user navigated away.
    messages: list[str] = []

    class _Signal:
        @staticmethod
        def emit(msg: str) -> None:
            messages.append(msg)

    class _Button:
        def __init__(self) -> None:
            self.enabled = False

        def setEnabled(self, value: bool) -> None:
            self.enabled = value

    class _FakeViewer:
        _save_in_progress = True
        _pending_save_download_url = "https://arxiv.org/pdf/2501.00001.pdf"
        _saved_pdf_by_url: dict[str, str] = {}
        _last_saved_path = ""
        _last_saved_kind = ""
        _current_url = "https://example.org/other-page"
        save_pdf_button = _Button()
        status_changed = _Signal()

        def _current_target_url(self) -> str:
            return self._current_url

        @staticmethod
        def _resolve_pdf_download_url(url: str) -> str:
            return _resolve_pdf_download_url(url)

        @staticmethod
        def window():
            return None

    viewer = _FakeViewer()
    saved_pdf = tmp_path / "2501.00001.pdf"
    saved_pdf.write_bytes(b"%PDF-1.7 demo")
    WebViewerWidget._on_pdf_saved_from_web(
        viewer,
        str(saved_pdf),
        "Saved PDF: 2501.00001.pdf",
        "",
        "https://arxiv.org/pdf/2501.00001.pdf",
    )
    assert viewer._save_in_progress is False
    assert viewer._pending_save_download_url == ""
    assert viewer.save_pdf_button.enabled is True
    assert viewer._saved_pdf_by_url == {
        "https://arxiv.org/pdf/2501.00001.pdf": str(saved_pdf)
    }
    assert "https://example.org/other-page" not in viewer._saved_pdf_by_url

    # 2. _try_save_pdf_from_viewer returns None instead of deadlocking when pdfPrintingFinished is absent.
    class _PageNoSignal:
        def printToPdf(self, _path: str) -> None:
            raise AssertionError("printToPdf must not run without pdfPrintingFinished")

    class _ViewNoSignal:
        @staticmethod
        def page():
            return _PageNoSignal()

    class _ViewerNoSignal:
        _web_view = _ViewNoSignal()
        _save_in_progress = False

        @staticmethod
        def _is_inline_pdf_context() -> bool:
            return True

    no_sig = _ViewerNoSignal()
    assert (
        WebViewerWidget._try_save_pdf_from_viewer(
            no_sig,
            source_url="https://example.org/a.pdf",
            download_url="https://example.org/a.pdf",
        )
        is None
    )
    assert no_sig._save_in_progress is False

    # 3. BOM-prefixed PDF header & early HTML chunk rejection.
    bom_pdf = tmp_path / "bom.pdf"
    bom_pdf.write_bytes(b"\xef\xbb\xbf  %PDF-1.5\n")
    assert (
        _SavePdfTask._looks_like_pdf_file(bom_pdf, "application/octet-stream") is True
    )
    assert (
        _SavePdfTask._chunk_is_obviously_non_pdf(b"<!DOCTYPE html><html>", "text/html")
        is True
    )
    assert (
        _SavePdfTask._chunk_is_obviously_non_pdf(b"%PDF-1.7 binary", "application/pdf")
        is False
    )

    # 4. Unique output path never collides or overwrites.
    first = _build_unique_output_path(tmp_path, "paper", ".pdf")
    first.write_bytes(b"1")
    second = _build_unique_output_path(tmp_path, "paper", ".pdf")
    assert second != first
    assert second.name == "paper_2.pdf"


def test_web_viewer_ux_load_progress_find_bar_and_markdown_dark_mode(
    tmp_path: Path,
) -> None:
    from annolid.gui.widgets.web_viewer_helpers import _build_local_markdown_view_html

    # Markdown view supports dark color scheme cleanly.
    md = tmp_path / "guide.md"
    md.write_text("# Dark Ready\n\nBody text.\n", encoding="utf-8")
    rendered = _build_local_markdown_view_html(
        source_path=md, markdown_text=md.read_text(encoding="utf-8")
    )
    assert "color-scheme: light dark" in rendered
    assert "@media (prefers-color-scheme: dark)" in rendered

    # Load progress, Stop/Reload toggle, and Find bar state transitions.
    found_queries: list[tuple[str, object]] = []
    stopped: list[bool] = []
    statuses: list[str] = []

    class _FakeProgressBar:
        def __init__(self) -> None:
            self.value = 0
            self.visible = False

        def setValue(self, v: int) -> None:
            self.value = v

        def setVisible(self, flag: bool) -> None:
            self.visible = flag

    class _FakeFindInput:
        def __init__(self, text: str = "") -> None:
            self._text = text
            self.focused = False

        def text(self) -> str:
            return self._text

        def setFocus(self) -> None:
            self.focused = True

        def selectAll(self) -> None:
            return None

    class _FakeFindBar:
        def __init__(self) -> None:
            self._visible = False

        def setVisible(self, flag: bool) -> None:
            self._visible = flag

        def isVisible(self) -> bool:
            return self._visible

    class _FakeWebView:
        def stop(self) -> None:
            stopped.append(True)

        def findText(self, query: str, *args) -> None:
            found_queries.append((query, args))

        def setFocus(self) -> None:
            return None

        def page(self):
            return types.SimpleNamespace(title=lambda: "Example")

        def url(self):
            return types.SimpleNamespace(toString=lambda: "https://example.org")

    class _Signal:
        @staticmethod
        def emit(msg: str) -> None:
            statuses.append(msg)

    class _FakeViewer:
        _web_view = _FakeWebView()
        _current_url = "https://example.org"
        _source_url = ""
        _is_loading = False
        _load_progress = 0
        _save_in_progress = False
        _last_saved_path = ""
        _last_saved_kind = ""
        load_progress_bar = _FakeProgressBar()
        find_bar = _FakeFindBar()
        find_input = _FakeFindInput("annolid")
        status_changed = _Signal()

        def _update_reload_button_state(self) -> None:
            return None

        def _update_nav_buttons(self) -> None:
            return None

        def _is_saveable_pdf_url(self, _url: str) -> bool:
            return False

        def _hide_find_bar(self) -> None:
            WebViewerWidget._hide_find_bar(self)

        def _stop_loading(self) -> None:
            WebViewerWidget._stop_loading(self)

    v = _FakeViewer()
    WebViewerWidget._on_load_progress(v, 45)
    assert v._is_loading is True
    assert v._load_progress == 45
    assert v.load_progress_bar.visible is True
    state = WebViewerWidget.get_state(v)
    assert state["loading"] is True
    assert state["load_progress"] == 45

    # Esc closes Find bar first if open, otherwise stops page load.
    WebViewerWidget._show_find_bar(v)
    assert v.find_bar.isVisible() is True
    WebViewerWidget._find_in_page(v, backward=False)
    assert found_queries[-1][0] == "annolid"

    WebViewerWidget._handle_escape_shortcut(v)
    assert v.find_bar.isVisible() is False
    assert stopped == []

    WebViewerWidget._handle_escape_shortcut(v)
    assert stopped == [True]
    assert v._is_loading is False


def test_web_manager_shutdown_and_ephemeral_profile_cache_cap() -> None:
    configured: list[tuple[str, object]] = []

    class _FakeProfileWithCap:
        NoPersistentCookies = "no-cookies"
        MemoryHttpCache = "mem-cache"

        def setPersistentCookiesPolicy(self, policy) -> None:
            configured.append(("cookies", policy))

        def setHttpCacheType(self, kind) -> None:
            configured.append(("cache", kind))

        def setHttpCacheMaximumSize(self, size: int) -> None:
            configured.append(("max_size", size))

    profile = create_ephemeral_web_profile(
        types.SimpleNamespace(QWebEngineProfile=_FakeProfileWithCap)
    )
    assert isinstance(profile, _FakeProfileWithCap)
    assert any(k == "max_size" and v > 0 for k, v in configured)

    events: list[str] = []

    class _FakeViewer:
        def close(self) -> None:
            events.append("close")

    class _FakeStack:
        def removeWidget(self, _widget) -> None:
            events.append("removeWidget")

    manager = WebManager.__new__(WebManager)
    manager.viewer_stack = _FakeStack()
    manager.web_viewer = _FakeViewer()
    manager.shutdown()
    assert manager.web_viewer is None
    assert events == ["removeWidget", "close"]
    idle_state = manager.get_web_state()
    assert idle_state["loading"] is False
    assert idle_state["load_progress"] == 0


def test_mcp_browser_scroll_zero_image_metadata_and_single_snapshot_eval(
    monkeypatch,
) -> None:
    from annolid.core.agent.tools.mcp_browser import (
        McpBrowserScrollTool,
        McpBrowserTool,
        _call_mcp_tool,
    )

    class _FakeTextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeImageContent:
        def __init__(self, mimeType: str = "image/png", data: str = "AAAA") -> None:
            self.mimeType = mimeType
            self.data = data

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        types.SimpleNamespace(
            types=types.SimpleNamespace(
                TextContent=_FakeTextContent,
                ImageContent=_FakeImageContent,
            )
        ),
    )

    # 1. delta_y=0 is a clean no-op and never starts/calls a session.
    scroll_zero = json.loads(asyncio.run(McpBrowserScrollTool().execute(delta_y=0)))
    assert scroll_zero["ok"] is True
    assert scroll_zero["delta_y"] == 0

    # 2. ImageContent blocks surface metadata without raw base64 bloat, and snapshot runs evaluate once.
    class _Session:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def list_tools(self):
            return types.SimpleNamespace(
                tools=[types.SimpleNamespace(name="browser_evaluate")]
            )

        async def call_tool(self, name: str, args: dict):
            del args
            self.calls.append(name)
            if name == "browser_evaluate":
                return types.SimpleNamespace(
                    content=[_FakeTextContent('"https://example.org"')]
                )
            if name == "browser_take_screenshot":
                return types.SimpleNamespace(
                    content=[_FakeImageContent("image/png", "HUGE_BASE64_PAYLOAD")]
                )
            return types.SimpleNamespace(
                content=[_FakeTextContent("Page snapshot text")]
            )

    sess = _Session()
    snap = asyncio.run(_call_mcp_tool(sess, "browser_snapshot"))
    assert snap["ok"] is True
    # Snapshot without filename checks live URL after capture (catches mid-flight redirects in 1 RPC).
    assert sess.calls == ["browser_snapshot", "browser_evaluate"]
    assert snap["message"].count(UNTRUSTED_WEB_CONTENT_BANNER) == 1

    shot = asyncio.run(_call_mcp_tool(sess, "browser_take_screenshot"))
    assert shot["ok"] is True
    assert shot["image_count"] == 1
    assert shot["image_mime_types"] == ["image/png"]
    assert "HUGE_BASE64_PAYLOAD" not in json.dumps(shot)

    # 3. Failed unified navigate does not include a misleading url field.
    failed_nav = json.loads(
        asyncio.run(
            McpBrowserTool().execute(action="navigate", url="file:///etc/hosts")
        )
    )
    assert failed_nav["ok"] is False
    assert "url" not in failed_nav


def test_tool_handlers_web_pdf_int_coercion_scoring_and_wait_for_load() -> None:
    from annolid.core.agent.gui_backend.tool_handlers_web_pdf import (
        pdf_find_sections,
        pdf_get_text,
        web_capture_screenshot,
        web_describe_view,
        web_get_dom_text,
        web_scroll,
    )

    def _never_invoke(*_args, **_kwargs):
        raise AssertionError("slot must not run on invalid int arguments")

    assert (
        web_get_dom_text(invoke_widget_json_slot=_never_invoke, max_chars="abc")["ok"]
        is False
    )
    assert (
        web_capture_screenshot(invoke_widget_json_slot=_never_invoke, max_width="wide")[
            "ok"
        ]
        is False
    )
    assert (
        web_describe_view(invoke_widget_json_slot=_never_invoke, max_width="bad")["ok"]
        is False
    )
    assert (
        web_scroll(invoke_widget_json_slot=_never_invoke, delta_y="down")["ok"] is False
    )
    assert (
        pdf_get_text(invoke_widget_json_slot=_never_invoke, pages="two")["ok"] is False
    )
    assert (
        pdf_find_sections(invoke_widget_json_slot=_never_invoke, max_pages="all")["ok"]
        is False
    )

    # Structured extraction prefers highest-scoring multi-token / key:value line.
    extracted = web_extract_structured(
        get_state=lambda: {
            "ok": True,
            "has_page": True,
            "title": "Weather",
            "url": "https://example.org",
        },
        get_dom_text=lambda _n: {
            "ok": True,
            "text": ("Welcome to the wind station overview.\nWind Speed: 14 mph NW\n"),
        },
        fields=["wind speed"],
    )
    assert extracted["ok"] is True
    assert extracted["fields"]["wind speed"] == "Wind Speed: 14 mph NW"

    # web_run_steps supports get_state, save_current, and wait_for_load polling.
    states = [
        {"ok": True, "loading": True, "url": "https://example.org"},
        {"ok": True, "loading": True, "url": "https://example.org"},
        {"ok": True, "loading": False, "url": "https://example.org"},
    ]
    sleeps: list[int] = []

    async def _sleep(ms: int) -> None:
        sleeps.append(ms)

    async def _open_url(url: str) -> dict:
        return {"ok": True, "url": url}

    res = asyncio.run(
        web_run_steps(
            steps=[
                {"action": "wait_for_load", "wait_ms": 1000},
                {"action": "get_state"},
                {"action": "save_current"},
            ],
            stop_on_error=True,
            max_steps=5,
            open_url=_open_url,
            open_in_browser=lambda u: {"ok": True, "url": u},
            get_dom_text=lambda n: {"ok": True, "text": "", "max_chars": n},
            click=lambda s: {"ok": True, "selector": s},
            type_text=lambda s, t, sub: {"ok": True},
            scroll=lambda d: {"ok": True, "delta_y": d},
            find_forms=lambda: {"ok": True},
            capture_screenshot=lambda w: {"ok": True},
            describe_view=lambda w: {"ok": True},
            get_state=lambda: states.pop(0) if len(states) > 1 else states[0],
            save_current=lambda: {"ok": True, "kind": "html"},
            sleep_ms=_sleep,
        )
    )
    assert res["ok"] is True
    assert sleeps == [100, 100]
    assert res["results"][0]["result"]["loading"] is False
    assert res["results"][1]["result"]["url"] == "https://example.org"
    assert res["results"][2]["result"]["kind"] == "html"


def test_playwright_host_closes_browser_when_new_page_fails_and_guard_uses_cached_ips(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from annolid.core.agent.security_network import _VALIDATED_TARGET_EXT_KEY
    from annolid.sim2real import playwright_host

    # 1. guard_public_httpx_request skips redundant DNS resolution when extensions carry matching target.
    dns_calls = 0

    def _counting_resolve(url: str):
        nonlocal dns_calls
        dns_calls += 1
        return True, "", ("93.184.216.34",)

    monkeypatch.setattr(
        "annolid.core.agent.security_network.resolve_public_url_target",
        _counting_resolve,
    )
    req_cached = types.SimpleNamespace(
        url="https://example.org/a",
        extensions={
            _VALIDATED_TARGET_EXT_KEY: ("https://example.org/a", ("93.184.216.34",))
        },
    )
    asyncio.run(guard_public_httpx_request(req_cached))
    assert dns_calls == 0

    # Redirect changes request.url, so guard must re-resolve.
    req_redirected = types.SimpleNamespace(
        url="https://example.org/b",
        extensions={
            _VALIDATED_TARGET_EXT_KEY: ("https://example.org/a", ("93.184.216.34",))
        },
    )
    asyncio.run(guard_public_httpx_request(req_redirected))
    assert dns_calls == 1

    # 2. capture_threejs_scenarios closes browser and server if browser.new_page() raises.
    closed_events: list[str] = []

    class _FakeBrowser:
        def new_page(self, **_kwargs):
            raise RuntimeError("new_page failed")

        def close(self) -> None:
            closed_events.append("browser.close")

    class _FakePlaywrightCtx:
        chromium = types.SimpleNamespace(launch=lambda **_kw: _FakeBrowser())

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

    class _FakeServer:
        def shutdown(self) -> None:
            closed_events.append("server.shutdown")

        def server_close(self) -> None:
            closed_events.append("server.server_close")

    class _FakeThread:
        def join(self, timeout=None) -> None:
            del timeout
            closed_events.append("thread.join")

    monkeypatch.setitem(
        sys.modules,
        "playwright",
        types.SimpleNamespace(),
    )
    monkeypatch.setitem(
        sys.modules,
        "playwright.sync_api",
        types.SimpleNamespace(sync_playwright=lambda: _FakePlaywrightCtx()),
    )

    with pytest.raises(RuntimeError, match="new_page failed"):
        playwright_host.capture_threejs_scenarios(
            root_dir=tmp_path,
            scene_name="scene.html",
            scenarios=["s1"],
            frames_per_scenario=1,
            width=320,
            height=240,
            build_query=lambda _i, _s: {},
            on_frame=lambda _f: None,
            server_factory=lambda: (
                _FakeServer(),
                "http://127.0.0.1:9999",
                _FakeThread(),
            ),  # type: ignore[return-value]
        )

    assert closed_events == [
        "browser.close",
        "server.shutdown",
        "server.server_close",
        "thread.join",
    ]
