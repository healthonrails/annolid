"""MCP Browser tools using Playwright MCP server for standalone browser automation.

These tools provide browser automation capabilities independent of the GUI,
using the MCP protocol to connect to a Playwright MCP server.
"""

import asyncio
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
import weakref
from pathlib import Path
from typing import Any, Dict, Optional

from annolid.core.agent.security_network import (
    _is_blocked_address,
    validate_http_url_shape,
)
from annolid.utils.logger import logger
from annolid.utils.safe_http import safe_urlopen, validate_http_url

from .function_base import FunctionTool
from .function_registry import FunctionToolRegistry
from .resolve import ensure_node_env, resolve_command
from .web_runtime import UNTRUSTED_WEB_CONTENT_BANNER

# Global session and browser state for MCP browser tools
_mcp_browser_session: Optional[Any] = None
_mcp_browser_stack: Optional[Any] = None
_mcp_browser_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()
_mcp_session_evaluate_support: "weakref.WeakKeyDictionary[Any, bool]" = (
    weakref.WeakKeyDictionary()
)
_BROWSER_SAFE_URL_SCHEMES = {"http", "https", "about"}
_MCP_BROWSER_CONNECT_TIMEOUT_S = 30.0
_MAX_BROWSER_SNAPSHOT_CHARS = 100_000
_MAX_PREFLIGHT_REDIRECT_HOPS = 5
_PREFLIGHT_TIMEOUT_S = 3.0
_SAFE_OUTPUT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,254}$")
_SCHEME_PREFIX_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$")
_MCP_PAGE_URL_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:page\s+)?url\s*:\s*([^\s<>\"'`]+)",
    re.IGNORECASE,
)
_EVAL_URL_QUOTED_RE = re.compile(
    r"""["']((?:https?|about|file|javascript|data|chrome|edge|blob):[^"'\s]+)["']""",
    re.IGNORECASE,
)
_EVAL_URL_BARE_RE = re.compile(
    r"""\b((?:https?|about|file|javascript|data|chrome|edge|blob):[^\s"'<>`]+)""",
    re.IGNORECASE,
)
_BLOCKED_INTERNAL_HOSTNAMES = frozenset(
    {
        "localhost",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "instance-data",
        "host.docker.internal",
    }
)
_BLOCKED_INTERNAL_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
)


def _get_mcp_browser_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _mcp_browser_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _mcp_browser_locks[loop] = lock
    return lock


def _is_blocked_browser_hostname(hostname: str) -> bool:
    host = str(hostname or "").strip().lower().rstrip(".")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host:
        return True
    if host in _BLOCKED_INTERNAL_HOSTNAMES:
        return True
    if any(host.endswith(suffix) for suffix in _BLOCKED_INTERNAL_SUFFIXES):
        return True
    # Catch non-standard IPv4 encodings (decimal, hex, octal, short forms like 127.1).
    try:
        packed = socket.inet_aton(host)
    except OSError:
        packed = None
    if packed is not None:
        if _is_blocked_address(ipaddress.IPv4Address(packed)):
            return True
    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and _is_blocked_address(ip_obj):
        return True
    return False


def _validate_browser_url(url: str) -> tuple[str, str]:
    value = str(url or "").strip()
    if not value:
        return "", "url is required"
    lower = value.lower()
    if lower == "about:blank":
        return value, ""
    if "://" not in value:
        scheme_match = _SCHEME_PREFIX_RE.match(value)
        if scheme_match:
            prefix = scheme_match.group(1).lower()
            rest = scheme_match.group(2)
            # Treat `<host>:<port>` (e.g. example.org:8080/path) as host+port,
            # while rejecting explicit non-http schemes like javascript:, data:, file:, about:.
            if prefix == "about":
                return "", "Only about:blank is allowed for about: URLs"
            if not re.match(r"^\d{1,5}(?:[/?#].*)?$", rest):
                return "", f"Unsupported URL scheme: {prefix}"
        value = f"https://{value}"
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(value)
    except Exception:
        return "", "Invalid URL"
    scheme = str(parsed.scheme or "").lower().strip()
    if scheme not in _BROWSER_SAFE_URL_SCHEMES:
        return "", f"Unsupported URL scheme: {scheme or '(none)'}"
    if scheme == "about":
        if lower != "about:blank":
            return "", "Only about:blank is allowed for about: URLs"
        return value, ""
    if not str(parsed.netloc or "").strip():
        return "", "URL must include a hostname"

    shape_ok, shape_error = validate_http_url_shape(value)
    if not shape_ok:
        return "", shape_error

    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    if _is_blocked_browser_hostname(hostname):
        return "", f"Blocked private or internal hostname: {hostname}"

    # When DNS is available, reject hostnames that resolve to private/loopback/metadata IPs.
    try:
        infos = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError:
        infos = []
    for info in infos:
        try:
            resolved = ipaddress.ip_address(info[4][0])
        except (IndexError, ValueError):
            continue
        if _is_blocked_address(resolved):
            return "", f"Blocked private or internal resolved address: {resolved}"

    return value, ""


def _validate_browser_output_filename(filename: Any) -> tuple[str, str]:
    """Validate optional Playwright snapshot/screenshot output filename against path traversal."""
    raw = str(filename or "").strip()
    if not raw:
        return "", ""
    if "\x00" in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return "", "Invalid filename: control characters are not allowed"
    if "/" in raw or "\\" in raw:
        return (
            "",
            "Invalid filename: path separators are not allowed; provide a plain filename",
        )
    candidate = Path(raw)
    if (
        candidate.is_absolute()
        or candidate.drive
        or raw in {".", ".."}
        or ".." in candidate.parts
    ):
        return "", "Invalid filename: path traversal or absolute paths are not allowed"
    if not _SAFE_OUTPUT_FILENAME_RE.fullmatch(raw):
        return (
            "",
            "Invalid filename: only alphanumeric characters, dots, dashes, and underscores are allowed",
        )
    return raw, ""


def _frame_browser_snapshot(text: str) -> str:
    content = str(text or "")
    if not content:
        return "(no content)"
    if len(content) > _MAX_BROWSER_SNAPSHOT_CHARS:
        content = (
            content[:_MAX_BROWSER_SNAPSHOT_CHARS] + "\n... [browser snapshot truncated]"
        )
    return f"{UNTRUSTED_WEB_CONTENT_BANNER}\n{content}"


def _extract_mcp_page_urls(text: str) -> list[str]:
    """Extract reported Page URL / URL headers from Playwright MCP text output."""
    urls: list[str] = []
    for match in _MCP_PAGE_URL_LINE_RE.finditer(str(text or "")):
        candidate = match.group(1).strip().rstrip(".,;)]}")
        if candidate and candidate not in urls:
            urls.append(candidate)
    return urls


def _extract_evaluated_url(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    match = _EVAL_URL_QUOTED_RE.search(raw)
    if match:
        return match.group(1).strip()
    match = _EVAL_URL_BARE_RE.search(raw)
    if match:
        return match.group(1).strip().rstrip(".,;)]}")
    return ""


def _preflight_browser_redirect_chain(url: str) -> str:
    """Follow HTTP 3xx HEAD redirect headers before Playwright navigates.

    Blocks server-side redirects to private/internal/metadata targets before
    Playwright ever sends a request to the redirected destination. Tolerates
    offline environments and servers that reject HEAD requests.
    """
    current_url = str(url or "").strip()
    if not current_url.lower().startswith(("http://", "https://")):
        return ""
    for _ in range(_MAX_PREFLIGHT_REDIRECT_HOPS):
        parsed = urllib.parse.urlsplit(current_url)
        hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
        if not hostname:
            return "URL must include a hostname"
        try:
            infos = socket.getaddrinfo(
                hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM
            )
        except OSError:
            # Offline test environment or DNS unavailable locally.
            return ""
        for info in infos:
            try:
                resolved = ipaddress.ip_address(info[4][0])
            except (IndexError, ValueError):
                continue
            if _is_blocked_address(resolved):
                return f"Blocked private or internal resolved address: {resolved}"

        req = urllib.request.Request(  # noqa: S310 - validated above
            current_url,
            method="HEAD",
            headers={"User-Agent": "annolid-browser-preflight/1.0"},
        )
        try:
            with safe_urlopen(
                req,
                timeout=_PREFLIGHT_TIMEOUT_S,
                allowed_schemes=("http", "https"),
                allow_private=False,
                allow_loopback=False,
                allow_redirects=False,
                urlopen_func=urllib.request.urlopen,
            ) as response:
                status = int(getattr(response, "status", 200) or 200)
                headers = getattr(response, "headers", None)
                location = (
                    str(headers.get("Location") or "").strip()
                    if headers is not None and hasattr(headers, "get")
                    else ""
                )
                if status not in {301, 302, 303, 307, 308} or not location:
                    return ""
        except urllib.error.HTTPError as exc:
            if int(exc.code or 0) not in {301, 302, 303, 307, 308}:
                return ""
            headers = getattr(exc, "headers", None)
            location = (
                str(headers.get("Location") or "").strip()
                if headers is not None and hasattr(headers, "get")
                else ""
            )
            if not location:
                return ""
        except ValueError as exc:
            return f"Blocked unsafe navigation target: {exc}"
        except Exception:
            return ""

        next_url = urllib.parse.urljoin(current_url, location)
        validated_next, next_err = _validate_browser_url(next_url)
        if next_err:
            return f"Blocked HTTP redirect to unsafe URL ({next_url}): {next_err}"
        current_url = validated_next
    return ""


async def _call_mcp_tool_raw(
    session: Any, tool_name: str, args: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": False}
    try:
        from mcp import types

        result = await session.call_tool(tool_name, args or {})
        texts: list[str] = []
        for block in getattr(result, "content", []) or []:
            if isinstance(block, types.TextContent):
                texts.append(str(block.text or ""))
        if bool(getattr(result, "isError", False)):
            payload["ok"] = False
            payload["error"] = (
                "\n".join(texts).strip() or "MCP browser tool returned an error"
            )
            return payload
        payload["ok"] = True
        if texts:
            payload["message"] = "\n".join(texts)
    except Exception as exc:
        payload["error"] = str(exc)
    return payload


async def _session_supports_evaluate(session: Any) -> bool:
    try:
        cached = _mcp_session_evaluate_support.get(session)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    supported = False
    list_tools = getattr(session, "list_tools", None)
    if callable(list_tools):
        try:
            listed = await asyncio.wait_for(list_tools(), timeout=5.0)
            tools = getattr(listed, "tools", listed) or []
            for item in tools:
                if str(getattr(item, "name", "") or "") == "browser_evaluate":
                    supported = True
                    break
        except Exception:
            supported = False
    try:
        _mcp_session_evaluate_support[session] = supported
    except TypeError:
        pass
    return supported


async def _evict_unsafe_browser_tab(session: Any) -> None:
    try:
        await _call_mcp_tool_raw(session, "browser_navigate", {"url": "about:blank"})
    except Exception:
        pass


async def _check_live_page_url(session: Any) -> Optional[str]:
    """Query live window.location.href via browser_evaluate when supported."""
    if not await _session_supports_evaluate(session):
        return None
    eval_res = await _call_mcp_tool_raw(
        session, "browser_evaluate", {"function": "() => window.location.href"}
    )
    if not eval_res.get("ok"):
        return None
    live_url = _extract_evaluated_url(str(eval_res.get("message") or ""))
    if not live_url:
        return None
    _, url_err = _validate_browser_url(live_url)
    if url_err:
        await _evict_unsafe_browser_tab(session)
        return f"Blocked unsafe browser destination ({live_url}): {url_err}"
    return None


_PAGE_INTERACTION_TOOLS = frozenset(
    {
        "browser_navigate",
        "browser_click",
        "browser_type",
        "browser_press_key",
        "browser_wait_for",
        "browser_snapshot",
        "browser_take_screenshot",
    }
)


async def _call_mcp_tool(
    session: Any, tool_name: str, args: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    call_args = dict(args or {})
    if tool_name == "browser_navigate":
        validated_url, url_err = _validate_browser_url(str(call_args.get("url") or ""))
        if url_err:
            return {"ok": False, "error": url_err}
        call_args["url"] = validated_url
        preflight_err = await asyncio.to_thread(
            _preflight_browser_redirect_chain, validated_url
        )
        if preflight_err:
            return {"ok": False, "error": preflight_err}

    # Before capturing a snapshot or writing a screenshot, verify the live page URL
    # has not drifted to a private/internal origin via delayed client-side redirect.
    if tool_name in {"browser_snapshot", "browser_take_screenshot"}:
        live_err = await _check_live_page_url(session)
        if live_err:
            return {"ok": False, "error": live_err}

    payload = await _call_mcp_tool_raw(session, tool_name, call_args)
    if not payload.get("ok") or tool_name not in _PAGE_INTERACTION_TOOLS:
        return payload

    reported_urls = _extract_mcp_page_urls(str(payload.get("message") or ""))
    for reported_url in reported_urls:
        _, reported_err = _validate_browser_url(reported_url)
        if reported_err:
            await _evict_unsafe_browser_tab(session)
            return {
                "ok": False,
                "error": (
                    f"Blocked unsafe browser destination ({reported_url}): {reported_err}"
                ),
            }

    if not reported_urls:
        live_err = await _check_live_page_url(session)
        if live_err:
            return {"ok": False, "error": live_err}

    return payload


async def _ensure_mcp_browser_session(mcp_servers: Dict[str, Any]) -> Optional[Any]:
    """Ensure MCP browser session is connected."""
    global _mcp_browser_session, _mcp_browser_stack

    if _mcp_browser_session is not None:
        return _mcp_browser_session

    async with _get_mcp_browser_lock():
        if _mcp_browser_session is not None:
            return _mcp_browser_session

        # Look for Playwright MCP server configuration
        playwright_cfg = None
        for name, cfg in mcp_servers.items():
            if "playwright" in name.lower():
                playwright_cfg = cfg
                break

        if playwright_cfg is None:
            logger.warning("No Playwright MCP server configured")
            return None

        stack: Optional[Any] = None
        try:
            from contextlib import AsyncExitStack
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            # Handle config as dict or object
            if hasattr(playwright_cfg, "to_dict"):
                c = playwright_cfg
            else:
                from annolid.core.agent.config.schema import MCPServerConfig

                c = MCPServerConfig.from_dict(playwright_cfg)

            stack = AsyncExitStack()
            await stack.__aenter__()
            if c.command:
                resolved_cmd = resolve_command(c.command)
                if resolved_cmd is None:
                    logger.warning(
                        "MCP browser: command '%s' not found on PATH", c.command
                    )
                    await stack.aclose()
                    return None
                server_env = ensure_node_env()
                if c.env:
                    server_env.update(c.env)
                params = StdioServerParameters(
                    command=resolved_cmd, args=c.args, env=server_env
                )
                read, write = await asyncio.wait_for(
                    stack.enter_async_context(stdio_client(params)),
                    timeout=_MCP_BROWSER_CONNECT_TIMEOUT_S,
                )
            elif c.url:
                try:
                    safe_server_url = validate_http_url(
                        str(c.url or "").strip(),
                        allowed_schemes=("http", "https"),
                        allow_private=False,
                        allow_loopback=True,
                        resolve_dns=False,
                    )
                except ValueError as exc:
                    logger.warning(
                        "MCP browser: invalid server URL %r (%s)", c.url, exc
                    )
                    await stack.aclose()
                    return None
                from mcp.client.streamable_http import streamable_http_client

                read, write, _ = await asyncio.wait_for(
                    stack.enter_async_context(streamable_http_client(safe_server_url)),
                    timeout=_MCP_BROWSER_CONNECT_TIMEOUT_S,
                )
            else:
                logger.warning("MCP browser: no command or url configured")
                await stack.aclose()
                return None

            session = await asyncio.wait_for(
                stack.enter_async_context(ClientSession(read, write)),
                timeout=_MCP_BROWSER_CONNECT_TIMEOUT_S,
            )
            await asyncio.wait_for(
                session.initialize(), timeout=_MCP_BROWSER_CONNECT_TIMEOUT_S
            )
            _mcp_browser_stack = stack
            _mcp_browser_session = session
            logger.info("MCP browser session connected")
            return _mcp_browser_session

        except ImportError:
            logger.warning("mcp package not installed")
            if stack is not None:
                try:
                    await stack.aclose()
                except Exception:
                    pass
            return None
        except Exception as e:
            logger.error("Failed to connect to MCP browser: %s", e)
            if stack is not None:
                try:
                    await stack.aclose()
                except Exception:
                    pass
            return None


async def _close_mcp_browser_session() -> None:
    """Close the MCP browser session."""
    global _mcp_browser_session, _mcp_browser_stack

    if _mcp_browser_stack is not None:
        try:
            await _mcp_browser_stack.aclose()
        except Exception:
            pass
    _mcp_browser_session = None
    _mcp_browser_stack = None


class McpBrowserNavigateTool(FunctionTool):
    """Navigate to a URL using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_navigate"

    @property
    def description(self) -> str:
        return "Navigate to a URL in the browser using Playwright MCP."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"url": {"type": "string", "minLength": 1}},
            "required": ["url"],
        }

    async def execute(self, **kwargs: Any) -> str:
        url, url_error = _validate_browser_url(kwargs.get("url", ""))
        if url_error:
            return json.dumps({"error": url_error})

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        payload = await _call_mcp_tool(session, "browser_navigate", {"url": url})
        if not payload.get("ok"):
            return json.dumps(payload)
        payload["url"] = url
        return json.dumps(payload)


class McpBrowserClickTool(FunctionTool):
    """Click an element using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_click"

    @property
    def description(self) -> str:
        return "Click an element on the page using Playwright MCP. Requires a page snapshot first."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "Element reference from page snapshot",
                },
                "element": {
                    "type": "string",
                    "description": "Human-readable element description",
                },
            },
            "required": ["ref"],
        }

    async def execute(self, **kwargs: Any) -> str:
        ref = kwargs.get("ref", "")
        element = kwargs.get("element", "")

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        payload = await _call_mcp_tool(
            session,
            "browser_click",
            {"ref": ref, "element": element},
        )
        return json.dumps(payload)


class McpBrowserTypeTool(FunctionTool):
    """Type text into an element using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_type"

    @property
    def description(self) -> str:
        return "Type text into an input element using Playwright MCP."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ref": {
                    "type": "string",
                    "description": "Element reference from page snapshot",
                },
                "text": {"type": "string", "description": "Text to type"},
                "submit": {
                    "type": "boolean",
                    "description": "Whether to submit after typing",
                },
                "slowly": {
                    "type": "boolean",
                    "description": "Type one character at a time",
                },
            },
            "required": ["ref", "text"],
        }

    async def execute(self, **kwargs: Any) -> str:
        ref = kwargs.get("ref", "")
        text = kwargs.get("text", "")
        submit = kwargs.get("submit", False)
        slowly = kwargs.get("slowly", False)

        if not ref or not text:
            return json.dumps({"error": "ref and text are required"})

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        payload = await _call_mcp_tool(
            session,
            "browser_type",
            {
                "ref": ref,
                "text": text,
                "submit": submit,
                "slowly": slowly,
            },
        )
        return json.dumps(payload)


class McpBrowserSnapshotTool(FunctionTool):
    """Get a snapshot of the current page using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_snapshot"

    @property
    def description(self) -> str:
        return "Get an accessibility snapshot of the current page using Playwright MCP."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Optional filename to save snapshot",
                },
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        filename, filename_error = _validate_browser_output_filename(
            kwargs.get("filename", "")
        )
        if filename_error:
            return json.dumps({"error": filename_error})

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        args = {}
        if filename:
            args["filename"] = filename
        payload = await _call_mcp_tool(session, "browser_snapshot", args)
        if not payload.get("ok"):
            return json.dumps(payload)
        return _frame_browser_snapshot(str(payload.get("message") or ""))


class McpBrowserScreenshotTool(FunctionTool):
    """Take a screenshot using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_screenshot"

    @property
    def description(self) -> str:
        return "Take a screenshot of the current page using Playwright MCP."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["png", "jpeg"], "default": "png"},
                "filename": {
                    "type": "string",
                    "description": "Optional filename to save screenshot",
                },
                "fullPage": {"type": "boolean", "description": "Capture full page"},
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        screenshot_type = kwargs.get("type", "png")
        filename, filename_error = _validate_browser_output_filename(
            kwargs.get("filename", "")
        )
        if filename_error:
            return json.dumps({"error": filename_error})
        full_page = kwargs.get("fullPage", False)

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        payload = await _call_mcp_tool(
            session,
            "browser_take_screenshot",
            {
                "type": screenshot_type,
                "filename": filename,
                "fullPage": full_page,
            },
        )
        return json.dumps(payload)


class McpBrowserScrollTool(FunctionTool):
    """Scroll the page using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_scroll"

    @property
    def description(self) -> str:
        return "Scroll the page using Playwright MCP."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "delta_y": {
                    "type": "integer",
                    "description": "Vertical scroll delta in pixels",
                },
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        # MCP browser uses press_key for scrolling
        raw_delta_y = kwargs.get("delta_y", 800)
        try:
            delta_y = int(raw_delta_y)
        except (TypeError, ValueError):
            delta_y = 800
        key = "PageUp" if delta_y < 0 else "PageDown"

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        payload = await _call_mcp_tool(session, "browser_press_key", {"key": key})
        return json.dumps(payload)


class McpBrowserCloseTool(FunctionTool):
    """Close the browser using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_close"

    @property
    def description(self) -> str:
        return "Close the browser using Playwright MCP."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    async def execute(self, **kwargs: Any) -> str:
        await _close_mcp_browser_session()
        return json.dumps({"ok": True, "message": "Browser closed"})


class McpBrowserWaitTool(FunctionTool):
    """Wait for text or time using Playwright MCP."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser_wait"

    @property
    def description(self) -> str:
        return "Wait for text to appear or disappear, or wait for a specified time."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to wait for"},
                "textGone": {
                    "type": "string",
                    "description": "Text to wait for to disappear",
                },
                "time": {"type": "integer", "description": "Time to wait in seconds"},
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        text = kwargs.get("text", "")
        text_gone = kwargs.get("textGone", "")
        wait_time = kwargs.get("time", 0)

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps({"error": "MCP browser session not available"})

        args = {}
        if text:
            args["text"] = text
        if text_gone:
            args["textGone"] = text_gone
        if wait_time:
            args["time"] = wait_time
        payload = await _call_mcp_tool(session, "browser_wait_for", args)
        if not payload.get("ok"):
            return json.dumps(payload)
        return str(payload.get("message") or "(no content)")


class McpBrowserTool(FunctionTool):
    """Unified browser control tool with high-leverage actions."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @property
    def name(self) -> str:
        return "mcp_browser"

    @property
    def description(self) -> str:
        return (
            "Unified browser control tool for status/start/stop/navigate/snapshot/"
            "screenshot/act/wait operations through Playwright MCP."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "status",
                        "start",
                        "stop",
                        "navigate",
                        "snapshot",
                        "screenshot",
                        "act",
                        "wait",
                    ],
                },
                "url": {"type": "string"},
                "filename": {"type": "string"},
                "type": {"type": "string", "enum": ["png", "jpeg"]},
                "fullPage": {"type": "boolean"},
                "operation": {
                    "type": "string",
                    "enum": ["click", "type", "press_key"],
                },
                "ref": {"type": "string"},
                "element": {"type": "string"},
                "text": {"type": "string"},
                "submit": {"type": "boolean"},
                "slowly": {"type": "boolean"},
                "key": {"type": "string"},
                "textGone": {"type": "string"},
                "time": {"type": "integer"},
            },
            "required": ["action"],
        }

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        if action == "status":
            return json.dumps(
                {
                    "ok": True,
                    "connected": _mcp_browser_session is not None,
                    "message": (
                        "MCP browser session connected"
                        if _mcp_browser_session is not None
                        else "MCP browser session not connected"
                    ),
                }
            )
        if action == "stop":
            await _close_mcp_browser_session()
            return json.dumps(
                {"ok": True, "connected": False, "message": "Browser closed"}
            )

        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return json.dumps(
                {"ok": False, "error": "MCP browser session not available"}
            )

        if action == "start":
            return json.dumps(
                {"ok": True, "connected": True, "message": "Browser ready"}
            )
        if action == "navigate":
            url, url_error = _validate_browser_url(kwargs.get("url", ""))
            if url_error:
                return json.dumps({"ok": False, "error": url_error})
            payload = await _call_mcp_tool(session, "browser_navigate", {"url": url})
            payload["url"] = url
            return json.dumps(payload)
        if action == "snapshot":
            args: Dict[str, Any] = {}
            filename, filename_error = _validate_browser_output_filename(
                kwargs.get("filename", "")
            )
            if filename_error:
                return json.dumps({"ok": False, "error": filename_error})
            if filename:
                args["filename"] = filename
            payload = await _call_mcp_tool(session, "browser_snapshot", args)
            if payload.get("ok") and payload.get("message"):
                payload["message"] = _frame_browser_snapshot(str(payload["message"]))
                payload["untrusted_content"] = True
            return json.dumps(payload)
        if action == "screenshot":
            filename, filename_error = _validate_browser_output_filename(
                kwargs.get("filename", "")
            )
            if filename_error:
                return json.dumps({"ok": False, "error": filename_error})
            return json.dumps(
                await _call_mcp_tool(
                    session,
                    "browser_take_screenshot",
                    {
                        "type": str(kwargs.get("type") or "png"),
                        "filename": filename,
                        "fullPage": bool(kwargs.get("fullPage", False)),
                    },
                )
            )
        if action == "act":
            operation = str(kwargs.get("operation") or "").strip().lower()
            if operation == "click":
                return json.dumps(
                    await _call_mcp_tool(
                        session,
                        "browser_click",
                        {
                            "ref": str(kwargs.get("ref") or ""),
                            "element": str(kwargs.get("element") or ""),
                        },
                    )
                )
            if operation == "type":
                return json.dumps(
                    await _call_mcp_tool(
                        session,
                        "browser_type",
                        {
                            "ref": str(kwargs.get("ref") or ""),
                            "text": str(kwargs.get("text") or ""),
                            "submit": bool(kwargs.get("submit", False)),
                            "slowly": bool(kwargs.get("slowly", False)),
                        },
                    )
                )
            if operation == "press_key":
                key = str(kwargs.get("key") or "").strip() or "PageDown"
                return json.dumps(
                    await _call_mcp_tool(session, "browser_press_key", {"key": key})
                )
            return json.dumps({"ok": False, "error": "Unsupported act operation"})
        if action == "wait":
            wait_args: Dict[str, Any] = {}
            if kwargs.get("text"):
                wait_args["text"] = str(kwargs.get("text"))
            if kwargs.get("textGone"):
                wait_args["textGone"] = str(kwargs.get("textGone"))
            if kwargs.get("time") is not None:
                wait_args["time"] = int(kwargs.get("time") or 0)
            return json.dumps(
                await _call_mcp_tool(session, "browser_wait_for", wait_args)
            )
        return json.dumps({"ok": False, "error": "Unsupported action"})


def register_mcp_browser_tools(
    registry: FunctionToolRegistry,
    mcp_servers: Optional[Dict[str, Any]] = None,
) -> None:
    """Register MCP browser tools for standalone browser automation.

    These tools connect to a Playwright MCP server and provide browser
    automation capabilities without requiring the GUI to be running.
    """
    registry.register(McpBrowserTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserNavigateTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserClickTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserTypeTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserSnapshotTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserScreenshotTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserScrollTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserCloseTool(mcp_servers=mcp_servers))
    registry.register(McpBrowserWaitTool(mcp_servers=mcp_servers))
    logger.info("Registered MCP browser tools")
