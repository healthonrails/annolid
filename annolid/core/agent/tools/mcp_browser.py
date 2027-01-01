"""MCP Browser tools using Playwright MCP server for standalone browser automation.

These tools provide browser automation capabilities independent of the GUI,
using the MCP protocol to connect to a Playwright MCP server.
"""

from __future__ import annotations

import asyncio
import builtins
import hashlib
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
from annolid.utils.safe_http import (
    _BLOCKED_INTERNAL_HOSTNAMES as _BLOCKED_INTERNAL_HOSTNAMES,
    _BLOCKED_INTERNAL_SUFFIXES as _BLOCKED_INTERNAL_SUFFIXES,
    is_blocked_internal_hostname,
    safe_urlopen,
    validate_http_url,
)

from .function_base import FunctionTool
from .function_registry import FunctionToolRegistry
from .resolve import ensure_node_env, resolve_command
from .web_runtime import UNTRUSTED_WEB_CONTENT_BANNER, sanitize_web_error

# Global session and browser state for MCP browser tools
_mcp_browser_session: Optional[Any] = None
_mcp_browser_stack: Optional[Any] = None
_mcp_browser_loop: Optional[asyncio.AbstractEventLoop] = None
_mcp_browser_config_fingerprint: Optional[str] = None
_mcp_browser_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()
_mcp_session_evaluate_support: "weakref.WeakKeyDictionary[Any, bool]" = (
    weakref.WeakKeyDictionary()
)
_BROWSER_SAFE_URL_SCHEMES = {"http", "https", "about"}
_MCP_BROWSER_CONNECT_TIMEOUT_S = 30.0
_MCP_BROWSER_CALL_TIMEOUT_S = 45.0
_MAX_BROWSER_WAIT_SECONDS = 60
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
_DISCONNECT_ERROR_MARKERS = (
    "closedresourceerror",
    "event loop is closed",
    "broken pipe",
    "connection closed",
    "stream closed",
    "eof",
)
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


def _get_mcp_browser_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _mcp_browser_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _mcp_browser_locks[loop] = lock
    return lock


def _is_blocked_browser_hostname(hostname: str) -> bool:
    host = str(hostname or "").strip().lower().rstrip(".")
    return is_blocked_internal_hostname(host, allow_loopback=False)


def _bound_wait_seconds(value: Any, *, maximum: int = _MAX_BROWSER_WAIT_SECONDS) -> int:
    try:
        seconds = int(value or 0)
    except (TypeError, ValueError):
        return 0
    return max(0, min(seconds, int(maximum)))


def _is_transport_disconnect_error(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionError, EOFError)):
        return True
    name = type(exc).__name__.lower()
    message = str(exc or "").lower()
    return any(
        marker in name or marker in message for marker in _DISCONNECT_ERROR_MARKERS
    )


def _check_resolved_hostname_addresses(
    hostname: str,
    *,
    strict_dns: bool,
    unresolvable_label: str = "hostname in strict DNS mode",
) -> tuple[str, bool]:
    """Resolve ``hostname`` and return ``(error_message, resolved_any_ip)``."""
    try:
        infos = socket.getaddrinfo(hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
    except OSError as exc:
        if strict_dns:
            return (
                f"Blocked unresolvable {unresolvable_label}: {hostname} ({exc})",
                False,
            )
        return "", False
    resolved_any = False
    for info in infos:
        try:
            resolved = ipaddress.ip_address(info[4][0])
        except (IndexError, ValueError):
            continue
        resolved_any = True
        if _is_blocked_address(resolved):
            return f"Blocked private or internal resolved address: {resolved}", True
    return "", resolved_any


def _validate_browser_url_with_dns_state(
    url: str, *, require_dns: bool | None = None
) -> tuple[str, str, bool]:
    value = str(url or "").strip()
    if not value:
        return "", "url is required", False
    lower = value.lower()
    if lower == "about:blank":
        return value, "", False
    if "://" not in value:
        scheme_match = _SCHEME_PREFIX_RE.match(value)
        if scheme_match:
            prefix = scheme_match.group(1).lower()
            rest = scheme_match.group(2)
            # Treat `<host>:<port>` (e.g. example.org:8080/path) as host+port,
            # while rejecting explicit non-http schemes like javascript:, data:, file:, about:.
            if prefix == "about":
                return "", "Only about:blank is allowed for about: URLs", False
            if not re.match(r"^\d{1,5}(?:[/?#].*)?$", rest):
                return "", f"Unsupported URL scheme: {prefix}", False
        value = f"https://{value}"

    try:
        parsed = urllib.parse.urlsplit(value)
    except Exception:
        return "", "Invalid URL", False
    scheme = str(parsed.scheme or "").lower().strip()
    if scheme not in _BROWSER_SAFE_URL_SCHEMES:
        return "", f"Unsupported URL scheme: {scheme or '(none)'}", False
    if scheme == "about":
        if lower != "about:blank":
            return "", "Only about:blank is allowed for about: URLs", False
        return value, "", False
    if not str(parsed.netloc or "").strip():
        return "", "URL must include a hostname", False

    shape_ok, shape_error = validate_http_url_shape(value)
    if not shape_ok:
        return "", shape_error, False

    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    if _is_blocked_browser_hostname(hostname):
        return "", f"Blocked private or internal hostname: {hostname}", False

    strict_dns = bool(require_dns)
    if require_dns is None:
        from annolid.core.agent.security_policy import is_production_mode

        strict_dns = bool(is_production_mode())
    dns_err, resolved_any = _check_resolved_hostname_addresses(
        hostname, strict_dns=strict_dns
    )
    if dns_err:
        return "", dns_err, resolved_any

    return value, "", resolved_any


def _validate_browser_url(
    url: str, *, require_dns: bool | None = None
) -> tuple[str, str]:
    validated, error, _ = _validate_browser_url_with_dns_state(
        url, require_dns=require_dns
    )
    return validated, error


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
    already_framed = content.startswith(UNTRUSTED_WEB_CONTENT_BANNER)
    if already_framed:
        body = content[len(UNTRUSTED_WEB_CONTENT_BANNER) :].lstrip("\r\n")
    else:
        body = content
    if len(body) > _MAX_BROWSER_SNAPSHOT_CHARS:
        body = body[:_MAX_BROWSER_SNAPSHOT_CHARS] + "\n... [browser snapshot truncated]"
    return f"{UNTRUSTED_WEB_CONTENT_BANNER}\n{body}"


def _extract_mcp_page_urls(text: str) -> list[str]:
    """Extract reported Page URL / URL headers from Playwright MCP text output."""
    urls: list[str] = []
    for match in _MCP_PAGE_URL_LINE_RE.finditer(str(text or "")):
        candidate = match.group(1).strip().rstrip(".,;)]}")
        if candidate and candidate not in urls:
            urls.append(candidate)
    return urls


def _extract_evaluated_url(text: str) -> str:
    raw = str(text or "").strip()[:16384]
    if not raw:
        return ""
    match = _EVAL_URL_QUOTED_RE.search(raw)
    if match:
        return match.group(1).strip()
    match = _EVAL_URL_BARE_RE.search(raw)
    if match:
        return match.group(1).strip().rstrip(".,;)]}")
    return ""


def _probe_preflight_hop(target_url: str, *, method: str) -> tuple[int, str, str]:
    """Send a single no-redirect HTTP probe and return (status, location, error)."""
    req = urllib.request.Request(  # noqa: S310 - validated by caller
        target_url,
        method=method,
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
            return status, location, ""
    except urllib.error.HTTPError as exc:
        status = int(exc.code or 0)
        headers = getattr(exc, "headers", None)
        location = (
            str(headers.get("Location") or "").strip()
            if headers is not None and hasattr(headers, "get")
            else ""
        )
        return status, location, ""
    except ValueError as exc:
        return 0, "", f"Blocked unsafe navigation target: {exc}"
    except Exception:
        return 0, "", ""


def _preflight_browser_redirect_chain(
    url: str, *, initial_dns_resolved: bool | None = None
) -> str:
    """Follow HTTP 3xx redirect headers before Playwright navigates.

    Uses HEAD by default and falls back once to GET (reading zero body bytes)
    when a server returns 405/501 for HEAD, so GET-only redirects to
    private/internal/metadata targets are blocked before Playwright navigates.
    """
    current_url = str(url or "").strip()
    if not current_url.lower().startswith(("http://", "https://")):
        return ""
    if initial_dns_resolved is False:
        # Offline/non-strict DNS environment: hostname could not be resolved locally.
        return ""
    for hop in range(_MAX_PREFLIGHT_REDIRECT_HOPS):
        parsed = urllib.parse.urlsplit(current_url)
        hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
        if not hostname:
            return "URL must include a hostname"
        if not (hop == 0 and initial_dns_resolved is True):
            from annolid.core.agent.security_policy import is_production_mode

            dns_err, resolved_any = _check_resolved_hostname_addresses(
                hostname,
                strict_dns=bool(is_production_mode()),
                unresolvable_label="redirect hostname",
            )
            if dns_err:
                return dns_err
            if not resolved_any:
                return ""

        status, location, probe_err = _probe_preflight_hop(current_url, method="HEAD")
        if probe_err:
            return probe_err
        if status in {405, 501}:
            status, location, probe_err = _probe_preflight_hop(
                current_url, method="GET"
            )
            if probe_err:
                return probe_err
        if status not in {301, 302, 303, 307, 308} or not location:
            return ""

        next_url = urllib.parse.urljoin(current_url, location)
        validated_next, next_err = _validate_browser_url(next_url)
        if next_err:
            return f"Blocked HTTP redirect to unsafe URL ({next_url}): {next_err}"
        current_url = validated_next
    return f"Blocked HTTP redirect chain exceeding {_MAX_PREFLIGHT_REDIRECT_HOPS} hops"


async def _call_mcp_tool_raw(
    session: Any,
    tool_name: str,
    args: Optional[Dict[str, Any]] = None,
    *,
    timeout_s: float = _MCP_BROWSER_CALL_TIMEOUT_S,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"ok": False}
    try:
        from mcp import types

        result = await asyncio.wait_for(
            session.call_tool(tool_name, args or {}),
            timeout=max(1.0, float(timeout_s)),
        )
        text_cls = getattr(types, "TextContent", None)
        image_cls = getattr(types, "ImageContent", None)
        texts: list[str] = []
        image_mime_types: list[str] = []
        for block in getattr(result, "content", []) or []:
            if text_cls is not None and isinstance(block, text_cls):
                texts.append(str(block.text or ""))
            elif image_cls is not None and isinstance(block, image_cls):
                mime = str(getattr(block, "mimeType", "") or "image/png").strip()
                image_mime_types.append(mime)
        if bool(getattr(result, "isError", False)):
            payload["ok"] = False
            payload["error"] = (
                "\n".join(texts).strip() or "MCP browser tool returned an error"
            )
            return payload
        payload["ok"] = True
        if texts:
            payload["message"] = "\n".join(texts)
        if image_mime_types:
            payload["image_count"] = len(image_mime_types)
            payload["image_mime_types"] = image_mime_types
    except asyncio.TimeoutError:
        payload["error"] = (
            f"MCP browser tool '{tool_name}' timed out after {int(timeout_s)}s"
        )
    except Exception as exc:
        if _is_transport_disconnect_error(exc) and session is _mcp_browser_session:
            await _close_mcp_browser_session()
        payload["error"] = sanitize_web_error(exc)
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


def _mcp_browser_cleanup_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [
        OSError,
        RuntimeError,
        TimeoutError,
        asyncio.TimeoutError,
        ValueError,
        TypeError,
        AttributeError,
    ]
    exc_group = getattr(builtins, "ExceptionGroup", None)
    if isinstance(exc_group, type):
        errors.append(exc_group)
    try:
        from mcp.shared.exceptions import McpError

        errors.append(McpError)
    except ImportError:
        pass
    return tuple(errors)


async def _evict_unsafe_browser_tab(session: Any) -> None:
    try:
        await _call_mcp_tool_raw(session, "browser_navigate", {"url": "about:blank"})
    except _mcp_browser_cleanup_errors():
        logger.debug(
            "Failed evicting unsafe MCP browser tab to about:blank",
            exc_info=True,
        )


async def _check_live_page_url(session: Any) -> Optional[str]:
    """Query live window.location.href via browser_evaluate when supported."""
    if not await _session_supports_evaluate(session):
        return None
    eval_res = await _call_mcp_tool_raw(
        session,
        "browser_evaluate",
        {"function": "() => window.location.href"},
        timeout_s=10.0,
    )
    if not eval_res.get("ok"):
        return None
    live_url = _extract_evaluated_url(str(eval_res.get("message") or ""))
    if not live_url:
        return None
    _, url_err = await asyncio.to_thread(_validate_browser_url, live_url)
    if url_err:
        await _evict_unsafe_browser_tab(session)
        return f"Blocked unsafe browser destination ({live_url}): {url_err}"
    return None


async def _call_mcp_tool(
    session: Any,
    tool_name: str,
    args: Optional[Dict[str, Any]] = None,
    *,
    url_validated: bool = False,
    initial_dns_resolved: bool | None = None,
) -> Dict[str, Any]:
    call_args = dict(args or {})
    if tool_name == "browser_navigate":
        raw_url = str(call_args.get("url") or "")
        if url_validated:
            validated_url = raw_url
        else:
            validated_url, url_err, initial_dns_resolved = await asyncio.to_thread(
                _validate_browser_url_with_dns_state, raw_url
            )
            if url_err:
                return {"ok": False, "error": url_err}
            call_args["url"] = validated_url
        preflight_err = await asyncio.to_thread(
            _preflight_browser_redirect_chain,
            validated_url,
            initial_dns_resolved=initial_dns_resolved,
        )
        if preflight_err:
            return {"ok": False, "error": preflight_err}

    # Before writing any file to disk (screenshot or snapshot with filename), verify
    # the live page URL has not drifted to a private/internal origin via delayed redirect.
    needs_pre_check = tool_name == "browser_take_screenshot" or (
        tool_name == "browser_snapshot" and bool(call_args.get("filename"))
    )
    if needs_pre_check:
        live_err = await _check_live_page_url(session)
        if live_err:
            return {"ok": False, "error": live_err}

    payload = await _call_mcp_tool_raw(session, tool_name, call_args)
    if not payload.get("ok") or tool_name not in _PAGE_INTERACTION_TOOLS:
        return payload

    message_text = str(payload.get("message") or "")
    reported_urls = _extract_mcp_page_urls(message_text)
    for reported_url in reported_urls:
        _, reported_err = await asyncio.to_thread(_validate_browser_url, reported_url)
        if reported_err:
            await _evict_unsafe_browser_tab(session)
            return {
                "ok": False,
                "error": (
                    f"Blocked unsafe browser destination ({reported_url}): {reported_err}"
                ),
            }

    # Always verify the live tab URL after the call so mid-flight JS redirects or
    # spoofed `Page URL:` lines inside page content cannot leak private origins.
    live_err = await _check_live_page_url(session)
    if live_err:
        return {"ok": False, "error": live_err}

    if message_text:
        payload["message"] = _frame_browser_snapshot(message_text)
        payload["untrusted_content"] = True

    return payload


def _playwright_config_fingerprint(mcp_servers: Dict[str, Any]) -> Optional[str]:
    """Compute a hashed fingerprint for the configured Playwright MCP server."""
    for name, cfg in mcp_servers.items():
        if "playwright" not in str(name).lower():
            continue
        raw = cfg.to_dict() if hasattr(cfg, "to_dict") else cfg
        try:
            serialized = json.dumps(raw, sort_keys=True, default=str)
        except Exception:
            serialized = repr(raw)
        return hashlib.sha256(f"{name}:{serialized}".encode("utf-8")).hexdigest()
    return None


def _has_active_session_for_loop(
    loop: asyncio.AbstractEventLoop,
    *,
    config_fingerprint: Optional[str] = None,
) -> bool:
    if _mcp_browser_session is None:
        return False
    if (
        config_fingerprint is not None
        and _mcp_browser_config_fingerprint is not None
        and config_fingerprint != _mcp_browser_config_fingerprint
    ):
        return False
    if _mcp_browser_loop is None:
        return True
    return _mcp_browser_loop is loop and not _mcp_browser_loop.is_closed()


async def _ensure_mcp_browser_session(mcp_servers: Dict[str, Any]) -> Optional[Any]:
    """Ensure MCP browser session is connected for the current event loop."""
    global \
        _mcp_browser_session, \
        _mcp_browser_stack, \
        _mcp_browser_loop, \
        _mcp_browser_config_fingerprint

    current_loop = asyncio.get_running_loop()
    requested_fp = _playwright_config_fingerprint(mcp_servers)
    if _has_active_session_for_loop(current_loop, config_fingerprint=requested_fp):
        return _mcp_browser_session

    async with _get_mcp_browser_lock():
        if _has_active_session_for_loop(current_loop, config_fingerprint=requested_fp):
            return _mcp_browser_session
        if _mcp_browser_session is not None:
            # Close previous session if still bound to this loop, or drop stale handle.
            prev_stack = _mcp_browser_stack
            prev_loop = _mcp_browser_loop
            _mcp_browser_session = None
            _mcp_browser_stack = None
            _mcp_browser_loop = None
            _mcp_browser_config_fingerprint = None
            if prev_stack is not None and (
                prev_loop is None or prev_loop is current_loop
            ):
                try:
                    await prev_stack.aclose()
                except _mcp_browser_cleanup_errors():
                    logger.debug(
                        "Failed closing previous MCP browser stack before reconnect",
                        exc_info=True,
                    )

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
                server_env = ensure_node_env(sanitize=True)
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
                    safe_server_url = await asyncio.to_thread(
                        validate_http_url,
                        str(c.url or "").strip(),
                        allowed_schemes=("http", "https"),
                        allow_private=False,
                        allow_loopback=True,
                        resolve_dns=True,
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
            _mcp_browser_loop = current_loop
            _mcp_browser_config_fingerprint = requested_fp
            logger.info("MCP browser session connected")
            return _mcp_browser_session

        except ImportError:
            logger.warning("mcp package not installed")
            if stack is not None:
                try:
                    await stack.aclose()
                except _mcp_browser_cleanup_errors():
                    logger.debug(
                        "Failed closing MCP browser AsyncExitStack after ImportError",
                        exc_info=True,
                    )
            return None
        except Exception as e:
            logger.error("Failed to connect to MCP browser: %s", e)
            if stack is not None:
                try:
                    await stack.aclose()
                except _mcp_browser_cleanup_errors():
                    logger.debug(
                        "Failed closing MCP browser AsyncExitStack after connect failure",
                        exc_info=True,
                    )
            return None


async def _close_mcp_browser_session() -> None:
    """Close the MCP browser session safely."""
    global \
        _mcp_browser_session, \
        _mcp_browser_stack, \
        _mcp_browser_loop, \
        _mcp_browser_config_fingerprint

    current_loop = asyncio.get_running_loop()
    async with _get_mcp_browser_lock():
        stack = _mcp_browser_stack
        session_loop = _mcp_browser_loop
        _mcp_browser_session = None
        _mcp_browser_stack = None
        _mcp_browser_loop = None
        _mcp_browser_config_fingerprint = None
        if stack is not None and (session_loop is None or session_loop is current_loop):
            try:
                await stack.aclose()
            except _mcp_browser_cleanup_errors():
                logger.debug(
                    "Failed closing MCP browser session stack",
                    exc_info=True,
                )


class _McpBrowserBaseTool(FunctionTool):
    """Shared base and validated action executors for Playwright MCP browser tools."""

    def __init__(self, mcp_servers: Optional[Dict[str, Any]] = None):
        self._mcp_servers = mcp_servers or {}

    @staticmethod
    def _error_payload(message: str) -> Dict[str, Any]:
        return {"ok": False, "error": str(message)}

    @staticmethod
    def _error_json(message: str) -> str:
        return json.dumps({"ok": False, "error": str(message)})

    async def _require_session_payload(
        self,
    ) -> tuple[Optional[Any], Optional[Dict[str, Any]]]:
        session = await _ensure_mcp_browser_session(self._mcp_servers)
        if session is None:
            return None, self._error_payload("MCP browser session not available")
        return session, None

    async def _require_session(self) -> tuple[Optional[Any], Optional[str]]:
        session, err = await self._require_session_payload()
        if err is not None:
            return None, json.dumps(err)
        return session, None

    async def _exec_navigate(self, raw_url: Any) -> Dict[str, Any]:
        url, url_error, dns_resolved = await asyncio.to_thread(
            _validate_browser_url_with_dns_state, raw_url
        )
        if url_error:
            return self._error_payload(url_error)
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        payload = await _call_mcp_tool(
            session,
            "browser_navigate",
            {"url": url},
            url_validated=True,
            initial_dns_resolved=dns_resolved,
        )
        if payload.get("ok"):
            payload["url"] = url
        return payload

    async def _exec_click(self, raw_ref: Any, raw_element: Any = "") -> Dict[str, Any]:
        ref = str(raw_ref or "").strip()
        if not ref:
            return self._error_payload("ref is required")
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        return await _call_mcp_tool(
            session,
            "browser_click",
            {"ref": ref, "element": str(raw_element or "")},
        )

    async def _exec_type(
        self,
        raw_ref: Any,
        raw_text: Any,
        *,
        submit: bool = False,
        slowly: bool = False,
    ) -> Dict[str, Any]:
        ref = str(raw_ref or "").strip()
        text = str(raw_text or "")
        if not ref or not text:
            return self._error_payload("ref and text are required")
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        return await _call_mcp_tool(
            session,
            "browser_type",
            {
                "ref": ref,
                "text": text,
                "submit": bool(submit),
                "slowly": bool(slowly),
            },
        )

    async def _exec_press_key(self, raw_key: Any) -> Dict[str, Any]:
        key = str(raw_key or "").strip() or "PageDown"
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        return await _call_mcp_tool(session, "browser_press_key", {"key": key})

    async def _exec_snapshot(self, raw_filename: Any = "") -> Dict[str, Any]:
        filename, filename_error = _validate_browser_output_filename(raw_filename)
        if filename_error:
            return self._error_payload(filename_error)
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        args: Dict[str, Any] = {}
        if filename:
            args["filename"] = filename
        return await _call_mcp_tool(session, "browser_snapshot", args)

    async def _exec_screenshot(
        self,
        *,
        raw_type: Any = "png",
        raw_filename: Any = "",
        full_page: bool = False,
    ) -> Dict[str, Any]:
        screenshot_type = str(raw_type or "png").strip().lower()
        if screenshot_type not in {"png", "jpeg"}:
            screenshot_type = "png"
        filename, filename_error = _validate_browser_output_filename(raw_filename)
        if filename_error:
            return self._error_payload(filename_error)
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        args: Dict[str, Any] = {
            "type": screenshot_type,
            "fullPage": bool(full_page),
        }
        if filename:
            args["filename"] = filename
        return await _call_mcp_tool(session, "browser_take_screenshot", args)

    async def _exec_wait(
        self,
        *,
        raw_text: Any = "",
        raw_text_gone: Any = "",
        raw_time: Any = None,
        include_zero_time: bool = False,
    ) -> Dict[str, Any]:
        session, session_err = await self._require_session_payload()
        if session_err is not None:
            return session_err
        args: Dict[str, Any] = {}
        text = str(raw_text or "")
        text_gone = str(raw_text_gone or "")
        if text:
            args["text"] = text
        if text_gone:
            args["textGone"] = text_gone
        if raw_time is not None:
            bounded = _bound_wait_seconds(raw_time)
            if bounded or include_zero_time:
                args["time"] = bounded
        return await _call_mcp_tool(session, "browser_wait_for", args)


class McpBrowserNavigateTool(_McpBrowserBaseTool):
    """Navigate to a URL using Playwright MCP."""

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
        return json.dumps(await self._exec_navigate(kwargs.get("url", "")))


class McpBrowserClickTool(_McpBrowserBaseTool):
    """Click an element using Playwright MCP."""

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
        return json.dumps(
            await self._exec_click(kwargs.get("ref", ""), kwargs.get("element", ""))
        )


class McpBrowserTypeTool(_McpBrowserBaseTool):
    """Type text into an element using Playwright MCP."""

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
        return json.dumps(
            await self._exec_type(
                kwargs.get("ref", ""),
                kwargs.get("text", ""),
                submit=bool(kwargs.get("submit", False)),
                slowly=bool(kwargs.get("slowly", False)),
            )
        )


class McpBrowserSnapshotTool(_McpBrowserBaseTool):
    """Get a snapshot of the current page using Playwright MCP."""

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
        payload = await self._exec_snapshot(kwargs.get("filename", ""))
        if not payload.get("ok"):
            return json.dumps(payload)
        return str(payload.get("message") or "(no content)")


class McpBrowserScreenshotTool(_McpBrowserBaseTool):
    """Take a screenshot using Playwright MCP."""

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
        return json.dumps(
            await self._exec_screenshot(
                raw_type=kwargs.get("type", "png"),
                raw_filename=kwargs.get("filename", ""),
                full_page=bool(kwargs.get("fullPage", False)),
            )
        )


class McpBrowserScrollTool(_McpBrowserBaseTool):
    """Scroll the page using Playwright MCP."""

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
        raw_delta_y = kwargs.get("delta_y", 800)
        try:
            delta_y = int(raw_delta_y)
        except (TypeError, ValueError):
            delta_y = 800
        if delta_y == 0:
            return json.dumps(
                {"ok": True, "delta_y": 0, "message": "No scroll performed"}
            )
        key = "PageUp" if delta_y < 0 else "PageDown"
        return json.dumps(await self._exec_press_key(key))


class McpBrowserCloseTool(_McpBrowserBaseTool):
    """Close the browser using Playwright MCP."""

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
        del kwargs
        await _close_mcp_browser_session()
        return json.dumps({"ok": True, "message": "Browser closed"})


class McpBrowserWaitTool(_McpBrowserBaseTool):
    """Wait for text or time using Playwright MCP."""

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
                "time": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": _MAX_BROWSER_WAIT_SECONDS,
                    "description": "Time to wait in seconds",
                },
            },
            "required": [],
        }

    async def execute(self, **kwargs: Any) -> str:
        payload = await self._exec_wait(
            raw_text=kwargs.get("text", ""),
            raw_text_gone=kwargs.get("textGone", ""),
            raw_time=kwargs.get("time", 0),
            include_zero_time=False,
        )
        if not payload.get("ok"):
            return json.dumps(payload)
        return str(payload.get("message") or "(no content)")


class McpBrowserTool(_McpBrowserBaseTool):
    """Unified browser control tool with high-leverage actions."""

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
                "time": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": _MAX_BROWSER_WAIT_SECONDS,
                },
            },
            "required": ["action"],
        }

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action") or "").strip().lower()
        if action == "status":
            connected = _has_active_session_for_loop(asyncio.get_running_loop())
            return json.dumps(
                {
                    "ok": True,
                    "connected": connected,
                    "message": (
                        "MCP browser session connected"
                        if connected
                        else "MCP browser session not connected"
                    ),
                }
            )
        if action == "stop":
            await _close_mcp_browser_session()
            return json.dumps(
                {"ok": True, "connected": False, "message": "Browser closed"}
            )
        if action == "start":
            _, session_err = await self._require_session()
            if session_err is not None:
                return session_err
            return json.dumps(
                {"ok": True, "connected": True, "message": "Browser ready"}
            )
        if action == "navigate":
            return json.dumps(await self._exec_navigate(kwargs.get("url", "")))
        if action == "snapshot":
            return json.dumps(await self._exec_snapshot(kwargs.get("filename", "")))
        if action == "screenshot":
            return json.dumps(
                await self._exec_screenshot(
                    raw_type=kwargs.get("type", "png"),
                    raw_filename=kwargs.get("filename", ""),
                    full_page=bool(kwargs.get("fullPage", False)),
                )
            )
        if action == "act":
            operation = str(kwargs.get("operation") or "").strip().lower()
            if operation == "click":
                return json.dumps(
                    await self._exec_click(
                        kwargs.get("ref", ""), kwargs.get("element", "")
                    )
                )
            if operation == "type":
                return json.dumps(
                    await self._exec_type(
                        kwargs.get("ref", ""),
                        kwargs.get("text", ""),
                        submit=bool(kwargs.get("submit", False)),
                        slowly=bool(kwargs.get("slowly", False)),
                    )
                )
            if operation == "press_key":
                return json.dumps(await self._exec_press_key(kwargs.get("key", "")))
            return self._error_json("Unsupported act operation")
        if action == "wait":
            return json.dumps(
                await self._exec_wait(
                    raw_text=kwargs.get("text", ""),
                    raw_text_gone=kwargs.get("textGone", ""),
                    raw_time=kwargs.get("time"),
                    include_zero_time=True,
                )
            )
        return self._error_json("Unsupported action")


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


__all__ = [
    "McpBrowserClickTool",
    "McpBrowserCloseTool",
    "McpBrowserNavigateTool",
    "McpBrowserScreenshotTool",
    "McpBrowserScrollTool",
    "McpBrowserSnapshotTool",
    "McpBrowserTool",
    "McpBrowserTypeTool",
    "McpBrowserWaitTool",
    "register_mcp_browser_tools",
]
