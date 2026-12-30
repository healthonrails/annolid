"""MCP client: connects to MCP servers and wraps their tools as native annolid tools."""

import asyncio
import fnmatch
import hashlib
import json
import re
from contextlib import AsyncExitStack
from typing import Any, Dict, Mapping, Optional, Sequence
from urllib.parse import urlsplit

from annolid.utils.logger import logger
from annolid.utils.safe_http import validate_http_url

from .function_base import FunctionTool
from .function_registry import FunctionToolRegistry
from .resolve import ensure_node_env, resolve_command

_DEFAULT_MCP_CONNECT_TIMEOUT_S = 30.0
_DEFAULT_MCP_CALL_TIMEOUT_S = 60.0
_MCP_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_MCP_MAX_TEXT_CHARS = 50000
_MCP_HEAD_TEXT_CHARS = 35000
_MCP_TAIL_TEXT_CHARS = 15000


def _extract_mcp_annotations(tool_def: Any) -> tuple[Optional[bool], Optional[bool]]:
    """Return ``(read_only_hint, destructive_hint)`` from MCP tool annotations."""
    annotations = getattr(tool_def, "annotations", None)
    if annotations is None:
        return None, None

    def _read_hint(camel: str, snake: str) -> Optional[bool]:
        raw: Any = None
        if isinstance(annotations, Mapping):
            if camel in annotations:
                raw = annotations.get(camel)
            elif snake in annotations:
                raw = annotations.get(snake)
        else:
            raw = getattr(annotations, camel, None)
            if raw is None:
                raw = getattr(annotations, snake, None)
        if isinstance(raw, bool):
            return raw
        return None

    return (
        _read_hint("readOnlyHint", "read_only_hint"),
        _read_hint("destructiveHint", "destructive_hint"),
    )


def _matches_mcp_tool_patterns(
    patterns: Sequence[str], raw_name: str, wrapped_name: str
) -> bool:
    candidates = [
        str(raw_name or "").strip().lower(),
        str(wrapped_name or "").strip().lower(),
    ]
    for pattern in patterns:
        pat = str(pattern or "").strip().lower()
        if not pat:
            continue
        if any(fnmatch.fnmatchcase(cand, pat) for cand in candidates if cand):
            return True
    return False


def _validate_mcp_server_url(url: str, *, resolve_dns: bool = False) -> str:
    value = str(url or "").strip()
    if not value:
        return "empty URL"
    parsed = urlsplit(value)
    scheme = str(parsed.scheme or "").strip().lower()
    if scheme not in _MCP_ALLOWED_URL_SCHEMES:
        return f"unsupported URL scheme {scheme or '(none)'!r}"
    if not str(parsed.netloc or "").strip():
        return "URL must include a hostname"
    try:
        validate_http_url(
            value,
            allowed_schemes=tuple(_MCP_ALLOWED_URL_SCHEMES),
            allow_private=False,
            allow_loopback=True,
            resolve_dns=resolve_dns,
        )
    except ValueError as exc:
        return str(exc)
    return ""


def _format_mcp_content_block(block: Any, types_module: Any) -> str:
    text_type = getattr(types_module, "TextContent", None)
    if text_type is not None and isinstance(block, text_type):
        return str(getattr(block, "text", "") or "")
    image_type = getattr(types_module, "ImageContent", None)
    block_type = str(getattr(block, "type", "") or "").strip().lower()
    if (
        image_type is not None and isinstance(block, image_type)
    ) or block_type == "image":
        mime = str(getattr(block, "mimeType", "unknown") or "unknown")
        data_len = len(str(getattr(block, "data", "") or ""))
        return f"[Image content: mimeType={mime}, base64_chars={data_len}]"
    resource_type = getattr(types_module, "EmbeddedResource", None)
    if (
        resource_type is not None and isinstance(block, resource_type)
    ) or block_type == "resource":
        resource = getattr(block, "resource", None)
        uri = str(getattr(resource, "uri", "") or "")
        text = getattr(resource, "text", None)
        if isinstance(text, str) and text.strip():
            return f"[Resource {uri}]\n{text}" if uri else text
        blob = getattr(resource, "blob", None)
        if blob:
            return (
                f"[Binary resource {uri or '(unnamed)'}: base64_chars={len(str(blob))}]"
            )
        return f"[Resource {uri or '(empty)'}]"
    rendered = str(block)
    if len(rendered) > 2000:
        return rendered[:2000] + "... [truncated non-text MCP block]"
    return rendered


class MCPToolWrapper(FunctionTool):
    """Wraps a single MCP server tool as an annolid FunctionTool."""

    def __init__(
        self,
        session,
        server_name: str,
        tool_def,
        *,
        call_timeout_seconds: float = _DEFAULT_MCP_CALL_TIMEOUT_S,
        read_only: Optional[bool] = None,
        destructive: Optional[bool] = None,
    ):
        self._session = session
        self._original_name = tool_def.name
        self._name = _build_wrapper_tool_name(server_name, tool_def.name)
        self._description = tool_def.description or tool_def.name
        self._call_timeout_s = max(
            0.05, float(call_timeout_seconds or _DEFAULT_MCP_CALL_TIMEOUT_S)
        )
        read_only_hint, destructive_hint = _extract_mcp_annotations(tool_def)
        self._destructive = (
            bool(destructive)
            if destructive is not None
            else bool(destructive_hint is True)
        )
        self._read_only = (
            bool(read_only)
            if read_only is not None
            else bool(read_only_hint is True and not self._destructive)
        )
        raw_schema = tool_def.inputSchema
        if isinstance(raw_schema, dict):
            self._parameters = dict(raw_schema)
            self._parameters.setdefault("type", "object")
            self._parameters.setdefault("properties", {})
        else:
            self._parameters = {"type": "object", "properties": {}}

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    @property
    def read_only(self) -> bool:
        return self._read_only

    @property
    def destructive(self) -> bool:
        return self._destructive

    async def execute(self, **kwargs: Any) -> str:
        from mcp import types

        try:
            result = await asyncio.wait_for(
                self._session.call_tool(self._original_name, arguments=kwargs),
                timeout=self._call_timeout_s,
            )
        except asyncio.TimeoutError:
            timeout_label = (
                f"{int(self._call_timeout_s)}s"
                if self._call_timeout_s >= 1.0
                else f"{self._call_timeout_s:.2f}s"
            )
            return (
                f"Error: MCP tool '{self._original_name}' timed out after "
                f"{timeout_label}."
            )
        is_error = bool(getattr(result, "isError", False))
        parts = []
        for block in getattr(result, "content", []) or []:
            formatted = _format_mcp_content_block(block, types)
            if formatted:
                parts.append(formatted)

        def _with_error_prefix(payload_text: str) -> str:
            if not is_error:
                return payload_text
            if payload_text.lower().startswith("error:"):
                return payload_text
            return f"Error: {payload_text}"

        if parts:
            text_payload = "\n".join(parts).strip()
            # If the payload looks like massive HTML, strip scripts/styles/tags to save tokens
            if len(text_payload) > 20000 and (
                "<html" in text_payload.lower() or "<body" in text_payload.lower()
            ):
                from .common import _normalize, _strip_tags

                text_payload = _normalize(_strip_tags(text_payload))

            # Cap extremely long outputs while preserving head + tail diagnostics
            if len(text_payload) > _MCP_MAX_TEXT_CHARS:
                omitted = len(text_payload) - (
                    _MCP_HEAD_TEXT_CHARS + _MCP_TAIL_TEXT_CHARS
                )
                text_payload = (
                    text_payload[:_MCP_HEAD_TEXT_CHARS]
                    + f"\n\n[WARNING: MCP tool response was truncated ({omitted} middle characters omitted because it exceeded 50,000 characters). "
                    "Please refine your query to return more specific data (e.g., using document.body.innerText "
                    "rather than full HTML elements) to avoid context limit errors.]\n\n"
                    + text_payload[-_MCP_TAIL_TEXT_CHARS:]
                )
            return _with_error_prefix(text_payload)

        def _truncate_json(data: Any, max_len: int = 50) -> Any:
            if isinstance(data, list):
                if len(data) > max_len:
                    return [_truncate_json(x, max_len) for x in data[:max_len]] + [
                        f"... ({len(data) - max_len} more items truncated)"
                    ]
                return [_truncate_json(x, max_len) for x in data]
            elif isinstance(data, dict):
                return {k: _truncate_json(v, max_len) for k, v in data.items()}
            return data

        structured = getattr(result, "structuredContent", None)
        if hasattr(result, "content") and not parts and not structured:
            # Some MCP servers pass JSON evaluation data in a non-text block, try grabbing raw dictionary from content if possible
            try:
                for block in getattr(result, "content", []) or []:
                    if hasattr(block, "model_dump"):
                        structured = block.model_dump()
                        break
            except (AttributeError, TypeError, ValueError, RuntimeError):
                logger.debug(
                    "Failed extracting structured content from MCP block via model_dump",
                    exc_info=True,
                )

        if structured is not None:
            try:
                struct_data = _truncate_json(structured, max_len=50)
                struct_text = json.dumps(struct_data, ensure_ascii=False, indent=2)
                if len(struct_text) > 40000:
                    struct_data = _truncate_json(structured, max_len=15)
                    struct_text = json.dumps(struct_data, ensure_ascii=False, indent=2)
                return _with_error_prefix(struct_text)
            except Exception:
                return _with_error_prefix(str(structured))

        if is_error:
            return "Error: MCP tool call returned an error with no text payload."
        return "(no output)"


def _sanitize_tool_name_part(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "tool"


def _build_wrapper_tool_name(server_name: str, tool_name: str) -> str:
    base = f"mcp_{_sanitize_tool_name_part(server_name)}_{_sanitize_tool_name_part(tool_name)}"
    if len(base) <= 64:
        return base
    digest = hashlib.sha1(base.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return f"{base[:55]}_{digest}"[:64]


async def connect_mcp_servers(
    mcp_servers: Dict[str, Any],
    registry: FunctionToolRegistry,
    stack: AsyncExitStack,
    *,
    connect_timeout_seconds: float = _DEFAULT_MCP_CONNECT_TIMEOUT_S,
) -> None:
    """Connect to configured MCP servers and register their tools."""
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError:
        logger.warning("mcp package not installed, skipping MCP servers")
        return

    timeout_s = max(
        1.0, float(connect_timeout_seconds or _DEFAULT_MCP_CONNECT_TIMEOUT_S)
    )

    for name, cfg in mcp_servers.items():
        try:
            # cfg can be MCPServerConfig object or a dict from config
            if hasattr(cfg, "to_dict"):
                c = cfg
            else:
                # Handle raw dict if passed
                from annolid.core.agent.config.schema import MCPServerConfig

                c = MCPServerConfig.from_dict(cfg)

            if not bool(getattr(c, "enabled", True)):
                logger.debug("MCP server '%s': disabled in config, skipping", name)
                continue

            server_connect_timeout = float(
                getattr(c, "connect_timeout_seconds", 0.0) or 0.0
            )
            effective_connect_timeout = (
                max(1.0, server_connect_timeout)
                if server_connect_timeout > 0
                else timeout_s
            )
            server_call_timeout = float(getattr(c, "call_timeout_seconds", 0.0) or 0.0)
            effective_call_timeout = (
                max(0.05, server_call_timeout)
                if server_call_timeout > 0
                else _DEFAULT_MCP_CALL_TIMEOUT_S
            )

            if c.command:
                resolved_cmd = resolve_command(c.command)
                if resolved_cmd is None:
                    logger.warning(
                        "MCP server '%s': command '%s' not found on PATH, skipping",
                        name,
                        c.command,
                    )
                    continue

                # Combine explicit server env with sanitized node env
                server_env = ensure_node_env(sanitize=True)
                if c.env:
                    server_env.update(c.env)

                params = StdioServerParameters(
                    command=resolved_cmd, args=c.args, env=server_env
                )
                read, write = await asyncio.wait_for(
                    stack.enter_async_context(stdio_client(params)),
                    timeout=effective_connect_timeout,
                )
            elif c.url:
                url_error = await asyncio.to_thread(
                    _validate_mcp_server_url, c.url, resolve_dns=True
                )
                if url_error:
                    logger.warning(
                        "MCP server '%s': invalid URL (%s), skipping",
                        name,
                        url_error,
                    )
                    continue
                from mcp.client.streamable_http import streamable_http_client

                read, write, _ = await asyncio.wait_for(
                    stack.enter_async_context(streamable_http_client(c.url)),
                    timeout=effective_connect_timeout,
                )
            else:
                logger.warning(
                    "MCP server '%s': no command or url configured, skipping", name
                )
                continue

            session = await asyncio.wait_for(
                stack.enter_async_context(ClientSession(read, write)),
                timeout=effective_connect_timeout,
            )
            await asyncio.wait_for(
                session.initialize(), timeout=effective_connect_timeout
            )

            tools = await asyncio.wait_for(
                session.list_tools(), timeout=effective_connect_timeout
            )
            allow_patterns = list(getattr(c, "allow_tools", []) or [])
            deny_patterns = list(getattr(c, "deny_tools", []) or [])
            max_tools = int(getattr(c, "max_tools", 0) or 0)
            server_read_only = bool(getattr(c, "read_only", False))

            registered_count = 0
            skipped_count = 0
            for tool_def in tools.tools:
                wrapped_name = _build_wrapper_tool_name(name, tool_def.name)
                if allow_patterns and not _matches_mcp_tool_patterns(
                    allow_patterns, tool_def.name, wrapped_name
                ):
                    skipped_count += 1
                    continue
                if deny_patterns and _matches_mcp_tool_patterns(
                    deny_patterns, tool_def.name, wrapped_name
                ):
                    skipped_count += 1
                    continue
                read_only_hint, destructive_hint = _extract_mcp_annotations(tool_def)
                if server_read_only and (
                    destructive_hint is True
                    or read_only_hint is False
                    or (read_only_hint is not True and not allow_patterns)
                ):
                    skipped_count += 1
                    logger.debug(
                        "MCP: skipped non-read-only or unannotated tool '%s' from read-only server '%s'",
                        tool_def.name,
                        name,
                    )
                    continue
                if max_tools > 0 and registered_count >= max_tools:
                    skipped_count += 1
                    continue
                wrapper = MCPToolWrapper(
                    session,
                    name,
                    tool_def,
                    call_timeout_seconds=effective_call_timeout,
                    read_only=True if server_read_only else None,
                    destructive=False if server_read_only else None,
                )
                registry.register(wrapper)
                registered_count += 1
                logger.debug(
                    "MCP: registered tool '%s' from server '%s'", wrapper.name, name
                )

            if skipped_count:
                logger.info(
                    "MCP server '%s': connected, %d tools registered (%d filtered/capped)",
                    name,
                    registered_count,
                    skipped_count,
                )
            else:
                logger.info(
                    "MCP server '%s': connected, %d tools registered",
                    name,
                    registered_count,
                )
        except Exception as e:
            logger.error("MCP server '%s': failed to connect: %s", name, e)
