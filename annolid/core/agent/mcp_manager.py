"""MCP connection lifecycle and tool registration manager for AgentLoop."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Callable, Dict, Mapping, Optional

from annolid.utils.logger import logger


class MCPConnectionManager:
    """Owns MCP connection ref-counting, BaseException-safe cleanup, and tool lifecycle."""

    def __init__(
        self,
        *,
        mcp_servers: Optional[Dict[str, Any]],
        tools: Any,
        get_permission_context: Optional[Callable[[], Optional[Any]]] = None,
        on_tools_changed: Optional[Callable[[], None]] = None,
        logger_obj: Optional[Any] = None,
    ) -> None:
        self.mcp_servers: Dict[str, Any] = mcp_servers or {}
        self._tools = tools
        self._get_permission_context = get_permission_context
        self._on_tools_changed = on_tools_changed
        self._logger = logger_obj or logger
        self.stack: Optional[AsyncExitStack] = None
        self.connected: bool = False
        self.connecting: bool = False
        self.ref_count: int = 0
        self.registered_tool_names: set[str] = set()
        self.lock = asyncio.Lock()
        self.exclusive_run_lock = asyncio.Lock()

    def _notify_tools_changed(self) -> None:
        if callable(self._on_tools_changed):
            self._on_tools_changed()

    def _permission_context(self) -> Optional[Any]:
        if callable(self._get_permission_context):
            return self._get_permission_context()
        return None

    def _active_mcp_servers(self) -> Dict[str, Any]:
        active: Dict[str, Any] = {}
        for name, raw_cfg in self.mcp_servers.items():
            if isinstance(raw_cfg, Mapping):
                enabled = bool(raw_cfg.get("enabled", True))
            else:
                enabled = bool(getattr(raw_cfg, "enabled", True))
            if enabled:
                active[name] = raw_cfg
        return active

    def can_share_session(self) -> bool:
        active = self._active_mcp_servers()
        if not active:
            return False
        for raw_cfg in active.values():
            command = str(getattr(raw_cfg, "command", "") or "").strip()
            url = str(getattr(raw_cfg, "url", "") or "").strip()
            if not command and isinstance(raw_cfg, Mapping):
                command = str(raw_cfg.get("command", "") or "").strip()
                url = str(raw_cfg.get("url", "") or "").strip()
            if command:
                return False
            if not url:
                return False
        return True

    def requires_exclusive_run(self) -> bool:
        return bool(self._active_mcp_servers()) and not self.can_share_session()

    @asynccontextmanager
    async def run_guard(self):
        if not self.requires_exclusive_run():
            yield
            return
        async with self.exclusive_run_lock:
            yield

    def unregister_tools(self) -> None:
        if not self.registered_tool_names:
            return
        for name in list(self.registered_tool_names):
            self._tools.unregister(name)
        self.registered_tool_names.clear()
        self._notify_tools_changed()

    def finalize_registration(self, before_names: set[str]) -> None:
        added = set(self._tools.tool_names) - before_names
        perm_ctx = self._permission_context()
        if perm_ctx is not None:
            for name in list(added):
                if perm_ctx.blocks(name):
                    self._tools.unregister(name)
                    added.discard(name)
        self.registered_tool_names.update(added)
        if added:
            self._notify_tools_changed()

    async def _cleanup_failed_connect(
        self,
        *,
        stack: AsyncExitStack,
        before_names: set[str],
        shared: bool,
    ) -> None:
        self.unregister_tools()
        for name in set(self._tools.tool_names) - before_names:
            self._tools.unregister(name)
        self._notify_tools_changed()
        self.stack = None
        self.connected = False
        self.connecting = False
        if shared:
            self.ref_count = max(0, self.ref_count - 1)
        else:
            self.ref_count = 0
        try:
            await stack.aclose()
        except Exception as close_exc:
            label = "Shared MCP" if shared else "MCP"
            self._logger.debug(
                "%s cleanup after connection failure failed: %s",
                label,
                close_exc,
            )

    async def connect(self) -> None:
        """Acquire a shared or exclusive MCP connection for the current run."""
        active_servers = self._active_mcp_servers()
        if not active_servers:
            return
        from .tools.mcp import connect_mcp_servers

        if not self.can_share_session():
            self.unregister_tools()
            before_names = set(self._tools.tool_names)
            stack = AsyncExitStack()
            self.stack = stack
            self.connecting = True
            try:
                await stack.__aenter__()
                await connect_mcp_servers(active_servers, self._tools, stack)
            except BaseException:
                await self._cleanup_failed_connect(
                    stack=stack,
                    before_names=before_names,
                    shared=False,
                )
                raise
            finally:
                self.connecting = False
            self.finalize_registration(before_names)
            self.connected = True
            self.ref_count = 1
            return

        async with self.lock:
            self.ref_count += 1
            if self.connected:
                return
            self.unregister_tools()
            before_names = set(self._tools.tool_names)
            self.connecting = True
            stack = AsyncExitStack()
            self.stack = stack
            try:
                await stack.__aenter__()
                await connect_mcp_servers(active_servers, self._tools, stack)
            except BaseException:
                await self._cleanup_failed_connect(
                    stack=stack,
                    before_names=before_names,
                    shared=True,
                )
                raise
            finally:
                self.connecting = False
            self.finalize_registration(before_names)
            self.connected = True

    async def disconnect(self) -> None:
        """Release an MCP run reference and close/unregister tools when no runs remain."""
        if not self.can_share_session():
            stack = self.stack
            self.stack = None
            self.connected = False
            self.connecting = False
            self.ref_count = 0
            self.unregister_tools()
            if stack is None:
                return
            try:
                await stack.aclose()
            except Exception as exc:
                self._logger.debug("MCP disconnect cleanup failed: %s", exc)
            return

        async with self.lock:
            if self.ref_count > 0:
                self.ref_count -= 1
            if self.ref_count > 0:
                return
            stack = self.stack
            self.stack = None
            self.connected = False
            self.connecting = False
            self.unregister_tools()
        if stack is None:
            return
        try:
            await stack.aclose()
        except Exception as exc:
            self._logger.debug("Shared MCP disconnect cleanup failed: %s", exc)

    async def close(self) -> None:
        """Force-close any active MCP connection stack and unregister MCP tools."""
        async with self.lock:
            self.unregister_tools()
            self.ref_count = 0
            stack = self.stack
            self.stack = None
            self.connected = False
            self.connecting = False
        if stack is not None:
            try:
                await stack.aclose()
            except Exception as exc:
                self._logger.debug("Agent loop MCP close failed: %s", exc)


__all__ = ["MCPConnectionManager"]
