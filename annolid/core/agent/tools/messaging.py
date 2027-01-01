from __future__ import annotations

import asyncio
import json
from typing import Any, Awaitable, Callable

from annolid.core.agent.security_redaction import redact_with_vault_secrets
from annolid.services.behavior_agent import (
    list_behavior_subagent_profiles,
    resolve_behavior_subagent_profile,
)

from .common import get_turn_tool_context
from .function_base import FunctionTool


class MessageTool(FunctionTool):
    def __init__(
        self,
        send_callback: Callable[[str, str, str], Awaitable[None] | None] | None = None,
        default_channel: str = "",
        default_chat_id: str = "",
    ):
        self._send_callback = send_callback
        self._default_channel = default_channel
        self._default_chat_id = default_chat_id

    def set_context(self, channel: str, chat_id: str) -> None:
        self._default_channel = channel
        self._default_chat_id = chat_id

    def _resolve_context(self) -> tuple[str, str]:
        turn_ctx = get_turn_tool_context()
        if turn_ctx is not None:
            return turn_ctx
        return self._default_channel, self._default_chat_id

    @property
    def name(self) -> str:
        return "message"

    @property
    def description(self) -> str:
        return "Send a message to the user."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "channel": {"type": "string"},
                "chat_id": {"type": "string"},
            },
            "required": ["content"],
        }

    async def execute(
        self,
        content: str,
        channel: str | None = None,
        chat_id: str | None = None,
        **kwargs: Any,
    ) -> str:
        del kwargs
        if self._send_callback is None:
            return "Error: Message sending not configured"
        ctx_channel, ctx_chat_id = self._resolve_context()
        resolved_channel = channel or ctx_channel
        resolved_chat_id = chat_id or ctx_chat_id
        if not resolved_channel or not resolved_chat_id:
            return "Error: No target channel/chat specified"
        ret = self._send_callback(resolved_channel, resolved_chat_id, content)
        if asyncio.iscoroutine(ret):
            await ret
        return f"Message sent to {resolved_channel}:{resolved_chat_id}"


class SpawnTool(FunctionTool):
    def __init__(
        self,
        spawn_callback: Callable[..., Awaitable[str] | str] | None = None,
    ):
        self._spawn_callback = spawn_callback
        self._origin_channel = "cli"
        self._origin_chat_id = "direct"

    def set_context(self, channel: str, chat_id: str) -> None:
        self._origin_channel = channel
        self._origin_chat_id = chat_id

    def _resolve_context(self) -> tuple[str, str]:
        turn_ctx = get_turn_tool_context()
        if turn_ctx is not None:
            return turn_ctx
        return self._origin_channel, self._origin_chat_id

    def set_spawn_callback(
        self, callback: Callable[..., Awaitable[str] | str] | None
    ) -> None:
        self._spawn_callback = callback

    @property
    def name(self) -> str:
        return "spawn"

    @property
    def description(self) -> str:
        return (
            "Spawn a task using either the native subagent runtime or the ACP "
            "runtime. Set wait=true for a native consultation whose result must "
            "inform the current turn."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "label": {"type": "string"},
                "runtime": {
                    "type": "string",
                    "enum": ["subagent", "acp"],
                },
                "provider": {"type": "string"},
                "model": {"type": "string"},
                "workspace": {"type": "string"},
                "profile": {
                    "type": "string",
                    "description": (
                        "Optional subagent profile name (for example "
                        "behavior_assay_inference)."
                    ),
                },
                "skill_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit skill names to prioritize.",
                },
                "wait": {
                    "type": "boolean",
                    "description": (
                        "Wait for a native subagent and return its result directly."
                    ),
                    "default": False,
                },
            },
            "required": ["task"],
        }

    async def execute(
        self,
        task: str,
        label: str | None = None,
        runtime: str = "subagent",
        provider: str = "",
        model: str = "",
        workspace: str = "",
        profile: str = "",
        skill_names: list[str] | None = None,
        wait: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        if self._spawn_callback is None:
            return "Error: spawn callback not configured"
        origin_channel, origin_chat_id = self._resolve_context()
        try:
            ret = self._spawn_callback(
                task=task,
                label=label,
                runtime=runtime,
                provider=provider,
                model=model,
                workspace=workspace,
                profile=profile,
                skill_names=skill_names,
                origin_channel=origin_channel,
                origin_chat_id=origin_chat_id,
                wait=bool(wait),
            )
        except TypeError:
            ret = self._spawn_callback(task, label)
        if asyncio.iscoroutine(ret):
            return str(await ret)
        return str(ret)


class SpawnBehaviorSubagentTool(FunctionTool):
    def __init__(
        self,
        spawn_callback: Callable[..., Awaitable[str] | str] | None = None,
    ):
        self._spawn_callback = spawn_callback
        self._origin_channel = "cli"
        self._origin_chat_id = "direct"

    def set_context(self, channel: str, chat_id: str) -> None:
        self._origin_channel = channel
        self._origin_chat_id = chat_id

    def _resolve_context(self) -> tuple[str, str]:
        turn_ctx = get_turn_tool_context()
        if turn_ctx is not None:
            return turn_ctx
        return self._origin_channel, self._origin_chat_id

    def set_spawn_callback(
        self, callback: Callable[..., Awaitable[str] | str] | None
    ) -> None:
        self._spawn_callback = callback

    @property
    def name(self) -> str:
        return "spawn_behavior_subagent"

    @property
    def description(self) -> str:
        return (
            "Spawn a specialized behavior-analysis subagent profile with optional "
            "explicit skills."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        profiles = [row.name for row in list_behavior_subagent_profiles()]
        return {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "profile": {
                    "type": "string",
                    "enum": profiles,
                },
                "label": {"type": "string"},
                "skill_names": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "wait": {
                    "type": "boolean",
                    "description": (
                        "Wait for the behavior subagent result in the current turn."
                    ),
                    "default": False,
                },
            },
            "required": ["profile"],
        }

    async def execute(
        self,
        profile: str,
        task: str = "",
        label: str | None = None,
        skill_names: list[str] | None = None,
        wait: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        resolved_profile = resolve_behavior_subagent_profile(profile)
        if resolved_profile is None:
            names = ", ".join(row.name for row in list_behavior_subagent_profiles())
            return (
                f"Error: unknown behavior subagent profile '{profile}'. "
                f"Available profiles: {names}"
            )
        if self._spawn_callback is None:
            return "Error: spawn callback not configured"

        task_text = str(task or "").strip()
        if not task_text:
            task_text = (
                f"{resolved_profile.description} "
                f"Follow profile guidance and return concise results."
            )
        profile_label = str(label or "").strip() or resolved_profile.name
        origin_channel, origin_chat_id = self._resolve_context()
        try:
            ret = self._spawn_callback(
                task=task_text,
                label=profile_label,
                runtime="subagent",
                profile=resolved_profile.name,
                skill_names=skill_names,
                origin_channel=origin_channel,
                origin_chat_id=origin_chat_id,
                wait=bool(wait),
            )
        except TypeError:
            ret = self._spawn_callback(task_text, profile_label)
        if asyncio.iscoroutine(ret):
            return str(await ret)
        return str(ret)


class ListTasksTool(FunctionTool):
    def __init__(
        self,
        list_tasks_callback: Callable[[], dict[str, Any]] | None = None,
    ):
        self._list_tasks_callback = list_tasks_callback

    @property
    def name(self) -> str:
        return "list_tasks"

    @property
    def description(self) -> str:
        return "List all background subagent tasks and their current statuses."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
        }

    async def execute(self, **kwargs: Any) -> str:
        del kwargs
        if self._list_tasks_callback is None:
            return "Error: list_tasks callback not configured"
        try:
            tasks = self._list_tasks_callback()
        except Exception as exc:
            return f"Error listing tasks: {exc}"
        if not tasks:
            return "No background tasks currently tracked."
        lines = []
        for tid, meta in tasks.items():
            status = str(getattr(meta, "status", "unknown") or "unknown").upper()
            label = getattr(meta, "label", "Unnamed Task")
            provider = str(getattr(meta, "provider", "") or "").strip()
            line = f"- [{status}] ID: {tid} | Label: {label}"
            if provider:
                line += f" | Agent: {provider}"
            if status not in {"RUNNING", "QUEUED"}:
                err_text = str(
                    getattr(meta, "error", "") or getattr(meta, "last_error", "") or ""
                ).strip()
                res_text = str(
                    getattr(meta, "result", "")
                    or getattr(meta, "last_response", "")
                    or ""
                ).strip()
                if err_text and status in {"ERROR", "CANCELLED", "FAILED"}:
                    preview = " ".join(redact_with_vault_secrets(err_text).split())[
                        :140
                    ]
                    line += f" | Error: {preview}"
                elif res_text:
                    preview = " ".join(redact_with_vault_secrets(res_text).split())[
                        :140
                    ]
                    line += f" | Result: {preview}"
            lines.append(line)
        return "\n".join(lines)


class GetTaskResultTool(FunctionTool):
    read_only = True

    def __init__(
        self,
        get_task_callback: Callable[[str], Any] | None = None,
        wait_task_callback: Callable[[str, float | None], Awaitable[bool] | bool]
        | None = None,
    ):
        self._get_task_callback = get_task_callback
        self._wait_task_callback = wait_task_callback

    @property
    def name(self) -> str:
        return "get_task_result"

    @property
    def description(self) -> str:
        return (
            "Fetch the status and full output (or error) of one or more background "
            "subagent/ACP tasks by ID (`task_id` or `task_ids`), optionally waiting up "
            "to 60 seconds for completion."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "Single task ID (from spawn or list_tasks).",
                },
                "task_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of task IDs to await and retrieve together in one batch.",
                },
                "wait_seconds": {
                    "type": "number",
                    "description": "Optional seconds to wait for running task(s) to finish (0-60).",
                    "default": 0.0,
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters of result text to return per task (200-20000).",
                    "default": 4000,
                },
            },
            "required": [],
        }

    def _serialize_task_meta(
        self, tid: str, meta: Any, *, limit: int
    ) -> dict[str, Any]:
        raw_res_val = (
            getattr(meta, "result", "") or getattr(meta, "last_response", "") or ""
        )
        raw_err_val = (
            getattr(meta, "error", "") or getattr(meta, "last_error", "") or ""
        )
        raw_result = redact_with_vault_secrets(str(raw_res_val))
        raw_error = redact_with_vault_secrets(str(raw_err_val))
        truncated = len(raw_result) > limit
        return {
            "ok": True,
            "task_id": tid,
            "label": str(getattr(meta, "label", "") or ""),
            "profile": str(
                getattr(meta, "profile", "") or getattr(meta, "provider", "") or ""
            ),
            "status": str(getattr(meta, "status", "unknown") or "unknown"),
            "result": raw_result[:limit],
            "truncated": truncated,
            "error": raw_error[:1000],
            "created_at": str(getattr(meta, "created_at", "") or ""),
            "finished_at": str(
                getattr(meta, "finished_at", "")
                or getattr(meta, "updated_at", "")
                or ""
            ),
        }

    async def _fetch_one(
        self, tid: str, *, wait_s: float, limit: int
    ) -> dict[str, Any]:
        if wait_s > 0.0 and self._wait_task_callback is not None:
            try:
                waited = self._wait_task_callback(tid, wait_s)
                if asyncio.iscoroutine(waited):
                    await waited
            except Exception as exc:
                return {"ok": False, "task_id": tid, "error": f"Wait failed: {exc}"}
        try:
            meta = self._get_task_callback(tid)  # type: ignore[misc]
        except Exception as exc:
            return {"ok": False, "task_id": tid, "error": f"Lookup failed: {exc}"}
        if meta is None:
            return {"ok": False, "task_id": tid, "error": f"Task '{tid}' not found."}
        return self._serialize_task_meta(tid, meta, limit=limit)

    async def execute(
        self,
        task_id: str = "",
        task_ids: list[str] | None = None,
        wait_seconds: float = 0.0,
        max_chars: int = 4000,
        **kwargs: Any,
    ) -> str:
        del kwargs
        if self._get_task_callback is None:
            return json.dumps(
                {"ok": False, "error": "get_task_result callback not configured"}
            )
        try:
            wait_s = max(0.0, min(60.0, float(wait_seconds or 0.0)))
        except (TypeError, ValueError):
            wait_s = 0.0
        try:
            limit = max(200, min(20000, int(max_chars or 4000)))
        except (TypeError, ValueError):
            limit = 4000

        if isinstance(task_ids, list) and task_ids:
            clean_ids = [
                str(item).strip() for item in task_ids[:16] if str(item or "").strip()
            ]
            if not clean_ids:
                return json.dumps({"ok": False, "error": "task_ids cannot be empty"})
            results = list(
                await asyncio.gather(
                    *(
                        self._fetch_one(tid, wait_s=wait_s, limit=limit)
                        for tid in clean_ids
                    )
                )
            )
            found = sum(1 for row in results if row.get("ok"))
            return json.dumps(
                {
                    "ok": found == len(results),
                    "total": len(results),
                    "found": found,
                    "tasks": results,
                },
                ensure_ascii=False,
            )

        tid = str(task_id or "").strip()
        if not tid:
            return json.dumps({"ok": False, "error": "task_id cannot be empty"})
        payload = await self._fetch_one(tid, wait_s=wait_s, limit=limit)
        return json.dumps(payload, ensure_ascii=False)


class CancelTaskTool(FunctionTool):
    def __init__(
        self,
        cancel_callback: Callable[[str], bool] | None = None,
    ):
        self._cancel_callback = cancel_callback

    @property
    def name(self) -> str:
        return "cancel_task"

    @property
    def description(self) -> str:
        return "Cancel/terminate a running background subagent task by its ID."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "The ID of the task to cancel (obtained from list_tasks)",
                },
            },
            "required": ["task_id"],
        }

    async def execute(self, task_id: str, **kwargs: Any) -> str:
        del kwargs
        if self._cancel_callback is None:
            return "Error: cancel callback not configured"

        task_id = str(task_id).strip()
        if not task_id:
            return "Error: task_id cannot be empty"

        try:
            success = self._cancel_callback(task_id)
        except Exception as exc:
            return f"Error cancelling task {task_id}: {exc}"
        if asyncio.iscoroutine(success):
            success = await success

        if success:
            return f"Successfully initiated cancellation for task {task_id}."
        return f"Could not cancel task {task_id} (not found or not running)."


__all__ = [
    "MessageTool",
    "SpawnTool",
    "SpawnBehaviorSubagentTool",
    "ListTasksTool",
    "GetTaskResultTool",
    "CancelTaskTool",
]
