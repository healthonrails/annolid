"""Prompt formatting, message normalization, and text/JSON helpers for GUI AI chat."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from threading import Lock, Thread
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from annolid.services.chat_media_probe import (
    normalize_email_recipient,
    prompt_requests_camera_email,
)

_PROMPT_FILE_CACHE_LOCK = Lock()
_PROMPT_FILE_CACHE: Dict[Tuple[str, int], Tuple[int, int, str]] = {}
_SKILL_DIR_CACHE_LOCK = Lock()
_SKILL_DIR_CACHE: Dict[str, Tuple[int, List[str]]] = {}

SENSITIVE_APPROVAL_ARG_TOKENS: Tuple[str, ...] = (
    "password",
    "token",
    "secret",
    "api_key",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "consent",
)


def _read_text_limited_cached(path: Path, max_chars: int) -> str:
    """Read and cache a UTF-8 text file truncated to ``max_chars``."""
    key = (str(path), int(max_chars))
    try:
        stat = path.stat()
    except Exception:
        return ""
    stamp = int(getattr(stat, "st_mtime_ns", 0))
    size = int(getattr(stat, "st_size", -1))
    with _PROMPT_FILE_CACHE_LOCK:
        cached = _PROMPT_FILE_CACHE.get(key)
    if cached is not None:
        cached_stamp, cached_size, cached_text = cached
        if cached_stamp == stamp and cached_size == size:
            return cached_text
    try:
        text = path.read_text(encoding="utf-8")
    except Exception:
        return ""
    value = str(text or "").strip()
    if len(value) > max_chars:
        value = value[:max_chars].rstrip() + "\n...[truncated]"
    with _PROMPT_FILE_CACHE_LOCK:
        _PROMPT_FILE_CACHE[key] = (stamp, size, value)
    return value


def _list_workspace_skill_names_cached(skills_dir: Path) -> List[str]:
    """List workspace skill directory names containing ``SKILL.md`` with mtime caching."""

    def _signature_for(path: Path) -> Optional[int]:
        try:
            root_stat = path.stat()
            children = sorted(
                [p for p in path.iterdir() if p.is_dir()],
                key=lambda p: p.name,
            )
        except Exception:
            return None
        parts: List[str] = [f"root:{int(getattr(root_stat, 'st_mtime_ns', 0))}"]
        for child in children:
            try:
                child_mtime = int(getattr(child.stat(), "st_mtime_ns", 0))
            except Exception:
                child_mtime = 0
            skill_file = child / "SKILL.md"
            try:
                skill_mtime = int(getattr(skill_file.stat(), "st_mtime_ns", 0))
            except Exception:
                skill_mtime = -1
            parts.append(f"{child.name}:{child_mtime}:{skill_mtime}")
        return hash(tuple(parts))

    key = str(skills_dir)
    signature = _signature_for(skills_dir)
    if signature is None:
        return []
    with _SKILL_DIR_CACHE_LOCK:
        cached = _SKILL_DIR_CACHE.get(key)
    if cached is not None:
        cached_stamp, cached_names = cached
        if cached_stamp == signature:
            return list(cached_names)
    try:
        names = sorted(
            p.name
            for p in skills_dir.iterdir()
            if p.is_dir() and (p / "SKILL.md").exists()
        )
    except Exception:
        return []
    with _SKILL_DIR_CACHE_LOCK:
        _SKILL_DIR_CACHE[key] = (signature, list(names))
    return names


read_text_limited_cached = _read_text_limited_cached
list_workspace_skill_names_cached = _list_workspace_skill_names_cached


@dataclass(frozen=True)
class _AgentExecutionContext:
    workspace: Path
    allowed_read_roots: List[str]
    tools: Any
    system_prompt: str
    strict_runtime_tool_guard: bool
    tool_permission_context: Optional[Any] = None


@dataclass(frozen=True)
class InboundChatMessage:
    direction: str
    prompt: str
    image_path: str
    provider: str
    model: str
    session_id: str
    chat_mode: str
    show_tool_trace: bool
    enable_web_tools: bool
    settings: Dict[str, Any]
    selected_skill_names: Optional[List[str]] = None
    selected_tool_names: Optional[List[str]] = None
    slash_commands: Optional[List[str]] = None


@dataclass(frozen=True)
class NormalizedInboundPayload:
    prompt: str
    image_path: Optional[str]
    model: str
    provider: str
    settings: Dict[str, Any]
    session_id: str
    show_tool_trace: bool
    enable_web_tools: bool
    chat_mode: str
    selected_skill_names: List[str]
    selected_tool_names: List[str]


def _append_selected_capabilities_prompt(
    base_prompt: str,
    *,
    selected_skill_names: Optional[Sequence[str]] = None,
    selected_tool_names: Optional[Sequence[str]] = None,
) -> str:
    """Append user-selected skill and tool prioritization blocks to a system prompt."""
    parts = [str(base_prompt or "").rstrip()]
    skill_names = [
        str(name or "").strip()
        for name in (selected_skill_names or [])
        if str(name or "").strip()
    ]
    tool_names = [
        str(name or "").strip()
        for name in (selected_tool_names or [])
        if str(name or "").strip()
    ]
    if skill_names:
        parts.append(
            "## Selected Skills\n"
            + "\n".join(f"- `{name}`" for name in skill_names)
            + "\n"
            "Treat these skills as user-selected priorities. Inspect the matching "
            "`SKILL.md` files before answering when they apply to the request."
        )
    if tool_names:
        parts.append(
            "## Selected Tools\n"
            + "\n".join(f"- `{name}`" for name in tool_names)
            + "\n"
            "Prefer these tools when they match the request. Do not ignore them in "
            "favor of a generic answer if the selected tool fits better."
        )
    return "\n\n".join(part for part in parts if part).strip()


append_selected_capabilities_prompt = _append_selected_capabilities_prompt


def normalize_inbound_chat_inputs(
    *,
    prompt: str,
    image_path: Optional[str],
    model: str,
    provider: str,
    settings: Optional[Dict[str, Any]],
    session_id: str,
    show_tool_trace: bool,
    enable_web_tools: bool,
    chat_mode: str,
    inbound: Optional[Any],
    bus_message_cls: Optional[type] = None,
) -> NormalizedInboundPayload:
    """Normalize explicit arguments and optional inbound/bus message envelopes."""
    if inbound is None:
        return NormalizedInboundPayload(
            prompt=prompt,
            image_path=image_path,
            model=model,
            provider=provider,
            settings=settings or {},
            session_id=str(session_id or "gui:annolid_bot:default"),
            show_tool_trace=bool(show_tool_trace),
            enable_web_tools=bool(enable_web_tools),
            chat_mode=str(chat_mode or "default").strip().lower() or "default",
            selected_skill_names=[],
            selected_tool_names=[],
        )

    if bus_message_cls is not None and isinstance(inbound, bus_message_cls):
        inbound_meta = dict(inbound.metadata or {})
        inbound_image = str(
            inbound_meta.get("image_path")
            or (inbound.media[0] if inbound.media else "")
            or ""
        ).strip()
        inbound_session = str(
            inbound_meta.get("session_id") or inbound.chat_id or ""
        ).strip()
        inbound_mode = (
            str(inbound_meta.get("chat_mode") or chat_mode or "default").strip().lower()
        )
        return NormalizedInboundPayload(
            prompt=str(inbound.content or ""),
            image_path=inbound_image or image_path,
            model=str(inbound_meta.get("model") or model),
            provider=str(inbound_meta.get("provider") or provider),
            settings=dict(inbound_meta.get("settings") or settings or {}),
            session_id=inbound_session or str(session_id or "gui:annolid_bot:default"),
            show_tool_trace=bool(inbound_meta.get("show_tool_trace", show_tool_trace)),
            enable_web_tools=bool(
                inbound_meta.get("enable_web_tools", enable_web_tools)
            ),
            chat_mode=inbound_mode or "default",
            selected_skill_names=[
                str(name or "").strip()
                for name in (
                    inbound_meta.get("selected_skill_names")
                    or inbound_meta.get("skill_names")
                    or []
                )
                if str(name or "").strip()
            ],
            selected_tool_names=[
                str(name or "").strip()
                for name in (
                    inbound_meta.get("selected_tool_names")
                    or inbound_meta.get("tool_names")
                    or []
                )
                if str(name or "").strip()
            ],
        )

    inbound_image = str(inbound.image_path or "").strip()
    inbound_session = str(inbound.session_id or "").strip()
    inbound_mode = str(inbound.chat_mode or "").strip().lower()
    return NormalizedInboundPayload(
        prompt=str(inbound.prompt or ""),
        image_path=inbound_image or image_path,
        model=str(inbound.model or model),
        provider=str(inbound.provider or provider),
        settings=dict(inbound.settings or settings or {}),
        session_id=inbound_session or str(session_id or "gui:annolid_bot:default"),
        show_tool_trace=bool(inbound.show_tool_trace),
        enable_web_tools=bool(inbound.enable_web_tools),
        chat_mode=inbound_mode or "default",
        selected_skill_names=[
            str(name or "").strip()
            for name in (getattr(inbound, "selected_skill_names", None) or [])
            if str(name or "").strip()
        ],
        selected_tool_names=[
            str(name or "").strip()
            for name in (getattr(inbound, "selected_tool_names", None) or [])
            if str(name or "").strip()
        ],
    )


def build_turn_id(
    session_id: str,
    *,
    inbound: Optional[Any] = None,
    bus_message_cls: Optional[type] = None,
) -> str:
    """Resolve an inbound turn identifier or generate a timestamped session turn id."""
    if (
        inbound is not None
        and bus_message_cls is not None
        and isinstance(inbound, bus_message_cls)
    ):
        meta = dict(inbound.metadata or {})
        existing = str(meta.get("turn_id") or meta.get("idempotency_key") or "").strip()
        if existing:
            return existing
    return f"{session_id}:{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"


def should_prompt_destructive_tool_approval(
    *,
    widget: Any,
    settings: Optional[Mapping[str, Any]],
) -> bool:
    """Decide whether destructive tool calls should trigger an interactive GUI prompt."""
    if widget is None or not hasattr(widget, "request_tool_approval_json"):
        return False
    raw = (settings or {}).get("confirm_destructive_tools")
    if raw is not None:
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in {"0", "false", "no", "off"}:
            return False
        if text in {"1", "true", "yes", "on"}:
            return True
    is_visible = getattr(widget, "isVisible", None)
    if callable(is_visible):
        try:
            return bool(is_visible())
        except Exception:
            return False
    return False


def format_tool_approval_args_preview(args: Mapping[str, Any]) -> str:
    """Render a sanitized, length-bounded JSON preview of tool call arguments."""
    sanitized: Dict[str, Any] = {}
    for key, value in dict(args or {}).items():
        key_text = str(key)
        lowered = key_text.lower()
        if any(tok in lowered for tok in SENSITIVE_APPROVAL_ARG_TOKENS):
            sanitized[key_text] = "[REDACTED]"
        else:
            text_val = str(value)
            sanitized[key_text] = (
                text_val[:200] + "..." if len(text_val) > 200 else value
            )
    try:
        rendered = json.dumps(sanitized, ensure_ascii=False, indent=2, default=str)
    except Exception:
        rendered = str(sanitized)
    return rendered[:600] + ("..." if len(rendered) > 600 else "")


def is_schedule_email_intent(prompt: str) -> bool:
    """Return True when the prompt asks to schedule an email."""
    tokens = set(re.findall(r"[a-z0-9_]+", str(prompt or "").lower()))
    has_schedule = bool(tokens.intersection({"schedule", "scheduled"}))
    has_email = bool(tokens.intersection({"email", "mail"}))
    return has_schedule and has_email


def extract_reported_job_ids(text: str) -> List[str]:
    """Extract cron/scheduler job IDs cited in assistant output text."""
    matches = re.findall(
        r"\bjob\s*id\b[^A-Za-z0-9_-]*`?([A-Za-z0-9_-]{6,})`?",
        text,
        flags=re.IGNORECASE,
    )
    return [str(m).strip() for m in matches if str(m).strip()]


def extract_confirmed_cron_add_job_ids(tool_runs: Sequence[Any]) -> List[str]:
    """Extract job IDs confirmed by actual ``cron(action='add')`` tool runs."""
    ids: List[str] = []
    for run in tool_runs:
        name = str(getattr(run, "name", "") or "").strip().lower()
        if name != "cron":
            continue
        arguments = getattr(run, "arguments", {}) or {}
        action = str(arguments.get("action", "")).strip().lower()
        if action != "add":
            continue
        result_text = str(getattr(run, "result", "") or "")
        match = re.search(r"\(id:\s*([A-Za-z0-9_-]{6,})\)", result_text)
        if match:
            ids.append(str(match.group(1)).strip())
    return ids


def enforce_cron_schedule_confirmation(
    *,
    text: str,
    prompt: str,
    tool_runs: Sequence[Any],
) -> str:
    """Guard against unconfirmed or mismatched cron schedule claims in final text."""
    if not is_schedule_email_intent(prompt):
        return text
    lowered = str(text or "").lower()
    appears_scheduled = ("scheduled" in lowered) or ("job id" in lowered)
    if not appears_scheduled:
        return text
    confirmed_job_ids = extract_confirmed_cron_add_job_ids(tool_runs)
    if not confirmed_job_ids:
        return (
            "I couldn't confirm that the cron job was created. "
            "The schedule request was not persisted, so the email will not run. "
            "Please retry scheduling and I will verify with `cron` before confirming."
        )
    reported_job_ids = extract_reported_job_ids(text)
    if reported_job_ids and any(
        job_id not in confirmed_job_ids for job_id in reported_job_ids
    ):
        confirmed_text = ", ".join(f"`{job_id}`" for job_id in confirmed_job_ids)
        return (
            "I found a mismatch between the response and persisted scheduler state. "
            f"Confirmed scheduled job ID(s): {confirmed_text}. "
            "Use `list cron jobs` to verify details."
        )
    return text


def should_force_web_fallback(
    prompt: str,
    text: str,
    *,
    looks_like_web_lookup_promise_fn: Callable[[str], bool],
    should_attach_live_web_context_fn: Callable[[str], bool],
) -> bool:
    """Determine if a model response should trigger a live web fallback pass."""
    if looks_like_web_lookup_promise_fn(text):
        return True
    if str(text or "").strip():
        return False
    if should_attach_live_web_context_fn(prompt):
        return True
    tokens = set(re.findall(r"[a-z0-9_]+", str(prompt or "").lower()))
    return bool(tokens.intersection({"weather", "forecast", "temperature"}))


def apply_direct_gui_command_defaults(
    command: Mapping[str, Any],
    *,
    prompt: str,
    session_id: str,
    resolve_default_recipient: Callable[[], str],
) -> Dict[str, Any]:
    """Enrich parsed direct GUI commands with channel-aware email/snapshot defaults."""
    if not command:
        return {}
    enriched = dict(command)
    if str(enriched.get("name") or "").strip() != "check_stream_source":
        return enriched
    args = dict(enriched.get("args") or {})
    email_to = normalize_email_recipient(str(args.get("email_to") or ""))
    email_requested = prompt_requests_camera_email(prompt)

    session_str = str(session_id or "")
    is_email_channel = session_str.startswith("email:")

    if email_requested and not email_to:
        fallback = ""
        if is_email_channel:
            fallback = session_str.split(":", 1)[1] if ":" in session_str else ""
        if not fallback:
            fallback = resolve_default_recipient()
        if fallback:
            args["email_to"] = fallback
            args["save_snapshot"] = True
        else:
            args["_email_requested_without_recipient"] = True
    elif not email_requested and not email_to:
        args["save_snapshot"] = True

    enriched["args"] = args
    return enriched


def summarize_context_profile_timings(
    *,
    t0: float,
    t_after_workspace: float,
    t_after_config: float,
    t_before_register: float,
    t_after_register: float,
    t_before_policy: float,
    t_after_policy: float,
    t_after_prompt: float,
) -> Dict[str, Any]:
    """Compute millisecond profiling buckets and bottleneck for context setup."""
    workspace_ms = (t_after_workspace - t0) * 1000.0
    config_ms = (t_after_config - t_after_workspace) * 1000.0
    register_tools_ms = (t_after_register - t_before_register) * 1000.0
    policy_ms = (t_after_policy - t_before_policy) * 1000.0
    prompt_ms = (t_after_prompt - t_after_policy) * 1000.0
    total_ms = (t_after_prompt - t0) * 1000.0
    buckets = {
        "workspace": workspace_ms,
        "config": config_ms,
        "register_tools": register_tools_ms,
        "policy": policy_ms,
        "prompt_build": prompt_ms,
    }
    bottleneck_name, bottleneck_ms = max(buckets.items(), key=lambda item: item[1])
    return {
        "workspace_ms": workspace_ms,
        "config_ms": config_ms,
        "register_tools_ms": register_tools_ms,
        "policy_ms": policy_ms,
        "prompt_ms": prompt_ms,
        "total_ms": total_ms,
        "bottleneck_name": bottleneck_name,
        "bottleneck_ms": bottleneck_ms,
    }


def run_sync_call_loop_safe(func: Callable[..., Any], /, **kwargs: Any) -> Any:
    """Invoke a sync function safely even when called inside a running asyncio loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return func(**kwargs)

    result_holder: Dict[str, Any] = {}
    error_holder: Dict[str, Exception] = {}

    def _target() -> None:
        try:
            result_holder["value"] = func(**kwargs)
        except Exception as exc:
            error_holder["error"] = exc

    worker = Thread(target=_target, daemon=True)
    worker.start()
    worker.join()
    if "error" in error_holder:
        raise error_holder["error"]
    return result_holder.get("value")


def build_pdf_summary_prompts(
    *,
    user_request: str,
    max_chars: int,
    pdf_path: str,
    focus_label: str,
    excerpt: str,
) -> Tuple[str, str]:
    """Build system and user prompts for structured research paper PDF summarization."""
    requested_style = ""
    if "andrew ng" in str(user_request or "").lower():
        requested_style = (
            "Write in a practical Andrew Ng-style teaching voice: clear, "
            "structured, concrete, and no hype."
        )
    system_prompt = (
        "You are reviewing a research paper from extracted PDF text. "
        "Return a concise expert explanation with these sections: "
        "1) Core idea, 2) Method, 3) Results/evidence, 4) Limits/risks, "
        "5) Practical takeaways. "
        "Ground every claim in the provided text and do not invent missing facts."
    )
    user_prompt = (
        f"User request: {str(user_request or '').strip()}\n"
        f"{requested_style}\n"
        f"Keep response under {int(max_chars)} characters.\n"
        f"PDF path: {str(pdf_path or '').strip()}\n"
        f"Focus slice: {str(focus_label or 'paper_excerpt')}\n\n"
        "Extracted paper text:\n"
        f"{excerpt}"
    ).strip()
    return system_prompt, user_prompt


def build_pdf_summary_cache_key(
    *,
    provider: str,
    model: str,
    prompt: str,
    pdf_path: str,
    max_chars: int,
    candidate_label: Any,
    candidate_limit: int,
    excerpt: str,
) -> str:
    """Compute a stable non-cryptographic cache key for PDF summary slices."""
    raw = (
        f"{provider}|{model}|{prompt}|{pdf_path}|"
        f"{max_chars}|{candidate_label}|{candidate_limit}|{excerpt}"
    )
    return hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()


def build_llm_pdf_summary_text(
    *,
    text: str,
    prompt: str,
    provider: str,
    model: str,
    settings: Dict[str, Any],
    session_id: str,
    max_chars: int,
    pdf_path: str,
    llm_cache: Dict[str, str],
    provider_dependency_error: Callable[[], Optional[str]],
    resolve_provider_kind: Callable[..., str],
    build_source_candidates: Callable[[str], List[Dict[str, Any]]],
    build_ollama_llm_callable: Callable[[], Any],
    run_async: Callable[[Any], Any],
    run_openai: Callable[..., Tuple[str, str]],
    run_gemini: Callable[..., Tuple[str, str]],
    agent_loop_llm_timeout_seconds: Callable[..., float],
    looks_like_pdf_read_promise: Callable[[str], bool],
    logger_obj: Any,
) -> str:
    """Summarize extracted PDF text across provider kinds with retry slices and cache."""
    source_text = str(text or "").strip()
    if len(source_text) < 120:
        return ""
    if provider_dependency_error():
        return ""
    kind = resolve_provider_kind(settings=settings, provider=provider)
    candidates = build_source_candidates(source_text) or [
        {"label": "full_text", "text": source_text[:5200]}
    ]
    attempts = [
        {"candidate_limit": 3200, "timeout_s": 10.0, "max_tokens": 600},
        {"candidate_limit": 5200, "timeout_s": 18.0, "max_tokens": 850},
    ]
    last_error = ""
    for attempt in attempts:
        for candidate in candidates:
            candidate_text = str(candidate.get("text") or "").strip()
            if not candidate_text:
                continue
            excerpt = candidate_text[: int(attempt["candidate_limit"])].strip()
            cache_key = build_pdf_summary_cache_key(
                provider=provider,
                model=model,
                prompt=prompt,
                pdf_path=pdf_path,
                max_chars=max_chars,
                candidate_label=candidate.get("label"),
                candidate_limit=int(attempt["candidate_limit"]),
                excerpt=excerpt,
            )
            if cache_key in llm_cache:
                cached_value = str(llm_cache.get(cache_key) or "")
                if cached_value:
                    return cached_value
                continue
            system_prompt, user_prompt = build_pdf_summary_prompts(
                user_request=prompt,
                max_chars=max_chars,
                pdf_path=pdf_path,
                focus_label=str(candidate.get("label") or "paper_excerpt"),
                excerpt=excerpt,
            )
            try:
                if kind == "ollama":
                    llm_callable = build_ollama_llm_callable()
                    response = run_async(
                        llm_callable(
                            [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": user_prompt},
                            ],
                            [],
                            model,
                        )
                    )
                    raw = str((response or {}).get("content") or "").strip()
                elif kind in {
                    "openai_compat",
                    "openai_codex",
                    "codex_cli",
                    "antigravity_cli",
                    "anthropic",
                }:
                    _user_prompt, raw = run_sync_call_loop_safe(
                        run_openai,
                        prompt=f"{system_prompt}\n\n{user_prompt}",
                        image_path="",
                        model=model,
                        provider_name=provider,
                        settings=settings,
                        load_history_messages=lambda: [],
                        session_id=session_id,
                        timeout_s=min(
                            float(attempt["timeout_s"]),
                            agent_loop_llm_timeout_seconds(prompt_needs_tools=False),
                        ),
                        max_tokens=int(attempt["max_tokens"]),
                    )
                    raw = str(raw or "").strip()
                elif kind == "gemini":
                    _user_prompt, raw = run_sync_call_loop_safe(
                        run_gemini,
                        prompt=f"{system_prompt}\n\n{user_prompt}",
                        image_path="",
                        model=model,
                        provider_name=provider,
                        settings=settings,
                    )
                    raw = str(raw or "").strip()
                else:
                    raw = ""
            except Exception as exc:
                last_error = str(exc or "").strip()
                logger_obj.warning(
                    "annolid-bot pdf llm summary failed session=%s model=%s provider=%s slice=%s limit=%s error=%s",
                    session_id,
                    model,
                    provider,
                    str(candidate.get("label") or "paper_excerpt"),
                    int(attempt["candidate_limit"]),
                    last_error,
                )
                llm_cache[cache_key] = ""
                continue
            if not raw or looks_like_pdf_read_promise(raw):
                llm_cache[cache_key] = ""
                continue
            compact = raw.strip()
            if len(compact) > int(max_chars):
                compact = compact[: int(max_chars)].rstrip()
            return compact
    if last_error:
        logger_obj.info(
            "annolid-bot pdf llm summary exhausted retries session=%s model=%s provider=%s last_error=%s",
            session_id,
            model,
            provider,
            last_error,
        )
    return ""


async def generate_tutorial_text_with_provider(
    *,
    system_prompt: str,
    user_prompt: str,
    provider: str,
    model: str,
    settings: Dict[str, Any],
    session_id: str,
    provider_dependency_error: Callable[[], Optional[str]],
    resolve_provider_kind: Callable[..., str],
    build_ollama_llm_callable: Callable[[], Any],
    run_openai: Callable[..., Tuple[str, str]],
    run_gemini: Callable[..., Tuple[str, str]],
    agent_loop_llm_timeout_seconds: Callable[..., float],
) -> str:
    """Generate Annolid tutorial markdown via the configured LLM provider."""
    dep_error = provider_dependency_error()
    if dep_error:
        raise RuntimeError(dep_error)
    kind = resolve_provider_kind(settings=settings, provider=provider)
    if kind == "ollama":
        llm_callable = build_ollama_llm_callable()
        response = await llm_callable(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            [],
            model,
        )
        text = str((response or {}).get("content") or "").strip()
        if text:
            return text
        raise RuntimeError("Model returned empty tutorial content.")

    if kind in {
        "openai_compat",
        "openai_codex",
        "codex_cli",
        "antigravity_cli",
        "anthropic",
    }:
        _user_prompt, text = await asyncio.to_thread(
            run_openai,
            prompt=f"{system_prompt}\n\n{user_prompt}",
            image_path="",
            model=model,
            provider_name=provider,
            settings=settings,
            load_history_messages=lambda: [],
            session_id=session_id,
            timeout_s=agent_loop_llm_timeout_seconds(prompt_needs_tools=False),
            max_tokens=2400,
        )
        text = str(text or "").strip()
        if text:
            return text
        raise RuntimeError("Model returned empty tutorial content.")

    if kind == "gemini":
        _user_prompt, text = await asyncio.to_thread(
            run_gemini,
            prompt=f"{system_prompt}\n\n{user_prompt}",
            image_path="",
            model=model,
            provider_name=provider,
            settings=settings,
        )
        text = str(text or "").strip()
        if text:
            return text
        raise RuntimeError("Model returned empty tutorial content.")

    raise RuntimeError(f"Unsupported provider '{provider}' for tutorial generation.")


def build_tutorial_output_filename(
    topic: str, *, now: Optional[datetime] = None
) -> str:
    """Build a sanitized timestamped filename for a generated Annolid tutorial."""
    safe_topic = re.sub(r"[^a-zA-Z0-9]+", "_", str(topic or "")).strip("_").lower()
    if not safe_topic:
        safe_topic = "annolid"
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return f"annolid_tutorial_{safe_topic}_{stamp}.md"


async def run_generate_annolid_tutorial(
    *,
    topic: str = "",
    level: str = "intermediate",
    save_to_file: bool = False,
    include_code_refs: bool = True,
    open_in_web_viewer: bool = True,
    project_root: Path,
    select_reference_paths_cb: Callable[..., List[str]],
    collect_evidence_cb: Callable[..., Tuple[List[Tuple[str, List[str]]], List[str]]],
    generate_with_model_cb: Callable[..., Awaitable[str]],
    build_fallback_cb: Callable[..., str],
    tutorials_dir_provider: Callable[[], Path],
    open_url_cb: Callable[[str], Awaitable[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Generate, optionally persist, and optionally open an Annolid tutorial."""
    chosen_topic = str(topic or "").strip() or "getting started"
    chosen_level = str(level or "intermediate").strip().lower()
    if chosen_level not in {"beginner", "intermediate", "advanced"}:
        chosen_level = "intermediate"

    refs = select_reference_paths_cb(
        topic=chosen_topic,
        include_code_refs=bool(include_code_refs),
    )
    evidence_rows, grounded_refs = collect_evidence_cb(
        root=project_root.resolve(),
        topic=chosen_topic,
        refs=refs,
    )
    final_refs = grounded_refs or refs
    generated_with_model = False
    model_error = ""
    try:
        tutorial = await generate_with_model_cb(
            topic=chosen_topic,
            level=chosen_level,
            evidence_rows=evidence_rows,
            references=final_refs,
        )
        generated_with_model = True
    except Exception as exc:
        model_error = str(exc or "").strip()
        tutorial = build_fallback_cb(
            topic=chosen_topic,
            level=chosen_level,
            evidence_rows=evidence_rows,
            references=final_refs,
        )

    output_path = ""
    opened_in_web_viewer = False
    open_viewer_error = ""
    if bool(save_to_file):
        out_dir = tutorials_dir_provider()
        out_file = out_dir / build_tutorial_output_filename(chosen_topic)
        out_file.write_text(tutorial + "\n", encoding="utf-8")
        output_path = str(out_file)
        if bool(open_in_web_viewer):
            open_payload = await open_url_cb(output_path)
            opened_in_web_viewer = bool(open_payload.get("ok"))
            if not opened_in_web_viewer:
                open_viewer_error = str(open_payload.get("error") or "").strip()

    return {
        "ok": True,
        "topic": chosen_topic,
        "level": chosen_level,
        "references": final_refs,
        "tutorial": tutorial,
        "output_path": output_path,
        "opened_in_web_viewer": opened_in_web_viewer,
        "open_viewer_error": open_viewer_error,
        "generated_with_model": generated_with_model,
        "model_error": model_error,
    }


def resolve_behavior_labeling_llm_route(
    *,
    active_provider: str,
    active_model: str,
    llm_provider: str = "",
    llm_model: str = "",
) -> Tuple[str, str]:
    """Align requested behavior-labeling provider/model with the active chat route."""
    resolved_active_provider = str(active_provider or "").strip()
    resolved_active_model = str(active_model or "").strip()
    requested_provider = str(llm_provider or "").strip()
    requested_model = str(llm_model or "").strip()
    if resolved_active_provider and requested_provider != resolved_active_provider:
        requested_provider = resolved_active_provider
    if resolved_active_model and requested_model != resolved_active_model:
        requested_model = resolved_active_model
    return requested_provider, requested_model


def annotate_sam3_fallback_payload(payload: Any, *, sam3_error: str) -> Any:
    """Attach standard fallback metadata when SAM3 tracking falls back to GUI tracking."""
    if isinstance(payload, dict):
        payload.setdefault("fallback", "gui_segment_track_video")
        payload.setdefault(
            "warning",
            "SAM3 agent tracking was unavailable, so Annolid used the "
            "standard GUI video workflow instead.",
        )
        payload.setdefault("sam3_error", sam3_error)
    return payload


def normalize_self_update_channel(channel: str) -> str:
    """Normalize update channel names to ``stable``, ``beta``, or ``dev``."""
    channel_name = str(channel or "stable").strip().lower()
    if channel_name not in {"stable", "beta", "dev"}:
        return "stable"
    return channel_name


def is_self_update_status_ok(exit_code: int, result: Mapping[str, Any]) -> bool:
    """Determine whether a self-update execution result succeeded."""
    return int(exit_code) == 0 and str(
        result.get("status") or ""
    ).strip().lower() not in {
        "failed",
        "failed_post_check",
        "failed_stage_artifact",
        "failed_canary",
        "blocked",
    }


def parse_json_object_lenient(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw text or a fenced/embedded JSON block."""
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return dict(parsed)
    except (json.JSONDecodeError, TypeError):
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            return dict(parsed)
    except Exception:
        return None
    return None


def render_slash_command_summary(
    command_name: str, args: Optional[Mapping[str, Any]] = None
) -> str:
    """Render a compact one-line summary for a slash or direct GUI command."""
    name = str(command_name or "").strip()
    if not name:
        return ""
    if not args:
        return f"/{name}" if not name.startswith("/") else name
    items: List[str] = []
    for key, value in sorted((str(k), v) for k, v in args.items()):
        if key.startswith("_") or value in (None, ""):
            continue
        rendered_val = str(value).strip()
        if len(rendered_val) > 80:
            rendered_val = rendered_val[:80].rstrip() + "..."
        items.append(f"{key}={rendered_val}")
    prefix = name if name.startswith("/") else f"/{name}"
    return f"{prefix} ({', '.join(items)})" if items else prefix


def render_tool_run_summary(
    tool_runs: Sequence[Any], *, max_preview_chars: int = 160
) -> str:
    """Render a concise bullet summary of executed tool runs for chat display."""
    if not tool_runs:
        return ""
    lines: List[str] = []
    limit = max(20, int(max_preview_chars))
    for run in tool_runs:
        name = str(getattr(run, "name", "") or "").strip()
        if not name:
            continue
        raw_result = str(getattr(run, "result", "") or "").strip().replace("\n", " ")
        if len(raw_result) > limit:
            raw_result = raw_result[:limit].rstrip() + "..."
        lines.append(f"- `{name}`: {raw_result}" if raw_result else f"- `{name}`")
    return "\n".join(lines)


def format_attachment_context_summary(paths: Sequence[str | Path]) -> str:
    """Format a compact markdown list describing attached media/file paths."""
    cleaned: List[str] = []
    seen: set[str] = set()
    for raw in paths or ():
        text = str(raw or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    if not cleaned:
        return ""
    lines = ["## Attached Media"]
    for item in cleaned:
        lines.append(f"- `{Path(item).name}` (`{item}`)")
    return "\n".join(lines)


__all__ = [
    "InboundChatMessage",
    "NormalizedInboundPayload",
    "SENSITIVE_APPROVAL_ARG_TOKENS",
    "_AgentExecutionContext",
    "_PROMPT_FILE_CACHE",
    "_PROMPT_FILE_CACHE_LOCK",
    "_SKILL_DIR_CACHE",
    "_SKILL_DIR_CACHE_LOCK",
    "_append_selected_capabilities_prompt",
    "_list_workspace_skill_names_cached",
    "_read_text_limited_cached",
    "annotate_sam3_fallback_payload",
    "append_selected_capabilities_prompt",
    "apply_direct_gui_command_defaults",
    "build_llm_pdf_summary_text",
    "build_pdf_summary_cache_key",
    "build_pdf_summary_prompts",
    "build_turn_id",
    "build_tutorial_output_filename",
    "enforce_cron_schedule_confirmation",
    "extract_confirmed_cron_add_job_ids",
    "extract_reported_job_ids",
    "format_attachment_context_summary",
    "format_tool_approval_args_preview",
    "generate_tutorial_text_with_provider",
    "is_schedule_email_intent",
    "is_self_update_status_ok",
    "list_workspace_skill_names_cached",
    "normalize_inbound_chat_inputs",
    "normalize_self_update_channel",
    "parse_json_object_lenient",
    "read_text_limited_cached",
    "render_slash_command_summary",
    "render_tool_run_summary",
    "resolve_behavior_labeling_llm_route",
    "run_generate_annolid_tutorial",
    "run_sync_call_loop_safe",
    "should_force_web_fallback",
    "should_prompt_destructive_tool_approval",
    "summarize_context_profile_timings",
]
