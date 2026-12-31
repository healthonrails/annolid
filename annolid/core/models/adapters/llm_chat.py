from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from annolid.core.agent.providers import resolve_openai_compat
from annolid.core.agent.providers.antigravity_cli_provider import (
    resolve_antigravity_cli,
    run_antigravity_cli_prompt,
)
from annolid.utils.llm_settings import (
    load_llm_settings,
    normalize_reasoning_effort,
    provider_kind,
    resolve_llm_config,
)

from ..base import ModelCapabilities, ModelRequest, ModelResponse, RuntimeModel


def _guess_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".png":
        return "image/png"
    if ext == ".webp":
        return "image/webp"
    if ext == ".gif":
        return "image/gif"
    if ext == ".bmp":
        return "image/bmp"
    return "application/octet-stream"


def _encode_image_data_uri(path: Path) -> str:
    mime = _guess_mime_type(path)
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{mime};base64,{data}"


def _encode_image_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _get_value(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _content_to_text(content: Any) -> Optional[str]:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            value = _content_to_text(item)
            if value:
                parts.append(value)
        return "".join(parts) if parts else None
    if isinstance(content, Mapping):
        value = content.get("text") or content.get("content")
        if value is not None:
            return _content_to_text(value)
        if content.get("type") in {"output_text", "text"} and content.get("value"):
            return str(content.get("value"))
        return json.dumps(dict(content), ensure_ascii=False)
    return str(content) if content else None


def _extract_completion_text(result: Any) -> Optional[str]:
    direct_text = _content_to_text(_get_value(result, "output_text", None))
    if direct_text:
        return direct_text
    direct_text = _content_to_text(_get_value(result, "text", None))
    if direct_text:
        return direct_text

    choices = _get_value(result, "choices", None) or []
    if not choices:
        return None
    choice = choices[0]
    message = _get_value(choice, "message", None)
    if message is not None:
        for key in ("content", "parsed", "reasoning_content", "thinking", "refusal"):
            text = _content_to_text(_get_value(message, key, None))
            if text:
                return text
    return _content_to_text(_get_value(choice, "text", None))


def _ollama_host_from_openai_base_url(base_url: str) -> str:
    text = str(base_url or "").strip().rstrip("/")
    if text.endswith("/v1"):
        return text[:-3].rstrip("/")
    return text


def _extract_ollama_response_text(payload: Mapping[str, Any]) -> str:
    message = payload.get("message") or {}
    if isinstance(message, Mapping):
        text = _content_to_text(message.get("content"))
        if text:
            return text
        for key in ("thinking", "text", "output_text"):
            text = _content_to_text(message.get(key))
            if text:
                return text
    text = _content_to_text(payload.get("response"))
    return text or ""


@dataclass(frozen=True)
class _OpenAICompatConfig:
    provider: str
    model: str
    api_key: str
    base_url: str
    reasoning_effort: str = ""


class LLMChatAdapter(RuntimeModel):
    """OpenAI-compatible chat adapter backed by Annolid LLM settings."""

    def __init__(
        self,
        *,
        profile: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        persist: bool = False,
        use_annolid_bot_system: bool = True,
        workspace: Optional[str] = None,
        client_factory: Optional[Callable[[_OpenAICompatConfig], Any]] = None,
    ) -> None:
        self._profile = profile
        self._provider_override = provider
        self._model_override = model
        self._reasoning_effort_override = normalize_reasoning_effort(reasoning_effort)
        self._persist = bool(persist)
        self._use_annolid_bot_system = bool(use_annolid_bot_system)
        self._workspace_override = str(workspace or "").strip() or None
        self._client_factory = client_factory

        self._client: Any = None
        self._config: Optional[_OpenAICompatConfig] = None
        self._annolid_system_prompt_cache: Optional[str] = None

    @property
    def model_id(self) -> str:
        if self._config is None:
            return "llm:unloaded"
        return f"{self._config.provider}:{self._config.model}"

    @property
    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            tasks=("chat", "caption"),
            input_modalities=("text", "image"),
            output_modalities=("text",),
            streaming=False,
        )

    def load(self) -> None:
        if self._client is not None:
            return

        cfg = resolve_llm_config(
            profile=self._profile,
            provider=self._provider_override,
            model=self._model_override,
            persist=self._persist,
            reasoning_effort=self._reasoning_effort_override or None,
        )
        resolved_kind = provider_kind(load_llm_settings(), cfg.provider)
        if cfg.provider == "antigravity_cli" or resolved_kind == "antigravity_cli":
            agy_resolved = resolve_antigravity_cli(cfg)
            resolved = _OpenAICompatConfig(
                provider=cfg.provider,
                model=agy_resolved.model,
                api_key="",
                base_url=agy_resolved.cli_path,
                reasoning_effort=agy_resolved.reasoning_effort
                or normalize_reasoning_effort(cfg.params.get("reasoning_effort")),
            )
            self._config = resolved
            if self._client_factory is not None:
                self._client = self._client_factory(resolved)
            else:
                self._client = agy_resolved
            return

        resolved_cfg = resolve_openai_compat(cfg)

        resolved = _OpenAICompatConfig(
            provider=resolved_cfg.provider,
            model=resolved_cfg.model,
            api_key=resolved_cfg.api_key,
            base_url=resolved_cfg.base_url,
            reasoning_effort=resolved_cfg.reasoning_effort,
        )
        self._config = resolved

        if self._client_factory is not None:
            self._client = self._client_factory(resolved)
            return

        if resolved.provider == "ollama":
            self._client = object()
            return

        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "OpenAI client is required for LLMChatAdapter. Install with `pip install openai`."
            ) from exc

        self._client = OpenAI(api_key=resolved.api_key, base_url=resolved.base_url)

    def predict(self, request: ModelRequest) -> ModelResponse:
        self.load()
        if self._client is None or self._config is None:
            raise RuntimeError("LLMChatAdapter is not loaded.")

        task = str(request.task).strip().lower()
        if task not in {"chat", "caption"}:
            raise ValueError(f"Unsupported task for LLMChatAdapter: {request.task!r}")

        temperature = float(request.params.get("temperature", 0.2))
        max_tokens = request.params.get("max_tokens")
        max_tokens_value = int(max_tokens) if max_tokens is not None else None

        if request.messages is not None:
            messages = list(request.messages)
        else:
            system_prompt = request.params.get("system_prompt")
            use_annolid_system = bool(
                request.params.get(
                    "use_annolid_bot_system", self._use_annolid_bot_system
                )
            )
            if not system_prompt and use_annolid_system:
                system_prompt = self._resolve_annolid_system_prompt(
                    task_hint=str(request.text or "").strip()
                )
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": str(system_prompt)})

            user_text = str(request.text or "").strip() or "Describe the input."
            if task == "caption" and request.image_path:
                image_uri = _encode_image_data_uri(Path(request.image_path))
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": image_uri}},
                        ],
                    }
                )
            else:
                messages.append({"role": "user", "content": user_text})

        kwargs: Dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens_value is not None:
            kwargs["max_tokens"] = max_tokens_value
        effort = normalize_reasoning_effort(
            request.params.get("reasoning_effort") or self._config.reasoning_effort
        )
        if effort and self._config.provider not in {"ollama", "vllm", "lmstudio"}:
            kwargs["reasoning_effort"] = effort
            if effort in {"high", "xhigh"} and (
                max_tokens_value is None or max_tokens_value < 4096
            ):
                kwargs["max_tokens"] = 4096
        response_format = request.params.get("response_format")
        if isinstance(response_format, Mapping):
            kwargs["response_format"] = dict(response_format)
        extra_body = request.params.get("extra_body")
        if isinstance(extra_body, Mapping):
            kwargs["extra_body"] = dict(extra_body)

        if self._config.provider == "antigravity_cli" and self._client_factory is None:
            image_paths = (
                [str(Path(request.image_path).expanduser().resolve())]
                if request.image_path
                and Path(request.image_path).expanduser().is_file()
                else []
            )
            prompt_sections = []
            for msg in messages:
                role = str(msg.get("role") or "user").strip().lower()
                text_val = _content_to_text(msg.get("content")) or ""
                if not text_val.strip():
                    continue
                if role == "system":
                    prompt_sections.append(f"System instructions:\n{text_val.strip()}")
                else:
                    prompt_sections.append(text_val.strip())
            if image_paths:
                img_block = "\n".join(f"- {p}" for p in image_paths)
                prompt_sections.insert(
                    1
                    if prompt_sections and prompt_sections[0].startswith("System")
                    else 0,
                    "Attached image file(s) — inspect with `read_file` before answering:\n"
                    f"{img_block}",
                )
            agy_schema = request.params.get("json_schema")
            agy_timeout = float(request.params.get("timeout_seconds") or 240.0)
            agy_workdir = (
                self._workspace_override
                or getattr(self._client, "workdir", "")
                or str(Path.cwd())
            )
            agy_res = run_antigravity_cli_prompt(
                prompt="\n\n".join(prompt_sections),
                model=self._config.model,
                reasoning_effort=effort,
                cli_path=getattr(self._client, "cli_path", "")
                or self._config.base_url
                or "agy",
                workdir=agy_workdir,
                image_paths=image_paths,
                json_schema=agy_schema
                if isinstance(agy_schema, (Mapping, str))
                else None,
                timeout_seconds=agy_timeout,
            )
            text = str(agy_res.get("text") or "")
            return ModelResponse(
                task=request.task,
                output={"text": text},
                text=text,
                raw=agy_res.get("raw") or agy_res,
                meta={
                    "provider": self._config.provider,
                    "model": str(agy_res.get("model") or self._config.model),
                    "finish_reason": "stop",
                    "empty_text": not bool(text.strip()),
                    "transport": "antigravity_cli",
                    "usage": dict(agy_res.get("usage") or {}),
                    "duration_seconds": float(agy_res.get("duration_seconds") or 0.0),
                },
            )

        if self._config.provider == "ollama" and self._client_factory is None:
            result = self._create_native_ollama_chat(
                messages=messages,
                image_path=str(request.image_path or ""),
                temperature=temperature,
                max_tokens=max_tokens_value,
                extra_body=dict(extra_body) if isinstance(extra_body, Mapping) else {},
            )
            text = _extract_ollama_response_text(result)
            finish_reason = str(
                result.get("done_reason") or result.get("done") or "stop"
            )
            return ModelResponse(
                task=request.task,
                output={"text": text},
                text=text,
                raw=result,
                meta={
                    "provider": self._config.provider,
                    "model": self._config.model,
                    "finish_reason": finish_reason,
                    "empty_text": not bool(str(text or "").strip()),
                    "transport": "ollama_native_chat",
                },
            )

        result = self._client.chat.completions.create(**kwargs)
        text = _extract_completion_text(result)
        choices = _get_value(result, "choices", None) or []
        finish_reason = ""
        if choices:
            finish_reason = str(_get_value(choices[0], "finish_reason", "") or "")

        return ModelResponse(
            task=request.task,
            output={"text": text},
            text=text,
            raw=result,
            meta={
                "provider": self._config.provider,
                "model": self._config.model,
                "finish_reason": finish_reason,
                "empty_text": not bool(str(text or "").strip()),
                "transport": "openai_compat",
            },
        )

    def _create_native_ollama_chat(
        self,
        *,
        messages: list[dict[str, Any]],
        image_path: str,
        temperature: float,
        max_tokens: Optional[int],
        extra_body: Dict[str, Any],
    ) -> Dict[str, Any]:
        if self._config is None:
            raise RuntimeError("LLMChatAdapter is not loaded.")
        host = _ollama_host_from_openai_base_url(self._config.base_url)
        if not host:
            host = "http://localhost:11434"
        image_b64 = (
            _encode_image_base64(Path(image_path))
            if image_path and Path(image_path).exists()
            else ""
        )
        native_messages: list[dict[str, Any]] = []
        for message in messages:
            role = str(message.get("role") or "user").strip() or "user"
            content = message.get("content")
            if isinstance(content, list):
                text_parts = []
                has_image = False
                for item in content:
                    if not isinstance(item, Mapping):
                        continue
                    if item.get("type") == "text":
                        text_parts.append(str(item.get("text") or ""))
                    elif item.get("type") == "image_url":
                        has_image = True
                native_message: Dict[str, Any] = {
                    "role": role,
                    "content": "\n".join(part for part in text_parts if part).strip(),
                }
                if has_image and image_b64:
                    native_message["images"] = [image_b64]
                native_messages.append(native_message)
            else:
                native_messages.append({"role": role, "content": str(content or "")})

        options: Dict[str, Any] = {"temperature": float(temperature)}
        if max_tokens is not None:
            options["num_predict"] = int(max_tokens)
        payload: Dict[str, Any] = {
            "model": self._config.model,
            "messages": native_messages,
            "stream": False,
            "options": options,
        }
        if "think" in extra_body:
            payload["think"] = bool(extra_body.get("think"))
        from annolid.utils.safe_http import (
            build_http_request,
            read_bounded,
            safe_urlopen,
        )

        endpoint_url = f"{host.rstrip('/')}/api/chat"
        try:
            request = build_http_request(
                endpoint_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
                allowed_schemes=("http", "https"),
                allow_private=True,
                allow_loopback=True,
            )
        except ValueError as exc:
            raise RuntimeError(
                f"Unsupported Ollama endpoint URL: {endpoint_url!r}"
            ) from exc
        max_bytes = 32 * 1024 * 1024
        try:
            with safe_urlopen(
                request,
                timeout=120.0,
                allowed_schemes=("http", "https"),
                allow_private=True,
                allow_loopback=True,
                urlopen_func=urllib.request.urlopen,
            ) as response:
                raw = read_bounded(
                    response, max_bytes, label="Ollama native chat response"
                )
        except ValueError as exc:
            raise RuntimeError(f"Ollama native chat request blocked: {exc}") from exc
        except (OSError, urllib.error.URLError) as exc:
            raise RuntimeError(f"Ollama native chat request failed: {exc}") from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Ollama native chat response invalid: {exc}") from exc

    def _resolve_annolid_system_prompt(self, *, task_hint: str = "") -> str:
        cached = str(self._annolid_system_prompt_cache or "").strip()
        if cached:
            return cached
        try:
            from annolid.core.agent.context import AgentContextBuilder
            from annolid.core.agent.utils import get_agent_workspace_path

            workspace = get_agent_workspace_path(self._workspace_override)
            builder = AgentContextBuilder(Path(workspace))
            prompt = str(
                builder.build_system_prompt(
                    task_hint=task_hint or "Vision-language classification request.",
                )
                or ""
            ).strip()
            if prompt:
                self._annolid_system_prompt_cache = prompt
            return prompt
        except Exception:
            return ""

    def close(self) -> None:
        self._client = None
        self._config = None
        self._annolid_system_prompt_cache = None
