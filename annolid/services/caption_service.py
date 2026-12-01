"""Framework-agnostic services for caption generation, improvement, vision, and media.

Provides multi-provider vision/text execution (Ollama, OpenAI-compatible,
Anthropic, Gemini, OpenAI Codex, Codex CLI), image generation helpers, and
caption text utilities without importing Qt or eager optional ML/SDK packages.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import importlib
import logging
import mimetypes
import os
import re
import tempfile
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

from annolid.utils.llm_provider_catalog import is_loopback_base_url
from annolid.utils.llm_settings import (
    ensure_provider_env,
    has_provider_api_key,
    provider_definitions,
    provider_kind,
    resolve_llm_config,
)

logger = logging.getLogger(__name__)

MAX_CAPTION_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MiB per image
DEFAULT_CAPTION_TIMEOUT_SECONDS = 120.0
DEFAULT_DESCRIBE_PROMPT = "Describe this image in detail."
DEFAULT_IMPROVE_PROMPT_TEMPLATE = (
    "Improve and refine the following image caption for clarity, accuracy, "
    "and conciseness while preserving factual details. Return only the improved "
    "caption text without extra preamble.\n\nOriginal caption:\n{caption}"
)
CAPTION_IMPROVE_PRESETS: Dict[str, str] = {
    "refine": (
        "Improve and refine the following image caption for clarity, accuracy, "
        "and conciseness while preserving factual details."
    ),
    "concise": (
        "Rewrite the following image caption to be concise (1-2 clear sentences) "
        "while preserving the essential observable facts."
    ),
    "detailed": (
        "Expand the following image caption with concrete, observable visual details "
        "relevant to the image without inventing unseen facts."
    ),
    "grammar": (
        "Fix grammar, spelling, and punctuation in the following caption while "
        "preserving its original meaning and terminology."
    ),
}

_RICH_MARKUP_RE = re.compile(
    r"(?:^#{1,6}\s|\*\*|__|~~|`|```|^\s*[-*+]\s|^\s*\d+[.)]\s|^\s*>|"
    r"\[[^\]]+\]\([^)]+\)|(?<!\\)\$[^\n$]+\$|(?<!\\)\\\(|(?<!\\)\\\[|\$\$)",
    re.MULTILINE,
)
_OLLAMA_ENV_LOCK = threading.Lock()


class CaptionCancelledError(RuntimeError):
    """Raised when an active caption task is cancelled by the user."""


@dataclass(frozen=True)
class CaptionStats:
    """Lightweight summary metrics for a caption string."""

    chars: int
    words: int
    lines: int
    has_rich_markup: bool


def sanitize_caption_text(text: Optional[str]) -> str:
    """Normalize line endings and strip Qt object-replacement characters."""
    if not text:
        return ""
    cleaned = str(text).replace("\r\n", "\n").replace("\r", "\n")
    # QTextEdit represents inline <img> (e.g. rendered LaTeX) as U+FFFC in toPlainText().
    cleaned = cleaned.replace("\ufffc", "")
    return cleaned


def has_rich_markup(text: Optional[str]) -> bool:
    """Return True when ``text`` contains Markdown or LaTeX syntax."""
    if not text:
        return False
    return bool(_RICH_MARKUP_RE.search(str(text)))


def compute_caption_stats(text: Optional[str]) -> CaptionStats:
    """Compute character, word, line, and markup statistics for ``text``."""
    cleaned = sanitize_caption_text(text)
    stripped = cleaned.strip()
    words = len(stripped.split()) if stripped else 0
    lines = len(cleaned.splitlines()) if stripped else 0
    return CaptionStats(
        chars=len(cleaned),
        words=words,
        lines=lines,
        has_rich_markup=has_rich_markup(cleaned),
    )


def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CaptionCancelledError("Cancelled by user.")


def _validate_http_url(
    raw_url: str, *, label: str, allow_bare_host: bool = False
) -> str:
    """Validate that a configured provider endpoint uses http:// or https://."""
    candidate = str(raw_url or "").strip()
    if not candidate:
        return ""
    if allow_bare_host and "://" not in candidate:
        candidate = f"http://{candidate}"
    parsed = urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Invalid {label} URL {raw_url!r}: only http:// and https:// endpoints are allowed."
        )
    return candidate


def _normalize_timeout(timeout_s: Optional[float]) -> float:
    if timeout_s is None:
        return DEFAULT_CAPTION_TIMEOUT_SECONDS
    value = float(timeout_s)
    if value <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s!r}")
    return value


def is_caption_provider_ready(
    settings: Mapping[str, Any], provider: str
) -> Tuple[bool, str]:
    """Check whether ``provider`` has the credentials needed to run."""
    provider_key = str(provider or "").strip().lower()
    if not provider_key:
        return False, "No provider selected."
    kind = provider_kind(dict(settings), provider_key)
    if kind in {"openai_compat", "anthropic", "gemini"} and not has_provider_api_key(
        dict(settings), provider_key
    ):
        if kind == "openai_compat":
            provider_cfg = settings.get(provider_key, {}) or {}
            provider_def = (settings.get("provider_definitions", {}) or {}).get(
                provider_key, {}
            ) or {}
            base_url = str(
                provider_cfg.get("base_url")
                or provider_def.get("base_url_default")
                or ""
            ).strip()
            if is_loopback_base_url(base_url):
                return True, ""
        return False, f"API key required for {provider_key}."
    return True, ""


def _resolve_provider_api_key(
    settings: Mapping[str, Any],
    provider_key: str,
    fallback_envs: Sequence[str] = (),
) -> str:
    provider_block = dict(settings.get(provider_key, {}) or {})
    api_key = str(provider_block.get("api_key") or "").strip()
    if api_key:
        return api_key

    defs = provider_definitions(dict(settings))
    spec = defs.get(provider_key, {}) or {}
    raw_env_keys = spec.get("api_key_env") or spec.get("env_keys") or []
    if isinstance(raw_env_keys, str):
        env_candidates = [raw_env_keys]
    elif isinstance(raw_env_keys, list):
        env_candidates = [str(k).strip() for k in raw_env_keys if str(k).strip()]
    else:
        env_candidates = []

    for env_name in fallback_envs:
        if env_name and env_name not in env_candidates:
            env_candidates.append(env_name)

    for env_name in env_candidates:
        val = str(os.getenv(env_name) or "").strip()
        if val:
            return val
    return ""


def _resolve_provider_base_url(
    settings: Mapping[str, Any],
    provider_key: str,
) -> str:
    provider_block = dict(settings.get(provider_key, {}) or {})
    base_url = str(provider_block.get("base_url") or "").strip()
    if base_url:
        return base_url
    defs = provider_definitions(dict(settings))
    spec = defs.get(provider_key, {}) or {}
    env_name = str(spec.get("base_url_env") or "").strip()
    if env_name:
        env_val = str(os.getenv(env_name) or "").strip()
        if env_val:
            return env_val
    return str(spec.get("base_url_default") or "").strip()


def _detect_image_mime_from_bytes(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"BM"):
        return "image/bmp"
    return "image/jpeg"


def _load_image_bytes_and_mime(image_item: str) -> Optional[Tuple[bytes, str]]:
    """Load an image from either a file path or a base64-encoded image string."""
    item = str(image_item or "").strip()
    if not item:
        return None

    # Data URI case
    if item.startswith("data:image/") and ";base64," in item:
        header, b64_payload = item.split(";base64,", 1)
        mime = header[5:].strip().lower() or "image/png"
        try:
            raw = base64.b64decode(b64_payload, validate=False)
        except Exception as exc:
            raise ValueError(f"Invalid base64 image data URI: {exc}") from exc
        if len(raw) > MAX_CAPTION_IMAGE_BYTES:
            limit_mib = MAX_CAPTION_IMAGE_BYTES // (1024 * 1024)
            raise ValueError(
                f"Image attachment exceeds the {limit_mib} MiB model-call limit."
            )
        return raw, mime

    # File path case
    try:
        exists_on_disk = len(item) < 4096 and os.path.exists(item)
    except OSError:
        exists_on_disk = False

    if exists_on_disk:
        mime, _ = mimetypes.guess_type(item)
        with open(item, "rb") as fh:
            raw = fh.read(MAX_CAPTION_IMAGE_BYTES + 1)
        if len(raw) > MAX_CAPTION_IMAGE_BYTES:
            limit_mib = MAX_CAPTION_IMAGE_BYTES // (1024 * 1024)
            raise ValueError(
                f"Image attachment exceeds the {limit_mib} MiB model-call limit."
            )
        resolved_mime = (
            mime
            if mime and mime.startswith("image/")
            else _detect_image_mime_from_bytes(raw)
        )
        return raw, resolved_mime

    # Raw base64 string case (e.g., in-memory frames from BehaviorTimelineTask)
    if len(item) >= 64 and os.sep not in item[:64]:
        try:
            raw = base64.b64decode(item, validate=True)
        except Exception:
            return None
        if len(raw) > MAX_CAPTION_IMAGE_BYTES:
            limit_mib = MAX_CAPTION_IMAGE_BYTES // (1024 * 1024)
            raise ValueError(
                f"Image attachment exceeds the {limit_mib} MiB model-call limit."
            )
        return raw, _detect_image_mime_from_bytes(raw)

    return None


def _to_data_url(image_item: str) -> Optional[str]:
    loaded = _load_image_bytes_and_mime(image_item)
    if loaded is None:
        return None
    raw, mime = loaded
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _extract_ollama_part_text(part: Any) -> Tuple[str, Optional[str]]:
    """Normalize dict or Pydantic response chunk from ollama.chat."""
    if not isinstance(part, Mapping) and callable(getattr(part, "model_dump", None)):
        part = part.model_dump()
    if isinstance(part, Mapping):
        if part.get("error"):
            return "", str(part["error"])
        message = part.get("message")
        if isinstance(message, Mapping):
            return str(message.get("content") or ""), None
        content = getattr(message, "content", None)
        if content is not None:
            return str(content), None
        return str(part.get("response") or ""), None
    message = getattr(part, "message", None)
    if message is not None:
        return str(getattr(message, "content", "") or ""), None
    return "", None


def _run_ollama_vision_prompt(
    *,
    prompt: str,
    image_items: Sequence[str],
    model: str,
    settings: Mapping[str, Any],
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    ollama_module: Any = None,
    stream: bool = True,
    timeout_s: Optional[float] = None,
) -> str:
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    if ollama_module is None:
        try:
            ollama_module = importlib.import_module("ollama")
        except ImportError as exc:
            raise ImportError(
                "The python 'ollama' package is not installed. "
                "Install it with `pip install ollama`."
            ) from exc

    raw_host = str((settings.get("ollama", {}) or {}).get("host") or "").strip()
    host = (
        _validate_http_url(raw_host, label="Ollama host", allow_bare_host=True)
        if raw_host
        else ""
    )
    client_cls = getattr(ollama_module, "Client", None)
    use_scoped_client = callable(client_cls)

    user_message: Dict[str, Any] = {"role": "user", "content": prompt}
    valid_images: List[str] = []
    for item in image_items:
        text_item = str(item or "").strip()
        if not text_item:
            continue
        # Pass existing file paths or raw base64 directly to Ollama.
        try:
            is_file = len(text_item) < 4096 and os.path.exists(text_item)
        except OSError:
            is_file = False
        if is_file:
            valid_images.append(text_item)
        elif len(text_item) >= 64:
            # Strip data URI header if present.
            if text_item.startswith("data:image/") and ";base64," in text_item:
                valid_images.append(text_item.split(";base64,", 1)[1])
            else:
                valid_images.append(text_item)
    if valid_images:
        user_message["images"] = valid_images

    chat_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [user_message],
    }
    if stream:
        chat_kwargs["stream"] = True

    def _invoke_chat() -> Any:
        if use_scoped_client:
            effective_host = _validate_http_url(
                host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434",
                label="Ollama host",
                allow_bare_host=True,
            )
            try:
                client = client_cls(host=effective_host, timeout=effective_timeout)
            except TypeError:
                client = client_cls(host=effective_host)
            return client.chat(**chat_kwargs)

        # Fallback for custom/mock modules without Client: protect env mutation.
        with _OLLAMA_ENV_LOCK:
            prev_present = "OLLAMA_HOST" in os.environ
            prev_value = os.environ.get("OLLAMA_HOST")
            try:
                if host:
                    os.environ["OLLAMA_HOST"] = host
                return ollama_module.chat(**chat_kwargs)
            finally:
                if prev_present and prev_value is not None:
                    os.environ["OLLAMA_HOST"] = prev_value
                else:
                    os.environ.pop("OLLAMA_HOST", None)

    response = _invoke_chat()

    # Non-streaming response (dict or single Pydantic ChatResponse object)
    if isinstance(response, Mapping) or (
        hasattr(response, "message") and not hasattr(response, "__iter__")
    ):
        text, err = _extract_ollama_part_text(response)
        if err:
            raise RuntimeError(err)
        cleaned = text.strip()
        if not cleaned:
            raise ValueError(
                "Unexpected response format: 'message' or 'content' missing."
            )
        return cleaned

    chunks: List[str] = []
    for part in response:
        _check_cancelled(cancel_event)
        chunk, err = _extract_ollama_part_text(part)
        if err:
            raise RuntimeError(err)
        if chunk:
            chunks.append(chunk)
            if callable(on_chunk):
                on_chunk(chunk)

    _check_cancelled(cancel_event)
    merged = "".join(chunks).strip()
    if not merged:
        raise RuntimeError("No response received from Ollama.")
    return merged


def _extract_delta_text(content: Any) -> str:
    if not content:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: List[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, Mapping):
                val = item.get("text") or item.get("content") or ""
                if val:
                    pieces.append(str(val))
            else:
                val = getattr(item, "text", None) or getattr(item, "content", None)
                if val:
                    pieces.append(str(val))
        return "".join(pieces)
    return str(content)


def _run_openai_compat_vision_prompt(
    *,
    prompt: str,
    image_items: Sequence[str],
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    stream: bool = True,
    timeout_s: Optional[float] = None,
) -> str:
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for this provider. "
            "Install it with `pip install openai`."
        ) from exc

    provider_key = str(provider or "openai").strip().lower()
    api_key = _resolve_provider_api_key(
        settings,
        provider_key,
        fallback_envs=("OPENAI_API_KEY",) if provider_key == "openai" else (),
    )
    raw_base_url = _resolve_provider_base_url(settings, provider_key)
    base_url = (
        _validate_http_url(raw_base_url, label=f"{provider_key} base_url")
        if raw_base_url
        else ""
    )
    if not api_key and not is_loopback_base_url(base_url):
        raise ValueError(
            f"API key is missing for provider '{provider_key}'. "
            "Add it in AI Model Settings."
        )

    client_kwargs: Dict[str, Any] = {
        "api_key": api_key or "local-no-key",
        "timeout": effective_timeout,
    }
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for item in image_items:
        data_url = _to_data_url(item)
        if data_url:
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                }
            )

    user_content: Any = content_parts if len(content_parts) > 1 else prompt
    messages = [{"role": "user", "content": user_content}]

    if stream:
        try:
            response_stream = client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
            )
            chunks: List[str] = []
            for event in response_stream:
                _check_cancelled(cancel_event)
                choices = getattr(event, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                piece = _extract_delta_text(getattr(delta, "content", None))
                if piece:
                    chunks.append(piece)
                    if callable(on_chunk):
                        on_chunk(piece)
            _check_cancelled(cancel_event)
            merged = "".join(chunks).strip()
            if merged:
                return merged
        except CaptionCancelledError:
            raise
        except Exception as exc:
            logger.debug(
                "Streaming OpenAI-compat vision call fell back to non-streaming: %s",
                exc,
            )

    _check_cancelled(cancel_event)
    result = client.chat.completions.create(
        model=model,
        messages=messages,
    )
    choices = getattr(result, "choices", None) or []
    if not choices:
        raise RuntimeError(f"No choices returned from {provider_key}:{model}.")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, list):
        parts = [
            str(p.get("text", "") if isinstance(p, Mapping) else getattr(p, "text", ""))
            for p in content
        ]
        text = "".join(parts).strip()
    else:
        text = str(content or "").strip()
    if not text:
        raise RuntimeError(f"Empty response from {provider_key}:{model}.")
    if callable(on_chunk):
        on_chunk(text)
    return text


def _run_anthropic_vision_prompt(
    *,
    prompt: str,
    image_items: Sequence[str],
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    max_tokens: int = 2048,
    timeout_s: Optional[float] = None,
) -> str:
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    try:
        import anthropic  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for Anthropic providers. "
            "Install it with `pip install anthropic`."
        ) from exc

    provider_key = str(provider or "anthropic").strip().lower()
    api_key = _resolve_provider_api_key(
        settings, provider_key, fallback_envs=("ANTHROPIC_API_KEY",)
    )
    if not api_key:
        raise ValueError("Anthropic API key is missing. Add it in AI Model Settings.")

    client_kwargs: Dict[str, Any] = {
        "api_key": api_key,
        "timeout": effective_timeout,
    }
    raw_base_url = _resolve_provider_base_url(settings, provider_key)
    base_url = (
        _validate_http_url(raw_base_url, label=f"{provider_key} base_url")
        if raw_base_url
        else ""
    )
    if base_url and base_url.rstrip("/") != "https://api.anthropic.com":
        client_kwargs["base_url"] = base_url
    client = anthropic.Anthropic(**client_kwargs)

    content_blocks: List[Dict[str, Any]] = []
    for item in image_items:
        loaded = _load_image_bytes_and_mime(item)
        if loaded is not None:
            raw, mime = loaded
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": base64.b64encode(raw).decode("ascii"),
                    },
                }
            )
    content_blocks.append({"type": "text", "text": prompt})

    stream_ctx = getattr(client.messages, "stream", None)
    if callable(stream_ctx):
        chunks: List[str] = []
        with stream_ctx(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": content_blocks}],
        ) as stream:
            for text_delta in getattr(stream, "text_stream", ()):
                _check_cancelled(cancel_event)
                if text_delta:
                    piece = str(text_delta)
                    chunks.append(piece)
                    if callable(on_chunk):
                        on_chunk(piece)
        _check_cancelled(cancel_event)
        merged = "".join(chunks).strip()
        if merged:
            return merged

    _check_cancelled(cancel_event)
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": content_blocks}],
    )
    text_parts: List[str] = []
    for block in getattr(response, "content", None) or []:
        block_text = getattr(block, "text", None)
        if block_text:
            text_parts.append(str(block_text))
    merged = "".join(text_parts).strip()
    if not merged:
        raise RuntimeError(f"Empty response from Anthropic model '{model}'.")
    if callable(on_chunk):
        on_chunk(merged)
    return merged


def _run_gemini_vision_prompt(
    *,
    prompt: str,
    image_items: Sequence[str],
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_s: Optional[float] = None,
) -> str:
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    provider_key = str(provider or "gemini").strip().lower()
    api_key = _resolve_provider_api_key(
        settings,
        provider_key,
        fallback_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    if not api_key:
        raise ValueError("Gemini API key is missing. Add it in AI Model Settings.")

    loaded_images: List[Tuple[bytes, str]] = []
    for item in image_items:
        loaded = _load_image_bytes_and_mime(item)
        if loaded is not None:
            loaded_images.append(loaded)

    # Prefer modern google-genai SDK when installed.
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        try:
            client = genai.Client(
                api_key=api_key,
                http_options={"timeout": int(effective_timeout * 1000)},
            )
        except TypeError:
            client = genai.Client(api_key=api_key)
        parts: List[Any] = []
        for raw, mime in loaded_images:
            if hasattr(types, "Part") and hasattr(types.Part, "from_bytes"):
                parts.append(types.Part.from_bytes(data=raw, mime_type=mime))
            else:
                parts.append({"mime_type": mime, "data": raw})
        if hasattr(types, "Part") and hasattr(types.Part, "from_text"):
            parts.append(types.Part.from_text(text=prompt))
        else:
            parts.append({"text": prompt})

        contents = (
            [types.Content(role="user", parts=parts)]
            if hasattr(types, "Content")
            else [{"role": "user", "parts": parts}]
        )

        stream_fn = getattr(client.models, "generate_content_stream", None)
        if callable(stream_fn):
            chunks: List[str] = []
            for chunk in stream_fn(model=model, contents=contents):
                _check_cancelled(cancel_event)
                piece = str(getattr(chunk, "text", "") or "")
                if piece:
                    chunks.append(piece)
                    if callable(on_chunk):
                        on_chunk(piece)
            _check_cancelled(cancel_event)
            merged = "".join(chunks).strip()
            if merged:
                return merged

        _check_cancelled(cancel_event)
        result = client.models.generate_content(model=model, contents=contents)
        merged = str(getattr(result, "text", "") or "").strip()
        if not merged:
            raise RuntimeError(f"Empty response from Gemini model '{model}'.")
        if callable(on_chunk):
            on_chunk(merged)
        return merged
    except ImportError:
        pass

    # Fallback to legacy google-generativeai SDK.
    try:
        import google.generativeai as legacy_genai  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Gemini requires either 'google-genai' or 'google-generativeai'. "
            "Install with `pip install google-genai`."
        ) from exc

    legacy_genai.configure(api_key=api_key)
    gm = legacy_genai.GenerativeModel(model or "gemini-2.5-flash")
    content_input: Any = (
        [prompt, *[{"mime_type": mime, "data": raw} for raw, mime in loaded_images]]
        if loaded_images
        else prompt
    )
    response = gm.generate_content(content_input, stream=True)
    chunks = []
    for chunk in response:
        _check_cancelled(cancel_event)
        piece = str(getattr(chunk, "text", "") or "")
        if piece:
            chunks.append(piece)
            if callable(on_chunk):
                on_chunk(piece)
    _check_cancelled(cancel_event)
    merged = "".join(chunks).strip()
    if not merged:
        raise RuntimeError(f"Empty response from Gemini model '{model}'.")
    return merged


def run_vision_text_prompt(
    *,
    prompt: str,
    image_items: Sequence[str] = (),
    provider: str = "ollama",
    model: str = "llama3.2-vision:latest",
    settings: Optional[Mapping[str, Any]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    ollama_module: Any = None,
    stream: bool = True,
    timeout_s: Optional[float] = None,
) -> str:
    """Execute a multimodal/text prompt against any configured Annolid provider."""
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    cfg = dict(settings or {})
    provider_key = str(provider or "ollama").strip().lower()
    kind = provider_kind(cfg, provider_key)

    if kind == "ollama":
        return _run_ollama_vision_prompt(
            prompt=prompt,
            image_items=image_items,
            model=model,
            settings=cfg,
            on_chunk=on_chunk,
            cancel_event=cancel_event,
            ollama_module=ollama_module,
            stream=stream,
            timeout_s=effective_timeout,
        )
    if kind == "openai_compat":
        return _run_openai_compat_vision_prompt(
            prompt=prompt,
            image_items=image_items,
            provider=provider_key,
            model=model,
            settings=cfg,
            on_chunk=on_chunk,
            cancel_event=cancel_event,
            stream=stream,
            timeout_s=effective_timeout,
        )
    if kind == "anthropic":
        return _run_anthropic_vision_prompt(
            prompt=prompt,
            image_items=image_items,
            provider=provider_key,
            model=model,
            settings=cfg,
            on_chunk=on_chunk,
            cancel_event=cancel_event,
            timeout_s=effective_timeout,
        )
    if kind == "gemini":
        return _run_gemini_vision_prompt(
            prompt=prompt,
            image_items=image_items,
            provider=provider_key,
            model=model,
            settings=cfg,
            on_chunk=on_chunk,
            cancel_event=cancel_event,
            timeout_s=effective_timeout,
        )
    if kind in {"openai_codex", "codex_cli"}:
        from annolid.services.chat_provider_runtime import run_chat_openai

        first_image = next((str(p) for p in image_items if str(p or "").strip()), "")
        _, text = run_chat_openai(
            prompt=prompt,
            image_path=first_image,
            model=model,
            provider_name=provider_key,
            settings=cfg,
            load_history_messages=lambda: [],
            timeout_s=effective_timeout,
        )
        cleaned = str(text or "").strip()
        if not cleaned:
            raise RuntimeError(f"Empty response from {provider_key}:{model}.")
        if callable(on_chunk):
            on_chunk(cleaned)
        return cleaned

    raise ValueError(f"Unsupported caption provider '{provider_key}'.")


def describe_image_with_provider(
    *,
    image_path: str,
    prompt: str = DEFAULT_DESCRIBE_PROMPT,
    provider: str = "ollama",
    model: str = "llama3.2-vision:latest",
    settings: Optional[Mapping[str, Any]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    ollama_module: Any = None,
    timeout_s: Optional[float] = None,
) -> str:
    """Generate a description for a single image using the active provider."""
    if not image_path or not os.path.exists(image_path):
        raise ValueError("No valid image file was provided for description.")
    return run_vision_text_prompt(
        prompt=prompt or DEFAULT_DESCRIBE_PROMPT,
        image_items=[image_path],
        provider=provider,
        model=model,
        settings=settings,
        on_chunk=on_chunk,
        cancel_event=cancel_event,
        ollama_module=ollama_module,
        stream=True,
        timeout_s=timeout_s,
    )


def improve_caption_with_provider(
    *,
    current_caption: str,
    image_path: Optional[str] = None,
    instruction: Optional[str] = None,
    provider: str = "ollama",
    model: str = "llama3.2-vision:latest",
    settings: Optional[Mapping[str, Any]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    ollama_module: Any = None,
    timeout_s: Optional[float] = None,
) -> str:
    """Refine an existing caption, optionally grounded on an image."""
    cleaned_caption = sanitize_caption_text(current_caption).strip()
    if not cleaned_caption:
        raise ValueError("Caption is empty. Nothing to improve.")

    if instruction and instruction.strip():
        resolved_instruction = CAPTION_IMPROVE_PRESETS.get(
            instruction.strip().lower(), instruction.strip()
        )
        prompt = (
            f"{resolved_instruction}\n"
            "Return only the revised caption text without extra preamble.\n\n"
            f"Original caption:\n{cleaned_caption}"
        )
    else:
        prompt = DEFAULT_IMPROVE_PROMPT_TEMPLATE.format(caption=cleaned_caption)

    images = [image_path] if image_path and os.path.exists(image_path) else []
    return run_vision_text_prompt(
        prompt=prompt,
        image_items=images,
        provider=provider,
        model=model,
        settings=settings,
        on_chunk=on_chunk,
        cancel_event=cancel_event,
        ollama_module=ollama_module,
        stream=True,
        timeout_s=timeout_s,
    )


def describe_behavior_frames_with_provider(
    *,
    image_items: Sequence[str],
    prompt: str,
    provider: str = "ollama",
    model: str = "qwen3-vl",
    settings: Optional[Mapping[str, Any]] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    ollama_module: Any = None,
    stream: bool = True,
    timeout_s: Optional[float] = None,
) -> str:
    """Describe one or more behavior frames across any supported provider."""
    valid_items = [str(item) for item in image_items if str(item or "").strip()]
    if not valid_items:
        raise ValueError("No images were provided for behavior description.")
    return run_vision_text_prompt(
        prompt=prompt,
        image_items=valid_items,
        provider=provider,
        model=model,
        settings=settings,
        on_chunk=on_chunk,
        cancel_event=cancel_event,
        ollama_module=ollama_module,
        stream=bool(stream),
        timeout_s=timeout_s,
    )


def generate_image_with_gemini(
    *,
    prompt: str,
    model: str,
    settings: Optional[Mapping[str, Any]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_s: Optional[float] = None,
) -> Tuple[str, str]:
    """Generate an image using Gemini and return ``(image_path, summary)``."""
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'google-genai' package is not installed. "
            "Install it with `pip install google-genai`."
        ) from exc

    cfg = dict(settings or {})
    config = resolve_llm_config(provider="gemini", model=model, persist=False)
    ensure_provider_env(config)
    api_key = config.api_key or _resolve_provider_api_key(
        cfg, "gemini", fallback_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )
    if not api_key:
        raise ValueError("Gemini API key is missing. Add it in AI Model Settings.")

    try:
        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": int(effective_timeout * 1000)},
        )
    except TypeError:
        client = genai.Client(api_key=api_key)
    contents = (
        [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt)],
            )
        ]
        if hasattr(types, "Content")
        else [{"role": "user", "parts": [{"text": prompt}]}]
    )

    image_config_cls = getattr(types, "ImageConfig", None)
    image_config = image_config_cls(image_size="1K") if image_config_cls else None

    generate_config_cls = getattr(types, "GenerateContentConfig", None)
    if generate_config_cls is not None:
        if image_config is not None:
            config_args: Any = generate_config_cls(
                response_modalities=["IMAGE", "TEXT"],
                image_config=image_config,
            )
        else:
            config_args = generate_config_cls(response_modalities=["IMAGE", "TEXT"])
    else:
        config_args = {"response_modalities": ["IMAGE", "TEXT"]}
        if image_config is not None:
            config_args["image_config"] = image_config

    text_chunks: List[str] = []
    image_path = ""
    previous_paths: List[str] = []

    stream = client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=config_args,
    )

    try:
        for chunk in stream:
            _check_cancelled(cancel_event)
            parts = None
            try:
                candidate = chunk.candidates[0]
                parts = getattr(candidate.content, "parts", None)
            except (AttributeError, IndexError, TypeError):
                parts = None

            if parts:
                for part in parts:
                    text_part = getattr(part, "text", None)
                    if text_part:
                        text_chunks.append(str(text_part))

                    inline = getattr(part, "inline_data", None)
                    if not inline or not getattr(inline, "data", None):
                        continue

                    data_buffer = inline.data
                    if isinstance(data_buffer, bytes):
                        try:
                            data_bytes = base64.b64decode(data_buffer, validate=True)
                        except Exception:
                            data_bytes = data_buffer
                    elif isinstance(data_buffer, str):
                        try:
                            data_bytes = base64.b64decode(data_buffer, validate=True)
                        except Exception:
                            data_bytes = data_buffer.encode("utf-8")
                    else:
                        data_bytes = bytes(data_buffer)

                    mime_type = getattr(inline, "mime_type", None) or "image/png"
                    suffix = mimetypes.guess_extension(mime_type) or ".png"
                    with tempfile.NamedTemporaryFile(
                        prefix="annolid_gemini_",
                        suffix=suffix,
                        delete=False,
                    ) as tmp:
                        tmp.write(data_bytes)
                        new_path = tmp.name
                    if image_path:
                        previous_paths.append(image_path)
                    image_path = new_path
            elif getattr(chunk, "text", None):
                # Only read chunk.text when candidate parts were unavailable to avoid duplication.
                text_chunks.append(str(chunk.text))
    except Exception:
        if image_path:
            previous_paths.append(image_path)
        for stale in previous_paths:
            try:
                os.remove(stale)
            except OSError:
                pass
        raise
    else:
        for stale in previous_paths:
            try:
                os.remove(stale)
            except OSError:
                pass

    summary = "\n".join(chunk for chunk in text_chunks if chunk).strip()
    if not image_path:
        raise RuntimeError(summary or "Gemini did not return image data.")
    return image_path, summary


def _extract_b64_from_image_item(item: Any) -> Optional[str]:
    if isinstance(item, Mapping):
        return item.get("b64_json") or item.get("b64")
    return getattr(item, "b64_json", None) or getattr(item, "b64", None)


def generate_image_with_openai(
    *,
    prompt: str,
    model: str,
    settings: Optional[Mapping[str, Any]] = None,
    cancel_event: Optional[threading.Event] = None,
    timeout_s: Optional[float] = None,
) -> Tuple[str, str]:
    """Generate an image using OpenAI Responses or Images API."""
    _check_cancelled(cancel_event)
    effective_timeout = _normalize_timeout(timeout_s)
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for GPT image generation. "
            "Install it with `pip install openai`."
        ) from exc

    cfg = dict(settings or {})
    api_key = _resolve_provider_api_key(
        cfg, "openai", fallback_envs=("OPENAI_API_KEY",)
    )
    if not api_key:
        raise ValueError("OpenAI API key is missing. Add it in AI Model Settings.")

    client_kwargs: Dict[str, Any] = {
        "api_key": api_key,
        "timeout": effective_timeout,
    }
    raw_base_url = _resolve_provider_base_url(cfg, "openai")
    base_url = (
        _validate_http_url(raw_base_url, label="openai base_url")
        if raw_base_url
        else ""
    )
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    has_responses = hasattr(client, "responses") and callable(
        getattr(client.responses, "create", None)
    )

    image_b64: Optional[str] = None
    summary = ""

    # Use Responses API for multimodal GPT models; use Images API directly for dedicated image models.
    model_lower = str(model or "").lower()
    prefer_images_api = model_lower.startswith(("dall-e", "gpt-image"))

    if has_responses and not prefer_images_api:
        response = client.responses.create(
            model=model,
            input=prompt,
            tools=[{"type": "image_generation"}],
        )
        outputs = (
            getattr(response, "output", None)
            or getattr(response, "outputs", None)
            or []
        )
        text_chunks: List[str] = []
        for item in outputs:
            item_type = getattr(item, "type", None) or (
                item.get("type") if isinstance(item, Mapping) else None
            )
            if item_type == "message":
                text = getattr(item, "content", None)
                if isinstance(text, str):
                    text_chunks.append(text)
            elif item_type == "image_generation_call":
                result = getattr(item, "result", None)
                if isinstance(result, list) and result:
                    result = result[0]
                if isinstance(result, str):
                    image_b64 = result
        summary = getattr(response, "output_text", "") or "\n".join(text_chunks)
    else:
        images_api = getattr(client, "images", None)
        if images_api and hasattr(images_api, "generate"):
            gen_kwargs: Dict[str, Any] = {"model": model, "prompt": prompt}
            if model_lower.startswith("dall-e"):
                gen_kwargs["response_format"] = "b64_json"
            image_response = images_api.generate(**gen_kwargs)
            data = getattr(image_response, "data", None) or (
                image_response.get("data", [])
                if isinstance(image_response, Mapping)
                else []
            )
            if data:
                image_b64 = _extract_b64_from_image_item(data[0])
                revised = getattr(data[0], "revised_prompt", None) or (
                    data[0].get("revised_prompt")
                    if isinstance(data[0], Mapping)
                    else None
                )
                if revised:
                    summary = str(revised)
        else:
            raise AttributeError(
                "OpenAI image generation is not supported by the installed SDK."
            )

    _check_cancelled(cancel_event)
    if not image_b64:
        raise RuntimeError("OpenAI did not return image data.")

    image_bytes = base64.b64decode(image_b64)
    if not image_bytes:
        raise RuntimeError("OpenAI returned empty image data.")
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            prefix="annolid_openai_",
            suffix=".png",
            delete=False,
        ) as tmp:
            tmp_path = tmp.name
            tmp.write(image_bytes)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return tmp_path, summary.strip()


__all__ = [
    "CAPTION_IMPROVE_PRESETS",
    "CaptionCancelledError",
    "CaptionStats",
    "DEFAULT_CAPTION_TIMEOUT_SECONDS",
    "DEFAULT_DESCRIBE_PROMPT",
    "DEFAULT_IMPROVE_PROMPT_TEMPLATE",
    "MAX_CAPTION_IMAGE_BYTES",
    "compute_caption_stats",
    "describe_behavior_frames_with_provider",
    "describe_image_with_provider",
    "generate_image_with_gemini",
    "generate_image_with_openai",
    "has_rich_markup",
    "improve_caption_with_provider",
    "is_caption_provider_ready",
    "run_vision_text_prompt",
    "sanitize_caption_text",
]
