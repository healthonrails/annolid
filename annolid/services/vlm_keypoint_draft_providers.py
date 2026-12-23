"""Pricing and multi-provider VLM invocation helpers for VLM Keypoint Draft."""

from __future__ import annotations

import base64
import json
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from annolid.services.vlm_keypoint_draft_types import (
    DEFAULT_VLM_TIMEOUT_SECONDS,
    DraftCostSummary,
    FrameKeypointDraft,
    VLMCallUsage,
    VLMModelSpec,
    _check_cancelled,
)
from annolid.utils.llm_settings import (
    load_llm_settings,
    normalize_reasoning_effort,
    provider_kind,
    resolve_llm_config,
)

logger = logging.getLogger(__name__)

# Approximate published API pricing in USD per 1M tokens (input_usd, output_usd).
# Used for transparent cost tracking; callers can pass custom overrides or
# configure ~/.annolid/vlm_pricing.json.
MODEL_PRICING_PER_1M_TOKENS: Dict[str, Tuple[float, float]] = {
    "gemini-4-neon": (2.50, 15.00),
    "gemini-4-carbon": (0.50, 3.00),
    "gemini-3": (2.00, 12.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gpt-6": (2.50, 15.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-opus": (15.00, 75.00),
    "claude-sonnet": (3.00, 15.00),
    "claude-fable": (15.00, 75.00),
    "claude-haiku": (0.80, 4.00),
    "gemma": (0.15, 0.40),
    "qwen": (0.20, 0.60),
}

# ---------------------------------------------------------------------------
# Cost estimation & multi-provider VLM invocation
# ---------------------------------------------------------------------------


def load_user_pricing_overrides(
    path: Optional[str | Path] = None,
) -> Dict[str, Tuple[float, float]]:
    """Load optional per-model USD/1M-token pricing overrides from ``~/.annolid/vlm_pricing.json``."""
    target = (
        Path(path).expanduser()
        if path is not None
        else Path.home() / ".annolid" / "vlm_pricing.json"
    )
    if not target.is_file():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not parse user VLM pricing overrides %s: %s", target, exc)
        return {}
    if not isinstance(raw, Mapping):
        return {}
    out: Dict[str, Tuple[float, float]] = {}
    for key, val in raw.items():
        clean_key = str(key or "").strip().lower()
        if not clean_key:
            continue
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            try:
                in_r, out_r = float(val[0]), float(val[1])
                if (
                    math.isfinite(in_r)
                    and math.isfinite(out_r)
                    and in_r >= 0
                    and out_r >= 0
                ):
                    out[clean_key] = (in_r, out_r)
            except (TypeError, ValueError):
                continue
        elif isinstance(val, Mapping):
            try:
                in_r = float(val.get("input_per_1m", val.get("input", 0.0)))
                out_r = float(val.get("output_per_1m", val.get("output", 0.0)))
                if (
                    math.isfinite(in_r)
                    and math.isfinite(out_r)
                    and in_r >= 0
                    and out_r >= 0
                ):
                    out[clean_key] = (in_r, out_r)
            except (TypeError, ValueError):
                continue
    return out


def lookup_model_pricing_with_source(
    provider: str,
    model: str,
    pricing_overrides: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Tuple[Tuple[float, float], str]:
    """Return ``((input_usd_per_1m, output_usd_per_1m), source)`` for ``provider:model``."""
    prov = str(provider or "").strip().lower()
    mod = str(model or "").strip().lower()
    if prov == "ollama":
        return (0.0, 0.0), "local_free"

    if pricing_overrides:
        norm_overrides = {
            str(k).strip().lower(): (float(v[0]), float(v[1]))
            for k, v in pricing_overrides.items()
            if isinstance(v, (list, tuple)) and len(v) >= 2
        }
        for key in (f"{prov}:{mod}", mod, "*"):
            if key in norm_overrides:
                return norm_overrides[key], "override"

    user_overrides = load_user_pricing_overrides()
    if user_overrides:
        bare = mod.rsplit("/", 1)[-1]
        for key in (f"{prov}:{mod}", mod, bare):
            if key in user_overrides:
                return user_overrides[key], "user_file"

    # Strip provider prefix like "google/gemini-4-neon" or "openai/gpt-4o".
    bare = mod.rsplit("/", 1)[-1]
    for prefix, rates in sorted(
        MODEL_PRICING_PER_1M_TOKENS.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if bare.startswith(prefix) or prefix in bare:
            return rates, "table"
    return (0.0, 0.0), "unknown"


def lookup_model_pricing(
    provider: str,
    model: str,
    pricing_overrides: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> Tuple[float, float]:
    """Return ``(input_usd_per_1m, output_usd_per_1m)`` for ``provider:model``."""
    rates, _source = lookup_model_pricing_with_source(
        provider, model, pricing_overrides=pricing_overrides
    )
    return rates


def estimate_request_cost_usd(
    *,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_overrides: Optional[Mapping[str, Tuple[float, float]]] = None,
) -> float:
    in_rate, out_rate = lookup_model_pricing(
        provider, model, pricing_overrides=pricing_overrides
    )
    return (max(0, int(input_tokens)) / 1_000_000.0) * in_rate + (
        max(0, int(output_tokens)) / 1_000_000.0
    ) * out_rate


def _heuristic_token_estimate(
    prompt: str, response_text: str, image_width: int, image_height: int
) -> Tuple[int, int]:
    # Standard multimodal heuristic: ~1 token per 4 text chars + tiled image tokens.
    text_in = max(1, len(str(prompt or "")) // 4)
    pixels = max(1, int(image_width) * int(image_height))
    img_tokens = max(256, min(2500, int(round(pixels / 784.0))))
    out_tokens = max(1, len(str(response_text or "")) // 4)
    return text_in + img_tokens, out_tokens


def summarize_draft_costs(frames: Iterable[FrameKeypointDraft]) -> DraftCostSummary:
    completed = 0
    total_requests = 0
    total_in = 0
    total_out = 0
    total_think = 0
    total_cost = 0.0
    has_unknown_pricing = False
    latencies: List[float] = []
    for frame in frames:
        if frame.status == "completed":
            completed += 1
        for u in frame.usages:
            total_requests += 1
            total_in += int(u.input_tokens)
            total_out += int(u.output_tokens)
            if getattr(u, "thinking_tokens", None) is not None:
                total_think += int(u.thinking_tokens or 0)
            total_cost += float(u.estimated_cost_usd)
            if str(getattr(u, "pricing_source", "table") or "") == "unknown":
                has_unknown_pricing = True
            if u.latency_s > 0:
                latencies.append(float(u.latency_s))
    per_100 = (total_cost / completed) * 100.0 if completed > 0 else 0.0
    per_1000 = per_100 * 10.0
    mean_lat = sum(latencies) / len(latencies) if latencies else 0.0
    return DraftCostSummary(
        frames_completed=completed,
        total_requests=total_requests,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_cost_usd=total_cost,
        cost_per_100_frames_usd=per_100,
        cost_per_1000_frames_usd=per_1000,
        mean_latency_s=mean_lat,
        has_unknown_pricing=has_unknown_pricing,
        total_thinking_tokens=total_think,
    )


VLMCallable = Callable[[str, str, VLMModelSpec], Any]


def _extract_usage_from_callable_result(
    result: Any,
) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    if isinstance(result, tuple) and len(result) >= 2:
        text = str(result[0] or "")
        meta = result[1]
        if isinstance(meta, Mapping):
            in_tok = meta.get("input_tokens") or meta.get("prompt_tokens")
            out_tok = meta.get("output_tokens") or meta.get("completion_tokens")
            think_tok = meta.get("thinking_tokens") or meta.get("thoughts_token_count")
            return (
                text,
                int(in_tok) if in_tok is not None else None,
                int(out_tok) if out_tok is not None else None,
                int(think_tok) if think_tok is not None else None,
            )
        return text, None, None, None
    if isinstance(result, Mapping) and "text" in result:
        in_tok = result.get("input_tokens") or result.get("prompt_tokens")
        out_tok = result.get("output_tokens") or result.get("completion_tokens")
        think_tok = result.get("thinking_tokens") or result.get("thoughts_token_count")
        return (
            str(result.get("text") or ""),
            int(in_tok) if in_tok is not None else None,
            int(out_tok) if out_tok is not None else None,
            int(think_tok) if think_tok is not None else None,
        )
    return str(result or ""), None, None, None


def call_vlm_for_keypoint_draft(
    *,
    prompt: str,
    image_path: str | Path,
    model_spec: VLMModelSpec,
    settings: Optional[Mapping[str, Any]] = None,
    timeout_s: float = DEFAULT_VLM_TIMEOUT_SECONDS,
    cancel_event: Optional[threading.Event] = None,
    vlm_callable: Optional[VLMCallable] = None,
    pricing_overrides: Optional[Mapping[str, Tuple[float, float]]] = None,
    image_width: int = 0,
    image_height: int = 0,
) -> Tuple[str, VLMCallUsage]:
    """Invoke a configured Annolid VLM provider and return ``(raw_text, usage)``."""
    _check_cancelled(cancel_event)
    t0 = time.monotonic()
    img_str = str(Path(image_path).expanduser().resolve())
    if image_width <= 0 or image_height <= 0:
        try:
            from annolid.services.vlm_keypoint_draft import read_image_dimensions

            image_width, image_height = read_image_dimensions(img_str)
        except Exception:
            image_width, image_height = 640, 480

    in_tokens: Optional[int] = None
    out_tokens: Optional[int] = None
    thinking_tokens: Optional[int] = None

    if callable(vlm_callable):
        raw_res = vlm_callable(prompt, img_str, model_spec)
        raw_text, in_tokens, out_tokens, thinking_tokens = (
            _extract_usage_from_callable_result(raw_res)
        )
    else:
        cfg = dict(settings) if settings is not None else load_llm_settings()
        prov = (
            str(model_spec.provider or cfg.get("provider") or "gemini").strip().lower()
        )
        mod = str(model_spec.model or "").strip()
        if not mod:
            resolved = resolve_llm_config(provider=prov, persist=False)
            mod = resolved.model
        kind = provider_kind(cfg, prov)

        if kind == "antigravity_cli":
            from annolid.core.agent.providers.antigravity_cli_provider import (
                run_antigravity_cli_prompt,
            )

            ag_cfg = dict(cfg.get(prov, {}) or {})
            eff_effort = model_spec.reasoning_effort or str(
                ag_cfg.get("reasoning_effort") or ""
            )
            eff_timeout = float(timeout_s)
            mod_low = f"{mod} {eff_effort}".lower()
            if "xhigh" in mod_low or "max" in mod_low:
                eff_timeout = max(eff_timeout, 900.0)
            elif "high" in mod_low:
                eff_timeout = max(eff_timeout, 480.0)
            env_res = run_antigravity_cli_prompt(
                prompt=(
                    f"You MUST first call read_file on `{img_str}` to visually inspect "
                    "the image. Do NOT run shell commands or inspect any other files. "
                    f"After viewing the image, reply with ONLY the requested JSON.\n\n{prompt}"
                ),
                model=mod,
                reasoning_effort=eff_effort,
                cli_path=str(ag_cfg.get("cli_path") or "agy"),
                image_paths=[img_str],
                timeout_seconds=eff_timeout,
                cancel_event=cancel_event,
                allowed_read_roots=[str(Path(img_str).parent)],
            )
            raw_text = str(env_res.get("text") or "").strip()
            usage_meta = env_res.get("usage")
            if isinstance(usage_meta, Mapping):
                if usage_meta.get("input_tokens") is not None:
                    in_tokens = int(usage_meta["input_tokens"])
                if usage_meta.get("output_tokens") is not None:
                    out_tokens = int(usage_meta["output_tokens"])
                if usage_meta.get("thinking_tokens") is not None:
                    thinking_tokens = int(usage_meta["thinking_tokens"])
        elif kind == "gemini":
            raw_text, in_tokens, out_tokens, thinking_tokens = (
                _call_gemini_structured_vision(
                    prompt=prompt,
                    image_path=img_str,
                    provider=prov,
                    model=mod,
                    settings=cfg,
                    reasoning_effort=model_spec.reasoning_effort,
                    timeout_s=float(timeout_s),
                    cancel_event=cancel_event,
                )
            )
        elif kind == "openai_compat":
            (
                raw_text,
                in_tokens,
                out_tokens,
                thinking_tokens,
            ) = _call_openai_compat_structured_vision(
                prompt=prompt,
                image_path=img_str,
                provider=prov,
                model=mod,
                settings=cfg,
                reasoning_effort=model_spec.reasoning_effort,
                timeout_s=float(timeout_s),
                cancel_event=cancel_event,
            )
        elif kind == "anthropic":
            (
                raw_text,
                in_tokens,
                out_tokens,
                thinking_tokens,
            ) = _call_anthropic_structured_vision(
                prompt=prompt,
                image_path=img_str,
                provider=prov,
                model=mod,
                settings=cfg,
                reasoning_effort=model_spec.reasoning_effort,
                timeout_s=float(timeout_s),
                cancel_event=cancel_event,
            )
        elif kind == "ollama":
            (
                raw_text,
                in_tokens,
                out_tokens,
                thinking_tokens,
            ) = _call_ollama_structured_vision(
                prompt=prompt,
                image_path=img_str,
                model=mod,
                settings=cfg,
                timeout_s=float(timeout_s),
                cancel_event=cancel_event,
            )
        else:
            from annolid.services.caption_service import run_vision_text_prompt

            raw_text = run_vision_text_prompt(
                prompt=prompt,
                image_items=[img_str],
                provider=prov,
                model=mod,
                settings=cfg,
                cancel_event=cancel_event,
                stream=False,
                timeout_s=float(timeout_s),
            )

    latency = max(0.0, time.monotonic() - t0)
    usage_source = "api"
    if in_tokens is None or out_tokens is None:
        est_in, est_out = _heuristic_token_estimate(
            prompt, raw_text, image_width, image_height
        )
        in_tokens = est_in if in_tokens is None else in_tokens
        out_tokens = est_out if out_tokens is None else out_tokens
        usage_source = "estimated"

    (in_rate, out_rate), pricing_source = lookup_model_pricing_with_source(
        model_spec.provider,
        model_spec.model,
        pricing_overrides=pricing_overrides,
    )
    cost = (max(0, int(in_tokens)) / 1_000_000.0) * in_rate + (
        max(0, int(out_tokens)) / 1_000_000.0
    ) * out_rate
    return raw_text, VLMCallUsage(
        provider=model_spec.provider,
        model=model_spec.model,
        input_tokens=int(in_tokens),
        output_tokens=int(out_tokens),
        thinking_tokens=int(thinking_tokens) if thinking_tokens is not None else None,
        estimated_cost_usd=cost,
        latency_s=latency,
        usage_source=usage_source,
        pricing_source=pricing_source,
    )


def _call_gemini_structured_vision(
    *,
    prompt: str,
    image_path: str,
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    reasoning_effort: str = "",
    timeout_s: float,
    cancel_event: Optional[threading.Event],
) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    from annolid.services.caption_service import (
        _load_image_bytes_and_mime,
        _resolve_provider_api_key,
        run_vision_text_prompt,
    )

    _check_cancelled(cancel_event)
    api_key = _resolve_provider_api_key(
        settings, provider, fallback_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY")
    )
    if not api_key:
        raise ValueError("Gemini API key is missing. Add it in AI Model Settings.")

    loaded = _load_image_bytes_and_mime(image_path)
    if loaded is None:
        raise ValueError(f"Could not read image bytes: {image_path}")
    raw_bytes, mime = loaded

    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError:
        text = run_vision_text_prompt(
            prompt=prompt,
            image_items=[image_path],
            provider=provider,
            model=model,
            settings=settings,
            cancel_event=cancel_event,
            stream=False,
            timeout_s=timeout_s,
        )
        return text, None, None, None

    try:
        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": int(max(1.0, timeout_s) * 1000)},
        )
    except TypeError:
        client = genai.Client(api_key=api_key)

    parts = [
        types.Part.from_bytes(data=raw_bytes, mime_type=mime),
        types.Part.from_text(text=prompt),
    ]
    contents = [types.Content(role="user", parts=parts)]
    gen_config = None
    if hasattr(types, "GenerateContentConfig"):
        config_kwargs: Dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": 0.0,
        }
        effort = normalize_reasoning_effort(reasoning_effort)
        if effort and effort != "none" and hasattr(types, "ThinkingConfig"):
            try:
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=effort
                )
            except (AttributeError, TypeError, ValueError) as exc:
                logger.debug("Skipping Gemini ThinkingConfig for %s: %s", model, exc)
        try:
            gen_config = types.GenerateContentConfig(**config_kwargs)
        except Exception:
            config_kwargs.pop("thinking_config", None)
            try:
                gen_config = types.GenerateContentConfig(**config_kwargs)
            except Exception:
                gen_config = None

    kwargs: Dict[str, Any] = {"model": model, "contents": contents}
    if gen_config is not None:
        kwargs["config"] = gen_config
    result = client.models.generate_content(**kwargs)
    text = str(getattr(result, "text", "") or "").strip()
    if not text:
        raise RuntimeError(f"Empty response from Gemini model '{model}'.")

    usage = getattr(result, "usage_metadata", None)
    in_tok = getattr(usage, "prompt_token_count", None) if usage is not None else None
    cand_tok = (
        getattr(usage, "candidates_token_count", None) if usage is not None else None
    )
    thought_tok = (
        getattr(usage, "thoughts_token_count", None) if usage is not None else None
    )
    out_tok: Optional[int] = None
    if cand_tok is not None or thought_tok is not None:
        out_tok = int(cand_tok or 0) + int(thought_tok or 0)
    return (
        text,
        int(in_tok) if in_tok is not None else None,
        out_tok,
        int(thought_tok) if thought_tok is not None else None,
    )


def _is_unsupported_param_or_bad_request_error(exc: BaseException) -> bool:
    """Return True only when ``exc`` indicates an HTTP 400 / unsupported parameter error.

    Never returns True for auth (401/403), rate-limit (429), timeout, network,
    or server (5xx) errors so retries without ``response_format`` / ``thinking``
    cannot double-spend or mask non-parameter failures.
    """
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return False

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        status_code = getattr(resp, "status_code", None)
    if status_code is not None:
        try:
            code = int(status_code)
        except (TypeError, ValueError):
            code = -1
        return code in (400, 422)

    cls_name = type(exc).__name__.lower()
    if any(
        token in cls_name
        for token in (
            "authentication",
            "permission",
            "ratelimit",
            "timeout",
            "connection",
            "internalserver",
            "serviceunavailable",
            "overloaded",
        )
    ):
        return False
    if isinstance(exc, TypeError) or any(
        token in cls_name for token in ("badrequest", "unprocessableentity")
    ):
        return True

    msg = str(exc or "").lower()
    if any(
        token in msg
        for token in (
            "401",
            "403",
            "429",
            "500",
            "502",
            "503",
            "504",
            "unauthorized",
            "forbidden",
            "rate limit",
            "too many requests",
            "timed out",
            "timeout",
            "connection refused",
            "connection reset",
            "network",
        )
    ):
        return False

    return any(
        token in msg
        for token in (
            "invalid_request",
            "invalid request",
            "bad request",
            "400",
            "unsupported parameter",
            "unsupported value",
            "unknown parameter",
            "unrecognized request argument",
            "extra inputs are not permitted",
            "does not support",
            "not supported",
            "response_format",
            "reasoning_effort",
            "thinking",
        )
    )


def _call_openai_compat_structured_vision(
    *,
    prompt: str,
    image_path: str,
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    reasoning_effort: str = "",
    timeout_s: float,
    cancel_event: Optional[threading.Event],
) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    from annolid.core.agent.providers.openai_stream_utils import apply_reasoning_effort
    from annolid.services.caption_service import (
        _resolve_provider_api_key,
        _resolve_provider_base_url,
        _to_data_url,
        _validate_http_url,
    )
    from annolid.utils.llm_provider_catalog import is_loopback_base_url

    _check_cancelled(cancel_event)
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'openai' package is required for this provider. Install with `pip install openai`."
        ) from exc

    api_key = _resolve_provider_api_key(
        settings,
        provider,
        fallback_envs=("OPENAI_API_KEY",) if provider == "openai" else (),
    )
    raw_base = _resolve_provider_base_url(settings, provider)
    base_url = (
        _validate_http_url(raw_base, label=f"{provider} base_url") if raw_base else ""
    )
    if not api_key and not is_loopback_base_url(base_url):
        raise ValueError(
            f"API key is missing for provider '{provider}'. Add it in AI Model Settings."
        )

    client_kwargs: Dict[str, Any] = {
        "api_key": api_key or "local-no-key",
        "timeout": float(timeout_s),
    }
    if base_url:
        client_kwargs["base_url"] = base_url
    client = OpenAI(**client_kwargs)

    data_url = _to_data_url(image_path)
    if not data_url:
        raise ValueError(f"Could not encode image: {image_path}")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    base_kwargs: Dict[str, Any] = {"model": model, "messages": messages}
    rich_kwargs = dict(base_kwargs)
    rich_kwargs["response_format"] = {"type": "json_object"}
    apply_reasoning_effort(
        rich_kwargs,
        reasoning_effort=reasoning_effort,
        provider_name=provider,
    )
    try:
        result = client.chat.completions.create(**rich_kwargs)
    except Exception as exc:
        if not _is_unsupported_param_or_bad_request_error(exc):
            raise
        result = client.chat.completions.create(**base_kwargs)

    choices = getattr(result, "choices", None) or []
    if not choices:
        raise RuntimeError(f"No choices returned from {provider}:{model}.")
    content = getattr(getattr(choices[0], "message", None), "content", None)
    if isinstance(content, list):
        text = "".join(
            str(p.get("text", "") if isinstance(p, Mapping) else getattr(p, "text", ""))
            for p in content
        ).strip()
    else:
        text = str(content or "").strip()
    if not text:
        raise RuntimeError(f"Empty response from {provider}:{model}.")

    usage = getattr(result, "usage", None)
    in_tok = getattr(usage, "prompt_tokens", None) if usage is not None else None
    out_tok = getattr(usage, "completion_tokens", None) if usage is not None else None
    think_tok = None
    if usage is not None:
        comp_details = getattr(usage, "completion_tokens_details", None)
        if comp_details is not None:
            think_tok = (
                comp_details.get("reasoning_tokens")
                if isinstance(comp_details, Mapping)
                else getattr(comp_details, "reasoning_tokens", None)
            )
    return (
        text,
        int(in_tok) if in_tok is not None else None,
        int(out_tok) if out_tok is not None else None,
        int(think_tok) if think_tok is not None else None,
    )


def _call_ollama_structured_vision(
    *,
    prompt: str,
    image_path: str,
    model: str,
    settings: Mapping[str, Any],
    timeout_s: float,
    cancel_event: Optional[threading.Event],
) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    from annolid.services.caption_service import _validate_http_url

    _check_cancelled(cancel_event)
    try:
        import ollama  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The python 'ollama' package is not installed. Install it with `pip install ollama`."
        ) from exc

    raw_host = str((settings.get("ollama", {}) or {}).get("host") or "").strip()
    effective_host = _validate_http_url(
        raw_host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434",
        label="Ollama host",
        allow_bare_host=True,
    )
    client_cls = getattr(ollama, "Client", None)
    chat_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [image_path]}],
        "format": "json",
        "stream": False,
    }
    if callable(client_cls):
        try:
            client = client_cls(host=effective_host, timeout=float(timeout_s))
        except TypeError:
            client = client_cls(host=effective_host)
        response = client.chat(**chat_kwargs)
    else:
        response = ollama.chat(**chat_kwargs)

    if not isinstance(response, Mapping) and callable(
        getattr(response, "model_dump", None)
    ):
        response = response.model_dump()
    think_text = ""
    if isinstance(response, Mapping):
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        msg = response.get("message")
        text = (
            str(msg.get("content") or "")
            if isinstance(msg, Mapping)
            else str(getattr(msg, "content", "") or response.get("response") or "")
        ).strip()
        if isinstance(msg, Mapping):
            think_text = str(msg.get("thinking") or "").strip()
        else:
            think_text = str(getattr(msg, "thinking", "") or "").strip()
        in_tok = response.get("prompt_eval_count")
        out_tok = response.get("eval_count")
    else:
        msg = getattr(response, "message", None)
        text = str(getattr(msg, "content", "") or "").strip()
        think_text = str(getattr(msg, "thinking", "") or "").strip()
        in_tok = getattr(response, "prompt_eval_count", None)
        out_tok = getattr(response, "eval_count", None)
    if not text:
        raise RuntimeError(f"Empty response from Ollama model '{model}'.")
    think_tok = max(1, len(think_text) // 4) if think_text else None
    return (
        text,
        int(in_tok) if in_tok is not None else None,
        int(out_tok) if out_tok is not None else None,
        think_tok,
    )


def _call_anthropic_structured_vision(
    *,
    prompt: str,
    image_path: str,
    provider: str,
    model: str,
    settings: Mapping[str, Any],
    reasoning_effort: str = "",
    timeout_s: float,
    cancel_event: Optional[threading.Event],
) -> Tuple[str, Optional[int], Optional[int], Optional[int]]:
    from annolid.services.caption_service import (
        _load_image_bytes_and_mime,
        _resolve_provider_api_key,
        _resolve_provider_base_url,
        _validate_http_url,
    )

    _check_cancelled(cancel_event)
    try:
        import anthropic  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "The 'anthropic' package is required for Anthropic providers. "
            "Install with `pip install anthropic`."
        ) from exc

    api_key = _resolve_provider_api_key(
        settings, provider, fallback_envs=("ANTHROPIC_API_KEY",)
    )
    if not api_key:
        raise ValueError("Anthropic API key is missing. Add it in AI Model Settings.")

    client_kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": float(timeout_s)}
    raw_base = _resolve_provider_base_url(settings, provider)
    base_url = (
        _validate_http_url(raw_base, label=f"{provider} base_url") if raw_base else ""
    )
    if base_url and base_url.rstrip("/") != "https://api.anthropic.com":
        client_kwargs["base_url"] = base_url
    client = anthropic.Anthropic(**client_kwargs)

    loaded = _load_image_bytes_and_mime(image_path)
    if loaded is None:
        raise ValueError(f"Could not read image bytes: {image_path}")
    raw_bytes, mime = loaded
    content_blocks = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": base64.b64encode(raw_bytes).decode("ascii"),
            },
        },
        {"type": "text", "text": prompt},
    ]
    create_kwargs: Dict[str, Any] = {
        "model": model,
        "max_tokens": 2048,
        "messages": [{"role": "user", "content": content_blocks}],
    }
    eff = str(reasoning_effort or "").strip().lower()
    if eff in {"low", "medium", "high", "xhigh", "max"}:
        budget = {
            "low": 1024,
            "medium": 2048,
            "high": 4096,
            "xhigh": 8192,
            "max": 8192,
        }[eff]
        create_kwargs["max_tokens"] = budget + 2048
        create_kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
    try:
        response = client.messages.create(**create_kwargs)
    except Exception as exc:
        if (
            "thinking" not in create_kwargs
            or not _is_unsupported_param_or_bad_request_error(exc)
        ):
            raise
        create_kwargs.pop("thinking", None)
        create_kwargs["max_tokens"] = 2048
        response = client.messages.create(**create_kwargs)

    blocks = getattr(response, "content", None) or []
    text = "".join(
        str(getattr(b, "text", "") or "")
        for b in blocks
        if str(getattr(b, "type", "text") or "text") != "thinking"
    ).strip()
    thinking_text = "".join(
        str(getattr(b, "thinking", "") or "")
        for b in blocks
        if str(getattr(b, "type", "") or "") == "thinking"
    ).strip()
    if not text:
        raise RuntimeError(f"Empty response from Anthropic model '{model}'.")

    usage = getattr(response, "usage", None)
    in_tok = getattr(usage, "input_tokens", None) if usage is not None else None
    out_tok = getattr(usage, "output_tokens", None) if usage is not None else None
    think_tok = max(1, len(thinking_text) // 4) if thinking_text else None
    return (
        text,
        int(in_tok) if in_tok is not None else None,
        int(out_tok) if out_tok is not None else None,
        think_tok,
    )
