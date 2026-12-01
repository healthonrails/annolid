from __future__ import annotations

from typing import Any, Callable, Optional

from annolid.gui.widgets.provider_registry import ProviderRegistry
from annolid.utils.llm_settings import load_llm_settings, save_llm_settings


def apply_llm_settings_to_chat_owner(
    owner: Any,
    settings: dict[str, Any],
    *,
    after_apply: Optional[Callable[[], None]] = None,
) -> None:
    """Apply accepted LLMSettingsDialog settings to AIChatWidget / CaptionWidget."""
    updated = dict(settings or {})
    prev_settings = getattr(owner, "llm_settings", None)
    if isinstance(prev_settings, dict):
        updated.setdefault("last_models", prev_settings.get("last_models", {}))

    owner.llm_settings = updated
    resolve_progress = getattr(owner, "_resolve_enable_progress_stream", None)
    if callable(resolve_progress):
        owner.enable_progress_stream = resolve_progress(owner.llm_settings)

    owner._providers = ProviderRegistry(owner.llm_settings, save_llm_settings)
    populate = getattr(owner, "_populate_provider_selector", None)
    if callable(populate):
        populate()

    new_provider = owner.llm_settings.get(
        "provider", getattr(owner, "selected_provider", "ollama")
    )
    setattr(owner, "_suppress_provider_updates", True)
    try:
        selector = getattr(owner, "provider_selector", None)
        if selector is not None:
            provider_index = selector.findData(new_provider)
            if provider_index != -1:
                selector.setCurrentIndex(provider_index)
            else:
                owner.selected_provider = new_provider
        else:
            owner.selected_provider = new_provider
    finally:
        setattr(owner, "_suppress_provider_updates", False)

    selector = getattr(owner, "provider_selector", None)
    owner.selected_provider = (
        selector.currentData() if selector is not None else None
    ) or new_provider
    owner.available_models = owner._providers.available_models(owner.selected_provider)
    owner.selected_model = owner._providers.resolve_initial_model(
        owner.selected_provider,
        owner.available_models,
    )

    if callable(after_apply):
        after_apply()

    update_model_selector = getattr(owner, "_update_model_selector", None)
    if callable(update_model_selector):
        update_model_selector()
    persist_state = getattr(owner, "_persist_state", None)
    if callable(persist_state):
        persist_state()
    refresh_chips = getattr(owner, "_refresh_header_chips", None)
    if callable(refresh_chips):
        refresh_chips()


def refresh_runtime_llm_settings(
    owner: Any,
    *,
    after_refresh: Optional[Callable[[], None]] = None,
) -> None:
    """Reload provider/model settings and apply saved selection immediately."""
    try:
        latest = load_llm_settings()
    except Exception:
        return
    if not isinstance(latest, dict):
        return

    prev_provider = str(getattr(owner, "selected_provider", "") or "").strip().lower()
    prev_model = str(getattr(owner, "selected_model", "") or "").strip()

    owner.llm_settings = latest
    owner._providers = ProviderRegistry(owner.llm_settings, save_llm_settings)

    populate = getattr(owner, "_populate_provider_selector", None)
    if callable(populate):
        populate()

    providers = owner._providers.available_providers()
    saved_provider = str(latest.get("provider", "") or "").strip().lower()
    if saved_provider and saved_provider in providers:
        next_provider = saved_provider
    elif prev_provider and prev_provider in providers:
        next_provider = prev_provider
    else:
        next_provider = owner._providers.current_provider()

    setattr(owner, "_suppress_provider_updates", True)
    try:
        selector = getattr(owner, "provider_selector", None)
        if selector is not None:
            provider_index = selector.findData(next_provider)
            if provider_index != -1:
                selector.setCurrentIndex(provider_index)
        owner.selected_provider = next_provider
    finally:
        setattr(owner, "_suppress_provider_updates", False)

    owner.available_models = owner._providers.available_models(owner.selected_provider)
    if prev_model and prev_provider == next_provider:
        owner.selected_model = prev_model
        if prev_model not in owner.available_models:
            owner.available_models.append(prev_model)
    else:
        owner.selected_model = owner._providers.resolve_initial_model(
            owner.selected_provider,
            owner.available_models,
        )

    update_model_selector = getattr(owner, "_update_model_selector", None)
    if callable(update_model_selector):
        update_model_selector()
    selector = getattr(owner, "model_selector", None)
    if selector is not None and str(owner.selected_model or "").strip():
        setattr(owner, "_suppress_model_updates", True)
        try:
            selector.blockSignals(True)
            selector.setCurrentText(owner.selected_model)
        finally:
            selector.blockSignals(False)
            setattr(owner, "_suppress_model_updates", False)

    if callable(after_refresh):
        after_refresh()
