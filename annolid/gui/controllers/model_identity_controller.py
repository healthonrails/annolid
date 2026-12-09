"""Controller for resolving active AI model identity, family, and checkpoints."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

from annolid.gui.models_registry import infer_model_family
from annolid.utils.runs import find_latest_checkpoint

logger = logging.getLogger(__name__)


class ModelIdentityController:
    """Resolve current model metadata, canonical family, and checkpoint paths."""

    def __init__(
        self,
        window: Any,
        *,
        find_latest_checkpoint_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._window = window
        self._find_latest_checkpoint_fn = find_latest_checkpoint_fn

    def get_current_model_config(self) -> Any:
        """Return the ModelConfig for the currently selected model, if any."""
        manager = getattr(self._window, "ai_model_manager", None)
        if manager is None:
            return None
        return manager.get_current_model()

    def get_current_model_weight_file(self) -> str:
        """Return the weight file associated with the currently selected model."""
        manager = getattr(self._window, "ai_model_manager", None)
        if manager is None:
            return ""
        return manager.get_current_weight()

    def resolve_model_identity(
        self,
        *,
        get_config: Optional[Callable[[], Any]] = None,
        get_weight: Optional[Callable[[], str]] = None,
    ) -> Tuple[Any, str, str]:
        config_getter = get_config or self.get_current_model_config
        weight_getter = get_weight or self.get_current_model_weight_file
        model_config = config_getter()
        identifier = model_config.identifier if model_config else None
        weight = model_config.weight_file if model_config else None
        if identifier is None and weight is None:
            fallback = weight_getter()
            identifier = fallback
            weight = fallback
        return model_config, identifier or "", weight or ""

    def resolve_model_family(
        self,
        *,
        resolve_identity: Optional[Callable[[], Tuple[Any, str, str]]] = None,
    ) -> str:
        """Return the canonical family name for the currently selected AI model."""
        identity_resolver = resolve_identity or self.resolve_model_identity
        model_config, identifier, weight = identity_resolver()
        return infer_model_family(identifier, weight, config=model_config)

    def resolve_dino_kpseg_weight(
        self,
        model_weight: str,
        *,
        find_latest_checkpoint_fn: Optional[Callable[..., Any]] = None,
    ) -> Optional[str]:
        raw = str(model_weight or "").strip()
        if raw:
            try:
                p = Path(raw).expanduser()
                if p.is_absolute() and p.exists():
                    return str(p.resolve())
                if not p.is_absolute():
                    resolved = p.resolve()
                    if resolved.exists():
                        return str(resolved)
            except (OSError, RuntimeError, ValueError, TypeError):
                logger.debug(
                    "Failed to resolve explicit DINO kpseg weight path %r",
                    raw,
                    exc_info=True,
                )

        saved = ""
        settings = getattr(self._window, "settings", None)
        if settings is not None:
            try:
                saved = settings.value("ai/dino_kpseg_last_best", "", type=str)
            except Exception:
                logger.debug(
                    "Failed reading ai/dino_kpseg_last_best from settings",
                    exc_info=True,
                )
                saved = ""
        if saved:
            try:
                p = Path(saved).expanduser().resolve()
                if p.exists():
                    return str(p)
            except (OSError, RuntimeError, ValueError, TypeError):
                logger.debug(
                    "Failed to resolve saved DINO kpseg weight path %r",
                    saved,
                    exc_info=True,
                )

        checkpoint_finder = (
            find_latest_checkpoint_fn
            or self._find_latest_checkpoint_fn
            or find_latest_checkpoint
        )
        try:
            latest = checkpoint_finder(task="dino_kpseg", model="train")
            if latest is not None:
                return str(latest)
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.debug(
                "Failed to probe latest DINO kpseg checkpoint",
                exc_info=True,
            )

        return None

    @staticmethod
    def is_model_family(identifier: str, weight: str, family: str) -> bool:
        return infer_model_family(identifier, weight) == family


__all__ = ["ModelIdentityController"]
