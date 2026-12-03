from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from annolid.gui.models_registry import infer_model_family
from annolid.utils.runs import find_latest_checkpoint

logger = logging.getLogger(__name__)


class ModelIdentityMixin:
    """Helpers for resolving current model identity and type checks."""

    def _get_current_model_config(self):
        """Return the ModelConfig for the currently selected model, if any."""
        return self.ai_model_manager.get_current_model()

    def get_current_model_weight_file(self) -> str:
        """
        Returns the weight file associated with the currently selected model.
        If no matching model is found, returns a default fallback weight file.
        """
        return self.ai_model_manager.get_current_weight()

    def _resolve_model_identity(self):
        model_config = self._get_current_model_config()
        identifier = model_config.identifier if model_config else None
        weight = model_config.weight_file if model_config else None
        if identifier is None and weight is None:
            fallback = self.get_current_model_weight_file()
            identifier = fallback
            weight = fallback
        return model_config, identifier or "", weight or ""

    def _resolve_model_family(self) -> str:
        """Return the canonical family name for the currently selected AI model."""
        model_config, identifier, weight = self._resolve_model_identity()
        return infer_model_family(identifier, weight, config=model_config)

    def _resolve_dino_kpseg_weight(self, model_weight: str) -> Optional[str]:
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

        try:
            saved = self.settings.value("ai/dino_kpseg_last_best", "", type=str)
        except Exception:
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

        try:
            latest = find_latest_checkpoint(task="dino_kpseg", model="train")
            if latest is not None:
                return str(latest)
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.debug(
                "Failed to probe latest DINO kpseg checkpoint",
                exc_info=True,
            )

        return None

    @staticmethod
    def _is_cotracker_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "cotracker"

    @staticmethod
    def _is_cowtracker_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "cowtracker"

    @staticmethod
    def _is_tapnext_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "tapnext"

    @staticmethod
    def _is_dino_keypoint_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "dino_keypoint"

    @staticmethod
    def _is_dino_kpseg_tracker_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "dino_kpseg_tracker"

    @staticmethod
    def _is_dino_kpseg_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "dino_kpseg"

    @staticmethod
    def _is_insid3_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "insid3"

    @staticmethod
    def _is_body_part_seg_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "body_part_seg"

    @staticmethod
    def _is_ocr_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "ocr"

    @staticmethod
    def _is_yolo_model(identifier: str, weight: str) -> bool:
        return infer_model_family(identifier, weight) == "yolo"

    @staticmethod
    def _is_efficienttam_model(identifier: str, weight: str) -> bool:
        """Detect EfficientTAM models based on identifier/weight strings."""
        return infer_model_family(identifier, weight) == "efficienttam"

    @staticmethod
    def _is_mediapipe_model(identifier: str, weight: str) -> bool:
        """Detect MediaPipe models based on identifier/weight strings."""
        return infer_model_family(identifier, weight) == "mediapipe"
