"""Thin window mixin delegating model identity resolution to ModelIdentityController."""

from __future__ import annotations

from typing import Optional

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.model_identity_controller import (
    ModelIdentityController,
)
from annolid.gui.models_registry import infer_model_family
from annolid.utils.runs import find_latest_checkpoint


def _controller_for(host: object) -> ModelIdentityController:
    return resolve_window_controller(
        host,
        mixin_cls=ModelIdentityMixin,
        prop_name="model_identity_controller",
        cache_attr="_model_identity_controller",
        factory=ModelIdentityController,
    )


class ModelIdentityMixin:
    """Helpers for resolving current model identity and type checks."""

    @property
    def model_identity_controller(self) -> ModelIdentityController:
        return _controller_for(self)

    def _get_current_model_config(self):
        """Return the ModelConfig for the currently selected model, if any."""
        return _controller_for(self).get_current_model_config()

    def get_current_model_weight_file(self) -> str:
        """
        Returns the weight file associated with the currently selected model.
        If no matching model is found, returns a default fallback weight file.
        """
        return _controller_for(self).get_current_model_weight_file()

    def _resolve_model_identity(self):
        ctrl = _controller_for(self)
        get_config = getattr(
            self, "_get_current_model_config", ctrl.get_current_model_config
        )
        get_weight = getattr(
            self, "get_current_model_weight_file", ctrl.get_current_model_weight_file
        )
        return ctrl.resolve_model_identity(
            get_config=get_config,
            get_weight=get_weight,
        )

    def _resolve_model_family(self) -> str:
        """Return the canonical family name for the currently selected AI model."""
        ctrl = _controller_for(self)
        resolve_identity = getattr(
            self,
            "_resolve_model_identity",
            lambda: ModelIdentityMixin._resolve_model_identity(self),
        )
        return ctrl.resolve_model_family(resolve_identity=resolve_identity)

    def _resolve_dino_kpseg_weight(self, model_weight: str) -> Optional[str]:
        return _controller_for(self).resolve_dino_kpseg_weight(
            model_weight,
            find_latest_checkpoint_fn=find_latest_checkpoint,
        )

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
