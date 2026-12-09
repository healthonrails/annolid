"""Lazy controller exports for Annolid GUI."""

from __future__ import annotations

from typing import Any


_EXPORTS = {
    "AnnotationController": (
        "annolid.gui.controllers.annotation_controller",
        "AnnotationController",
    ),
    "BehaviorCatalogController": (
        "annolid.gui.controllers.behavior_catalog_controller",
        "BehaviorCatalogController",
    ),
    "BehaviorTimeBudgetController": (
        "annolid.gui.controllers.behavior_time_budget_controller",
        "BehaviorTimeBudgetController",
    ),
    "ColorTimelineController": (
        "annolid.gui.controllers.color_timeline_controller",
        "ColorTimelineController",
    ),
    "CsvConversionController": (
        "annolid.gui.controllers.csv_conversion_controller",
        "CsvConversionController",
    ),
    "DepthSamProxyController": (
        "annolid.gui.controllers.depth_sam_proxy_controller",
        "DepthSamProxyController",
    ),
    "DinoController": ("annolid.gui.controllers.dino", "DinoController"),
    "FlagsController": ("annolid.gui.controllers.flags", "FlagsController"),
    "InferenceController": (
        "annolid.gui.controllers.inference_controller",
        "InferenceController",
    ),
    "MenuController": ("annolid.gui.controllers.menu", "MenuController"),
    "ModelIdentityController": (
        "annolid.gui.controllers.model_identity_controller",
        "ModelIdentityController",
    ),
    "PredictionProcessorController": (
        "annolid.gui.controllers.prediction_processor_controller",
        "PredictionProcessorController",
    ),
    "ProjectController": (
        "annolid.gui.controllers.project_controller",
        "ProjectController",
    ),
    "SchemaBehaviorLoaderController": (
        "annolid.gui.controllers.schema_behavior_loader_controller",
        "SchemaBehaviorLoaderController",
    ),
    "TrackingController": ("annolid.gui.controllers.tracking", "TrackingController"),
    "TrackingDataController": (
        "annolid.gui.controllers.tracking_data",
        "TrackingDataController",
    ),
    "TrackingSegmentController": (
        "annolid.gui.controllers.tracking_segment_controller",
        "TrackingSegmentController",
    ),
    "TrainingWizardController": (
        "annolid.gui.controllers.training_wizard_controller",
        "TrainingWizardController",
    ),
    "VideoController": ("annolid.gui.controllers.video_controller", "VideoController"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    from importlib import import_module

    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
