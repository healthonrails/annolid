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
    "BorisSyncController": (
        "annolid.gui.controllers.boris_sync_controller",
        "BorisSyncController",
    ),
    "Brain3dReconstructionController": (
        "annolid.gui.controllers.brain3d_reconstruction_controller",
        "Brain3dReconstructionController",
    ),
    "CanvasEnrichmentController": (
        "annolid.gui.controllers.canvas_enrichment_controller",
        "CanvasEnrichmentController",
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
    "ExportWorkflowController": (
        "annolid.gui.controllers.export_workflow_controller",
        "ExportWorkflowController",
    ),
    "FlagsController": ("annolid.gui.controllers.flags", "FlagsController"),
    "FrameAnnotationCacheController": (
        "annolid.gui.controllers.frame_annotation_cache_controller",
        "FrameAnnotationCacheController",
    ),
    "FramePlaybackController": (
        "annolid.gui.controllers.frame_playback_controller",
        "FramePlaybackController",
    ),
    "InferenceController": (
        "annolid.gui.controllers.inference_controller",
        "InferenceController",
    ),
    "LabelVisibilityListController": (
        "annolid.gui.controllers.label_visibility_list_controller",
        "LabelVisibilityListController",
    ),
    "MenuController": ("annolid.gui.controllers.menu", "MenuController"),
    "ModelIdentityController": (
        "annolid.gui.controllers.model_identity_controller",
        "ModelIdentityController",
    ),
    "PredictionFolderMonitorController": (
        "annolid.gui.controllers.prediction_folder_monitor_controller",
        "PredictionFolderMonitorController",
    ),
    "PredictionProcessorController": (
        "annolid.gui.controllers.prediction_processor_controller",
        "PredictionProcessorController",
    ),
    "PredictionPruningController": (
        "annolid.gui.controllers.prediction_pruning_controller",
        "PredictionPruningController",
    ),
    "PredictionRunController": (
        "annolid.gui.controllers.prediction_run_controller",
        "PredictionRunController",
    ),
    "ProjectController": (
        "annolid.gui.controllers.project_controller",
        "ProjectController",
    ),
    "ProjectLifecycleController": (
        "annolid.gui.controllers.project_lifecycle_controller",
        "ProjectLifecycleController",
    ),
    "RasterLayerController": (
        "annolid.gui.controllers.raster_layer_controller",
        "RasterLayerController",
    ),
    "SchemaBehaviorLoaderController": (
        "annolid.gui.controllers.schema_behavior_loader_controller",
        "SchemaBehaviorLoaderController",
    ),
    "ShapeCreationController": (
        "annolid.gui.controllers.shape_creation_controller",
        "ShapeCreationController",
    ),
    "SimulationViewerController": (
        "annolid.gui.controllers.simulation_viewer_controller",
        "SimulationViewerController",
    ),
    "StudioDialogsController": (
        "annolid.gui.controllers.studio_dialogs_controller",
        "StudioDialogsController",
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
    "TrainingLauncherController": (
        "annolid.gui.controllers.training_launcher_controller",
        "TrainingLauncherController",
    ),
    "TrainingWizardController": (
        "annolid.gui.controllers.training_wizard_controller",
        "TrainingWizardController",
    ),
    "VectorOverlayDockController": (
        "annolid.gui.controllers.vector_overlay_dock_controller",
        "VectorOverlayDockController",
    ),
    "VideoBackgroundWorkersController": (
        "annolid.gui.controllers.video_background_workers_controller",
        "VideoBackgroundWorkersController",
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
