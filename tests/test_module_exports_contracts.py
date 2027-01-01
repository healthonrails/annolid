"""Declarative contracts for sorted literal ``__all__``, facade re-exports, and mixin composition.

Consolidates the per-wave export/re-export parity checks into a single fast,
maintainable module (module/function LOC caps and AST hygiene rules are
enforced repo-wide by ``scripts/check_quality_ratchet.py``).
"""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]

SORTED_ALL_MODULES: tuple[str, ...] = (
    "annolid/annotation/pose_interop/labelme.py",
    "annolid/annotation/pose_interop/labelme_body_parts.py",
    "annolid/annotation/pose_interop/labelme_coco_csv.py",
    "annolid/behavior/stats.py",
    "annolid/behavior/transitions.py",
    "annolid/core/agent/gui_backend/commands_extractors.py",
    "annolid/core/agent/gui_backend/commands_system_parsers.py",
    "annolid/core/agent/memory_consolidator.py",
    "annolid/core/agent/session_store.py",
    "annolid/core/agent/subagent_orchestrator.py",
    "annolid/core/agent/tool_execution.py",
    "annolid/core/agent/tools/mcp_browser.py",
    "annolid/core/agent/tools/nanobot.py",
    "annolid/core/models/adapters/ocria_nano_onnx.py",
    "annolid/core/models/adapters/ocria_postprocess.py",
    "annolid/core/models/adapters/ocria_preprocess.py",
    "annolid/domain/__init__.py",
    "annolid/domain/datasets.py",
    "annolid/domain/tracks.py",
    "annolid/engine/cli.py",
    "annolid/engine/cli_commands/_common.py",
    "annolid/engine/cli_commands/agent_ops.py",
    "annolid/engine/cli_commands/arg_helpers.py",
    "annolid/engine/cli_commands/behavior_ops.py",
    "annolid/engine/cli_commands/parser_builders.py",
    "annolid/engine/cli_commands/parsers_agent_runtime.py",
    "annolid/engine/cli_commands/parsers_behavior.py",
    "annolid/engine/cli_commands/parsers_data_io.py",
    "annolid/engine/cli_commands/parsers_tracking_pose.py",
    "annolid/engine/cli_commands/runtime_ops.py",
    "annolid/gui/controllers/_binding.py",
    "annolid/gui/controllers/behavior_time_budget_controller.py",
    "annolid/gui/controllers/boris_sync_controller.py",
    "annolid/gui/controllers/brain3d_reconstruction_controller.py",
    "annolid/gui/controllers/canvas_enrichment_controller.py",
    "annolid/gui/controllers/csv_conversion_controller.py",
    "annolid/gui/controllers/depth_sam_proxy_controller.py",
    "annolid/gui/controllers/export_workflow_controller.py",
    "annolid/gui/controllers/frame_annotation_cache_controller.py",
    "annolid/gui/controllers/frame_playback_controller.py",
    "annolid/gui/controllers/label_visibility_list_controller.py",
    "annolid/gui/controllers/menu.py",
    "annolid/gui/controllers/menu_ai_tools.py",
    "annolid/gui/controllers/menu_view_analysis.py",
    "annolid/gui/controllers/prediction_folder_monitor_controller.py",
    "annolid/gui/controllers/prediction_pruning_controller.py",
    "annolid/gui/controllers/prediction_run_controller.py",
    "annolid/gui/controllers/project_lifecycle_controller.py",
    "annolid/gui/controllers/raster_layer_controller.py",
    "annolid/gui/controllers/shape_creation_controller.py",
    "annolid/gui/controllers/simulation_viewer_controller.py",
    "annolid/gui/controllers/studio_dialogs_controller.py",
    "annolid/gui/controllers/training_launcher_controller.py",
    "annolid/gui/controllers/vector_overlay_dock_controller.py",
    "annolid/gui/controllers/video_background_workers_controller.py",
    "annolid/gui/mixins/annotation_brain3d_mixin.py",
    "annolid/gui/mixins/annotation_loading_mixin.py",
    "annolid/gui/mixins/annotation_shape_loader.py",
    "annolid/gui/mixins/annotation_zone_overlay_mixin.py",
    "annolid/gui/mixins/workflow_actions_mixin.py",
    "annolid/gui/widgets/__init__.py",
    "annolid/gui/widgets/ai_chat_behavior_helpers.py",
    "annolid/gui/widgets/ai_chat_prompts.py",
    "annolid/gui/widgets/ai_chat_providers.py",
    "annolid/gui/widgets/ai_chat_tool_runner.py",
    "annolid/gui/widgets/ai_chat_viewer_mixin.py",
    "annolid/gui/widgets/analysis_studio_dialog.py",
    "annolid/gui/widgets/analysis_studio_runners.py",
    "annolid/gui/widgets/analysis_studio_tabs.py",
    "annolid/gui/widgets/canvas.py",
    "annolid/gui/widgets/canvas_interaction.py",
    "annolid/gui/widgets/canvas_painting.py",
    "annolid/gui/widgets/colab_dialog.py",
    "annolid/gui/widgets/colab_dialog_widgets.py",
    "annolid/gui/widgets/pdf_annotation_overlay.py",
    "annolid/gui/widgets/pdf_viewer_impl.py",
    "annolid/gui/widgets/pdf_web_bridge.py",
    "annolid/gui/widgets/threejs_manager.py",
    "annolid/gui/widgets/threejs_tiff_payloads.py",
    "annolid/gui/widgets/threejs_zarr_payloads.py",
    "annolid/gui/widgets/tiled_polygon_interaction.py",
    "annolid/gui/widgets/tiled_raster_overlay.py",
    "annolid/gui/widgets/tiled_viewport_tiles.py",
    "annolid/gui/widgets/training_dashboard.py",
    "annolid/gui/widgets/training_dashboard_charts.py",
    "annolid/gui/widgets/training_dashboard_panels.py",
    "annolid/gui/widgets/web_manager.py",
    "annolid/gui/widgets/web_viewer.py",
    "annolid/gui/widgets/web_viewer_dom.py",
    "annolid/gui/widgets/web_viewer_helpers.py",
    "annolid/gui/widgets/web_viewer_page.py",
    "annolid/gui/widgets/web_viewer_tasks.py",
    "annolid/gui/widgets/webengine_lifecycle.py",
    "annolid/gui/window_base.py",
    "annolid/gui/window_layout_mixin.py",
    "annolid/gui/window_state_mixin.py",
    "annolid/gui/window_widgets.py",
    "annolid/inference/__init__.py",
    "annolid/infrastructure/__init__.py",
    "annolid/infrastructure/capabilities.py",
    "annolid/infrastructure/capabilities_installer.py",
    "annolid/infrastructure/capabilities_wheelhouse.py",
    "annolid/infrastructure/runtime.py",
    "annolid/interfaces/__init__.py",
    "annolid/interfaces/background/__init__.py",
    "annolid/interfaces/bot/__init__.py",
    "annolid/interfaces/cli/__init__.py",
    "annolid/interfaces/cli/engine.py",
    "annolid/interfaces/gui/__init__.py",
    "annolid/motion/__init__.py",
    "annolid/postprocessing/body_part_ethogram.py",
    "annolid/postprocessing/track_qc_checks.py",
    "annolid/postprocessing/track_qc_report.py",
    "annolid/segmentation/body_part_benchmark_metrics.py",
    "annolid/segmentation/body_parts.py",
    "annolid/segmentation/body_parts_geometry.py",
    "annolid/segmentation/body_parts_pipeline.py",
    "annolid/segmentation/body_parts_pose.py",
    "annolid/segmentation/body_parts_scoring.py",
    "annolid/segmentation/dino_kpseg/cli.py",
    "annolid/segmentation/dino_kpseg/data.py",
    "annolid/services/__init__.py",
    "annolid/services/behavior_agent/__init__.py",
    "annolid/services/behavior_labeling.py",
    "annolid/services/chat_media_probe.py",
    "annolid/services/training_monitor.py",
    "annolid/services/unified_reporting_html.py",
    "annolid/sim2real/exporters.py",
    "annolid/sim2real/playwright_host.py",
    "annolid/tracker/bot_sort.py",
    "annolid/tracker/bot_sort_common.py",
    "annolid/tracker/kalman_filter.py",
    "annolid/tracker/mc_bot_sort.py",
    "annolid/tracking/dino_keypoint_geometry.py",
    "annolid/tracking/dino_keypoint_processor.py",
    "annolid/tracking/dino_keypoint_scoring.py",
    "annolid/tracking/dino_keypoint_tracker.py",
    "annolid/tracking/dino_keypoint_types.py",
    "annolid/tracking/dino_mask_roi.py",
    "annolid/tracking/dino_motion_flow.py",
    "annolid/utils/annotation_store.py",
    "annolid/utils/annotation_store_codec.py",
    "annolid/utils/annotation_store_locking.py",
    "annolid/utils/atomic_io.py",
    "annolid/utils/file_downloads.py",
    "annolid/utils/files.py",
    "annolid/utils/frame_files.py",
)

# Facade modules that must re-export every symbol declared in each submodule's __all__.
FULL_REEXPORT_PARITY_PAIRS: tuple[tuple[str, str], ...] = (
    ("annolid.utils.annotation_store", "annolid.utils.annotation_store_codec"),
    ("annolid.utils.annotation_store", "annolid.utils.annotation_store_locking"),
    (
        "annolid.annotation.pose_interop.labelme",
        "annolid.annotation.pose_interop.labelme_body_parts",
    ),
    (
        "annolid.annotation.pose_interop.labelme",
        "annolid.annotation.pose_interop.labelme_coco_csv",
    ),
    ("annolid.behavior.cohort", "annolid.behavior.transitions"),
    (
        "annolid.engine.cli_commands.parser_builders",
        "annolid.engine.cli_commands.parsers_agent_runtime",
    ),
    (
        "annolid.engine.cli_commands.parser_builders",
        "annolid.engine.cli_commands.parsers_behavior",
    ),
    (
        "annolid.engine.cli_commands.parser_builders",
        "annolid.engine.cli_commands.parsers_data_io",
    ),
    (
        "annolid.engine.cli_commands.parser_builders",
        "annolid.engine.cli_commands.parsers_tracking_pose",
    ),
    (
        "annolid.core.models.adapters.ocria_nano_onnx",
        "annolid.core.models.adapters.ocria_postprocess",
    ),
    ("annolid.tracking.dino_keypoint_tracker", "annolid.tracking.dino_mask_roi"),
    ("annolid.tracking.dino_keypoint_tracker", "annolid.tracking.dino_motion_flow"),
    ("annolid.gui.widgets.pdf_viewer_impl", "annolid.gui.widgets.pdf_web_bridge"),
    ("annolid.gui.widgets.canvas", "annolid.gui.widgets.canvas_interaction"),
    ("annolid.gui.widgets.canvas", "annolid.gui.widgets.canvas_painting"),
    ("annolid.gui.window_base", "annolid.gui.window_layout_mixin"),
    ("annolid.gui.window_base", "annolid.gui.window_state_mixin"),
    ("annolid.gui.window_base", "annolid.gui.window_widgets"),
    (
        "annolid.gui.mixins.annotation_loading_mixin",
        "annolid.gui.mixins.annotation_brain3d_mixin",
    ),
    (
        "annolid.gui.mixins.annotation_loading_mixin",
        "annolid.gui.mixins.annotation_shape_loader",
    ),
    (
        "annolid.gui.mixins.annotation_loading_mixin",
        "annolid.gui.mixins.annotation_zone_overlay_mixin",
    ),
    (
        "annolid.infrastructure.capabilities",
        "annolid.infrastructure.capabilities_installer",
    ),
    (
        "annolid.infrastructure.capabilities",
        "annolid.infrastructure.capabilities_wheelhouse",
    ),
    ("annolid.gui.controllers.menu", "annolid.gui.controllers.menu_ai_tools"),
    ("annolid.gui.controllers.menu", "annolid.gui.controllers.menu_view_analysis"),
    (
        "annolid.gui.widgets.threejs_manager",
        "annolid.gui.widgets.threejs_tiff_payloads",
    ),
    (
        "annolid.gui.widgets.threejs_manager",
        "annolid.gui.widgets.threejs_zarr_payloads",
    ),
    (
        "annolid.gui.widgets.analysis_studio_dialog",
        "annolid.gui.widgets.analysis_studio_runners",
    ),
    (
        "annolid.gui.widgets.analysis_studio_dialog",
        "annolid.gui.widgets.analysis_studio_tabs",
    ),
    (
        "annolid.gui.widgets.training_dashboard",
        "annolid.gui.widgets.training_dashboard_charts",
    ),
    (
        "annolid.gui.widgets.training_dashboard",
        "annolid.gui.widgets.training_dashboard_panels",
    ),
)


def _extract_literal_all(rel_path: str) -> list[str]:
    tree = ast.parse(
        (REPO_ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path
    )
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    assert isinstance(node.value, (ast.List, ast.Tuple)), (
                        f"{rel_path}: __all__ must be a literal list/tuple"
                    )
                    values: list[str] = []
                    for elt in node.value.elts:
                        assert isinstance(elt, ast.Constant) and isinstance(
                            elt.value, str
                        ), f"{rel_path}: __all__ must contain string literals"
                        values.append(elt.value)
                    return values
    raise AssertionError(f"{rel_path}: missing top-level literal __all__")


def test_refactored_modules_define_sorted_literal_all() -> None:
    for rel_path in SORTED_ALL_MODULES:
        names = _extract_literal_all(rel_path)
        assert names, f"{rel_path}: __all__ must not be empty"
        assert len(names) == len(set(names)), f"{rel_path}: duplicate names in __all__"
        assert names == sorted(names), f"{rel_path}: __all__ must be sorted"


def test_facade_modules_preserve_backward_compatible_reexports() -> None:
    for facade_name, sub_name in FULL_REEXPORT_PARITY_PAIRS:
        facade = importlib.import_module(facade_name)
        sub = importlib.import_module(sub_name)
        sub_all = list(getattr(sub, "__all__", ()))
        assert sub_all, f"{sub_name} must define non-empty __all__"
        for sym in sub_all:
            assert hasattr(facade, sym), f"{facade_name} missing re-export {sym!r}"
            assert getattr(facade, sym) is getattr(sub, sym), (
                f"{facade_name}.{sym} does not alias {sub_name}.{sym}"
            )


def test_composed_gui_classes_inherit_extracted_mixins() -> None:
    from annolid.gui.controllers.menu import MenuController
    from annolid.gui.controllers.menu_ai_tools import MenuAiToolsMixin
    from annolid.gui.controllers.menu_view_analysis import MenuViewAnalysisMixin
    from annolid.gui.mixins.annotation_brain3d_mixin import AnnotationBrain3DMixin
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.mixins.annotation_zone_overlay_mixin import (
        AnnotationZoneOverlayMixin,
    )
    from annolid.gui.widgets.canvas import Canvas
    from annolid.gui.widgets.canvas_interaction import CanvasInteractionMixin
    from annolid.gui.widgets.canvas_painting import CanvasPaintingMixin
    from annolid.gui.widgets.pdf_annotation_overlay import PdfAnnotationOverlayMixin
    from annolid.gui.widgets.pdf_viewer_impl import PdfViewerWidget
    from annolid.gui.widgets.pdf_web_bridge import PdfWebBridgeMixin
    from annolid.gui.widgets.threejs_manager import ThreeJsManager
    from annolid.gui.widgets.threejs_tiff_payloads import ThreeJsTiffPayloadMixin
    from annolid.gui.widgets.threejs_zarr_payloads import ThreeJsZarrPayloadMixin
    from annolid.gui.window_base import AnnolidWindowBase
    from annolid.gui.window_layout_mixin import WindowLayoutMixin
    from annolid.gui.window_state_mixin import WindowStateMixin

    assert issubclass(Canvas, (CanvasInteractionMixin, CanvasPaintingMixin))
    assert issubclass(AnnolidWindowBase, (WindowLayoutMixin, WindowStateMixin))
    assert issubclass(
        AnnotationLoadingMixin, (AnnotationBrain3DMixin, AnnotationZoneOverlayMixin)
    )
    assert issubclass(MenuController, (MenuAiToolsMixin, MenuViewAnalysisMixin))
    assert issubclass(
        ThreeJsManager, (ThreeJsTiffPayloadMixin, ThreeJsZarrPayloadMixin)
    )
    assert issubclass(PdfViewerWidget, (PdfWebBridgeMixin, PdfAnnotationOverlayMixin))
