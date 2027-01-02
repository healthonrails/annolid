"""Lean-install import isolation contracts for Annolid core, GUI, frozen bundle, and stdlib modules."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

_OPTIONAL_ML_AND_IO_EXTRAS: set[str] = {
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "matplotlib",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "gdown",
    "tensorboard",
    "openai",
    "anthropic",
    "google",
    "ollama",
    "lancedb",
    "pyarrow",
    "tantivy",
    "fitz",
    "pyvips",
    "openslide",
    "ffpyplayer",
    "onnxruntime",
    "transformers",
    "diffusers",
    "accelerate",
    "safetensors",
    "sounddevice",
    "soundfile",
    "speech_recognition",
    "bleach",
    "librosa",
    "numba",
    "pocket_tts",
}


def _run_lean_import_probe(
    *,
    blocked: set[str],
    targets: list[str],
    block_prefixes: bool = False,
) -> None:
    """Import ``targets`` in an isolated subprocess while blocking ``blocked`` modules."""
    if block_prefixes:
        match_expr = (
            "any(fullname == p or fullname.startswith(p + '.') for p in BLOCKED)"
        )
    else:
        match_expr = "fullname.split('.', 1)[0] in BLOCKED"

    probe = textwrap.dedent(
        f"""
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {sorted(blocked)!r}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if {match_expr}:
                    raise ModuleNotFoundError(
                        f"Blocked optional dep: {{fullname}}", name=fullname
                    )
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in {targets!r}:
            importlib.import_module(mod)
        print("LEAN_IMPORT_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "LEAN_IMPORT_OK" in proc.stdout


def test_lean_install_entrypoints_import_without_optional_extras() -> None:
    """Core CLI, GUI, agent-tools, sim2real, OCRia, and service entrypoints must
    import cleanly when optional ML/scientific/cloud/audio/PDF extras are unavailable."""
    _run_lean_import_probe(
        blocked=_OPTIONAL_ML_AND_IO_EXTRAS,
        targets=[
            "annolid.main",
            "annolid.engine.cli",
            "annolid.engine.cli_commands",
            "annolid.engine.cli_commands.agent_ops",
            "annolid.engine.cli_commands.behavior_ops",
            "annolid.engine.cli_commands.parser_builders",
            "annolid.engine.cli_commands.runtime_ops",
            "annolid.engine.models.image_edit",
            "annolid.image_editing",
            "annolid.image_editing.dreamlite2",
            "annolid.interfaces.cli",
            "annolid.interfaces.cli.engine",
            "annolid.gui.launcher",
            "annolid.gui.app",
            "annolid.core.agent.tools",
            "annolid.gui.widgets.audio",
            "annolid.gui.widgets.ai_chat_widget",
            "annolid.annotation.polygons",
            "annolid.behavior.cohort",
            "annolid.behavior.stats",
            "annolid.behavior.transitions",
            "annolid.colab.service",
            "annolid.sim2real",
            "annolid.sim2real.exporters",
            "annolid.sim2real.generators",
            "annolid.sim2real.playwright_host",
            "annolid.services.training_monitor_cli",
            "annolid.simulation",
            "annolid.simulation.mouse_brain",
            "annolid.simulation.mouse_mujoco_atlas",
            "annolid.segmentation.mouse_part_network",
            "annolid.core.models.adapters.ocria_preprocess",
            "annolid.core.models.adapters.ocria_postprocess",
            "annolid.core.models.adapters.ocria_nano_onnx",
        ],
    )


def test_lean_install_frozen_bundle_and_gui_submodules_without_pandas() -> None:
    """Frozen desktop bundle and extracted GUI/CLI/caption/storage/tracking modules
    must import without pandas, matplotlib, torch, or other optional extras."""
    _run_lean_import_probe(
        blocked=_OPTIONAL_ML_AND_IO_EXTRAS | {"pandas"},
        targets=[
            "annolid.annotation.pose_interop.deeplabcut",
            "annolid.annotation.pose_interop.labelme",
            "annolid.annotation.pose_interop.labelme_body_parts",
            "annolid.annotation.pose_interop.labelme_coco_csv",
            "annolid.behavior.external_data",
            "annolid.behavior.external_data_sync",
            "annolid.core.agent.tools.analytics_reporting",
            "annolid.datasets.importers.deeplabcut_training_data",
            "annolid.domain.datasets",
            "annolid.domain.tracks",
            "annolid.engine.cli_commands.parser_builders",
            "annolid.engine.cli_commands.parsers_agent_runtime",
            "annolid.engine.cli_commands.parsers_behavior",
            "annolid.engine.cli_commands.parsers_data_io",
            "annolid.engine.cli_commands.parsers_tracking_pose",
            "annolid.gui.annotation_shape_loader",
            "annolid.gui.controllers.frame_annotation_cache_controller",
            "annolid.gui.controllers.menu",
            "annolid.gui.controllers.menu_ai_tools",
            "annolid.gui.controllers.menu_view_analysis",
            "annolid.gui.controllers.tracking_data",
            "annolid.gui.dino_patch_service",
            "annolid.gui.mixins.annotation_brain3d_mixin",
            "annolid.gui.mixins.annotation_loading_mixin",
            "annolid.gui.mixins.annotation_shape_loader",
            "annolid.gui.mixins.annotation_zone_overlay_mixin",
            "annolid.gui.widgets.ai_chat_prompts",
            "annolid.gui.widgets.ai_chat_providers",
            "annolid.gui.widgets.ai_chat_tool_runner",
            "annolid.gui.widgets.analysis_studio_dialog",
            "annolid.gui.widgets.analysis_studio_runners",
            "annolid.gui.widgets.analysis_studio_tabs",
            "annolid.gui.widgets.canvas",
            "annolid.gui.widgets.canvas_frame_edit_mixin",
            "annolid.gui.widgets.canvas_interaction",
            "annolid.gui.widgets.canvas_painting",
            "annolid.gui.widgets.caption",
            "annolid.gui.widgets.caption_tasks",
            "annolid.gui.widgets.caption_theme",
            "annolid.gui.widgets.image_editing_widget",
            "annolid.gui.widgets.place_preference_dialog",
            "annolid.gui.widgets.rich_text_renderer",
            "annolid.gui.widgets.threejs_manager",
            "annolid.gui.widgets.threejs_tiff_payloads",
            "annolid.gui.widgets.threejs_zarr_payloads",
            "annolid.gui.widgets.training_dashboard",
            "annolid.gui.widgets.training_dashboard_charts",
            "annolid.gui.widgets.training_dashboard_panels",
            "annolid.gui.window_base",
            "annolid.gui.window_layout_mixin",
            "annolid.gui.window_state_mixin",
            "annolid.gui.window_widgets",
            "annolid.gui.workers",
            "annolid.jobs.tracking_worker",
            "annolid.postprocessing.pose_label_qc",
            "annolid.postprocessing.track_qc",
            "annolid.postprocessing.track_qc_checks",
            "annolid.postprocessing.track_qc_report",
            "annolid.segmentation.SAM",
            "annolid.segmentation.body_parts",
            "annolid.segmentation.body_parts_geometry",
            "annolid.segmentation.body_parts_pose",
            "annolid.segmentation.body_parts_scoring",
            "annolid.services.caption_service",
            "annolid.services.video_frame_edits",
            "annolid.tracker.base",
            "annolid.tracker.point_tracking_processor",
            "annolid.tracker.tapnext_onnx.track",
            "annolid.tracking.dino_keypoint_geometry",
            "annolid.tracking.dino_keypoint_processor",
            "annolid.tracking.dino_keypoint_scoring",
            "annolid.utils.annotation_store",
            "annolid.utils.annotation_store_codec",
            "annolid.utils.annotation_store_locking",
        ],
    )


def test_lean_install_qt_free_and_stdlib_only_modules() -> None:
    """Agent runtime/chat helpers must stay Qt-free, and capabilities modules
    must import with Python stdlib only."""
    qt_mods = {"qtpy", "PySide6", "PyQt5", "PyQt6", "tkinter"}
    _run_lean_import_probe(
        blocked=_OPTIONAL_ML_AND_IO_EXTRAS | {"pandas"} | qt_mods,
        targets=[
            "annolid.core.agent.loop",
            "annolid.core.agent.memory_consolidator",
            "annolid.core.agent.session_store",
            "annolid.core.agent.subagent_orchestrator",
            "annolid.core.agent.tool_execution",
            "annolid.services.chat_media_probe",
        ],
        block_prefixes=True,
    )
    _run_lean_import_probe(
        blocked=(
            _OPTIONAL_ML_AND_IO_EXTRAS
            | {"pandas", "numpy", "cv2", "PIL", "yaml", "annolid.gui"}
            | qt_mods
        ),
        targets=[
            "annolid.infrastructure.capabilities",
            "annolid.infrastructure.capabilities_installer",
            "annolid.infrastructure.capabilities_wheelhouse",
        ],
        block_prefixes=True,
    )
