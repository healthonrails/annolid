# Annolid GUI Decomposition Plan

> **Note:** For the canonical four-layer architecture and full migration inventory across GUI, CLI, services, and infrastructure, see [Architecture Layers](architecture_layers.md).

## Current State
- `annolid/gui/app.py` and `annolid/gui/window_base.py` coordinate the desktop shell by composing mixins (`annolid/gui/mixins/`), typed feature setups (`annolid/gui/features/`), and 20+ dedicated feature controllers under `annolid/gui/controllers/`.
- Plain window controllers inherit a shared base (`WindowControllerBase` in `annolid/gui/controllers/_binding.py`) instead of repeating `__init__`, translation, parent-widget, window-liveness, and status-bar forwarding helpers.
- Background GUI jobs across Studio dialogs and widgets share standardized `QThread` workers and shutdown helpers (`CallableTaskThread`, `NamedTaskThread`, `StudioTaskThread`, `retire_worker_thread` in `annolid/gui/qt_threads.py`).
- Large Canvas, PDF Viewer, and Studio dialogs are decomposed into focused companion mixins while preserving existing widget/dialog entry points and signal contracts:
  - `annolid/gui/widgets/canvas.py` → `canvas_interaction.py`, `canvas_painting.py`, `canvas_overlays.py`, `canvas_context_menu.py`, `canvas_frame_edit_mixin.py`
  - `annolid/gui/widgets/canvas_ai_prompts.py` → `canvas_ai_async_jobs.py` + `canvas_sam_and_similarity.py`
  - `annolid/gui/widgets/pdf_viewer_impl.py` & `pdf_manager.py` → `pdf_web_bridge.py`, `pdf_annotation_overlay.py`, `pdf_speech_controller.py`, `pdf_viewer_bridge.py`, `pdf_settings_popover.py`
  - `annolid/gui/widgets/pose_workbench_dialog.py` → `pose_workbench_tabs.py`
  - `annolid/gui/widgets/train_model_dialog.py` → `train_model_panels.py`, `train_model_dino_panel.py`, `train_model_extra_panels.py`
  - `annolid/gui/widgets/llm_settings_dialog.py` → `llm_settings_provider_tabs.py`
- GUI chat surfaces (`ai_chat_backend.py`, `ai_chat_widget.py`, `ai_chat_manager.py`, `llm_settings_dialog.py`, `web_viewer.py`) route through `annolid.services` and `annolid.infrastructure` facades rather than importing `annolid.core.agent` directly.

## Guiding Principles
- Keep grouping code by responsibility: entry/bootstrap (`launcher.py`), window mixins & feature setups (`mixins/`, `features/`), controllers (`controllers/`), services (`annolid/services/`), and presentation widgets (`widgets/`).
- Inherit `WindowControllerBase` for new window controllers and use `annolid/gui/qt_threads.py` for background work.
- Preserve lean `annolid[gui]` and frozen bundle boundaries: never add eager top-level `torch`, `pandas`, or `matplotlib` imports inside `annolid/gui/`.
- Preserve external behaviour while extracting modules; prefer compatibility facades/mixins and focused headless Qt regression tests (`QT_QPA_PLATFORM=offscreen`).

## Completed Milestones
- [x] **Bootstrap & entry split**: `annolid/gui/launcher.py`, `annolid/gui/window_base.py`, and modular `annolid/gui/features/` (`video`, `viewers`, `annotation`, `search`, `timeline`).
- [x] **Controller extraction**: `TrackingController`, `MenuController`, `FlagsController`, `DinoController`, plus 20+ specialized controllers unified on `WindowControllerBase`.
- [x] **Shared worker threading**: `CallableTaskThread`, `NamedTaskThread`, `StudioTaskThread`, and `retire_worker_thread` in `annolid/gui/qt_threads.py`.
- [x] **Chat, PDF Viewer & Studio dialog decomposition**: service/infrastructure facades for chat surfaces, floating toolbar popover + bridge/speech/overlay split for the PDF viewer, plus extracted interaction/painting/tab/panel/job mixins for Canvas, Pose Workbench, Train Model, and LLM Settings dialogs.
- [x] **Headless Qt contract tests & quality ratchet**: domain-organized controller, threading, lean-import (`tests/test_lean_install_imports.py`), and dialog-mixin test coverage under `tests/`, backed by `scripts/check_quality_ratchet.py`.

## Remaining Opportunities
1. Continue trimming remaining large widget modules (`colab_studio_dialog.py`, `ai_chat_widget.py`, and remaining sections of `canvas.py`) into focused presentation mixins where clear seams exist.
2. Keep replacing any remaining direct `core` or ad-hoc utility calls inside GUI widgets with `annolid.services`, `annolid.infrastructure`, `annolid.utils.video_probe`, and `annolid.utils.coerce`.
3. Keep `docs/architecture_layers.md` and `AGENTS.md` updated as new controllers, services, or shared foundations land.
