# Architecture Layers

Annolid now defines four top-level layers with explicit intent:

1. `annolid.domain`
2. `annolid.services`
3. `annolid.interfaces`
4. `annolid.infrastructure`

## Layer responsibilities

- `annolid.domain`
  - Business schema/types and invariant-centric models (project schema, events, tracks, keypoints, timelines, datasets).
  - Concrete modules: `project_schema`, `behavior_events`, `tracks`, `keypoints`, `timelines`, `datasets`.
- `annolid.services`
  - Orchestration use-cases that interfaces call (`agent` pipeline, behavior `time_budget`, and future tracking/export/search workflows).
  - Concrete modules: `inference`, `training`, `export`, `search`, `tracking`, `agent`.
- `annolid.interfaces`
  - User-facing and transport-facing adapters (GUI, CLI, bots, background jobs).
  - Concrete modules: `gui`, `cli`, `background`, `bot`.
- `annolid.infrastructure`
  - Filesystem/persistence/runtime patching/model download/external API adapters.
  - Concrete modules: `filesystem`, `persistence`, `runtime`, `model_downloads`, `external_apis`.

## Rules

- Interfaces call services, not each other.
- Services may depend on domain and infrastructure.
- Domain must stay framework-agnostic.
- Infrastructure must not import GUI code.

## Migration status

- Shared service in place: `annolid.services.agent.run_agent_pipeline`
  - Used by both GUI (`AgentAnalysisMixin`) and CLI (`annolid-run agent`).
- Shared service in place: `annolid.services.time_budget.compute_behavior_time_budget_report`
  - Used by GUI behavior time-budget dialog/export path.
- Shared service in place: `annolid.services.export.export_glitter2_nix`
  - Used by GUI (`WorkflowActionsMixin.glitter2`), CLI (`annolid-run glitter2-export`, `annolid/main.py --tracks2glitter`), and batch postprocessing (`annolid/postprocessing/batch_processing.py`) instead of direct GUI/CLI calls into `annolid.postprocessing.glitter`.
- Shared service in place: `annolid.services.embedding_search.run_embedding_search`
  - Used by GUI frame-similarity/embedding search worker.
- Shared service in place: `annolid.services.tracking.*`
  - Used by GUI and background tracking setup/execution paths (`prediction_execution_mixin`, `TrackAllWorker`, `jobs/tracking_worker.py`).
- Shared service in place: `annolid.services.agent_admin.*`
  - Used by the CLI agent security/secret-management commands instead of direct `core.agent` imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.agent_workspace.*`
  - Used by the CLI agent skills/feedback/memory commands instead of direct `core.agent` imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.agent_eval.*`
  - Used by the CLI agent eval commands instead of direct `core.agent.eval.*` imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.agent_update.*`
  - Used by the CLI update commands instead of direct `core.agent.update_manager.*` imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.agent_bridge.run_agent_acp_bridge`
  - Used by the CLI ACP bridge command instead of direct `core.agent.acp_stdio_bridge` imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.agent_cron.*`
  - Used by the CLI agent onboard/status/cron commands instead of direct `core.agent.cron`, workspace bootstrap, and utils imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.agent_tooling.validate_agent_tools`
  - Used by the CLI agent tool validation command instead of direct `core.agent.tools.*` imports in `annolid/engine/cli.py`.
- Shared service in place: `annolid.services.chat_runtime.*`
  - Used by the GUI chat backend for workspace/config root resolution instead of embedding that bootstrap logic directly in `annolid/gui/widgets/ai_chat_backend.py`.
- Shared service in place: `annolid.services.chat_provider_runtime.*`
  - Used by the GUI chat backend for provider kind resolution, fast-mode execution, provider fallback, and direct provider chat calls instead of importing `core.agent.gui_backend.provider_*` modules directly.
- Shared service in place: `annolid.services.chat_session.*`
  - Used by the GUI chat backend for session-store bootstrap, outbound chat event emission, history loading, and turn persistence instead of importing `core.agent.session_manager` and `core.agent.gui_backend.session_io` directly.
- Shared service in place: `annolid.services.chat_widget_bridge.*`
  - Used by the GUI chat backend for widget slot invocation, GUI context payload assembly, direct-command dispatch, and sync-awaitable bridging instead of importing `core.agent.gui_backend.widget_bridge`, `direct_commands`, and the direct-command router directly.
- Shared service in place: `annolid.services.chat_web_pdf.*`
  - Used by the GUI chat backend for web view actions, PDF actions, and URL/PDF opener orchestration instead of importing `core.agent.gui_backend.tool_handlers_web_pdf` and `tool_handlers_openers` directly.
- Shared service in place: `annolid.services.chat_video.*`
  - Used by the GUI chat backend for video open/resolve flow and segment-track/behavior-label workflow orchestration instead of importing `core.agent.gui_backend.tool_handlers_video` and `tool_handlers_video_workflow` directly.
- Shared service in place: `annolid.services.chat_controls.*`
  - Used by the GUI chat backend for chat control actions such as prompt/model/frame updates, AI text segmentation, and next-frame tracking instead of importing `core.agent.gui_backend.tool_handlers_chat_controls` directly.
- Shared service in place: `annolid.services.chat_arxiv.*`
  - Used by the GUI chat backend for arXiv search and local PDF discovery instead of importing `core.agent.gui_backend.tool_handlers_arxiv` directly.
- Shared service in place: `annolid.services.chat_citations.*`
  - Used by the GUI chat backend for citation extraction, normalization, listing, and persistence orchestration instead of importing `core.agent.gui_backend.tool_handlers_citations` directly.
- Shared service in place: `annolid.services.chat_filesystem.*`
  - Used by the GUI chat backend for filesystem rename actions instead of importing `core.agent.gui_backend.tool_handlers_filesystem` directly.
- Shared service in place: `annolid.services.chat_realtime.*`
  - Used by the GUI chat backend for realtime stream/log actions instead of importing `core.agent.gui_backend.tool_handlers_realtime` directly.
- Shared service in place: `annolid.services.chat_shapes.*`
  - Used by the GUI chat backend for in-canvas shape selection/listing/edit actions instead of importing `core.agent.gui_backend.tool_handlers_shapes` directly.
- Shared service in place: `annolid.services.chat_shape_files.*`
  - Used by the GUI chat backend for shape-file listing/relabel/delete actions instead of importing `core.agent.gui_backend.tool_handlers_shape_files` directly.
- Shared service in place: `annolid.services.chat_agent_core.*`, `chat_backend_support.*`, `chat_bot_commands.*`, `chat_devtools.*`, and `chat_manager_runtime.*`
  - Used by the GUI chat backend, chat widget, and chat manager for provider state, tool registry/policy, GUI backend helper logic, Vault-safe `/remember`/`/memory`/routine/swarm commands, dev-tool execution, and background messaging/channel runtime instead of importing `core.agent` modules directly from GUI code.
- Core agent foundations in place:
  - `annolid/core/agent/security_redaction.py`: unified stdlib-only secret detection and Vault-vs-Memory redaction guard shared across providers, diagnostics, bus, memory, dreaming, routines, and meta-learning.
  - `annolid/core/agent/stream_progress.py`: ordered FIFO streaming progress, `<think>` tag parsing, and structured event dispatch extracted from `tool_execution.py`.
  - `annolid/core/agent/routines.py`: Learn-by-Watching routine trajectory recorder, parameter generalizer, and safe-YAML `SKILL.md` compiler.
  - `annolid/core/agent/providers/model_capabilities.py`: declarative model-capability resolver for xAI Grok, OpenAI, Anthropic, Gemini, and local Ollama/vLLM runtimes.
- Infrastructure wrappers in place: `annolid.infrastructure.agent_config.*` and `agent_workspace.*`
  - Used by the chat backend, chat widget, settings dialog, web viewer, and chat manager for config/workspace access instead of importing `core.agent.config` and `core.agent.utils` directly from GUI code.
- GUI chat surfaces migrated:
  - `annolid/gui/widgets/ai_chat_backend.py`
  - `annolid/gui/widgets/ai_chat_widget.py`
  - `annolid/gui/widgets/ai_chat_manager.py`
  - `annolid/gui/widgets/ai_chat_session_dialog.py`
  - `annolid/gui/widgets/llm_settings_dialog.py`
  - `annolid/gui/widgets/web_viewer.py`
  - These now consume `annolid.services` and `annolid.infrastructure` wrappers rather than `annolid.core.agent` directly.
- GUI feature setup extraction in place:
  - `annolid/gui/features/video.py`
  - `annolid/gui/features/viewers.py`
  - `annolid/gui/features/annotation.py`
  - `annolid/gui/features/search.py`
  - `annolid/gui/features/timeline.py`
  - `AnnolidWindow` now composes these through `GuiFeatureDeps` and records typed feature state objects in `self.feature_states`.
- Shared GUI controller and background worker foundations in place:
  - `annolid/gui/controllers/_binding.py` (`WindowControllerBase`) provides the shared window-forwarding base inherited by 20+ GUI controllers.
  - `annolid/gui/qt_threads.py` (`CallableTaskThread`, `NamedTaskThread`, `StudioTaskThread`, `retire_worker_thread`) centralizes background `QThread` execution and clean thread teardown across Studio dialogs and widgets.
- Shared lean detector foundation in place (`annolid.detector`, lazy PEP 562 package exports, stdlib + NumPy at import time):
  - `annolid/detector/base.py` (`BaseBoxDetector`, `TextPromptDetector`, image normalization/loading, optional `stop_event` dispatch).
  - `annolid/detector/checkpoints.py` (`resolve_detector_checkpoint`, `bundled_bert_tokenizer_path`, `GROUNDING_DINO_SPECIAL_TOKEN_IDS`) unifying local, Model Zoo, and cache checkpoint lookup with atomic cancellable downloads.
  - `annolid/detector/text_prompt.py` (`normalize_prompt_output_mode`, `normalize_prompt_boxes`, `extract_boxes_from_shapes`, `collect_detector_candidates`, `boxes_to_candidates`, `scored_boxes_to_candidates`).
  - `annolid/detector/tiling.py` (`compute_tile_windows`, `offset_tile_candidates`, `run_tiled_detections`, `summarize_detections`) for overlapping tiled inference, seam NMS deduplication, and count summaries across `GroundingDINO` and `ObjectCounter` (CountGD).
  - `annolid/detector/countgd_runtime.py` providing lean CountGD config parsing, token/score filtering, offline BERT config/tokenizer resolution, and backward-compatible re-exports.
- Shared lean utility foundations in place:
  - `annolid/utils/coerce.py` (`safe_float`, `safe_int`, `utc_now_iso`) for pure-stdlib numeric coercion and UTC ISO-8601 timestamps.
  - `annolid/utils/video_probe.py` (`VideoMetadata`, `open_video_capture`, `probe_capture_metadata`, `probe_video_metadata`, `seek_capture_frame`) for centralized OpenCV video probing and frame seeking with deterministic `VideoCapture` cleanup.
  - `annolid/utils/devices.py` (`resolve_device_str`, `clear_device_cache`) for unified PyTorch/ONNX device selection and cache release.
- Decomposed domain, CLI, segmentation, and Studio dialog modules (preserving public entry-point facades and re-exports):
  - Agent CLI tool: `annolid/core/agent/tools/annolid_run.py` delegates policy/validation to `annolid_run_policy.py` and execution/sandboxing to `annolid_run_sandbox.py`.
  - CLI commands & parsers: `annolid/engine/cli_commands/behavior_ops.py` delegates to `behavior_ethogram_ops.py`, `tracking_analytics_ops.py`, and `pose_ops.py`; `parsers_tracking_pose.py` delegates to `parsers_tracking.py`, `parsers_body_parts.py`, and `parsers_pose.py`.
  - YOLO segmentation runner: `annolid/segmentation/yolos.py` composes `yolo_result_extractors.py` and `yolo_video_runner.py`.
  - DINO keypoint tracker: `annolid/tracking/dino_keypoint_tracker.py` composes `dino_keypoint_features.py` (`DinoKeypointFeatureMixin`) and `dino_keypoint_refinement.py` (`DinoKeypointRefinementMixin`), preserving lean zero-`torch` package imports.
  - LabelMe → YOLO converter: `annolid/annotation/labelme2yolo.py` composes `labelme2yolo_io.py` (`Labelme2YoloIOMixin`) and `labelme2yolo_pose.py` (`Labelme2YoloPoseMixin`).
  - Canvas & Studio dialogs: `annolid/gui/widgets/canvas_ai_prompts.py` composes `canvas_ai_async_jobs.py` and `canvas_sam_and_similarity.py`; `canvas.py` delegates to `canvas_interaction.py`, `canvas_painting.py`, `canvas_overlays.py`, `canvas_context_menu.py`, and `canvas_frame_edit_mixin.py`; `pose_workbench_dialog.py` composes `pose_workbench_tabs.py`; `train_model_dialog.py` composes `train_model_panels.py`, `train_model_dino_panel.py`, and `train_model_extra_panels.py`; `llm_settings_dialog.py` composes `llm_settings_provider_tabs.py`.
  - PDF reader, background OCR & Voice/TTS stack: `annolid/gui/widgets/pdf_viewer_impl.py` composes `pdf_web_bridge.py`, `pdf_annotation_overlay.py`, `pdf_speech_controller.py`, and `pdf_viewer_bridge.py`, while `pdf_manager.py` hosts the toolbar-triggered floating `pdf_settings_popover.py` (`Reader`, `Voice`, `View`, `Log`, `Files` tabs) so the document fills the window by default. Interruptible daemon workers in `pdf_speech_controller.py`, `pdf_viewer_bridge.py`, and `annolid/agents/audio_playback.py` guarantee responsive app teardown, and `annolid/agents/neutts_tts.py` / `neutts_catalog.py` provide on-device NeuTTS multilingual synthesis and auto-transcribed voice cloning.
- Preventive architecture & hygiene ratchet (`scripts/check_quality_ratchet.py`):
  - Single-pass stdlib-only AST checker verifying layer boundaries, forbidden GUI eager imports, zero bare or broad silent `except: pass`, module (`<= 2500` LOC) and function (`< 470` LOC) caps, PySide6 `== Qt.Checked` avoidance, safe `torch.load` / `subprocess` / I/O usage, and `QThread` hygiene; paired with domain-organized test modules including consolidated `tests/test_lean_install_imports.py` and `tests/test_module_exports_contracts.py`.
- Stable architecture wrappers in place:
  - `annolid.domain.*` re-exports canonical schema/event/track/keypoint/timeline/dataset types.
  - `annolid.services.*` exposes inference/training/export/search/tracking/agent APIs.
  - `annolid.interfaces.*` exposes GUI/CLI/background/bot entry points.
  - `annolid.infrastructure.*` exposes filesystem/persistence/runtime/download/API adapters.

## Next migration tranche

- Keep moving remaining GUI modules toward `annolid.domain`, `annolid.services`, and `annolid.infrastructure` wrappers instead of direct `core` or `utils` imports.
- Reuse `WindowControllerBase`, `annolid/gui/qt_threads.py`, `annolid/detector/` helpers, `annolid/utils/coerce.py`, `annolid/utils/video_probe.py`, and `annolid/utils/devices.py` when adding new features instead of introducing ad-hoc copies.
- When new chat/tooling features are added, land them in the service/infrastructure facades first rather than importing `annolid.core.agent` from widgets or dialogs.
- Keep `annolid/interfaces.*` as the public entry surfaces; avoid importing `annolid.interfaces` from the concrete GUI/CLI implementation modules themselves to prevent cycles.
