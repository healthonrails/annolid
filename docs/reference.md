# Reference

This page collects the current operational reference points for Annolid.

## Commands

Primary entry points:

- `annolid`: launch the GUI
- `annolid-run`: run plugin-based training and inference workflows

Common CLI discovery commands:

```bash
annolid --help
annolid-run --help
annolid-run list-models
annolid-run help train
annolid-run help predict
annolid-run help train <model>
annolid-run help predict <model>
```

Model help details:

- Built-in model plugins now show curated quick-reference groups before the
  full flag list.
- Older forms such as `annolid-run train <model> --help-model` remain
  supported.
- Plugin-author contract and examples: [Model Plugin Help](model_plugin_help.md)

Agent-side CLI execution:

- [Annolid Agent and annolid-run](agent_annolid_run.md)

Multi-animal track quality control, active-learning review queue, and headless track repair commands:

```bash
annolid-run track-qc ./session_frames/ --expected-instances 2 --pose-schema pose_schema.json --review-csv review_queue.csv --out track_qc.json
annolid-run repair-tracks ./session_frames/ --expected-instances 2
annolid-run repair-tracks ./session_frames/ --expected-instances 2 --apply
annolid-run repair-tracks ./session_frames/ --mode governor --policy policy.json --zones zones.json --apply
```

Behavior analytics, quality control, inter-rater reliability, and cohort aggregation commands:

```bash
annolid-run time-budget exported_events.csv --schema project.annolid.json -o time_budget.csv
annolid-run behavior-qc exported_events.csv --schema project.annolid.json --strict --out qc_report.json
annolid-run behavior-irr rater_1.csv rater_2.csv --schema project.annolid.json --bin-seconds 0.1 --csv-out irr_summary.csv
annolid-run behavior-cohort ./scored_csvs/ --metadata-csv unblind_key.csv --summary-csv cohort_summary.csv --transitions-csv cohort_transitions.csv
```

Project health diagnostics, NDJSON annotation store compaction, dual-storage sync/merge, run-comparison diff, and checksummed snapshot/restore commands (see [Project Health, Diff, Merge, and Annotation Operations](project_health_and_annotation_ops.md)):

```bash
annolid-run doctor ./my_project/ --training-ready
annolid-run doctor ./my_project/ --fix --compact --dry-run
annolid-run doctor ./my_project/ --fix --compact --output doctor_report.json
annolid-run annotations compact ./session_results/ --dry-run
annolid-run annotations compact ./session_results/ --salvage-corrupt
annolid-run annotations diff ./baseline_results/ ./candidate_results/ --iou-threshold 0.5 --review-csv divergent_frames.csv --report-html diff_report.html --output diff_report.json
annolid-run annotations materialize ./session_results/ --to-json --output ./exported_json/
annolid-run annotations materialize ./exported_json/ --to-ndjson --output ./session_results/
annolid-run annotations merge ./rater_a/ ./rater_b/ --output ./merged_results/ --strategy union --dry-run
annolid-run annotations relabel ./session_results/ --from mouse_old --to mouse_1 --dry-run
annolid-run annotations snapshot ./my_project/ --output ./backups/session1_snapshot.zip
annolid-run annotations restore ./backups/session1_snapshot.zip --output ./my_project/ --dry-run
annolid-run annotations split ./my_yolo/data.yaml --output ./my_yolo_clean/ --val-ratio 0.2 --seed 42 --dry-run
```

Security-focused agent commands:

```bash
annolid-run agent-security-check
annolid-run agent-security-audit
annolid-run agent-security-audit --fix
annolid-run agent-secrets-audit
annolid-run agent-box-auth-url --redirect-uri https://your-app.example.com/oauth/callback
annolid-run agent-box-auth-url --authorize-base-url https://my_org_xxx.account.box.com --redirect-uri https://your-app.example.com/oauth/callback
annolid-run agent-box-auth-url --open-browser --redirect-uri https://your-app.example.com/oauth/callback
annolid-run agent-box-auth-exchange --redirect-uri https://your-app.example.com/oauth/callback --code <auth_code>
annolid-run agent-box-auth-exchange --authorize-base-url https://my_org_xxx.account.box.com --redirect-uri https://your-app.example.com/oauth/callback --code <auth_code>
annolid-run agent-box-token-refresh
```

The Agent Runtime settings dialog includes Box auth host, client ID, client secret, and redirect URI fields so the GUI auth button can reuse the same values after Annolid restarts. The redirect URI defaults to `http://localhost:8765/oauth/callback` and includes a copy button for pasting into the Box app registration page. When that redirect points to localhost, Annolid starts a temporary local callback listener so Box can complete the OAuth round trip instead of showing a connection error page. Use `http://` for localhost callbacks; `https://localhost/...` is not supported by the local listener.

ACP bridge command:

```bash
annolid-run agent acp bridge --workspace /path/to/repo
```

## Important Config Files

For full precedence rules, CLI `--run-config` templates, environment variables, and secret hygiene, see the [Configuration Guide](configuration.md).

- LLM and Annolid Bot model settings:
  `~/.annolid/llm_settings.json`
- Global environment fallback for provider keys:
  `~/.annolid/.env`
- Annolid agent runtime and channel config:
  `~/.annolid/config.json`
- Annolid agent local private secret store:
  `~/.annolid/agent_secrets.json`
- Annolid agent shared Google OAuth credentials:
  `~/.annolid/agent/google_oauth_credentials.json`
- Annolid agent shared Google OAuth cached token:
  `~/.annolid/agent/google_oauth_token.json`
- Annolid agent sessions directory:
  `~/.annolid/sessions/`
- TTS and voice profile settings:
  `~/.annolid/tts_settings.json` and `~/.annolid/voice_profiles.json`
- LabelMe/GUI-style user config:
  `~/.labelmerc`
- Reproducible CLI model run templates:
  `annolid/configs/runs/*.yaml`

## Current Docs Pages

- [Installation](installation.md)
- [Configuration Guide](configuration.md)
- [uv Setup](install_with_uv.md)
- [One-Line Installer](one_line_install_choices.md)
- [Workflows](workflows.md)
- [Pretrained Model Zoo](model_zoo.md)
- [Architecture Layers](architecture_layers.md)
- [Project Health, Diff, Merge & Snapshots](project_health_and_annotation_ops.md)
- [Featured Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md)
- [Reporting and Statistics](reporting_and_statistics.md)
- [Two-Mouse 3D Simulation](two_mice_simulation.md)
- [Simulation and FlyBody](simulation_flybody.md)
- [Instance Body Part Segmentation](body_part_segmentation.md)
- [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md)
- [Bidirectional Cutie Verification](bidirectional_cutie.md)
- [Cutie Mask-Guided Pose ID Audit](cutie_pose_id_audit.md)
- [YOLO & YOLOE Fine-Tuning and Inference](yolo_workflow.md)
- [Pose Estimation Workflow](pose_estimation_workflow.md)
- [DeepLabCut, SLEAP & Pose Interoperability](pose_interoperability.md)
- [Keypoint-MoSeq Studio](keypoint_moseq.md)
- [COCO Data Flow](coco_data_flow.md)
- [Local OCR (`OCRia-nano-1`)](ocr_ocria_nano.md)
- [Voice, TTS & Narration Studio](voice_and_narration.md)
- [Tutorial Video Studio](tutorial_video_studio.md)
- [Explainer Video Studio](explainer_video_studio.md)
- [Tutorials](tutorials.md)
- [Zone Analysis](zone_analysis.md)
- [Identity Repair and Governor](identity_governor.md)
- [MCP](mcp.md)
- [Model Plugin Help](model_plugin_help.md)
- [Codex and ACP](codex_and_acp.md)
- [Agent Calendar](agent_calendar.md)
- [Agent Box](agent_box.md)
- [Agent Secrets](agent_secrets.md)
- [Agent Security](agent_security.md)
- [SAM 3D](sam3d.md)
- [Brain 3D Reconstruction](brain_3d_reconstruction.md)
- [Deployment](deployment.md)

## Current Bot/Agent Surfaces

Annolid Bot currently spans:

- GUI chat dock in the desktop app,
- optional background channels such as Zulip and WhatsApp,
- MCP integrations,
- browser/web tooling when configured,
- automation scheduling and auxiliary services defined in the agent config.

The current Zulip UI flow is part of the Annolid Bot dock and depends on the Zulip channel block in `~/.annolid/config.json`.

## Selected Repository Paths

- GUI code: `annolid/gui/` (`controllers/_binding.py`, `qt_threads.py`, `mixins/`, `features/`, `widgets/`)
- Bot widget code: `annolid/gui/widgets/ai_chat_widget.py`
- Shared detector & text-prompt stack: `annolid/detector/` (`base.py`, `checkpoints.py`, `text_prompt.py`, `tiling.py`, `countgd_runtime.py`, `grounding_dino.py`)
- Shared lean utilities: `annolid/utils/` (`coerce.py`, `video_probe.py`, `devices.py`, `annotation_store.py`, `atomic_io.py`)
- Agent/channel config schema: `annolid/core/agent/config/`
- CLI plugin entry point: `annolid/engine/cli.py`
- Quality & architecture ratchet: `scripts/check_quality_ratchet.py`
- Lean-install & export contract tests: `tests/test_lean_install_imports.py`, `tests/test_module_exports_contracts.py`
- Tutorial notebooks: `docs/tutorials/`
- MkDocs config: `mkdocs.yml`

## Current Documentation Rule

User-facing guidance should be added to `docs/` first. Historical book content and legacy links are secondary references, not the primary source of truth.
