# Workflows

This page summarizes the main workflows supported by Annolid today. Start with the standard GUI workflow unless you already know you need a CLI, agent, or specialized model path.

## Workflow Selection

| Goal | Start Here |
| --- | --- |
| See a complete worked real-data example (GUI, tracking, QC, zones, HTML5 report) | [Resident-Intruder Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md) |
| Decide what to label, pick shape types, and avoid COCO export pitfalls | [Labeling Guide](labeling_guide.md) |
| Reuse pretrained weights by behavioral paradigm or fine-tune with fewer frames | [Pretrained Model Zoo](model_zoo.md) |
| Label and track animals in a video | [Standard GUI Video Workflow](#1-standard-gui-video-workflow) |
| Track sparse body-part points without training a pose model | [Sparse Keypoint Tracking Workflow](#sparse-keypoint-tracking-workflow) |
| Register or segment mouse body parts inside tracked masks (ANTs 3D Atlas SyN, MorphNet, Cutie Body Parts & Ethograms) | [3D Mouse Registration Tutorial](tutorials/mouse_body_part_registration_tutorial.md), [Body-Part Segmentation Tutorial](tutorials/mouse_body_part_segmentation_tutorial.md), and [Reference](body_part_segmentation.md) |
| Import or export DeepLabCut, SLEAP, Lightning Pose, or SimBA pose data | [DeepLabCut, SLEAP & Pose Interoperability](pose_interoperability.md) |
| Discover unsupervised behavioral syllables from tracked keypoints | [Keypoint-MoSeq Studio](keypoint_moseq.md) and [Keypoint-MoSeq Studio Tutorial](tutorials/keypoint_moseq_studio_tutorial.md) |
| Fine-tune and run inference with YOLO / YOLOE models | [YOLO & YOLOE Workflow](yolo_workflow.md) |
| Run model training, prediction, or evaluation from scripts | [CLI Model Workflow](#3-cli-model-workflow) |
| Score behavior events or time budgets | [Behavior Analysis Workflow](#4-behavior-analysis-workflow) |
| Generate kinematics, IRR, cohort stats, or HTML5/SVG reports | [Reporting, Statistics & Analysis Studio](reporting_and_statistics.md) |
| Verify multi-animal CUTIE passes & isolate ID swaps | [Bidirectional Cutie Verification](bidirectional_cutie.md) and [Step-by-Step Tutorial](tutorials/bidirectional_cutie_tutorial.md) |
| Auto-correct multi-animal pose IDs from Cutie masks & audit chimeras with minimal effort | [Cutie Mask-Guided Pose ID Audit](cutie_pose_id_audit.md) and [Step-by-Step Tutorial](tutorials/cutie_pose_id_audit_tutorial.md) |
| Repair identity switches after tracking | [Identity Repair Workflow](#identity-repair-workflow) |
| Use Annolid Bot or external tools | [Annolid Bot Workflow](#2-annolid-bot-workflow) |
| Run local CPU OCR on videos, multi-page PDFs, or images (Cutie-style `Pred` + LayoutNet tables) | [Local OCR (`OCRia-nano-1`)](ocr_ocria_nano.md) and [OCR Tutorial](tutorials/ocr_video_pdf_tutorial.md) |
| Read PDFs aloud with background layout OCR, clone voices (NeuTTS / Pocket / Kokoro), or narrate videos | [Voice, TTS & Narration Studio](voice_and_narration.md) and [Tutorial Video Studio](tutorial_video_studio.md) |
| Generate new images on an empty canvas or edit/inpaint video frames non-destructively with ByteDance/DreamLite2 (auto-cached INT8 ONNX, brush masks, Before/After wipe & audio-preserving MP4 export) | [Canvas Image Creation & Video Frame Editing Tutorial (DreamLite2)](tutorials/canvas_video_frame_editing_tutorial.md) |
| Estimate depth or build 3D outputs | [Depth Workflow](#5-depth-workflow) and [Optional 3D Workflows](#6-optional-3d-workflows) |
| Explore high-detail 3D digital twins across Mouse, Rat v2, *Drosophila* FlyBody & custom species | [Multi-Species 3D Digital Twins & Anatomy](multi_species_digital_twins.md) and [Create 3D Animal Digital Twins](tutorials/create_3d_animal_digital_twins.md) |

## 1. Standard GUI Video Workflow

This remains the core Annolid path for most users.

1. Launch the GUI with `annolid`.
2. Open a video directly in the GUI.
3. Move to a representative frame.
4. Label instances, zones, keypoints, or behavior events.
5. Run tracking or propagation from that frame.
6. Review difficult frames and correct identity or segmentation errors early.
7. Export annotations or use them for training/inference workflows.

Practical notes:

- Direct video labeling is supported; frame extraction is optional, not mandatory.
- Use stable instance labels when cross-frame identity matters.
- Save early and often; the LabelMe-compatible JSON files are the reviewable project contract.
- When using shape propagation, `Rename & Propagate` can switch a selected
  shape to another existing shape label from the dialog. If two shapes with
  different labels are selected, Annolid swaps those labels across the
  propagation range instead of renaming both identities to one label.
- Review overlap, occlusion, and high-motion segments before scaling to long runs.
- Validate a small representative segment before committing compute time to an entire recording.

### Canvas Labeling & Editing Controls

Annolid's standard canvas and tiled large-image view support LabelMe-compatible annotation workflows with fast keyboard and mouse ergonomics:

- **Drawing modes**: **Polygon** (`Ctrl+N`, requires at least 3 distinct vertices), **Rectangle** (`Ctrl+R`, 2 opposite-corner clicks), **Oriented Rectangle** (3-click creation; drag any corner to resize orthogonally or `Shift+Drag` a corner to rotate), **Circle**, **Circle (3-Point)** (3 circumference clicks saved in standard LabelMe `circle` format), **Line**, **Line Strip**, **Point** (`Ctrl+I`, use for single-point landmarks/keypoints instead of Polygon mode), and AI-assisted **AI Polygon** / **AI Mask** / **SAM**. All manual geometry tools (including **Oriented Rectangle** and **Circle (3-Point)**) operate natively in both the standard canvas and the tiled large-image view. While drawing, press `Backspace` or `Delete` to remove the last placed point, or `Esc` to cancel. For worked labeling examples (such as mouse + object polygons with an interaction rectangle) and export pitfalls, see the [Labeling Guide](labeling_guide.md).
- **Shape locking (`Ctrl+Shift+L`)**: lock finished shapes from the Edit menu, canvas context menu, or Label Instances context menu to prevent accidental movement, reshaping, relabeling, deletion, or merging (enforced in both standard and tiled views). Lock state is persisted as `"locked": true` in LabelMe JSON files.
- **Clipboard, selection & undo**: **Copy** (`Ctrl+C`) and **Paste** (`Ctrl+V`) shapes within a frame (with slight offset) or across frames (preserving exact coordinates), **Duplicate** (`Ctrl+D`), **Select All** (`Ctrl+A`), **Add Point to Edge** (`Ctrl+Shift+P`), **Merge Selected Shapes** (polygons/rectangles/oriented rectangles or mask fragments), and **Undo** (`Ctrl+Z`, including immediate undo of the first shape on an empty frame and label edits).
- **Navigation & display**: **Fit to Selection** (`Ctrl+Shift+G`, works in both standard and tiled views), cursor-anchored mouse-wheel zoom, spatial neighbor-shape navigation (`Ctrl/Cmd + Arrow`), **Show Labels on Canvas** badge toggle (`View` menu), **Show Behavior Overlay** toggle (`View` menu, works in both standard canvas and tiled large-image view; renders viewport-pinned, color-coded pills for active behaviors, point events, frame flags, and skipped predictions), **Allow Points Outside Image** toggle (`View` menu, for amodal annotations), multi-select bulk checkbox visibility toggle in **Label Instances**, **Toggle All Shapes** (`T`), **Save As** (`Ctrl+Shift+S`), and persistent **Auto Save** (`Ctrl+Alt+S`; legacy `~/.labelmerc` configs mapping `toggle_auto_save` to `Ctrl+Shift+A` are automatically migrated to `Ctrl+Alt+S` to avoid conflicting with `open_prev`, and can be customized under `shortcuts.toggle_auto_save`).

![Annolid GUI running Segment Anything assisted polygon creation](imgs/annolid_with_segment_anything.gif)

### Text-Prompt Segmentation in the GUI

You can seed frame annotations directly from the toolbar **Text Prompt** box (press **Enter** or click **Go**):

- **Multi-class prompts**: separate object phrases with commas, semicolons, periods, or newlines (for example, `black mouse, white mouse; water spout`). GroundingDINO isolates each phrase into its own attention span, deduplicates overlapping boxes via IoU NMS, and assigns per-class indices (`black mouse_0`, `white mouse_0`).
- **Canonical label mapping (`query=label` or `query -> label`)**: decouple visual descriptions from project class names across GroundingDINO + SAM, CountGD, Florence-2, and open-vocabulary YOLOE video prediction (for example, `black mouse -> mouse_black, white mouse = mouse_white`).
- **Output mode & confidence controls**: choose **Polygon**, **Mask**, or **Box** output directly in the toolbar, adjust the minimum confidence threshold (`0.05`–`0.95`), toggle **CountGD** for dense repeated objects, or enable **Replace** to swap prior text-prompt shapes on the current frame while preserving manual shapes.
- **CountGD visual exemplars, offline tokenizer & tiled counting**: with **CountGD** enabled, draw a rectangle around one instance (or select multiple same-label rectangles on the canvas before drawing another, or label a rectangle containing `exemplar`) to run background visual-exemplar counting across the frame with real sigmoid confidence scores. CountGD shares Annolid's Model Zoo checkpoint cache (`checkpoint_best_regular.pth`, MD5-verified, cancellable download) and bundles the BERT tokenizer JSON offline so no extra Hugging Face download is needed once weights are present. From Python, both `ObjectCounter` and `GroundingDINO` inherit `annolid.detector.BaseBoxDetector`, exposing overlapping dense-scene tiling (`tile_grid`, `tile_overlap`, `auto_tile`) and JSON-serializable `count_summary()` / `summarize_detections()` helpers.
- **Automatic SAM fallback & caching**: SAM-HQ reuses cached image embeddings when iterating on prompts or thresholds on the same frame, falls back automatically to Annolid's built-in ONNX SAM model when `segment_anything` is not installed, and supports single-step **Undo** (`Ctrl+Z`) across an entire prompt batch.
- **Responsive background execution & safe cancellation**: interactive toolbar runs and **Florence-2** dock frame/video jobs execute on background worker threads so the GUI stays responsive during first-time weight downloads, model loading, and dense segmentation. Click **Stop** to abort an in-flight checkpoint download, video pass, or ONNX/PyTorch forward pass cleanly (without leaving partial `.part` files on disk), or switch frames safely—stale background frame runs are discarded so shapes and captions never leak onto another frame.
- **Segment-everything & frame flags**: enter `every 32 cell` to run grid-sampled mask generation with label `cell`, or `flags: grooming, rearing` to set frame-level behavior flags.

## Sparse Keypoint Tracking Workflow

Use sparse point tracking when you need reviewable body-part trajectories from
one or a few labeled seed frames, not a reusable pose model trained across many
videos.

Start with [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md) when you can
use DINO-family feature descriptors and want named keypoints with optional
instance masks. Use [TAPNext ONNX Point Tracking](tapnext.md) when you prefer a
fixed ONNX point tracker, or [CoWTracker Point Tracking](cowtracker.md) when you
need the optional CoWTracker backend.

For all point trackers:

1. label a sharp seed frame;
2. use stable keypoint names such as `nose`, `tail_base`, or `left_wing`;
3. preserve instance association for multi-animal videos;
4. run a short difficult segment first;
5. correct the first frame where drift begins, save it, and rerun from that
   correction frame.

## 2. Annolid Bot Workflow

Annolid Bot runs inside the GUI as a dedicated right-side dock.

![Annolid GUI with the Annolid Bot dock open](imgs/annolid_bot_gui_dock.png)

Current bot workflow highlights:

- multimodal chat against the current GUI context,
- optional canvas or window sharing,
- speech input and reply read-aloud controls,
- optional web/MCP/browser tools depending on configuration,
- model/plugin execution against videos through bot tools,
- Box file operations through natural-language requests such as listing, searching, downloading, or uploading project files,
- draft-and-send support for configured Zulip targets from the bot UI.

Install optional Bot dependencies only when you need them. See [Installation](installation.md) for the `annolid_bot`, `bot`, `ai_chat`, and related extras.

For current-data requests, enable **Web Tools** in Annolid Bot. The bot tries
DDGS search first, with hardened HTML and optional Brave fallbacks, then uses
the embedded browser or direct fetch route as applicable. If live retrieval
fails, it still calls the configured model, avoids repeating the same failed
routes, and reports a bounded diagnostic for each route (for example, a missing
tool, missing URL, network error, CAPTCHA, empty response, or unconfigured
search backend). Annolid does not present model-only knowledge as verified
current data. Fix the reported web-tool or network issue before changing
models; changing the provider does not restore a failed live-data route.

When you use background integrations such as Zulip, WhatsApp, calendar services, or Box, the agent config is loaded from the Annolid agent config path, not the LLM settings file.

For Google Calendar, Annolid now prefers an existing cached token by default. If you want the agent to perform first-run OAuth authorization, set `tools.google_auth.allowInteractiveAuth=true` explicitly in the agent config and run that flow from an interactive session.

For Box, you can bootstrap OAuth with `agent-box-auth-url` and `agent-box-auth-exchange`; when Box uses an org-specific auth host, pass `--authorize-base-url` such as `https://ent.box.com` or `https://my_org_xxx.account.box.com`. The GUI also exposes editable Box auth fields for the same settings, including client secret, suggests `http://localhost:8765/oauth/callback` as the local redirect URI, persists the callback URL across sessions, and starts a temporary local callback listener so Box does not bounce the browser to a dead `localhost` page. Use `http://` for local redirects; `https://localhost/...` will not work with the local listener. When `tools.box.auto_refresh=true`, the Box tool will refresh expired access tokens using `tools.box.refresh_token`.

See:

- [MCP](mcp.md)
- [Agent Calendar](agent_calendar.md)
- [Tutorials](tutorials.md)

## 3. CLI Model Workflow

The current terminal entry point is `annolid-run`.

COCO dataset handling for model workflows is documented in
[COCO Data Flow](coco_data_flow.md).

Useful commands:

```bash
annolid-run --help
annolid-run list-models
annolid-run help train
annolid-run help predict
annolid-run help train <model>
annolid-run help predict <model>
```

Annolid supports plugin-oriented train/predict flows for multiple backends. Shared YAML run-config templates live under `annolid/configs/runs/`.

Built-in model help now starts with curated groups such as `Required inputs`,
`Model and runtime`, and `Training controls` before the full flag list.

Example:

```bash
annolid-run train dino_kpseg --run-config annolid/configs/runs/dino_kpseg_train.yaml
```

If you want the GUI agent to perform read-only CLI inspection or explicitly
invoke Annolid-native commands, use the dedicated typed tool flow described in
[Annolid Agent and annolid-run](agent_annolid_run.md).

Recommended practice:

- Run `annolid-run help <command> <model>` before a new job.
- Keep run configs under version control for repeated studies.
- Validate on a small dataset split before scaling training or inference.

## 4. Behavior Analysis Workflow

For behavior-centric projects, a typical path is:

1. annotate events or frame-level flags in the GUI,
2. review time ranges and fix labeling drift,
3. export event data,
4. summarize or post-process results with the CLI utilities.

For GUI-first behavior scoring with timeline playhead dragging, shared behavior catalog usage across Flags/Timeline, and Annolid Bot segment labeling prompts, see:

- [Behavior labeling with Timeline, Flags, and Annolid Bot](tutorials/behavior_timeline_flags_bot.md)
- [Keypoint-MoSeq Studio (Unsupervised Behavioral Syllable Discovery)](keypoint_moseq.md) and [Step-by-Step Tutorial](tutorials/keypoint_moseq_studio_tutorial.md)
- [Behavior Agent User Guide](behavior_agent_user_guide.md)

Example headless behavior analytics commands via `annolid-run`:

```bash
# 1. Validate ethogram consistency (unpaired states, point/state mismatches, exclusive_with overlaps)
annolid-run behavior-qc exported_events.csv \
    --schema project.annolid.json \
    --out qc_report.json

# 2. Compute time-budget and bout summaries
annolid-run time-budget exported_events.csv \
    --schema project.annolid.json \
    --bin-size 60 \
    -o time_budget.csv

# 3. Compute Inter-Rater Reliability (Cohen's kappa, Fleiss' kappa, PABAK, onset F1) across 2+ raters
annolid-run behavior-irr rater_a.csv rater_b.csv \
    --schema project.annolid.json \
    --bin-seconds 0.1 \
    --min-kappa 0.70 \
    --out irr_report.json \
    --csv-out irr_summary.csv

# 4. Aggregate cohort endpoints (with blinded-to-unblinded metadata join) and Markov transition matrices
annolid-run behavior-cohort ./scored_csvs/ \
    --metadata-csv unblind_key.csv \
    --schema project.annolid.json \
    --session-duration 600 \
    --summary-csv cohort_summary.csv \
    --subjects-csv cohort_subjects.csv \
    --transitions-csv cohort_transitions.csv \
    --out cohort_report.json
```

The standalone module invocation `python -m annolid.behavior.time_budget ...` remains supported for backward compatibility.

### Polygon Classifier Workbench

For frame-level behavior classifiers based on two animal polygons, use:

- `AI & Models -> Polygon Classifier Workbench...`

The workbench has four tabs:

1. `Polygon CSV`: merges Annolid predicted polygon JSON or annotation-store
   NDJSON files with a manual one-hot label CSV and writes a polygon-points CSV.
2. `Legacy Dataset`: builds `train_dataset.csv` and `test_dataset.csv` from LabelMe
   frame folders.
3. `Train`: trains the temporal polygon-frame classifier and writes a run
   folder with checkpoint, metrics, and test predictions.
4. `Inference`: loads a checkpoint and writes per-frame predicted labels,
   confidence, and class probabilities to CSV.

Expected dataset layout:

```text
train/
  video_001/
    frame_000001.json
    frame_000002.json
test/
  video_002/
    frame_000001.json
```

Each LabelMe JSON needs one truthy behavior flag and polygon shapes labeled
`intruder` and `resident`. Optional `<video_name>_tracked.csv` files beside the
video folders can provide motion-index features; missing files default motion
features to `0`.

For predicted-shape workflows where labels live in a separate manual CSV, use
the `Polygon CSV` tab instead. It accepts:

- an Annolid frame folder containing predicted polygon JSON files and/or
  `*_annotations.ndjson` predicted polygon records,
- a manual one-hot behavior label CSV with frame numbers in `frame_number`,
  `frame`, or the first column,
- an output CSV path.

The generated polygon-points CSV contains `video`, `frame`, `frame_number`,
`label`, and one `<shape_label>_features` column per polygon label, plus area,
centroid, perimeter, and `<shape_label>_motion_index` columns when available.

## Identity Repair Workflow

For difficult multi-animal sessions where identity can flip after overlap/occlusion:

1. run tracking as usual,
2. find the first frame where an ID switch or missing-instance error appears,
3. manually correct the labels/polygons on that frame and save it,
4. rerun CUTIE from that corrected frame, using a short window or running to the
   next corrected seed/end of video,
5. repeat for later switches and regenerate downstream summaries only after the
   tracking JSON has been reviewed.

Manual seed frames supersede automatic prediction and become new CUTIE reset
points. If you know difficult crossing or occlusion frames ahead of time, save
corrected manual labels at those frames before running the full tracking pass.

For visually similar multi-animal recordings where you want automated swap
isolation and a quantitative verified-frame percentage (`verified_frame_pct`),
run forward and reverse Cutie passes and triage only disagreement spans via
[Bidirectional Cutie Verification](bidirectional_cutie.md) (`Analysis -> Bidirectional VOS Verification…`, `annolid-run verify-bidirectional`, or the [step-by-step tutorial](tutorials/bidirectional_cutie_tutorial.md)).

Use [Identity Governor](identity_governor.md) only for advanced post-processing
cases where the IDs can be inferred from explicit assay logic or where you need a
batch audit/report. Dry-run the policy or temporal repair first, then review the
generated report before applying changes to downstream analysis files.

Headless multi-animal track quality control, active-learning review queue export,
and identity repair are also available via `annolid-run`:

```bash
# Audit LabelMe frame JSONs or *_tracking.csv and rank high-risk interaction bouts
annolid-run track-qc ./video_01/ \
    --expected-instances 2 \
    --pose-schema pose_schema.json \
    --review-csv review_queue.csv \
    --issues-csv track_issues.csv \
    --out track_qc_report.json

# Dry-run temporal multi-cue identity repair first (does not modify frame JSONs)
annolid-run repair-tracks ./video_01/ --expected-instances 2

# Apply temporal repair or policy-based Identity Governor corrections
annolid-run repair-tracks ./video_01/ --expected-instances 2 --apply
annolid-run repair-tracks ./video_01/ --mode governor --policy policy.json --zones zones.json --apply
```

## CUTIE Analysis Speed

If CUTIE tracking is slow, reduce the number of frames before changing model
settings. A 5-minute video at 30 FPS has about `9,000` frames; at 5 FPS it has
about `1,500` frames.

Recommended starting point for ordinary home-cage tracking:

1. keep the original recording unchanged,
2. make a downsampled analysis copy with **File -> Downsample Video(s)...**,
3. set the copy to `5` FPS,
4. keep `480 x 270` videos at scale factor `1.0` unless a pilot shows lower
   resolution still separates all animals,
5. crop unused space outside the cage when possible,
6. confirm the log says `Running device: cuda` on NVIDIA workstations.

Disable **Use CPU Only**, overlay video export, and optical-flow motion-index
calculation when they are not needed. See
[Reduce CUTIE Analysis Time](tutorials/segment-based-batch-tracking.md#11-reduce-cutie-analysis-time)
for the full checklist.

## 5. Depth Workflow

The current GUI includes Video Depth Anything integration. For setup,
checkpoint handling, output formats, and troubleshooting, see
[Video Depth Anything](video_depth_anything.md).

Use:

- `View -> Video Depth Anything...`
- `View -> Depth Settings...`

The current implementation can auto-download checkpoints when needed and writes
a `depth.ndjson` sidecar plus optional rendered outputs depending on the
selected save options.

## 6. Optional 3D Workflows

Annolid supports two separate optional 3D paths:

- SAM 3D reconstruction from a video/object workflow, documented in [SAM 3D](sam3d.md).
- Brain 3D reconstruction from sagittal polygon annotations, documented in
  [Brain 3D Reconstruction](brain_3d_reconstruction.md).

Use the Brain 3D path when you need canonical sagittal-to-coronal reconstruction,
region presence controls per plane, and synchronized 2D/3D editing loops.

## 7. Simulation and FlyBody Workflow

Annolid now includes a simulation-oriented CLI path for converting pose tracks
into backend-specific targets and enriched NDJSON outputs.

Current capabilities:

- generate FlyBody mapping templates,
- validate mappings with `--dry-run`,
- lift 2D keypoints into 3D from `depth.ndjson`,
- smooth trajectories and fill small gaps before fitting.

Start here:

```bash
annolid-run help predict flybody
annolid-run predict flybody --pose-schema pose_schema.json --write-mapping-template flybody.yaml
annolid-run predict flybody --input pose.ndjson --depth-ndjson depth.ndjson --mapping flybody.yaml --out-ndjson flybody.ndjson --dry-run
```

See [Simulation and FlyBody](simulation_flybody.md).

## Recommended Operating Pattern

- Keep annotation and model changes incremental.
- Prefer short label -> run -> review loops.
- Treat on-disk annotation files as the contract.
- Validate new model workflows on a small subset before scaling to a full dataset.
- Record model weights, run configs, prompts, and exported CSV locations with the project so results can be reproduced later.
