# VLM Keypoint Draft Studio (Zero-Shot Pose Prelabeling)

Annolid's **VLM Keypoint Draft** workflow brings zero-shot vision–language model (VLM) pose prelabeling, calibrated confidence-guided selective human review, and multi-model consensus flagging directly into Annolid's GUI, `annolid-run` CLI, and Bot tools.

It is inspired by **Kawakita (2026)**, *"Vision–language models as zero-shot annotators for animal pose estimation"* ([arXiv:2612.13460v1](https://arxiv.org/abs/2612.13460v1)) and its open-source **Keypoint Draft** workflow.

## Why Use VLM Keypoint Drafting?

- **Start from plain language instead of blank frames:** Describe each anatomical landmark in plain text (saved in `pose_schema.json` under `keypoint_descriptions`) or load built-in presets including **MARS (7 / 11 keypoints)**, **Mirror-Mouse Dual-View (14 keypoints)**, **AP-10K Quadrupeds (17 keypoints)**, Mouse, Rat, Fly, Fish, and Human COCO.
- **Selective human review via calibrated confidence & multi-model consensus:** Prompt VLMs to estimate the probability (`0.0–1.0`) that each prediction falls within `10%` of reference body length (`PCK@10%`), and optionally cross-check against 1–2 secondary verifier VLMs using normalized inter-model distance (`d / diagonal`).
- **Keep human edits safe:** Dragging any flagged VLM-drafted keypoint on Annolid's canvas automatically clears its draft confidence and locks it as `vlm_manual_verified`. Subsequent batch re-runs preserve all human-drawn and manually verified keypoints by default.
- **Resumable & budget-transparent:** Batch runs atomically checkpoint `vlm_keypoint_draft_session.json` after every frame and report token usage and estimated USD cost per 100 and 1,000 frames.
- **Train downstream trackers directly:** Export reviewed annotations to **DeepLabCut** (project / CSV / H5), **SLEAP** (`.slp`), or **COCO Keypoints**, or launch **Annolid FastPose Studio** directly on the output directory.

## Recommended Pilot-First Workflow

1. **Define keypoints & target animal(s):** Open **AI & Models → VLM Keypoint Draft Studio…** (or **Analysis → VLM Keypoint Draft Studio…**, or click **VLM Keypoint Draft…** inside **Pose Estimation Workbench**). Pick a preset or edit plain-language definitions.
   - For crowded multi-animal scenes with existing SAM/Cutie/YOLO masks or boxes, enable **Auto-crop around existing polygon/box animal shapes (AP-10K style)** to prevent cross-animal landmark swaps.
2. **Run a 1–5 frame pilot first:** Click **Draft Current Canvas Frame** (or set **Pilot cap = 5**). Inspect landmarks that lack sharp visual boundaries (e.g., tail midpoint or tail base). If the VLM shows a systematic offset, refine its plain-language description before drafting the full batch.
3. **Review flagged points selectively:** Switch to **3. Selective Review Queue** (default confidence threshold `0.70`, disagreement cutoff `0.05`). Double-click any flagged row to jump Annolid's canvas to that frame and highlight the point.
   - Flagged points display a dashed amber (low confidence) or coral (inter-model disagreement) review ring on the canvas.
   - Dragging a flagged point clears its draft confidence and marks it verified; Undo (`Ctrl+Z`) reverts both position and draft metadata.
4. **Export or train:** Use **4. Export & Train** to write DeepLabCut / SLEAP / COCO labels or open **FastPose Studio** to train a lightweight real-time tracker for the full video.

## CLI Usage (`annolid-run`)

### 1. Draft keypoints on images or sampled video frames

```bash
annolid-run vlm-keypoint-draft ./frames_dir \
  --preset "Mouse CalMS21 / MARS (7 keypoints)" \
  --target-animal "black_mouse=the black-coated mouse" \
  --provider gemini \
  --model gemini-4-neon \
  --verifier gemini:gemini-4-carbon \
  --confidence-threshold 0.70 \
  --disagreement-cutoff 0.05 \
  --pilot 5 \
  --output-dir ./drafted_pose
```

Sample frames directly from a video and export a DeepLabCut training project:

```bash
annolid-run vlm-keypoint-draft ./locomotion.mp4 \
  --preset "Mouse Mirror-Mouse Dual-View (14 keypoints)" \
  --occlusion-policy visible_or_out_of_frame \
  --sample-frames 100 \
  --min-frame-gap 50 \
  --provider gemini \
  --model gemini-4-neon \
  --output-dir ./mirror_mouse_draft \
  --export-format deeplabcut_project \
  --export-out ./dlc_project
```

### 2. Audit calibration, PCK, and selective-review gain against human labels

```bash
annolid-run vlm-keypoint-audit ./drafted_pose ./human_reference_labels \
  --review-fraction 0.20 \
  --target-precision 0.95 \
  --out-json ./vlm_audit_report.json
```

The audit report includes:

- `PCK@5%`, `PCK@10%`, `PCK@20%`, valid-coordinate rate, and overall + per-keypoint mean/median pixel error.
- 5-bin confidence calibration table, Expected Calibration Error (ECE), and Brier score.
- Simulated selective-review `PCK@10%` gain (percentage points over random review) for both self-reported confidence and inter-model disagreement.
- Calibrated inter-model disagreement cutoff targeting the requested precision (e.g., `95% PCK@10%`).

## Coordinate Scales & Occlusion Policies

- **`--coord-scale auto`** follows Kawakita (2026): uses `0–1,000` normalized coordinates when calibrated confidence is requested (and for Gemini, Gemma, Qwen, and Antigravity CLI models), or native image pixels for OpenAI/Anthropic when confidence is disabled. All coordinates are validated and converted back to standard image pixels.
- **`--occlusion-policy`**:
  - `estimate_occluded` (MARS style): predict best anatomical location for occluded joints (`kp_visibility=1`).
  - `visible_or_out_of_frame` (Mirror-mouse style): distinguish occluded parts from parts outside the frame/mirror view.
  - `visible_occluded_unknown` (AP-10K style): infer occluded joints only when supported by visible limb anatomy; return `unknown` otherwise.

## LabelMe Shape Metadata Contract

VLM-drafted points remain standard LabelMe `"point"` shapes compatible with Annolid's `AnnotationStore`, `PoseWorkbench`, `FastPose Studio`, and `pose_interop`:

- `flags.vlm_draft`: `true`
- `flags.vlm_needs_review`: `true` while flagged and unverified; `false` once manually adjusted or verified
- `flags.vlm_manual_verified`: `true` once adjusted or verified by a human (locks the point against batch re-runs)
- `flags.predicted`: `true` until manually verified
- `flags.kp_visibility` / `flags.kp_visible`: COCO/YOLO visibility (`1` occluded, `2` visible)
- `score` / `vlm_confidence`: self-reported `PCK@10%` probability (`score` is cleared upon manual correction)
- `vlm_disagreement_norm`, `vlm_review_reason`, `vlm_provider`, `vlm_model`, `vlm_prompt_hash`

## Custom Pricing & Dual Annotation Storage

- **Transparent cost estimation:** Local Ollama runs report `pricing_source="local_free"`, built-in cloud rates report `"table"`, and unknown cloud models explicitly flag `has_unknown_pricing=true` so unpriced models are never mistaken for `$0.00`. Override rates anytime via `--price-input` / `--price-output` (USD per 1M tokens) or `~/.annolid/vlm_pricing.json` (e.g. `{"gemini:my-model": [1.5, 10.0]}`).
- **Dual storage compatibility:** Batch drafting, reference auditing, and filtered export read both per-frame disk `.json` files and `AnnotationStore` (`*_annotations.ndjson`) records consistently, with per-frame `.json` taking precedence as manual overrides.

## Empirically Validated Annolid Improvements (Caltech MARS + Antigravity Neon)

Benchmarking Kawakita (2026) directly on Caltech MARS Top-View (`output/caltech_mars_top/mars_eval_400`, DOI `10.22002/D1.2011`) with Antigravity Gemini 4 Neon (`low` / `medium` / `high` / `xhigh`) surfaced four production improvements built directly into `annolid.services.vlm_keypoint_draft`:

1. **Full-Bleed 2x CLAHE Cropping (`crop_upscale_factor=2`, `crop_enhance_clahe=True`):** Keeps cropped target regions strictly edge-to-edge (zero exterior border margins so native `0-1000` grounding stays aligned) while 55/45 luminance CLAHE improves low-contrast albino/bright-on-bright subjects.
2. **Polarity-Guarded, Chirality-Audited Multi-Scale Fusion (`multiscale_fusion=True`, `fuse_multiscale_instance_drafts`, `check_dorsal_chirality`):** Runs global full-frame Pass 1 followed by 100% mask-free local self-cropping Pass 2, fusing coordinates with anatomical chirality and heading-polarity guards.
3. **Zero-Cost Thinking-Token Uncertainty Side-Channel (`VLMCallUsage.thinking_tokens`, `compute_composite_uncertainty_scores`):** Tracks reasoning tokens emitted by Antigravity CLI and Gemini APIs and combines percentile-ranked thinking tokens, verbalized confidence, and multi-scale disagreement into `VLMKeypointPrediction.composite_uncertainty` to prioritize selective human review.
4. **Antigravity CLI Reasoning Hardening:** Instructs headless `agy` runs to inspect images directly via `read_file` without extraneous tool calls and automatically floors request timeouts (`>= 480 s` for `high`, `>= 900 s` for `xhigh`/`max`) so deep spatial reasoning turns complete cleanly.

Reproducible benchmark scripts:

- `scripts/benchmark_vlm_keypoint_draft_mars.py` — stratified 4-regime Caltech MARS zero-shot effort scaling, multi-scale/visual-prompt ablations, and uncertainty calibration.
- `scripts/benchmark_vlm_downstream_fastpose_mars.py` — leak-free `N=20` downstream Annolid FastPose-SuperMouse training comparing Human GT vs unedited Neon XHigh vs Annolid mask-free multi-scale vs 20% composite-uncertainty review across all 400 held-out mice.
