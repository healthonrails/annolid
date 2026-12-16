# FastPose Studio Tutorial: End-to-End Pose Training, Inference, Processing & Reports

This step-by-step tutorial walks you through the entire **Annolid FastPose v4** workflow inside the desktop GUI and CLI—from generating a sample mouse pose dataset, to training, distilling, or continually fine-tuning lightweight models (including native `hrnet_w18_small_v2`, `hrnet_w32`, `resnet18`, `shufflenet_v2`, and `mobilenet_v3_small` backbones with `TrueRepConv3x3` RepVGG heads, compact ReLU single-animal heads, white-coat polarity invariance, and adaptive EMA) with live loss/RMSE curves, running **`85–306 FPS`** pure-CPU INT8 inference (`8.4×`-faster anti-aliased Gaussian-pyramid LUT preprocessing, logit-DARK, lever-arm snapping, and pose-quality rescoring), benchmarking against SLEAP, and exporting a shareable HTML5/SVG results report.

No external datasets or manual file preparation are needed: you can complete every step in under 3 minutes using FastPose Studio's built-in **Generate Demo Dataset…** generator (the strip below reflects the quick demo run captured in Figures 1–7; see Step 2 for published real-mouse FastPose v4 benchmarks).

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>64 frames · 8 keypoints</strong>
    <span>Generated mouse demo + empty negatives</span>
  </div>
  <div class="ann-stat">
    <strong>0.57–4.83 MB INT8</strong>
    <span>Leaf-head-protected QDQ / CLE+QAT ONNX</span>
  </div>
  <div class="ann-stat">
    <strong>85–306 FPS CPU</strong>
    <span>Pure Apple M2 CPU (4 P-cores, v4 LUT+DARK)</span>
  </div>
  <div class="ann-stat">
    <strong>1.37 px p50 · 1.000 AP50</strong>
    <span>Demo walkthrough · 0.74 MB INT8 · 1.69% swap</span>
  </div>
</div>

---

## Prerequisites & How to Open FastPose Studio

1. Launch Annolid (`annolid`).
2. Open **FastPose Studio** from any of three entry points:
   - **AI & Models → FastPose Studio (Train, Infer & Reports)…**
   - **Analysis → FastPose Studio (Train, Infer & Reports)…**
   - Inside **Pose Estimation Workbench** (`Ctrl+Shift+P`), click the **FastPose Studio…** button in the top bar.

!!! tip "Hardware Detection Bar"
    The top bar displays your active hardware profile—for example `Device: CPU | CPU: 4P/8T | ORT: CoreML/CPU | ONNX export: ready` (or `MPS` / `CUDA` when a GPU is available). FastPose automatically pins ONNX CPU inference to Apple Silicon Performance cores and enables PyTorch `channels_last` layout on CPU.

---

## Step 1: Generate a Ready-to-Train Demo Dataset

If you already have a labeled LabelMe folder, SLEAP (`.slp`/`.h5`), DeepLabCut (`.csv`/`.h5`), COCO JSON, or an `.mp4` video with adjacent `*_annotations.ndjson`, you can select it directly in **Data / Video**.

To follow along with a clean synthetic dataset first:

1. Stay on **Tab 1: 1. Train Model**.
2. Click **Generate Demo Dataset…** in the **Training Data Source** box.
3. Choose **Single Mouse (48 frames, 256×256 + demo_clip.mp4)** (or **Multi-Mouse** for 2 interacting mice) and pick any empty folder (e.g., `/tmp/fastpose_tutorial_demo`).

Annolid generates a realistic synthetic arena containing:

- **Per-frame `.png` images + LabelMe `.json` files** with 8 anatomical keypoints (`nose`, `left_ear`, `right_ear`, `neck`, `left_hip`, `right_hip`, `tail_base`, `tail_tip`),
- **Empty negative frames (~8%)** with `negative_frame: true` so the model learns to stay silent when no animal is present,
- **`pose_schema.json`** defining keypoint order, skeleton edges, and left/right symmetry pairs, and
- **`demo_clip.mp4`**, a ready-to-run video clip automatically wired into Tab 2 for inference.

![Generated synthetic mouse pose dataset preview showing five annotated 8-keypoint frames and one empty negative frame](../imgs/fastpose_studio/01_generated_dataset_preview.png)
*Figure 1: Sample frames from the generated 64-frame synthetic mouse pose dataset (256×256), including curved postures with 8 anatomical keypoints and an empty negative frame (bottom-right) used for false-positive suppression.*

Next, click **Inspect Source**. FastPose Studio scans the dataset and reports:

- Total samples and negative frame count (`64 samples (5 negative)`),
- Auto-detected mode (`single` or `multi`),
- Keypoint list, native vs. recommended aspect-preserving input size, and **median animal span (% of frame)**,
- Orientation check (`Free-roaming 360°` vs. `Tethered / side-view`, automatically disabling vertical flips on side-view/tethered recordings), and
- **Deployment Regime Guide advice**—including an automatic warning when animals span `<7%` of frame width (wide-field tiny-animal arenas where low-resolution full-frame inference risks Nyquist keypoint aliasing) or when `<=50` labeled frames qualify for panoptic few-shot memory replay.

---

## Step 2: Choose a Hardware Preset & Train with Live Curves

In the **Model & Training Configuration** panel, pick a **Quick Preset** matching your recording geometry and compute budget (aligned with the paper's Practical Deployment Regime Guide):

| Quick Preset (`--preset`) | Backbone & INT8 Size | Verified Pure-CPU M2 Speed (`b=1 / b=8`) | Best Use Case & Published Accuracy |
| --- | --- | --- | --- |
| **Single Animal — Fastest CPU v4** (`single_cpu_fast`) | `shufflenet_v2` (`0.35M`, `0.73 MB` INT8) | **`279.1 / 303.3 FPS`** | Solitary open-field assays (`>=10%` span); compact ReLU RepVGG (`43.4%` FP32 / `42.7%` INT8 OFT-13KP OKS) |
| **Single Animal — Peak Accuracy v4** (`single_v4_accuracy`) | `resnet18` (`2.99M`, `2.98 MB` INT8) | **`164.6 / 166.7 FPS`** | Peak single-animal multi-keypoint accuracy (`73.5%` FP32 / `73.4%` INT8 OFT-13KP OKS, `75.5%` PCK, `8.0 px` p50) |
| **Multi-Animal — Peak Accuracy v4** (`multi_v4_hrnet`) | `hrnet_w18_small_v2` + `s32` (`4.28M`, `4.83 MB` INT8) | **`84.7 / 91.2 FPS`** (frozen v3: `85.2 / 92.3`) | Close-up multi-animal social cages & panoptic labs (`63.2% ± 0.2%` MARS `N=200` INT8 OKS; `69.5%` with Flip-TTA at `N=400`; `86.9%` OKS / `95.5%` PCK on maDLC Tri-Mouse LVO) |
| **Multi-Animal — Fast Balanced v4** (`multi_peak_accuracy`) | `resnet18` + RepVGG (`3.22M`, `3.22 MB` INT8) | **`128.5 / 134.8 FPS`** | High-speed `O(1)` multi-animal & crowded arenas (`N=5–20`, `4.5–9.7×` faster than cascades; `60.6%` zero-retrain / `62.6%` adaptive-EMA MARS OKS) |
| **Ultra-Compact Edge (CLE+QAT Ready)** (`insect_compact`) | `mobilenet_v3_small` (`0.34M`, `0.57 MB` CLE+QAT `A8W8`) | **`271.1 / 305.7 FPS`** | Extreme disk/edge screening; run 12-ep leaf-head-protected CLE+QAT in Tab 3 (`73.6%` MARS PCK vs. `14.5%` raw PTQ) |
| **Offline Scratch** (`offline_scratch`) | `repres` (`1.7–1.8M`) | `100+ FPS` | Air-gapped lab computers requiring zero pretrained weight downloads |

!!! tip "FastPose v4 Controls in Tab 1"
    - **v4 RepVGG + Adaptive EMA** (enabled by default): trains 3-branch `TrueRepConv3x3` head blocks that collapse algebraically into a single `3×3` conv at ONNX export (`<=2.1e-5` drift) and scales EMA decay to small-dataset updates/epoch (`+1.8 pp` MARS `N=200` OKS).
    - **Compact ReLU Single-Animal**: switches single-animal runs to lean ReLU RepVGG heads + conflict-free heatmap/SimCC/chirality loss (`+31.7 pp` OFT-13KP OKS on ResNet-18 at `1.94×` faster CPU INT8).
    - **v3 Scale-OKS + HRNet s32**: enables stride-4 multi-animal scale prediction, `kp_offset_max=1.55`, anatomical centroids, Scale-OKS loss, and `fuse_hrnet_s32` (`+3.4 pp` OKS on HRNet-W18s).
    - **Polarity-Inv + IR Washout**: zero-inference-cost white-coat invariance (`+41.5 pp` zero-shot on top-down WhiteMice, `+27.7 pp` single-stage).
    - **Transfer Learning, Memory Replay & Distillation (Optional)**: expand this collapsible box to point to a panoptic **Init Weights (`.pt`)** checkpoint with **Memory Replay** (`5–15` frame adaptation) or a frozen **Distillation Teacher (`.pt`)** for Born-Again Self-KD / `0.82 MB` ShuffleNetV2 cross-resolution KD (`50.8%` MARS OKS at `232–251 FPS`).

For this quick walkthrough:

1. Select **Single Animal — Fastest CPU v4 (ShuffleNetV2 Compact + INT8)**.
2. Keep **Input Size** at `192x192`, **Epochs** at `25–30`, **Batch Size** at `8–16`, and verify **Export Fused ONNX FP32**, **Auto Static QDQ INT8 (CPU)**, and **Run Post-Train Holdout Eval** are checked.
3. Click **Start FastPose Training**.
   - Watch **Live Loss Curves (Train / Val)** and **Validation RMSE (px)** update smoothly at every epoch.
   - You can click **Cancel** in the bottom bar at any time—training stops cleanly after the current step and still saves your best checkpoint (`best.pt`).

![FastPose v4 Studio Tab 1 showing source inspection with Regime Guide, ShuffleNetV2 Compact v4 preset configuration, live converging train/val loss and validation RMSE curves, and completed ONNX FP32/INT8 training log](../imgs/fastpose_studio/02_tab1_train_live_curves.png)
*Figure 2: Tab 1 (**Train Model**) after training on the 64-frame generated dataset (`62.5 s`, `0.36M` parameters). Validation RMSE converges to `2.02 px`, and FastPose v4 automatically exports `best.onnx` (`1.47 MB`), calibrates leaf-head-protected `best_int8.onnx` (`0.74 MB`), and scores the holdout split (`RMSE = 2.69 px`, `p50 = 1.25 px`, `p95 = 3.68 px`, `OKS mAP = 0.885`, `AP50 = 1.000`).*

When training finishes, FastPose Studio automatically fills your new `best_int8.onnx` into Tab 2, `best.pt` into Tab 3, and the run directory into Tab 4. Click **Use Model in Inference →** (or **Open Run Folder** to inspect `best.pt`, `best.onnx`, `best_int8.onnx`, `train_summary.json`, and `val_evaluation.json`).

---

## Step 3: Run High-Speed Inference, Tracking & Skeleton Video Rendering

Switch to **Tab 2: 2. Inference & Tracking**:

1. **Model Selection:** Notice the **Discovered Runs** dropdown automatically lists your trained checkpoints (`run_shufflenet_v2_v4/best_int8.onnx`) and displays backbone, resolution (`192x192`), file size (`0.74 MB`), architecture tags (`[DARK+RepVGG+Compact]`), and validation RMSE (`2.02 px`).
2. **Input & Output Targets:** Confirm `demo_clip.mp4` is selected as **Input Video / Folder** and set an **Output Directory** (e.g., `/tmp/fastpose_tutorial_demo/preds_video`).
3. **Runtime & Downstream Outputs:**
   - Leave **Backend** on `Auto (recommended)`, **ONNX Provider** on `CPU (P-core pinned)`, **ORT CPU Threads** on `Auto (P-cores)` (pinning to P-cores eliminates hybrid-core 8T jitter on Apple Silicon), and **Pose Rescore α (v4)** at `0.25` (lifts COCO OKS@0.10 by `+4.4–7.3 pp` across frozen v3 checkpoints with zero retraining).
   - Enable **Hungarian Linking + One-Euro Smooth** and **Confidence-Weighted OE** for smooth, lag-free tracks (add **Mask-Free Appearance Re-ID** + **Max Animals** on multi-animal distinct-coat videos).
   - Enable **Write Streaming NDJSON** (for instant Annolid canvas video playback), **Write Tracking CSV**, **Render Labeled Video (.mp4)**, and **Compute Kinematics Bundle**.
4. Click **Run FastPose Inference**.

!!! note "When to Use Viterbi Heading (Solitary Only)"
    Keep **Viterbi Heading (Solitary Only)** **OFF** by default. Velocity-anchored 2-state Viterbi heading helps solitary forward-locomotion assays (like top-down open-field tests), whereas social interactions frequently contain backward retreats where velocity points opposite to nose direction.

![FastPose v4 Studio Tab 2 showing auto-discovered ShuffleNetV2 INT8 checkpoint with DARK+RepVGG+Compact tag, video input, P-core CPU runtime, v4 Pose Rescore and ORT thread controls, and 320.8 FPS output artifact log](../imgs/fastpose_studio/03_tab2_inference_tracking.png)
*Figure 3: Tab 2 (**Inference & Tracking**) running the `0.74 MB` v4 INT8 ONNX model on `demo_clip.mp4` at **`320.8 FPS` (`3.12 ms/frame`)** on pure CPU, writing per-frame LabelMe JSONs, `demo_clip_annotations.ndjson`, `demo_clip_tracking.csv`, `demo_clip_fastpose_labeled.mp4`, and a `kinematics/` folder.*

Opening the rendered `demo_clip_fastpose_labeled.mp4` (or clicking **Load Predictions in Canvas** to inspect frame-by-frame in Annolid's main window) confirms accurate 8-keypoint predictions on moving frames and clean zero-false-positive silence on empty background frames:

![Rendered output video frames from demo_clip_fastpose_labeled.mp4 showing predicted colored 8-keypoint skeletons on positive frames and zero false positives on empty Frame 015](../imgs/fastpose_studio/04_predicted_skeleton_frames.png)
*Figure 4: Frames extracted directly from the rendered `demo_clip_fastpose_labeled.mp4` video. Positive frames display cleanly localized body-part keypoints and skeleton edges, while empty `Frame 000015` triggers zero false-positive detections.*

---

## Step 4: Export/Quantize, Post-Process & Benchmark vs. SLEAP

Switch to **Tab 3: 3. Export, Process & Benchmark** whenever you want to optimize an existing `.pt` model, re-smooth saved pose outputs, or verify FastPose speed/accuracy against a SLEAP baseline:

- **Section A — Export Fused ONNX FP32 & Static QDQ INT8:**
  1. Select `best.pt` and point **Calibration / QAT Data** to `demo_clip.mp4` (for static PTQ) or a labeled pose dataset directory (for `CLE + STE QAT A8W8`).
  2. Check **Quantize Static QDQ INT8** and **Run CPU Speed Probe**, choose **Mode** (`A8W8 Static PTQ` for ResNet-18 / HRNet-W18s / ShuffleNetV2, or **CLE + STE QAT A8W8 (12 ep, Leaf-Head MV3 Rescue)** for MobileNetV3-Small to reach `0.57 MB @ 271–306 FPS` CPU), then click **Export & Quantize**.
  3. On our demo run, static QDQ INT8 shrinks the fused v4 compact model from **`1.47 MB` → `0.74 MB`** (`2.0×` smaller) and lifts pure CPU probe speed from **`317.0 FPS` → `400.3 FPS`** (`1.26×` faster; v4 real-mouse `192×256` ShuffleNetV2 runs at `279–303 FPS`).
- **Section B — Post-Process Pose Predictions:**
  - Re-run either **Temporal Tracker + Confidence-Weighted One-Euro** or **Offline Filter (Savitzky-Golay / Median + Gap Interp)** on any LabelMe, SLEAP, or DeepLabCut predictions without re-running model inference.
- **Section C — Head-to-Head Model Benchmark (FastPose vs. SLEAP):**
  - Pick **Synthetic Benchmark** (`single_mouse`, `multi_mouse`, or `all`) or **Real Video Temporal Split Benchmark**, set frame/epoch budget, and click **Run Benchmark**.
  - The sortable table displays exact parameter count, model size, training seconds, `b=1 / b=8` FPS, RMSE, OKS mAP, and AP50—and automatically wires `benchmark_report.json` into Tab 4!

![FastPose v4 Studio Tab 3 showing ONNX FP32/INT8 and CLE+STE QAT export controls, temporal post-processing options, and the populated FastPose vs. SLEAP benchmark comparison table](../imgs/fastpose_studio/05_tab3_export_process_benchmark.png)
*Figure 5: Tab 3 (**Export, Process & Benchmark**) showing the `1.47 MB (317.0 FPS) → 0.74 MB (400.3 FPS)` INT8 export probe, temporal post-processing log, and a live FastPose vs. SLEAP benchmark (`2.0×` faster training `5.2 s` vs. `10.6 s`, `3.25×` faster `b=1` CPU inference `150.9` vs. `46.4 FPS`).*

---

## Step 5: Generate a Unified HTML5/SVG + Markdown + CSV Results Report

Switch to **Tab 4: 4. Results & Reports** to combine everything into a single lab-ready report bundle:

1. Verify the auto-populated inputs:
   - **Trained Run Dir** (`train_summary.json` + `val_evaluation.json`),
   - **Predictions Source** & **Ground Truth (Optional)** (to compute per-keypoint RMSE, p50/p90/p95, OKS mAP, AP50, and L/R swaps),
   - **Tracking CSV (Optional)** (for detection recall, centroid error, and ID switch count), and
   - **Benchmark JSON (Optional)** (to embed the FastPose vs. SLEAP comparison chart).
2. Keep **Include Kinematics Bundle** checked and click **Generate HTML / MD / JSON / CSV Report**.

![FastPose v4 Studio Tab 4 showing executive KPI summary strip and live rendered Markdown report preview](../imgs/fastpose_studio/06_tab4_results_reports.png)
*Figure 6: Tab 4 (**Results & Reports**) displaying the high-contrast KPI banner (`262.7 FPS`, `2.86 px` RMSE, `1.37 px` median error, `0.850 OKS mAP`, `1.000 AP50`, `1.69%` L/R swap rate) and live Markdown preview, with one-click **Open HTML Report** and **Open Folder** buttons.*

Click **Open HTML Report** to open `fastpose_report.html` in any web browser—it is 100% self-contained (zero external CDNs or matplotlib dependencies) and includes interactive KPI cards and vector SVG charts:

![Self-contained fastpose_report.html preview showing teal executive KPI cards, inline SVG training and validation loss curve, per-keypoint RMSE horizontal bar chart, and benchmark FPS comparison bar chart](../imgs/fastpose_studio/07_html_report_preview.png)
*Figure 7: Rendered preview of `fastpose_report.html`, containing executive KPI cards (`262.7 FPS`, `2.86 px` RMSE, `0.850 / 1.000` OKS mAP / AP50, `1.69%` L/R swap rate in `0.74 MB` INT8), inline SVG **Training & Validation Loss History**, **Per-Keypoint Euclidean RMSE** (`nose = 0.85 px`, `right_ear = 1.04 px`, `neck = 2.13 px`, `left_ear = 2.20 px`, `tail_tip = 2.89 px`), and **Benchmark Throughput Comparison**.*

### Output Report Files Created

```text
final_report/
  fastpose_report.html          # Self-contained shareable HTML5 + inline SVG report
  fastpose_report.md            # GitHub/MkDocs-ready Markdown summary
  fastpose_report.json          # Full structured metrics payload for downstream scripts
  per_keypoint_metrics.csv      # Per-keypoint matched count, recall, RMSE, p50/p90/p95
  pose_eval/                    # Detailed pose evaluation HTML/CSV/JSON + worst frames
  kinematics/                   # Per-keypoint speeds, bone lengths, angles & headings CSVs
```

---

## Step 6: Moving to Your Own Real Lab Videos (GUI & CLI)

Once you have verified the workflow on the generated dataset, running on your own lab recordings takes the exact same steps:

1. **Direct Video + NDJSON / LabelMe Training:** Point **Tab 1 → Data / Video** directly to your `.mp4` video (with an adjacent `*_annotations.ndjson` or per-frame LabelMe `.json` folder). Keep **Strict Temporal Split (Leak-Free)** enabled with a `5%` gap so validation measures genuine future-frame generalization.
2. **Close the Human-in-the-Loop Cycle:** Click **Open Pose Workbench…** in the top-right header to run **Label QC** (catching L/R swaps or bone outliers) and **Active Learning Outliers** (sending high-uncertainty frames straight to Annolid's Frame Selection Queue for rapid relabeling).
3. **Headless / Batch CLI Equivalents:** Every FastPose Studio step is reproducible from the command line:

```bash
# 1. Train FastPose v4 with a Regime Guide preset (multi-animal HRNet-W18s s32 + RepVGG + PolInv)
annolid-run train fast_pose \
  --data ./my_pose_dataset \
  --output ./runs/fastpose_v4_h18s \
  --preset multi_v4_hrnet \
  --input-size 192x320 --epochs 25 --device auto

# 1b. Train FastPose v4 single-animal peak-accuracy compact ReLU ResNet-18 (2.98 MB INT8, 165 FPS CPU)
annolid-run train fast_pose \
  --data ./my_oft_dataset \
  --output ./runs/fastpose_v4_oft_r18 \
  --preset single_v4_accuracy --device auto

# 2. Sub-MB v4 ShuffleNetV2 cross-resolution distillation from a trained HRNet-W18s teacher (0.82 MB, 232–251 FPS)
annolid-run train fast_pose \
  --data ./my_pose_dataset \
  --output ./runs/fastpose_v4_shuf_kd \
  --preset multi_peak_accuracy --backbone shufflenet_v2 --variant nano \
  --teacher-weights ./runs/fastpose_v4_h18s/last.pt \
  --distill-weight 0.5 --distill-cwd-weight 0.25 \
  --epochs 40 --lr 1.5e-3 --device auto

# 3. Continual few-shot fine-tuning (5–15 frames) from a panoptic FastPose checkpoint (zero forgetting)
annolid-run train fast_pose \
  --data ./my_fewshot_lab_dataset \
  --output ./runs/fastpose_replay \
  --init-weights ./panoptic_v3_h18s/best.pt \
  --init-mode finetune --memory-replay \
  --replay-threshold 0.65 --balanced-groups \
  --epochs 25 --device auto

# 4. Run batched v4 ONNX video inference (P-core CPU, pose-quality rescoring & mask-free Voronoi Re-ID)
annolid-run predict fast_pose \
  --weights ./runs/fastpose_v4_h18s/best_int8.onnx \
  --input ./trial_01.mp4 \
  --out ./preds/trial_01 \
  --backend onnx --ort-provider cpu --pose-rescore-alpha 0.25 \
  --temporal-smooth --confidence-weighted --appearance-reid --max-animals 2

# 5. Quantize MobileNetV3-Small with 12-ep leaf-head-protected CLE + STE QAT (0.57 MB @ 271–306 FPS CPU)
annolid-run quantize-pose ./runs/fastpose_mv3/best.pt \
  --data ./my_pose_dataset --qat-epochs 12 \
  --output ./runs/fastpose_mv3_qat --device auto --json

# 6. Inspect all available flags at any time
annolid-run help train fast_pose
annolid-run help predict fast_pose
annolid-run quantize-pose --help
```

---

## Quick Troubleshooting & Best Practices

- **Wide-field tiny-animal arenas (`<7%` frame width, e.g., Sturman OFT `6.3%`):** Compressing full wide-field frames to `192×256` shrinks a 13-keypoint mouse to ~16 px and aliases fine head/rearing posture. When **Inspect Source** warns of `<7%` animal span, increase input resolution (`>=320`) or deploy the **`7.37 MB` (`6.9M`) detector-free pure-CPU INT8 cascade** (`CascadePosePredictor` in `annolid.pose.hrnet`, **`38.6 FPS`** pure CPU), which achieves statistical parity with 25M GPU DeepLabCut ResNet-50 across 7 strictly disjoint Sturman OFT videos (`60.6%` vs. `60.7%` LOVO HGB; `57.2%` vs. `52.9%` LogReg, `p=0.016`; `61.1%` vs. `59.5%` RF).
- **White-coat / multi-lab generalization & few-shot transfer (`5–15` frames):** Enable **Polarity-Inv + IR Washout** (`--polarity-invert-prob 0.15 --bg-washout-prob 0.08`) for zero-inference-cost white-coat rescue (`+41.5 pp` zero-shot on top-down WhiteMice, `+27.7 pp` single-stage). When onboarding a novel lab or white-on-white bedding rig, initialize with `--init-weights <panoptic_ckpt.pt> --init-mode finetune --memory-replay` to reach `78.7%` PCK / `98.6%` recall in just `10` labeled frames on guard-banded WhiteMice and `87.3–89.1%` PCK in `5–15` frames on strict 8-video maDLC Tri-Mouse LVO while retaining `0.0/23` forgetting.
- **Zero-retraining FastPose v4 lift on existing v3 checkpoints:** Simply loading any existing v3 `.onnx` or `.pt` checkpoint in FastPose v4 automatically activates the `8.4×`-faster anti-aliased Gaussian-pyramid LUT preprocessor, logit-DARK decoding, lever-arm snapping, and pose-quality rescoring (`--pose-rescore-alpha 0.25`), lifting frozen checkpoints by **`+4.4 to +7.3 pp` OKS@0.10** and **`1.37–2.20×` CPU FPS** (`128.5–134.8 FPS` R18 INT8, `85.2–92.3 FPS` H18s INT8, `222.9–250.4 FPS` ShuffleNetV2 INT8, `271.1–305.7 FPS` MV3 CLE+QAT) with zero retraining.
- **MobileNetV3-Small quantization (`quantize-pose`):** Static PTQ `A8W8` collapses `mobilenet_v3_small` (`72.8% → 14.5%` MARS PCK) due to wide stem/SE activation outliers (`98.7` peak). Run 12-epoch leaf-head-protected Analytical CLE + STE QAT (`annolid-run quantize-pose best.pt --data ./dataset --qat-epochs 12`, which enables `--exclude-heads-only` automatically), cutting peak activation `98.7 → 27.0` and rescuing `A8W8` to **`73.6%` PCK (`+59.2 pp` over PTQ, exceeding FP32 `72.8%`) in `0.57 MB` at `271.1–305.7 FPS` pure CPU**.
- **Multi-animal identity locking (`--appearance-reid` vs. `correct-pose-ids` → `filter-pose`):** On long distinct-coat social recordings (4,881-frame CalMS21 `mouse083` and 5-video 52,184-frame native 30 Hz CalMS21 cohort), mask-free Voronoi pose-corridor Re-ID (`--temporal-smooth --appearance-reid --max-animals 2`, `<0.9 ms/frame` CPU with automatic Fisher SNR gating) lifts `mouse083` IDF1 from `74.0%` (motion-only) to **`97.1%`** (`97.7%` after uniform 2-instance ghost pruning, `15.6 px` global RMSE) and raises 5-video CalMS21 LOVO 4-class human ethology by **`+23.0 pp`** (`37.0% → 60.0%` HGB, `61.2%` LogReg, `99.8%` identity consistency, `r = 0.975` social time-budget correlation). When animals share identical coats (e.g., 3 C57BL/6 mice in maDLC Tri-Mouse) or require exact 2-track locking and audit spans, pair FastPose with `annolid-run correct-pose-ids --naming-style prefixed --apply` (**Analysis → Cutie Mask → Pose ID Audit…**), reaching **`98.3%` IDF1 / `4` IDSW** (`288×` IDSW reduction, `26.8×` manual audit compression) on `mouse083` and `100%` swap detection (`3/3` clips) on identical-coat Tri-Mouse. See the [Real CalMS21 FastPose + Cutie Pose Cleaning Walkthrough](calms21_fastpose_cutie_pose_cleaning.md).
- **Further reading:** See the [Pose Estimation Workflow](../pose_estimation_workflow.md) and the full FastPose v3+v4 technical paper ([`paper/annolid_fastpose/annolid_fastpose.pdf`](https://github.com/healthonrails/annolid/blob/main/paper/annolid_fastpose/annolid_fastpose.pdf), LaTeX source [`annolid_fastpose.tex`](https://github.com/healthonrails/annolid/blob/main/paper/annolid_fastpose/annolid_fastpose.tex)).
