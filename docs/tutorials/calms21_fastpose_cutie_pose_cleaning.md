# Real CalMS21 Walkthrough: FastPose Inference, Cutie Mask Pose ID Correction & Pose Cleaning (`mouse083`)

This end-to-end real-data tutorial walks through running **Annolid FastPose** on a full multi-animal social-interaction recording (**CalMS21 `mouse083_task1_annotator1.mp4`**: `4,881 frames`, `1024 × 570`, `30 FPS`, `162.7 s`), anchoring anonymous multi-animal pose predictions to **Cutie tracked whole-animal COCO RLE masks**, safely rescuing close-contact **chimera skeletons**, pruning unmatched ghost detections, and cleaning outlier spikes and jitter with **`annolid-run filter-pose`**.

Every metric, screenshot, and animated overlay below is measured directly on the full `4,881`-frame recording against CalMS21 human ground truth (`65,883` valid keypoints).

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>54.5 FPS CPU (INT8)</strong>
    <span>3.33 MB ONNX · 4,881 frames in 89.6 s (23.1 FPS FP32)</span>
  </div>
  <div class="ann-stat">
    <strong>98.6% MOT IDF1</strong>
    <span>47.6% motion-only (18 tracks) → 2 semantic IDs · 8 IDSW</span>
  </div>
  <div class="ann-stat">
    <strong>65.1× Compression</strong>
    <span>86.5% auto-handled · 87.5% residual ID errors in top 15 spans</span>
  </div>
  <div class="ann-stat">
    <strong>18.5 px RMSE (−88.7%)</strong>
    <span>0.803 OKS mAP · −98.8% spikes · −94.3% jitter</span>
  </div>
</div>

![Animated Before vs. After comparison on real CalMS21 mouse083 showing raw FastPose identity swaps on the left and Cutie-anchored, filter-pose cleaned resident and intruder skeletons on the right](../imgs/calms21_fastpose_cutie/calms21_before_after_demo.gif)
*Real CalMS21 `mouse083` close-contact social bout (`frames 2655–2775`): raw FastPose detections flicker between `mouse_1` and `mouse_2` (left), while Cutie tracked COCO RLE masks plus `filter-pose` lock semantic `resident` (cyan) and `intruder` (coral) trajectories continuously across the entire `162.7 s` recording (right).*

!!! tip "New to Cutie Pose ID Audit or want a 2-second offline sandbox first?"
    Start with the [Step-by-Step Offline Tutorial (60-frame synthetic demo)](cutie_pose_id_audit_tutorial.md) or read the [Cutie Mask-Guided Pose ID Audit Reference](../cutie_pose_id_audit.md). For the underlying FastPose v3+v4 architecture and benchmarks, see the [FastPose Studio Tutorial](fastpose_studio_tutorial.md) and [`paper/annolid_fastpose/annolid_fastpose.pdf`](https://github.com/healthonrails/annolid/blob/main/paper/annolid_fastpose/annolid_fastpose.pdf).

---

## Why Order of Operations Matters in Multi-Animal Pose Pipelines

A common pitfall in multi-animal behavioral pipelines is running temporal smoothing **before** fixing identity switches. Smoothing across an identity swap smears keypoints across open space between two animals and corrupts downstream social kinematics.

The right four-stage order is:

```mermaid
flowchart LR
    V["1. Raw Video<br/>mouse083 (4,881f @ 30 FPS)"] --> FP["2. FastPose ONNX<br/>23.1 FPS FP32 / 54.5 FPS INT8<br/>(unlinked mouse_1 / mouse_2)"]
    CM["Cutie Tracked Masks<br/>*_tracking.csv COCO RLE<br/>(1 seed frame → resident & intruder)"] --> CID
    FP --> CID["3. Cutie Pose ID Audit & Rescue<br/>~10 s RLE scan · 86.5% auto-handled<br/>65.1× audit compression · orphan-guarded rescue"]
    CID --> CLN["4. Ghost Prune + filter-pose<br/>Confidence, jump & bone bounds<br/>Linear gap fill + SavGol smooth"]
    CLN --> OUT["Clean Semantic Tracks<br/>2 tracks (resident, intruder)<br/>98.3–98.6% IDF1 · 0.803 OKS mAP"]
```

---

## Step 1: Run FastPose ONNX Inference on Real CalMS21 Footage

Run a trained 7-keypoint Caltech MARS FastPose checkpoint (`nose`, `left_ear`, `right_ear`, `neck`, `left_hip`, `right_hip`, `tail_base`, trained on `400` Caltech MARS frames and evaluated zero-shot cross-corpus on unseen CalMS21 `mouse083`) directly on the source video in pure CPU ONNX Runtime:

```bash
# FP32 ONNX (23.1 FPS CPU) — or pass best_int8.onnx for 54.5 FPS CPU (1.8x real-time)
annolid-run predict fast_pose \
  --weights ./fastpose_mars_v22_r18/best.onnx \
  --input ./mouse083_task1_annotator1.mp4 \
  --out ./fastpose_raw \
  --backend onnx --batch 16 --json
```

On an Apple M2 CPU (pure ONNX Runtime, zero GPU), FastPose v2.2 ResNet-18 (`224 × 384`) processes all **`4,881` frames** in **`211.2 s` (`23.1 FPS`, `12.69 MB` FP32)**—or **`89.6 s` (`54.5 FPS`, `1.8×` real-time, `3.33 MB` per-channel INT8)**—with **`7.17–7.19 px`** frame-oracle median localization error (`0.796–0.801` oracle OKS mAP).

### Why Pose-Only Tracking Still Fails on Long Social Assays

Even with sharp per-frame localization, pose-only detectors lack persistent visual identity under standard global 1-to-1 MOT evaluation (**IDF1** and **CLEAR-MOT IDSW**):

- **Raw unlinked FastPose (`./fastpose_raw`):** Outputs anonymous score-ordered instances (`mouse_1..mouse_4`) that incur **`1,145` CLEAR-MOT ID switches** FP32 (`1,197` INT8), collapsing global **IDF1 to `67.88%`** (`67.68%` INT8), global OKS mAP to **`0.431`** (`0.436` INT8), **`163.40 px`** global RMSE, and **`8,864`** frame-to-frame jumps `>45 px`.
- **Motion-only Hungarian + One-Euro tracking (`--temporal-smooth`):** Eliminates score-order flicker but shatters 2 mice into **`18` anonymous track fragments (`track_1..track_18`)** plus `29` CLEAR-MOT ID switches—the white intruder's initial `track_2` breaks at **Frame `287`** (`<10 s`), dragging global **IDF1 down to `47.55%`** (`46.7%` longest-track coverage; **`0.405` global OKS mAP**).
- **Motion-only + `filter-pose` (isolated non-Cutie control):** Running `filter-pose` directly on the 18 motion-only fragments suppresses local spikes (`607 → 48`) and jitter (`7.46 → 3.74 px/f²`) on short tracklets, yet cannot repair fragmentation: global **IDF1 stays stuck at `47.56%`** (`31` IDSW, `46.9%` coverage, **`0.407` global OKS mAP**).
- **Mask-free appearance Re-ID (`--temporal-smooth --appearance-reid`):** When animals have distinct coats and no Cutie masks are available, Annolid's opt-in Voronoi pose-corridor descriptor (`0.83 ms/frame` CPU) with Fisher between-vs-within SNR gating lifts full-session `mouse083` global **IDF1 from `47.55% → 97.44%`** (`97.30%` FP32 / `96.47%` INT8 after `filter-pose`, `0.798–0.805` OKS mAP) with **zero masks and zero seed frames**, while safely gating off (`100.0%` IDF1, `0` IDSW) on visually identical C57BL/6 mice and unevenly lit 5-zebrafish tanks. Cutie VOS masks still remain the gold standard for identical-coat occlusions, ghost pruning (`2` vs. `7–8` IDs), chimera rescue, and lowest IDSW (`8–12` vs. `37–80`).

---

## Step 2: Anchor Pose IDs to Cutie COCO RLE Masks (`correct-pose-ids`)

Cutie VOS maintains long-term appearance memory for whole-animal instance masks seeded from a **single initial frame (`Frame 0000`)** and propagated across all `4,881` frames (`resident`: black tethered mouse, `4,881/4,881` frames; `intruder`: white mouse, `4,876/4,881` frames).

First run a **non-mutating dry-run audit** pairing your Cutie `*_tracking.csv` (exact COCO RLE masks, decoded in pure NumPy without `pycocotools`) with your motion-linked FastPose predictions:

```bash
# Non-mutating dry-run audit (safe default — never modifies files without --apply)
annolid-run correct-pose-ids ./mouse083_cutie_masks_tracking.csv \
  --pose-source ./fastpose_motion_linked \
  --pose-schema ./fastpose_raw/pose_schema.json \
  --report-out ./cutie_audit_report.json \
  --review-csv ./cutie_review_queue.csv \
  --json
```

Across all `4,881` real frames, the pure-NumPy RLE alignment finishes in **`7.5–10.4 seconds`** and reports:

- **`86.5%` auto-handled** (`4,223 / 4,881` frames) with zero manual edits.
- **`13.5%` needs review** (`658` frames), compressed **`65.1×`** into just **`75` ranked `AuditSpan`s**.
- **High-recall priority queue:** Auditing only the **top `15` ranked spans** (`<1 min` at `~3 s/span`) captures **`7/8` (`87.5%`)** of all residual ID-mismatch frames (reducing pre-filter IDSW `20 → 2`, `99.99%` semantic ID accuracy), and all `75` spans capture **`52/56` (`92.9%`)** of GT-defined chimera frames.
- **`9,386` pose instances** unified from `18` anonymous fragments into persistent semantic **`resident`** and **`intruder`** labels (**`97.66%` global IDF1**, **`0.796` global OKS mAP**, `99.86%` per-frame ID accuracy), isolating **`331`** close-contact chimera skeletons and **`26`** unmatched false-positive ghost detections (`pose_unmatched`).

![Real CalMS21 Frame 0260 zoomed close social investigation showing exact decoded Cutie COCO RLE masks anchoring resident and intruder 7-keypoint skeletons](../imgs/calms21_fastpose_cutie/calms21_rle_alignment_f260.png)
*Frame `0260` (close social investigation): exact pure-NumPy COCO RLE masks for `resident` (cyan) and `intruder` (coral) cleanly separate nose-to-body contact where bounding boxes overlap heavily.*

!!! note "Automatic Dynamic FastPose Prefix Stripping (`PoseSchema.keypoints`)"
    Multi-animal FastPose writes LabelMe point labels like `mouse_1_nose` or `track_12_tail_base` alongside a `pose_schema.json` whose `keypoints` are defined while `instances` is empty (`[]`). Annolid's `parse_shape_identity()` automatically matches exact base keypoints first (so `left_ear` is never split) and otherwise strips the longest known schema keypoint suffix. When rewriting to Cutie identities with `--naming-style prefixed`, `mouse_1_nose` becomes clean **`resident_nose`** (never double-prefixed `resident_mouse_1_nose`), keeping canonical keypoint names intact for both chimera collision checks and `filter-pose` bone-length bounds.

---

## Step 3: Interactive Minimal-Effort Audit Over the Real Video Backdrop

Open **`Analysis → Cutie Mask → Pose ID Audit…`** (or **Pose Estimation Workbench (`Ctrl+Shift+P`) → Tab 7**) to visually inspect only the top ranked risk spans:

1. Point **Cutie Masks** to `mouse083_cutie_masks_tracking.csv` and **Pose Source** to your FastPose predictions directory, then click **Preview & Audit (Dry-Run)**.
2. Check **Video backdrop** above the preview panels so Annolid renders the real `mouse083` grayscale frames directly beneath the Cutie mask contours and skeletons.
3. Review the ranked table top-to-bottom (Rank #1 is the intense close-contact mounting bout `frames 2694–2855`, `key_frame = 2717`) using single-key triage shortcuts: **`A`** Approve, **`S`** Swap / Swap forward, **`R`** Revert, **`O`** Override, **`C`** Rescue Chimera, **`K`** Defer, **`N`** Next Pending.

![Annolid CutiePoseIDAuditDialog loaded on real CalMS21 mouse083 with 86.5% auto-handled KPI banner, ranked mounting chimera spans table, and Before vs After overlays over the real video backdrop](../imgs/calms21_fastpose_cutie/calms21_gui_audit_backdrop.png)
*Desktop GUI (`CutiePoseIDAuditDialog`) auditing all `4,881` frames of `mouse083`: the KPI banner displays `86.5%` auto-handled and `65.1×` compression (`75` pending spans), while the bottom canvases show `Before` (`track_9` / `track_11`) vs. `After` (`resident` / `intruder`) directly over the real `mouse083` video backdrop.*

---

## Step 4: Collision-Safe Chimera Keypoint Rescue (Opt-In or 1-Click `C`)

During tight dyadic mounts, single-stage pose decoders occasionally assign a few keypoints (such as `nose` or `right_ear`) to the partner mouse's skeleton. You can untangle these either per span in the GUI (**Rescue Chimera (`C`)**) or automatically in CLI batch mode via `--auto-rescue-chimeras`:

```bash
annolid-run correct-pose-ids ./mouse083_cutie_masks_tracking.csv \
  --pose-source ./fastpose_motion_linked \
  --pose-schema ./fastpose_raw/pose_schema.json \
  --naming-style prefixed \
  --auto-rescue-chimeras \
  --apply \
  --output ./fastpose_cutie_rescued \
  --report-out ./cutie_rescued_report.json \
  --review-csv ./cutie_rescued_review_queue.csv
```

How the safety engine behaves on real `mouse083` footage (passing `--pose-source ./fastpose_raw` works similarly with `82` rescued keypoints across `40` frames and `78.3%` auto-handled; motion-linking first removes `rapid_id_flicker` noise):

- **Clean transfers & mutual swaps (`92` keypoints rescued across `43` matched frames, `0` orphan stubs):** On real **Frame `2702`**, `resident` and `intruder` mutually swapped their `nose` and `right_ear`. Collision-safe rescue swaps all 4 keypoints back into their owning Cutie masks and re-scores the frame to **`0` remaining issues**.
- **Strict collision & orphan-stub guard (`316` frames held for human audit, `0` silent overwrites):** Rescue refuses both to overwrite a valid in-mask keypoint already owned by the target animal (e.g., real **Frame `2261`**) *and* to move foreign keypoints onto an unmatched Cutie mask (which would otherwise spawn partial 2-keypoint orphan skeletons). Blocked frames emit `chimera_rescue_collision` and stay in the review queue. Because global session RMSE/IDF1 is nearly identical with or without auto-rescue (`18.40` vs. `18.47 px` RMSE, `0.796` vs. `0.797` OKS mAP), `--auto-rescue-chimeras` remains strictly opt-in.

| Real Mutual Chimera Rescue (Frame `2702`) | Real Collision Guard Held for Audit (Frame `2261`) |
| :---: | :---: |
| ![Animated real CalMS21 Frame 2702 chimera rescue swapping 4 tangled nose and right_ear keypoints cleanly back into owning Cutie masks](../imgs/calms21_fastpose_cutie/calms21_chimera_rescue_f2702.gif) | ![Real CalMS21 Frame 2261 collision guard holding tangled keypoints in crimson rather than overwriting valid resident keypoints](../imgs/calms21_fastpose_cutie/calms21_collision_guard_f2261.png) |

---

## Step 5: Prune Unmatched Ghosts & Clean Trajectories (`filter-pose`)

Once Cutie masks have locked every frame to semantic `resident` and `intruder` identities, prune any unmatched non-Cutie ghost instances (`27` false positives across `4,881` frames) and run **`annolid-run filter-pose`** to suppress confidence dropouts, velocity spikes, anatomical bone-length violations, and high-frequency jitter:

```bash
annolid-run filter-pose ./fastpose_cutie_rescued \
  --pose-schema ./fastpose_raw/pose_schema.json \
  --min-confidence 0.25 \
  --max-jump-px 55 \
  --jump-mad 4.5 \
  --enforce-bone-bounds \
  --max-edge-stretch 1.8 \
  --min-edge-shrink 0.35 \
  --interpolate linear --max-gap 5 \
  --method savgol --window 5 --polyorder 2 \
  --fps 30 \
  --output ./fastpose_cleaned \
  --json
```

Across the `4,881` identity-locked frames (`65,694` input keypoints), `filter-pose` cleans:

- **`107`** low-confidence keypoints (`< 0.25`) masked,
- **`787`** velocity-jump spikes (`> 55 px` or `4.5 × MAD`) masked (`778` without auto-rescue)—catching real failures like the **`230 px`** `tail_base`/hip spike on **Frame `2260`** and the **`195 px`** head-tail flip on **Frame `3122`**,
- **`631`** stretched/collapsed anatomical bone-length outliers masked (`628` without auto-rescue),
- **`1,698`** short gaps (`≤ 5` frames) linearly interpolated (`1,680` without auto-rescue), and
- **`65,850`** keypoints Savitzky-Golay smoothed (`mean displacement = 2.48 px`).

### Verified Full-Session MOT & Pose Benchmark Against CalMS21 Human Ground Truth

![Verified 4,881-frame CalMS21 mouse083 de-confounded MOT/IDF1, RMSE/spikes, human-audit recall curve, and identical-coat swap stress test](../imgs/calms21_fastpose_cutie/calms21_metrics_benchmark.png)

| Pipeline Stage (`mouse083`, 4,881 Frames, 9,762 GT Instances) | Track IDs | Global IDF1 | CLEAR IDSW | Longest Cov. | Global RMSE / p50 | Global OKS mAP | Jump Spikes (>45 px) | Mean Jitter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1a. Raw FastPose FP32 (23.1 FPS CPU)** | 4 (`mouse_1..4`) | 67.88% | 1,145 | 66.7% | 163.40 / 11.87 px | 0.431 | 8,864 (`13.55%`) | 80.81 px/f² |
| **1b. Raw FastPose INT8 (3.33 MB, 54.5 FPS CPU)** | 4 (`mouse_1..4`) | 67.68% | 1,197 | 66.9% | 164.23 / 11.75 px | 0.436 | 9,169 (`13.86%`) | 83.55 px/f² |
| **2. Motion-Only (`--temporal-smooth`)** | **18** (`track_1..18`) | **47.55%** | 29 | 46.7% | 17.16\* / 7.29 px | 0.405 | 607 (`0.93%`) | 7.46 px/f² |
| **3. Motion-Only + `filter-pose` *(no Cutie control)*** | **18** (`track_1..18`) | **47.56%** | 31 | 46.9% | 16.66\* / 7.34 px | 0.407 | **48 (`0.07%`)** | **3.74 px/f²** |
| **4. Cutie Mask ID Auto-Correction (standard RLE)** | 2 + ghosts | 97.66% | 33 | 95.9% | 19.90 / 7.15 px | 0.796 | 1,276 (`1.95%`) | 10.87 px/f² |
| **5. Cutie ID + Ghost Prune + `filter-pose` (FP32)** | **2** (`res.`, `int.`) | 98.32% | 12 | 96.8% | **18.40** / 7.10 px | 0.796 | 98 (`0.15%`) | 4.58 px/f² |
| **6. Cutie ID + Auto Rescue + Ghost Prune + `filter-pose`** | **2** (`res.`, `int.`) | 98.32% | 12 | 96.8% | 18.47 / 7.10 px | 0.797 | 100 (`0.15%`) | 4.58 px/f² |
| **7. INT8 End-to-End (54.5 FPS + Cutie + `filter-pose`)** | **2** (`res.`, `int.`) | **98.64%** | **8** | **97.3%** | 18.47 / **7.07 px** | **0.803** | 115 (`0.17%`) | 4.70 px/f² |

*\*Stages 2–3 report RMSE over only the 46.7–46.9% of frames covered by the single best-matched fragment per animal (19.77 / 19.17 px across all 18 fragments under per-fragment oracle assignment), masking the 18-track fragmentation that collapses global IDF1 to 47.6% and global OKS mAP to 0.407. Stage 7 runs all 4,881 frames at **54.5 FPS pure CPU (1.8× real-time)** and reaches **98.64% IDF1**, **97.31% MOTA**, **99.96% semantic ID accuracy**, and **0.803 global OKS mAP**. On a controlled 120-frame identical-coat Cutie mask-swap stress test (swap injected at `f=60`), `cutie_mask_swap_suspect` pinpoints exact `f=60` (`120×` compression, 1 span) and a single `Swap forward` click restores global IDF1 `50.0% → 100.0%`, IDSW `2 → 0`, and RMSE `83.72 → 0.00 px`. Ground-truth scoring aligns legacy CalMS21 image-handedness ear/hip order to canonical MARS anatomical left/right.*

---

## Step 6: Python API Equivalent (End-to-End Script)

```python
from annolid.annotation.pose_interop.converters import read_pose_dataset
from annolid.annotation.pose_interop.labelme import write_pose_to_labelme_dir
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.predictor import FastPosePredictor
from annolid.postprocessing import (
    CutiePoseIDConfig,
    PoseFilterConfig,
    correct_pose_ids_with_cutie_masks,
    filter_pose_dataset,
)

# 1. Run FastPose ONNX inference
FastPosePredictor("./fastpose_mars_v22_r18/best.onnx", backend="onnx").predict_video(
    "./mouse083_task1_annotator1.mp4",
    "./fastpose_raw",
    batch_size=16,
)
schema = PoseSchema.load("./fastpose_raw/pose_schema.json")

# 2. Anchor IDs to Cutie COCO RLE masks + collision-safe chimera rescue
audit = correct_pose_ids_with_cutie_masks(
    "./mouse083_cutie_masks_tracking.csv",
    pose_source="./fastpose_raw",
    pose_schema=schema,
    output_path="./fastpose_cutie_rescued",
    config=CutiePoseIDConfig(
        auto_rescue_chimeras=True,
        keypoint_naming_style="prefixed",
    ),
    apply_changes=True,
    report_path="./cutie_rescued_report.json",
)
print(
    f"Auto-handled: {audit.auto_handled_pct:.1f}% | "
    f"Compression: {audit.review_compression_ratio:.1f}x | "
    f"Rescued kps: {audit.chimera_keypoints_rescued}"
)

# 3. Prune unmatched non-Cutie ghosts & clean trajectories with filter-pose
ds = read_pose_dataset("./fastpose_cutie_rescued", pose_schema=schema)
for fr in ds.frames:
    fr.instances = [
        inst for inst in fr.instances if inst.instance_name in {"resident", "intruder"}
    ]

cleaned_ds, summary = filter_pose_dataset(
    ds,
    config=PoseFilterConfig(
        min_confidence=0.25,
        max_jump_px=55.0,
        jump_mad_multiplier=4.5,
        enforce_bone_bounds=True,
        interpolate="linear",
        max_gap_frames=5,
        method="savgol",
        window_length=5,
        polyorder=2,
        fps=30.0,
    ),
    pose_schema=schema,
)
write_pose_to_labelme_dir(
    cleaned_ds,
    "./fastpose_cleaned",
    overwrite=True,
    prefix_labels_with_instance=True,
    pose_schema_override=schema,
)
print(summary.to_dict())
```

---

## Related Guides & Next Steps

- [Cutie Mask-Guided Pose ID Audit Reference](../cutie_pose_id_audit.md) — affinity formula, pure-NumPy COCO RLE details, issue codes, and CLI/Python API reference
- [Step-by-Step Offline Cutie Pose ID Audit Tutorial](cutie_pose_id_audit_tutorial.md) — 2-second 60-frame offline sandbox + dual-source DeepLabCut/SLEAP/COCO exports
- [FastPose Studio Tutorial](fastpose_studio_tutorial.md) — train, quantize, and benchmark custom FastPose models in the GUI
- [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](mouse083_resident_intruder_showcase.md) — ethograms, spatial zones, and HTML5/SVG reports on the same recording
- [Pose Estimation Workflow](../pose_estimation_workflow.md) — `eval-pose`, `extract-outliers`, `pose-kinematics`, and `render-pose-video`
