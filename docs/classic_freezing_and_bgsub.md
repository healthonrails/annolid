# Pixel-Change Freezing, Classic BgSub Tracking & Named Epochs (CPU-Only)

Annolid includes a lightweight, zero-GPU classical analysis suite built exclusively on **NumPy + OpenCV** so it runs out of the box in lean `annolid[gui]` installs and frozen desktop bundles with no model weights or PyTorch required.

It covers four tightly integrated capabilities:

1. **Empty-chamber noise-floor calibration & mask-free pixel-change freezing** (side-view or overhead fear conditioning, single chamber, multi-chamber grid, or batch folders).
2. **Training-free single-animal background-subtraction tracking (`track-bgsub`)** with median background modeling, signed polarity (`abs` / `dark` / `light`), morphological wire/tether removal, soft prior-location windows, and batch visual QC contact sheets.
3. **Exclusion polygon zones (`exclusion_mask`)** in `*_zones.json` to ignore blinking cue LEDs, burned-in timestamps, specular glare, or tether anchor ports without polluting positive zone occupancy metrics.
4. **Named experimental epochs (`EpochSpec`)** shared across pixel freezing, trajectory kinematics, zone analysis, and behavior time budgets.

---

## 1. Empty-Chamber Noise Calibration & Pixel-Change Freezing

### Step A — Calibrate the camera noise floor

Point `calibrate-freezing` at an empty conditioning-chamber recording (or an animal-free baseline segment via `--start-frame` / `--end-frame`) to estimate the 99.99th percentile of frame-to-frame grayscale camera/codec flicker and obtain a recommended `--motion-cutoff` (`2 × p99.99`):

```bash
annolid-run calibrate-freezing empty_chamber.mp4 \
  --num-frames 100 \
  --sigma 1.0 \
  --output-dir calibration_out \
  --json
```

Outputs include `*_noise_floor_calibration.json` (with `p95`, `p99`, `p99_9`, `p99_99`, and automatic warnings if moving hands, subjects, camera drift, or blinking HUD overlays contaminate the calibration clip) and a standalone `*_noise_floor_histogram.svg` showing the empirical pixel-difference distribution with the recommended cutoff line.

### Step B — Run mask-free freezing detection

```bash
annolid-run pixel-freezing conditioning_trial.mp4 \
  --motion-cutoff 12.0 \
  --freeze-threshold 200 \
  --threshold-mode pixels \
  --min-duration 1.0 \
  --crop 0,60,640,420 \
  --zone-file chamber_zones.json \
  --epochs "Baseline=0:180,CS1=180:210,ITI1=210:270,CS2=270:300" \
  --qa-video \
  --output-dir freezing_out
```

Key options:

- `--threshold-mode fraction`: express `--freeze-threshold` as a fraction of active non-excluded pixels (`0..1`) instead of raw pixel count so thresholds generalize across resolutions and crops.
- `--crop x,y,w,h` and `--zone-file`: crop out overhead cables/tethers and mask out internal `exclusion_mask` polygons (e.g., blinking cue LEDs).
- `--arena-grid 2x2` or `--arenas-file arenas.json`: score multiple fear-conditioning chambers in a single video pass.
- `--events-csv cues.csv --event-behaviors Tone`: automatically derive named experimental epochs from a BORIS / Annolid behavior events CSV.
- `--qa-video`: exports a stacked verification MP4 showing the raw cropped frame with `FREEZING` / `ACTIVE` status above the live binary changed-pixel mask (with excluded polygons tinted).
- Pass a **directory** as `source_path` to batch-process an entire folder and write `batch_pixel_freezing_summary.csv`.

Every single-video run exports atomic `*_frames.csv` (with embedded parameter provenance), `*_bouts.csv`, BORIS-compatible `*_events.csv`, optional `*_epochs.csv`, `*_trace.svg`, and `*_summary.json`.

---

## 2. Training-Free Single-Animal Tracking (`track-bgsub`)

For clean single-subject overhead assays (Open Field, Elevated Plus Maze, Morris Water Maze, Barnes Maze), `track-bgsub` computes a pixel-wise median background frame to strip out the moving animal automatically and tracks the subject's intensity-weighted center of mass on CPU:

```bash
annolid-run track-bgsub oft_session.mp4 \
  --polarity dark \
  --percentile 99.5 \
  --remove-wire --wire-kernel 5 \
  --window-size 100 --window-weight 0.9 \
  --downsample 0.5 \
  --zone-file oft_zones.json \
  --px-per-cm 12.5 \
  --epochs "Min1=0:60,Min2=60:120,Min3=120:180" \
  --preview-examples 4 \
  --output-dir oft_out
```

Key behaviors:

- **Contrast polarity (`--polarity`)**: use `dark` to track a dark mouse while ignoring a bright white fiber-optic tether, `light` for an albino subject over a dark floor, or `abs` for mixed backgrounds.
- **Largest-component filtering (enabled by default; disable with `--no-largest-component`)**: keeps only the highest-intensity-mass 8-connected foreground blob before center-of-mass computation, automatically rejecting distant burned-in timestamps, cue LEDs, wall reflections, and water-surface glare even on uncropped videos.
- **Crop-invariant thresholding (`--peak-fraction`)**: optional cutoff as a fraction of the frame's peak difference (e.g., `--peak-fraction 0.45`) that stays invariant to arena crop size and animal-to-frame area ratio, overriding `--percentile` when specified.
- **Wire / tether removal (`--remove-wire --wire-kernel K`)**: applies morphological opening sized between wire width and animal body width, automatically falling back to the un-opened difference map (and recording a warning) if `K` ever erodes the animal to zero.
- **Soft prior-location window (`--window-size`, `--window-weight`)**: down-weights detections outside a box around the previous position by `1 - weight` rather than hard-zeroing them — rejecting experimenter hands or transient glare while still recovering if the subject moves rapidly or re-enters after leaving the frame.
- **Full-resolution coordinate remapping**: `--downsample` and `--crop` accelerate tracking in memory while exporting all `cx`, `cy`, and `x1..y2` columns in full source-video coordinates compatible with Annolid's zone analysis, kinematics, and Track QC tools.
- **Batch visual QC contact sheet**: passing a folder of videos outputs `batch_classic_summary.csv` plus self-contained `batch_qc_contact_sheet.html` and `batch_qc_contact_sheet.png` showing each video's trajectory + zone outlines over its own median background frame next to its Gaussian occupancy heatmap.

---

## 3. Exclusion Polygon Masks (`exclusion_mask`)

Any polygon shape in a `*_zones.json` file whose `flags.zone_kind` is set to `exclusion_mask` (or aliases `ignore_region`, `ignore_mask`, `exclude`, `mask_out`) is:

- **Excluded** from positive zone occupancy, entry counts, and assay indices in `GenericZoneEngine` and `ZoneAssayProfile`.
- **Masked out** before motion/difference evaluation in `pixel-freezing`, `track-bgsub`, and optical-flow `FreezingAnalyzer`.

---

## 4. Named Experimental Epochs & Decode Preflight Across Existing Tools

- **Named epochs (`--epochs`)** are supported across `pixel-freezing`, `track-bgsub`, `kinematics`, and `zone-analysis`. Inline syntax accepts `"Name=start:end"` in seconds by default, or `"Name=start:end@frames"` for frame indices, as well as JSON, YAML, or CSV epoch files.
- **Background-anchored QC visuals in `kinematics` and Unified Reports**: pass `--video-path` (and optional `--zone-file`) alongside `--output-dir` to emit `kinematics_trace_on_background.png` and `kinematics_occupancy_heatmap.png` anchored on the video's median background; Annolid's Unified HTML Report embeds both visuals automatically whenever a video file is present.
- **When to choose classical vs deep-learning pipelines**: `pixel-freezing` and `track-bgsub` excel on **fixed-camera, single-animal** (or spatially partitioned multi-chamber) setups where CPU throughput and zero training labels matter; use Annolid's Cutie / SAM / YOLO / FastPose pipelines for **multi-animal social interactions**, **moving/handheld cameras**, **severe occlusion**, or **anatomical body-part kinematics**.
- **Video decode & seek preflight (`check-timing --probe-decode`)**: adds a fast sequential OpenCV readability and random-seek consistency probe to catch unreadable P-frames or broken seek tables in legacy `.wmv`/`.mpg` recordings before running long analyses:

```bash
annolid-run check-timing legacy_chamber.wmv --probe-decode --strict --json
```

---

## 5. GUI Access

- **Analysis Studio → Tab 3 (`Kinematics & Freezing`) → `Pixel Freezing / Classic…`**: launches the non-blocking **Classic Pixel Freezing & Training-Free BgSub Tracker** dialog with empty-chamber noise calibration, random-frame detection preview, cancellable background execution, and double-click-to-jump freezing bout inspection.
- **Spatial Calibration Dialog → `Median Background`**: replaces frame 0 with an animal-free median background image extracted from the loaded video so arena floor corners are unobstructed during ruler, circle-rim, or 4-corner homography calibration.
