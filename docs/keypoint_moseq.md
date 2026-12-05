# Keypoint-MoSeq Studio (Unsupervised Behavioral Syllable Discovery)

Annolid integrates the complete **[Keypoint-MoSeq](https://keypoint-moseq.readthedocs.io/en/stable/)** workflow (Weinreb et al., *Nature Methods* 2024) directly into the desktop GUI (**Analysis → Keypoint-MoSeq Studio…** or **Pose Estimation Workbench → Keypoint-MoSeq…**), the headless CLI (`annolid-run keypoint-moseq`), and a reusable Python service API (`annolid.services.keypoint_moseq`).

For a guided, screenshot-by-screenshot walkthrough on a built-in 2-group mouse dataset that takes under 3 minutes with zero external data preparation, start with the **[Keypoint-MoSeq Studio Tutorial (Step-by-Step GUI & CLI)](tutorials/keypoint_moseq_studio_tutorial.md)**.

---

## 1. What Keypoint-MoSeq Does

Markerless pose trackers (Annolid FastPose, DeepLabCut, SLEAP, Lightning Pose, DINOv3, TAPNext, or CoWTracker) produce continuous `(x, y)` or `(x, y, z)` keypoint trajectories, often accompanied by frame-level jitter and occasional tracking glitches. Keypoint-MoSeq solves two coupled problems simultaneously:

1. **Separating real posture dynamics from tracking noise:** A heavy-tailed **Student-*t* Switching Linear Dynamical System (SLDS)** down-weights low-confidence and outlier keypoint glitches while inferring smooth, physically plausible latent pose trajectories.
2. **Discovering discrete behavioral syllables:** A **Sticky Hierarchical Dirichlet Process Hidden Markov Model (Sticky HDP-HMM)** with autoregressive (AR) dynamics parses continuous trajectories into recurring, sub-second stereotyped behavioral modules (**syllables**), whose timescale is calibrated by a single interpretable stickiness hyperparameter **κ**.

```mermaid
flowchart LR
    A["Pose Sources<br/>(LabelMe / NDJSON / DLC / SLEAP / COCO / CSV)"] --> B["Noise Calibration &<br/>MAD Outlier Cleaning"]
    B --> C["Egocentric Alignment<br/>(2D or 3D + Heading)"]
    C --> D["Posture PCA<br/>(90% Variance + Eigenposes)"]
    D --> E["Logarithmic κ Scan<br/>(Target Median Duration)"]
    E --> F["Stage 1: Sticky AR-HMM<br/>(Gap-Segmented EM)"]
    F --> G["Stage 2: Student-t SLDS<br/>(Kalman/RTS Pose Denoising)"]
    G --> H["Syllables, Trajectories,<br/>Dendrogram & ΔP Syntax"]
    G --> I["Checkpoint JSON<br/>(Apply to Held-Out Data)"]
    H --> J["BORIS/Annolid Events,<br/>Grid MP4s & HTML5 Report"]
```

---

## 2. Dual-Engine Architecture & Ecosystem Interoperability

Annolid supports both a zero-extra built-in engine and an optional bridge to the official JAX package:

| Capability | Built-In Native Engine (`--engine native`) | Official `keypoint-moseq` Bridge (`--engine kpms`) |
| --- | --- | --- |
| **Runtime dependencies** | Pure Python + NumPy (works on lean `annolid[gui]` & frozen bundles) | Requires `pip install keypoint-moseq` (JAX + optional GPU/CUDA) |
| **Model stages** | Stage 1 Sticky AR-HMM + Stage 2 Student-*t* SLDS with information-form Kalman/RTS smoothing | Full JAX MCMC/Gibbs sampling via official `kpms.fit_model` (`ar_only=True` → `ar_only=False`) |
| **Gap awareness** | Splits AR lags, Forward-Backward, Viterbi, Kalman/RTS smoothing, transitions, and onset windows across frame gaps (`> 2` frames) | Standard official `kpms.format_data` masking + Annolid post-fit analysis |
| **2D & 3D keypoints** | Native `(T, K, 2)` and `(T, K, 3)` alignment, PCA, SLDS, and `centroid_z` export/import | Standard 2D/3D official `config.yml` support |
| **Checkpointing & Apply** | Portable JSON checkpoint (`checkpoint.json`) + `apply_moseq_model` with strict bodypart checks | Official `checkpoint.h5` reindexed via `kpms.reindex_syllables_in_checkpoint` + reload |
| **Best use case** | Desktop interactive exploration, lean laptops, CI/headless pipelines, small-to-medium cohorts | Large multi-hour cohorts on CUDA GPUs or reproducing existing lab `keypoint-moseq` runs |

### Bidirectional Project Interoperability

- **Import External KPMS (`Import External KPMS…` / `--action import-kpms`):** Open any existing official `keypoint-moseq` model folder, `results.h5`, or `results/*.csv` directly in Annolid for clickable ethogram inspection, video jump/replay, inline NBO syllable naming, dendrogram cutting/merging, cohort statistics, and BORIS/Annolid Events CSV export.
- **Export Official KPMS (`Export Official KPMS…` / `--action export-kpms`):** Convert any Annolid pose collection (LabelMe folders, `*_annotations.ndjson`, SLEAP `.slp`/`.h5`, DeepLabCut CSV/H5, COCO Keypoints, Tracking CSV) into a turnkey official project containing `dlc_keypoints/*.csv`, `config.yml`, `index.csv`, and a runnable `run_official_keypoint_moseq.py` script (complete with 2-stage `ar_only=True` → `ar_only=False` fitting, `start_iter` handoff, checkpoint reindexing, and reload before extraction).

---

## 3. Supported Pose Inputs & Multi-Recording Manifests

Keypoint-MoSeq accepts any pose format supported by Annolid's pose interoperability layer:

- **Annolid LabelMe directories** (per-frame `.json` files + optional `pose_schema.json`)
- **Annolid streaming `*_annotations.ndjson`** (AnnotationStore video sidecars)
- **DeepLabCut / Lightning Pose** (`.csv`, `.h5`)
- **SLEAP** (`.slp`, `.pkg.slp`, `.analysis.h5`)
- **COCO Keypoints JSON**
- **Annolid Tracking CSV** (`*_tracking.csv` with keypoint columns)

Multi-animal recordings are automatically split per tracked animal (`split_instances=True`) into separate recording entries (`<recording>__<instance>`) so each animal's egocentric trajectory is modeled independently.

### Multi-Recording Group Manifest (`index.csv`)

For cohort studies (e.g. `Control` vs. `Treatment` or multiple genotypes), provide an `index.csv` file mapping recordings, experimental groups, pose sources, optional paired videos, and frame rates:

```csv
name,group,source,video_path,fps
control_01,Control,./poses/control_01_dlc.csv,./videos/control_01.mp4,30.0
control_02,Control,./poses/control_02_dlc.csv,./videos/control_02.mp4,30.0
treatment_01,Treatment,./poses/treatment_01_dlc.csv,./videos/treatment_01.mp4,30.0
treatment_02,Treatment,./poses/treatment_02_dlc.csv,./videos/treatment_02.mp4,30.0
```

Relative `source` and `video_path` entries are resolved relative to the directory containing `index.csv`.

---

## 4. Scientific Pipeline & Parameters

### 4.1 Noise Calibration & Outlier Cleaning

Pose estimators emit per-keypoint confidence scores `c ∈ [0, 1]`. Following Keypoint-MoSeq's error prior, Annolid relates confidence to expected pixel localization error on a log-log scale:

```text
log10(error_px) ≈ error_slope * log10(confidence) + error_intercept
```

- Use **Calibrate Noise (GT vs Pred)…** on Tab 1 (or `calibrate_keypoint_moseq_noise(gt_path, pred_path, target_error_px=8.0)`) whenever you have matched ground-truth and predicted pose files. Annolid fits `(error_slope, error_intercept, R²)` and recommends a `conf_threshold` where expected localization error crosses `target_error_px`.
- During alignment, per-frame keypoint weights combine the confidence threshold, inverse-variance weighting derived from `(error_slope, error_intercept)`, and temporal Median Absolute Deviation (**Outlier MAD Factor**, default `6.0`) glitch detection. Outlier frames are linearly interpolated across bounded short gaps (never bridging across large non-contiguous frame gaps) while retaining low observation precision during Student-*t* SLDS smoothing.

### 4.2 Egocentric Alignment (2D & 3D)

For each frame, Annolid computes a confidence-weighted body centroid and heading vector pointing from the mean of `posterior_bodyparts` (e.g., `mid_back`, `left_hip`, `right_hip`, `tail_base`) to the mean of `anterior_bodyparts` (e.g., `nose`, `left_ear`, `right_ear`), then rotates every keypoint into the animal's egocentric frame (`+x` = anterior/forward).

- **3D trajectories (`(T, K, 3)`):** Horizontal `(x, y)` coordinates are rotated by heading around the vertical axis while preserving relative elevation `z - centroid_z`, and `centroid_z` is preserved through `moseq_df.csv`, `results/*.csv`, `results.h5`, and external re-import.
- **Orientation auto-detection:** Click **Auto-Detect Anterior/Posterior** (or call `infer_anterior_posterior_bodyparts`) to infer anchors automatically from standard anatomical names.

### 4.3 Posture PCA & Eigenpose Inspection

Egocentric coordinates across all recordings are centered and decomposed via SVD PCA (`fit_keypoint_pca`). Annolid automatically recommends `latent_dim` as the smallest number of PCs capturing at least **90% cumulative variance** (`variance_threshold=0.90`). Inspecting each PC's **Eigenpose** (`mean ± 2σ`) confirms that leading dimensions capture genuine behavioral axes (body elongation, lateral bending, head pitch/yaw) rather than isolated noisy keypoints.

### 4.4 Kappa (κ) Scan — Syllable Timescale Calibration

In the Sticky HDP-HMM, increasing **κ** raises the self-transition bonus, lengthening syllable bouts and reducing rapid flicker. Run a logarithmic **κ scan** (e.g., `10¹` to `10⁶` across 6–7 steps) against a target median syllable duration (typically **300–500 ms** for adult mice in open-field assays).

### 4.5 Two-Stage Model Fitting & Apply-to-New

1. **Stage 1 — Sticky AR-HMM (`fit_arhmm`):** Fits state-specific autoregressive transitions of order `nlags` (default `3`) and Sticky HDP-HMM transitions via gap-segmented Forward-Backward and MAP EM on the PCA latent trajectories.
2. **Stage 2 — Full Student-*t* SLDS (`fit_full_moseq`):** Iteratively updates per-keypoint Student-*t* scale weights (with degrees of freedom `student_t_nu`, default `5.0`), runs gap-segmented information-form **Kalman/RTS smoothing** to infer denoised latent pose trajectories and denoised egocentric coordinates, and refits the AR-HMM on the denoised trajectories.
3. **Frequency Reindexing (`reindex=True`):** Sorts discovered syllables in descending order of pooled usage frequency (`Syllable 0` = most frequent).
4. **Apply to New Recordings (`apply_keypoint_moseq_to_new`):** Loads a saved `checkpoint.json` (containing PCA basis, AR dynamics, transition matrices, and observation noise scales), enforces strict bodypart validation (automatically reordering columns if bodypart order differs, and raising a clear `ValueError` if required bodyparts are missing), runs denoised inference on held-out recordings, and preserves sibling `syllable_info.json` labels.

### 4.6 Post-Fit Behavioral Analytics

- **Onset-Aligned Trajectories (`compute_syllable_trajectories`):** Aligns all bouts of each syllable to bout onset (`t = 0`), rotating coordinates into the onset heading frame and clamping windows to contiguous frame segments so gaps never corrupt profiles.
- **Similarity Dendrogram (`compute_syllable_dendrogram`):** Pure-NumPy hierarchical clustering (`cosine`, `euclidean`, or `correlation` × `average`, `complete`, `ward`, or `single`) over onset trajectory profiles. Supports cutting at any distance threshold (`cut_clusters`) and collapsing redundant syllables (**Merge Below Cut**).
- **Markov Transition Syntax (`compute_syllable_transitions`):** Computes bigram transition counts, transition probabilities, entropy rate (bits), per-group matrices, and pairwise group differences (`ΔP = Group B - Group A`), strictly skipping transitions across frame gaps (`> 2` frames).
- **Cohort Group Comparisons (`compare_syllable_groups`):** Compares per-recording usage frequency, median bout duration, or mean speed across groups using exact **Mann-Whitney U** / **Welch's *t*-test** (2 groups) or **Kruskal-Wallis** / **One-way ANOVA** (3+ groups), paired with `log₂FC`, Cohen's *d*, and **Benjamini-Hochberg FDR** *q*-values.
- **NBO Naming & Event Promotion:** `auto_suggest_syllable_names` proposes kinematic descriptors linked to **Neuro Behavior Ontology (NBO)** terms; `promote_syllables_to_events_csv` exports bouts as standard `START`/`STOP` rows compatible with Annolid's Timeline, Behavior QC, Time Budget, IRR, and BORIS workflows.

---

## 5. GUI Workbench (5-Tab Keypoint-MoSeq Studio)

Open **Analysis → Keypoint-MoSeq Studio…** (or click **Keypoint-MoSeq…** inside **Pose Estimation Workbench**, `Ctrl+Shift+P`):

1. **Tab 1 — Project & Data:** Add pose files/folders, load `index.csv`, or click **Generate Demo Cohort…**; edit group assignments inline; configure `use_bodyparts`, anterior/posterior anchors, FPS, confidence threshold, MAD outlier factor, and optional **Calibrate Noise (GT vs Pred)…**; click **Load & Align Recordings**.
2. **Tab 2 — PCA & Kappa Scan:** Click **Fit PCA** to explore the clickable **PCA Scree** chart and **PC Eigenpose** skeleton visualizer; run **Kappa Scan** and click any point on the curve to transfer **κ** to Tab 3. Changing Tab 1 alignment settings automatically invalidates stale PCA state and re-aligns before re-running PCA, Kappa Scan, or Fit.
3. **Tab 3 — Model Fit & Apply:** Choose engine (`Native Student-t SLDS` or installed `Official keypoint-moseq`), set `num_states`, `kappa`, `nlags`, `ar_iters`, `full_iters`, and `student_t_nu`, watch live convergence curves with cooperative **Cancel**, and apply any saved `checkpoint.json` to held-out recordings.
4. **Tab 4 — Syllables & Grid:** Inspect the clickable **Syllable Ethogram Ribbon** (click to jump the main Annolid canvas to that frame) and ranked **Usage Frequency** bars; edit syllable names inline or click **Auto-Suggest NBO Names** (auto-persisted to `syllable_info.json`); merge selected syllables; inspect onset-aligned **Egocentric Trajectories** and the animated **3×3 Exemplar Grid Preview** (click any tile or double-click any bout to jump & replay on the main canvas); export **Grid Movies** (`.mp4`) or **Promote to Events CSV…**.
5. **Tab 5 — Dendrogram, Syntax & Stats:** Interactively switch dendrogram metric/linkage, drag/adjust the **Cut** threshold line, click **Merge Below Cut**, toggle transition views (`All Pooled`, `Group: ...`, `Diff: ...`), switch cohort comparison metrics and parametric/nonparametric tests live, export the full HTML5/SVG + CSV bundle, or click **Open HTML Report**.

![Keypoint-MoSeq Studio Tab 4 showing syllable table, clickable ethogram ribbon, ranked usage bars, onset trajectory, and 3x3 exemplar grid preview](imgs/keypoint_moseq/04_tab4_syllables_grid.png)

---

## 6. CLI Reference (`annolid-run keypoint-moseq`)

### Actions

| `--action` | Purpose |
| --- | --- |
| `demo` | Generate a synthetic 2-group mouse cohort, align, fit PCA + 2-stage SLDS, and export a full report bundle |
| `pca` | Load & align pose sources, fit egocentric PCA, save `pca/pca_model.json`, and print recommended `latent_dim` |
| `kappa-scan` | Run logarithmic **κ** scan targeting `--target-duration-ms` and save `kappa_scan.json` |
| `fit` *(default)* | Run full 2-stage AR-HMM + Student-*t* SLDS fit, save checkpoint, CSVs, optional `results.h5`, SVGs, and HTML5 report |
| `apply` | Load `--checkpoint` JSON and infer matching syllables on held-out pose sources |
| `import-kpms` | Import an external official `keypoint-moseq` directory, `results.h5`, or `results/*.csv` and build Annolid reports/events |
| `export-kpms` | Export Annolid pose sources into DLC CSVs + `config.yml` + `run_official_keypoint_moseq.py` |

### Key Flags

| Flag | Default | Description |
| --- | --- | --- |
| `sources` | `()` | Positional pose files or LabelMe directories |
| `--index-csv` | `None` | Multi-recording manifest CSV (`name, group, source, video_path, fps`) |
| `-o`, `--output-dir` | `./kpms_project` | Project/output directory |
| `--checkpoint` | `None` | Path to saved `checkpoint.json` (required for `--action apply`) |
| `--import-path` | `None` | External KPMS model folder, `results.h5`, or `results/*.csv` (for `--action import-kpms`) |
| `--pose-schema` | `None` | Optional `pose_schema.json`/`.yaml` for skeleton edges and bodypart ordering |
| `--model-name` | `model_1` | Subfolder name under `<output-dir>/models/` |
| `--engine` | `native` | `native` (built-in NumPy SLDS) or `kpms` (installed official JAX package) |
| `--fps` | `30.0` | Default recording frame rate (Hz) |
| `--latent-dim` | `None` | PCA latent dimension (`None` auto-selects 90% cumulative variance) |
| `--num-states` | `20` | Maximum Sticky HDP-HMM syllable states |
| `--kappa` | `1e4` | Sticky self-transition bonus **κ** |
| `--nlags` | `3` | Autoregressive lag order |
| `--ar-iters` | `30` | Stage-1 AR-HMM iterations |
| `--full-iters` | `40` | Stage-2 Full Student-*t* SLDS iterations |
| `--target-duration-ms` | `400.0` | Target median syllable duration (ms) for `--action kappa-scan` |
| `--min-frequency` | `0.005` | Minimum pooled usage fraction for reporting/plotting syllables |
| `--grid-movies` | `False` | Render per-syllable multi-instance MP4 grid movies when paired videos exist |
| `--events-csv-out` | `None` | Export discovered syllables as an Annolid/BORIS `START`/`STOP` events CSV |
| `--json` | `False` | Print structured JSON summary to stdout |

### CLI Examples

```bash
# 1. Instant 2-group demo run (zero external files required)
annolid-run keypoint-moseq --action demo -o ./kpms_demo --json

# 2. Fit PCA to inspect recommended latent_dim (90% cumulative variance)
annolid-run keypoint-moseq --action pca --index-csv ./index.csv -o ./kpms_proj --json

# 3. Scan kappa across a log grid to target 400 ms median syllable duration
annolid-run keypoint-moseq --action kappa-scan --index-csv ./index.csv \
  --target-duration-ms 400 -o ./kpms_proj --json

# 4. Fit full 2-stage model, render grid movies, and promote to BORIS/Annolid events CSV
annolid-run keypoint-moseq --action fit --index-csv ./index.csv \
  --kappa 1e5 --num-states 20 --ar-iters 30 --full-iters 40 \
  --grid-movies --events-csv-out ./syllable_events.csv \
  -o ./kpms_proj --json

# 5. Apply a saved checkpoint to held-out sessions
annolid-run keypoint-moseq --action apply \
  --checkpoint ./kpms_proj/models/model_1/checkpoint.json \
  ./held_out_trial_dlc.csv \
  --events-csv-out ./held_out_events.csv \
  -o ./kpms_applied --json

# 6. Import official keypoint-moseq results into Annolid analytics
annolid-run keypoint-moseq --action import-kpms \
  --import-path ./external_kpms/2026_01_01-12_00_00 \
  -o ./imported_report --json

# 7. Export Annolid pose recordings into an official keypoint-moseq project
annolid-run keypoint-moseq --action export-kpms \
  --index-csv ./index.csv -o ./official_kpms_project
```

---

## 7. Python API Quickstart

Use the shared service facade (`annolid.services.keypoint_moseq`) for reproducible research scripts and notebooks:

```python
from pathlib import Path
from annolid.services.keypoint_moseq import (
    apply_keypoint_moseq_to_new,
    calibrate_keypoint_moseq_noise,
    generate_keypoint_moseq_demo_dataset,
    run_keypoint_moseq_analysis,
    run_keypoint_moseq_fit,
    run_keypoint_moseq_kappa_scan,
    run_keypoint_moseq_pca,
    setup_keypoint_moseq_project,
)
from annolid.behavior.keypoint_moseq_analysis import promote_syllables_to_events_csv

work = Path("./kpms_api_demo")

# 1. Generate (or point to your own) multi-recording cohort
demo = generate_keypoint_moseq_demo_dataset(work / "demo_data", num_per_group=3, fps=30.0)
bundle = setup_keypoint_moseq_project(work / "project", demo.specs, default_fps=30.0)

# 2. Optional: calibrate noise prior if you have matched GT & predicted pose files
# cal = calibrate_keypoint_moseq_noise("gt_dlc.csv", "pred_dlc.csv", target_error_px=8.0)
# bundle.config.error_slope = cal.slope
# bundle.config.error_intercept = cal.intercept
# bundle.config.conf_threshold = cal.suggested_conf_threshold

# 3. Fit PCA and run kappa scan
pca = run_keypoint_moseq_pca(bundle, variance_threshold=0.90)
bundle.config.latent_dim = pca.recommended_latent_dim
bundle.config.num_states = 12

kscan = run_keypoint_moseq_kappa_scan(bundle, pca, target_duration_ms=400.0)
bundle.config.kappa = kscan.recommended_kappa

# 4. Fit 2-stage AR-HMM + Student-t SLDS
outcome = run_keypoint_moseq_fit(
    bundle, pca, model_name="cohort_v1", engine="native", fit_full=True, reindex=True
)

# 5. Compute stats, dendrogram, Markov transitions, cohort comparisons & HTML report
analysis = run_keypoint_moseq_analysis(
    outcome.results, output_dir=outcome.model_dir, config=bundle.config
)
promote_syllables_to_events_csv(outcome.results, work / "syllable_events.csv")

# 6. Apply saved checkpoint to held-out sessions
held_out = apply_keypoint_moseq_to_new(
    outcome.checkpoint_path, [demo.specs[0]], work / "applied_held_out"
)
print("HTML report:", outcome.artifacts["html_report"])
print("Transition entropy (bits):", round(analysis.transitions.entropy_bits, 3))
```

---

## 8. Project Layout & Output File Schemas

```text
kpms_project/
  config.yml                         # Keypoint-MoSeq config (bodyparts, anchors, skeleton, hyperparameters)
  index.csv                          # Recording manifest (name, group, fps, source_path, video_path)
  pca/
    pca_model.json                   # Mean pose, SVD components, explained variance ratio
  kappa_scan.json                    # Per-kappa median/mean bout durations, active states, log-likelihood
  models/
    model_1/
      checkpoint.json                # Portable fitted model checkpoint (PCA + AR + Sticky HMM + obs scales)
      config.yml                     # Snapshot of model config
      index.csv                      # Snapshot of cohort manifest
      results/
        <recording_stem>.csv         # Per-frame syllable, centroid_x/y[/z], heading, latent_state_*
      results.h5                     # Optional HDF5 bundle (written when h5py is installed)
      moseq_df.csv                   # Frame-level dataframe (name, group, frame, time_s, syllable, onset, bout_id, kinematics)
      stats_df.csv                   # Pooled (__all__) & per-recording usage, bout counts, duration & speed stats
      syllable_info.json             # Editable human names, descriptions, NBO IDs & merge groups
      group_comparisons.csv          # Per-syllable Control vs. Treatment tests (log2FC, Cohen d, p, BH q)
      similarity_dendrogram.svg      # Standalone vector similarity dendrogram
      transition_graph.svg           # Standalone vector circular Markov transition graph
      keypoint_moseq_report.html     # Self-contained HTML5/SVG analysis report
      grid_movies/                   # Optional per-syllable multi-instance MP4 grid videos
        syllable_00.mp4
```

Recording names containing path separators or `..` are automatically sanitized into collision-free single-segment stems when writing `results/*.csv` and `results.h5` group keys while preserving the original recording name in metadata.

---

## 9. Best Practices & Troubleshooting

- **Choosing `kappa`:** Always start with a **Kappa Scan** before committing to a long fit. If syllables look fragmented (median `< 150 ms`), raise `kappa` by `10×`–`100×`; if distinct behaviors merge into long multi-second states, lower `kappa` by `10×`.
- **Choosing `use_bodyparts`:** Exclude chronically occluded or noisy distal points (such as tail tips in cluttered bedding) from `use_bodyparts` on Tab 1. Removing a noisy keypoint improves both PCA variance concentration and syllable repeatability.
- **Missing frames & sparse tracking:** Both the native SLDS engine and post-fit analytics treat frame gaps `> 2` frames as segment boundaries, preventing spurious AR predictions, Kalman bleed, or phantom transitions across recording interruptions.
- **Bodypart mismatch during `Apply Model`:** Held-out recordings may list keypoints in a different column order (Annolid automatically reorders them to match the checkpoint), but must contain all bodyparts in the model's `use_bodyparts`. Missing required keypoints raise an actionable `ValueError` listing the absent bodypart names.
- **Scaling up to GPU / official `keypoint-moseq`:** For multi-hour cohorts with >100k frames where JAX GPU acceleration is preferred, either install `keypoint-moseq` (`pip install keypoint-moseq`) and pick **Official keypoint-moseq (JAX)** on Tab 3, or click **Export Official KPMS…** to run `run_official_keypoint_moseq.py` on a GPU workstation/Colab and re-import the results folder back into Annolid.

---

## 10. Related Guides & Tutorials

- [Keypoint-MoSeq Studio Tutorial (Step-by-Step GUI & CLI Walkthrough)](tutorials/keypoint_moseq_studio_tutorial.md)
- [Pose Estimation Workflow (SLEAP & DeepLabCut Parity)](pose_estimation_workflow.md)
- [FastPose Studio Tutorial (Train, Infer, Process & Reports)](tutorials/fastpose_studio_tutorial.md)
- [DeepLabCut, SLEAP & Pose Interoperability](pose_interoperability.md)
- [BORIS Ethogram, Sequence Analysis & Reporting](tutorials/boris_ethogram_analysis_reporting.md)
