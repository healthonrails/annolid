# Keypoint-MoSeq Unsupervised Behavioral Syllable Discovery

Annolid integrates the complete **[Keypoint-MoSeq](https://keypoint-moseq.readthedocs.io/en/stable/)** pipeline (Weinreb et al., *Nature Methods* 2024) into a 5-tab desktop workbench (**Analysis → Keypoint-MoSeq Studio…**), a headless CLI (`annolid-run keypoint-moseq`), and a pure-NumPy Python API that runs out-of-the-box without requiring JAX, SciPy, scikit-learn, or Matplotlib.

Keypoint-MoSeq separates high-frequency markerless pose jitter from genuine posture dynamics using a **Student-*t* Switching Linear Dynamical System (SLDS)** and segments continuous keypoint trajectories into recurring sub-second behavioral modules (**syllables**).

:::::{container} ann-pair

:::{figure} ../images/keypoint_moseq/02_tab2_pca_kappa_scan.png
:alt: Keypoint-MoSeq Studio Tab 2 showing PCA Scree plot, PC1 eigenpose skeleton mode, and logarithmic Kappa scan curve
**Step 2 — PCA & Kappa Scan:** Auto-selects 90% variance `latent_dim`, visualizes skeleton eigenposes, and calibrates sticky κ to your target median syllable duration.
:::

:::{figure} ../images/keypoint_moseq/04_tab4_syllables_grid.png
:alt: Keypoint-MoSeq Studio Tab 4 showing ranked syllable table with NBO names, clickable ethogram ribbon, onset trajectory, and 3x3 exemplar video grid
**Step 4 — Syllables & Grid:** Clickable ethogram ribbon, NBO ontology labels, onset-aligned trajectories, and a live 3×3 exemplar grid linked to Annolid's main canvas.
:::

:::::

## 1. Quickstart in the Desktop GUI

1. Open **Analysis → Keypoint-MoSeq Studio (Syllable Discovery)…** (or click **Keypoint-MoSeq…** inside **Pose Estimation Workbench**, `Ctrl+Shift+P`).
2. On **Tab 1 (Project & Data)**, add your pose files (LabelMe folder, `*_annotations.ndjson`, DeepLabCut CSV/H5, SLEAP `.slp`/`.h5`, COCO Keypoints, or Tracking CSV), load an `index.csv` group manifest, or click **Generate Demo Cohort…** for an instant 2-group (`Control` vs. `Treatment`) walkthrough.
3. Optional: click **Calibrate Noise (GT vs Pred)…** to estimate confidence-to-error priors (`error_slope`, `error_intercept`, `conf_threshold`) from matched ground-truth and predicted poses, then click **Load & Align Recordings**.
4. On **Tab 2 (PCA & Kappa Scan)**, click **Fit PCA** to inspect the scree plot and skeleton eigenposes, then run **Kappa Scan** to calibrate syllable timescale (e.g., `400 ms` target median duration).
5. On **Tab 3 (Model Fit & Apply)**, run **Stage 1 (Sticky AR-HMM)** + **Stage 2 (Full Student-*t* SLDS)** with live convergence monitoring, or apply a saved `checkpoint.json` to held-out recordings.
6. On **Tab 4 (Syllables & Grid)**, rename syllables inline or click **Auto-Suggest NBO Names** (auto-persisted to `syllable_info.json`), double-click any bout or 3×3 grid tile to replay on the main canvas, export `.mp4` grid movies, or **Promote to Events CSV…** for Annolid Timeline & BORIS analysis.
7. On **Tab 5 (Dendrogram, Syntax & Stats)**, adjust the dendrogram **Cut** line and click **Merge Below Cut** to collapse redundant states, inspect group transition differences (`ΔP = Treatment − Control`), review BH-FDR cohort statistics, and click **Open HTML Report**.

```{figure} ../images/keypoint_moseq/05_tab5_dendrogram_transitions_stats.png
---
name: kpms-tab5-analysis
alt: Keypoint-MoSeq Studio Tab 5 showing cosine similarity dendrogram with cut threshold line, circular Treatment minus Control transition graph, and Control vs. Treatment cohort statistics table
width: 100%
---
Tab 5 combines interactive dendrogram cutting/merging, circular Markov transition differences (`ΔP`), cohort hypothesis testing with Benjamini-Hochberg FDR adjustment, and one-click HTML5/SVG reporting.
```

## 2. Headless CLI Workflow (`annolid-run keypoint-moseq`)

```bash
# 1. Instant 2-group synthetic demo run
annolid-run keypoint-moseq --action demo -o ./kpms_demo --json

# 2. Fit PCA -> scan kappa -> train full 2-stage model & export BORIS/Annolid events
annolid-run keypoint-moseq --action pca --index-csv ./index.csv -o ./kpms_proj --json
annolid-run keypoint-moseq --action kappa-scan --index-csv ./index.csv \
  --target-duration-ms 400 -o ./kpms_proj --json
annolid-run keypoint-moseq --action fit --index-csv ./index.csv \
  --kappa 1e5 --num-states 20 --ar-iters 30 --full-iters 40 \
  --grid-movies --events-csv-out ./syllable_events.csv \
  -o ./kpms_proj --json

# 3. Apply a saved checkpoint to held-out recordings
annolid-run keypoint-moseq --action apply \
  --checkpoint ./kpms_proj/models/model_1/checkpoint.json \
  ./held_out_dlc.csv -o ./kpms_applied --json
```

## 3. Official `keypoint-moseq` (JAX) Bidirectional Interoperability

- **Install & run directly (`--engine kpms`):** If `keypoint-moseq` is installed (`pip install keypoint-moseq`), select **Official keypoint-moseq (JAX)** on Tab 3 or pass `--engine kpms` on the CLI.
- **Export for GPU clusters / Colab:** Click **Export Official KPMS…** (or `--action export-kpms`) to write DLC CSVs, `config.yml`, `index.csv`, and a ready-to-run `run_official_keypoint_moseq.py` script.
- **Import existing runs into Annolid:** Click **Import External KPMS…** (or `--action import-kpms`) to inspect any official `results.h5` or `results/*.csv` run inside Annolid Studio.

## 4. Interactive Notebook & Full Guides

- Run the offline interactive notebook right in this book: [Keypoint-MoSeq Interactive Notebook](Keypoint_MoSeq_tutorial.ipynb).
- Need pose tracking or DLC/SLEAP conversion first? See [Pose Estimation & DeepLabCut / SLEAP Interoperability](Pose_estimation_and_interop.md).
- For complete parameter tables, 3D keypoint schemas, and screenshot walkthroughs, visit the [Keypoint-MoSeq Reference Guide](https://annolid.com/portal/keypoint_moseq/) and [Keypoint-MoSeq Studio Tutorial](https://annolid.com/portal/tutorials/keypoint_moseq_studio_tutorial/) on the Docs Portal.
