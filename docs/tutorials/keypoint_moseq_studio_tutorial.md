# Keypoint-MoSeq Studio Tutorial: Unsupervised Behavioral Syllable Discovery (GUI & CLI)

This step-by-step tutorial walks you through the entire **Keypoint-MoSeq** workflow inside Annolid's desktop GUI—from generating a 2-group mouse pose cohort (`Control` vs. `Treatment`), to running egocentric alignment, posture PCA & eigenpose visualization, logarithmic **κ** timescale calibration, 2-stage Sticky AR-HMM + Student-*t* SLDS fitting, interactive syllable naming with Neuro Behavior Ontology (NBO) labels, 3×3 exemplar grid previewing, dendrogram cluster merging, Markov transition syntax (`ΔP`) analysis, cohort hypothesis testing, and standalone HTML5 report export.

No external pose files or GPU are required: you can complete every step in **2–3 minutes** on a standard laptop CPU using Keypoint-MoSeq Studio's built-in **Generate Demo Cohort…** generator.

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>6 recordings · 1,440 frames</strong>
    <span>Control vs. Treatment 8-keypoint mouse cohort</span>
  </div>
  <div class="ann-stat">
    <strong>4 PCs · 92.3% var</strong>
    <span>Auto-selected egocentric posture latent space</span>
  </div>
  <div class="ann-stat">
    <strong>2-Stage Student-t SLDS</strong>
    <span>LL/frame −6.06 → +5.29 with Kalman/RTS denoising</span>
  </div>
  <div class="ann-stat">
    <strong>10 Syllables · 1.97 bits</strong>
    <span>NBO labels, ΔP syntax graph & HTML5/CSV bundle</span>
  </div>
</div>

---

## Prerequisites & How to Open Keypoint-MoSeq Studio

1. Launch Annolid (`annolid`). Keypoint-MoSeq's native Student-*t* SLDS engine uses pure NumPy and works out-of-the-box on a lean `annolid[gui]` installation (no JAX, SciPy, scikit-learn, or Matplotlib required).
2. Open **Keypoint-MoSeq Studio** from either entry point:
   - **Analysis → Keypoint-MoSeq Studio (Syllable Discovery)…**
   - Inside **Pose Estimation Workbench** (`Ctrl+Shift+P`), click the **Keypoint-MoSeq…** button in the top bar.

!!! tip "Backend Detection Badge"
    The top bar automatically reports your detected runtime capabilities—for example `Engine: Native Student-t SLDS (NumPy) | HDF5 (.h5) ready` (and `Official keypoint-moseq (JAX) detected` if `keypoint-moseq` is installed in the same environment).

---

## Step 1: Generate a 2-Group Demo Cohort & Run Egocentric Alignment

If you already have labeled or tracked pose data (Annolid LabelMe folders, `*_annotations.ndjson`, DeepLabCut `.csv`/`.h5`, SLEAP `.slp`/`.h5`, COCO Keypoints JSON, or Tracking CSVs), use **Add Pose File(s)…**, **Add LabelMe Folder…**, **Use Open Session**, or **Load index.csv…** on Tab 1.

To follow this walkthrough with the built-in synthetic cohort:

1. Stay on **Tab 1: 1. Project & Data**.
2. Set **Project Folder** to any working directory (for example `./kpms_demo_project/kpms_run`).
3. Click **Generate Demo Cohort…** in the top header bar.

Annolid generates 6 realistic 8-keypoint mouse recordings (`control_01..03` and `treatment_01..03`, 240 frames each at 30 FPS) containing distinct locomotor, turning, pausing, and sniffing dynamics plus ~4% severe single-frame tracking glitches, paired `.mp4` videos, `pose_schema.json`, and `index.csv`—and immediately loads and egocentrically aligns all 6 recordings:

- **Anterior Bodyparts** auto-detected: `nose, left_ear, right_ear`
- **Posterior Bodyparts** auto-detected: `mid_back, left_hip, right_hip`
- **Active Bodyparts (`use_bodyparts`)**: all 8 landmarks checked (`nose`, `left_ear`, `right_ear`, `neck`, `mid_back`, `left_hip`, `right_hip`, `tail_base`). Uncheck any chronically occluded landmark on real lab videos and click **Load & Align Recordings** to update alignment.
- **Outlier MAD Factor (`6.00`) & Conf Threshold (`0.50`)**: automatically flag and smoothly down-weight single-frame tracking spikes before PCA and modeling.

![Keypoint-MoSeq Studio Tab 1 showing the 6 generated Control vs. Treatment recordings, anterior and posterior orientation anchors, active bodyparts checkboxes, noise calibration button, and 1,440-frame aligned summary](../imgs/keypoint_moseq/01_tab1_project_setup.png)
*Figure 1: Tab 1 (**Project & Data**) after generating and aligning the 6-recording Control vs. Treatment demo cohort (`1,440` total frames, `8` bodyparts).*

!!! note "Optional Noise Prior Calibration"
    When working on your own pose estimator predictions, click **Calibrate Noise (GT vs Pred)…** on Tab 1 and select a ground-truth pose file and a matched prediction file. Annolid fits the confidence-to-error regression (`error_slope`, `error_intercept`, `R²`) and automatically updates `Conf Threshold` and the Student-*t* inverse-variance observation weights.

---

## Step 2: Fit Egocentric Posture PCA & Run a Kappa (κ) Scan

Switch to **Tab 2: 2. PCA & Kappa Scan**:

### Step 2A — Inspect Scree Variance & Skeleton Eigenposes

1. Click **Fit PCA**.
2. Review the left **PCA Scree** chart: on the demo cohort, **4 PCs** explain **92.3%** of total posture variance (crossing the dashed `90% variance` line), so Annolid automatically sets **Latent Dim** to `4`. You can click any bar in the scree plot to override `Latent Dim`.
3. Use the **Inspect Eigenpose** dropdown (`PC 1`, `PC 2`, `PC 3`, …) to visualize how each principal component deforms the skeleton (`Gray: Mean`, `Cyan: +2σ`, `Amber: −2σ`). On this cohort, `PC 1` (`50.8%` variance) captures whole-body extension vs. curling.

### Step 2B — Calibrate Syllable Duration with Kappa Scan

1. In **Step 2B: Kappa (κ) Scan**, keep `log10(κ)` from `1.00` to `6.00` (`6` steps) and **Target Median (ms)** at `400.00`.
2. Click **Run Kappa Scan**.
3. As **κ** increases from `10¹` to `10⁶`, median bout duration rises smoothly (`67 ms → 200 ms`; mean duration `214 ms → 410 ms`), and Annolid highlights the recommended point (`κ = 1e6`) in green and automatically populates **Sticky κ** on Tab 3. Click any point on the blue curve at any time to apply a different **κ**.

![Keypoint-MoSeq Studio Tab 2 showing the PCA Scree plot with 90% variance guide, PC1 skeleton eigenpose overlay, and logarithmic Kappa scan curve targeting 400 ms](../imgs/keypoint_moseq/02_tab2_pca_kappa_scan.png)
*Figure 2: Tab 2 (**PCA & Kappa Scan**) displaying the 90% cumulative variance cutoff (`latent_dim = 4`), PC1 eigenpose deformation (`50.8%` variance), and the logarithmic κ scan curve.*

---

## Step 3: Fit the 2-Stage AR-HMM + Student-*t* SLDS Model

Switch to **Tab 3: 3. Model Fit & Apply**:

1. Keep **Engine** set to `Native Student-t SLDS (Pure NumPy)` (or choose `Official keypoint-moseq (JAX)` if installed).
2. Set **Model Name** to `demo_cohort_model`, **Max States (K)** to `12` (or keep default `20` for real open-field datasets), **AR-HMM Iters** to `20`, **Full SLDS Iters** to `20`, **AR Lags** to `3`, and **Student-t ν** to `5.00`.
3. Keep both **Run Stage-2 Full Student-t SLDS denoising** and **Reindex syllables by usage** checked.
4. Click **Fit Keypoint-MoSeq Model** and watch the live convergence curve:
   - **Iterations 1–20 (Stage 1 AR-HMM):** Log-likelihood per frame rises rapidly from `−6.06` and plateaus as discrete autoregressive syllables stabilize on raw PCA trajectories.
   - **Iterations 21–40 (Stage 2 Full Student-*t* SLDS):** Once Kalman/RTS pose denoising and heavy-tailed outlier down-weighting engage at iteration `21`, log-likelihood climbs sharply to `+5.29` as tracking jitter is separated from genuine kinematics.
   - Click **Cancel** at any time to stop cooperatively between iterations without corrupting saved state.

![Keypoint-MoSeq Studio Tab 3 showing hyperparameters, the two-stage AR-HMM to Student-t SLDS convergence curve climbing from -6.06 to +5.29, and the Apply Saved Model Checkpoint panel](../imgs/keypoint_moseq/03_tab3_model_fit_apply.png)
*Figure 3: Tab 3 (**Model Fit & Apply**) showing the clear Stage-1 (AR-HMM, iterations 1–20) → Stage-2 (Student-t SLDS, iterations 21–40) convergence curve and the auto-filled `checkpoint.json` ready for held-out recordings.*

When fitting completes, Annolid writes `checkpoint.json`, `results/*.csv`, optional `results.h5`, `moseq_df.csv`, `stats_df.csv`, `syllable_info.json`, `similarity_dendrogram.svg`, `transition_graph.svg`, and `keypoint_moseq_report.html`, auto-fills **Checkpoint JSON**, and switches automatically to Tab 4.

---

## Step 4: Inspect Syllables, Name with NBO Ontology, Preview 3×3 Grid & Promote Events

On **Tab 4: 4. Syllables & Grid**, every panel is linked for rapid ethological validation:

1. **Ranked Syllable Table (top-left):** Syllables are indexed in descending usage order (`0 = 27.0%`, `1 = 23.5%`, `2 = 17.8%`, `3 = 17.7%`, …) and pre-labeled with kinematic + **Neuro Behavior Ontology (NBO)** suggestions (such as `NBO:0000342` sniffing/investigation and `NBO:0000006` locomotion).
   - Double-click any cell in **Name (Editable)** to assign your lab's preferred behavioral label (e.g., `pause_groom`, `left_turn`, `dart_run`). Changes **auto-save** immediately to `syllable_info.json` inside the model directory.
   - Select 2+ rows and click **Merge Selected** if two states represent the same behavior.
2. **Clickable Ethogram Ribbon & Usage Bars (top-right):** Switch recordings using the **Recording** dropdown. Click any segment of the ethogram ribbon to jump Annolid's main video canvas directly to that frame, or click any ranked usage bar to focus that syllable.
3. **Onset-Aligned Egocentric Trajectory (bottom-center):** Shows the median multi-frame pose evolution aligned to bout onset (`Blue: −5f → Teal: onset → Red: +15f`), making forward runs, left/right turns, and stationary postures visually unmistakable.
4. **Live 3×3 Exemplar Grid Preview & Bouts Table (bottom-right / bottom-left):**
   - Click **Play / Pause Grid** to animate up to 9 real video crops (or crisp denoised egocentric skeletons when no video is paired) centered on the animal with a green onset dot.
   - Click any grid tile—or double-click any row in the **Bouts** table—to jump & replay that exact bout on Annolid's main canvas.
   - Click **Export Grid Movies…** to write standalone multi-instance `.mp4` grid videos (`syllable_00.mp4`, …) for lab meetings or figures.
5. **Promote to Annolid/BORIS Events CSV:** Click **Promote to Events CSV…** to save every discovered syllable bout as standard `START`/`STOP` behavior events (`time, subject, behavior, status, comment`), ready to open in Annolid's **Timeline**, **Time Budget**, **Behavior QC**, **IRR**, or **BORIS**.

![Keypoint-MoSeq Studio Tab 4 showing the NBO-annotated syllable table, bout list, clickable ethogram ribbon, ranked usage frequency bars, onset-aligned egocentric skeleton trajectory, and 3x3 exemplar video grid](../imgs/keypoint_moseq/04_tab4_syllables_grid.png)
*Figure 4: Tab 4 (**Syllables & Grid**) inspecting `Syllable 0` (`sniff_investigate_0`, `27.01%` usage, `24` bouts, median `467 ms`) with its onset-aligned skeleton trajectory and 3×3 video crop grid.*

---

## Step 5: Dendrogram Cluster Merging, Markov Syntax (`ΔP`), Cohort Stats & HTML5 Report

Switch to **Tab 5: 5. Dendrogram, Syntax & Stats**:

1. **Hierarchical Similarity Dendrogram (top-left):**
   - Switch **Dendrogram** distance (`cosine`, `euclidean`, `correlation`) and linkage (`average`, `complete`, `ward`, `single`) live.
   - Adjust the **Cut** spinbox (e.g., `0.11`) to display the dashed amber cut line across the tree, previewing which acoustically/kinematically redundant syllables cluster below that distance.
   - Click **Merge Below Cut** to collapse all clusters beneath the threshold into their canonical lowest syllable IDs in one click (automatically updating `syllable_info.json`, the transition graph, and group stats).
2. **Circular Markov Transition Graph (top-right):**
   - Switch **Transition View** between `All Pooled`, individual groups (`Group: Control`, `Group: Treatment`), and **Group Difference (`Diff: Treatment - Control`)** where blue arrows indicate transitions enriched in Treatment (`ΔP > 0`) and red arrows indicate transitions enriched in Control (`ΔP < 0`).
   - Adjust **Min P** (`0.08`) to filter low-probability edges and click any node to inspect that syllable on Tab 4.
3. **Cohort Group Comparisons Table (bottom):**
   - Compares per-recording **Usage Frequency**, **Median Duration (s)**, or **Mean Speed** across groups with **Nonparametric** (Mann-Whitney U / Kruskal-Wallis) or parametric (Welch's *t*-test / One-way ANOVA) tests, reporting `log2FC`, Cohen's *d*, raw *p*-values, and **Benjamini-Hochberg FDR `BH q-value`**.
4. **Export & Open Standalone Report:**
   - Click **Open HTML Report** to open the auto-generated `keypoint_moseq_report.html` immediately in your browser, or click **Export HTML5/CSV Bundle…** to write a fresh archive (including any syllable renames or merges you performed) to any folder.

![Keypoint-MoSeq Studio Tab 5 showing the cosine similarity dendrogram with an active 0.11 cut line, the circular Treatment minus Control transition difference graph, and the Control vs. Treatment Mann-Whitney U cohort statistics table](../imgs/keypoint_moseq/05_tab5_dendrogram_transitions_stats.png)
*Figure 5: Tab 5 (**Dendrogram, Syntax & Stats**) displaying the cosine/average similarity dendrogram with cut threshold `0.11`, the `Treatment − Control` transition difference graph (`1.97 bits` entropy), and per-syllable cohort comparisons.*

---

## Step 6: Apply to Held-Out Recordings & Exchange with Official `keypoint-moseq`

### Apply a Trained Model to New Sessions Without Refitting

1. Return to **Tab 3 → Apply Saved Model Checkpoint to New Recordings**.
2. Verify **Checkpoint JSON** points to your saved `checkpoint.json` (the sibling `syllable_info.json` names are carried over automatically).
3. Browse to any new pose recording in **New Pose Source** (e.g., `./held_out_sessions/treatment_04_dlc.csv`) and click **Apply Model**.
4. Annolid aligns the new session (validating required bodyparts and handling reordered columns cleanly), infers matching syllable IDs, and loads the applied results straight into Tabs 4 & 5.

### Exchange Projects with Official `keypoint-moseq` (JAX)

- **Export to Official KPMS:** Click **Export Official KPMS…** in the top bar to generate `dlc_keypoints/*.csv`, `config.yml`, `index.csv`, and `run_official_keypoint_moseq.py` for GPU training on a cluster or Colab.
- **Import from Official KPMS:** Click **Import External KPMS…** and choose any official model directory (containing `results.h5` or `results/*.csv`) to inspect syllables, videos, dendrograms, transitions, and cohort stats in Annolid Studio.

---

## Step 7: Reproducing the Entire Workflow from the CLI (Headless / Batch)

Every step above can be automated for batch lab pipelines with `annolid-run keypoint-moseq`:

```bash
# 1. Run the exact 2-group demo cohort end-to-end
annolid-run keypoint-moseq --action demo \
  -o ./kpms_cli_demo \
  --num-states 12 --ar-iters 20 --full-iters 20 \
  --json

# 2. On your own cohort manifest (index.csv): PCA -> Kappa Scan -> Fit + Grid Movies + Events CSV
annolid-run keypoint-moseq --action pca --index-csv ./index.csv -o ./my_study --json

annolid-run keypoint-moseq --action kappa-scan --index-csv ./index.csv \
  --target-duration-ms 400 -o ./my_study --json

annolid-run keypoint-moseq --action fit --index-csv ./index.csv \
  --kappa 1e5 --num-states 20 --ar-iters 30 --full-iters 40 \
  --grid-movies --events-csv-out ./my_study/syllable_events.csv \
  -o ./my_study --json

# 3. Apply the trained checkpoint to new held-out recordings
annolid-run keypoint-moseq --action apply \
  --checkpoint ./my_study/models/model_1/checkpoint.json \
  ./held_out/mouse_10_dlc.csv \
  --events-csv-out ./held_out/mouse_10_events.csv \
  -o ./my_study/applied_mouse_10 --json
```

---

## Next Steps

- Read the full **[Keypoint-MoSeq Technical Reference & Python API](../keypoint_moseq.md)** for mathematical details, 3D keypoint handling, output file schemas, and noise calibration APIs.
- Need tracked keypoints first? Follow the **[FastPose Studio Tutorial](fastpose_studio_tutorial.md)** or **[Pose Estimation Workflow](../pose_estimation_workflow.md)** to train a pose model or import existing DeepLabCut/SLEAP tracks.
- Want to analyze your promoted `syllable_events.csv` with time budgets, latencies, transition permutations, or inter-rater reliability? See **[BORIS Ethogram Coding, Sequence Analysis & Reporting](boris_ethogram_analysis_reporting.md)**.
