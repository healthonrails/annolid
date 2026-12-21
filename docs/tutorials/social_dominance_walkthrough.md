# Tutorial: Multi-Paradigm Social Dominance, Confound Audits & Whole-Brain MuJoCo Competition

This step-by-step walkthrough demonstrates Annolid's end-to-end social dominance and spatial assay pipeline — combining **Spatial Calibration (circle rim fit & homography)**, **Zone Analysis Studio (4-paw pose entry & contested-zone displacements)**, **MuJoCo `fpct_competition` & `tube_test` digital twins (including Allen whole-brain perturbation)**, **Analysis & Reporting Studio (Tab 6 Post-Hoc & Tab 7 Social Hierarchy)**, and **`annolid-run` CLI** automation.

---

## Step 1: Calibrate Arena Scale & Load Dominance Zone Presets

1. Open your session video in Annolid and launch **Zone Studio** (**Video Tools → Zones…**) or **Zone Analysis Studio** (**Analysis → Zone Analysis Studio…**).
2. Click **Calibrate Scale…** to open the interactive Spatial Calibration dialog:
   - **2-Point Ruler**: Click two ends of a known arena edge (e.g. a 40 cm corridor wall).
   - **Circular Arena (3+ Rim Points)**: Ideal for Barnes Maze, Water Maze, or circular Open Field — click 3 to 8 points around the rim and enter the physical diameter (e.g. `90.0 cm`) to fit a Kåsa circle and calibrate `px/cm`.
   - **4-Corner Perspective Homography**: Click `TL → TR → BR → BL` floor corners to correct angled overhead cameras.
3. In **Zone Studio**, pick an editable preset (`Food Pellet Competition (FPCT)`, `Tube Test Corridor`, `Warm Spot Test (WST)`, `Barnes Maze`, or `Conditioned Place Preference (CPP)`) and click **Generate Preset**, then adjust polygons/circles on the frame and save (`*_zones.json`).

---

## Step 2: Run Physically Simulated Dominance Assays in MuJoCo & 3D Viewer

You can benchmark pose dominance pipelines or run *in silico* neural circuit ablations with Annolid's two physically simulated dominance arenas (`fpct_competition` and `tube_test`):

```python
from pathlib import Path
from annolid.simulation.mouse_mujoco_tasks import (
    MouseBehaviorTaskConfig,
    export_ethogram_boris_csv,
    export_task_annolid_ndjson,
    run_mouse_behavior_task,
)

out_dir = Path("./dominance_sim_demo")
out_dir.mkdir(parents=True, exist_ok=True)

# 1. Food Pellet Competition Test (1-DOF sliding transparent block + central trough)
fpct_res = run_mouse_behavior_task(
    MouseBehaviorTaskConfig(
        task="fpct_competition",
        strain="agouti",
        partner_strain="c57bl6",
        duration_sec=4.0,
        control_dt=0.02,
        seed=7,
        controller_mode="heuristic",  # or "whole_brain_rate_ei" / "whole_brain_lsnr_silenced"
    )
)
print("FPCT winner:", fpct_res.metrics["winner"])
print("Block shift (cm):", fpct_res.metrics["block_displacement_x_m"] * 100.0)
print("Pellet harvested:", fpct_res.metrics["pellet_harvested"])

export_task_annolid_ndjson(fpct_res, out_dir / "fpct_rollout.ndjson")
export_ethogram_boris_csv(fpct_res, out_dir / "fpct_ethogram.csv")

# 2. Dominance Tube Test (narrow head-to-head corridor)
tube_res = run_mouse_behavior_task(
    MouseBehaviorTaskConfig(
        task="tube_test",
        strain="agouti",
        partner_strain="c57bl6",
        duration_sec=4.0,
        control_dt=0.02,
        seed=7,
        controller_mode="whole_brain_rate_ei",
    )
)
print("Tube Test winner:", tube_res.metrics["winner"], "Dale violations:", tube_res.metrics["dale_violations"])
export_task_annolid_ndjson(tube_res, out_dir / "tube_rollout.ndjson")
```

Open **Simulation Studio** (**View → 3D & Reconstruction → Simulation → Simulation Studio…**), select **`Food Pellet Competition Test (FPCT)`** or **`Dominance Tube Test`**, pick focal and partner strains, and click **Open Live 3D Twin in Viewer**. Annolid's Three.js viewer renders the translucent acrylic corridor, receding food pellet, and animated 1-DOF sliding transparent barrier block synchronized frame-by-frame to `movable_block_x_m`.

![MuJoCo FPCT and 5.0 cm Tube Test side and overhead renders with synchronized block and midpoint displacement telemetry](../imgs/showcase/dominance_mujoco_fpct_tube.jpg)

---

## Step 3: Extract Directed Interactions (Pose, Object Kinematics, or Contested Zones)

Depending on your paradigm, extract directed `winner → loser` events via any of three routes:

1. **Contested-Zone Displacements (Warm Spot Test / FPCT Trough — GUI)**:
   - Open **Zone Analysis Studio**, select your video/tracking CSV and `*_zones.json`, optionally set **Pose entry rule** to **`All 4 Paws Inside (Pose / FPCT / EPM)`**, and click **Contested Zones → Social Hierarchy…**.
   - Annolid computes solo vs. contested occupancy, exports `*_contested_displacements.csv`, and hands it directly to **Analysis & Reporting Studio → Tab 7 (Social Hierarchy)**.
2. **Heading-Aware Pose Dominance (Tube Test / Corridor — Python)**:
   - Use `extract_directed_social_interactions_from_pose` with the `Mouse Side-View / Corridor (11 keypoints)` schema to separate active forward `push`, backward `retreat`, and `barrier_sniff`.
3. **Movable-Object Push / Recoil Kinematics (FPCT Block — Python)**:
   - Use `analyze_animal_object_interactions(..., contact_threshold_cm=5.0, smooth_object_window=5)` in `annolid.postprocessing.pose_kinematics` to track the opaque top-rail carriage of the transparent block, suppress single-frame reflection glints, and quantify each animal's active pushing bouts vs. passive recoil and barrier-hole sniffing.

---

## Step 4: Evaluate Hierarchy Stability & Competition Confounds (GUI & CLI)

Prepare a multi-assay rank CSV (e.g. `multi_assay_ranks.csv` across `FPCT`, `TubeTest`, and `WST`) and an optional confound audit JSON (`confounds.json`):

```json
{
  "left_entry_wins": 11,
  "total_side_trials": 20,
  "winner_training_latencies_s": [5.2, 4.8, 5.5, 5.1],
  "loser_training_latencies_s": [5.4, 4.9, 5.3, 5.2],
  "solo_training_latencies_s": [5.1, 5.0, 4.9, 5.3],
  "competition_latencies_s": [6.8, 6.2, 5.9, 7.1],
  "subject_weights_g": {"M1": 28.4, "M2": 27.9, "M3": 29.1}
}
```

### In the GUI

1. Open **`Analysis → Analysis & Reporting Studio…`** (`Ctrl+Shift+R`) and select **`7. Social Hierarchy`**.
2. Choose your directed interactions CSV (or check **`From Tracking CSV`**), add **`Multi-Assay Ranks`** (`multi_assay_ranks.csv`), and add **`Confound Audit`** (`confounds.json`).
3. Click **`Run Social Hierarchy`** to inspect:
   - KPI cards: `Landau h'`, `Steepness`, `Transitivity (t_tri)`, `Elo Stability`, `Kendall's W`, and `Rank Flips`.
   - Tables: Individual Dominance Rankings, Cross-Assay Pairwise Stability, and Confound Audit Checks (side bias, pre-test training equivalence, opponent-presence $\Delta L$, weight–rank $\rho$, and stranger chance streaks).
4. Click **`Export Bundle…`** to atomically write JSON, CSV, Elo SVG, Dominance Network SVG, Rank Stability Heatmap SVG, and `social_hierarchy_confounds.json`.

### Via CLI

```bash
annolid-run social-hierarchy directed_interactions.csv \
    --stability-csv multi_assay_ranks.csv \
    --output-dir ./dominance_bundle \
    --json
```

![Empirical validation of Annolid social hierarchy stability, male vs female confound audit, and real FPCT video top-rail block tracking on eLife 103748 data](../imgs/showcase/dominance_hierarchy_elife_validation.png)

---

## Step 5: Unified HTML5/Excel Reports, Post-Hoc Comparisons & Whole-Brain Perturbations

- **Multi-Group Post-Hoc & Excel Workbooks**: For 3+ experimental cohorts (e.g. `Control`, `SocialDefeat`, `mPFC_Silenced`), open **Analysis & Reporting Studio → Tab 6 (`6. Cohort & Transitions`)**, set **Post-Hoc** to **`Auto (Tukey + Dunn)`**, and export Excel (`.xlsx`) to write **`Group Summary`**, **`Comparisons`**, and **`Post-Hoc Comparisons`** sheets (SciPy-free Tukey-Kramer + Dunn-Holm pairwise contrasts alongside Hedges' $g$, Cliff's $\delta$, and BH-FDR $q$-values).
- **Single-Command Unified HTML5 + Excel Report**: Combine tracking QC, zones, Social Hierarchy SVGs (Elo trajectories, dominance network, Rank Stability Heatmap), Confound Audits, and Cohort Post-Hoc tables in one self-contained `analysis_report.html` + `analysis_workbook.xlsx`:

  ```bash
  annolid-run report ./project_dir \
      --interactions-csv directed_interactions.csv \
      --rankings-csv multi_assay_ranks.csv \
      --cohort-manifest cohort_manifest.csv \
      --xlsx \
      --output-dir ./unified_report
  ```

- **Closed-Loop Whole-Brain Circuit Perturbation**: Use `run_whole_brain_dominance_triad_experiment` (`annolid.simulation.mouse_mujoco_dominance`) to benchmark intact `whole_brain_rate_ei` vs. optogenetically silenced `whole_brain_lsnr_silenced` across counterbalanced FPCT and Tube Test triads and export `triad_interactions.csv` + `triad_session_rankings.csv` directly into `annolid-run report`:

![Closed-loop 38-region Allen whole-brain dominance perturbation across baseline intact, unilateral L-SNr silencing on Alpha, and recovery intact in MuJoCo FPCT and Tube Test](../imgs/showcase/dominance_whole_brain_perturbation.png)

- **Neural PETH Alignment**: To align photometry or electrophysiology signals to push/retreat/displacement onsets, use **Tab 4 → Export PETH SVG…** or `annolid-run time-budget --external-data photometry.csv --peth-behavior push --peth-svg push_peth.svg`.

See also: [Social Dominance & Hierarchy Reference](../social_dominance_and_hierarchy.md) and [Reporting, Statistics & Analysis Studio](../reporting_and_statistics.md).
