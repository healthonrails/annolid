# Social Dominance & Multi-Paradigm Hierarchy Analytics

Annolid provides an end-to-end workflow for quantifying rodent social hierarchies across **home-cage agonistic tracking**, the **Tube Test**, the **Warm Spot Test (WST)**, and the **Food Pellet Competition Test (FPCT; Liu et al., *eLife* 2025, `10.7554/eLife.103748`)**—combining Zone Studio presets, pose-informed push/retreat extraction, animal–object interaction kinematics, cross-assay rank stability, confound audits, and multimodal neural alignment.

---

## 1. Zone Studio Presets & Contested-Zone Displacements

In **Video Tools → Zones…** (or headless via `annolid-run zone-analysis`), Annolid includes editable arena presets and assay profiles for dominance competition paradigms:

| Preset / Profile Key | Geometry Included | Key Published Indices |
| --- | --- | --- |
| `warm_spot_test` (`wst`) | Cold arena floor (`28×20 cm` aspect), `warm_spot` corner pad (`2×2 cm`), approach ring | `wst_warm_spot_seconds`, `wst_warm_spot_pct`, `wst_warm_spot_entries`, `wst_first_warm_spot_latency_s` |
| `tube_test` (`tube`) | `left_exit`, `left_tube_half`, `center_contact_zone`, `right_tube_half`, `right_exit` | `tube_left_half_seconds`, `tube_right_half_seconds`, `tube_center_crossings`, `tube_first_center_latency_s`, `tube_exit_entries` |
| `food_pellet_competition` (`fpct`) | Side-view `left_entry_gate`, `left_chamber`, `movable_block_track`, `center_food_trough`, `right_chamber`, `right_entry_gate` | `fpct_trough_seconds`, `fpct_trough_entries`, `fpct_first_trough_latency_s`, `fpct_block_zone_seconds`, `fpct_left_chamber_seconds`, `fpct_right_chamber_seconds` |

### Multi-Animal Contested Occupancy & Displacements

For shared resource zones (such as the `warm_spot` pad with 3 competing mice or the `center_food_trough`), `analyze_contested_zones` separates **solo occupancy** from **contested/shared occupancy** and extracts directed **displacement events** (`winner` enters, `loser` exits while `winner` retains the zone):

```python
from annolid.postprocessing.zone_analysis_engine import analyze_contested_zones
from annolid.behavior.social_hierarchy import DirectedInteraction, analyze_social_hierarchy

contested = analyze_contested_zones(
    tracking_df,
    zone_specs,
    target_zones=["warm_spot"],
    fps=30.0,
    displacement_window_frames=15,
)
interactions = [
    DirectedInteraction(
        winner=d.winner,
        loser=d.loser,
        timestamp_s=d.timestamp_s,
        behavior=d.behavior,
    )
    for d in contested["displacements"]
]
report = analyze_social_hierarchy(interactions)
```

### Anatomical Four-Paw Entry Gating (`all_paws_inside`)

Protocols such as FPCT (Liu et al., 2025, Fig. 1—fig. supp. 4), Elevated Plus Maze, and Y-Maze define trial start or arm entry as the frame when **all four paws** have entered the target zone. Use `compute_multi_keypoint_entry_events` with the `Mouse Side-View / Corridor (11 keypoints)` or 9/11/12-keypoint mouse schemas:

```python
from annolid.postprocessing.zone_analysis_engine import compute_multi_keypoint_entry_events

entry_events = compute_multi_keypoint_entry_events(
    "./fpct_pose_labelme",
    zone_specs,
    entry_rule="all_paws_inside",
    fps=30.0,
)
```

---

## 2. Hierarchy Ratings, Transitivity, Steepness & Pose Primitives

### Single-Paradigm Dominance Metrics

`annolid.behavior.social_hierarchy.analyze_social_hierarchy` computes:

- **Elo ratings** and **Neumann Elo Stability Index ($S \in [0, 1]$)** across sequential interactions
- **David's Score & Normalized David's Score** plus **David's Score Steepness** (OLS slope of NormDS against rank, de Vries et al., 2006)
- **Landau's linearity ($h$ and corrected $h'$)**, **reciprocity**, and **Triangle Transitivity ($t_{\text{tri}}$; Shizuka & McDonald, 2012)** for $N \ge 3$ triads and groups

### Heading-Aware Pose Dominance & Movable-Object Kinematics

- `extract_directed_social_interactions_from_pose` uses body heading vectors (`tail_base → nose`) to distinguish **forward pushing (`push`)**, **backward withdrawal (`retreat`, moving opposite to own heading in a tube or chamber)**, and **barrier-mediated nose inspection (`barrier_sniff`)**.
- `analyze_animal_object_interactions` in `annolid.postprocessing.pose_kinematics` tracks each animal's nose and forepaws relative to a movable apparatus object (such as the FPCT sliding block), separating **active pushing bouts** (driving the block away), **passive recoil**, and **barrier-hole sniffing** (quantifying competitor inspection across a perforated divider). Pass `smooth_object_window=5` when tracking noisy real-video rail carriages to suppress single-frame reflection spikes.

---

## 3. GUI Workbench, CLI & Multi-Assay Rank Stability

Because social dominance can vary across resource domains (food vs. space vs. thermal warm spot) and fluctuate in triads ($N \ge 3$), Annolid evaluates single-assay hierarchy and cross-paradigm stability across three interfaces:

- **GUI (`Analysis -> Analysis & Reporting Studio… -> 7. Social Hierarchy`)**: Select a directed interactions CSV (or enable *Derive from tracking CSV*), optionally add a multi-assay rank CSV, inspect KPI cards (`Landau h'`, `Steepness`, `t_tri`, `Elo Stability`, `Kendall's W`, `Rank Flips`) and individual/pairwise tables, and export a complete JSON + CSV + SVG bundle (win-loss matrix, Elo trajectories, and rank-stability heatmap).
- **CLI (`annolid-run social-hierarchy`)** and **Annolid Bot (`annolid_social_hierarchy`)**:

```bash
# Single-assay hierarchy + cross-paradigm rank stability heatmap (FPCT, Tube Test, WST)
annolid-run social-hierarchy directed_interactions.csv \
    --stability-csv multi_assay_ranks.csv \
    --output-dir ./dominance_report \
    --json

# Derive directed interactions directly from a multi-animal tracking CSV
annolid-run social-hierarchy session_tracking.csv \
    --from-tracking --fps 30 --px-per-cm 12.5 \
    --output-dir ./tracking_hierarchy
```

`analyze_multi_assay_hierarchy_stability` reports:

- **Kendall's $W$** coefficient of concordance ($\chi^2$, $p$-value) across all days/assays
- Pairwise **exact rank consistency %**, **Spearman's $\rho$**, and **Kendall's $\tau_b$**
- Per-subject **rank flips** and **fully congruent subject %**
- Deterministic SVG **Rank Stability Heatmap** (`social_hierarchy_stability_heatmap.svg`)

---

## 4. Competition Confound Audits, MuJoCo Digital Twins & Neural Alignment

Before attributing competition outcomes to established social hierarchy, run `audit_competition_confounds` to verify key experimental controls:

1. **Side-entry bias**: Exact two-sided binomial test on left-entry vs. right-entry win counts (`binomial_test_exact`).
2. **Pre-test training equivalence**: Paired $t$-test and Wilcoxon signed-rank test comparing eventual winners vs. losers on the last solo training day.
3. **Opponent-presence latency shift ($\Delta L = L_{\text{competition}} - L_{\text{training}}$)**: Tests whether the presence of a cagemate alters harvest latency even without direct physical contact.
4. **Body-weight / size confound**: Spearman's $\rho$ between body weight (or mask area) and rank.
5. **Unfamiliar non-cagemate chance control**: Per-subject exact binomial $p$-values and unanimous-streak detection ($\ge 4$ trials) so individual trait dominance is never obscured by group-mean averaging.

### MuJoCo Dominance Digital-Twin Assays

For Sim-to-Real validation, synthetic training data, and whole-brain circuit testing, **Simulation Studio** (`annolid/simulation/mouse_mujoco_tasks.py`) includes two physically simulated dominance competition paradigms compatible with both closed-loop heuristic policies and the Allen whole-brain controller (`whole_brain_rate_ei`, `whole_brain_spiking_lif`):

- **`fpct_competition`**: Two mice (`contender_left`, `contender_right`) in a translucent acrylic corridor contesting a 1-DOF prismatic sliding transparent barrier block over a central food trough pellet (`block_displacement_x_m`, `pellet_harvest_latency_sec`, `barrier_sniff` / `push` / `eat_pellet` / `retreat` ethogram bouts).
- **`tube_test`**: Two mice meeting head-to-head in a narrow 5.0 cm dominance corridor (`first_contact_latency_sec`, `mean_centerline_x_m`, `push` / `resist` / `retreat` bouts, and `winner`).

![MuJoCo Food Pellet Competition Test and 5.0 cm Tube Test with deformable-skin Agouti and C57BL/6J mouse twins, side and overhead cameras, and synchronized displacement telemetry](imgs/showcase/dominance_mujoco_fpct_tube.jpg)
*Physically simulated `fpct_competition` (top row, 1-DOF sliding transparent block & central pellet harvest) and `tube_test` (bottom left/center, 5.0 cm narrow corridor) with synchronized displacement telemetry (Panel F).*

### Empirical Validation & Real-Video Calibration Notes (*eLife* 103748)

Running Annolid's SciPy-free `analyze_multi_assay_hierarchy_stability`, `audit_competition_confounds`, and `analyze_animal_object_interactions` directly on the open-access Liu, Chen & Chen (2025, *eLife* 14:RP103748, CC-BY 4.0) source data and side-view FPCT competition videos reproduces the published benchmarks and yields four practical calibration recommendations:

![Empirical validation of Annolid social hierarchy and confound analytics on published eLife 103748 triad stability, male vs female opponent-presence latency shift, and real FPCT video block tracking](imgs/showcase/dominance_hierarchy_elife_validation.png)
*Direct Annolid outputs on published eLife 103748 datasets: (A) 9-day triad rank stability (`Kendall W = 0.901`, `p = 3.0e-4`, 85.2% consistency); (B) confound audit reproducing pre-test equivalence (`p = 0.72` male, `p = 0.65` female) alongside sex-specific female opponent-presence hesitation (`ΔL = +1.32 s`, paired `t` `p = 0.0044`, exact Wilcoxon `p = 0.0078`); (C) real 123 s FPCT Test 2 video sliding-block trajectory and active push vs. passive recoil quantification.*

1. **Track the opaque top-rail carriage (not transparent walls)**: Clear acrylic block walls have near-zero contrast against matte backdrops; tracking the dark top-rail slider bracket locks onto the block cleanly across full `±14 cm` travel.
2. **Enable median object smoothing (`smooth_object_window=5`)**: Removes single-frame metallic-rail reflections and glint spikes (dropping spurious peak velocity from `149 cm/s` to physical `13.3 cm/s` on real 30 fps FPCT footage).
3. **Set `contact_threshold_cm` to block half-width + ~2.5 cm**: Because a mouse's nose touching the outer face of a ~4 cm wide acrylic block is ~2 cm from the block center, `4.5–5.0 cm` prevents missed contact frames.
4. **Exclude floor mirror reflections while preserving rearing headroom**: Glossy acrylic floors reflect dark paws downward, while competing mice frequently rear vertically against the block; clip the chamber ROI right above the floor reflection band and extend the upper boundary to ~55% of chamber height.

### Whole-Brain Dominance Perturbation Experiment (MuJoCo Triad)

To test causal circuit perturbations in closed-loop physics, `run_whole_brain_dominance_triad_experiment` in `annolid.simulation.mouse_mujoco_dominance` evaluates a counterbalanced 3-mouse triad (`Alpha`, `Beta`, `Gamma`) driven by the bilateral 38-region Allen whole-brain rate E/I model (`whole_brain_rate_ei`) across `Baseline Intact` → targeted optogenetic silencing (`whole_brain_lsnr_silenced`, unilateral left `SNr` silence on `Alpha`) → `Recovery Intact` in both `fpct_competition` and `tube_test` (36 trials total, zero hardcoded winner logic):

```python
from annolid.simulation.mouse_mujoco_dominance import (
    export_whole_brain_triad_artifacts,
    run_whole_brain_dominance_triad_experiment,
)

exp = run_whole_brain_dominance_triad_experiment(
    duration_sec=4.5,
    counterbalance_sides=True,
    include_recovery=True,
    seed=7,
)
export_whole_brain_triad_artifacts(exp, "outputs/whole_brain_triad")
```

![Closed-loop 38-region Allen whole-brain dominance perturbation experiment across baseline intact, unilateral L-SNr silencing on Alpha, and recovery intact in MuJoCo FPCT and Tube Test](imgs/showcase/dominance_whole_brain_perturbation.png)
*Reproducible 36-trial closed-loop MuJoCo whole-brain triad perturbation (`18/36` left wins, exact side-bias `p = 1.00`): (A) intact `Baseline FPCT` and `Baseline Tube` agree 100% (`Kendall W = 1.00`, `Alpha > Beta > Gamma`), unilateral L-SNr silencing induces a reversible assay-specific dissociation (`Alpha` drops `#1 → #3` in the 8.8 cm FPCT corridor while rigid 3.8 cm tube walls brace lateral veer), and recovery restores `Alpha > Beta > Gamma` across both assays; (B) continuous dynamic Elo across all 36 trials; (C) left SNr population silencing (`0.75 → 0.00`, asymmetry `-0.76`) and >50% Tube Test push-margin attenuation (`+12.8 → +6.0 → +15.3 cm`); (D) physical FPCT sliding-block reversal (`+2.1/+3.4 cm → -5.1/-3.1 cm`) alongside an unperturbed `Beta > Gamma` control dyad (`+2.6 / +2.0 / +2.7 cm`).*

### Unified HTML5 Reports & Multi-Sheet Excel Workbooks

Embed Social Hierarchy SVGs (Elo trajectories, dominance network, and multi-assay Rank Stability Heatmap), Confound Audit tables, and 3+ group Cohort Tukey-Kramer / Dunn-Holm post-hoc tables directly into `analysis_report.html`, `analysis_report.md`, `analysis_report.json`, and `analysis_workbook.xlsx`:

```bash
annolid-run report ./project_dir \
    --interactions-csv ./triad_interactions.csv \
    --rankings-csv ./triad_session_rankings.csv \
    --cohort-manifest ./cohort_manifest.csv \
    --xlsx \
    --output-dir ./unified_dominance_report
```

To link competition events (push onsets, block takeovers, retreats, or warm-spot displacements) to fiber photometry or electrophysiology traces, export events to CSV and run Annolid's peri-event time histogram pipeline (`annolid-run time-budget --external-data ... --peth-behavior push --peth-svg push_peth.svg`; see [Reporting and Statistics](reporting_and_statistics.md)).

For an end-to-end hands-on recipe combining Circle Calibration, Zone Analysis Studio handoff, MuJoCo FPCT/Tube Test 3D playback, Confound Audits, and Cohort Post-Hoc analysis, see the [Social Dominance Walkthrough Tutorial](tutorials/social_dominance_walkthrough.md).
