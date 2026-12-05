# Step-by-Step Tutorial: BORIS Ethogram Coding, Sequence Analysis & Reporting

This tutorial walks through Annolid's complete **BORIS & Behatrix–inspired behavioral observation, interoperability, statistical analysis, and reporting workflow** across the GUI, `annolid-run` CLI, and Python API.

By the end of this walkthrough you will be able to:

1. Configure a BORIS-compatible ethogram with **State/Point behaviors**, mutual exclusions, and **`single` / `multi` / `numeric` / `text` modifiers**, or import existing `.boris` / Praat `.TextGrid` files.
2. Clean and maintain event logs in batches (**Fix Unpaired State Events**, **Shift Timestamps**, **Find & Replace**) from the Behavior Log or CLI.
3. Compute **modifier-stratified time budgets**, **out-of-sight–adjusted percentages**, **cue-to-target latencies**, and render **BORIS-style Ethogram & Time Budget SVG plots**.
4. Run **Behatrix-style Monte Carlo transition permutation tests** and generate significance-styled SVG / Graphviz DOT flow diagrams.
5. Evaluate **modifier-aware Inter-Rater Reliability (IRR)** with **Needleman–Wunsch behavioral sequence alignment**.
6. Export to **BORIS ecosystem formats** (`.boris`, Binary Table CSV, Behatrix Sequences, Praat `.TextGrid`, SubRip `.srt`, SDIS `.sds` for GSEQ, Synthetic Time Budget CSV) and **multi-sheet Excel (`.xlsx`) workbooks** without requiring `openpyxl` or `pandas`.
7. Build **self-contained HTML5 + inline SVG + Markdown reports** for both single behavior observations (lean, `pandas`-free) and multi-group experimental cohorts.

```mermaid
flowchart LR
    A["Code / Import Events\n(.boris, CSV, .TextGrid)"] --> B["Clean & Validate\n(QC, Fix Unpaired, Shift, Replace)"]
    B --> C["Single-Session Analytics\n(Modifiers, Cue Latency, Co-occurrence)"]
    B --> D["Reliability Audit\n(Modifier IRR + Needleman-Wunsch)"]
    C --> E["Sequence & Plots\n(Ethogram SVG, Time Budget SVG, Perm Transitions)"]
    C --> F["Ecosystem Exports\n(Binary, Sequences, TextGrid, SRT, SDIS, XLSX)"]
    E --> G["Reports\n(Unified HTML/MD + Cohort HTML/MD/XLSX)"]
```

For the full CLI reference across tracking, kinematics, zones, and ARRIVE 2.0 provenance, see [Reporting, Statistics & Analysis Studio](../reporting_and_statistics.md) and [Behavior Labeling (Timeline + Flags + Bot)](behavior_timeline_flags_bot.md).

---

## Prerequisites

- **Annolid installed** in a virtual environment (`.venv`). See [Installation](../installation.md).
- **Zero optional ML or spreadsheet packages required**: All BORIS/Behatrix exports, SVG plots, permutation tests, pure-stdlib `.xlsx` Excel workbooks, behavior-only Unified Reports, Cohort HTML/Markdown reports, and Analysis Studio behavior/IRR/cohort tabs run in lean `annolid[gui]` (no GPU, PyTorch, `pandas`, `matplotlib`, or `openpyxl` needed).

!!! tip "Try the entire pipeline in 5 seconds (no video needed)"
    Jump to [Quickstart: 5-Second Offline Demo Script](#quickstart-5-second-offline-demo-script) to synthesize a 4-recording cohort, repair a broken event log, run permutation tests and modifier-aware IRR, and inspect real HTML5, SVG, `.TextGrid`, `.srt`, `.sds`, and `.xlsx` outputs locally.

---

## Step 1: Configure Ethogram Modifiers & Import BORIS / Praat Data

### In the GUI

1. Open **`Settings -> Project Schema`** to configure your ethogram:
   - **Behaviors**: Mark each code as `State` (paired start/stop bouts) or `Point` (instantaneous marker), assign single-key shortcuts and display colors, and group behaviors into categories.
   - **Exclusion Matrix**: Check mutually-exclusive state pairs (for example, `attack` excludes `groom` and `out_of_sight`). With **`Auto-stop Excluded`** enabled in the Behavior Controls dock, starting a new exclusive state automatically closes conflicting active states for that subject.
   - **Modifiers** (`Mode (multi/single/numeric/text)`):
     - `single`: radio-button choices within a group (e.g. Target = `flank` vs `dorsum`).
     - `multi`: toggleable tags (e.g. Intensity = `mild`, `severe`).
     - `numeric`: validated numeric text box (`QDoubleValidator`, e.g. `Distance_cm=12.5`).
     - `text`: free-text input box (e.g. `Context=near_nest`).
   - **Independent Variables**: Define session-level experimental factors (`Treatment`, `Genotype`, `Dose`).

2. To import existing observations from BORIS or Praat:
   - Choose **`Convert -> Import BORIS Project / Events…`** and select a `.boris` project, BORIS Tabular CSV/TSV, BORIS Aggregated CSV/TSV, or **Praat `.TextGrid`** file.
   - Praat `IntervalTier` spans import cleanly as paired state start/stop bouts, and `TextTier` markers import as point events (preserving modifiers in `behavior (mod1|mod2)` labels).

### From the CLI (`annolid-run boris-import`)

```bash
# Convert a .boris project into an Annolid schema + per-observation event CSVs + cohort manifest
annolid-run boris-import study.boris \
    --output-dir ./annolid_from_boris \
    --group-variable Treatment
```

---

## Step 2: Clean Event Logs (Fix Unpaired States, Shift Time, Find & Replace)

Manual coding often leaves trailing unclosed state starts, duplicate starts, orphan stops, time offsets from camera synchronization, or inconsistent typos across behavior/modifier labels.

### In the GUI (`Behavior Log -> Tools ▾`)

Open the **Behavior Event Log** dock and click **`Tools ▾`**:

- **Fix Unpaired State Events**: Drops orphan stop markers, closes active bouts right before duplicate starts, and closes trailing unclosed starts at the end of the recording (or latest timestamp).
- **Shift Event Timestamps…**: Adds a positive or negative Δ seconds offset (with optional subject/behavior filter and zero clamping) and re-indexes frames automatically.
- **Find & Replace Events…**: Batch-renames values across `behavior`, `subject`, `modifier`, or `comment` fields.

All three operations rebuild timeline intervals, refresh slider marks, and persist atomically to the video's `AnnotationStore`.

### From the CLI (`annolid-run behavior-qc --fix-out`)

```bash
annolid-run behavior-qc raw_events.csv \
    --schema project.annolid.json \
    --fix-out cleaned_events.csv \
    --close-unclosed-at 600 \
    --shift-seconds -1.5 \
    --find-field behavior \
    --find-value old_sniff \
    --replace-value sniff
```

When `--fix-out` is specified, Annolid applies Find & Replace, applies `--shift-seconds`, repairs unpaired state boundaries, writes `cleaned_events.csv` atomically, and runs Ethogram QC on the repaired output so you get immediate `PASSED` verification.

---

## Step 3: Modifier-Stratified Time Budget, Cue Latency & BORIS Plots

### Time Budget Options

- **Out-of-sight exclusion (`--exclude-behaviors out_of_sight`)**: Subtracts per-subject union duration of occluded/excluded periods from the session denominator when computing `% of session` and `Rate (/min)`.
- **Modifier stratification (`--include-modifiers`)**: Splits summary and time-binned rows by `(Subject, Behavior, Modifiers)` (e.g., `attack (flank|severe)` vs `attack (dorsum)`). When disabled, existing CSV headers stay unchanged without a `Modifiers` column.
- **Cue-to-target latency (`--latency-reference tone_cue`)**: Measures elapsed time from each reference cue's `start` or `end` edge (`--latency-edge`) to the next onset of each target behavior, tracking paired counts, right-censored cues (including optional `--latency-max`), first/mean/SD/median/min/max latency, and cross-subject global cues (`--latency-cross-subject`).
- **BORIS visual plots**:
  - `--ethogram-svg`: Multi-subject State bars + Point diamond markers using schema/category colors.
  - `--time-budget-svg`: Dual-panel horizontal bar chart comparing **Total Duration (s) / % Session** and **Occurrences / Rate (/min)** side by side.

### In the GUI (`Analysis -> Analysis & Reporting Studio…` → Behavior Tab)

1. Check **`Include modifiers`** to stratify the Time Budget and Binned tables by modifier combination.
2. Enter one or more comma-separated reference cue behaviors in **`Latency Cue Ref(s)`** (e.g., `tone_cue`) and click **`Run Time Budget & Ethogram QC`**.
3. Inspect the **`Latency (N)`** subtab alongside `Time Budget`, `Binned`, and `Ethogram QC`.
4. Click **`Export Ethogram SVG…`**, **`Export Time Budget SVG…`**, **`Export Transitions SVG / DOT…`**, **`Export BORIS / SRT / TextGrid…`**, or **`Export Excel (.xlsx)…`**.

### From the CLI (`annolid-run time-budget`)

```bash
annolid-run time-budget cleaned_events.csv \
    --schema project.annolid.json \
    --exclude-behaviors out_of_sight \
    --include-modifiers \
    --bin-size 60 \
    --latency-reference tone_cue \
    --latency-targets attack,freeze \
    --latency-max 15.0 \
    --latency-csv cue_latency.csv \
    --cooccurrence-csv cooccurrence.csv \
    --ethogram-svg ethogram.svg \
    --time-budget-svg time_budget_bars.svg \
    --xlsx-out session_workbook.xlsx \
    -o time_budget.csv
```

---

## Step 4: Behatrix Transition Permutation Tests & Significance-Styled Diagrams

Raw Markov transition counts alone cannot distinguish a true behavioral motif (e.g., `approach -> sniff -> attack`) from coincidental adjacency between two frequent behaviors.

Annolid implements **Behatrix-style Monte Carlo sequence permutation testing**:

- Splits each subject's event stream into contiguous chains (respecting `--max-transition-gap` when provided).
- Shuffles behavior order inside each chain `N` times with a deterministic RNG seed (preserving marginal frequencies and chain boundaries).
- Computes expected mean/SD counts, *z*-score, empirical upper/lower/two-sided *p*-values, Benjamini–Hochberg FDR *q*-values, and direction (`enriched`, `depleted`, or `ns`).
- Automatically highlights significant edges in exported **SVG** and **Graphviz DOT** flow diagrams:
  - **Solid blue arrows** (`*` *p* < 0.05, `**` *p* < 0.01, `***` *p* < 0.001): significantly **enriched** transitions.
  - **Dashed amber arrows**: significantly **depleted** transitions.
  - **Muted gray arrows**: non-significant transitions (or hidden when `only_significant=True`).

### From the CLI (`annolid-run time-budget --transition-permutations`)

```bash
annolid-run time-budget cleaned_events.csv \
    --transition-permutations 1000 \
    --transitions-sig-csv transitions_sig.csv \
    --transitions-svg transitions_flow.svg \
    --transitions-dot transitions_flow.dot
```

### In Python

```python
from annolid.behavior.event_utils import read_parsed_event_rows
from annolid.behavior.time_budget import extract_behavior_intervals
from annolid.behavior.transitions import (
    compute_observation_transition_permutations,
    compute_observation_transitions,
    write_transitions_svg,
)

intervals, _ = extract_behavior_intervals(read_parsed_event_rows("cleaned_events.csv"))
edges = compute_observation_transitions(intervals)
sig = compute_observation_transition_permutations(intervals, n_permutations=1000, seed=42)

write_transitions_svg(
    edges,
    "significant_transitions.svg",
    significance_rows=sig,
    only_significant=False,  # set True to display only p < 0.05 pathways
)
```

---

## Step 5: Modifier-Aware IRR & Needleman–Wunsch Sequence Alignment

Standard bin-level IRR compares behavior codes only. Enabling **`--include-modifiers`** (matching BORIS v9.6+) evaluates agreement on `(behavior, modifier)` combinations so raters who agree on `attack` but disagree on `flank` vs `dorsum` are surfaced explicitly.

Every IRR run also computes **Needleman–Wunsch global sequence alignment similarity** (`macro_sequence_similarity` in 0–100%, plus aligned token pairs per subject and rater pair) alongside Cohen's $\kappa$ (with 95% block-bootstrap CIs), Fleiss' $\kappa$, Krippendorff's $\alpha$, PABAK, bout onset F1, and exported disagreement windows.

### In the GUI (Analysis Studio → IRR Tab)

1. Click **`Add Rater CSVs…`** to add 2 or more rater event logs (CSV, TSV, or `.TextGrid`).
2. Check **`Include modifiers`** if modifier agreement should be audited.
3. Click **`Compute IRR & Disagreements`** to populate the **Macro Cohen κ**, **Macro Fleiss κ**, **Krippendorff α**, **Bout Onset F1**, and **`Seq Sim (N-W)`** KPI cards, plus double-clickable disagreement rows that jump the video canvas to the frame needing adjudication.

### From the CLI (`annolid-run behavior-irr`)

```bash
annolid-run behavior-irr rater1.csv rater2.csv \
    --bin-seconds 0.1 \
    --onset-tolerance-seconds 0.5 \
    --include-modifiers \
    --disagreements-csv irr_disagreements.csv \
    --out irr_report.json
```

---

## Step 6: BORIS Ecosystem Exports & Multi-Sheet Excel Workbooks

Export any coded observation (or multi-recording study) into formats expected by BORIS, Behatrix, Praat, GSEQ, video players, and GraphPad Prism / R / SPSS / Excel:

| Format | Flag (`annolid-run boris-export`) | Downstream Tool / Use Case |
| --- | --- | --- |
| **BORIS Project (`.boris`)** | `--format boris -o study.boris` | Full bidirectional exchange with BORIS v7/v8/v9/v10 |
| **BORIS Tabular / Aggregated CSV** | `--tabular-csv`, `--aggregated-csv` | Event logs (`START`/`STOP`/`POINT`) or bout tables (`Start`/`Stop`/`Duration`) |
| **Behaviors Binary Table CSV/TSV** | `--binary-table-csv`, `--binary-bin-size 1.0` | Fixed time-bin 0/1 presence–absence matrix for R / Python / GLM modeling |
| **Behatrix Sequences (`.txt`/`.csv`)** | `--sequences-out sequences.txt` | `\|`-delimited behavioral strings per subject (with optional time-interval splitting) |
| **Praat TextGrid (`.TextGrid`)** | `--textgrid-out session.TextGrid` | Round-trip bioacoustics & USV alignment in Praat (`IntervalTier` + `TextTier`) |
| **SubRip Subtitles (`.srt`)** | `--srt-out captions.srt` | Instant visual QA overlay in VLC, mpv, or presentation videos |
| **SDIS Timed (`.sds`)** | `--sdis-out session.sds` | Sequential lag / contingency analysis in GSEQ |
| **Synthetic Time Budget CSV/TSV** | `--synthetic-budget-csv` | Wide per-observation matrix (IVs + per-behavior occurrences, durations, %) ready for Prism/SPSS |
| **Multi-Sheet Excel (`.xlsx`)** | `--xlsx-out` (`time-budget` / `behavior-cohort`) or `--xlsx` (`report`) | Single workbook with `Time Budget`, `Binned Budget`, `Cue Latency`, `Co-occurrence`, `Transitions`, `Transition Significance`, `Synthetic Time Budget`, and `Events` sheets (zero `openpyxl` dependency) |

```bash
annolid-run boris-export obs1.csv obs2.csv \
    --schema project.annolid.json \
    --output study.boris \
    --binary-table-csv binary_1s.csv --binary-bin-size 1.0 \
    --sequences-out sequences.txt \
    --textgrid-out obs1.TextGrid \
    --srt-out obs1.srt \
    --sdis-out obs1.sds \
    --synthetic-budget-csv synthetic_time_budget.csv \
    --include-modifiers
```

---

## Step 7: Self-Contained Observation & Cohort HTML5 / Markdown Reports

### A. Single-Observation Unified Report (Works Behavior-Only Without `pandas`)

`annolid-run report` auto-detects whether `source_path` is a video/tracking dataset **or** a standalone behavior events CSV/TSV or Praat `.TextGrid`:

```bash
# Behavior-only report (runs cleanly even in lean annolid[gui] without pandas)
annolid-run report cleaned_events.csv \
    --schema project.annolid.json \
    --exclude-behaviors out_of_sight \
    --include-modifiers \
    --latency-reference tone_cue \
    --transition-permutations 200 \
    --xlsx \
    --output-dir ./session_report
```

Section 5 of `analysis_report.html` and `analysis_report.md` automatically embeds:

- Schema-colored **Behavioral Ethogram SVG** (state bars + point-event diamonds + excluded shading).
- **BORIS Time Budget Bar Plot SVG** (duration/% and occurrences/rate side by side).
- **Behavioral Transition Diagram SVG** with Behatrix permutation significance highlighting.
- Structured tables for Time Budget, Category Summary, Cue-to-Target Latency, Behavioral Co-occurrence, Transitions & Permutation Significance, Ethogram QC alerts, and the **ARRIVE 2.0 Methods & Reproducibility Card**.
- Companion CSVs plus `analysis_workbook.xlsx` (when `--xlsx` is passed).

### B. Multi-Recording Cohort HTML5 + Markdown + Excel Report

```bash
annolid-run behavior-cohort \
    --manifest ./cohort_manifest.json \
    --unit recording \
    --session-duration 600 \
    --transition-permutations 1000 \
    --transitions-sig-csv cohort_transitions_sig.csv \
    --synthetic-csv cohort_synthetic_time_budget.csv \
    --group-bars-svg cohort_group_bars.svg \
    --html-report cohort_report.html \
    --markdown-report cohort_report.md \
    --xlsx-out cohort_workbook.xlsx \
    --out cohort_report.json
```

In the GUI (**Analysis Studio → Cohort & Transitions tab**), clicking **`Run Cohort Inferential Stats & Transitions`** automatically runs 200 transition permutations (displaying `Perm p` and `Direction` in the transitions table) and enables **`Export Synthetic Budget CSV…`**, **`Export HTML / MD Report…`**, and **`Export Excel (.xlsx)…`**.

---

## Quickstart: 5-Second Offline Demo Script

Copy and run the script below inside your Annolid `.venv` to exercise every feature in this tutorial on synthetic data and inspect the generated HTML reports, SVGs, `.TextGrid`, `.srt`, `.sds`, and `.xlsx` workbooks:

```python
import csv
import json
from pathlib import Path
from annolid.engine.cli import main as cli_main

work = Path("boris_tutorial_demo")
work.mkdir(exist_ok=True)


def write_csv(path: Path, rows: list[tuple]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Recording time", "Subject", "Behavior", "Event", "Modifiers", "Comment"])
        for row in rows:
            w.writerow(row)
    return path


# 1. Create a broken log (unpaired start) and repair it via behavior-qc --fix-out
broken = write_csv(
    work / "broken.csv",
    [
        (0.5, "resident", "tone_cue", "point", "", "trial 1"),
        (1.5, "resident", "old_attack", "state start", "flank|severe", "fast lunge"),
    ],
)
assert cli_main([
    "behavior-qc", str(broken),
    "--fix-out", str(work / "repaired.csv"),
    "--close-unclosed-at", "6.0",
    "--find-field", "behavior", "--find-value", "old_attack", "--replace-value", "attack",
]) == 0

# 2. Synthesize 4 structured recordings (2 ctrl, 2 drug) for single + cohort reporting
def make_session(attack_dur: float, mod: str) -> list[tuple]:
    rows = [(0.5, "m1", "tone_cue", "point", "", "cue")]
    t = 1.5
    for _ in range(6):
        for beh, dur, m in [
            ("approach", 0.6, ""),
            ("sniff", 0.6, ""),
            ("attack", attack_dur, mod),
            ("retreat", 0.6, ""),
        ]:
            rows.append((round(t, 2), "m1", beh, "state start", m, ""))
            rows.append((round(t + dur, 2), "m1", beh, "state stop", m, ""))
            t += dur + 0.2
    return rows


c1 = write_csv(work / "ctrl_1.csv", make_session(0.6, "flank"))
c2 = write_csv(work / "ctrl_2.csv", make_session(0.7, "dorsum"))
d1 = write_csv(work / "drug_1.csv", make_session(2.0, "flank"))
d2 = write_csv(work / "drug_2.csv", make_session(2.2, "flank"))

manifest = work / "cohort_manifest.json"
manifest.write_text(json.dumps({
    "recordings": [
        {"recording_id": "ctrl_1", "events_csv": str(c1.resolve()), "group": "ctrl"},
        {"recording_id": "ctrl_2", "events_csv": str(c2.resolve()), "group": "ctrl"},
        {"recording_id": "drug_1", "events_csv": str(d1.resolve()), "group": "drug"},
        {"recording_id": "drug_2", "events_csv": str(d2.resolve()), "group": "drug"},
    ]
}, indent=2), encoding="utf-8")

# 3. Single-session behavior-only Unified Report (HTML + MD + JSON + XLSX + inline SVGs)
assert cli_main([
    "report", str(d1),
    "--output-dir", str(work / "single_report"),
    "--include-modifiers",
    "--latency-reference", "tone_cue",
    "--transition-permutations", "200",
    "--xlsx",
]) == 0

# 4. BORIS ecosystem exports (Binary Table, Behatrix Sequences, Praat TextGrid, SRT, SDIS)
assert cli_main([
    "boris-export", str(c1), str(d1),
    "--output", str(work / "study.boris"),
    "--binary-table-csv", str(work / "binary_1s.csv"),
    "--sequences-out", str(work / "sequences.txt"),
    "--textgrid-out", str(work / "ctrl_1.TextGrid"),
    "--srt-out", str(work / "ctrl_1.srt"),
    "--sdis-out", str(work / "ctrl_1.sds"),
    "--synthetic-budget-csv", str(work / "synthetic_budget.csv"),
    "--include-modifiers",
]) == 0

# 5. Modifier-aware IRR with Needleman-Wunsch sequence alignment
assert cli_main([
    "behavior-irr", str(c1), str(c2),
    "--include-modifiers",
    "--out", str(work / "irr_report.json"),
]) == 0

# 6. Cohort HTML5 + Markdown + Group Bars SVG + Significant Transitions SVG + Excel workbook
assert cli_main([
    "behavior-cohort", "--manifest", str(manifest),
    "--unit", "recording",
    "--transition-permutations", "300",
    "--transitions-sig-csv", str(work / "cohort_trans_sig.csv"),
    "--group-bars-svg", str(work / "cohort_group_bars.svg"),
    "--transitions-svg", str(work / "cohort_transitions.svg"),
    "--html-report", str(work / "cohort_report.html"),
    "--markdown-report", str(work / "cohort_report.md"),
    "--xlsx-out", str(work / "cohort_workbook.xlsx"),
]) == 0

print("Demo complete! Open:")
print("  Single report:", (work / "single_report" / "analysis_report.html").resolve())
print("  Cohort report:", (work / "cohort_report.html").resolve())
print("  Excel workbook:", (work / "cohort_workbook.xlsx").resolve())
```

---

## Quick Mapping: BORIS / Behatrix → Annolid

| BORIS / Behatrix Capability | Annolid GUI | Annolid CLI (`annolid-run`) |
| --- | --- | --- |
| Project & Ethogram (`.boris`) | `Settings -> Project Schema`, `Convert -> Import/Export BORIS…` | `boris-import`, `boris-export` |
| Single / Multi / Numeric / Text Modifiers | `Behavior Controls` dock + `Project Schema` | Preserved in all CSV / `.boris` / `.TextGrid` / reports |
| Fix Unpaired States / Shift Time / Find & Replace | `Behavior Log -> Tools ▾` | `behavior-qc --fix-out --close-unclosed-at --shift-seconds --find-field` |
| Time Budget (+ Modifiers & Out-of-Sight) | Analysis Studio → **Behavior** tab | `time-budget --include-modifiers --exclude-behaviors` |
| Cue-to-Target Latency | Analysis Studio → **Behavior** → `Latency` subtab | `time-budget --latency-reference --latency-csv` |
| Plot Events & Plot Time Budget | `Export Ethogram SVG…` / `Export Time Budget SVG…` | `time-budget --ethogram-svg --time-budget-svg` |
| Behatrix Transition Permutation Test | Analysis Studio → **Behavior** & **Cohort** tabs | `time-budget` / `behavior-cohort --transition-permutations` |
| Modifier-Aware IRR + Needleman–Wunsch | Analysis Studio → **IRR** tab (`Include modifiers`, `Seq Sim (N-W)`) | `behavior-irr --include-modifiers` |
| Binary Table / Sequences / TextGrid / SRT / SDIS | Behavior Export / Analysis Studio → `Export BORIS / SRT / TextGrid…` | `boris-export --binary-table-csv --sequences-out --textgrid-out --srt-out --sdis-out` |
| Synthetic Time Budget & Excel Workbook | Analysis Studio → `Export Synthetic Budget CSV…` / `Export Excel (.xlsx)…` | `boris-export --synthetic-budget-csv`, `behavior-cohort --synthetic-csv --xlsx-out` |
| Self-Contained HTML5 / Markdown Reports | Analysis Studio → **Unified Report** & **Cohort** tabs | `report <events.csv or video> --xlsx`, `behavior-cohort --html-report --markdown-report` |
