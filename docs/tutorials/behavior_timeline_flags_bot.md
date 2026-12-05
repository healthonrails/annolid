# Behavior Labeling with Timeline, Flags, and Annolid Bot

This tutorial shows how to use Annolid's behavior workflow end-to-end:

1. define behavior names once,
2. use those names consistently in Flags and Timeline,
3. drag the timeline needle/playhead for fast review,
4. run agent-assisted segment labeling,
5. save outputs for analysis.

## What Is Shared Across UI Panels

Annolid uses a canonical behavior catalog in the project schema (`project.annolid.json`).

- **Flags dock** behavior names are synced into the catalog.
- **Timeline dock** behavior definitions are synced into the catalog.
- **Annolid Bot** behavior labeling uses the same catalog.

This keeps behavior names consistent across manual scoring and agent-generated labels.

![Scored ethogram timeline raster, inter-animal proximity curve, arena trajectories, and behavior time budget on mouse083_task1_annotator1](../imgs/showcase/mouse083_ethogram_kinematics.png)

For a full worked session scoring `investigation`, `mount`, and `other` across 4,881 frames alongside tracking and HTML5 reporting, see [Resident-Intruder End-to-End Walkthrough](mouse083_resident_intruder_showcase.md).

## Quick Start (Manual Workflow)

1. Open a video in Annolid.
2. Open the **Flags** dock and add your behavior names (for example: `walking`, `grooming`, `rearing`).
3. Click **Save All** in Flags to persist names/states.
4. Open the **Timeline** dock and verify behaviors appear in the behavior selector.
5. Record events using Start/End in Flags or by creating timeline segments.

## Timeline Needle Dragging

The timeline playhead (red vertical line + red triangle marker) supports direct dragging.

How to use:

1. Move your mouse over the red marker near the timeline header.
2. Press and hold left mouse button.
3. Drag left/right to scrub frames.
4. Release to stop at the target frame.

Behavior notes:

- Frame updates are continuous while dragging.
- The active frame in the main video view follows the playhead.
- Segment editing (dragging behavior bars) still works independently.

## Defining Behaviors from Timeline

You can add behavior names directly from Timeline.

1. Type a behavior name in the behavior combo.
2. Use the define/add action in Timeline.
3. The behavior is added to the shared catalog and saved to schema.
4. Flags and Bot can reuse it immediately.

## Defining Behaviors from Flags

Flags can also serve as a behavior editor.

1. Add or rename rows in the Flags table.
2. Save flags with **Save All** (`Ctrl+S`).
3. Row changes and saves sync behavior names into the shared catalog.

## Agent-Assisted Behavior Labeling (1s Segments)

Once behaviors are defined, you can ask Annolid Bot to label segments.

Recommended pattern:

1. Open **Annolid Bot** from the GUI.
2. Use your defined behavior list from schema/flags/timeline.
3. Ask for segment labeling (for example every 1 second).

Example prompt:

```text
Label behavior in /path/to/video.mp4 from defined list every 1s
```

You can also provide explicit labels:

```text
Label behavior in /path/to/video.mp4 with labels grooming, rearing, walking every 1s
```

Explicit labels may be comma-, semicolon-, or newline-separated. Annolid trims
duplicates and accepts case, space, hyphen, and underscore variants in model
responses. The reserved label `no_behavior` is not written as a timeline
behavior; it marks a reviewed segment where none of the listed behaviors is
clearly visible.

What Annolid writes:

- timeline intervals per segment label,
- behavior timestamps CSV,
- segment-level behavior log JSON.

Prompting behavior used by Annolid Bot labeling:

- The model is instructed to act as an animal behavior observer.
- It must describe only observable posture/motion facts for the active subject (`animal`, `mouse`, `fly`, `zebrafish`, etc.) in 2–4 concise sentences.
- It must classify each segment to exactly one label from your defined behavior list (or `no_behavior` when none is visible).
- Output is constrained to strict JSON (`label`, `confidence`, `description`) before Annolid writes timeline/log outputs atomically.

## Agent-Assisted Open-Ended Behavior Description

You can also ask **Annolid Bot** to describe observable behavior without restricting output to a fixed label list (or pick a Describe mode in `/behavior`):

```text
Describe mouse behavior in /path/to/video.mp4 from 00:00:05 to 00:00:15
```

Or generate a per-step timestamped timeline:

```text
Describe behavior timeline in /path/to/video.mp4 every 2s
```

While background behavior labeling or description runs in **Annolid Bot**, an inline progress bar and **Stop** button let you monitor progress or cancel cleanly while saving completed intervals.

## Prompt Cookbook (Copy/Paste)

Use these prompts in **Annolid Bot**.

### 1. Basic: use behavior names already defined in schema/flags/timeline

```text
Label behavior in /path/to/video.mp4 from defined list every 1s
```

### 2. Basic: explicit label list

```text
Label behavior in /path/to/video.mp4 with labels grooming, rearing, walking every 1s
```

### 3. Advanced: explicit structured context fields

Use this when you want to provide experiment metadata and clear behavior definitions.

```text
Label behavior in /path/to/video.mp4 with labels aggression_bout every 1s
video description: Two mice in resident-intruder arena;
instances: 2;
experiment context: Resident intruder social interaction trial;
behavior definitions: Aggression bout includes slap in the face, run away, and initiation of bigger fights;
focus points: Count bouts, identify initiator/responder, and note transition points.
```

### 4. Advanced: full workflow (tracking + behavior labeling together)

This runs end-to-end processing from one prompt.

```text
Process video behaviors in /path/to/video.mp4 with labels aggression_bout
video description: Two mice open field;
instances: 2;
experiment context: Resident intruder assay;
behavior definitions: Aggression bout includes slap in the face, run away, and fight initiation;
focus points: Count bouts and identify initiator and responder.
```

### 5. Free-form prose (no `definitions:` key required)

Annolid Bot can infer definitions and focus from plain language:

```text
Label behavior in /path/to/video.mp4 with labels aggression_bout every 1s
Aggression bout counts of slap in the face, run away, and initiation of bigger fights.
Count bouts and identify initiator.
```

### 6. Uniform windows instead of timeline-derived windows

```text
Label behavior in /path/to/video.mp4 with labels walking, rearing every 1s
```

Tip: when you include `every 1s`, Annolid uses fixed-duration windows (`uniform` mode) with 1-second segments.

## Choosing a Prompt Style

- Use **from defined list** when your team already standardized behavior names.
- Use **explicit labels** for quick experiments on a subset of behaviors.
- Add **structured context fields** for higher consistency across long videos or complex social assays.
- Use **free-form prose** if that is faster; Annolid Bot will still try to infer definitions/focus.
- Prefer short, concrete definitions over broad descriptions.

## Example: Aggression-Bout Study Template

```text
Process video behaviors in /path/to/video.mp4 with labels aggression_bout
video description: Two adult mice in resident-intruder arena;
instances: 2;
experiment context: 10-minute resident-intruder assay, treatment group A;
behavior definitions: Aggression bout includes slap in the face, run away, and initiation of bigger fights;
focus points: Count aggression bouts, identify initiator/responder, and mark uncertain cases due to occlusion.
```

## Caption Widget: Describe Behavior Timeline (Background)

You can also run per-step behavior description directly from the caption panel:

1. In the caption widget, click **Describe behavior**.
2. Set **Run mode** to **Timeline (describe every N seconds)**.
3. Set **Describe every (s)** to `1` for 1-second segments.
4. Pick your start/end range and click **OK**.

The run is queued in background and saves incrementally, so long videos can continue from existing saved points.

Outputs written next to the video:

- `<video_stem>_timestamps.csv`
- `<video_stem>_behavior_segment_labels.json`
- `<video_filename>.behavior_timeline.json`

For bot labeling and process workflow outputs, Annolid also writes:

- `<video_stem>_timestamps.csv`
- `<video_stem>_behavior_segment_labels.json`

When the segment label is `aggression_bout`, the JSON log now includes additive
metadata for scoring:

- `event_schema`: canonical sub-event schema (`slap_in_face`, `run_away`,
  `fight_initiation`)
- `aggression_bout_summary`: stable aggregate counts (`bout_count`,
  `sub_event_counts`, `sub_event_bout_counts`, `bouts_with_initiation`)

Existing CSV exports (`_timestamps.csv`) remain unchanged.

## Review annotations in Behavior Log

The **Behavior Log** dock provides a searchable list of recorded boundaries:

1. Search by behavior, subject, modifier, or category (case insensitive). Combine
   search with the **Subject** and **Category** filters to focus on one animal or
   behavior group.
2. Choose **Unconfirmed** to review proposed labels. Select a row and use
   **Jump to frame**, **Edit interval…**, or **Confirm interval**. A confirmed
   interval can be marked unconfirmed again. These buttons use the existing
   timeline interval editing and confirmation workflow.
3. Choose **Pairing issues** to locate missing starts, missing ends, repeated
   starts, or backwards timestamps. An open start during ongoing scoring is
   expected to show **Missing end** until its end is recorded. Warnings do not
   repair or change annotations automatically.
4. Use **All events** and clear the search to restore the full list. The summary
   shows visible/total boundaries and total unconfirmed and problematic
   boundaries; these counts are events, not bouts.

Durations are shown in seconds on end rows, matching starts by behavior,
subject, and modifiers across the full log. Filtering out a start does not change
the duration of its end. Ambiguous pairs have no estimated duration. These are
log review checks; they do not change the timeline's storage or export format.
Opening another video resets the log's filters and selection.

This review workflow is inspired by BORIS's
[event search, filtering, and state-event checks](https://www.boris.unito.it/user_guide/coding/).

## BORIS Live Coding, Ethogram Schema & Interoperability

Annolid includes first-class support for BORIS-style behavioral observation workflows:

1. **Project Schema & BORIS Ethogram (`Settings -> Project Schema`)**:
   - Configure **State** vs. **Point** (instantaneous) behaviors, shortcut keys, colors, and categories.
   - Use the **Exclusion Matrix** tab to define symmetric mutual-exclusion rules (e.g., `attack` excludes `groom` and `out_of_sight`).
   - Configure **Modifiers** with named groups, `single` (radio-button), `multi` (checkbox), `numeric` (validated value input), and `text` (free-text input) modes, shortcut keys, or click **Add Subjects as Modifiers** for directed dyadic behaviors (`resident` attacks `intruder`).
   - Define **Independent Variables** (`text`, `numeric`, `value_from_list`, `timestamp`) for experimental factors (`Treatment`, `Genotype`, `Dose`).
2. **Ethogram Coding Pad & Live Keyboard Coding (`Behavior Controls` dock)**:
   - Toggle **`⌨ Live Coding: ON`** to log events directly from single-key shortcuts while watching video:
     - Focal subject keys (e.g. `1`, `2`) switch the active animal.
     - State behavior keys toggle `START` / `STOP` per subject (with active `●` badges on the Ethogram Pad), automatically closing mutually-exclusive active states when **`Auto-stop Excluded`** is checked.
     - Point behavior keys log instantaneous `POINT` markers on both the video slider, Behavior Log, and Timeline (`Behavior`, `Behavior+Instance`, or `Instance` view).
     - Modifier keys toggle applicable single- or multi-select modifiers, and optional comments attach to the next recorded event.
   - Adjust playback rate (`0.1x`–`4x`) or step `-5s` / `-1s` / `+1s` / `+5s` directly from the transport bar.
3. **Synchronized Secondary Cameras & External Physiological/Hardware Data Streams (`Video Tools -> Synchronized Cameras & Data Streams…`)**:
   - Attach 1..N secondary camera videos (side/bottom/thermal views) with per-camera millisecond `Offset (s)` controls, per-camera Mute/Unmute (`🔇`/`🔊`) + Volume (`0–200%`) synchronized audio mixing, and live dBFS metering so all viewports and audio tracks scrub/play in lockstep with the main canvas.
   - Attach 1..N external CSV/TSV time-series streams (e.g., fiber photometry $\Delta F/F$, heart rate, rotary encoder speed, Bpod analog/TTL traces) with 1-based or named column selection, sandboxed BORIS `converters` (`HHMMSS_2_seconds`, `ISO8601_2_seconds`, safe `INPUT`/`OUTPUT` calibration formulas), baseline subtraction, live playhead readouts, shaded behavior intervals, click/drag scrubbing, and SVG export.
4. **Bidirectional `.boris`, CSV/TSV, Praat TextGrid & Ecosystem Exports**:
   - Import `.boris` project files (preserving multi-player media, offsets, external `plot_data` streams, and sub-frame timestamps with automatic FPS re-indexing on video open), BORIS Tabular CSV/TSVs, BORIS Aggregated CSV/TSVs, or Praat `.TextGrid` files via **`Convert -> Import BORIS Project / Events…`** or `annolid-run boris-import`.
   - Export active schemas, multi-camera/external stream specs, and observations back to `.boris`, BORIS Tabular/Aggregated CSV, **BORIS Binary Table CSV**, **Behatrix Behavioral Sequences (`.txt`/`.csv`)**, **Praat `.TextGrid`**, **SubRip `.srt` subtitles**, **SDIS `.sds` (GSEQ)**, or wide **Synthetic Time Budget CSV** via **`Convert -> Export to BORIS (.boris / CSV)…`**, the Behavior Export dialog, Analysis Studio, or `annolid-run boris-export`.
5. **Batch Event-Log Repair, Time Shift & Find/Replace (`Behavior Log -> Tools ▾`)**:
   - Repair unpaired state events (drop orphan stops, close duplicate/unclosed starts), shift event timestamps by ±seconds, or run batch Find & Replace across behaviors, subjects, modifiers, and comments directly from the Behavior Event Log `Tools ▾` menu or `annolid-run behavior-qc --fix-out`.

## Recommended Operating Loop

1. Define behavior names first (Flags or Timeline).
2. Save once so schema is canonical.
3. Label a short window manually to validate naming.
4. Run agent segment labeling for a larger window.
5. Review timeline quickly by dragging the playhead and correcting edge cases.
6. Export/report once labels are stable.

## Troubleshooting

If a behavior is missing in one panel:

1. Save flags (`Save All`) or re-define it in Timeline.
2. Ensure a project schema is loaded (or created next to the video).
3. Reopen Timeline popup to refresh behavior choices.

If bot labeling says no labels are available:

1. Define behaviors in Flags/Timeline first.
2. Retry with `from defined list`, or pass labels explicitly in the prompt.

If timeline scrubbing does not move frame:

1. Drag from the red marker area near the header.
2. Confirm a video is loaded and frame range is set.
3. Retry after switching focus back to the Timeline panel.

### Resuming agent segment labeling

When you rerun labeling without `overwrite_existing`, Annolid reuses saved
observations that match both the frame range and the subject. Accepted labels
and explicit `no_behavior` observations skip repeat model calls. Unsupported or
`unclassified` responses are retried, since they do not establish that a behavior
was absent. Legacy records without a subject use the requested default subject.

If the existing segment-label JSON cannot be read, labeling stops before changing
the timeline or progress log. Repair the file, or back it up and remove it before
retrying. Use `overwrite_existing` only when you intend to clear existing timeline
behavior data and relabel.
