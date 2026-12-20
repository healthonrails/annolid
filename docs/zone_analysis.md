# Zone Analysis Reference

This page describes the current zone-analysis contract used by Annolid's GUI and post-processing tools.

## Saved Zone Contract

New zone shapes should include explicit metadata:

- `semantic_type=zone`
- `zone_kind`
- `zone_group`
- `phase`
- `occupant_role`
- `access_state`

Polygon, rectangle, and 2-point LabelMe `circle` (`[center, circumference_point]`) zone shapes are all supported seamlessly across geometric occupancy, visit dwell (`mean_visit_seconds__<zone>`, `max_visit_seconds__<zone>`), and signed boundary-distance calculations. You can also run headless zone exports via `annolid-run zone-analysis <video_or_csv> --zone-file <zones.json> [--anchor-part nose] [--min-body-overlap 0.5] [--events-csv zone_visits.csv]`.

For three-chamber social setups, mark connecting tubes as neutral transit with either:

- `zone_kind=connector_tube`, or
- `occupant_role=neutral`, or
- `flags.neutral_zone=true`.

Legacy zone JSON files are still accepted when they use bounded compatibility hints, but explicit metadata is the preferred contract for new projects.

## Worked Visual Example (`mouse083_task1_annotator1`)

The example below defines three equal-height arena zones (`left_nest_zone`, `center_arena`, and `right_port_zone`) on the `mouse083_task1_annotator1` home-cage recording and scores occupancy and entry counts with `annolid-run zone-analysis`:

![Spatial zone polygons overlaid on mouse083_task1_annotator1 alongside computed zone occupancy durations and entry counts](imgs/showcase/mouse083_zone_analysis.png)

See the [Resident-Intruder End-to-End Walkthrough](tutorials/mouse083_resident_intruder_showcase.md#5-spatial-zone-place-preference-analysis) for the complete command, occupancy table, and live HTML5 report.

## Supported Outputs

### Legacy Place-Preference CSV

This is the historical output. It keeps one column per zone and is useful when you need compatibility with older scripts.

### Generic Zone Metrics CSV

This output adds:

- occupancy frames and seconds
- dwell frames and seconds
- entry counts
- aggregate chamber occupancy/entries (`all_chambers`, `stim_chambers`)
- aggregate neutral-transit occupancy/entries (`neutral_transit_zones`)
- transition counts
- barrier-adjacent frames and seconds
- outside-zone counts

If a `*_tracked.csv` file already contains zone columns, Annolid uses those
explicit membership columns for occupancy scoring. Otherwise it falls back to
centroid-in-zone geometry.

### Zone-Corrected Tracked CSV

This output applies an optional zone occupancy policy and writes a corrected CSV
without changing frame JSON files or centroid coordinates. It is intended for
camera-projection cases where a known prior constrains an animal to a legal
zone even when the raw centroid crosses a simple boundary.

Outputs:

- `session_tracked_zone_corrected.csv`
- `session_tracked_zone_corrected_audit.csv`

The audit CSV records the frame, instance, rule name, raw membership, corrected
membership, and changed zone columns.

### Assay Summary Markdown + CSV

This output explains:

- which zones were included
- which zones were excluded
- which zones were accessible or blocked
- which phase profile was used
- which metrics were computed

### Social Summary Markdown + CSV

This output is intended for social-approach assays and adds:

- latency to first enter each social zone
- zone dwell and occupancy using the rover-side social zones
- door proximity based on the selected anchor point
- pairwise centroid proximity across tracked voles
- the anchor source used for each instance

Neutral connector/tube zones are excluded from social scoring by default unless you explicitly opt in with social tags or `include_in_social=true`.

Latency is measured from the first analyzed frame unless you supply an explicit reference frame in the Zone Analysis dialog.

## Available Assay Profiles

- **Generic** (`generic`) — Analyze every explicit zone without profile-specific access filtering.
- **Phase 1 / Phase 2** (`phase_1`, `phase_2`) — Partially blocked vs. fully open multi-chamber layouts.
- **Open Field (OFT)** (`open_field` / `oft`) — Computes center vs. periphery time %, Thigmotaxis Index, center entries, and first-center latency.
- **Elevated Plus Maze (EPM)** (`elevated_plus_maze` / `epm`) — Computes open-arm time %, open-arm entry %, closed-arm metrics, and the composite EPM Anxiety Index (also supports `min_body_overlap_fraction` to exclude head-poke false entries).
- **Three-Chamber Social** (`three_chamber_social` / `3_chamber`) — Computes left/right/center chamber occupancy, stimulus cup dwell, and Sociability Preference Index.
- **Novel Object Recognition (NOR)** (`novel_object_recognition` / `nor`) — Computes novel vs. familiar exploration time, Discrimination Index `(T_novel - T_familiar) / (T_novel + T_familiar)`, and Preference %.
- **Y-Maze** (`y_maze` / `ymaze`) — Computes total arm entries, valid triplets, and Spontaneous Alternation % (`ABC` triplets / `(entries - 2)`).
- **Morris Water Maze** (`morris_water_maze` / `mwm`) — Computes target quadrant %, platform annulus crossings, and escape latency.
- **Barnes Maze** (`barnes_maze` / `barnes`) — Computes target escape-hole primary latency, primary errors before first target visit, total decoy errors, and target quadrant %.
- **Light-Dark Box** (`light_dark_box` / `light_dark`) — Computes light vs. dark occupancy %, light entries, and latency to first light entry.
- **Conditioned Place Preference (CPP / RTPP)** (`conditioned_place_preference` / `cpp` / `rtpp`) — Computes paired vs. unpaired chamber dwell, neutral transit time, preference score (`T_paired - T_unpaired`), and Preference Index.
- **Warm Spot Test (WST)** (`warm_spot_test` / `wst`) — Computes heated corner occupancy, warm-spot %, entries, and first warm-spot latency (plus multi-animal solo vs. contested occupancy and directed displacements via `analyze_contested_zones`).
- **Tube Test** (`tube_test` / `tube`) — Computes left/right tube half dwell, centerline crossings, first center contact latency, and exit/retreat entries.
- **Food Pellet Competition Test (FPCT)** (`food_pellet_competition` / `fpct`) — Computes side-view food-trough latency, movable-block track dwell, and left/right chamber occupancy (supports `all_paws_inside` multi-keypoint entry triggers via `compute_multi_keypoint_entry_events`).

The same saved zone file can produce different summaries by changing the selected profile.

## Arena Presets

The Zone Dock includes one-click editable presets for standard behavioral paradigms:

- **3x3 Chamber Layout** & **3x3 Social Door Layout**
- **Open Field (OFT)** (periphery, inner 50%-area center, 4 corners)
- **Elevated Plus Maze (EPM)** (2 open arms, 2 closed arms, center platform)
- **Three-Chamber Social** (3 chambers, 2 circular cup interaction rings, 2 doorways)
- **Novel Object Recognition (NOR)** (arena floor, novel/familiar objects, concentric interaction rings)
- **Y-Maze (3 Arms)** (3 radiating arms + center hub)
- **Morris Water Maze** (4 quadrants + target platform circle)
- **Barnes Maze (12 Holes)** (4 quadrants + 1 target escape hole + 11 peripheral decoy holes)
- **Light-Dark Box** (illuminated chamber, dark chamber, transition doorway)
- **Conditioned Place Preference (CPP)** (paired chamber, neutral center, unpaired chamber, 2 doorways)
- **Warm Spot Test (WST)** (cold arena floor, heated corner pad, concentric approach zone)
- **Tube Test (Dominance)** (narrow corridor with left/right halves, center contact zone, and exits)
- **Food Pellet Competition (FPCT)** (side-view narrow chamber with left/right gates, movable-block track, and central food trough)

You can still:

- rename chambers,
- recolor them,
- move or resize them,
- or delete shapes you do not need.

## Recommended File Layout

- Video: `session.mp4`
- Zone JSON: `session_zones.json`
- Zone occupancy policy JSON: `session_zones_policy.json`
- Generic metrics CSV: `session_zone_metrics.csv`
- Zone-corrected tracked CSV: `session_tracked_zone_corrected.csv`
- Zone-corrected audit CSV: `session_tracked_zone_corrected_audit.csv`
- Assay summary Markdown: `session_phase_1_assay_summary.md`
- Assay summary CSV: `session_phase_1_assay_summary.csv`
- Social summary Markdown: `session_generic_social_summary.md`
- Social summary CSV: `session_generic_social_summary.csv`
- Pairwise centroid CSV: `session_generic_social_summary_pairwise.csv`

## GUI Entry Points

- **Video Tools → Zones…** (Zone Studio dock)
  - open the Zone Studio dock to manage, validate, and edit zones on the live frame
  - zone shapes can also be created directly on canvas; while Zone Studio is open, newly drawn zones inherit **Defaults for New Zones** (kind, phase, role, access, group, tags, barrier flag)
  - use the **Define Zones** tab to review frame context, run live zone health checks (duplicate labels, zero-area shapes, keyword-only zones, unknown policy targets), promote keyword zones in one click, or toggle zone visibility
  - use the **Zone Details** tab to edit the selected zone label, description, kind (including `connector_tube` and `tether`), group, phase, occupant role, access state, tags, barrier-adjacent / neutral-transit / include-in-social flags, persistent custom color (**Recolor** / **Reset Color**), or **Unmark Zone**
  - use the **Zone Policies** tab to build, pick canvas zones for, edit in place, and save known-prior occupancy rules for tracked instances
  - use the **Metrics** tab to preview zone area, perimeter, centroid (with calibrated `cm`/`cm²` when spatial calibration is active), assay profile compatibility, and downstream metric impact before launching Zone Analysis Studio
- **Analysis → Zone Analysis** (Zone Analysis Studio)
  - select session inputs (video, zone JSON with live zone summary, policy JSON with **Auto** detection, FPS, optional latency reference)
  - optionally configure **Anchor body part**, **Min body overlap** (e.g. `0.50` for EPM head-poke exclusion), and **Also export Behavior Events CSV**
  - choose an assay profile and output mode from one dialog, preview both the tabular CSV and rendered Markdown summary report, or click **Edit Zones…** to jump back to Zone Studio

## Zone Occupancy Policies

A zone occupancy policy changes only zone membership columns for analysis. It
does not move centroids and does not rewrite LabelMe JSON.

Example:

```json
{
  "instance_policies": [
    {
      "instance_name": "stim_D",
      "rules": [
        {
          "name": "stim_D_legal_chamber",
          "zone_group": "chamber",
          "mode": "force_one",
          "zone": "chamber_D"
        },
        {
          "name": "stim_D_tether_membership",
          "zone_group": "tether",
          "mode": "preserve_if_inside",
          "allowed_zones": ["tether_D"]
        }
      ]
    }
  ]
}
```

Supported rule modes:

- `force_one`: set exactly one zone in a group to `1` and the other group zones to `0`.
- `force_all`: set listed zones to `1`.
- `deny`: set listed zones to `0`.
- `allow_only`: clear all zones in the group except the listed zones.
- `preserve_if_inside`: keep raw membership for listed zones and clear other zones in the group.
- `prefer`: when several zones in a group are active, keep the first active preferred zone.

Use `zone_group` metadata on zone shapes when overlapping zones represent
different concepts. For example, chamber zones can use group `chamber`, while
tether-reach zones can use group `tether`; this allows the same frame to count
as both `chamber_D` and `tether_D` when that is the intended scoring rule.

You can author these policy files from **Video Tools → Zones → Zone Policies**.
The dock writes the same JSON structure shown above, so users do not need to
hand-edit policy files for common force, allow, prefer, and deny rules.
