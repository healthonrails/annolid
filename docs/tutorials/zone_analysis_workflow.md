# Zone Analysis Workflow

Use Annolid's zone tools when you need chamber, doorway, barrier-edge, or custom region analysis on a loaded video frame.

This workflow is designed for studies where the same saved zones may be reused across multiple videos or assay phases, but the interpretation changes by profile.

## Visual Tour

![Annolid main workspace](../imgs/annolid_ui.png)

The Zone Dock lives in the main Annolid workspace. Load your video, then open it from **Video Tools** so you can draw directly on the current frame.

![Annolid workflow overview](../imgs/annolid_workflow.png)

The overall flow is:

```mermaid
flowchart LR
  A["Load video"] --> B["Open Zones Dock"]
  B --> C["Draw or generate zones"]
  C --> D["Save zone JSON"]
  D --> E["Open Zone Analysis"]
  E --> F["Choose profile"]
  F --> G["Export CSV/Markdown summaries"]
```

## What You Get

Annolid supports these related outputs:

- **Legacy place-preference CSV**
  - Keeps the historical one-column-per-zone export.
  - Useful if you already have downstream scripts built around the old format.
- **Generic zone metrics CSV**
  - Adds occupancy, dwell time, entry counts, transition counts, and barrier-adjacent time.
  - Works with any valid saved zone set.
- **Zone-corrected tracked CSV**
  - Applies a zone occupancy policy without moving centroids or rewriting JSON.
  - Writes an audit CSV describing every changed zone membership row.
- **Assay summary Markdown + CSV**
  - Explains which zones were used.
  - Shows which phase rules were applied.
  - Lists the metrics that were computed.

## Step 1: Open the Live Frame

1. Start Annolid and load the video you want to annotate.
2. Move to the frame that best represents the arena layout.
3. Draw shapes directly on canvas and mark them as zones in the label popup using **Zone type**.
4. Optional: open **Video Tools → Zones** for presets, inventory management, and zone JSON save/load.

Zone authoring uses the current Annolid canvas. You draw directly on the loaded video frame, not in a separate blank editor.

## Step 2: Create a Zone Layout

You can either:

- draw zones manually with the polygon, rectangle, or circle tools, or
- pick a paradigm in **Quick Start** (**3x3 Chamber Layout**, **3x3 Social Door Layout**, **Open Field (OFT)**, **Elevated Plus Maze (EPM)**, **Three-Chamber Social**, **Novel Object Recognition (NOR)**, **Y-Maze**, **Morris Water Maze**, or **Light-Dark Box**) and click **Generate Preset**.

The chamber preset is a fast starting point for common chamber arenas. It creates nine editable chamber shapes on the current frame. The social-door preset creates eight rover-side approach zones around the mesh doors. After generation, you can still drag, resize, rename, recolor, or delete individual zones.

### What the 3x3 preset looks like

The preset is meant to be a starting point, not a locked template:

- all nine chambers are editable,
- chamber names are just defaults,
- blocked and open passages should still be labeled explicitly,
- the preset is saved as ordinary shapes, so you can keep refining it manually.

### Recommended For Chamber Assays

For a chamber-based vole assay:

- use **3x3 Chamber Layout** as the starting point,
- rename chambers to match the experimental setup,
- mark blocked passageways or barrier-edge regions explicitly,
- keep one zone file per video unless the arena geometry is guaranteed to be identical.

## Step 3: Tag the Zones

Each saved zone shape should carry explicit semantics:

- `zone_kind`
- `zone_group`
- `phase`
- `occupant_role`
- `access_state`

For example:

- chamber zones: `zone_kind=chamber`
- blocked areas: `access_state=blocked`
- open areas: `access_state=open`
- phase-specific layouts: `phase=phase_1` or `phase=phase_2`
- connecting tubes (neutral transit): `zone_kind=connector_tube` and/or `occupant_role=neutral`

Use the Zone Details defaults to prefill classification metadata, then classify selected canvas shapes as zones so you do not need to hand-edit JSON.
Use `zone_group` to identify mutually exclusive zones within the same scoring
concept. For example, chambers should usually share `zone_group=chamber`; a
tether reach area can use `zone_group=tether` even when it overlaps chamber
geometry.

## Step 4: Save the Zone File

Click **Save Zone JSON** in the Zone Dock.

Recommended naming:

- `video_stem_zones.json`

Annolid keeps the zone file in LabelMe-compatible JSON so it can be reloaded later and edited on the live canvas.

The Zone Studio dock organizes authoring into four tabs:

- **Define Zones**
  - review the current frame, target JSON path, live zone health checks, and every zone on the canvas
  - upgrade legacy keyword-detected zones with **Promote Keyword Zones** or toggle canvas zone visibility
- **Zone Details**
  - edit the selected zone label, description, kind, group, phase, occupant role, access state, tags, and barrier-adjacent / neutral-transit / social flags
  - reuse a tuned zone as the default template for the next zones you draw, persist custom colors, or **Unmark Zone** without deleting the shape
- **Zone Policies**
  - define, pick canvas zones for, edit in place, and save instance-specific zone occupancy rules (`force_one`, `preserve_if_inside`, `allow_only`, `prefer`, `force_all`, `deny`)
- **Metrics**
  - preview zone area, perimeter, centroid, assay profile compatibility, and downstream metrics before launching Zone Analysis Studio

## Step 5: Run Zone Analysis

Open **Video Tools → Zone Analysis**.
If a video is already open in Annolid, the dialog now pre-fills the current video path, FPS, and a best-match zone JSON candidate.
If you saved a policy from the Zone Dock, the policy path is also carried into
the analysis dialog.

Pick the assay profile:

- **Generic** for a profile-neutral analysis
- **Phase 1** when you want access rules to reflect the partially blocked chamber layout
- **Phase 2** when all chambers and passageways should be treated as available

Then choose one of the outputs:

- use **Output Mode** plus **Run Selected Export** for a guided single-action workflow.
- use **Scoring & Export Options** to choose an anatomical **Anchor body part** (such as `nose`), set a **Min body overlap** threshold (for example `0.50` in EPM assays), or check **Also export Behavior Events CSV**.
- use **Set Mode** to jump quickly between export types.
- use **Use Open Video**, **Auto** (next to Zone JSON and Zone policy), or **Edit Zones…** to stay synchronized with the open session.
- watch the status line and busy progress indicator for run state (`running`, `saved`, or `failed`), then inspect both the **Table Preview** and **Report Preview** tabs.

- **Export Legacy CSV**
  - Historical format, one column per zone.
- **Export Zone Metrics**
  - Generic metrics CSV with occupancy, dwell, entries, transitions, barrier-adjacent counts, and aggregate chamber/stim/neutral-transit metrics.
- **Export Assay Summary**
  - Markdown report plus CSV metrics that explain the zones, phase rules, and metrics in plain language.

### How to choose the profile

```mermaid
flowchart TD
  A["Do you need the old zone CSV?"] -->|Yes| B["Export Legacy CSV"]
  A -->|No| C["Do you want a profile-aware summary?"]
  C -->|Yes| D["Choose Phase 1 or Phase 2"]
  C -->|No| E["Use Generic"]
```

- Use **Generic** when you want the raw zone set without phase filtering.
- Use **Zone-Corrected Tracked CSV** when camera projection or transparent-wall overlap requires known-prior zone scoring.
- Use **Phase 1** when some chambers or connections are blocked by mesh.
- Use **Phase 2** when the arena is fully open.
- Use **Export Assay Summary** when you want a report that explains the chosen zones and phase rules in plain language.
- Use **Export Social Summary** when you want latency to first social-zone entry, rover-side door proximity, and pairwise centroid distance for tracked voles.

## What The Metrics Mean

- **Occupancy**: how many frames the instance was inside a zone
- **Dwell time**: contiguous frames spent in a zone before leaving it
- **Entry count**: how many times the instance entered a zone
- **Transition count**: how many times the instance moved from one zone to another
- **Barrier-adjacent time**: frames spent in zones marked as barrier-edge or similar access-control regions
- **Latency**: the first frame or timestamp at which a vole enters a zone; if you do not set a reference frame, the social summary uses the first analyzed frame as the reference point

For tube-heavy arenas, social summaries exclude neutral connector/tube zones by default. If you want one included, tag it as social or set `include_in_social=true` in the zone flags.

## Phase 1 vs Phase 2

Use the same saved zone file for both phases if the physical layout is shared.

- **Phase 1**
  - some chambers or passageways may be blocked by mesh
  - summaries focus on the zones that are accessible in the partial-access condition
- **Phase 2**
  - all chambers and passageways are treated as open
  - summaries reflect direct interactions across the full arena

The assay summary report lists the selected profile, the included zones, the blocked zones, and the computed metrics so the output is self-documenting.

## Zone Occupancy Policy Example

Use a policy when an instance has a known legal zone that should override
ambiguous centroid-based zone membership. The policy changes only zone columns in
the exported CSV; raw centroid coordinates and JSON annotations remain unchanged.

```json
{
  "instance_policies": [
    {
      "instance_name": "stim_D",
      "rules": [
        {
          "name": "stim_D_always_chamber_D",
          "zone_group": "chamber",
          "mode": "force_one",
          "zone": "chamber_D"
        },
        {
          "name": "stim_D_tether_raw_membership",
          "zone_group": "tether",
          "mode": "preserve_if_inside",
          "allowed_zones": ["tether_D"]
        }
      ]
    }
  ]
}
```

For overlapping zones, assign separate groups such as `chamber` and `tether` so
Annolid can correct chamber occupancy without erasing valid tether occupancy.
The same policy can be built from **Video Tools → Zones → Zone Policies**:
choose the instance, group, mode, and zone labels, then save the policy JSON.

## Practical Workflow for Vole Assays

1. Load the phase video.
2. Open the Zone Dock.
3. Generate the 3x3 preset.
   - Use **3x3 Chamber Layout** for chamber occupancy.
   - Use **3x3 Social Door Layout** for rover-side approach zones.
4. Rename the zones to match the arena map.
5. Mark blocked or open passageways explicitly.
6. Save the zone JSON next to the video.
7. Run Zone Analysis and select the correct assay profile.
8. Export the assay summary or social summary for review and sharing.

## Example Assay Summary Output

The assay summary file is designed to be readable without opening the GUI:

- the header states which profile was used,
- the phase rules section explains what counts as accessible,
- the zone coverage section shows which zones were included and excluded,
- the metrics section lists the computed outputs,
- the social summary lists the latency reference frame and the anchor source used for each vole,
- the CSV companion uses the same metadata contract so scripts can parse it reliably.

## Tips

- Keep one local zone JSON per video by default.
- Reuse a shared layout template only as a starting point.
- Recheck the saved zones after crop or resolution changes.
- If you see unexpected zone results, confirm the correct assay profile was selected before exporting.
