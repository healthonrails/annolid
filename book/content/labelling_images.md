# Labeling Instances, Keypoints & Zones

Annolid builds on a fast, LabelMe-compatible canvas enhanced with **AI-assisted polygons**, **anatomical keypoints**, **spatial zones**, and **behavior flags**. Everything saves to human-readable JSON so your labels remain portable forever.

## Effortless AI-Assisted Labeling (SAM AI-Polygons)

Instead of tracing 30 polygon vertices by hand, switch to **AI-Polygon** mode and click once or twice on your animal — Annolid's Segment Anything backend snaps a clean contour automatically:

```{figure} ../images/showcase/ai_polygon_sam_demo.gif
---
name: label-ai-polygon-gif
alt: Animated demonstration of clicking points on animals in Annolid to generate SAM AI polygons automatically
width: 92%
---
One-click **AI-Polygon** labeling using Segment Anything inside Annolid: click foreground points to include an object, right-click or use negative prompts to exclude background, and press `Ctrl+Click` to finish and name the label.
```

## What Can You Label?

Because Annolid uses flexible instance shapes plus optional group IDs and metadata, you can annotate:

- **Whole-body animals** (`resident`, `intruder`, `mouse_1`, `mouse_2`, `fly_0`) — polygons or masks
- **Anatomical keypoints** (`nose`, `left_ear`, `right_ear`, `neck`, `left_hip`, `right_hip`, `tail_base`) — linked to an animal via `group_id`
- **Arena objects & landmarks** (`feeder`, `teaball`, `novel_object`, `nest`) — polygons or rectangles
- **Spatial zones** (`left_nest_zone`, `center_arena`, `right_port_zone`) — polygons, rectangles, or circles marked as zones
- **Behavior events** (`investigation`, `mount`, `grooming`, `rearing`, `freezing`) — frame flags or timeline intervals

```{figure} ../images/showcase/mouse083_gui_workspace.png
---
name: label-modern-workspace
alt: Modern Annolid GUI showing resident and intruder polygons, 14 keypoints, Flags dock, and Label Instances dock
width: 96%
---
The Annolid annotation workspace combining whole-body polygons, anatomical keypoints, the active behavior badge (`• investigation`), and synchronized right-hand docks.
```

## Choosing the Right Shape Tool

Picking the right shape upfront keeps your annotations clean and compatible with tracking, pose, and COCO/YOLO export:

| Shape Tool | Shortcut | How to Draw | Best Used For |
| --- | --- | --- | --- |
| **AI-Polygon** | Right-click → `Create AI-Polygon` | Click foreground points (`Shift+Click` to exclude background), then `Ctrl+Left-Click` (`Cmd+Click`) to finish | Fast, tight outlines of animals and irregular arena objects |
| **Polygon** | `Ctrl+N` | Click **at least 3 distinct vertices**; click vertex 1, double-click, or press `Enter` to close | Manual outlines of animals, novel objects, or irregular zones |
| **Rectangle** | `Ctrl+R` | **Two clicks**: click one corner, move the cursor, and click the opposite corner *(not click-and-drag)* | Interaction/contact regions, bounding-box detection datasets, rectangular chambers |
| **Oriented Rectangle** | Edit menu / toolbar | 3 clicks (first edge + perpendicular extent); `Shift+Drag` a corner to rotate | Rotated boxes for elongated animals or oriented objects |
| **Point** | `Ctrl+I` (or Keypoint Sequencer `Ctrl+Shift+K`) | Single click per landmark (`Shift+Click` marks occluded `v=1`) | Anatomical keypoints (`nose`, `ears`, `tail_base`) — never use Polygon mode for single points |
| **Circle** / **Circle (3-Point)** | Edit menu / toolbar | Center + edge click, or 3 circumference clicks | Circular dishes, cylinders, burrow openings, circular zones |
| **Line** / **Line Strip** | Edit menu / toolbar | 2 clicks (Line) or multi-click + `Ctrl+Click` / double-click (Line Strip) | Scale bars, arena dividers, open midline traces |
| **Flags & Timeline** | **Flags** / **Timeline** docks | Toggle checkboxes or mark start/stop intervals | Temporal behavior bouts (`grooming`, `rearing`, `investigation`, `freezing`) |

## Worked Labeling Examples

If you are unsure how to break a behavioral assay into shapes, start from these proven patterns:

### Example 1: Mouse Interacting with an Object

Suppose you want to label a mouse investigating a novel object (such as a block, cup, or teaball):

1. **Use a Polygon (or AI-Polygon)** to outline the mouse (`mouse`).
2. **Use a second Polygon (or AI-Polygon)** to outline the object (`object` or `novel_object`).
3. **Use a Rectangle (`Ctrl+R`)** enclosing the mouse + object contact region to label the interaction (`interaction` or `object_investigation`) on frames where contact occurs.

```text
Non-interacting frame:   mouse (polygon), object (polygon)
Interacting frame:       mouse (polygon), object (polygon), interaction (rectangle)
```

```{tip}
If you also want exact ethogram bout durations or nose-to-object distances, pair your `mouse` and `object` polygons with a `nose` **Point** (`Ctrl+I`) and score temporal bouts in the **Flags** / **Timeline** dock.
```

### Example 2: Multi-Animal Social Assay (Resident–Intruder)

- **Individual tracking (Cutie / SAM3 / DINOv3)**: Outline each animal with a **Polygon** using a distinct identity label (`resident`, `intruder` or `mouse_1`, `mouse_2`), and optionally add a **Rectangle** for spatial contact regions or **Flags / Timeline** bouts for ethograms (`investigation`, `mount`).
- **Multi-animal pose**: Assign a matching numeric `group_id` (for example `1` for `resident`, `2` for `intruder`) to each animal's body polygon and all of its **Point** keypoints (`nose`, `left_ear`, `right_ear`, `tail_base`).
- **General class detector**: If you are training a detector to recognize *any* mouse across new cages, use the shared class label `mouse` on every animal (with distinct `group_id`s).

### Example 3: Spatial Zones & Place Preference

Draw chambers or ports (`left_chamber`, `center`, `right_chamber`) through **Video Tools → Zones** using **Polygon**, **Rectangle**, or **Circle**, and save them once as `<rig>_zones.json`. Zone shapes carry `semantic_type=zone` so Annolid excludes them automatically from COCO/YOLO animal training exports.

## Step-by-Step: Label Your First Seed Frame

1. **Open your video** (`File → Open Video`) — or click **`Open Dir`** if you extracted images beforehand.
2. **Navigate to a clean seed frame** where all animals and objects of interest are clearly separated and unoccluded.
3. **Create a shape** using the toolbar or right-click canvas menu:
   - **`Create AI-Polygon`** *(fastest)*: click inside the animal; hold **`Ctrl` (macOS `Cmd`) + Left-Click** to finish the polygon and name it.
   - **`Create Polygons`**: click around the outline manually and close the loop on the first vertex.
   - **`Create Point`** (right-click → `Create Point` or Keypoint Sequencer): place named body-part keypoints.
   - **`Create Rectangle` / `Create Circle` / `Create Line`**: draw boxes, circular zones, or calibration lines.
4. **Edit or refine anytime**: click **`Edit Polygons`** to drag vertices, press `Delete` to remove a selected shape, or **`Ctrl+Z`** to undo.
5. **Save your seed frame** with **`Ctrl+S`** (`Cmd+S` on macOS). Annolid saves `<video_stem>/<video_stem>_#########.json` (plus a PNG snapshot for reference frames).

```{figure} ../images/labelling_0.png
---
name: label-classic-zones
alt: Example of labeled animal instances and arena zones inside Annolid
width: 85%
---
Cleanly separated instance and zone polygons make downstream tracking and place-preference analysis straightforward.
```

```{tip}
**Keyboard shortcuts that save hours:**
- `Ctrl+S` (`Cmd+S`): Save current frame
- `Ctrl+Z` / `Ctrl+Shift+Z`: Undo / Redo polygon edits
- `D` / `A` (or Left/Right arrows): Next / Previous frame
- `Scroll wheel` / `Ctrl+0`: Zoom in/out and fit to window
```

## Naming Rule: Individual Tracking vs. Class Generalization

How you name your labels tells Annolid whether to preserve individual identities or generalize across animals:

| Your Goal | How to Name Labels | Example |
| --- | --- | --- |
| **Track specific individuals** across frames (multi-animal identity) | Give each animal its own unique label | `resident`, `intruder` or `vole_1`, `vole_2` |
| **Train a general detector** that recognizes *any* animal of that type across new videos | Use the same shared class label for all animals of that class | `mouse`, `vole`, `fly` |
| **Combine body polygons + keypoints** | Group keypoints with their animal's `group_id` or prefix | `resident` + `resident_nose`, `resident_tail_base` |

```{warning}
If you manually edit a saved `labels.txt` file outside Annolid, keep the first two header lines (`__ignore__` and `_background_`) intact if they are present.
```

## Common Pitfalls & Export Gotchas

Avoid these frequent mistakes before running tracking or exporting to COCO/YOLO:

1. **Triple-clicking in Polygon mode thinking it creates a point**:
   - Rapidly clicking in **Polygon** mode (`Ctrl+N`) looks like a dot on screen, but in legacy LabelMe it creates a degenerate **1- or 2-point polygon**. External `labelme2coco` scripts fail on export because COCO polygons require **at least 3 vertices (6 coordinates)** and non-zero area.
   - **Fix**: Always switch to **Point** mode (`Ctrl+I`) for single-point landmarks/keypoints. Annolid's canvas prevents closing a polygon with fewer than **3 distinct vertices** (press `Backspace`/`Delete` to remove the last vertex or `Esc` to cancel an unfinished shape), and Annolid's built-in `labelme2coco` converter logs a warning and skips legacy `< 3`-vertex polygons rather than crashing—review export logs and fix any flagged JSONs so annotations are not omitted.
2. **Clicking and dragging to draw a Rectangle**:
   - **Rectangle** (`Ctrl+R`) uses **two separate clicks** (click corner 1, move the mouse, click opposite corner 2)—not click-and-drag. Clicking twice in the same place creates a zero-area box.
3. **Using too few or too many polygon vertices**:
   - Fewer than 3 vertices is invalid, while tracing 100+ vertices slows editing and bloats JSON files. Aim for roughly **8–25 vertices** around curved silhouettes, or use **AI-Polygon**.
4. **Inconsistent label spelling or capitalization**:
   - Mixing `mouse_1`, `Mouse_1`, and `mouse 1` splits one target into three separate classes in COCO, YOLO, and CSV exports. Define canonical names once in `project.annolid.json` or `labels.txt` and pick them from the **Labels** list.
5. **Picking an occluded or touching seed frame**:
   - Starting tracking on a frame where two animals overlap can merge masks and trigger immediate ID swaps. Pick a frame where subjects are clearly separated.
6. **Forgetting `group_id` on multi-animal keypoints**:
   - In COCO keypoints export, ungrouped `point` shapes without a `group_id` (or `<instance>:` prefix) merge into a single default instance per frame. Assign the same `group_id` to an animal's body polygon and its keypoints (or use the **Keypoint Sequencer**).
7. **Drawing zones as regular shapes**:
   - Regular polygons are exported as trainable object classes. Use **Video Tools → Zones** so arena regions carry `semantic_type=zone` and stay excluded from training exports.

For the full reference checklist and COCO/YOLO pre-export checks, see the [Labeling Guide](https://annolid.com/portal/labeling_guide/) on the Docs Portal and [Data Formats & COCO / YOLO / NDJSON Cookbook](../tutorials/COCO_and_data_formats.md).

## How Many Frames Should You Label?

- **For Cutie, SAM3, INSID3, or DINOv3 Keypoints (training-free):** Start with **just 1 clean frame**! Only label extra correction frames later if an occlusion causes drift.
- **For custom YOLO11 / YOLO26 training:** Start with **20–50 diverse frames** (using the `Small Lab Dataset` preset), evaluate on a test clip, and expand toward **100–150 frames** only where errors remain.

```{figure} ../images/labelling_1.png
---
name: label-accuracy-curve
alt: Illustration of segmentation accuracy improving as more labeled frames are added
width: 72%
---
Even a small set of diverse seed frames goes a long way when paired with human-in-the-loop correction.
```

## Video Tutorials

### Labeling zones & saving labels in Annolid

<div class="video_container">
  <iframe src="https://www.youtube.com/embed/pb8X4bqLRZ0" title="Labeling zones and saving labels in Annolid" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
</div>

### Annotating instances step by step

<div class="video_container">
  <iframe src="https://www.youtube.com/embed/zX8cUImRI_s" title="Annotating instances step by step in Annolid" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" allowfullscreen></iframe>
</div>

### Multi-animal tracking & re-identification example

*Video courtesy of Lindsay Sailer and Alex Ophir.*

<div class="video_container">
  <iframe src="https://drive.google.com/file/d/1uw_0JO_rB6Adq7YEHrapzDdGEOPxsmhC/preview" title="Multi-animal re-identification example" allowfullscreen></iframe>
</div>

Next: see how [AI point prompts and text prompts work under the hood](labeling_instances_under_the_hood.md), or jump straight into [Tracking with Cutie](tracking_with_Cutie.md).
