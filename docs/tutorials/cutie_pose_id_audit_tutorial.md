# Step-by-Step Tutorial: Cutie Mask-Guided Pose ID Auto-Correction & Minimal-Effort Audit

This hands-on tutorial walks you through using **Cutie tracked whole-animal instance masks** to automatically fix multi-animal pose identity switches and chimera skeletons while compressing human proofreading down to a handful of key-frame decisions.

By the end of this walkthrough you will be able to:

1. Generate a realistic 60-frame multi-animal demo session offline (no GPU, video, or PyTorch needed) combining LabelMe JSONs and an `AnnotationStore` NDJSON sidecar.
2. Run a non-mutating **dry-run audit** from the CLI (`annolid-run correct-pose-ids`) and interpret `auto_handled_pct`, `review_burden_pct`, and `review_compression_ratio`.
3. Triage only the flagged **Audit Spans** in the desktop GUI (`Analysis → Cutie Mask → Pose ID Audit…` or **Pose Estimation Workbench → Tab 7**) with live **Before vs. After** overlays and one-click **Rescue Chimera (`C`)**.
4. Auto-correct external **DeepLabCut (`.csv`/`.h5`)**, **SLEAP (`.slp`/`.analysis.h5`)**, or **COCO** multi-animal pose files using Cutie `*_tracking.csv` files containing **COCO RLE masks** (including concave interlocking postures).
5. Handle Cutie glitches safely (`Swap forward`, `Revert`, 3+ animal `Override`, and chimera collision guards), pause/resume audits with `cutie_pose_id_audit_state.json`, and enforce `--strict` QC gates in batch lab pipelines.

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>Zero GPU / PyTorch</strong>
    <span>Runs on pure CPU in lean <code>annolid[gui]</code></span>
  </div>
  <div class="ann-stat">
    <strong>91.7% → 100%</strong>
    <span>Auto-handled frames after 3 span clicks</span>
  </div>
  <div class="ann-stat">
    <strong>20×–30×</strong>
    <span>Frame-to-decision review compression</span>
  </div>
  <div class="ann-stat">
    <strong>Exact RLE &amp; Safe Rescue</strong>
    <span>Pure-NumPy COCO RLE + collision-guarded chimeras</span>
  </div>
</div>

For the complete architecture, scoring formulas, issue code dictionary, and Python/CLI API reference, see [Cutie Mask-Guided Pose ID Audit](../cutie_pose_id_audit.md).

![Animated Before vs. After Cutie mask-guided pose ID auto-correction with live tier timeline](../imgs/cutie_pose_id_audit/cutie_pose_id_audit_demo.gif)
*Preview of the Cutie mask-guided workflow: raw multi-mouse pose IDs swap after a crossing (left) while Cutie tracked masks auto-correct clean frames (`96.7%` auto-handled) and isolate only the overlap huddle, chimera frame, and Cutie recovery warning into 3 ranked spans (`40.0×` review compression).*

---

## Prerequisites

- **Annolid installed** in a virtual environment (`.venv`). See [Installation](../installation.md).
- Lean `annolid[gui]` is sufficient for the entire workflow — no GPU, PyTorch, `shapely`, or `pycocotools` is required for mask-guided pose ID correction, COCO RLE decoding, CLI auditing, or GUI review.
- **When working on real lab data:** you need (a) Cutie tracked whole-animal masks (a LabelMe / `AnnotationStore` folder or `*_tracking.csv`) and (b) multi-animal pose keypoints (either co-located in the same folder, or in a separate LabelMe, DeepLabCut, SLEAP, COCO, or tracking CSV file).

!!! tip "Start with the 2-second offline demo"
    Step 1 creates a self-contained 60-frame synthetic 2-mouse session in `/tmp/cutie_pose_audit_demo` containing every realistic failure mode you encounter in behavioral videos (a long pose ID switch, a close-contact overlap huddle, a mutual-swap chimera frame, and a Cutie fallback recovery frame). Run it once and practice both the CLI and GUI loops immediately.

---

## Step 1: Generate the 60-Frame Offline Demo Session

Save and run this short Python script to build a realistic two-mouse session stored across **both** per-frame LabelMe `.json` files (frames `0–29`) and an `AnnotationStore` NDJSON sidecar (frames `30–59`), mirroring how Annolid stores real tracked videos:

```python
import json
import math
import shutil
from pathlib import Path

from annolid.annotation.pose_interop.labelme import build_labelme_point_shape
from annolid.annotation.pose_schema import PoseSchema
from annolid.utils.annotation_store import AnnotationStore

demo_dir = Path("/tmp/cutie_pose_audit_demo")
if demo_dir.exists():
    shutil.rmtree(demo_dir)
demo_dir.mkdir(parents=True)

# 1. Save a 5-keypoint mouse PoseSchema so skeleton edges draw automatically
schema = PoseSchema(
    keypoints=["nose", "left_ear", "right_ear", "centroid", "tail_base"],
    edges=[
        ("nose", "left_ear"),
        ("nose", "right_ear"),
        ("nose", "centroid"),
        ("centroid", "tail_base"),
    ],
    instances=["mouse_1", "mouse_2"],
)
schema.save(demo_dir / "pose_schema.json")


def oval_poly(cx: float, cy: float, rx: float = 52.0, ry: float = 24.0):
    return [
        [
            round(cx + rx * math.cos(2.0 * math.pi * k / 18), 1),
            round(cy + ry * math.sin(2.0 * math.pi * k / 18), 1),
        ]
        for k in range(18)
    ]


def cutie_mask(label: str, cx: float, cy: float, gid: int, note: str = "") -> dict:
    other = {"annotation_source": "cutie_vos", "cx": cx, "cy": cy}
    desc = f"motion_index: 1.0; note: {note}" if note else "motion_index: 1.0"
    if note:
        other["note"] = note
    return {
        "label": label,
        "shape_type": "polygon",
        "points": oval_poly(cx, cy),
        "group_id": gid,
        "flags": {},
        "description": desc,
        "other_data": other,
    }


def mouse_pose(cx: float, cy: float, inst: str, gid: int, tail_xy=None, ear_xy=None):
    coords = {
        "nose": (cx + 38.0, cy),
        "left_ear": (cx + 20.0, cy - 11.0),
        "right_ear": ear_xy if ear_xy else (cx + 20.0, cy + 11.0),
        "centroid": (cx - 2.0, cy),
        "tail_base": tail_xy if tail_xy else (cx - 38.0, cy),
    }
    return [
        build_labelme_point_shape(
            keypoint_label=kp,
            x=kx,
            y=ky,
            instance_label=inst,
            group_id=gid,
            score=0.94,
            is_predicted=True,
        )
        for kp, (kx, ky) in coords.items()
    ]


store = AnnotationStore(demo_dir / "trial_annotations.ndjson")

# Build 60 frames with 4 realistic multi-animal events:
# - Frames 0..17:  Clean separated mice (mouse_1 top lane, mouse_2 bottom lane)
# - Frames 18..20: Close-contact overlapping huddle (3 frames -> 1 AuditSpan)
# - Frames 21..59: Pose tracker permanently swapped mouse_1 <-> mouse_2 after the huddle!
# - Frame 32:      Mutual-swap chimera pose (right_ear & tail_base crossed between mice)
# - Frame 46:      Cutie mask carries a fallback recovery note (guard against Cutie glitch)
for f in range(60):
    x = 120.0 + (f % 16) * 5.0
    if 18 <= f <= 20:
        shapes = [
            cutie_mask("mouse_1", 155.0, 96.0, 1),
            cutie_mask("mouse_2", 165.0, 104.0, 2),
            *mouse_pose(157.0, 98.0, "mouse_2", 2),
            *mouse_pose(163.0, 102.0, "mouse_1", 1),
        ]
    elif f == 32:
        shapes = [
            cutie_mask("mouse_1", 150.0, 52.0, 1),
            cutie_mask("mouse_2", 150.0, 148.0, 2),
            *mouse_pose(
                150.0, 52.0, "mouse_2", 2, tail_xy=(112.0, 148.0), ear_xy=(170.0, 159.0)
            ),
            *mouse_pose(
                150.0, 148.0, "mouse_1", 1, tail_xy=(112.0, 52.0), ear_xy=(170.0, 63.0)
            ),
        ]
    elif f == 46:
        shapes = [
            cutie_mask("mouse_1", 150.0, 52.0, 1, note="fallback_previous_mask"),
            cutie_mask("mouse_2", 150.0, 148.0, 2),
            *mouse_pose(150.0, 52.0, "mouse_2", 2),
            *mouse_pose(150.0, 148.0, "mouse_1", 1),
        ]
    else:
        swapped = f >= 21
        shapes = [
            cutie_mask("mouse_1", x, 52.0, 1),
            cutie_mask("mouse_2", x, 148.0, 2),
            *mouse_pose(x, 52.0, "mouse_2" if swapped else "mouse_1", 2 if swapped else 1),
            *mouse_pose(x, 148.0, "mouse_1" if swapped else "mouse_2", 1 if swapped else 2),
        ]

    payload = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": f"trial_{f:09d}.png",
        "imageData": None,
        "imageWidth": 320,
        "imageHeight": 200,
    }
    if f < 30:
        (demo_dir / f"trial_{f:09d}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    else:
        store.put_frame(f, payload)

print(f"Created 60-frame dual-storage demo in {demo_dir}")
```

---

## Step 2: Run a Safe Dry-Run Audit from the CLI

Before modifying a single annotation file, always run `annolid-run correct-pose-ids` in its default **dry-run** mode:

```bash
annolid-run correct-pose-ids /tmp/cutie_pose_audit_demo \
  --report-out /tmp/cutie_pose_audit_demo/cutie_pose_id_audit_report.json \
  --review-csv /tmp/cutie_pose_audit_demo/cutie_pose_id_review_spans.csv
```

Look at the console output:

```text
=== Cutie Mask -> Pose ID Auto-Correction (DRY-RUN AUDIT) ===
Mask source:  /tmp/cutie_pose_audit_demo
Pose source:  /tmp/cutie_pose_audit_demo (co-located)
Aligned frames: 60/60 | Auto-verified: 18 | Auto-corrected: 37 | Needs review: 5
Auto-handled: 91.67% | Review burden: 8.33% | Audit decisions needed: 3 (20.0x frame compression)
Pose instances reassigned: 84/120 | ID switch bouts corrected: 1 | Chimeras flagged: 2
Prioritized Audit Spans (Needs Human Review):
  #1 [32-32] key=32 (error, chimera_pose): ...
  #2 [18-20] key=18 (warning, ambiguous_mask_overlap): ...
  #3 [46-46] key=46 (warning, cutie_mask_recovery): ...
Auto-Corrected Switch Bouts (optional 1-frame spot-checks): 1
  [21-59] key=21: Auto-corrected pose ID switch (mouse_1->mouse_2, mouse_2->mouse_1) across frames 21-59 ...
```

Notice how human review effort collapsed immediately:

- **18 frames** (`0–17`) were **`auto_verified`** — untouched, zero review needed.
- **37 swapped frames** (across frames `21–59`) were **`auto_corrected`** with high confidence and summarized into **1 optional switch-onset spot-check** at frame `21`.
- Only **5 genuinely risky frames** needed human review, and they compressed into **just 3 ranked Audit Spans** (`20.0×` compression).
- Because `--apply` was omitted, **zero** LabelMe JSON or NDJSON files were modified.

---

## Step 3: Triage the 3 Audit Spans in the Desktop GUI

Now open the interactive audit workbench to inspect and decide those 3 spans in seconds:

1. Launch Annolid (`annolid`).
2. Open the audit panel via any of three menus:
   - **Analysis → Cutie Mask → Pose ID Audit…**
   - **Video Tools → Cutie Mask → Pose ID Audit…**
   - **Pose Estimation Workbench (`Ctrl+Shift+P`) → 7. Cutie Mask -> Pose ID**
3. Set **Cutie Masks** to `/tmp/cutie_pose_audit_demo`, leave **Pose Source** blank (co-located mode), and click **Preview & Audit (Dry-Run)**.

![Cutie Mask-Guided Pose ID Audit GUI showing the KPI banner, 3 prioritized audit spans, and side-by-side Before vs. After preview on chimera Frame 32](../imgs/cutie_pose_id_audit/01_audit_overview_before_after.png)
*Figure 1: Dry-run preview in the Audit dialog. Rank #1 (`chimera_pose` on Frame 32) is selected, displaying both Cutie oval masks (dashed) and tangled cross-animal skeletons with crimson `!` rings marking the 4 foreign keypoints.*

### Resolve All 3 Spans in 3 Keystrokes

1. **Span #1 — `chimera_pose` (Frame 32):**
   - Notice in the **Before** canvas that `mouse_1`'s `tail_base` and `right_ear` sit inside `M:mouse_2`, while `mouse_2`'s `tail_base` and `right_ear` sit inside `M:mouse_1`.
   - Click **Rescue Chimera (`C`)** (or press `C`).
   - Watch the **After** canvas immediately untangle both skeletons into their owning Cutie masks and highlight all 4 rescued keypoints with emerald `✓` rings (while pending spans drop from 3 to 2 and compression climbs to `30.0×`!):

   ![Live After preview immediately after clicking Rescue Chimera showing untangled skeletons and emerald confirmation rings on Frame 32](../imgs/cutie_pose_id_audit/02_chimera_rescue_live_preview.png)
   *Figure 2: Instant in-memory preview after clicking **Rescue Chimera (`C`)**. Both skeletons now sit cleanly inside their own Cutie masks with emerald `✓` rings — still non-destructive until you click **Apply Corrections & Decisions**.*

2. **Span #2 — `ambiguous_mask_overlap` (Frames 18–20):**
   - Use **`◀ -1f`**, **`Key Frame`**, and **`+1f ▶`** to scrub across the 3-frame huddle (check **Video backdrop** on real videos to see the actual animals beneath the overlays, or double-click the row to jump the main Annolid canvas).
   - If Cutie's proposed mapping looks right, press **`A`** (**Approve**). If the two animals actually swapped in the huddle, press **`S`** (**Swap IDs**). If the huddle is genuinely unreadable and you want to manually fix Frame 18 later, press **`K`** (**Defer**) and click **Send Pending to Queue** to send *only* Frame 18 to Annolid's Frame Selection Queue.
3. **Span #3 — `cutie_mask_recovery` (Frame 46):**
   - Inspect Frame 46 in the **Before vs. After** overlay. Cutie used a fallback recovery mask here, yet the oval still sits squarely over `mouse_1`. Press **`A`** (**Approve**) — or press **`R`** (**Revert Original**) whenever a recovered Cutie mask drifted off the animal.
4. **(Optional) Spot-Check the Auto-Corrected Switch Bout:**
   - Switch **Show:** to **Needs Review + Switch Spot-Checks** to inspect Frame `21` (onset of the 37-frame auto-corrected bout) in one click.
5. **Save Decisions & Apply:**
   - Click **Save Decisions…** to archive `/tmp/cutie_pose_audit_demo/cutie_pose_id_audit_state.json` (your exact audit trail for pause/resume or publication provenance).
   - Click **Apply Corrections & Decisions** to write the corrected pose IDs and rescued chimera keypoints atomically across both disk `.json` files (frames `0–29`) and `trial_annotations.ndjson` (frames `30–59`).

!!! note "Idempotency & Data Safety"
    Re-running **Preview & Audit (Dry-Run)** after applying reports **0 reassignments** and **100% `auto_verified`** on clean frames. All Cutie polygons, body-part shapes, zones, visibility codes, confidence scores, `imagePath`, `imageData`, and `otherData` remain completely untouched, and LabelMe `flags` remain strictly boolean.

---

## Step 4: Dual-Source Mode — Fix DeepLabCut / SLEAP / COCO Poses Using Cutie `*_tracking.csv` (COCO RLE)

You do **not** need Cutie masks and pose predictions in the same folder. A very common multi-animal workflow is:

- Run **Cutie** in Annolid to produce stable tracked masks (either a LabelMe folder or `*_tracking.csv` with exact COCO RLE masks in the `segmentation` column), and
- Run **DeepLabCut**, **SLEAP**, **FastPose**, or **YOLO-Pose** separately to obtain fine anatomical keypoints.

Because Annolid decodes COCO RLE masks in **pure Python + NumPy** (including curved, L-shaped, or interlocking postures whose bounding boxes overlap heavily), you can anchor external pose files directly to Cutie's pixel masks without modifying the raw pose predictions:

=== "DeepLabCut CSV / H5"

    ```bash
    # Dry-run audit first
    annolid-run correct-pose-ids ./trial_cutie_tracking.csv \
      --pose-source ./trialDLC_dlcrnet_filtered.csv \
      --report-out ./audit_dlc_report.json \
      --review-csv ./audit_dlc_spans.csv

    # Non-destructive export of identity-corrected DLC CSV
    annolid-run correct-pose-ids ./trial_cutie_tracking.csv \
      --pose-source ./trialDLC_dlcrnet_filtered.csv \
      --decisions ./cutie_pose_id_audit_state.json \
      --output ./trialDLC_cutie_corrected.csv \
      --output-format deeplabcut-csv \
      --apply
    ```

=== "SLEAP `.slp` / `.analysis.h5`"

    ```bash
    # Export identity-corrected SLEAP Analysis HDF5 (works with .slp or .analysis.h5 input)
    annolid-run correct-pose-ids ./trial_cutie_masks_dir \
      --pose-source ./trial.predictions.analysis.h5 \
      --video ./trial.mp4 \
      --output ./trial.cutie_corrected.analysis.h5 \
      --output-format sleap-h5 \
      --apply
    ```

=== "COCO Keypoints / LabelMe Export"

    ```bash
    # Convert corrected external pose into an editable Annolid LabelMe directory
    annolid-run correct-pose-ids ./trial_cutie_masks_dir \
      --pose-source ./trial_coco_keypoints.json \
      --output ./trial_pose_labelme_corrected \
      --output-format labelme \
      --naming-style prefixed \
      --apply
    ```

!!! tip "Also works with LabelMe `shape_type == 'mask'` bitmaps"
    If your Cutie/SAM folder stores raster masks (`shape_type: "mask"` with base64 PNG bitmaps) instead of polygons, Annolid automatically decodes the exact pixel bitmaps for containment, boundary distance, and pairwise IoU — no conversion step needed.

---

## Step 5: Handling Cutie Glitches, 3+ Animals & Chimera Collisions

Even Cutie can occasionally swap or lose a mask during prolonged huddling. Here is how to handle the three trickiest real-world edge cases cleanly:

### Case A: Cutie Itself Swapped Identities at Frame `t` (`cutie_mask_swap_suspect`)

When two Cutie masks suddenly teleport-swap centroids on frame `t`, Annolid ranks that frame **Rank #1 (`cutie_mask_swap_suspect`, priority 100)**.

- **In the GUI:** Select the span, check **Swap forward**, and click **Swap IDs (`S`)**. The swap applies from `frame_start` through the end of the recording — fixing the entire downstream tail in **one click**!
- **In Python / JSON:**

```python
from annolid.postprocessing import AuditDecision

swap_fwd = AuditDecision(
    span_id="review_f420_420",
    frame_start=420,
    frame_end=420,
    action="swap",
    swap_pair=("mouse_1", "mouse_2"),
    propagate_forward=True,
    note="Cutie masks flipped at frame 420 crossing",
)
```

### Case B: 3+ Animal Scenes (`Override…`)

If `mouse_1` is clearly separated while `mouse_2` and `mouse_3` huddle:

- `AuditSpan.affected_mask_ids` automatically excludes `mouse_1`, so **Swap IDs (`S`)** swaps only `mouse_2 <-> mouse_3`.
- If all three animals tangle in a 3-way permutation, press **`O`** (**Override…**) to assign each observed pose ID directly from dropdown selectors.

### Case C: Chimera Rescue Collision Guard (`chimera_rescue_collision`)

Suppose `mouse_1` has a spurious `right_ear` landing inside `mouse_2`'s mask, **and** `mouse_2` *already* has a valid `right_ear` inside `mouse_2`.

- Clicking **Rescue Chimera (`C`)** (or running `--auto-rescue-chimeras`) will **never** overwrite or duplicate `mouse_2`'s valid `right_ear`.
- Any non-colliding foreign keypoints (such as a mutually swapped `tail_base`) *are* safely fixed, while the colliding `right_ear` stays untouched and displays the **`Rescue (collision)`** warning badge + remaining crimson ring in the **After** canvas.
- Double-click the row to jump to that frame on the main canvas and drag or delete the erroneous keypoint manually.

---

## Step 6: Batch Lab Pipelines, Strict CI Gates & Downstream Analysis

Once you have validated thresholds on one pilot recording, automate an entire cohort of trials while ensuring zero unreviewed ambiguities slip into downstream kinematics or behavioral clustering:

```bash
# 1. Batch dry-run audit across a folder of trials (strict mode flags trials needing human audit)
for trial_dir in data/cohort_A/trial_*; do
  echo "Auditing $trial_dir ..."
  if ! annolid-run correct-pose-ids "$trial_dir" \
      --report-out "$trial_dir/cutie_pose_id_audit_report.json" \
      --review-csv "$trial_dir/cutie_pose_id_review_spans.csv" \
      --strict; then
    echo "  -> Needs human review: open $trial_dir in Cutie Mask -> Pose ID Audit GUI"
  else
    # 0 unresolved review spans -> safe to apply automatically!
    annolid-run correct-pose-ids "$trial_dir" --apply
  fi
done
```

### Chaining into Downstream Pose & Behavior Analysis

After applying verified Cutie-guided pose IDs, feed the clean annotation folder straight into Annolid's downstream pose tools:

```bash
# 1. Filter residual keypoint jitter & interpolate short missing-keypoint gaps
annolid-run filter-pose /tmp/cutie_pose_audit_demo \
  --pose-schema /tmp/cutie_pose_audit_demo/pose_schema.json \
  --min-confidence 0.5 \
  --interpolate linear --max-gap 5 \
  --method savgol --window 5 \
  -o /tmp/cutie_pose_audit_filtered

# 2. Compute calibrated per-keypoint kinematics, bone lengths, egocentric pose & dyadic metrics
annolid-run pose-kinematics /tmp/cutie_pose_audit_filtered \
  --pose-schema /tmp/cutie_pose_audit_demo/pose_schema.json \
  --fps 30 --px-per-cm 12.5 \
  --output-dir /tmp/cutie_pose_kinematics
```

You can also open the corrected folder directly in [Keypoint-MoSeq Studio](keypoint_moseq_studio_tutorial.md) for unsupervised behavioral syllable discovery, or render a side-by-side raw-vs-corrected skeleton video with [`annolid-run render-pose-video`](../pose_estimation_workflow.md#8-render-labeled-skeleton-videos-render-pose-video).

---

## Step 7: Threshold Tuning & Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| Too many `low_containment` warnings even when poses are correct | Long tail-tip or ear keypoints regularly sit slightly outside tight Cutie masks | Lower `--min-containment` (e.g. `0.40`) or increase `--max-boundary-dist` (e.g. `55.0 px`). |
| Too many `ambiguous_mask_overlap` spans during brief nose-to-nose sniffing | Tight overlap IoU threshold (`0.20`) triggers on mild edge contact | Raise `--mask-overlap-iou` slightly (e.g. `0.28`–`0.35`) and inspect whether `exclusive_containment` already separates the torsos cleanly. |
| Single edge-poking keypoint falsely flagged as `chimera_pose` | Only 1 keypoint crossed into neighbor's mask | Keep `--chimera-min-keypoints 2` (default) or raise `--chimera-fraction` to `0.30`. |
| Too many separate tiny review spans 2–5 frames apart during one long huddle | Default `--span-gap 3` split a single huddle into several spans | Raise `--span-gap` (e.g. `8`–`15`) so the whole interaction compresses into 1 `AuditSpan`. |
| Occluded keypoints (`visibility=1`) pull poses toward the wrong animal | `--include-occluded` was enabled | Keep default behavior (occluded keypoints excluded from containment scoring). |
| External `*_tracking.csv` flags false overlaps on curled animals | CSV lacked a `segmentation` COCO RLE column (bbox-only fallback) | Re-export `*_tracking.csv` from Annolid with RLE `segmentation`, or point `mask_source` directly at the Cutie LabelMe / `AnnotationStore` folder. |
| `Rescue Chimera` leaves a span pending with `Rescue (collision)` | Target animal already has a valid in-mask keypoint of that name | Intentional safety guard — double-click the span to fix the duplicate keypoint directly on the canvas. |

---

## Next Steps

- [Real CalMS21 FastPose + Cutie Pose Cleaning Walkthrough (`mouse083`, 4,881 frames)](calms21_fastpose_cutie_pose_cleaning.md) — full real-data FastPose ONNX → Cutie COCO RLE → `filter-pose` benchmark
- [Cutie Mask-Guided Pose ID Audit (Full Reference Guide)](../cutie_pose_id_audit.md)
- [Bidirectional Cutie Tutorial (Verify Cutie Masks Before Pose Alignment)](bidirectional_cutie_tutorial.md)
- [Pose Estimation Workflow (Evaluation, Filtering, Kinematics & Video Export)](../pose_estimation_workflow.md)
- [DeepLabCut, SLEAP & Pose Interoperability](../pose_interoperability.md)
- [Identity Governor (Rule-Based Mask Identity Repair)](../identity_governor.md)
