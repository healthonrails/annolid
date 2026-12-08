# Cutie Mask-Guided Pose ID Auto-Correction & Minimal-Effort Audit

Multi-animal pose estimators (FastPose, YOLO-Pose, SLEAP, DeepLabCut, Keypoint-RCNN) link skeletons frame-to-frame using local motion and keypoint proximity, so they frequently suffer **identity switches** or **chimera skeletons** when visually similar animals cross, huddle, or briefly occlude one another. **Cutie VOS** maintains long-term appearance and spatiotemporal object memory, giving much more stable whole-animal instance mask identities over long recordings.

Annolid's **Cutie Mask-Guided Pose ID Auto-Correction & Audit** workflow uses Cutie tracked whole-animal masks as identity anchors to automatically repair multi-animal pose IDs while compressing only genuinely uncertain or risky frames into a small, prioritized queue of contiguous **Audit Spans** — cutting human proofreading time on multi-thousand-frame videos down to a handful of key-frame decisions.

!!! tip "Looking for a guided hands-on walkthrough?"
    Follow the [Real CalMS21 FastPose + Cutie Pose Cleaning Walkthrough (`mouse083`, 4,881 frames)](tutorials/calms21_fastpose_cutie_pose_cleaning.md) for a complete real-video FastPose → Cutie RLE → `filter-pose` benchmark, or start with the [Step-by-Step Offline Tutorial (60-frame synthetic demo)](tutorials/cutie_pose_id_audit_tutorial.md) for a 2-second sandbox with dual-source DeepLabCut/SLEAP exports and batch CI examples.

![Animated Before vs. After Cutie mask-guided pose ID auto-correction showing swapped multi-mouse skeletons corrected live with a color-coded audit timeline](imgs/cutie_pose_id_audit/cutie_pose_id_audit_demo.gif)
*Live Before vs. After preview: after a close crossing, raw pose predictions swap `mouse_1 ↔ mouse_2` permanently (left), while Cutie mask-guided alignment locks both skeletons onto their true masks automatically (`96.7%` auto-handled) and isolates only the 3 risky spans along the timeline (right).*

---

## 1. Architecture & Minimal-Effort Triage Pipeline

```mermaid
flowchart LR
    M["Cutie Mask Source<br/>LabelMe Polygons / Raster Masks /<br/>AnnotationStore NDJSON / *_tracking.csv (COCO RLE)"] --> ALIGN
    P["Multi-Animal Pose Source<br/>Co-located LabelMe or External<br/>SLEAP / DLC / COCO / Tracking CSV"] --> ALIGN
    ALIGN["Global Hungarian Alignment<br/>Multi-cue Affinity + Local & Swap Margins<br/>+ Cutie Mask Health + Chimera Check"] --> TIER{"Confidence &<br/>Risk Gate"}
    TIER -->|"High confidence,<br/>ID already agrees"| V["auto_verified<br/>(0 human effort)"]
    TIER -->|"High confidence,<br/>ID switch fixed"| C["auto_corrected<br/>(1-frame switch spot-check)"]
    TIER -->|"Overlap / Chimera /<br/>Cutie Glitch / Flicker"| R["needs_review<br/>Merged into Ranked AuditSpans"]
    R --> HUMAN["Minimal-Effort Audit<br/>GUI (A/S/R/O/C/K) or<br/>cutie_pose_id_audit_state.json"]
    V --> APPLY["Atomic Apply / Export<br/>LabelMe + AnnotationStore or<br/>DLC / SLEAP / COCO / CSV"]
    C --> APPLY
    HUMAN --> APPLY
```

### Multi-Cue Pose-to-Mask Affinity Scoring

For every aligned frame containing both Cutie masks and pose instances, Annolid scores each pose–mask pair $(p, m)$ using four spatial cues computed over visible (non-occluded by default) valid keypoints weighted by confidence $w_k \in [0.25, 1.0]$:

$$\text{affinity}(p, m) = 0.50\, f_{\text{in}}(p, m) + 0.15\, f_{\text{excl}}(p, m) + 0.25\, f_{\text{prox}}(p, m) + 0.10\, f_{\text{cent}}(p, m)$$

- **$f_{\text{in}}$ (Weighted containment):** weighted fraction of keypoints strictly inside mask $m$.
- **$f_{\text{excl}}$ (Exclusive containment):** weighted fraction of keypoints inside mask $m$ and **no other** mask on the frame — resolves close-contact touches where only the overlapping edge is ambiguous.
- **$f_{\text{prox}}$ (Smooth boundary proximity):** $1.0$ inside mask $m$, decaying smoothly as $\exp(-d_{\text{edge}} / \sigma_{\text{edge}})$ outside the mask contour.
- **$f_{\text{cent}}$ (Centroid proximity):** smooth tie-breaker $\exp(-d_{\text{centroid}} / \sigma_{\text{cent}})$ between weighted pose centroid and mask centroid.

Assignments are solved globally via the Hungarian algorithm (`solve_linear_assignment`), gating out distant ghost poses whose closest keypoint exceeds `max_boundary_distance_px` (default `40.0 px`). Each matched pose then receives an **effective margin** equal to the minimum of:

1. **Local runner-up margin:** $\text{affinity}(p, m) - \max_{m' \neq m} \text{affinity}(p, m')$, and
2. **Global pairwise swap margin:** minimum drop in total affinity if pose $p$ and any other matched pose $p'$ swapped their assigned masks.

### Exact Pixel-Level COCO RLE & Raster Mask Geometry

All geometry runs in **pure Python + NumPy** (compatible with lean `annolid[gui]` and frozen bundles — no `pycocotools` or `shapely` required):

- **`*_tracking.csv` COCO RLE & polygons:** Automatically detects `segmentation`, `rle`, or `mask` columns and decodes compressed COCO LEB128 strings, uncompressed COCO RLE counts lists, and COCO polygon lists directly into tight foreground crops in $O(\#\text{runs})$ memory (without allocating full-frame buffers), capped safely at 100 MP. Malformed rows emit a clear warning and fall back cleanly to `x1,y1,x2,y2` bounds or circular centroid proxies.
- **LabelMe `shape_type == "mask"` bitmaps:** Decodes base64 PNG / NumPy mask crops anchored at `points[0]` for pixel-exact containment, nearest foreground-pixel boundary distance, and exact pixel intersection/union IoU — preventing false `ambiguous_mask_overlap` alarms on curled, L-shaped, or interlocking postures whose bounding boxes overlap.
- **LabelMe polygons, rectangles & circles:** Uses exact ray-casting containment, segment distance, and compact union-grid IoU.

---

## 2. Confidence Tiers, Issue Codes & Audit Compression

Every aligned frame is classified into one of three tiers:

| Tier | Meaning | Human Effort |
| --- | --- | --- |
| **`auto_verified`** | Pose ID already matches the Cutie mask cleanly with high containment, high margin, healthy Cutie masks, and no chimera split. | None |
| **`auto_corrected`** | Pose ID disagreed with Cutie (e.g., after a pose tracker ID switch) and was cleanly auto-corrected with high confidence. Contiguous corrected bouts are summarized as optional 1-frame **switch spot-check spans**. | Optional 1-frame spot-check per switch bout |
| **`needs_review`** | One or more risk diagnostics triggered. Contiguous frames separated by at most `span_merge_gap_frames` (default `3`) are merged into one ranked `AuditSpan` with a single most-informative `key_frame`. | 1 decision per span |

### Diagnostic Issue Codes (Ranked by Audit Priority)

| Issue Code | Severity | Priority | Trigger Condition | Recommended Action |
| --- | --- | --- | --- | --- |
| `cutie_mask_swap_suspect` | `error` | 100 | Cutie masks teleport-swap centroids between consecutive frames OR re-emerge swapped after a brief `1..12`-frame single-animal mask dropout or multi-frame overlap crossing (`swap_occlusion_max_gap_frames=12`, velocity-extrapolated to avoid clean pass-through false alarms). | Inspect Cutie masks; use **Swap forward** or **Revert Original**. |
| `chimera_pose` | `error` | 95 | A single pose has $\ge$ `chimera_min_foreign_keypoints` (default `2`) and $\ge$ `chimera_foreign_fraction` (default `0.25`) of keypoints exclusively inside a different Cutie mask. | Inspect Before/After; click **Rescue Chimera (`C`)** or edit on canvas. |
| `chimera_rescue_collision` | `warning` | 92 | Chimera rescue refused to move a foreign keypoint because the target animal already holds a valid in-mask keypoint of the same name (or two donors targeted the same empty slot). | Inspect remaining crimson ring on canvas; resolve manually or via Override. |
| `ambiguous_mask_overlap` | `warning` | 85 | Competing Cutie masks overlap ($\text{IoU} \ge$ `mask_overlap_iou_threshold`, default `0.20`) with low assignment margin or low exclusive containment (`< 0.35`). | Micro-scrub `-1f`/`+1f` around huddle; **Approve**, **Swap**, or **Defer**. |
| `low_assignment_margin` | `warning` | 80 | Effective affinity margin over runner-up or pairwise swap is below `min_assignment_margin` (default `0.25`). | Verify skeleton-to-mask match; **Approve** or **Swap**. |
| `rapid_id_flicker` | `warning` | 75 | Brief low-margin `A -> B -> A` oscillation lasting $\le$ `flicker_max_frames` (default `2`) frames. Optionally auto-stabilized while still surfaced for audit. | **Approve** stabilized assignment or **Override**. |
| `cutie_mask_recovery` | `warning` | 70 | Cutie mask metadata carries a recovery/fallback note (`recovered`, `fallback_previous_mask`, `repaired_bad_shape`, `frame_sized_artifact`, etc.). | Verify Cutie mask didn't freeze on an old position; **Approve** or **Revert**. |
| `duplicate_cutie_mask` | `warning` | 68 | Two whole-instance Cutie shapes share the exact same label on the same frame. | Verify or **Revert**; clean duplicate mask in canvas. |
| `pose_unmatched` | `warning` | 65 | A pose instance sits farther than `max_boundary_distance_px` from every Cutie mask (e.g., false-positive ghost pose). | Inspect unmatched pose; keep as-is or delete ghost in canvas. |
| `low_containment` | `warning` | 60 | Weighted visible keypoint containment is below `min_containment_fraction` (default `0.50`). | Check pose alignment vs. Cutie mask contour. |
| `cutie_mask_area_jump` | `warning` | 55 | Cutie mask area jumped by $\ge$ `max_mask_area_ratio` (default `2.5×`) relative to that animal's session median. | Check for merged/cut mask; **Approve** or **Revert**. |
| `mask_missing_pose` | `warning` | 45 | *(Opt-in via `--flag-missing-pose`)* A tracked Cutie mask has no matched pose instance on the frame. | Check missed pose detection. |
| `auto_id_switch` | `info` | 10 | High-confidence auto-corrected pose ID switch bout (optional 1-frame spot-check at bout onset). | Optional spot-check at switch onset frame. |

### 3+ Animal Conflict Scoping

When a video has 3 or more animals and only two animals huddle or form a chimera, `AuditSpan.affected_mask_ids` and `AuditSpan.observed_pose_ids` are scoped strictly to the **conflicting subset** so one-click **Swap IDs (`S`)** and **Override… (`O`)** never disturb well-separated bystanders.

---

## 3. Collision-Safe Chimera Keypoint Rescue

A **chimera pose** happens when a multi-animal pose model attaches keypoints from animal B (for example, `tail_base` and `right_ear`) onto animal A's skeleton. Changing the whole-pose ID cannot fix a chimera, because the skeleton contains parts of two different animals.

By default (`auto_rescue_chimeras=False`), Annolid stays **conservative** and flags `chimera_pose` spans for human review without moving individual keypoints. You can rescue chimeras either **interactively per span** (`Rescue Chimera (C)` / `AuditDecision(action="rescue_chimera")`) or **automatically via opt-in** (`--auto-rescue-chimeras` / `CutiePoseIDConfig(auto_rescue_chimeras=True)`):

- **Single-sided transfer:** If pose A has a foreign keypoint `kp` exclusively inside mask B and animal B is missing `kp`, `kp` is cleanly transferred to animal B.
- **Mutual swap & cycles:** If pose A has `kp` inside mask B *and* pose B has `kp` inside mask A (or a clean 3-animal cycle `A -> B -> C -> A`), the keypoints are exchanged atomically without overwriting or duplicating anatomy.
- **Collision & orphan-stub safety guard:** If animal B **already** owns a valid in-mask `kp` that is not moving away — if two different donor poses target the same empty slot — **or if target Cutie mask B has no matched pose instance on that frame** (which would spawn a partial 2-keypoint orphan skeleton), rescue refuses to overwrite or spawn an orphan, leaves the keypoint untouched, and raises `chimera_rescue_collision` so the span stays pending for manual review.
- **Post-rescue re-scoring:** In opt-in automatic mode (`auto_rescue_chimeras=True`), Annolid re-evaluates containment and margin on the **post-rescue skeletons** so frames whose only pre-rescue low margin was caused by the swapped keypoints upgrade cleanly to `auto_corrected`, while genuine mask overlaps or out-of-mask keypoints remain flagged.
- **Lossless provenance:** Rescued LabelMe keypoints preserve boolean-only `flags` (`cutie_id_corrected: true`, `cutie_chimera_rescued: true`) and store `chimera_rescued_from` outside `flags`. External exports (DeepLabCut, SLEAP, COCO, Tracking CSV) move/swap the corresponding `PosePoint` entries between `PoseInstance`s cleanly.

---

## 4. When to Use This vs. Related Identity Tools

| Scenario | Recommended Tool |
| --- | --- |
| You have **Cutie tracked masks + multi-animal pose predictions** (LabelMe, FastPose, SLEAP, DeepLabCut, COCO) and want Cutie to auto-correct pose IDs & flag chimeras | **Cutie Mask-Guided Pose ID Audit** (`annolid-run correct-pose-ids` / `Analysis -> Cutie Mask -> Pose ID Audit…`) |
| You first want to verify that **Cutie's own masks** did not swap identities across long segments | [Bidirectional Cutie Verification](bidirectional_cutie.md) (`annolid-run verify-bidirectional` / `Analysis -> Bidirectional VOS Verification…`) |
| You have **masks only** (no pose) and domain rules (zones, size, distance) to fix tracking swaps | [Identity Governor](identity_governor.md) (`annolid-run repair-tracks`) |
| You already know the exact frame `t` where two poses flipped and want a direct forward swap | [Swap Pose Instances Forward](pose_estimation_workflow.md#multi-animal-pose-identity-swap-repair) (`annolid-run swap-pose`) |

!!! tip "Best-Practice Combined Pipeline"
    For visually identical multi-animal videos (e.g., two C57BL/6 mice): **(1)** verify Cutie masks with [Bidirectional Cutie](bidirectional_cutie.md), **(2)** anchor pose predictions to those verified masks with **Cutie Mask-Guided Pose ID Audit**, and **(3)** feed the identity-clean skeletons into [`filter-pose`](pose_estimation_workflow.md#6-filter-interpolate-repair-identities-filter-pose-swap-pose), [`pose-kinematics`](pose_estimation_workflow.md#7-calibrated-pose-kinematics-pose-kinematics), or [Keypoint-MoSeq Studio](keypoint_moseq.md).

---

## 5. Desktop GUI Reference

Open the audit workbench from any of three entry points (works in lean `annolid[gui]` with zero PyTorch dependency):

- **Analysis → Cutie Mask → Pose ID Audit…**
- **Video Tools → Cutie Mask → Pose ID Audit…**
- **Pose Estimation Workbench (`Ctrl+Shift+P`) → 7. Cutie Mask -> Pose ID**

![Cutie Mask-Guided Pose ID Audit dialog showing review-burden KPI summary, prioritized Audit Spans table, and Before vs. After Cutie mask and pose skeleton overlay on a chimera frame](imgs/cutie_pose_id_audit/01_audit_overview_before_after.png)
*Figure 1: Dry-run audit preview on a 60-frame 2-mouse session. `91.7%` of frames are handled automatically (`18` verified + `37` auto-corrected across 1 switch bout), compressing the remaining 5 risky frames into 3 prioritized audit spans (`20.0×` frame compression). Frame 32 highlights the foreign chimera keypoints with crimson `!` rings.*

![Cutie Mask-Guided Pose ID Audit dialog immediately after clicking Rescue Chimera showing untangled skeletons and emerald confirmation badges in the After canvas](imgs/cutie_pose_id_audit/02_chimera_rescue_live_preview.png)
*Figure 2: One click on **Rescue Chimera (`C`)** (zero disk writes yet) untangles all 4 mutually swapped keypoints in memory, updates the **After** canvas with emerald `✓` confirmation rings, and reduces pending review spans from 3 to 2 (`30.0×` compression).*

### GUI Controls & Scoped Keyboard Shortcuts

All triage shortcuts are scoped to the audit widget (`Qt.WidgetWithChildrenShortcut`) so they never hijack main-window editing shortcuts:

| Control / Key | Action | Behavior |
| --- | --- | --- |
| **Preview & Audit (Dry-Run)** | Non-mutating scan | Computes alignment, review-burden KPIs, and ranked `AuditSpan`s in a background worker thread (never writes files). |
| **Approve (`A`)** | `approve` | Accepts Cutie's proposed mapping across `[frame_start, frame_end]` and advances to the next pending span. |
| **Swap IDs (`S`)** | `swap` | Swaps the two conflicting animal IDs on the span. Check **Swap forward** to propagate the swap from `frame_start` through the end of the recording (ideal when Cutie itself flipped at a crossing). |
| **Revert Original (`R`)** | `revert` | Keeps the original pose IDs across the span (and clears any auto-rescued keypoint moves) when a Cutie mask glitched. |
| **Override… (`O`)** | `override` | Opens a per-animal dropdown dialog to assign any custom pose-ID → Cutie-ID mapping (ideal for 3+ animals). |
| **Rescue Chimera (`C`)** | `rescue_chimera` | Enabled on spans containing chimera / foreign keypoints. Safely transfers or mutually swaps non-colliding foreign keypoints and updates the **After** preview live. |
| **Defer (`K`)** | `skip` | Marks the span deferred for manual canvas editing. |
| **Next Pending (`N`) / `◀ Prev`** | Navigate spans | Steps directly to the next undecided `needs_review` span. |
| **`◀ -1f` / `Key Frame` / `+1f ▶`** | Micro-scrub | Steps frame-by-frame inside the selected span; enable **Video backdrop** to render the dimmed video frame behind the masks and skeletons. |
| **Double-click row / Jump Main Canvas** | Seek viewer | Jumps Annolid's main canvas directly to the span's `key_frame` (or current preview frame). |
| **Send Pending to Queue** | Label Queue handoff | Sends *only* the `key_frame` of each pending span into Annolid's Frame Selection Queue. |
| **Save / Load Decisions…** | Pause / resume | Saves or loads `cutie_pose_id_audit_state.json` atomically so multi-hour reviews can pause and resume reproducibly. |
| **Apply Corrections & Decisions** | Atomic write / export | Writes corrected LabelMe `.json` + `AnnotationStore` NDJSON in place (or exports to **Output Path**), writes `cutie_pose_id_audit_report.json`, invalidates `AnnotationStore` cache, and refreshes the canvas. |

---

## 6. CLI Reference (`annolid-run correct-pose-ids`)

Dry-run is the default — no annotations are modified unless `--apply` is explicitly passed.

```bash
# 1. Safe dry-run audit on a co-located Cutie + Pose LabelMe / AnnotationStore folder
annolid-run correct-pose-ids ./trial_video \
  --report-out ./trial_video/cutie_pose_id_audit_report.json \
  --review-csv ./trial_video/cutie_pose_id_review_spans.csv

# 2. Apply auto-corrections + saved human audit decisions in place
annolid-run correct-pose-ids ./trial_video \
  --decisions ./trial_video/cutie_pose_id_audit_state.json \
  --apply

# 3. Dual-source mode: Cutie *_tracking.csv (with COCO RLE masks) correcting a separate DeepLabCut CSV
annolid-run correct-pose-ids ./trial_video_tracking.csv \
  --pose-source ./trial_dlc_preds.csv \
  --output ./trial_dlc_corrected.csv \
  --output-format deeplabcut-csv \
  --apply

# 4. Opt-in automatic collision-safe chimera keypoint rescue
annolid-run correct-pose-ids ./trial_video --auto-rescue-chimeras --apply

# 5. Strict CI / batch QC gate (exits with status 2 if unresolved needs_review spans remain)
annolid-run correct-pose-ids ./trial_video --strict --json
```

### Complete Flag Reference

| Flag | Default | Description |
| --- | --- | --- |
| `mask_source` | *(required)* | Cutie-tracked LabelMe / `AnnotationStore` directory or `*_tracking.csv` (supports COCO RLE `segmentation` column, bboxes, or centroids). |
| `--pose-source` | `None` (co-located) | Optional separate pose directory or file (LabelMe dir, SLEAP `.slp`/`.h5`, DeepLabCut `.csv`/`.h5`, COCO `.json`, or tracking `.csv`). |
| `--pose-format` | `auto` | Explicit pose source format hint. |
| `--pose-schema` | `None` | Optional `pose_schema.json` / `.yaml` (auto-discovered in pose/mask folders when omitted). |
| `-o`, `--output` | `None` | Output directory or file path (defaults to in-place update for LabelMe dirs when `--apply` is set). |
| `--output-format` | `auto` | External export format: `auto`, `labelme`, `deeplabcut-csv`, `deeplabcut-h5`, `sleap-h5`, `sleap-slp`, `coco`, `tracking-csv`. |
| `--video` | `None` | Optional source video path (embedded as metadata in SLEAP exports). |
| `--decisions` | `None` | Path to `cutie_pose_id_audit_state.json` containing human audit decisions (`approve`, `revert`, `swap`, `override`, `rescue_chimera`, `skip`). |
| `--apply` | `False` | Write corrected pose IDs to disk (otherwise runs non-mutating dry-run audit). |
| `--start-frame` / `--end-frame` | `None` | Optional inclusive frame bounds (`-1` = end of sequence). |
| `--min-containment` | `0.50` | Minimum weighted fraction of visible keypoints inside the matched Cutie mask for auto-handling. |
| `--min-margin` | `0.25` | Minimum effective affinity margin over runner-up / pairwise swap for auto-handling. |
| `--max-boundary-dist` | `40.0` | Maximum distance (px) outside a Cutie mask contour allowed for matching a pose. |
| `--mask-overlap-iou` | `0.20` | Pairwise Cutie mask overlap IoU threshold for flagging `ambiguous_mask_overlap`. |
| `--chimera-fraction` | `0.25` | Minimum fraction of valid keypoints exclusively inside a foreign Cutie mask to flag `chimera_pose`. |
| `--chimera-min-keypoints` | `2` | Minimum number of foreign keypoints required to flag `chimera_pose`. |
| `--auto-rescue-chimeras` | `False` | Opt-in automatic collision-safe transfer/swap of foreign chimera keypoints with post-rescue re-scoring. |
| `--no-stabilize-flicker` | `False` | Disable temporal stabilization of brief low-margin `A -> B -> A` flickers. |
| `--flicker-max-frames` | `2` | Maximum bout length (frames) eligible for short low-margin flicker stabilization. |
| `--no-cutie-health` | `False` | Disable Cutie mask health diagnostics (recovery notes, area jumps, swap suspects, duplicates). |
| `--max-mask-area-ratio` | `2.5` | Fold-change ratio vs. per-animal median mask area before flagging `cutie_mask_area_jump`. |
| `--include-occluded` | `False` | Include occluded keypoints (`visibility=1`) in containment/affinity scoring (excluded by default). |
| `--span-gap` | `3` | Maximum frame gap for merging adjacent risky frames into one `AuditSpan`. |
| `--naming-style` | `preserve` | LabelMe keypoint label rewrite policy: `preserve` (keeps existing prefix/plain convention), `prefixed` (`<id>_<kp>`), or `plain` (`<kp>` + `instance_label`/`group_id`). |
| `--flag-missing-pose` | `False` | Also flag frames where a tracked Cutie mask has no matched pose instance. |
| `--report-out` | `None` | Write atomic JSON audit report (`cutie_pose_id_audit/v1`). |
| `--review-csv` | `None` | Write prioritized human audit span queue CSV without creating extra sibling files. |
| `--strict` | `False` | Exit with code `2` if any unresolved `needs_review` spans remain (for CI / automated QC gates). |
| `--json` | `False` | Print structured JSON summary to `stdout`. |

---

## 7. Python API & Output Artifacts

All symbols are lazily exported from `annolid.postprocessing`:

```python
from annolid.postprocessing import (
    AuditDecision,
    CutiePoseIDConfig,
    correct_pose_ids_with_cutie_masks,
    format_cutie_pose_audit_summary,
    load_audit_decisions,
    load_frame_overlay_preview,
    recompute_result_with_decisions,
    save_audit_decisions,
    write_cutie_pose_audit_report,
    write_cutie_pose_review_csv,
)

# 1. Dry-run audit
preview = correct_pose_ids_with_cutie_masks(
    "./trial_video",
    config=CutiePoseIDConfig(
        min_containment_fraction=0.50,
        min_assignment_margin=0.25,
        auto_rescue_chimeras=False,
    ),
    apply_changes=False,
)
print(format_cutie_pose_audit_summary(preview))

# 2. Record targeted human decisions only for flagged spans
decisions = []
for sp in preview.needs_review_spans:
    if sp.primary_issue == "chimera_pose":
        decisions.append(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="rescue_chimera",
            )
        )
    elif sp.primary_issue == "cutie_mask_recovery":
        decisions.append(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="revert",
            )
        )
    else:
        decisions.append(
            AuditDecision(
                span_id=sp.span_id,
                frame_start=sp.frame_start,
                frame_end=sp.frame_end,
                action="approve",
            )
        )

# 3. Preview decisions live in memory & persist for reproducibility
live = recompute_result_with_decisions(preview, decisions)
print(f"Pending spans after triage: {live.audit_decisions_needed}")
save_audit_decisions(
    decisions,
    "./trial_video/cutie_pose_id_audit_state.json",
    mask_source="./trial_video",
)

# 4. Apply atomically across LabelMe JSON + AnnotationStore NDJSON
applied = correct_pose_ids_with_cutie_masks(
    "./trial_video",
    decisions=decisions,
    apply_changes=True,
    report_path="./trial_video/cutie_pose_id_audit_report.json",
)
write_cutie_pose_review_csv(applied, "./trial_video/cutie_pose_id_review_spans.csv")
```

### Generated Artifacts & Shape Provenance

- **`cutie_pose_id_audit_report.json`** (`schema: "cutie_pose_id_audit/v1"`): Full configuration, KPI counters (`auto_handled_pct`, `review_burden_pct`, `audit_decisions_needed`, `review_compression_ratio`, `pose_instances_reassigned`, `id_switch_bouts_corrected`, `chimera_instances_flagged`, `chimera_keypoints_rescued`), `issue_counts`, `decisions_applied`, `audit_spans`, and provenance block.
- **`cutie_pose_id_review_spans.csv`**: Spreadsheet-ready queue sorted by risk score (`rank`, `span_id`, `kind`, `severity`, `frame_start`, `frame_end`, `key_frame`, `frame_count`, `primary_issue`, `issue_codes`, `min_margin`, `min_containment`, `proposed_mapping`, `recommended_action`, `summary`).
- **`cutie_pose_id_audit_state.json`** (`schema: "cutie_pose_id_audit_decisions/v1"`): Resumable human decision log (`span_id`, `frame_start`, `frame_end`, `action`, `swap_pair`, `override_mapping`, `propagate_forward`, `note`, `decided_at_utc`).
- **LabelMe keypoint provenance:** Rewritten point shapes keep `flags` strictly boolean-safe (`flags.cutie_id_corrected = true`, plus `flags.cutie_chimera_rescued = true` when rescued) and store provenance strings at shape top level (`original_pose_id`, `pose_id_source`, `chimera_rescued_from`), leaving all non-point polygons, masks, body parts, zones, `imagePath`, `imageData`, and `otherData` completely intact.
- **Dynamic FastPose prefix handling:** When reading multi-animal FastPose outputs (`mouse_1_nose`, `track_12_tail_base`) accompanied by a `pose_schema.json` whose `keypoints` are defined without pre-enumerated `instances`, `parse_shape_identity()` matches exact base keypoints first and otherwise strips the longest known schema keypoint suffix—producing clean `resident_nose` / `intruder_tail_base` labels (never double-prefixed) and preserving canonical keypoint names for chimera collision checks and `filter-pose` anatomical bone bounds.

---

## 8. Real-Data Benchmark: Full-Session CalMS21 (`mouse083`) FastPose + Cutie + `filter-pose`

Evaluated zero-shot cross-corpus (MARS-trained FastPose v2.2 ResNet-18 evaluated on unseen CalMS21 `mouse083_task1_annotator1.mp4`) across all **`4,881` frames** (`162.7 s`, `1024 × 570` @ `30 FPS`, `9,762` GT instances / `65,883` valid keypoints) anchored to 1-seed-frame pure-NumPy Cutie COCO RLE masks (`7.5–10.4 s` scan; **`86.5%` auto-handled**, **`65.1×` audit compression** to `75` spans capturing **`87.5%`** of residual ID errors within the top `15` spans and **`92.9%`** of GT chimeras across all `75` spans; orphan-guarded auto-rescue transfers **`92`** keypoints across `43` matched frames with `0` orphan stubs and holds `316` collision/unmatched frames):

| Pipeline Stage (4,881 Frames vs. CalMS21 Human GT) | Track IDs | Global IDF1 | CLEAR IDSW | Longest Cov. | Global RMSE / p50 | Global OKS mAP | Spikes (>45 px) / Jitter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw FastPose FP32 (23.1 FPS CPU)** | 4 | 67.88% | 1,145 | 66.7% | 163.40 / 11.87 px | 0.431 | 8,864 / 80.81 px/f² |
| **Raw FastPose INT8 (3.33 MB, 54.5 FPS CPU)** | 4 | 67.68% | 1,197 | 66.9% | 164.23 / 11.75 px | 0.436 | 9,169 / 83.55 px/f² |
| **Motion-Only (`--temporal-smooth`)** | **18** | **47.55%** | 29 | 46.7% | 17.16\* / 7.29 px | 0.405 | 607 / 7.46 px/f² |
| **Motion-Only + `filter-pose` *(no Cutie control)*** | **18** | **47.56%** | 31 | 46.9% | 16.66\* / 7.34 px | 0.407 | **48** / **3.74 px/f²** |
| **Cutie Mask ID Auto-Correction (standard RLE)** | 2 + ghosts | 97.66% | 33 | 95.9% | 19.90 / 7.15 px | 0.796 | 1,276 / 10.87 px/f² |
| **Cutie ID + Ghost Prune + `filter-pose` (FP32)** | **2** | 98.32% | 12 | 96.8% | **18.40** / 7.10 px | 0.796 | 98 / 4.58 px/f² |
| **Cutie ID + Auto Rescue + Ghost Prune + `filter-pose`** | **2** | 98.32% | 12 | 96.8% | 18.47 / 7.10 px | 0.797 | 100 / 4.58 px/f² |
| **INT8 End-to-End (54.5 FPS + Cutie + `filter-pose`)** | **2** | **98.64%** | **8** | **97.3%** | 18.47 / **7.07 px** | **0.803** | 115 / 4.70 px/f² |

*\*Motion-only RMSE spans only the 46.7–46.9% of frames covered by each animal's single longest fragment (19.77 / 19.17 px under per-fragment oracle across 18 fragments; `track_2` breaks at Frame `287`). On a real 164-frame, 5-animal visually identical zebrafish Cutie VOS recording (`820` instances, `fish_0..fish_4`), Cutie anchoring lifts scrambled 5-animal IDF1 `21.8% → 100.0%` (`659 → 0` IDSW, `0` false swap alarms), and on the real `fish_2 ↔ fish_4` swap (`f=45..64`), `cutie_mask_swap_suspect` pinpoints exact `[45, 65]` with 3+-animal conflict scoping (`82.0×` compression, bystanders untouched) and 2 scoped `Swap forward` clicks restore `95.1% → 100.0%` IDF1 (`0` IDSW, `0.00 px` RMSE). See the full walkthrough in [Real CalMS21 FastPose + Cutie Pose Cleaning](tutorials/calms21_fastpose_cutie_pose_cleaning.md).*
