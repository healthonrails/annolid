# Bidirectional Cutie (VOS Disagreement Verification)

Bidirectional Cutie runs **forward** and **reverse** Video Object Segmentation (Cutie) propagation between manual anchor seed frames, automatically verifies frames where both passes agree on mask geometry and animal identity, and isolates identity swaps, mask divergences, and missing instances into ranked review spans.

This implements the bidirectional forward-vs-reverse verification paradigm for multi-animal behavioral tracking (Wang, Quine, Jordan, Dasari, Manoli & Kirst, *bioRxiv* 2025, DOI `10.1101/2025.09.22.677949`), allowing researchers to focus human QA on the exact few percent of frames (`review_burden_pct`) where visually similar animals cross, huddle, or occlude one another.

!!! tip "Looking for a guided walkthrough?"
    Follow the [Bidirectional Cutie Step-by-Step Tutorial](tutorials/bidirectional_cutie_tutorial.md) to run your first bidirectional segment, triage spans in the GUI, and embed verification provenance into an ARRIVE 2.0 report.

---

## 1. How Bidirectional Verification Works

When two or more visually identical animals (for example, two C57BL/6 mice in a resident-intruder assay) briefly overlap, a unidirectional Cutie pass can silently swap identities and carry the flipped labels forward for the remainder of the video. Running a second independent Cutie pass **backward in time** from a verified end anchor exposes those errors immediately:

```mermaid
flowchart LR
    S0["Start Seed Frame (t = start)<br/>Verified labels: mouse_1, mouse_2"] --> FWD["Forward Cutie Pass<br/>(start → end)"]
    S1["End Seed Frame (t = end)<br/>Verified labels: mouse_1, mouse_2"] --> BWD["Reverse Cutie Pass<br/>(end → start)"]
    FWD --> CMP["compare_bidirectional_tracks()<br/>Same-label IoU & cross-label swap audit"]
    BWD --> CMP
    CMP -->|"IoU ≥ threshold & no swap"| VER["Auto-Verified Frames<br/>flags.bidirectional_verified = true"]
    CMP -->|"Swap / Divergence / Missing"| SPANS["Ranked Disagreement Spans<br/>(identity_swap > missing > divergence)"]
    SPANS --> GUI["GUI Triage / CLI / Python<br/>Accept Forward | Accept Backward | Swap IDs Here"]
    GUI --> MERGED["Verified Merged Annotations<br/>+ bidirectional_verification_report.json"]
    VER --> MERGED
```

### Frame Classification Logic

For every frame across the union of forward and reverse passes, `compare_bidirectional_tracks()` extracts whole-animal shapes (excluding zones, body-part polygons, and pose keypoints) and computes:

1. **Same-label polygon IoU** (using Shapely polygon intersection/union with automatic `make_valid` repair and bounding-box IoU fallback).
2. **Missing-instance audit**: flags any identity present in one pass but absent in the other (`missing_instance`).
3. **Cross-identity swap check**: checks whether `forward[A]` overlaps `backward[B]` above `swap_cross_iou_threshold` (default `max(0.35, iou_threshold * 0.8)`) while same-label overlap fails (`identity_swap`).
4. **Mask divergence check**: flags frames where all labels exist without a cross-swap, but `min_same_label_iou < iou_threshold` (`mask_divergence`).
5. **Span merging & ranking**: merges disagreement frames separated by at most `merge_gap_frames` (default `2`) into contiguous `DisagreementSpan` windows and ranks them by severity (`identity_swap` > `missing_instance` > `mask_divergence`), then span length, then lowest IoU.

---

## 2. When to Use Bidirectional Cutie vs. Other Repair Tools

| Scenario | Recommended Tool |
| --- | --- |
| Visually identical multi-animal recordings (2–6 mice/rats) where you want **proven verification %** and targeted swap triage | **Bidirectional Cutie** (`run_bidirectional_vos_segment` + `Analysis -> Bidirectional VOS Verification…`) |
| Auto-correcting multi-animal **pose skeleton IDs** (LabelMe, FastPose, SLEAP, DeepLabCut, COCO) using Cutie tracked masks & rescuing chimera keypoints | [Cutie Mask-Guided Pose ID Audit](cutie_pose_id_audit.md) and [Step-by-Step Tutorial](tutorials/cutie_pose_id_audit_tutorial.md) |
| Single obvious ID flip during interactive labeling | [Manual seed-frame reseeding](tutorials/segment-based-batch-tracking.md#10-repair-id-switches-with-manual-seed-frames) |
| Post-tracking rule-based identity repair using zones, size, or distance priors without rerunning VOS | [Identity Governor](identity_governor.md) (`Video Tools -> Identity Governor…`) |
| Filling empty frames or repairing localized mask defects via an agent loop | [Tracking Correction with SAM3 Bot](tutorials/tracking_correction_with_sam3_bot.md) |

You can also **combine** these workflows: run Bidirectional Cutie to verify >95% of frames automatically, resolve the few flagged spans in the GUI dialog, and run Track QC (`Analysis -> Analysis & Reporting Studio…`) on the verified output folder.

---

## 3. Interfaces at a Glance

### A. Desktop GUI (`Analysis -> Bidirectional VOS Verification…`)

The non-modal **Bidirectional VOS Verification & Swap Triage** dialog (`annolid.gui.widgets.bidirectional_verify_dialog.BidirectionalVerifyDialog`) works in lean `annolid[gui]` installations with zero PyTorch dependency at review time:

- **Inputs**:
  - **Forward Folder**: LabelMe `.json` directory or `AnnotationStore` (`*_annotations.ndjson`) folder from the forward pass.
  - **Backward Folder**: Annotation folder from the reverse pass.
  - **Merged Output** *(optional, required for resolution actions)*: destination folder stamped with `flags.bidirectional_verified`.
  - **Min IoU** (default `0.50`) and **Merge gap (frames)** (default `2`).
- **Disagreement Table**: Lists every span with `Rank`, `Frame Span`, `Kind`, `Min IoU`, `Affected` instances, and `Summary`.
- **Side-by-Side Mask Preview**: Clicking any span row renders **Forward Pass** and **Backward Pass** polygon overlays at the span's midpoint frame side by side so you can immediately spot swapped colors/labels or mask drift.
- **Resolution Actions**:
  - **Jump to Midpoint Frame** (or double-click any row): jumps the main Annolid video canvas directly to `span.midpoint_frame`.
  - **Accept Forward for Span**: copies forward-pass annotations across `[frame_start, frame_end]` into Merged Output and stamps `bidirectional_verified: true`, `bidirectional_status: "resolved_forward"`.
  - **Accept Backward for Span**: copies backward-pass annotations across `[frame_start, frame_end]` into Merged Output and stamps `bidirectional_verified: true`, `bidirectional_status: "resolved_backward"`.
  - **Swap IDs Here**: swaps the two affected instance labels (`label_a <-> label_b`, plus child body-part labels `label_a:part <-> label_b:part`) from the forward pass into Merged Output and stamps `bidirectional_status: "swapped_<label_a>_<label_b>"`.

### B. CLI (`annolid-run verify-bidirectional`)

Compare any two tracking directories from the terminal or batch scripts:

```bash
annolid-run verify-bidirectional ./forward_pass ./backward_pass \
    --iou-threshold 0.5 \
    --merge-gap-frames 2 \
    --merged-out ./verified_merged \
    --out ./bidirectional_verification_report.json
```

| Flag | Default | Description |
| --- | --- | --- |
| `forward_dir` | *(required)* | Annotation directory (`.json` and/or `*_annotations.ndjson`) from the forward tracking pass. |
| `backward_dir` | *(required)* | Annotation directory from the reverse tracking pass. |
| `--iou-threshold` | `0.5` | Minimum same-identity polygon IoU required to auto-verify a frame. |
| `--merge-gap-frames` | `2` | Maximum gap (in frames) between disagreements merged into one review span. |
| `--start-frame` | `None` | Optional inclusive start frame bound. |
| `--end-frame` | `None` | Optional inclusive end frame bound. |
| `--merged-out` | `None` | Output directory receiving merged LabelMe JSON frames stamped with `bidirectional_verified` flags. |
| `--out` | `None` | Path to write the atomic JSON verification report (`bidirectional_verification/v1`). |
| `--json` | `False` | Print the structured JSON report to `stdout` instead of the human-readable summary. |

### C. Python API

#### 1. End-to-End Bidirectional Cutie Segment Runner

```python
from annolid.tracking.bidirectional_cutie import run_bidirectional_vos_segment

result = run_bidirectional_vos_segment(
    video_path="session.mp4",
    start_seed_json="seeds/session_000000000.json",
    end_seed_json="seeds/session_000003000.json",
    output_dir="runs/seg_0000_3000",
    start_frame=0,
    end_frame=3000,          # inclusive; pass -1 for last frame of video
    iou_threshold=0.5,
    merge_gap_frames=2,
    device="auto",           # "auto" | "cuda" | "mps" | "cpu"
)

print(f"Verified: {result.verified_frame_pct:.2f}%")
print(f"Review burden: {result.review_burden_pct:.2f}% ({len(result.spans)} spans)")
```

`run_bidirectional_vos_segment()` automatically:

1. Reads RGB frames across the **inclusive** range `[start_frame, end_frame]` (normalizing `end_frame=-1` to `total_frames - 1`).
2. Runs Cutie forward (`start_frame -> end_frame`) initialized from `start_seed_json` under `torch.inference_mode()`.
3. Runs a fresh Cutie `InferenceCore` instance backward (`end_frame -> start_frame`) initialized from `end_seed_json`.
4. Atomically writes `<output_dir>/forward/*.json` and `<output_dir>/backward/*.json`.
5. Runs `compare_bidirectional_tracks()` to produce `<output_dir>/verified/*.json` and `<output_dir>/bidirectional_verification_report.json`.

!!! note "Custom / Non-Cutie Backends"
    You can pass a custom `propagate_fn(frame_sequence, seed_payload, direction) -> dict[int, dict]` into `run_bidirectional_vos_segment()` to run bidirectional verification with SAM2/SAM3, YOLO, or synthetic unit-test trackers while reusing the exact same verification and report pipeline.

#### 2. Verification & Resolution Primitives

```python
from annolid.postprocessing.bidirectional_verification import (
    compare_bidirectional_tracks,
    format_bidirectional_summary,
    resolve_disagreement_span,
    swap_span_identities,
)

# Compare existing forward & backward directories (supports .json and *_annotations.ndjson)
res = compare_bidirectional_tracks(
    "runs/seg_0000_3000/forward",
    "runs/seg_0000_3000/backward",
    iou_threshold=0.5,
    merge_gap_frames=2,
    merged_output_dir="runs/seg_0000_3000/verified",
    report_path="runs/seg_0000_3000/bidirectional_verification_report.json",
)
print(format_bidirectional_summary(res))

# Resolve a specific span by choosing the reverse pass
resolve_disagreement_span(
    merged_dir="runs/seg_0000_3000/verified",
    forward_dir="runs/seg_0000_3000/forward",
    backward_dir="runs/seg_0000_3000/backward",
    frame_start=1420,
    frame_end=1465,
    choice="backward",
)

# Or swap two flipped identities (and their child body-part shapes) directly
swap_span_identities(
    merged_dir="runs/seg_0000_3000/verified",
    source_dir="runs/seg_0000_3000/forward",
    frame_start=2110,
    frame_end=2150,
    label_a="mouse_1",
    label_b="mouse_2",
)
```

---

## 4. Output Folder Structure & JSON Report Schema

Running `run_bidirectional_vos_segment()` writes a clean, auditable folder layout:

```text
runs/seg_0000_3000/
├── forward/                                  # Forward Cutie LabelMe JSONs
├── backward/                                 # Reverse Cutie LabelMe JSONs
├── verified/                                 # Merged JSONs with bidirectional_verified flags
└── bidirectional_verification_report.json    # Structured audit report (bidirectional_verification/v1)
```

### Frame-Level Flags in `verified/*.json`

Every merged frame carries two audit flags inside `"flags"`:

- `"bidirectional_verified"`: `true` when forward and backward agreed (or after human span resolution), `false` when still awaiting review.
- `"bidirectional_status"`: one of `"agreed"`, `"identity_swap"`, `"mask_divergence"`, `"missing_instance"`, `"resolved_forward"`, `"resolved_backward"`, or `"swapped_<label_a>_<label_b>"`.

### Report JSON Schema (`bidirectional_verification/v1`)

```json
{
  "schema": "bidirectional_verification/v1",
  "forward_dir": "/path/to/forward",
  "backward_dir": "/path/to/backward",
  "iou_threshold": 0.5,
  "total_frames": 3001,
  "agreed_frames": 2956,
  "disagreement_frames": 45,
  "identity_swap_frames": 32,
  "mask_divergence_frames": 13,
  "missing_instance_frames": 0,
  "verified_frame_pct": 98.5005,
  "review_burden_pct": 1.4995,
  "span_count": 2,
  "spans": [
    {
      "rank": 1,
      "frame_start": 1420,
      "frame_end": 1451,
      "midpoint_frame": 1435,
      "frame_count": 32,
      "kind": "identity_swap",
      "min_iou": 0.0412,
      "affected_instances": ["mouse_1", "mouse_2"],
      "swapped_pairs": [["mouse_1", "mouse_2"]],
      "summary": "Probable identity swap (mouse_1<->mouse_2) across frames 1420-1451"
    }
  ],
  "merged_output_dir": "/path/to/verified",
  "report_path": "/path/to/bidirectional_verification_report.json"
}
```

---

## 5. ARRIVE 2.0 Methods & Provenance Reporting

Pass the bidirectional verification summary into `build_unified_analysis_report()` so your HTML5/Markdown/JSON report automatically documents tracking quality in its ARRIVE 2.0 Methods & Provenance Card:

```python
from annolid.services.unified_reporting import build_unified_analysis_report

artifacts = build_unified_analysis_report(
    "runs/seg_0000_3000/verified",
    output_dir="runs/seg_0000_3000/report",
    fps=30.0,
    bidirectional_summary={
        "bidirectional_verified_frame_pct": round(result.verified_frame_pct, 2),
        "human_reviewed_spans": len(result.spans),
    },
)
```

---

## 6. Parameter Tuning & Troubleshooting

### Recommended Settings

- **Segment length**: For 30 fps rodent videos, split long recordings into **5–15 minute segments** (9,000–27,000 frames) with clean, non-overlapping boundary seed frames. Shorter segments cap drift and isolate swaps cleanly.
- **`iou_threshold`**:
  - `0.50` (default): balanced default for standard overhead mouse/rat assays.
  - `0.40`: helpful for small or very fast-moving animals (e.g. *Drosophila*, zebrafish) where minor boundary jitter is expected.
  - `0.65`: stricter mask-shape audit when precise body area or posture contours matter.
- **`merge_gap_frames`**: Keep at `2`–`5` frames so brief 1-frame flickers during an interaction are grouped into a single review span instead of fragmenting your triage queue.

### Common Issues & Fixes

- **Entire segment flagged as `identity_swap`**: Check `start_seed_json` and `end_seed_json`. This almost always means the two animals' labels (`mouse_1` vs. `mouse_2`) were inverted on the end seed frame relative to the start seed frame. Fix the end seed labels and rerun.
- **Both passes drifted during a long huddling bout**: Neither **Accept Forward** nor **Accept Backward** is correct across the whole span. Click **Jump to Midpoint Frame**, manually label the midpoint frame in the Annolid canvas (`Ctrl+S`), and rerun `run_bidirectional_vos_segment()` on the two shorter sub-segments `[start, mid]` and `[mid, end]`.
- **`Seed payload ... contains no whole-animal polygon shapes`**: Ensure your seed JSON contains closed polygons (`>= 3` points) representing whole instances, not only point keypoints or zone shapes.
- **Body-part shapes (`mouse_1:nose`, `mouse_1:tail_base`)**: Whole-animal verification intentionally excludes child body-part shapes when measuring instance IoU so small limbs do not trigger false divergences, while `swap_span_identities()` automatically swaps both the parent label (`mouse_1 <-> mouse_2`) and matching child body-part prefixes (`mouse_1:nose <-> mouse_2:nose`).
- **Missing PyTorch/Cutie runtime**: The verification and GUI triage tools (`compare_bidirectional_tracks`, `annolid-run verify-bidirectional`, `BidirectionalVerifyDialog`) run in lean `annolid[gui]` installs with no PyTorch required. Only Cutie propagation (`run_bidirectional_vos_segment` with the default backend) requires PyTorch and the Cutie weights (see [Installation](installation.md)).

---

## Related Documentation

- [Step-by-Step Tutorial: Bidirectional Cutie Tracking & Swap Triage](tutorials/bidirectional_cutie_tutorial.md)
- [Segment-Based Batch Tracking](tutorials/segment-based-batch-tracking.md)
- [Identity Governor](identity_governor.md)
- [Reporting, Statistics & Analysis Studio](reporting_and_statistics.md)
