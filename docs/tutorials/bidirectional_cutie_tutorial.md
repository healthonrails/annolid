# Step-by-Step Tutorial: Bidirectional Cutie Tracking & Swap Triage

This tutorial walks through the complete **Bidirectional Cutie** workflow for multi-animal video tracking—from labeling boundary anchor seeds and running forward/reverse Cutie passes to triaging identity swaps in the GUI and exporting an ARRIVE 2.0-ready report.

By the end of this walkthrough you will be able to:

1. Prepare verified start and end anchor seed frames for a multi-animal video segment.
2. Run forward and reverse Cutie propagation with `run_bidirectional_vos_segment()`.
3. Audit agreement (`verified_frame_pct`) and human review burden (`review_burden_pct`) from the CLI (`annolid-run verify-bidirectional`).
4. Inspect side-by-side forward vs. reverse masks and resolve swaps in the GUI (`Analysis -> Bidirectional VOS Verification…`).
5. Scale across multi-segment long recordings and include verification provenance in your unified scientific report.

For architecture details and the complete API reference, see [Bidirectional Cutie (VOS Disagreement Verification)](../bidirectional_cutie.md).

---

## Prerequisites

- **Annolid installed** in a virtual environment (`.venv`). See [Installation](../installation.md).
- For **verification, CLI auditing, and GUI triage**: lean `annolid[gui]` is sufficient (no GPU or PyTorch required).
- For **running Cutie propagation** (`run_bidirectional_vos_segment` with the default Cutie backend): PyTorch (`cuda`, `mps`, or `cpu`) and Cutie dependencies installed.
- A multi-animal video (e.g., `resident_intruder.mp4` with two visually similar mice).

!!! tip "Want to try the full workflow in 5 seconds without a GPU or video?"
    Jump to [Step 2B: Offline Dry-Run Demo Script](#step-2b-run-an-offline-dry-run-demo-no-gpu-needed) to synthesize a 2-mouse crossing video and run every step locally on CPU.

---

## Step 1: Choose a Segment & Label Two Boundary Seed Frames

Bidirectional Cutie anchors tracking at **both ends** of a video segment `[start_frame, end_frame]`.

1. Launch Annolid:

   ```bash
   source .venv/bin/activate
   annolid
   ```

2. Open your video (**`File -> Open Video`**) and navigate to your chosen `start_frame` (for example, frame `0`, or the first frame where both animals are clearly separated and unobstructed).
3. Draw closed **Polygon** shapes (`Ctrl+N`) or use **AI Polygon / SAM** around each whole animal:
   - Label animal 1: `mouse_1`
   - Label animal 2: `mouse_2`
4. Save the frame annotation (`Ctrl+S`), producing e.g. `seeds/resident_intruder_000000000.json`.
5. Scrub forward to your segment's `end_frame` (for example, frame `3000`, about 100 seconds at 30 fps—or up to 15 minutes for clean overhead cages). Pick a frame where the animals are again clearly separated.
6. Label the **exact same physical animals** with the **exact same label strings** (`mouse_1`, `mouse_2`) and save (`Ctrl+S`), producing e.g. `seeds/resident_intruder_000003000.json`.

!!! warning "Double-check identity consistency between start and end seeds"
    Before launching Cutie, confirm that `mouse_1` on `end_frame` is truly the same individual as `mouse_1` on `start_frame` (e.g., using tail mark, ear notch, dye mark, or careful visual tracking). If the two end-seed labels are accidentally swapped, forward and backward passes will disagree across the entire segment.

---

## Step 2A: Run Bidirectional Cutie Propagation (GPU / CPU)

Run both the forward pass (`start_frame -> end_frame`), the reverse pass (`end_frame -> start_frame`), and automatic disagreement verification in one script:

```python
from annolid.tracking.bidirectional_cutie import run_bidirectional_vos_segment
from annolid.postprocessing.bidirectional_verification import (
    format_bidirectional_summary,
)

result = run_bidirectional_vos_segment(
    video_path="data/resident_intruder.mp4",
    start_seed_json="seeds/resident_intruder_000000000.json",
    end_seed_json="seeds/resident_intruder_000003000.json",
    output_dir="runs/seg_0000_3000",
    start_frame=0,
    end_frame=3000,         # inclusive; use -1 for the final frame of the video
    iou_threshold=0.50,
    merge_gap_frames=2,
    device="auto",          # auto-selects CUDA, Apple MPS, or CPU
)

print(format_bidirectional_summary(result))
```

When this finishes, `runs/seg_0000_3000/` contains:

```text
runs/seg_0000_3000/
├── forward/                                  # Forward Cutie predictions (0 → 3000)
├── backward/                                 # Reverse Cutie predictions (3000 → 0)
├── verified/                                 # Merged predictions stamped with bidirectional_verified
└── bidirectional_verification_report.json    # Ranked disagreement spans & metrics
```

---

## Step 2B: Run an Offline Dry-Run Demo (No GPU Needed)

If you want to practice the full CLI + GUI triage loop right now without downloading Cutie weights or using a GPU, save and run the following self-contained script. It creates a tiny 20-frame video, simulates a forward pass that suffers an identity swap on frames `10–14`, and runs the real bidirectional verification pipeline:

```python
from pathlib import Path
import json
import cv2
import numpy as np

from annolid.tracking.bidirectional_cutie import run_bidirectional_vos_segment
from annolid.postprocessing.bidirectional_verification import (
    format_bidirectional_summary,
)

demo_dir = Path("bidirectional_demo")
demo_dir.mkdir(exist_ok=True)
video_path = demo_dir / "two_mice_demo.mp4"

# 1. Create a 20-frame synthetic video
writer = cv2.VideoWriter(
    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (240, 160)
)
for _ in range(20):
    writer.write(np.full((160, 240, 3), 230, dtype=np.uint8))
writer.release()

def rect_shape(label: str, x0: float, y0: float) -> dict:
    return {
        "label": label,
        "shape_type": "polygon",
        "points": [[x0, y0], [x0 + 36, y0], [x0 + 36, y0 + 28], [x0, y0 + 28]],
        "flags": {},
    }

def frame_payload(fnum: int, swap: bool = False) -> dict:
    l_top, l_bot = ("mouse_2", "mouse_1") if swap else ("mouse_1", "mouse_2")
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": [rect_shape(l_top, 40 + fnum * 5, 35), rect_shape(l_bot, 40 + fnum * 5, 95)],
        "imagePath": f"two_mice_demo_{fnum:09d}.png",
        "imageData": None,
        "imageHeight": 160,
        "imageWidth": 240,
    }

# 2. Write verified boundary seed JSONs for frames 0 and 19
start_seed = demo_dir / "seed_start.json"
end_seed = demo_dir / "seed_end.json"
start_seed.write_text(json.dumps(frame_payload(0)), encoding="utf-8")
end_seed.write_text(json.dumps(frame_payload(19)), encoding="utf-8")

# 3. Simulate forward swap on frames 10..14 while backward stays clean
def mock_propagate(frame_seq, _seed, direction):
    return {
        fnum: frame_payload(fnum, swap=(direction == "forward" and 10 <= fnum <= 14))
        for fnum, _rgb in frame_seq
    }

res = run_bidirectional_vos_segment(
    video_path,
    start_seed_json=start_seed,
    end_seed_json=end_seed,
    output_dir=demo_dir / "out",
    start_frame=0,
    end_frame=19,
    propagate_fn=mock_propagate,
)
print(format_bidirectional_summary(res))
```

Expected summary output:

```text
Bidirectional Verification: 15/20 frames verified (75.00%), review burden = 25.00%
Disagreements: 5 frame(s) across 1 span(s) [swaps=5, divergence=0, missing=0]
  #1 [10-14] (5f, identity_swap, min_iou=0.00): Probable identity swap (mouse_1<->mouse_2) across frames 10-14
Merged output: .../bidirectional_demo/out/verified
Report JSON:   .../bidirectional_demo/out/bidirectional_verification_report.json
```

---

## Step 3: Re-Audit or Re-Threshold from the CLI

You can compare any existing forward and backward tracking folders (or re-evaluate with a stricter/looser IoU threshold without rerunning Cutie) using `annolid-run verify-bidirectional`:

```bash
annolid-run verify-bidirectional \
    runs/seg_0000_3000/forward \
    runs/seg_0000_3000/backward \
    --iou-threshold 0.50 \
    --merge-gap-frames 2 \
    --merged-out runs/seg_0000_3000/verified \
    --out runs/seg_0000_3000/bidirectional_verification_report.json
```

For automated scripts or CI pipelines, add `--json` to emit the structured `bidirectional_verification/v1` payload directly to `stdout`:

```bash
annolid-run verify-bidirectional \
    runs/seg_0000_3000/forward \
    runs/seg_0000_3000/backward \
    --json
```

---

## Step 4: Inspect & Resolve Disagreement Spans in the GUI

1. Open your video in Annolid (`annolid`).
2. From the top menu bar, open **`Analysis -> Bidirectional VOS Verification…`**.
3. Fill in the three folder fields:
   - **Forward Folder**: `runs/seg_0000_3000/forward`
   - **Backward Folder**: `runs/seg_0000_3000/backward`
   - **Merged Output**: `runs/seg_0000_3000/verified`
4. Adjust **Min IoU** (`0.50`) and **Merge gap (frames)** (`2`) if desired, then click **Compare Passes**.
5. Review the summary line at the top (verified frame percentage and review burden) and walk down the ranked disagreement table starting at **Rank #1** (`identity_swap` spans are prioritized first):
   - **Click a span row** to inspect the side-by-side **Forward Pass** and **Backward Pass** mask preview canvases at the span's midpoint frame.
   - **Double-click the row** (or click **Jump to Midpoint Frame**) to view the actual video frame on the main Annolid canvas.
6. Choose the appropriate one-click resolution button for the selected span:

   | What You See at the Midpoint Frame | Button to Click | Effect on Merged Output |
   | --- | --- | --- |
   | Forward pass masks and labels are correct; reverse pass drifted/swapped | **Accept Forward for Span** | Writes forward pass JSONs for `[frame_start, frame_end]` with `bidirectional_status = "resolved_forward"` |
   | Reverse pass masks and labels are correct; forward pass drifted/swapped | **Accept Backward for Span** | Writes backward pass JSONs for `[frame_start, frame_end]` with `bidirectional_status = "resolved_backward"` |
   | Forward pass masks are tighter, but `mouse_1` and `mouse_2` flipped labels | **Swap IDs Here** | Swaps `mouse_1 <-> mouse_2` (plus child body-part labels like `mouse_1:nose <-> mouse_2:nose`) into Merged Output with `bidirectional_status = "swapped_mouse_1_mouse_2"` |
   | **Both** passes lost track inside a long huddling bout | Manually label midpoint frame in canvas (`Ctrl+S`), then split segment | Rerun `run_bidirectional_vos_segment()` on `[start, mid]` and `[mid, end]` using the newly labeled midpoint as a verified anchor |

7. After resolving all spans, click **Close**. Every frame inside `runs/seg_0000_3000/verified/` now carries `"bidirectional_verified": true`.

---

## Step 5: Scale to Long Videos (Multi-Segment Batch Pipeline)

For a 30-minute (54,000-frame at 30 fps) recording, label anchor seed frames every ~10 minutes (for example, frames `0`, `18000`, `36000`, `53999`) where the animals are separated, then process each segment in a loop:

```python
from pathlib import Path
from annolid.tracking.bidirectional_cutie import run_bidirectional_vos_segment

video = Path("data/long_session.mp4")
anchors = [
    (0, Path("seeds/long_session_000000000.json")),
    (18000, Path("seeds/long_session_000018000.json")),
    (36000, Path("seeds/long_session_000036000.json")),
    (53999, Path("seeds/long_session_000053999.json")),
]

total_frames = 0
total_verified = 0
total_spans = 0

for (f_start, seed_start), (f_end, seed_end) in zip(anchors[:-1], anchors[1:]):
    seg_dir = Path(f"runs/seg_{f_start:06d}_{f_end:06d}")
    res = run_bidirectional_vos_segment(
        video,
        start_seed_json=seed_start,
        end_seed_json=seed_end,
        output_dir=seg_dir,
        start_frame=f_start,
        end_frame=f_end,
        iou_threshold=0.50,
        merge_gap_frames=2,
        device="auto",
    )
    total_frames += res.total_frames
    total_verified += res.agreed_frames
    total_spans += len(res.spans)
    print(
        f"[{f_start}-{f_end}] verified={res.verified_frame_pct:.2f}% "
        f"spans={len(res.spans)}"
    )

overall_pct = 100.0 * total_verified / max(1, total_frames)
print(f"Overall auto-verified: {overall_pct:.2f}% across {total_spans} review span(s)")
```

!!! tip "Prevent computer sleep on overnight multi-segment runs"
    On macOS, launch your batch script with `caffeinate -dimsu python run_bidirectional_batch.py`. See [Overnight Runs and Computer Sleep](segment-based-batch-tracking.md#14-overnight-runs-and-computer-sleep).

---

## Step 6: Run Downstream QC & Attach ARRIVE 2.0 Provenance

Once your spans are resolved in `verified/`:

1. **Audit tracking kinematics & gaps** using Track QC (`Analysis -> Analysis & Reporting Studio…`) or CLI:

   ```bash
   annolid-run track-qc runs/seg_0000_3000/verified --expected-instances 2
   ```

2. **Generate a Unified HTML5/SVG Report with ARRIVE 2.0 Bidirectional Provenance**:

   ```python
   from annolid.services.unified_reporting import build_unified_analysis_report

   artifacts = build_unified_analysis_report(
       "runs/seg_0000_3000/verified",
       output_dir="runs/seg_0000_3000/unified_report",
       fps=30.0,
       bidirectional_summary={
           "bidirectional_verified_frame_pct": round(result.verified_frame_pct, 2),
           "human_reviewed_spans": len(result.spans),
       },
   )
   print("Report written to:", artifacts.html_path)
   ```

The generated `analysis_report.html` and `analysis_report.json` record both the exact percentage of bidirectionally verified frames and the number of human-adjudicated spans directly inside the **ARRIVE 2.0 Methods & Provenance Card**.

---

## Step 7: Publication-Ready Checklist

- [ ] Start and end boundary seeds use identical instance labels for the same physical individuals.
- [ ] `bidirectional_verification_report.json` archived alongside the verified annotations folder.
- [ ] Every `identity_swap` and `missing_instance` span triaged via **Accept Forward**, **Accept Backward**, **Swap IDs Here**, or midpoint reseed.
- [ ] Downstream zone analysis, kinematics, and ethograms computed **only** from the verified merged folder (never raw unverified single-pass outputs).
- [ ] `bidirectional_verified_frame_pct` and `human_reviewed_spans` included in your ARRIVE 2.0 report or manuscript Methods section.
