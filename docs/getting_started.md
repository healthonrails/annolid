# Getting Started

Use this page as the fastest path from installation to a verified Annolid session. The goal is not to finish a full project in one pass; it is to prove that your environment opens videos, saves annotations, and can run the command-line tools you will need later.

## 20-Minute Path

1. Install Annolid with your preferred method from [Installation](installation.md).
2. Confirm commands resolve:
   - `annolid --help`
   - `annolid-run --help`
3. Launch the GUI with `annolid`.
4. Open a short sample video.
5. Label one or more instances on a representative frame (see the [Labeling Guide](labeling_guide.md) for shape choices, worked examples, and common pitfalls).
6. Run tracking/propagation and review identity consistency.
7. Export results for downstream analysis.

If this flow works, your environment is ready for full projects. If it fails, keep the video short and resolve the installation or codec issue before scaling to long recordings.

## Quick Environment Check

Recommended development setup in this repository:

```bash
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[gui]"
```

Validate:

```bash
annolid --help
annolid-run list-models
```

For a user install that does not need source editing, prefer the one-line installer or the `pip install "annolid[gui]"` path in [Installation](installation.md).

## First GUI Session Checklist

![Annolid desktop GUI displaying mouse083_task1_annotator1 with instance polygons, keypoints, behavior overlay pill, Flags dock, and Label Instances](imgs/showcase/mouse083_gui_workspace.png)

- Open a short video.
- Pick a representative seed frame.
- Add labels, polygons, boxes, keypoints, zones, or behavior flags as needed.
- Track or propagate forward/backward from the seed frame.
- Review overlap, occlusion, swaps, and high-motion sections early.
- Save LabelMe-compatible JSON files and export any analysis CSVs you need.

See the [Labeling Guide](labeling_guide.md) for detailed examples of what to label (polygons, rectangles for interactions, keypoints, zones) and pitfalls to avoid before COCO/YOLO export, the [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md) for a real worked example with live tracking results, or [Workflows](workflows.md) for detailed operating patterns.

## First CLI Session Checklist

```bash
annolid-run --help
annolid-run list-models
annolid-run help train
annolid-run help predict
annolid-run help train <model>
annolid-run help predict <model>
```

Use run-config templates under `annolid/configs/runs/` for reproducible jobs.

For built-in models, the model help view now shows a grouped quick reference
before the full option list.

If you want Annolid Bot to drive those commands for you, use the typed
`annolid_run` path described in [Annolid Agent and annolid-run](agent_annolid_run.md).

## Example Code & Runnable Notebooks

Once your environment is verified, you can script common preprocessing and analysis steps directly from Python:

```python
from annolid.data.frame_sampling import extract_frames_smart
from annolid.postprocessing.kinematics_stats import analyze_kinematics
from annolid.postprocessing.track_qc import evaluate_track_qc

# 1. Extract visually diverse frames for annotation
frames = extract_frames_smart("trial_01.mp4", algo="kmeans", num_frames=30)

# 2. Audit a tracking CSV for gaps, velocity spikes, and swap suspects
qc = evaluate_track_qc("trial_01_tracked.csv", expected_instances=2, fps=30.0)

# 3. Compute calibrated distances, speeds, and close-contact bouts
kin = analyze_kinematics("trial_01_tracked.csv", fps=30.0, px_per_cm=12.5)
```

- **Locally runnable Jupyter notebooks** (self-contained with synthetic demo data and verified plots) live in `book/tutorials/` and are published in [The Annolid Book](https://annolid.com/book/) under **Interactive Jupyter Notebooks**.
- **Cloud-GPU Colab notebooks and example code recipes** (YOLO, SAHI, batch inference, FiftyOne evaluation, embeddings, optical flow, and legacy Detectron2 patterns) are indexed in [Tutorials](tutorials.md) and the [Example Code Recipes & Notebook Migration Guide](https://annolid.com/book/content/example_code_recipes.html).

## Optional Next Layers

- Pretrained models by behavioral paradigm & few-shot fine-tuning: [Pretrained Model Zoo](model_zoo.md)
- Zone analysis and assay summaries: [Zone Analysis](zone_analysis.md)
- Video depth estimation: [Video Depth Anything](video_depth_anything.md)
- DINOv3 sparse-seed keypoint tracking: [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md)
- TAPNext ONNX point tracking: [TAPNext ONNX Point Tracking](tapnext.md)
- CoWTracker point tracking: [CoWTracker Point Tracking](cowtracker.md)
- SAM3 tracking and correction: [SAM3](sam3.md)
- Memory subsystem for reusable context: [Memory Subsystem](memory.md)
- Agent integrations and MCP tools: [MCP](mcp.md)
- Security hardening for agents/secrets: [Agent Security](agent_security.md)
- Behavior workflow tutorial (Timeline + Flags + Annolid Bot): [Behavior labeling with Timeline, Flags, and Annolid Bot](tutorials/behavior_timeline_flags_bot.md)
- Practical tutorials and notebooks: [Tutorials](tutorials.md)

## Troubleshooting

- `qtpy.QtBindingsNotFoundError`: install with `.[gui]` extra.
- Missing codecs or video issues: install FFmpeg for your platform.
- Plugin/model command errors: check active environment and run `annolid-run --help`.
- Model downloads fail on first use: keep the exact traceback and retry from the active environment; many model paths download into `~/.annolid/workspace/downloads/`.
