---
name: sim2real
description: Sample user videos, generate environment-matched 3D Mouse/Rat/FlyBody synthetic datasets for anatomical body parts or pose estimation, and train/evaluate YOLO, DINOv3 KPSEG, or Keypoint R-CNN models.
metadata: '{"annolid":{"always":false,"tags":["sim2real","sim-to-real","synthetic","synthetic data","mujoco","mouse 3d","3d mouse simulation","flybody","sample videos","body parts","body part segmentation","pose estimation","keypoint","mouse13","calms7","dino_kpseg","keypoint_rcnn","domain randomization","yolo_seg","yolo_pose","yolo_detect","real gap"]}}'
---

# Sim-to-Real Studio Workflow

Use `sim2real_workflow` (CLI: `annolid-run sim2real ...`) and GUI `gui_open_sim2real_studio` (or `/sim2real`) when the user asks to sample real videos, build matching 3D Mouse/Rat/FlyBody synthetic datasets, or train/evaluate anatomical body-part or pose estimation models.

## Fast Path

1. **Readiness check**: `sim2real_workflow(action="preflight")` verifies Playwright Chromium 3D rendering, local PyTorch/Ultralytics, Colab sign-in, and active GUI video.
2. **One-shot pipeline** (`action="run_pipeline"`):
   - Body parts: `goal="body_parts"` (5 semantic parts), `"fine_body_parts"` (11 parts), or `"hierarchical_body_parts"` (mouse + 5 parts) with `model="yolo"`.
   - Pose estimation: `goal="pose"`, `pose_schema="mouse13"|"calms7"|"topdown6"`, `model="yolo"|"dino_kpseg"|"keypoint_rcnn"`.
   - Pass `example_videos=[...]` or `video_dir="..."` (in GUI, omitting both falls back to the open video). Omitting `project_dir` auto-creates a folder under workspace `sim2real_projects/`. Pass `train=false` to stop after dataset generation.
3. **Non-blocking runs**: pass `background=true` on `run_pipeline`, `generate`, `iterate`, or `evaluate`, then monitor via `action="job_status"`, `"list_jobs"`, or `"cancel_job"`.

## Step-by-Step Actions & Safety

- Stepwise lifecycle: `status` → `sample`/`analyze` → `generate` → `iterate` → `evaluate` → `apply_recommendation` → `report`.
- **Fallback provenance**: Never silently pass `allow_fallback=true` without telling the user; if `used_fallback_renderer=true`, explicitly disclose that outputs are procedural fallback renders rather than true 3D simulator renders.
- Keep `project_dir` and `output_dir` inside the writable workspace, and report exact dataset paths, sampled-frame manifests, checkpoints, metrics, and reports.
