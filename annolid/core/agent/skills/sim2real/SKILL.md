---
name: sim2real
description: Run Annolid Sim-to-Real Studio workflows to analyze real lab videos, generate synthetic 3D Mouse/FlyBody datasets, train YOLO models, and close the sim-to-real gap iteratively.
metadata: '{"annolid":{"always":false,"tags":["sim2real","sim-to-real","synthetic","synthetic data","mujoco","mouse 3d","flybody","domain randomization","yolo_seg","yolo_pose","yolo_detect","real gap"]}}'
---

# Sim-to-Real Studio Workflow

Use this skill when the user asks to generate synthetic training data from 3D animal simulators (Mouse 3D or FlyBody 3D), analyze real lab videos for domain matching, train models on synthetic datasets, or run iterative sim-to-real evaluation loops.

## Preferred Tool: `sim2real_workflow`

Use the typed `sim2real_workflow` tool (CLI equivalent: `annolid-run sim2real ...`).

### End-to-End Lifecycle Actions

1. **Check project state**:
   - `sim2real_workflow(action="status", project_dir="...")`
2. **Sample & analyze real user videos** (diverse foreground+motion coreset frame sampling, per-video median backgrounds, body-scale & arena/camera/lighting matching):
   - `sim2real_workflow(action="sample", project_dir="...", example_videos=["/path/to/clip1.mp4"], species="mouse"|"rat"|"fly", task="yolo_pose"|"yolo_seg", export_level="instances"|"parts"|"semantic_parts"|"fine_parts"|"hierarchical_parts", pose_schema="mouse13"|"calms7"|"topdown6", sampling_strategy="diverse"|"uniform", samples_per_video=24)`
   - (`action="analyze"` also supports all sampling and matching parameters.)
3. **Generate synthetic dataset** (YOLO-Seg / YOLO-Pose / YOLO-Detect + LabelMe + `pose_schema.json` + optional COCO Keypoints / COCO-Seg + dense semantic part masks):
   - `sim2real_workflow(action="generate", project_dir="...", species="mouse"|"rat"|"fly", task="yolo_seg"|"yolo_pose"|"yolo_detect", export_level="instances"|"parts"|"semantic_parts"|"fine_parts"|"hierarchical_parts", pose_schema="mouse13"|"calms7"|"topdown6", mouse_subject_count=1..6, mouse_body_scale=0.75..1.35, arena?, camera_view?, lighting?, coat_pair?, scenarios?, frames_per_scenario?, composite_on_real_background?, export_coco?)`
4. **Iterate (generate -> train -> evaluate loop)** across **YOLO**, **DINOv3 KPSEG (`dino_kpseg`)**, or **Keypoint R-CNN (`keypoint_rcnn`)**:
   - `sim2real_workflow(action="iterate", project_dir="...", model="yolo"|"dino_kpseg"|"keypoint_rcnn", iterations=2, train_backend="colab"|"local", colab_backend="auto", accelerator="L4", epochs=50, imgsz=640, keep_runtime=true)`
5. **Evaluate trained weights on real clips**:
   - `sim2real_workflow(action="evaluate", project_dir="...", model="yolo"|"dino_kpseg"|"keypoint_rcnn", weights="...", conf=0.25)`
6. **Apply recommended domain-randomization adjustments**:
   - `sim2real_workflow(action="apply_recommendation", project_dir="...")`
7. **Build summary report**:
   - `sim2real_workflow(action="report", project_dir="...")`

## Key Parameters & Provenance Rules

- **Species**: Mouse 3D (`mouse`), Rat NCAP 3D (`rat`), or FlyBody 3D (`fly`).
- **Tasks**: `yolo_seg` (whole-animal or anatomical body-part segmentation), `yolo_pose` (multi-instance pose estimation), `yolo_detect`.
- **Export level**: `instances` (whole-animal), `parts` (4 coarse: `head/torso/limbs/tail`), `semantic_parts` (5 pose-oriented: `head/snout/ear/torso/tail`), `fine_parts` (11 mouse fine parts), or `hierarchical_parts` (parent `mouse` + 5 semantic body parts).
- **Pose schemas**: `mouse13` (13 anatomical landmarks including paws & spine), `calms7` (7 CalMS21/MARS landmarks), `topdown6` (6 dorsal landmarks).
- **Training models**: `yolo` (YOLO-Seg/Pose/Detect), `dino_kpseg` (DINOv3 keypoint pose), `keypoint_rcnn` (Torchvision COCO Keypoint R-CNN).
- **Fallback provenance (`allow_fallback`)**: Never silently pass `allow_fallback=true` without telling the user! If MuJoCo / 3D renderer dependencies are missing and fallback rendering is used, disclose clearly in the summary that outputs are fallback-rendered rather than true 3D simulator renders.
- Keep `project_dir` inside the writable workspace or allowed roots, and report exact generated dataset paths, checkpoint paths, evaluation metrics, and report files.
