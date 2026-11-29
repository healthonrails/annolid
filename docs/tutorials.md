# Tutorials

This page points to practical tutorial material that exists in the repository today. Use [Getting Started](getting_started.md) first if you have not yet verified that Annolid opens a video and saves annotations in your environment.

## Choose a Tutorial Path

| If you need to... | Use |
| --- | --- |
| Understand what to label, which shapes to use, and pitfalls to avoid | [Labeling Guide](labeling_guide.md) |
| Follow a complete worked real-data demo (polygons, 14 keypoints, QC, zones, report) | [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md) |
| Train FastPose models, run ONNX/INT8 inference, benchmark vs. SLEAP, and build HTML reports | [FastPose Studio End-to-End GUI Tutorial (with generated dataset)](tutorials/fastpose_studio_tutorial.md) |
| Create, customize, and drive 3D Mouse, Rat, and *Drosophila* digital twins (GUI, Sim-to-Real, Real-to-Sim & Python) | [Create 3D Animal Digital Twins Step-by-Step Tutorial](tutorials/create_3d_animal_digital_twins.md) |
| Learn the basic GUI tracking loop | [Tracking four interacting mice with one labeled frame](https://youtu.be/PNbPA649r78) and [Workflows](workflows.md) |
| Downsample or preprocess videos | [GUI video downsample workflow](tutorials/video_downsample_workflow.md) and [Video Processing with FFmpeg](tutorials/video_ffmpeg_processing.md) |
| Speed up CUTIE tracking | [Segment-based batch tracking](tutorials/segment-based-batch-tracking.md#11-reduce-cutie-analysis-time) and [GUI video downsample workflow](tutorials/video_downsample_workflow.md#practical-presets) |
| Track sparse body-part keypoints without training a pose model | [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md), [TAPNext ONNX point tracking](tapnext.md), or [CoWTracker point tracking](cowtracker.md) |
| Score behavior events | [Behavior labeling with Timeline, Flags, and Annolid Bot](tutorials/behavior_timeline_flags_bot.md) |
| Define zones and export zone metrics | [Draw zones quickstart](tutorials/draw_zones_quickstart.md) and [Zone analysis workflow](tutorials/zone_analysis_workflow.md) |
| Correct CUTIE ID switches, drift, or missing frames | [Segment-based batch tracking](tutorials/segment-based-batch-tracking.md#10-repair-id-switches-with-manual-seed-frames) and [Tracking correction with SAM3 Agent and Annolid Bot](tutorials/tracking_correction_with_sam3_bot.md) |
| Train or evaluate models | [Google Colab Training and Inference](google_colab.md), notebook tutorials in `docs/tutorials/`, and model-specific `annolid-run help` output |
| Run realtime camera workflows | [Realtime Wireless Camera Detection](tutorials/realtime_wireless_camera_detection.md) and [Multi-Camera Realtime Detection](tutorials/multi_camera_realtime.md) |

## Video Walkthroughs

![Annolid Track Animals dialog with model, video, checkpoint, and output controls](imgs/track_animals.png)

- [Tracking four interacting mice with one labeled frame](https://youtu.be/PNbPA649r78)
- [Annolid YouTube channel](https://www.youtube.com/@annolid)
- [Annolid playlist](https://www.youtube.com/embed/videoseries?list=PLYp4D9Y-8_dRXPOtfGu48W5ENtfKn-Owc)

## Focused Markdown Tutorials

- [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md)
- [FastPose Studio Tutorial: End-to-End Pose Training, Inference, Processing & Reports](tutorials/fastpose_studio_tutorial.md)
- [Step-by-Step Tutorial: Creating 3D Animal Digital Twins in Annolid](tutorials/create_3d_animal_digital_twins.md)
- [GUI video downsample workflow (single video + batch overrides)](tutorials/video_downsample_workflow.md)
- [Behavior labeling with Timeline, Flags, and Annolid Bot](tutorials/behavior_timeline_flags_bot.md)
- [Segment-based batch tracking](tutorials/segment-based-batch-tracking.md)
- [Tracking correction with SAM3 Agent and Annolid Bot](tutorials/tracking_correction_with_sam3_bot.md)
- [Draw zones quickstart (GUI)](tutorials/draw_zones_quickstart.md)
- [Zone analysis workflow](tutorials/zone_analysis_workflow.md)
- [TCN behavior classification from pose features](tutorials/tcn_behavior_pipeline.md)
- [Multi-camera realtime detection](tutorials/multi_camera_realtime.md)
- [LabelMe to YOLO class mapping](tutorials/Labelme_to_YOLO_class_map.md)
- [Sandboxed shell for Annolid Bot](tutorials/sandboxed_shell.md)
- [MCP setup and usage](mcp.md)
- [Video Depth Anything](video_depth_anything.md)
- [SAM 3D integration](sam3d.md)
- [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md)
- [TAPNext ONNX point tracking](tapnext.md)
- [CoWTracker point tracking](cowtracker.md)
- [Large TIFF and atlas overlays](atlas_overlay_workflow.md)

## Notebook Tutorials in `docs/tutorials/`

Representative notebooks currently tracked in the repo:

- `docs/tutorials/Annolid_Colab_Train_and_Inference.ipynb`
- `docs/tutorials/Extract_frames_from_a_video.ipynb`
- `docs/tutorials/yolov8_tracking_tutorial.ipynb`
- `docs/tutorials/Annolid_video_batch_inference.ipynb`
- `docs/tutorials/Annolid_model_evaluation.ipynb`
- `docs/tutorials/Annolid_Pose_Estimation_on_YOLO_Tutorial.ipynb`
- `docs/tutorials/Annolid_Instance_Segmentation_on_YOLO_Tutorial.ipynb`
- `docs/tutorials/YOLO_SAHI_inference_for_ultralytics.ipynb`
- `docs/tutorials/zero_shot_object_detection_and_tracking_with_grounding_dino.ipynb`
- `docs/tutorials/RAFT_optical_flow.ipynb`
- `docs/tutorials/Annolid_behavior_video_classification_on_slowfast.ipynb`

## How To Choose

- Start with the GUI/video workflow if you are labeling or reviewing data interactively.
- Use the notebook tutorials when you need training, evaluation, or post-processing examples.
- Use the markdown guides when you need an operational setup such as MCP, sandboxed shell execution, or batch tracking.
- Use `annolid-run help train <model>` or `annolid-run help predict <model>` when a tutorial mentions a model backend and you need the current command-line options.

## Repository-first Note

Some older docs still link to historical book content, but the current maintained tutorial sources for this repo live under `docs/` and `docs/tutorials/`.
