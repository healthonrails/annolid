# Tutorials

This page points to practical tutorial material that exists in the repository today. Use [Getting Started](getting_started.md) first if you have not yet verified that Annolid opens a video and saves annotations in your environment.

## Choose a Tutorial Path

| If you need to... | Use |
| --- | --- |
| Understand what to label, which shapes to use, and pitfalls to avoid | [Labeling Guide](labeling_guide.md) |
| Generate images on a blank canvas or non-destructively edit/inpaint video frames (auto-cached DreamLite2 INT8 ONNX, studio dock, brush masks, Before/After wipe & audio-preserving MP4 export) | [Canvas Image Creation & Video Frame Editing with ByteDance/DreamLite2 (Step-by-Step Tutorial)](tutorials/canvas_video_frame_editing_tutorial.md) |
| Reuse pretrained weights by behavioral paradigm or fine-tune on 20–50 frames | [Pretrained Model Zoo](model_zoo.md) |
| Follow a complete worked real-data demo (polygons, 14 keypoints, QC, zones, report) | [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md) |
| Train FastPose models, run ONNX/INT8 inference, benchmark vs. SLEAP, and build HTML reports | [FastPose Studio End-to-End GUI Tutorial (with generated dataset)](tutorials/fastpose_studio_tutorial.md) |
| Discover behavioral syllables from tracked keypoints (PCA, κ scan, Student-*t* SLDS, ΔP syntax & cohort stats) | [Keypoint-MoSeq Studio Tutorial (GUI & CLI)](tutorials/keypoint_moseq_studio_tutorial.md) and [Keypoint-MoSeq Reference Guide](keypoint_moseq.md) |
| Create, customize, and drive 3D Mouse, Rat, and *Drosophila* digital twins (GUI, Sim-to-Real, Real-to-Sim & Python) | [Create 3D Animal Digital Twins Step-by-Step Tutorial](tutorials/create_3d_animal_digital_twins.md) |
| Learn the basic GUI tracking loop | [Tracking four interacting mice with one labeled frame](https://youtu.be/PNbPA649r78) and [Workflows](workflows.md) |
| Downsample or preprocess videos | [GUI video downsample workflow](tutorials/video_downsample_workflow.md) and [Video Processing with FFmpeg](tutorials/video_ffmpeg_processing.md) |
| Speed up CUTIE tracking | [Segment-based batch tracking](tutorials/segment-based-batch-tracking.md#11-reduce-cutie-analysis-time) and [GUI video downsample workflow](tutorials/video_downsample_workflow.md#practical-presets) |
| Track sparse body-part keypoints without training a pose model | [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md), [TAPNext ONNX point tracking](tapnext.md), or [CoWTracker point tracking](cowtracker.md) |
| Register 3D Mouse Atlas body parts inside tracked Cutie/SAM/YOLO masks (ANTs SyN & `MousePartMorphNet` Studio, CLI & ONNX) | [3D Mouse Body-Part Registration Tutorial (ANTs SyN & MorphNet)](tutorials/mouse_body_part_registration_tutorial.md) |
| Segment mouse body parts (`seeded`, `keypoint_guided`, `unsupervised`, `Cutie (SAM3 Body Parts)`), decode 7-KP pose & run ethograms | [Mouse Body-Part Segmentation, Pose & Ethograms Tutorial](tutorials/mouse_body_part_segmentation_tutorial.md) and [Reference Guide](body_part_segmentation.md) |
| Score behavior events | [Behavior labeling with Timeline, Flags, and Annolid Bot](tutorials/behavior_timeline_flags_bot.md) |
| Run BORIS/Behatrix coding, transition permutations, modifier IRR, Praat/SRT/SDIS exports & HTML/Excel reports | [BORIS Ethogram Coding, Sequence Analysis & Reporting Tutorial](tutorials/boris_ethogram_analysis_reporting.md) |
| Define zones and export zone metrics | [Draw zones quickstart](tutorials/draw_zones_quickstart.md) and [Zone analysis workflow](tutorials/zone_analysis_workflow.md) |
| Run multi-paradigm social dominance (FPCT, Tube Test, Warm Spot), confound audits & whole-brain MuJoCo competition | [Social Dominance Walkthrough (GUI, MuJoCo & CLI)](tutorials/social_dominance_walkthrough.md) and [Reference Guide](social_dominance_and_hierarchy.md) |
| Correct CUTIE ID switches, drift, or missing frames | [Bidirectional Cutie Tutorial](tutorials/bidirectional_cutie_tutorial.md), [Segment-based batch tracking](tutorials/segment-based-batch-tracking.md#10-repair-id-switches-with-manual-seed-frames), and [Tracking correction with SAM3 Agent and Annolid Bot](tutorials/tracking_correction_with_sam3_bot.md) |
| Auto-correct multi-animal pose IDs (FastPose, LabelMe, SLEAP, DeepLabCut, COCO) from Cutie tracked masks, rescue chimeras & clean poses | [Real CalMS21 FastPose + Cutie Cleaning Walkthrough (`mouse083`)](tutorials/calms21_fastpose_cutie_pose_cleaning.md), [Offline Step-by-Step Audit Tutorial](tutorials/cutie_pose_id_audit_tutorial.md), and [Reference Guide](cutie_pose_id_audit.md) |
| Train or evaluate models | [Google Colab Training and Inference](google_colab.md), notebook tutorials in `docs/tutorials/`, and model-specific `annolid-run help` output |
| Run realtime camera workflows | [Realtime Wireless Camera Detection](tutorials/realtime_wireless_camera_detection.md) and [Multi-Camera Realtime Detection](tutorials/multi_camera_realtime.md) |
| Run local CPU OCR on video overlays, multi-page PDFs, or scanned images | [OCR Tutorial (Video, PDF & Images)](tutorials/ocr_video_pdf_tutorial.md) and [Local OCR (`OCRia-nano-1`)](ocr_ocria_nano.md) |

## Video Walkthroughs

![Annolid Track Animals dialog with model, video, checkpoint, and output controls](imgs/track_animals.png)

- [Tracking four interacting mice with one labeled frame](https://youtu.be/PNbPA649r78)
- [Annolid YouTube channel](https://www.youtube.com/@annolid)
- [Annolid playlist](https://www.youtube.com/embed/videoseries?list=PLYp4D9Y-8_dRXPOtfGu48W5ENtfKn-Owc)

## Focused Markdown Tutorials

- [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md)
- [Canvas Image Creation & Video Frame Editing with ByteDance/DreamLite2 (Step-by-Step Tutorial)](tutorials/canvas_video_frame_editing_tutorial.md)
- [FastPose Studio Tutorial: End-to-End Pose Training, Inference, Processing & Reports](tutorials/fastpose_studio_tutorial.md)
- [Keypoint-MoSeq Studio Tutorial: Unsupervised Behavioral Syllable Discovery (GUI & CLI)](tutorials/keypoint_moseq_studio_tutorial.md)
- [OCR Tutorial: Video Overlays, Multi-Page PDFs & Images with OCRia-nano-1](tutorials/ocr_video_pdf_tutorial.md)
- [Step-by-Step Tutorial: Creating 3D Animal Digital Twins in Annolid](tutorials/create_3d_animal_digital_twins.md)
- [Step-by-Step Tutorial: 3D Mouse Body-Part Registration (ANTs SyN) & Compact `MousePartMorphNet`](tutorials/mouse_body_part_registration_tutorial.md)
- [Step-by-Step Tutorial: Mouse Instance Body-Part Segmentation, Part-to-Pose Decoding & Ethograms](tutorials/mouse_body_part_segmentation_tutorial.md)
- [GUI video downsample workflow (single video + batch overrides)](tutorials/video_downsample_workflow.md)
- [Behavior labeling with Timeline, Flags, and Annolid Bot](tutorials/behavior_timeline_flags_bot.md)
- [BORIS Ethogram Coding, Sequence Analysis & Reporting](tutorials/boris_ethogram_analysis_reporting.md)
- [Segment-based batch tracking](tutorials/segment-based-batch-tracking.md)
- [Bidirectional Cutie tracking & swap triage (step-by-step)](tutorials/bidirectional_cutie_tutorial.md)
- [Bidirectional Cutie reference guide](bidirectional_cutie.md)
- [Cutie Mask-Guided Pose ID Auto-Correction & Minimal-Effort Audit (step-by-step)](tutorials/cutie_pose_id_audit_tutorial.md)
- [Real CalMS21 FastPose + Cutie Pose ID Correction & Cleaning Walkthrough (`mouse083`)](tutorials/calms21_fastpose_cutie_pose_cleaning.md)
- [Cutie Mask-Guided Pose ID Audit reference guide](cutie_pose_id_audit.md)
- [Tracking correction with SAM3 Agent and Annolid Bot](tutorials/tracking_correction_with_sam3_bot.md)
- [Draw zones quickstart (GUI)](tutorials/draw_zones_quickstart.md)
- [Zone analysis workflow](tutorials/zone_analysis_workflow.md)
- [Multi-Paradigm Social Dominance, Confound Audits & Whole-Brain MuJoCo Competition](tutorials/social_dominance_walkthrough.md)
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

## Notebook Tutorials & Example Code Recipes

Annolid separates **locally runnable Jupyter notebooks** from **cloud-GPU Colab notebooks** and **historical/external example snippets**:

### Locally Runnable Jupyter Book Notebooks (`book/tutorials/`)

Each notebook below runs offline in a standard Annolid Python environment (auto-generating synthetic demo inputs when no custom path is set) and is published in [The Annolid Book](https://annolid.com/book/):

- `book/tutorials/Extract_frames_from_a_video.ipynb` — smart frame sampling (`uniform`, `kmeans`, `flow`), explicit indices, and batch folders
- `book/tutorials/Annolid_post_processing_distances.ipynb` — gap filling, IQR outlier filtering, path length, speed, pairwise distances, `TrackingResultsAnalyzer`, and `analyze_kinematics`
- `book/tutorials/Annolid_post_processing_fix_left_right_switch.ipynb` — midline swap repair, static landmark mode fill, rolling-window gap repair, and `evaluate_track_qc`
- `book/tutorials/Annolid_post_processing_masks_ious_and_areas.ipynb` — COCO RLE mask areas/perimeters, IoU overlap merging, and batch CSV cleanup (consolidates both single-file and batch mask post-processing tutorials)
- `book/tutorials/Digging_Analysis_tutorial.ipynb` — timestamp conversions, smoothed `rat`–`cup` mask IoU bout onset detection, and CSV export
- `book/tutorials/Keypoint_MoSeq_tutorial.ipynb` — 2-group mouse cohort alignment, posture PCA, κ scan, 2-stage Sticky AR-HMM + Student-*t* SLDS fitting, NBO naming, dendrogram cutting, Markov syntax (`ΔP`), cohort stats, and official KPMS export

### Active Google Colab GPU Notebooks (`docs/tutorials/`)

Launch these GPU-backed workflows directly in Google Colab (see [Google Colab Training and Inference](google_colab.md)):

- `docs/tutorials/Annolid_Colab_Train_and_Inference.ipynb`
- `docs/tutorials/Annolid_Instance_Segmentation_on_YOLO_Tutorial.ipynb`
- `docs/tutorials/Annolid_Pose_Estimation_on_YOLO_Tutorial.ipynb`
- `docs/tutorials/YOLO_SAHI_inference_for_ultralytics.ipynb`

### Legacy & External-Framework Example Notebooks (`docs/tutorials/`)

Historical notebooks depending on Detectron2, YOLACT, Ray Serve, FiftyOne, SlowFast, RAFT, or third-party Colab repositories remain in `docs/tutorials/` for link compatibility. Distilled copy-paste example code and modern `annolid-run` replacements for all 24 notebooks are available in the [Example Code Recipes & Notebook Migration Guide](https://annolid.com/book/content/example_code_recipes.html).

## How To Choose

- Start with the GUI/video workflow if you are labeling or reviewing data interactively.
- Use the notebook tutorials when you need training, evaluation, or post-processing examples.
- Use the markdown guides when you need an operational setup such as MCP, sandboxed shell execution, or batch tracking.
- Use `annolid-run help train <model>` or `annolid-run help predict <model>` when a tutorial mentions a model backend and you need the current command-line options.

## Repository-first Note

Some older docs still link to historical book content, but the current maintained tutorial sources for this repo live under `docs/` and `docs/tutorials/`.
