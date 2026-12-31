# Pretrained Model Zoo & Behavioral Paradigms

Annolid organizes pretrained checkpoints, zero-training foundation models, and lab-contributed weights by **behavioral paradigm** and stores local checkpoints in a single shared folder (`~/.annolid/models/`, overridable with `ANNOLID_MODELS_DIR`).

Use this zoo to:

- **Skip training altogether** when a pretrained model or 1-frame seed tracker already covers your species and assay.
- **Fine-tune with far fewer annotated images** (typically 20–50 representative frames) when adapting an existing paradigm checkpoint to your own camera angle, lighting, or arena geometry.
- **Share your trained models** across lab machines or with the broader research community as self-contained `model_card.json` bundles.

!!! tip "Shared Pretrained Models Folder & Community Drive"
    - **Local shared models folder:** `~/.annolid/models/` (override via `ANNOLID_MODELS_DIR`)
    - **GUI browser:** **AI & Models → Pretrained Model Zoo…**
    - **CLI browser:** `annolid-run model-zoo list`
    - **Shared Google Drive folder:** [annolid_pretrained_models (Google Drive)](https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing)
    - **Example COCO dataset (`novelctrlk6_8`):** [Download from Google Drive](https://drive.google.com/file/d/1fUXCLnoJ5SwXg54mj0NBKGzidsV8ALVR/view?usp=sharing)

---

## Behavioral Paradigm Matrix

| Behavioral Paradigm / Situation | Species & View | Recommended Pretrained Model(s) | Training Needed? | Model Zoo ID / Weights |
| --- | --- | --- | --- | --- |
| **Open Field & 6-Object Olfactory Holeboard** | Mouse (top-down) | Detectron2 Mask R-CNN (`model_final.pth`), Cutie, YOLO11s-seg | No (or 20–50 frames to fine-tune) | `open_field_holeboard_mouse_maskrcnn` |
| **Resident-Intruder Home-Cage Social Interaction** | Two mice (top/oblique) | Cutie Base Mega (`cutie-base-mega.pth`), Cutie Compact (`cutie-sam3-bodyparts.pth`), DINOv3 / FastPose | No (1 seed frame) | `cutie_base_mega_vos` |
| **Multi-Animal Anatomical Body-Part Segmentation** | Mouse, rat, vole, fly (any) | Cutie Compact SAM 3.1 + DINOv3 Distilled (`cutie-sam3-bodyparts.pth`, 30.3 MB) | No (1 seed frame) | `cutie_sam3_bodyparts_vos` |
| **Pair-Bonding & Multi-Animal Occlusion (Home Cage)** | Prairie voles, 4+ mice (side/top) | Cutie Base Mega, VideoMT ViT-S ONNX (`videomt_yt_2019_vit_small_52.8.onnx`) | No (1 seed frame) | `videomt_vits_onnx_vos` |
| **Three-Chamber Social Preference & Place Preference** | Mouse (side/top) | GroundingDINO ONNX (`groundingdino_swinb_cogcoor_quant.onnx`) + EfficientViT-SAM L0 ONNX + Cutie | No (text/click seed) | `groundingdino_swinb_onnx`, `efficientvit_sam_l0_onnx` |
| **Sparse Anatomical Keypoints & Pose Tracking** | Mouse, rat, fly (any) | TAPNext ONNX (`tapnext.onnx`), DINOv3 Keypoints, YOLO26s-pose, FastPose | No (or few-shot fine-tune) | `tapnext_onnx_point_tracker`, `yolo26s_pose_finetune_base` |
| **Dense Multi-Animal Arenas & Repeated Objects** | *Drosophila*, mice, pellets (top-down) | CountGD (`checkpoint_best_regular.pth`), YOLO11s-seg | No (text/exemplar) or few-shot | `countgd_dense_counting` |
| **Microscopy, Histology & Cell Segmentation** | Cells / tissue (microscopy) | MEDIAR Phase 1 & Phase 2 (`from_phase1.pth`, `from_phase2.pth`) | No | `mediar_microscopy_cell_seg` |
| **Monocular Rearing Height & 3D Lifting** | Mouse, rat, fly (any) | Video Depth Anything Small (`video_depth_anything_vits.pth`) | No | `video_depth_anything_vits` |
| **Canvas Image Creation, Frame Editing & Inpainting** | Any species / arena (any) | DreamLite2 Mobile INT8 ONNX (`dreamlite2-mobile-onnx-int8`, zero-PyTorch, auto-cached from GitHub Releases) | No (zero-shot) | `dreamlite2_mobile_onnx_int8` |
| **Custom Arenas (EPM, Morris Water Maze, Y-Maze, Thermal)** | Mouse, rat, fly (any) | YOLO11s-seg / YOLO26s-pose + Sim-to-Real 3D bootstrapping | Few-shot (20–50 frames) or synthetic | `yolo11s_seg_finetune_base`, `yolo26s_pose_finetune_base` |

---

## Behavioral Paradigm Showcase

### 1. Open Field & 6-Object Olfactory Holeboard (Mouse)

![Annotated frame from the Annolid open-field 6-object olfactory holeboard mouse dataset showing mouse, object, wall, and corner classes](imgs/00002895_7.jpg)

- **Paradigm:** Top-down open-field arena with six recessed circular odor/stimulus ports (`novelctrlk6_8`), tracking locomotion, wall/corner thigmotaxis, and object investigation bouts.
- **Classes:** `mouse`, `object`, `wall`, `corner`.
- **Pretrained weights:**
  - [Detectron2 Mask R-CNN `model_final.pth` (Google Drive)](https://drive.google.com/file/d/16ElVOBTwYSCqHFE4eLDoghzPCZZeVnni/view?usp=sharing) — hosted in the [shared `annolid_pretrained_models` Drive folder](https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing).
  - [Example COCO dataset `novelctrlk6_8` (Google Drive)](https://drive.google.com/file/d/1fUXCLnoJ5SwXg54mj0NBKGzidsV8ALVR/view?usp=sharing).
- **Download & use:**

```bash
# Install optional Google Drive downloader if not present, then download into ~/.annolid/models/
annolid-run model-zoo download open_field_holeboard_mouse_maskrcnn

# Or adapt to a new arena camera with 20–50 labeled frames using YOLO11s-seg
annolid-run train yolo --data /path/to/open_field_dataset --weights yolo11s-seg.pt --preset small_dataset
```

---

### 2. Resident-Intruder Home-Cage Social Interaction & 14-Keypoint Pose (Two Mice)

![Animated multi-animal polygon, 14-keypoint skeleton, and behavior tracking demo on mouse083_task1_annotator1](imgs/showcase/mouse083_tracking_demo.gif)

- **Paradigm:** Tethered black resident and white intruder interacting in a home cage (`mouse083_task1_annotator1`, 4,881 frames @ 30 FPS), combining whole-body polygons, 7 keypoints per mouse, proximity metrics, and social ethogram bouts (`investigation`, `mount`, `other`).
- **Pretrained weights:**
  - [Cutie Base Mega `cutie-base-mega.pth` (GitHub Release v1.0, 133.9 MB, MD5 verified)](https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-base-mega.pth) · [Google Drive mirror](https://drive.google.com/file/d/1dWvG9D7fLX0jHshryNj72iT1L7kiMnHg/view?usp=sharing)
  - [Cutie Compact SAM 3.1 + DINOv3 `cutie-sam3-bodyparts.pth` (GitHub Release v1.6.10, 30.3 MB, SHA-256 verified)](https://github.com/healthonrails/annolid/releases/download/v1.6.10/cutie-sam3-bodyparts.pth)
- **Video demo & full walkthrough:**
  - [Tracking four interacting mice with one labeled frame (YouTube)](https://youtu.be/PNbPA649r78)
  - [Resident-Intruder End-to-End Walkthrough (`mouse083_task1_annotator1`)](tutorials/mouse083_resident_intruder_showcase.md)
- **Download:**

```bash
annolid-run model-zoo download cutie_base_mega_vos
```

---

### 3. Multi-Animal Anatomical Body-Part Segmentation (Head / Torso / Tail / Limbs)

![Side-by-side comparison of 3D ground truth vs Annolid predicted head, torso, and tail body-part segmentation on two interacting mice](imgs/showcase/sim_body_part_segmentation.png)

- **Paradigm:** Hierarchical intra-instance anatomical sub-region tracking (`head`, `torso`, `tail`, paws, ears, or attached telemetry/miniscope hardware) across huddling, curled, and interacting animals.
- **Pretrained weights:**
  - [Cutie Compact SAM 3.1 + DINOv3 `cutie-sam3-bodyparts.pth` (GitHub Release v1.6.10, 30.3 MB, SHA-256 `9327fe2eec8b...`)](https://github.com/healthonrails/annolid/releases/download/v1.6.10/cutie-sam3-bodyparts.pth) — 55% fewer parameters and 1.5x–2.7x faster propagation than dense Cutie while improving held-out body-part `J&F` from `0.7798` to `0.8127`.
- **Guide:** [Instance Body Part Segmentation](body_part_segmentation.md).
- **Download:**

```bash
annolid-run model-zoo download cutie_sam3_bodyparts_vos
```

---

### 4. Pair-Bonding & Multi-Animal Home-Cage Occlusion (Prairie Voles / Side View)

![Side-view home-cage tracking of two interacting prairie voles with overlapping masks](imgs/mutiple_animal_tracking.png)

- **Paradigm:** Side-view home-cage social tracking of pair-bonding voles and multi-mouse groups through bedding, huddling, and frequent partial body occlusion.
- **Video demo:** [Multiple animal tracking with partial occlusion in voles (YouTube)](https://youtu.be/dZ-qsD8uu-U).
- **Pretrained weights:**
  - [Cutie Base Mega `cutie-base-mega.pth`](https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-base-mega.pth) (PyTorch GPU/MPS/CPU)
  - [VideoMT ViT-Small ONNX `videomt_yt_2019_vit_small_52.8.onnx` (GitHub Release v1.6.1, 93.1 MB, SHA-256 verified)](https://github.com/healthonrails/annolid/releases/download/v1.6.1/videomt_yt_2019_vit_small_52.8.onnx) — pure ONNX Runtime option requiring no PyTorch.
- **Download:**

```bash
annolid-run model-zoo download videomt_vits_onnx_vos
```

---

### 5. Three-Chamber Social Preference & Conditioned Place Preference

![Side-view three-chamber social preference segmentation showing Mouse, MouseNose, MouseTailbase, LeftMouse, and RightMouse](imgs/example_segmentation.png)

![Two-chamber conditioned place preference arena with chamber and stimulus polygons](imgs/predicted_polygons.png)

- **Paradigm:** Three-chamber sociability assays (test mouse + wire pencil cups containing `LeftMouse` / `RightMouse`) and two-chamber place preference arenas under standard or red-light illumination.
- **Pretrained weights (zero-shot seeding + tracking):**
  - [GroundingDINO Swin-B Quantized ONNX `groundingdino_swinb_cogcoor_quant.onnx` (GitHub Release v1.1.3, 258.9 MB, MD5 verified)](https://github.com/healthonrails/annolid/releases/download/v1.1.3/groundingdino_swinb_cogcoor_quant.onnx) · [Google Drive mirror](https://drive.google.com/file/d/14M8FoeCBnvl2wAs7uTh7iKriV-fPO3J3/view?usp=sharing)
  - [EfficientViT-SAM L0 ONNX Encoder (`v1.1.3`, 117.4 MB)](https://github.com/healthonrails/annolid/releases/download/v1.1.3/efficientvit_sam_l0_vit_h.encoder.onnx) + [Decoder (`v1.1.3`, 15.7 MB)](https://github.com/healthonrails/annolid/releases/download/v1.1.3/efficientvit_sam_l0_vit_h.decoder.onnx)
- **Guides:** [Zone Analysis](zone_analysis.md) and [Zone Analysis Workflow](tutorials/zone_analysis_workflow.md).
- **Download:**

```bash
annolid-run model-zoo download groundingdino_swinb_onnx
annolid-run model-zoo download efficientvit_sam_l0_onnx
```

---

### 6. Sparse Anatomical Keypoint & Pose Tracking (Mouse / Rat / Fly)

![Mouse frame annotated with anatomical keypoints snout, tailbase, rightear, and leftear](imgs/mouse_keypoints.png)

- **Paradigm:** Tracking named anatomical landmarks (`snout`, `leftear`, `rightear`, `neck`, `tailbase`, limbs, wings) without training a full pose network, or bootstrapping a reusable cohort pose model.
- **Pretrained weights:**
  - [TAPNext ONNX `tapnext.onnx` (GitHub Release v1.6.6, 938.7 MB, SHA-256 verified)](https://github.com/healthonrails/annolid/releases/download/v1.6.6/tapnext.onnx)
  - **DINOv3 backbones:** prefetch via `annolid-run dinov3-models --list`
  - **Few-shot reusable pose models:** `yolo26s_pose_finetune_base` (`YOLO26s-pose`) or **FastPose Studio** (`AI & Models → FastPose Studio…`)
- **Guides:** [TAPNext ONNX](tapnext.md), [DINOv3 Keypoint Tracking](dinov3_keypoint_tracking.md), [Pose Estimation Workflow](pose_estimation_workflow.md), and [FastPose Studio Tutorial](tutorials/fastpose_studio_tutorial.md).
- **Download:**

```bash
annolid-run model-zoo download tapnext_onnx_point_tracker
```

---

### 7. Dense Multi-Animal Counting, Microscopy & Monocular 3D Depth

- **Dense small-animal / repeated object counting (e.g. *Drosophila* arenas, food pellets, pups):**
  - [CountGD `checkpoint_best_regular.pth` (GitHub Release v1.2.0, 1.19 GB, MD5 verified)](https://github.com/healthonrails/annolid/releases/download/v1.2.0/checkpoint_best_regular.pth) — self-contained checkpoint discovered automatically across `~/.annolid/models/countgd_dense_counting/`, `~/.annolid/models/`, and the user cache via Annolid's shared detector checkpoint resolver, with an offline wheel-bundled BERT tokenizer (no Hugging Face download required once cached). Supports text-only, single-box, and multi-box visual exemplar counting in the GUI (`CountGD` toggle), plus optional overlapping dense-scene tiling (`tile_grid` / `auto_tile`) and `count_summary()` in Python.
  - `annolid-run model-zoo download countgd_dense_counting`
- **Microscopy & cell instance segmentation (brightfield / fluorescence / histology):**
  - [MEDIAR Phase 1 `from_phase1.pth` (Google Drive, MD5 verified)](https://drive.google.com/uc?id=168MtudjTMLoq9YGTyoD2Rjl_d3Gy6c_L) and [MEDIAR Phase 2 `from_phase2.pth` (Google Drive, MD5 verified)](https://drive.google.com/uc?id=1JJ2-QKTCk-G7sp5ddkqcifMxgnyOrXjx) (mirrored in the [shared Drive folder](https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing))
  - `annolid-run model-zoo download mediar_microscopy_cell_seg`
- **Monocular video depth & 2D→3D behavioral lifting (rearing height, 3D arenas):**
  - [Video Depth Anything Small `video_depth_anything_vits.pth` (Hugging Face)](https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth)
  - `annolid-run model-zoo download video_depth_anything_vits` (see [Video Depth Anything](video_depth_anything.md))
- **Canvas image creation, video-frame editing & non-destructive mask inpainting (zero-PyTorch INT8 ONNX):**
  - [DreamLite2 Mobile INT8 ONNX (`dreamlite2-onnx-v1`, GitHub Release, 1.39 GB total, SHA-256 verified)](https://github.com/healthonrails/annolid/releases/tag/dreamlite2-onnx-v1) — automatically downloaded and cached into `~/.annolid/models/dreamlite2-mobile-onnx-int8` on first use in **AI & Models → Image Editing…** (including empty-canvas **Create** mode) or CLI (`annolid-run predict image-edit`).
  - `annolid-run model-zoo download dreamlite2_mobile_onnx_int8` (see [Canvas Image Creation & Video Frame Editing Tutorial](tutorials/canvas_video_frame_editing_tutorial.md))

---

### 8. Sim-to-Real Pretraining for Custom Arenas (Zero Manual Labels to Start)

![Two-Mouse 3D behavioral simulation arena used for zero-label Sim-to-Real pretraining](imgs/showcase/sim_two_mice_arena.png)

If your exact arena (Elevated Plus Maze, Morris Water Maze, Y-Maze, Light-Dark Box, Three-Chamber, Home Cage, or *Drosophila* arena) does not yet have a dedicated community checkpoint, Annolid can synthesize domain-randomized training data from its offline 3D digital twins and pretrain a starter model before fine-tuning on 20–50 real frames:

- [Two-Mouse 3D Simulation](two_mice_simulation.md) · [Sim-to-Real Studio (3D Simulation → Colab)](sim2real_colab_workflow.md) · [Simulation and FlyBody](simulation_flybody.md)

---

## Using the Shared Local Pretrained Models Folder (`~/.annolid/models/`)

Annolid maintains a dedicated local folder for pretrained and lab-shared models:

- **Default path:** `~/.annolid/models/`
- **Custom path override (for shared lab storage / NAS / HPC):**

```bash
export ANNOLID_MODELS_DIR=/path/to/shared_lab_models
```

Annolid automatically discovers **both** layouts inside this folder:

1. **Structured Model Zoo folders (recommended):**

   ```text
   ~/.annolid/models/
     open_field_mouse_yolo11s/
       model_card.json
       best.pt
       preview.png
   ```

2. **Simple drop-in weight files:**

   ```text
   ~/.annolid/models/
     my_lab_open_field.pt
     cutie_custom_mice.pth
     arena_detector.onnx
   ```

Any model downloaded or placed in `~/.annolid/models/` becomes automatically discoverable in:

- **AI & Models → Pretrained Model Zoo…** (with one-click **Use in Toolbar**, **Run Inference…**, and **Fine-Tune…**)
- **More models…** (`Choose AI Model` catalog dialog under **Pretrained Model Zoo**)
- **Training Wizard** and **Inference Wizard** quick-pick dropdowns (for YOLO checkpoints)
- `annolid-run model-zoo list`

---

## Command-Line Reference (`annolid-run model-zoo`)

```bash
# 1. Inspect (or create) the local pretrained models folder
annolid-run model-zoo dir --create

# 2. Browse available models by paradigm, species, or task
annolid-run model-zoo list
annolid-run model-zoo list --species mouse --paradigm "open field"
annolid-run model-zoo list --installed

# 3. Inspect full metadata, checksums, dataset links, and usage commands
annolid-run model-zoo info cutie_sam3_bodyparts_vos

# 4. Download a verified pretrained checkpoint into ~/.annolid/models/
annolid-run model-zoo download cutie_sam3_bodyparts_vos

# 5. Install a trained lab checkpoint (file or run folder) into ~/.annolid/models/
annolid-run model-zoo install /path/to/runs/yolo/open_field/weights/best.pt \
  --id open_field_lab_a \
  --name "Open-Field Mouse YOLO11s-seg (Lab A)" \
  --paradigm "Open Field & Object Investigation" \
  --species mouse \
  --camera-view top-down \
  --classes mouse,object,wall,corner \
  --preview /path/to/example_frame.png

# 6. Export a shareable Model Zoo bundle (model_card.json + README.md + SHA-256 + weights)
annolid-run model-zoo export /path/to/runs/yolo/open_field \
  --output ./shareable_open_field_model \
  --name "Open-Field Mouse YOLO11s-seg (Lab A)" \
  --paradigm "Open Field & Object Investigation" \
  --species mouse \
  --preview /path/to/example_frame.png

# 7. Remove a locally installed copy from ~/.annolid/models/
annolid-run model-zoo remove open_field_lab_a
```

---

## Few-Shot Fine-Tuning With Fewer Annotated Images

When a pretrained model is close to your recording setup but needs adaptation to your lighting, coat color, bedding, or arena walls:

1. **Label 20–50 diverse frames** from your videos (use Annolid's smart K-means / embedding frame sampling to avoid redundant consecutive frames).
2. **Start from a pretrained checkpoint** instead of training from scratch:
   - **GUI:** Open **AI & Models → Pretrained Model Zoo…**, select your model, and click **Fine-Tune…**. Annolid opens the **Training Wizard** pre-filled with that checkpoint and the **`Small Lab Dataset (Fine-tune)`** preset (`freeze=10`, AdamW, `lr0=0.002`, cosine LR).
   - **CLI:**

     ```bash
     annolid-run train yolo \
       --data /path/to/your_small_dataset \
       --weights ~/.annolid/models/open_field_lab_a/best.pt \
       --preset small_dataset
     ```

3. **Review predictions on a held-out video**, correct only the failure frames, add them to your dataset, and repeat one short fine-tuning pass.

See [YOLO & YOLOE Fine-Tuning and Inference](yolo_workflow.md) and [Google Colab Training and Inference](google_colab.md) for cloud-GPU training options.

---

## Contributing Your Trained Model to the Annolid Model Zoo

Labs and collaborators can contribute pretrained models for any behavioral paradigm:

1. Package your checkpoint with `annolid-run model-zoo export` (or **AI & Models → Pretrained Model Zoo… → Export Shareable Bundle…**). This generates a verified `model_card.json` (including SHA-256 checksum, exact class/keypoint list, species, camera view, and fine-tuning notes) plus a `README.md`.
2. Upload the weights (and an optional small example dataset or video clip) to Zenodo, Hugging Face Hub, GitHub Releases, or Google Drive.
3. Open a pull request adding your entry to `annolid/configs/model_zoo.json` and `docs/model_zoo.md` (with an example image under `docs/imgs/`), or open an issue on [healthonrails/annolid](https://github.com/healthonrails/annolid/issues) with the generated `model_card.json` and public download URL.
