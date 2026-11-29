# Behavioral Paradigm Model Zoo & Pretrained Models

Annolid organizes pretrained checkpoints, zero-training foundation models, and community-contributed weights by **behavioral paradigm** and stores local weights in a single shared folder (`~/.annolid/models/`, overridable via `ANNOLID_MODELS_DIR`).

This enables labs working on a supported species or paradigm to **skip training altogether**, or **fine-tune with far fewer annotated images** (typically 20–50 frames).

```{tip}
**Quick access:**
- **GUI:** **AI & Models → Pretrained Model Zoo…** (browse by behavioral paradigm, download verified weights, install local checkpoints, or click **Fine-Tune…**)
- **CLI:** `annolid-run model-zoo list` · `annolid-run model-zoo download <id>`
- **Shared Google Drive folder:** [annolid_pretrained_models (Google Drive)](https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing)
- **Full Docs Portal reference:** [Pretrained Model Zoo Guide](https://annolid.com/portal/model_zoo/)
```

## Behavioral Paradigm Zoo at a Glance

| Behavioral Paradigm / Situation | Species & View | Recommended Pretrained Weights | Training Needed? | Model Zoo ID |
| --- | --- | --- | --- | --- |
| **Open Field & 6-Object Olfactory Holeboard** | Mouse (top-down) | Detectron2 Mask R-CNN (`model_final.pth`), Cutie, YOLO11s-seg | No (or 20–50 frames to fine-tune) | `open_field_holeboard_mouse_maskrcnn` |
| **Resident-Intruder Home-Cage Social Interaction** | Two mice (top/oblique) | Cutie Base Mega (`cutie-base-mega.pth`), DINOv3 / FastPose | No (1 seed frame) | `cutie_base_mega_vos` |
| **Multi-Animal Body-Part Segmentation** | Mouse, rat, vole, fly (any) | Cutie Compact SAM 3.1 + DINOv3 (`cutie-sam3-bodyparts.pth`, 30.3 MB) | No (1 seed frame) | `cutie_sam3_bodyparts_vos` |
| **Pair-Bonding & Multi-Animal Occlusion** | Prairie voles, 4+ mice (side/top) | Cutie Base Mega, VideoMT ViT-S ONNX (`videomt_yt_2019_vit_small_52.8.onnx`) | No (1 seed frame) | `videomt_vits_onnx_vos` |
| **Three-Chamber & Conditioned Place Preference** | Mouse (side/top) | GroundingDINO ONNX + EfficientViT-SAM L0 ONNX + Cutie | No (text/click seed) | `groundingdino_swinb_onnx` |
| **Sparse Anatomical Keypoints & Pose** | Mouse, rat, fly (any) | TAPNext ONNX (`tapnext.onnx`), DINOv3 Keypoints, YOLO26s-pose | No (or few-shot fine-tune) | `tapnext_onnx_point_tracker` |
| **Dense Multi-Fly Arenas & Small-Object Counting** | *Drosophila*, pellets (top-down) | CountGD (`checkpoint_best_regular.pth`), Cutie, YOLO11s-seg | No (or few-shot fine-tune) | `countgd_dense_counting` |
| **Thermal Urine Marking & Microscopy / Cells** | Mice (thermal), cells (microscopy) | MEDIAR (`from_phase1.pth`, `from_phase2.pth`), YOLO11s-seg | No / few-shot | `mediar_microscopy_cell_seg` |
| **Custom Arenas via 3D Sim-to-Real** | Mouse, rat, fly (10+ arenas) | YOLO11s-seg / YOLO26s-pose bootstrapped from 3D digital twins | Zero labels to start, 20–50 real frames to tune | `yolo11s_seg_finetune_base` |

---

## Behavioral Paradigms & Pretrained Weights

### 1. Open Field & 6-Object Olfactory Holeboard (`novelctrlk6_8`)

:::::{container} ann-pair

:::{figure} ../images/novelctrlk6_8_coco_dataset_example.jpg
:alt: Top-down open-field 6-object olfactory holeboard mouse arena from the Annolid COCO sample dataset
Top-down 6-object olfactory holeboard arena (`novelctrlk6_8`).
:::

:::{figure} ../images/holeboard_mouse_tracking.png
:alt: Mouse investigating an odor port in a holeboard arena with predicted object_investigation mask
Instance segmentation prediction on mouse object investigation.
:::

:::::

- **Classes:** `mouse`, `object`, `wall`, `corner`
- **Trained weights:** [Detectron2 Mask R-CNN `model_final.pth` (Google Drive)](https://drive.google.com/file/d/16ElVOBTwYSCqHFE4eLDoghzPCZZeVnni/view?usp=sharing) (inside the [shared `annolid_pretrained_models` folder](https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing))
- **Example COCO dataset:** [Download `novelctrlk6_8` COCO dataset (Google Drive)](https://drive.google.com/file/d/1fUXCLnoJ5SwXg54mj0NBKGzidsV8ALVR/view?usp=sharing)
- **CLI download:** `annolid-run model-zoo download open_field_holeboard_mouse_maskrcnn`

### 2. Resident-Intruder Home-Cage Social Tracking & 14 Keypoints

```{figure} ../images/showcase/mouse083_tracking_demo.gif
---
name: zoo-mouse083-demo
alt: Animated resident-intruder home-cage tracking demo with polygons, 14 keypoints, and live social behavior overlay
width: 84%
---
Multi-animal home-cage tracking (`mouse083_task1_annotator1`) with whole-body masks, 7-keypoint skeletons per mouse, and social ethogram bouts. See the [full mouse083 walkthrough](../tutorials/mouse083_resident_intruder_showcase.md).
```

- **Pretrained weights:** [Cutie Base Mega `cutie-base-mega.pth` (GitHub Release v1.0, MD5 verified)](https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-base-mega.pth) · [Google Drive mirror](https://drive.google.com/file/d/1dWvG9D7fLX0jHshryNj72iT1L7kiMnHg/view?usp=sharing)
- **Video demo:** [Tracking four interacting mice with one labeled frame (YouTube)](https://youtu.be/PNbPA649r78)
- **CLI download:** `annolid-run model-zoo download cutie_base_mega_vos`

### 3. Multi-Animal Anatomical Body-Part Segmentation

```{figure} ../images/showcase/sim_body_part_segmentation.png
---
name: zoo-body-parts
alt: Comparison of 3D ground truth and Annolid predicted head, torso, and tail masks on two interacting mice
width: 82%
---
Hierarchical `head`, `torso`, and `tail` body-part segmentation powered by Annolid's compact SAM 3.1 + DINOv3 distilled Cutie checkpoint. See [Body-Part Segmentation](../tutorials/Body_part_segmentation.md).
```

- **Pretrained weights:** [Cutie Compact `cutie-sam3-bodyparts.pth` (GitHub Release v1.6.10, 30.3 MB, SHA-256 verified)](https://github.com/healthonrails/annolid/releases/download/v1.6.10/cutie-sam3-bodyparts.pth)
- **CLI download:** `annolid-run model-zoo download cutie_sam3_bodyparts_vos`

### 4. Diverse Lab Paradigms (Social Voles, Three-Chamber, Multi-Fly, Thermal & Place Preference)

:::::{container} ann-gallery

::::{container} ann-card
![Side-view home-cage tracking of two interacting prairie voles](../images/mutiple_animal_tracking.png)

:::{container} ann-card-body
<div class="ann-card-title">Pair-Bonding &amp; Social Occlusion</div>

Side-view home-cage tracking through bedding and huddling. Use **Cutie Base Mega** (`cutie_base_mega_vos`) or pure-ONNX **VideoMT ViT-S** ([v1.6.1 ONNX](https://github.com/healthonrails/annolid/releases/download/v1.6.1/videomt_yt_2019_vit_small_52.8.onnx)).
:::
::::

::::{container} ann-card
![Side-view three-chamber social preference segmentation](../images/example_segmentation.png)

:::{container} ann-card-body
<div class="ann-card-title">Three-Chamber &amp; Place Preference</div>

Seed test mouse + stimulus cups with **GroundingDINO ONNX** ([v1.1.3](https://github.com/healthonrails/annolid/releases/download/v1.1.3/groundingdino_swinb_cogcoor_quant.onnx)) + **EfficientViT-SAM** and pair with [Zone Analysis](../tutorials/Place_preference.md).
:::
::::

::::{container} ann-card
![Multi-fly Drosophila circular arena tracked in Annolid GUI](../images/annolid_gui.png)

:::{container} ann-card-body
<div class="ann-card-title">Dense Multi-Fly <em>Drosophila</em> Arenas</div>

Bootstrap dense scenes with **CountGD** ([v1.2.0](https://github.com/healthonrails/annolid/releases/download/v1.2.0/checkpoint_best_regular.pth)) or track sparse landmarks with **TAPNext ONNX** ([v1.6.6](https://github.com/healthonrails/annolid/releases/download/v1.6.6/tapnext.onnx)).
:::
::::

::::{container} ann-card
![Thermal infrared mouse and urine spot tracking](../images/urine_tracking.png)

:::{container} ann-card-body
<div class="ann-card-title">Thermal, Microscopy &amp; 3D Arenas</div>

Adapt **YOLO11s-seg** (`--preset small_dataset`), run **MEDIAR** (`mediar_microscopy_cell_seg`) for cells, or bootstrap arenas with [3D Twins &amp; Sim-to-Real](../tutorials/Simulation_3d_digital_twins.md).
:::
::::

:::::

---

## Shared Local Pretrained Models Folder (`~/.annolid/models/`)

Annolid discovers all downloaded, installed, and drop-in pretrained models in `~/.annolid/models/` (set `ANNOLID_MODELS_DIR=/path/to/shared_lab_models` to share one folder across lab workstations):

```bash
# List all curated & local models
annolid-run model-zoo list

# Download a verified pretrained checkpoint into ~/.annolid/models/
annolid-run model-zoo download cutie_sam3_bodyparts_vos

# Install a trained lab model into ~/.annolid/models/ with metadata
annolid-run model-zoo install /path/to/run/weights/best.pt \
  --name "Open-Field Mouse YOLO11s-seg" \
  --paradigm "Open Field & Object Investigation" \
  --species mouse \
  --classes mouse,object,wall,corner

# Fine-tune an installed checkpoint on 20–50 frames of your own arena
annolid-run train yolo \
  --data /path/to/my_small_dataset \
  --weights ~/.annolid/models/open_field_mouse_yolo11s_seg/best.pt \
  --preset small_dataset
```

## Sharing Your Own Models With the Community

Package any trained Annolid checkpoint into a reproducible Model Zoo bundle (with `model_card.json`, `README.md`, SHA-256 digest, class/keypoint list, and an optional example frame):

```bash
annolid-run model-zoo export /path/to/trained_run \
  --output ./my_paradigm_bundle \
  --name "My Paradigm Model" \
  --paradigm "Elevated Plus Maze" \
  --species mouse \
  --preview /path/to/example_frame.png
```

Then share the bundle via Google Drive, Hugging Face, Zenodo, or GitHub Releases and [get in touch](get_in_touch.md) or open a pull request to add your behavioral paradigm to the Annolid Model Zoo.
