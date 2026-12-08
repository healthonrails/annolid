# Instance Body Part Segmentation

Instance Body Part Segmentation decomposes already-tracked whole-animal polygons (from Cutie, SAM2/SAM3, YOLO, or manual annotation) into non-overlapping anatomical sub-regions such as `head`, `torso`, `tail`, limbs, or wings.

Unlike full-frame segmentation trackers—which operate on the entire image and treat every polygon as a competing top-level track—Instance Body Part Segmentation operates strictly inside each tracked parent instance's padded bounding-box ROI and enforces hierarchical containment:

- **Zero cross-animal bleed**: pixels outside a parent animal's mask are hard-masked out, even during close social contact or huddling.
- **Merged-parent occlusion recovery**: when two huddling animals temporarily collapse into a single bloated parent mask (or carry distinct multi-animal keypoints inside one blob), edge-weighted geodesic + Lab + area-balanced splitting decomposes the parent blob and freezes EMA prototype drift.
- **Disjoint intra-instance partition**: sibling body parts inside the same parent instance never overlap.
- **360° circular & coiled posture invariance**: every instance crop is projected into a pose-normalized canonical body frame `(u, v, thickness)` combining continuous 2D directional dipoles (keypoints, prototype activations, temporal pose, and intrinsic appearance contrast for `aspect_ratio < 1.15` circular postures) with an **intrinsic masked geodesic spine** (`tortuosity > 1.18`) for C-shaped, U-shaped, and coiled animals.

![Side-by-side comparison of 3D ground truth vs Annolid predicted head, torso, and tail body-part segmentation on two interacting mice](imgs/showcase/sim_body_part_segmentation.png)

!!! tip "Step-by-Step Tutorials & Research Paper"
    - **MorphAtlas Research Paper:** For the full dual-branch formulation, 9-scenario zero-inverse-crime benchmark, 400-mouse real-laboratory Caltech MARS external validation, statistical hypothesis tests, and Active-QC analysis, see [`paper/morphatlas/morphatlas.md`](https://github.com/healthonrails/annolid/blob/main/paper/morphatlas/morphatlas.md) ([PDF](https://github.com/healthonrails/annolid/blob/main/paper/morphatlas/morphatlas.pdf)).
    - **Zero-shot 3D Mouse Atlas Registration & Small Network Training:** Follow the [3D Mouse Body-Part Registration (ANTs SyN) & Compact `MousePartMorphNet` Tutorial](tutorials/mouse_body_part_registration_tutorial.md) for GUI Studio screenshots, Jacobian QC diagnostics, bidirectional polarity anchoring, ONNX Runtime deployment, and offline scripts.
    - **Hierarchical Segmentation, Cutie VOS, Pose Decoding & Ethograms:** Follow the [Mouse Instance Body-Part Segmentation, Part-to-Pose Decoding & Ethograms Tutorial](tutorials/mouse_body_part_segmentation_tutorial.md) for `seeded` / `keypoint_guided` / `unsupervised` runs, merged-parent huddle splitting, `Cutie (SAM3 Body Parts)`, CalMS21 7-keypoint decoding, `body-part-ethogram`, and Track QC.

---

## Modes and Feature Backends

### Segmentation Modes (`--mode`)

| Mode | Inputs Required | Best For |
| --- | --- | --- |
| `auto` (default) | Tracked instance polygons (+ optional seed parts or keypoints) | Automatically selects `seeded` when manual body-part polygons exist, `keypoint_guided` when keypoints exist inside the instance, or `unsupervised` otherwise. |
| `seeded` | Manual body-part polygons drawn inside at least one instance on 1+ seed frames | Custom anatomical regions (`snout`, `ear`, `head`, `torso`, `tail`), partial-part labeling (e.g. `head` only), and multi-animal sharing from a single seeded animal. |
| `keypoint_guided` | Tracked whole-instance polygons + keypoints (from DINO-KPSEG, YOLO-Pose, TAPNext, CoWTracker, or manual points) | Converting sparse landmarks and optional `PoseSchema` skeleton bones into dense anatomical part masks without manual part polygons. |
| `unsupervised` | Tracked whole-instance polygons only | Fast axial/morphological decomposition (`anterior`/`posterior` for 2 parts; `head`/`torso`/`tail` for 3 parts) across elongated, circular, and curled postures with zero part or keypoint supervision. |
| `atlas_3d_syn` | Tracked mouse instance polygons only (e.g. from Cutie, SAM, YOLO) | Zero-shot ANTs-inspired **3D Mouse Atlas Rigid → Articulated → Symmetric Diffeomorphic (SyN)** registration estimating `head`, `snout`, `ear`, `torso`, `limbs`, `tail`, and optional 2D anatomical keypoints with Jacobian fold diagnostics. |
| `morph_net` | Tracked mouse instance polygons + trained `MousePartMorphNet` `.pt` checkpoint | Real-time (~5–10 ms/crop) compact neural estimation (~87K–334K params) combining VoxelMorph differentiable SVF atlas warping with dense part segmentation. |
| `atlas_hybrid` | Tracked mouse instance polygons + `MousePartMorphNet` checkpoint | Combines fast neural probabilities from `MousePartMorphNet` with ANTs 3D Atlas SyN diffeomorphic refinement. |

### Feature Backends (`--backbone`)

| Backend | Dependencies | Throughput & Tradeoffs |
| --- | --- | --- |
| `fast` (default) | OpenCV + NumPy | Runs on CPU in ~1–3 ms per animal crop using illumination-normalized multi-scale CIE Lab, gradient magnitude, and local detail features plus O(1) edge-preserving guided filtering. Recommended default for long videos. |
| `dino` | PyTorch + `transformers` | Extracts dense DINOv3 ViT patch features on each `crop_size × crop_size` instance ROI with foreground mean debiasing. Best semantic invariance across coat patterns or lighting shifts. |
| `hybrid` | PyTorch + `transformers` + OpenCV | Concatenates L2-normalized DINOv3 semantic features with high-resolution Lab/gradient boundary cues. Highest boundary sharpness + semantic stability on GPU/MPS. |

---

## GUI Workflow

1. **Track whole animals first** (for example with `Cutie`, `SAM3`, or `YOLO`) so your video's results folder contains tracked whole-instance polygons (`mouse_1`, `mouse_2`, ...).
2. *(Optional, for `seeded` mode)* On one or more seed frames:
   - Draw body-part polygons (such as `head`, `torso`, `tail`) inside an animal's polygon and save the frame.
   - If your animals share appearance/morphology, seeding **one** animal is sufficient—prototypes are automatically shared across unseeded instances when `share_seed_across_instances` is enabled (the default).
   - If your seeded parts cover less than 75% of the parent mask (for example, labeling only `head`), the remaining body is automatically tracked as an internal unassigned background region and omitted from output shapes so `head` never expands to fill the whole body.
3. In the top toolbar model selector, choose **`Instance Body Part Segmentation`**.
4. Click **Predict** to run body-part segmentation across the video frame range.

---

## CLI Usage

Run body-part segmentation from the terminal with `annolid-run segment-body-parts`:

```bash
# Auto mode with fast CPU crop features and tracking CSV export
annolid-run segment-body-parts /path/to/social_assay.mp4 \
  --mode auto \
  --backbone fast \
  --export-csv

# Keypoint-guided mode with fine limb/wing granularity and a PoseSchema YAML/JSON
annolid-run segment-body-parts /path/to/fly_courtship.mp4 \
  --annotations /path/to/fly_courtship \
  --mode keypoint_guided \
  --keypoint-granularity fine \
  --pose-schema /path/to/pose_schema.yaml \
  --export-csv

# Seeded mode with hybrid DINOv3 + Lab/gradient features and JSON report
annolid-run segment-body-parts /path/to/session.mp4 \
  --mode seeded \
  --backbone hybrid \
  --dino-model facebook/dinov3-vits16-pretrain-lvd1689m \
  --qualify-labels \
  --out /path/to/session/body_part_report.json
```

Key CLI flags:

- `--mode {auto,seeded,keypoint_guided,unsupervised,atlas_3d_syn,morph_net,atlas_hybrid}`: Segmentation or registration strategy (default: `auto`).
- `--backbone {fast,dino,hybrid}`: Per-crop feature extractor (default: `fast`).
- `--crop-size INT`: Working resolution of the longest ROI side per instance (default: `224`).
- `--num-parts INT` / `--parts a,b,c`: Part count and names for `unsupervised` mode (default: `3` -> `head,torso,tail`).
- `--keypoint-granularity {coarse,fine,per_keypoint}`: Automatic lexical grouping of keypoint names when no explicit `--keypoint-part-map` is supplied (default: `coarse`).
- `--atlas-granularity {coarse,coarse_limbs,semantic,fine}` / `--atlas-tail-mode {auto,include,exclude}` / `--morph-checkpoint PATH` / `--emit-keypoints`: 3D Mouse Atlas SyN & `MousePartMorphNet` controls when using `atlas_3d_syn`, `morph_net`, or `atlas_hybrid`.
- `--partition-full-instance` / `--partial-parts`: Force full-instance partitioning or preserve unseeded body regions.
- `--no-split-merged-parents` / `--no-recover-merged-instances`: Opt out of automatic geodesic splitting or missing-partner recovery when huddling animals merge into one bloated parent mask.
- `--qualify-labels`: Write shape `label` as `<instance>:<part>` (e.g. `mouse_1:head`) instead of bare `<part>` with `group_id` + `parent_instance` metadata.
- `--export-csv` / `--export-ethogram` / `--camera-view {auto,top,oblique,side,bottom}`: Export `<results_dir>_tracking.csv` and/or anatomical posture & directed social-contact ethogram CSV/JSON outputs after segmentation completes.

---

## Python API

```python
from annolid.segmentation import (
    BodyPartSegmentationConfig,
    InstanceBodyPartVideoProcessor,
)

config = BodyPartSegmentationConfig(
    mode="auto",
    feature_backend="fast",
    crop_size=224,
    guided_radius=4,
    split_merged_parent_masks=True,
)

processor = InstanceBodyPartVideoProcessor(
    "/path/to/video.mp4",
    results_folder="/path/to/video",
    body_part_config=config,
)
summary_message = processor.process_video_frames(start_frame=0)
processor.cleanup()
print(summary_message, processor.last_summary)
```

For single-frame NumPy arrays in custom pipelines, use `InstanceBodyPartSegmenter.fit_seed_frame(...)` and `InstanceBodyPartSegmenter.segment_frame(...)` directly.

---

## Direct Cutie VOS Propagation with Compact SAM3+DINOv3 Distilled Weights

When propagating seeded whole-instance and/or anatomical body-part masks directly with Cutie's temporal memory engine (`InferenceCore`), Annolid ships a directly compressed and Dual-Teacher (`SAM 3.1` + `DINOv3 ViT-L/16`) distilled Cutie checkpoint while keeping `CUTIE.load_weights` backward-compatible with legacy dense checkpoints:

- **Default Original Cutie (`Cutie` / `Cutie (Original Base Mega)`)**: loads the untouched upstream dense `annolid/segmentation/cutie_vos/weights/cutie-base-mega.pth` (`133.94 MB`, `35.02M` parameters, `MD5 a6071de6136982e396851903ab4c083a`, backed up at `cutie-base-mega.orig.pth`) by default to preserve strict upstream compatibility.
- **Improved Compact SAM3 + DINOv3 Cutie (`Cutie (SAM3 Body Parts)`)**: loads `annolid/segmentation/cutie_vos/weights/cutie-sam3-bodyparts.pth`, combining algebraic 48-layer `Conv+BN` folding, HOSVD Tucker-2 spatial-channel factorization, structured `FFN` pruning, and mixed-precision `FP16`/`FP32` serialization (`35.02M -> 15.76M` parameters, `-55.0%`; `133.94 MB -> 30.26 MB` on disk, `4.43x` smaller; `1.64x` faster cold load; `1.48x` faster CPU propagation and up to `2.72x` faster on Apple Silicon `mps`) while improving held-out body-part `J&F` from `0.7798` to `0.8127` (`+0.0329` macro-average across 5 suites).
- **Fresh-Install & Frozen-Bundle Auto-Bootstrap**: On fresh clones, pip wheels, or frozen desktop apps (`Annolid.app`, which stays strictly read-only by routing downloads/caches to `~/.annolid/workspace/downloads`):
  - Selecting default **`Cutie`** or **`Cutie (Original Base Mega)`** resolves local `cutie-base-mega.pth` / `cutie-base-mega.orig.pth` or downloads the MD5-verified upstream checkpoint without modifying or compressing it.
  - Selecting **`Cutie (SAM3 Body Parts)`** resolves in order:
    1. Local `weights/cutie-sam3-bodyparts.pth` or `~/.annolid/workspace/downloads/cutie-sam3-bodyparts.pth`,
    2. Explicit `ANNOLID_CUTIE_UPGRADED_WEIGHTS_URL` + `ANNOLID_CUTIE_UPGRADED_WEIGHTS_SHA256` override,
    3. Canonical GitHub Release asset (`SAM3_BODYPARTS_CUTIE_RELEASE_URL` verified against `SAM3_BODYPARTS_CUTIE_SHA256`),
    4. Seamless offline fallback to upstream `cutie-base-mega.pth` + `< 0.5s` `Conv+BN` folding & HOSVD Tucker-2 `30.26 MB` compression saved to `cutie-sam3-bodyparts.pth`.

### Selecting Original vs. Improved Cutie in the GUI & Python API

Annolid uses Original Cutie (`133.94 MB`, `35.02M` params) by default for standard whole-object tracking, **automatically switches to Optimized Cutie (`cutie-sam3-bodyparts.pth`, `30.26 MB`, `15.76M` params)** whenever body-part polygon annotations are present (unless an explicit Original override is pinned), and exposes all Cutie checkpoints across GUI workflows:

1. **Top Toolbar AI Model Selector**:
   - **`Cutie`** *(default)* — uses Original Cutie (`cutie-base-mega.pth`) for standard whole-object videos, automatically upgrades to `cutie-sam3-bodyparts.pth` when body-part polygons are detected on the canvas or in the video results folder, and honors any explicit Cutie checkpoint override set in **Advanced Parameters**.
   - **`Cutie (SAM3 Body Parts)`** — explicitly runs Cutie VOS (`CutieVideoProcessor`, never `SAM 3.1`) with the compact `30.26 MB` SAM 3.1 + DINOv3 body-parts & multi-instance checkpoint (`cutie-sam3-bodyparts.pth`) on CUDA, Apple Silicon `mps`, or CPU, preserving multi-animal `<instance>:<part>` identities and parent whole-instance envelopes.
   - **`Cutie (Original Base Mega)`** — explicitly pins the untouched `133.94 MB` upstream dense checkpoint (`cutie-base-mega.orig.pth`, never compressed) even on body-part datasets or if a global override is active.
   - **`Browse Custom Model…`** — safely inspects `.pth`/`.pt` pickle string keys via `pickletools.genops` (zero `torch` import or code execution) and loads third-party/Hydra checkpoints under `weights_only=True` + `torch.serialization.safe_globals(...)`, registering them in the toolbar as **`Cutie: <checkpoint_stem>`**.
2. **`More models...` (`Choose AI Model` Catalog Dialog)**:
   - Search `"cutie"`, `"sam3"`, `"body"`, or `"original"` and inspect the live checkpoint status banner (on-disk path, size in MB, or auto-download readiness) before selecting.
3. **`Advanced Parameters` -> `Segmentation` Tab (`Cutie VOS checkpoint`)**:
   - Choose **`Follow Toolbar Selection (default: Original Cutie)`**, **`Original Base Mega — Upstream Dense (134 MB, default)`**, **`Improved Compact — SAM3 + DINOv3 (30 MB, 1.5x–2.7x faster)`**, or **`Custom Cutie Checkpoint (.pth)…`** with a file browser and live on-disk status badge.
   - Applies to generic **`Cutie`** propagation, **`Cutie + DINOv3 Keypoint Segmentation`** (`CutieDinoTrackerConfig.cutie_weights_path`), and saved workspace settings profiles.
4. **Video Manager (`Track All` Batch Processing)**:
   - Use the **`Cutie: Follow Toolbar (default: Original)` / `Cutie: Original Base Mega` / `Cutie: Improved (SAM3 + DINOv3)`** selector next to **Track All** to choose which Cutie checkpoint batch multi-video propagation uses (when set to `Follow Toolbar` with generic `Cutie`, batch jobs containing body-part annotations automatically upgrade to `cutie-sam3-bodyparts.pth`).
5. **Zero-Friction Multi-Animal Body-Part & Attached Sub-Part Disambiguation**:
   - Both single-video Cutie (`CutieVideoProcessor`) and batch `Track All` (`SegmentedCutieExecutor`) automatically disambiguate multi-animal body-part and attached sub-part polygons across all manual annotation styles: explicit `is_body_part=True` / `<instance>:<part>` labels, attached neuroscience/telemetry sub-regions (`implant`, `headstage`, `miniscope`, `collar`, `eartag`) or custom sub-part polygons strictly nested inside an animal polygon, `group_id`-grouped parts, bilateral paired parts (such as two bare `ear` or `paw` polygons on one animal), and completely bare duplicate anatomical polygons (`head`/`torso`/`tail` drawn across multiple animals without `group_id` or parent envelopes), while preserving distinct `<parent>:<part>` (`#<index>`) identities in `<video>_tracked.csv` and keeping static arena/object labels (`teaball`, `pellet`, `arena`) untouched.

- **Python API**:

```python
from annolid.segmentation.cutie_vos.engine import CutieEngine
from annolid.segmentation.cutie_vos.video_processor import CutieVideoProcessor
from annolid.tracking.configuration import CutieDinoTrackerConfig

# Default: Original untouched upstream dense checkpoint (133.94 MB)
orig_engine = CutieEngine()

# Improved compact SAM3 + DINOv3 checkpoint (30.26 MB)
engine = CutieEngine(model_weights_path="cutie-sam3-bodyparts.pth")

processor = CutieVideoProcessor(
    "/path/to/video.mp4",
    model_weights_path="cutie-sam3-bodyparts.pth",
)
tracker_cfg = CutieDinoTrackerConfig(
    cutie_weights_path="cutie-sam3-bodyparts.pth",
)
```

### Reproducing Direct Weight Compression, Distillation, and Benchmarks

```bash
# Back up cutie-base-mega.orig.pth, compress via Conv+BN folding + HOSVD Tucker-2,
# and distill SAM 3.1 + DINOv3 ViT-L/16 into cutie-sam3-bodyparts.pth (keeping cutie-base-mega.pth untouched)
.venv/bin/python scripts/upgrade_cutie_weights_with_sam3.py

# Evaluate cutie-base-mega.pth (Original default) vs cutie-sam3-bodyparts.pth on 9 held-out suites
.venv/bin/python scripts/evaluate_cutie_bodyparts_benchmark.py
```

---

## Saved Data & Downstream Compatibility Contract

To protect LabelMe compatibility, Qt flag editors, and whole-animal post-processing tools, body-part polygons follow an explicit metadata contract (`annolid.utils.body_part_shapes`):

1. **Boolean-only `flags`**:
   - `shape["flags"]` stores `{"is_body_part": true}` (strictly `bool`, preventing non-boolean Qt checkbox errors).
   - Recovered parent polygons from split huddling blobs carry `{"recovered_merged_parent": true}`.
2. **Hierarchical linkage on shape root / `other_data`**:
   - `semantic_type`: `"body_part"`
   - `parent_instance` & `instance_label`: parent animal identity (e.g. `"mouse_1"`)
   - `part_label`: canonical anatomical part name (e.g. `"head"`)
   - `group_id`: inherited from the parent animal's `group_id` when present
   - `score`: mean part assignment probability in `[0, 1]`
   - `area_ratio`: fraction of parent mask area occupied by the part
3. **Downstream tool behavior**:
   - **`AnnotationAdapter` (`annolid.tracking`)**: Attaches body parts to `InstanceState.body_parts` rather than creating extra top-level animals, and round-trips them cleanly on save.
   - **Tracking CSV (`labelme2csv`)**: Exports whole animals under `<instance>` (e.g. `mouse_1`) and child body parts under `<instance>:<part>` (e.g. `mouse_1:head`) so trajectories, areas, and centroids are queryable without colliding with whole-animal rows.
   - **Track QC (`annolid-run track-qc`)**: Excludes child body parts from whole-animal count and overlap false positives, while running dedicated intra-instance checks:
     - `body_part_outside_instance` (warning when >15% of a body-part polygon spills outside its parent instance polygon),
     - `body_part_overlap` (warning when sibling parts of the same parent overlap with IoU >= 0.10),
     - `body_part_missing_parent` (warning when a body-part polygon references a `parent_instance` that is absent on that frame).
   - **Identity Repair & Governor (`temporal_identity_repair`, `identity_governor`)**: Ignores child body-part shapes when computing whole-animal trajectories and swap repairs, while `detect_centroid_assignment_ambiguity` partitions whole-animal vs. body-part roles so intra-animal posture turns never trigger false swap pauses.
   - **Zone & Social Postprocessing (`GenericZoneEngine`, `TrackingResultsAnalyzer`, `compute_pairwise_centroid_summary`)**: Excludes `<instance>:<part>` rows from conspecific animal counts, honors `anchor_part` (e.g. `anchor_part="head"`) across assay profiles with per-frame fallback to whole-body or aggregated `<instance>:*` body-part centroids on body-part-only multi-animal CSVs, and reports both per-frame minimum-distance nearest-neighbor metrics (`mean_nearest_neighbor_distance_px`) and all-conspecifics group dispersion metrics (`mean_pairwise_distance_px`).

---

## Body-Part Segmentation Datasets, Geometric Part-to-Pose Decoding, and Compact Temporal Heads

Annolid also provides modular Python building blocks for training chirality-free body-part segmentation models and decoding anatomical keypoints deterministically:

- **Multi-Format Dataset Builder (`annolid.data.body_part_dataset`)**:
  - Converts pixel-exact `(track_id, fine_part_id, coarse_part_id)` maps into synchronized **YOLO-Seg** (7-class hierarchical polygons with `overlap_mask=False`), **COCO-Seg**, and packed **6-class semantic part masks** (`0=bg, 1=head, 2=snout, 3=ear, 4=torso, 5=tail`).
  - Includes `expand_snout_muzzle_mask(...)` to expand tiny top-down rhinarium tips (2–4 px) into a scale-adaptive anterior muzzle cap with an occluded-tip fallback, and **`keypoints_and_mask_to_semantic_parts(...)`** to convert sparse 7-keypoint annotations (Caltech MARS, CalMS21, DeepLabCut, SLEAP) + whole-animal masks into dense, strictly parent-contained, chirality-free 6-class semantic part targets (`91.2%` PCK@0.20$L$ real Caltech MARS oracle ceiling with zero hand-drawn part polygons).
- **Scale-Invariant Geometric Part-to-Pose Solver (`annolid.postprocessing.body_part_to_pose`)**:
  - `extract_pose_from_part_masks(...)` and `group_part_detections_to_pose_frame(...)` derive CalMS21/MARS 7-keypoint mouse skeletons with analytic spine-axis chirality (`chirality="calms21"` or `"anatomical"`), headstage-split fragment merging, and scale-relative boundary thresholds ($s_p = \max(24, \sqrt{|M_p|})$).
  - Setting `dedup_parents=False` supports arbitrary $N \ge 3$ same-class multi-animal scenes with automatic unique instance naming (`mouse_1`, `mouse_2`, …) and fragment merging.
  - `extract_insect_pose_from_part_masks(...)` decodes chirality-free 3-tagma insect masks (`head`, `thorax`, `abdomen`) into 5 ordered anatomical landmarks (`head_tip`, `neck_joint`, `thorax_center`, `thorax_abdomen_joint`, `abdomen_tip`).
- **Compact Temporal VOS Decoders (`annolid.segmentation.cutie_vos.model`)**:
  - `CutieBodyPartSegHead` (`cutie_body_part_seg.py`, ~284K params / ~581 KB fp16) decodes dense per-object 6-class semantic body-part masks from frozen compressed Cutie decoder features (`CutieDecoderFeatureTap`) with warped previous-frame priors. The backward-compatible **`v2` preset (`CutieBodyPartSegConfig.v2_default()`)** adds coat-contrast-invariant foreground RGB z-score normalization (`normalize_roi_foreground_rgb`), deterministic multi-scale mask-geometry channels (`compute_mask_geometry_channels`), boundary-weighted CE + recall-weighted Tversky loss, chirality-free $D_4$ dihedral equivariant inference with strict parent-mask containment, and Active-QC predictive entropy (`predict_cutie_body_part_probs`). On the 400-mouse Caltech MARS benchmark (`scripts/benchmark_cutie_bodypart_mars.py`, see [`paper/parts_before_points/parts_before_points.md`](https://github.com/healthonrails/annolid/blob/main/paper/parts_before_points/parts_before_points.md)), `CutieBodyPartSeg v2` lifts unconditional PCK@0.20$L$ from `65.4%` (`v1`) → `69.7%` (Sim v3 zero-shot, `15.5 ms/ROI`) → **`76.4%`** (zero-label consensus distillation on disjoint unlabeled MARS, `14.2 px` p50, `91.3%` Standard, `86.9%` @ 80% Active-QC coverage, Wilcoxon Holm $p = 1.22 \times 10^{-18}$) → **`78.4%`** (weak-KP $N=600$, 0 part polygons) while raising independent 9-scenario 3D OOD macro mIoU by `+15.7%` over `v1`.
  - `CutiePoseHead` (`cutie_pose.py`, ~285K params / 582 KB fp16) provides a matched-capacity temporal DSNT keypoint head on the same frozen Cutie backbone.

---

## 3D Mouse Atlas ANTs-Inspired SyN Registration & Compact `MousePartMorphNet`

When users already have tracked per-instance Cutie (or SAM/YOLO) mouse masks and want zero-shot anatomical body-part estimation—or want to train a tiny, video-adapted neural estimator locally—Annolid provides two complementary engines and an interactive studio. For an illustrated end-to-end walkthrough of Tabs 1–3, CLI commands, ONNX Runtime inference, and few-shot fine-tuning, see the [3D Mouse Body-Part Registration Tutorial](tutorials/mouse_body_part_registration_tutorial.md).

1. **ANTs-Inspired 3D Mouse Atlas Registration (`annolid.segmentation.mouse_3d_atlas` + `ants_registration`)**:
   - Projects an articulated 3D murine anatomical atlas (matching `two_mice_model.js` proportions across `top`, `oblique`, `side`, and `bottom` camera views) via fast analytical 3D ellipsoid covariance projection (pure NumPy + OpenCV, zero PyTorch/Playwright required).
   - Performs **Stage 1** global rigid + articulated 3D pose optimization (`yaw`, `elevation`, `spine_bend`, `spine_arch`, `head_yaw`, `body_elongation`, `tail_length_ratio`, `tail_curl`), including dedicated foreshortened rearing/huddled pose hypotheses and multi-cue polarity disambiguation (trunk-radius-scaled tail detection, locomotion velocity heading, snout-taper geometry, and anterior RGB dermal/feature contrast) with explicit `polarity_margin` / `polarity_ambiguous` diagnostics.
   - Performs **Stage 2** multi-resolution **Symmetric Normalization (SyN-2D)** using symmetric LNCC + Active Demons forces on `(mask, SDF)` channels with scaling-and-squaring diffeomorphic composition and Jacobian determinant (`det J`) folding diagnostics, and **Stage 3** diffeomorphic label & 2D keypoint pullback strictly inside each Cutie mask.
   - In batch video runs, automatically pre-scans trajectories to select an unambiguous **bidirectional polarity anchor frame** (visible tail, keypoints, or brisk forward locomotion) and propagates outward forward and backward so initially huddled/tailless frames inherit accurate head/tail polarity.
2. **Compact Trainable `MousePartMorphNet` (`annolid.segmentation.mouse_part_network`)**:
   - Lightweight depthwise-separable U-Net (`micro` ~87K params / `balanced` ~190K params / `high_detail` ~334K params) with dual heads: a VoxelMorph-style differentiable Stationary Velocity Field (SVF) atlas warp head fused via a spatial gate with a direct dense part segmentation head.
   - Trains directly from synthetic 3D Mouse Atlas projections (including rearing/huddled postures) plus optional **ANTs SyN self-supervised distillation** on real Cutie masks extracted from the user's own video, saves compact FP16 `.pt` checkpoints (`safe_torch_load`), and supports verified `.onnx` export + native **ONNX Runtime** inference (`MousePartMorphNetPredictor.from_checkpoint("...onnx")` with zero PyTorch dependency at inference time).
   - Supports **on-demand auto-bootstrapping** (`auto_bootstrap_morph_net=True`): choosing `morph_net` or `atlas_hybrid` without a pre-existing checkpoint automatically trains and caches a compact default checkpoint under `~/.annolid/models/mouse_part_morph/` so first-time runs work out of the box without bundling binary weights in git.

### GUI & CLI Entrypoints

- **Interactive Studio**: Open **AI & Models → 3D Mouse Body-Part Studio (ANTs SyN / MorphNet)…** (or **Analysis → 3D Mouse Body-Part Studio…**, or right-click any Cutie polygon on the canvas → **Estimate Mouse Body Parts (3D Atlas / MorphNet)…**) for live 4-panel registration diagnostics (part overlay, rigid→SyN 3D atlas, warp grid & Jacobian heatmap, QC metrics), 1-click 180° polarity flip, Undo-safe canvas apply, batch video propagation, and in-app small-network training.
- **Toolbar Model**: Select **`3D Mouse Atlas Body Parts (ANTs SyN)`** in the top AI model dropdown and click **Predict** to run zero-shot 3D atlas registration across tracked video frames.
- **CLI**:

```bash
# Zero-shot ANTs-inspired 3D Mouse Atlas SyN across Cutie-tracked frames + keypoints + CSV
annolid-run register-mouse-parts /path/to/session.mp4 \
  --method atlas_3d_syn \
  --camera-view top \
  --granularity semantic \
  --emit-keypoints \
  --export-csv

# Train/optimize a compact MousePartMorphNet (optionally distilled on real Cutie masks)
annolid-run train-mouse-part-net \
  --preset balanced \
  --granularity semantic \
  --camera-view top \
  --adapt-video /path/to/session.mp4 \
  -o ~/.annolid/models/mouse_part_morph/mouse_balanced_top.pt

# Run fast neural or hybrid inference across a tracked video
annolid-run register-mouse-parts /path/to/session.mp4 \
  --method atlas_hybrid \
  --morph-checkpoint ~/.annolid/models/mouse_part_morph/mouse_balanced_top.pt \
  --export-csv

# Reproduce the 5-experiment paper benchmark (ANTs SyN+ & MorphNet-v3 vs. Supervised U-Nets)
annolid-run benchmark-body-parts \
  --threejs-dir output/two_mice_body_part_eval \
  --train-dataset-dir output/sim2real_mouse083_pose/dataset_v3_bodyparts \
  --device cpu \
  -o output/mouse_3d_body_part_paper_benchmark
```

### Algorithmic Upgrades (`ANTs SyN+` & `MorphNet-v3` / `MorphAtlas`)

- **Calibrated 3D Mouse Atlas (`mouse_3d_atlas.py`)**: Calibrated murine proportions (tapered tail, compact anterior snout, bilateral ears), upright bipedal rearing articulation (`body_pitch_deg`), and 3D turntable azimuth projection for left-facing oblique/side cameras so dorsal anatomy never inverts.
- **`ANTs SyN+` (`ants_registration.py`)**: Multi-island occlusion bridging for wire-bar/cage-bar gaps (strictly clamped inside the parent Cutie mask for zero containment leakage), zero-bloat thin-appendage mask projection with Voronoi foreground completion, true 3D upright bipedal rearing hypotheses without 2D camera roll (`nose - spine_mid` heading alignment), 3-channel appearance-guided SyN (Mask + SDF + RGB dermal saliency), and geodesic posterior-tail / anterior-snout topology refinement (`0.000%` folding, `100.0%` polarity, 0 parameters).
- **`MorphNet-v3` (`mouse_part_network.py`, 234,070 params; `647 KB` `.pt` / `1.74 MB` FP32 `.onnx`)**: Combines a depthwise U-Net + `_MicroASPP` bottleneck with **separable 7×7 Gaussian fluid velocity smoothing**, an explicit **differentiable Jacobian Positivity Barrier loss** (`ReLU(0.20 - det J)^2`, eliminating neural warp folding from `1.058%` in v2 to **`0.000%`**), an **anti-symmetric Canonical Orientation Verification (COV) head** (`[f_ant - f_post, f_ant + f_post]` trained on 180° hard negatives with COV-gated temporal self-correction and 4-way degenerate-PCA orientation search), 3×3 boundary-weighted CE + recall-weighted Tversky loss, FP32-buffer-preserving FP16 checkpoints, pure ONNX Runtime CPU execution (`11.1 ms/inst`, ~90 FPS on Apple Silicon ARM64 CPU, `6.58e-05` FP32 parity), and **proportional multi-view 3D-atlas replay + elastic weight-anchor fine-tuning** (`fine_tune_mouse_part_morph_net`).
- **Zero-Veto Entropy-Gated Bayesian MoE Fusion & Active-QC Uncertainty (`body_part_benchmark_metrics.py`)**: Pixel-wise Shannon-entropy linear opinion / Bayesian Mixture-of-Experts pooling (`fuse_body_part_posteriors_bayesian`) fusing `ANTs SyN+` topology with `MorphNet-v3` fine facial boundaries without geometric zero-veto, paired with mixture predictive entropy (**`0.860`** main-table failure-detection AUROC for routing hard frames to human QC).

### Empirical Benchmark vs. Supervised Body-Part Segmentation Training

Evaluated on an **independent Three.js 3D skeletal mesh benchmark** (9 scenarios, 200 instances across 52 top-down daylight in-domain and 148 OOD instances spanning IR night, ventral glass, curled grooming, rearing oblique, wire-bar occlusion, C57 huddle, and social huddle; zero synthetic-atlas overlap) against standard supervised ROI U-Nets trained from scratch on a clip-disjoint sim-to-real top-down dataset (`dataset_v3_bodyparts`, with identical thin-appendage downsampling and Voronoi foreground completion):

| Method | Labeled $N$ | 9-Scenario Sem-5 mIoU | Coarse-3 mIoU | OOD Macro Sem-5 | Polarity ($n=188$) | Folding % | Pose p50 | CPU ms/inst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unsupervised PCA/Geodesic (0-shot) | 0 | 0.111 | 0.191 | — | 21.3% | — | 0.640L | 31.2 |
| **ANTs 3D-Atlas SyN+ (Ours, 0-shot)** | **0** | **0.523** | **0.741** | **0.498** | **100.0%** | **0.000%** | **0.045L** | 98.4 |
| **MorphNet-v3 (0-shot, ONNX)** | **0** | **0.642** | **0.791** | **0.634** | **100.0%** | **0.000%** | **0.030L** | **11.1** |
| **MorphNet-v3 (0-shot + Unlabeled SyN+ Distill)** | **0** | **0.664** | **0.812** | — | **100.0%** | **0.000%** | **0.027L** | **20.6** |
| **MorphAtlas Hybrid Bayesian (0-shot, Ours)** | **0** | **0.674** | **0.821** | **0.669** | **100.0%** | **0.000%** | **0.030L** | 116.7 |
| Annolid 1-Frame Seeded Prop. | 18 | 0.570 | 0.796 | — | 100.0% | — | 0.031L | 35.7 |
| Supervised ROI U-Net (262K, Scratch) | 25 | 0.538 | 0.766 | 0.524 | 95.7% | — | 0.047L | 8.7 |
| **MorphNet-v3 (Atlas+Replay, N=25)** | **25** | **0.684** | **0.842** | **0.665** | **100.0%** | **0.000%** | **0.023L** | 27.9 |
| Supervised ROI U-Net (1.49M + Domain Aug) | 200 | 0.627 | 0.814 | 0.603 | 98.4% | — | 0.029L | 13.3 |
| Supervised ROI U-Net (262K, Scratch) | 200 | 0.638 | 0.790 | — | 96.3% | — | 0.030L | 8.1 |
| **MorphNet-v3 (Atlas+Replay, N=200)** | **200** | **0.687** | **0.851** | **0.662** | **100.0%** | **0.000%** | **0.019L** | 20.3 |

- **Zero-shot & OOD advantage**: With zero manual labels, `MorphAtlas Hybrid Bayesian` (`0.674` Sem-5 / `0.821` Coarse-3 / `0.030L` pose p50 / `100.0%` polarity / `0.000%` folding / **`0.860`** Active-QC AUROC), SyN-distilled `MorphNet-v3` (`0.664`), and standalone zero-shot ONNX `MorphNet-v3` (`0.642` at `11.1 ms/inst`, ~90 FPS CPU) all outperform standard supervised U-Nets trained on 200 labeled instances (`0.621–0.638`, Hybrid Wilcoxon Holm $p \le 7.14 \times 10^{-5}$). Across all 7 unseen shifts, zero-shot `MorphAtlas Hybrid Bayesian` leads overall (`0.669` OOD Macro Sem-5) and reaches `0.381` on `Rearing Oblique` (`2.6×` higher than `Sup 1.49M` at `0.145`).
- **Label efficiency & zero catastrophic forgetting**: Proportional 3D-atlas replay + weight-anchor regularization improves strictly monotonically in Coarse-3 (`0.791 → 0.851`) and climbs steadily without forgetting in Sem-5 (`0.642 → 0.676 → 0.668 → 0.684 → 0.685 → 0.687`, `0.019L` pose p50), staying strictly above scratch supervised U-Nets at every budget with `0.000%` Jacobian folding.
- **In-domain validation leadership**: On the held-out same-camera/same-lighting validation split (`dataset_v3_bodyparts/val`, 96 instances from 4 disjoint clips, $N=200$), `MorphNet-v3 (Atlas+Replay, N=200)` ranks #1 overall at **`0.777`** Sem-5 (`100.0%` polarity, #1 on `head` `0.697`, `ear` `0.562`, and `torso` `0.970`) ahead of all three scratch supervised U-Nets (`0.749–0.775`), while both zero-shot models achieve `100.0%` single-frame polarity.

#### Independent Real-Laboratory External Validation (Caltech MARS, 400 Real Mice)

To validate real-world cross-laboratory generalization without synthetic rendering or target-lab training data, we evaluated all 13 methods strictly single-frame i.i.d. on **400 real human-annotated monochrome mice** (200 stratified frames from the [Caltech MARS Top-View dataset](https://doi.org/10.22002/D1.2011): 200 Black C57BL/6 + 200 White BALB/c across 4 regimes of 100 mice each—*Standard Separated*, *Close Social Huddle*, *Head Implant / Cable*, and *Curled / Compact*; zero Caltech training labels; zero-leakage batched `SAM 2.1 Base` masks with `0 px` max overlap; anatomical chirality):

| Method | PCK@0.20$L$ (95% CI) | Pose p50 | Polarity | Folding % | Active-QC AUROC | Std. | Soc. | Impl. | Curl. | CPU ms/inst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ANTs 3D-Atlas SyN+ (Ours, 0-shot) | 66.2% [62.9, 69.5] | 0.125L | 86.0% | 0.140% | 0.780 | 76.6% | 67.7% | 70.9% | 49.7% | 69.1 |
| **MorphNet-v3 (0-shot, ONNX)** | **71.8%** [68.3, 75.1] | 0.103L | **88.5%** | **0.000%** | 0.847 | 89.3% | 72.7% | 78.1% | 46.9% | **11.9** |
| **MorphAtlas Hybrid Bayesian (0-shot)** | **72.5%** [69.0, 75.9] | 0.102L | 87.5% | 0.140% | 0.853 | 88.0% | 75.1% | 78.0% | 48.7% | 82.7 |
| **MorphAtlas Hybrid Linear (0.55/0.45, 0-shot)** | **73.0%** [69.5, 76.5] | 0.101L | 87.8% | 0.140% | **0.859** | 88.0% | 75.3% | 78.6% | **50.1%** | 80.4 |
| **MorphNet-v3 (X-Lab `mouse083`, $N=25$)** | **73.6%** [70.1, 77.0] | **0.090L** | 88.0% | **0.000%** | 0.825 | **91.3%** | **76.0%** | **79.9%** | 47.4% | 41.1 |
| Supervised U-Net 262K (X-Lab, $N=200$) | 32.5% [29.3, 35.9] | 0.344L | 51.7% | — | 0.545 | 36.6% | 35.4% | 32.6% | 25.4% | 44.3 |
| Supervised U-Net 1.49M (X-Lab, $N=200$) | 22.2% [18.9, 25.6] | 0.633L | 39.2% | — | 0.463 | 25.4% | 23.0% | 24.6% | 15.9% | 48.4 |
| Supervised U-Net 1.49M+Aug (X-Lab, $N=200$) | 38.5% [34.9, 42.1] | 0.348L | 53.8% | — | 0.546 | 50.0% | 38.4% | 39.4% | 26.1% | 48.1 |
| MorphNet-v2 Ablation (No Gauss/Jac/COV) | 65.1% [61.3, 68.8] | 0.114L | 81.8% | 3.843% | 0.785 | 80.1% | 67.4% | 65.4% | 47.3% | 40.6 |

- **Cross-lab transfer & fold-free neural warps**: All three $N=200$ cross-lab supervised U-Nets collapse on unseen real monochrome footage (`22.2%–38.5%` PCK@0.20$L$, `39.2%–53.8%` polarity), whereas zero-shot `MorphAtlas Hybrid Linear` (`73.0%`, `0.859` AUROC, rising to **`82.6%`** at 80% Active-QC coverage) and zero-shot ONNX `MorphNet-v3` (`71.8%` at `11.9 ms/inst` / `83.7 FPS`, `89.3%` on Standard, `0.000%` folding vs. `3.843%` for `MorphNet-v2`) outperform every 200-label U-Net by **`+34.5%` to `+50.8%`** (Wilcoxon Holm $p \le 1.80 \times 10^{-36}$, McNemar $p \le 2.60 \times 10^{-27}$), and cross-lab proportional-replay `MorphNet-v3 (N=25)` leads overall at **`73.6%`** (`0.090L` p50, **`91.3%`** Standard). See the full 13-method breakdown, figures, and strain/coat diagnostics in [`paper/morphatlas/morphatlas.md`](https://github.com/healthonrails/annolid/blob/main/paper/morphatlas/morphatlas.md) and [`paper/morphatlas/caltech_mars_benchmark_results.json`](https://github.com/healthonrails/annolid/blob/main/paper/morphatlas/caltech_mars_benchmark_results.json).
