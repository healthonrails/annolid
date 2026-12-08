# Step-by-Step Tutorial: Mouse Instance Body-Part Segmentation, Part-to-Pose Decoding & Ethograms

This tutorial walks through Annolid's **hierarchical instance body-part segmentation** and **downstream mouse anatomy analysis** workflows—from decomposing tracked whole-animal masks into disjoint sub-parts (`head`, `snout`, `ear`, `torso`, `tail`, limbs, or attached implants), to direct multi-animal body-part tracking with compact **`Cutie (SAM3 Body Parts)`** weights, deterministic **CalMS21 7-keypoint pose decoding**, **posture & directed social-contact ethograms**, and **Track QC**.

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>Zero Bleed · Disjoint</strong>
    <span>Hard-masked per-instance ROIs + huddle splitting</span>
  </div>
  <div class="ann-stat">
    <strong>1–3 ms/crop CPU</strong>
    <span>Fast Lab+gradient, DINOv3 ViT, or Hybrid backbones</span>
  </div>
  <div class="ann-stat">
    <strong>30.3 MB Cutie VOS</strong>
    <span>4.43× smaller · +0.033 J&amp;F on body parts</span>
  </div>
  <div class="ann-stat">
    <strong>Pose + Ethograms</strong>
    <span>CalMS21 7-KP decoding · 4 postures · 3 social bouts</span>
  </div>
</div>

If you want **zero-shot 3D Mouse Atlas ANTs SyN registration** or want to train a compact **`MousePartMorphNet`** inside the interactive 3-tab Studio, see the companion guide:

- [3D Mouse Body-Part Registration (ANTs SyN) & Compact `MousePartMorphNet` Tutorial](mouse_body_part_registration_tutorial.md)
- [Instance Body Part Segmentation Reference](../body_part_segmentation.md)

---

## Choose Your Segmentation Strategy

Every hierarchical mode runs strictly inside each tracked parent mouse's padded ROI crop (`crop_size × crop_size`, default `224 px`) using a pose-normalized canonical frame `(u, v, thickness)` with an **intrinsic masked geodesic spine** for curved, C-shaped, and coiled postures.

![Side-by-side comparison of unsupervised fast CPU body-part segmentation, single-mouse seeded transfer across C57 and BALB/c mice, and zero-shot 3D Atlas SyN decoded into CalMS21 7-keypoint mouse skeletons](../imgs/mouse_body_parts/05_segmentation_modes_and_pose.png)
*Figure 1: Three mouse body-part segmentation workflows on the same two-mouse frame (black C57 `resident` and white BALB/c `intruder`). Left — zero-seed `unsupervised` axial/geodesic partitioning. Center — `seeded` mode labeled on `resident` only and automatically transferred to `intruder`. Right — zero-shot `atlas_3d_syn` semantic 5-part masks decoded deterministically into 7-keypoint CalMS21 skeletons.*

### Modes (`--mode`)

| Mode | What You Provide | Best For |
| --- | --- | --- |
| **`auto`** *(default)* | Tracked mouse polygons (+ any optional part seeds or keypoints) | Automatically picks `seeded` if part polygons exist, `keypoint_guided` if keypoints exist inside instances, or `unsupervised` otherwise. |
| **`seeded`** | Body-part polygons drawn inside **1+ animal** on 1+ seed frames | Custom anatomical definitions (`head`, `snout`, `ear`, `torso`, `tail`), attached hardware (`implant`, `headstage`, `miniscope`), or partial-part tracking (`head` only). |
| **`keypoint_guided`** | Tracked mouse polygons + sparse keypoints (+ optional `PoseSchema`) | Turning sparse landmarks from DINOv3, FastPose, YOLO-Pose, TAPNext, or CoWTracker into dense non-overlapping part masks. |
| **`unsupervised`** | Tracked whole-mouse polygons only | Fastest species-agnostic axial decomposition (`head`/`torso`/`tail` or custom `--parts`) with zero part or keypoint seeds. |
| **`atlas_3d_syn` / `morph_net` / `atlas_hybrid`** | Tracked whole-mouse polygons (+ optional `MousePartMorphNet` checkpoint) | Murine-specific zero-shot 3D atlas registration or neural morphing (covered in full in the [3D Mouse Registration Tutorial](mouse_body_part_registration_tutorial.md)). |

### Feature Backends (`--backbone`)

| Backend | Dependencies | When to Choose |
| --- | --- | --- |
| **`fast`** *(default)* | OpenCV + NumPy | Runs in ~1–3 ms/crop on CPU using illumination-normalized multi-scale CIE Lab, gradient magnitude, local detail features, and edge-preserving guided filtering. Ideal default for long videos. |
| **`dino`** | PyTorch + `transformers` | Dense DINOv3 ViT patch features (`facebook/dinov3-vits16-pretrain-lvd1689m` by default) with foreground debiasing. Best cross-coat semantic consistency. |
| **`hybrid`** | PyTorch + `transformers` + OpenCV | L2-normalized DINOv3 semantic features fused with high-resolution Lab/gradient boundary cues. Sharpest anatomical boundaries on CUDA or Apple Silicon `mps`. |

---

## Step 1: Segment Mouse Body Parts Inside Tracked Masks (GUI & CLI)

First, ensure you have tracked whole-mouse polygons in `<video_stem>/` (from Cutie, SAM3, YOLO, or manual annotation). If you need a quick offline demo clip to practice on, run the 10-second generator in the [3D Mouse Registration Tutorial](mouse_body_part_registration_tutorial.md#generate-a-self-contained-demo-video-cutie-masks-optional).

### Path A — Desktop GUI (`Instance Body Part Segmentation`)

1. Open your tracked video in Annolid (`annolid`, **File → Open Video**).
2. *(Optional, for `seeded` mode)* Scrub to one clear, unoccluded frame:
   - Draw body-part polygons (`head`, `torso`, `tail`, or `head`, `snout`, `ear`, `torso`, `tail`) **inside one mouse's existing whole-body polygon**.
   - Press `Ctrl+S` to save the seed frame. Because `share_seed_across_instances=True` by default, seeding **one** mouse automatically transfers anatomical prototypes to other mice in the video.
3. In the top toolbar **AI Model** dropdown, select **`Instance Body Part Segmentation`**.
4. Click **Predict** to segment body parts across the tracked frame range.

### Path B — Headless CLI (`annolid-run segment-body-parts`)

Run any mode reproducibly from the terminal:

```bash
# 1. Auto mode (fast CPU Lab+gradient features) + hierarchical tracking CSV
annolid-run segment-body-parts mouse_reg_demo/social_mice_demo.mp4 \
  --annotations mouse_reg_demo/social_mice_demo \
  --mode auto \
  --backbone fast \
  --export-csv

# 2. Seeded mode with hybrid DINOv3 + Lab/gradient cues + qualified '<instance>:<part>' labels
annolid-run segment-body-parts /path/to/resident_intruder.mp4 \
  --mode seeded \
  --backbone hybrid \
  --dino-model facebook/dinov3-vits16-pretrain-lvd1689m \
  --qualify-labels \
  --export-csv \
  --export-ethogram \
  --out /path/to/resident_intruder/body_part_report.json

# 3. Keypoint-guided mode turning 7-keypoint mouse skeletons + PoseSchema into dense part masks
annolid-run segment-body-parts /path/to/mouse083.mp4 \
  --annotations /path/to/mouse083 \
  --mode keypoint_guided \
  --keypoint-granularity fine \
  --pose-schema /path/to/pose_schema.yaml \
  --keypoint-part-map "nose=snout,left_ear=ear,right_ear=ear,neck=head,left_hip=torso,right_hip=torso,tail_base=tail" \
  --export-csv

# 4. Unsupervised 3-part decomposition with custom part names
annolid-run segment-body-parts /path/to/open_field.mp4 \
  --mode unsupervised \
  --num-parts 3 \
  --parts head,torso,tail \
  --export-csv
```

![Side-by-side comparison of 3D ground truth vs Annolid predicted head, torso, and tail body-part segmentation on two interacting mice](../imgs/showcase/sim_body_part_segmentation.png)
*Figure 2: Ground-truth 3D anatomical sub-parts compared against Annolid's hierarchical ROI-cropped body-part segmentation on interacting resident-intruder mice.*

---

## Step 2: Handling Merged-Parent Huddles and Partial-Part Seeds

Two real-world lab situations often trip up naive body-part segmenters. Annolid handles both explicitly:

### 1. Merged-Parent Occlusion & Huddle Recovery

During tight social huddling or mounting, upstream whole-mouse trackers occasionally collapse two neighboring mice into one bloated parent polygon. By default, `InstanceBodyPartSegmenter` enables:

- **`split_merged_parent_masks=True`** — detects bloated merged blobs (`merged_area_ratio_threshold=1.50`) or multi-animal keypoint sets inside one mask, splits the parent silhouette using edge-weighted geodesic + Lab color + area-balanced partitioning, and freezes EMA prototype updates during anomalous frames (`anomalous_area_ema_freeze_ratio=1.45`) so prototypes never drift.
- **`recover_missing_merged_instances=True`** — emits the recovered partner's parent polygon (`flags: {"recovered_merged_parent": true}`) and its body parts cleanly.

If your assay intentionally tracks single animals whose visible area fluctuates rapidly (e.g., extreme vertical rearing toward a wide-angle lens) and you want to disable parent splitting, pass:

```bash
annolid-run segment-body-parts /path/to/rearing_assay.mp4 \
  --mode seeded \
  --no-split-merged-parents \
  --no-recover-merged-instances
```

### 2. Partial-Part Seeding (e.g., `head` or `implant` Only)

You do **not** have to trace every body part of the mouse:

- When your seeded body-part polygons cover **less than 75%** of the parent mouse mask (for instance, labeling only `head`, `snout`, or a `miniscope` / `headstage`), Annolid automatically assigns the remaining body area to an internal unassigned background class and omits it from output polygons—so `head` never expands to swallow the torso.
- Force the behavior explicitly on the CLI with `--partial-parts` (keep unseeded body regions unassigned) or `--partition-full-instance` (assign every pixel of the parent silhouette to a named part).
- Prevent runaway expansion across noisy frames with `--max-area-growth 2.5` (limits part area ratio relative to its seed).

---

## Step 3: Direct Multi-Animal Body-Part VOS Tracking with `Cutie (SAM3 Body Parts)`

If you prefer to propagate **both** whole-mouse silhouettes and manual body-part polygons in a **single temporal VOS pass**—for example, tracking `resident`, `intruder`, `head`, `ear`, `tail`, and an attached `headstage` simultaneously—use Annolid's dual-teacher (`SAM 3.1` + `DINOv3 ViT-L/16`) distilled Cutie checkpoint:

| Cutie Checkpoint | Size & Params | Speed vs. Original | Body-Part Held-Out `J&F` | Default Behavior |
| --- | --- | --- | --- | --- |
| **`Cutie (Original Base Mega)`** (`cutie-base-mega.pth`) | `133.94 MB` · `35.02M` | `1.00×` baseline | `0.7798` | Default for standard whole-object videos (strict upstream compatibility). |
| **`Cutie (SAM3 Body Parts)`** (`cutie-sam3-bodyparts.pth`) | `30.26 MB` (`4.43×` smaller) · `15.76M` (`−55%`) | **`1.48×` CPU**, up to **`2.72×` Apple MPS** | **`0.8127` (`+0.0329`)** | **Auto-selected** whenever body-part polygons are detected on the canvas or results folder (unless Original is explicitly pinned). |

### How to Use It in the GUI

1. On a clear seed frame, label your whole mice (`mouse_1`, `mouse_2`) and any anatomical parts (`head`, `torso`, `tail`, bilateral `ear` / `paw`, or attached `implant` / `headstage` / `miniscope` / `collar` / `eartag`).
   - Annolid automatically disambiguates bare duplicate anatomical polygons across multiple mice, bilateral paired parts (`ear`, `paw`), nested hardware sub-regions, and `<instance>:<part>` labels—while keeping static arena objects (`pellet`, `teaball`, `arena`) untouched.
2. Choose your checkpoint strategy:
   - **Top Toolbar AI Model Selector:** Pick **`Cutie`** *(auto-upgrades to `cutie-sam3-bodyparts.pth` when body parts are present)*, **`Cutie (SAM3 Body Parts)`** *(explicitly pins the 30.26 MB distilled VOS model)*, or **`Cutie (Original Base Mega)`** *(explicitly pins the 133.94 MB upstream checkpoint)*.
   - **Global Override:** Open **Advanced Parameters → Segmentation → Cutie VOS checkpoint** (also applies to `Cutie + DINOv3 Keypoint Segmentation`).
   - **Batch Multi-Video (`Video Manager → Track All`):** Use the **`Cutie:`** checkpoint selector next to **Track All**.
3. Click **Predict** (or **Track All**). On first use, Annolid auto-downloads and SHA-256 verifies `cutie-sam3-bodyparts.pth` (routing downloads to `~/.annolid/workspace/downloads` on read-only desktop bundles) with an automatic `< 0.5 s` offline compression fallback from `cutie-base-mega.pth`.

### Direct Python API

```python
from annolid.segmentation.cutie_vos.video_processor import CutieVideoProcessor

processor = CutieVideoProcessor(
    "/path/to/resident_intruder.mp4",
    model_weights_path="cutie-sam3-bodyparts.pth",
)
processor.process_video_frames(start_frame=0)
```

!!! tip "Compact `CutieBodyPartSegHead v2` (581 KB) & Weak Keypoint-to-Part Adaptation"
    For dense 6-class semantic body-part decoding (`head`, `snout`, `ear`, `torso`, `tail`) directly on frozen `cutie-sam3-bodyparts.pth` decoder features, use `CutieBodyPartSegConfig.v2_default()` and `predict_cutie_body_part_probs(...)` in `annolid.segmentation.cutie_vos.model.cutie_body_part_seg` (coat-invariant foreground normalization, multi-scale mask geometry, strict zero-leakage containment, optional $D_4$ equivariant TTA, and Active-QC entropy). To adapt from sparse 7-keypoint corpora (such as Caltech MARS, DeepLabCut, or SLEAP) without hand-drawing part polygons, synthesize dense weak semantic masks via `keypoints_and_mask_to_semantic_parts(...)` (`annolid.data.body_part_dataset`) or run `scripts/benchmark_cutie_bodypart_mars.py` (see [`paper/parts_before_points/parts_before_points.md`](https://github.com/healthonrails/annolid/blob/main/paper/parts_before_points/parts_before_points.md)).

---

## Step 4: Decode Mouse Body-Part Masks into CalMS21 7-Keypoint Skeletons

Because `semantic` body-part segmentation uses chirality-free labels (`head`, `snout`, `ear`, `torso`, `tail`), pixel classifiers never confuse left vs. right ears during rotation. Annolid's geometric solver (`annolid.postprocessing.body_part_to_pose`) resolves left/right chirality analytically from the mouse's spine heading (`tail_base → neck → nose`) to emit a standard **CalMS21/MARS 7-keypoint skeleton** (`nose`, `left_ear`, `right_ear`, `neck`, `left_hip`, `right_hip`, `tail_base`):

```python
from annolid.postprocessing.body_part_to_pose import (
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation import (
    BodyPartSegmentationConfig,
    InstanceBodyPartSegmenter,
)

# 1. Segment semantic body parts inside tracked mouse masks
segmenter = InstanceBodyPartSegmenter(
    BodyPartSegmentationConfig(
        mode="atlas_3d_syn",        # or "seeded" / "morph_net"
        atlas_camera_view="top",
        atlas_granularity="semantic",
    )
)
preds_by_inst = segmenter.segment_frame(frame_rgb, instance_masks)

# 2. Decode each mouse's part masks into 7 anatomical keypoints
H, W = frame_rgb.shape[:2]
pose_cfg = BodyPartPoseConfig(chirality="calms21")  # or "anatomical"

for inst_label, part_preds in preds_by_inst.items():
    full_part_masks = {
        pname: pred.to_full_mask(H, W) for pname, pred in part_preds.items()
    }
    keypoints, heading_u = extract_pose_from_part_masks(
        full_part_masks,
        instance_mask=instance_masks[inst_label],
        config=pose_cfg,
    )
    coords = {k: (round(pt.x, 1), round(pt.y, 1)) for k, pt in keypoints.items()}
    print(f"{inst_label}: {coords}")
```

!!! tip "Multi-Animal Detection Grouping ($N \ge 3$ Mice) & Headstage Splits"
    When decoding standalone multi-object part detections (for example from a hierarchical `YOLO11n-seg` model trained on `resident`, `intruder`, `head`, `snout`, `ear`, `torso`, `tail`), use `group_part_detections_to_pose_frame(..., dedup_parents=False)` to automatically merge headstage-split torso fragments, assign unique instance names (`mouse_1`, `mouse_2`, `mouse_3`, …), and produce a standard Annolid `PoseFrame` compatible with `eval-pose`, `filter-pose`, and Keypoint-MoSeq Studio.

---

## Step 5: Compute Anatomical Posture & Directed Social-Contact Ethograms

Once body-part polygons are saved in `<video_stem>/` (either from `segment-body-parts`, `register-mouse-parts`, or `Cutie (SAM3 Body Parts)`), compute frame-level posture states, head-body deflection kinematics, directed dyadic social-contact bouts, and active-learning review queues with **`annolid-run body-part-ethogram`** (or inline via `--export-ethogram`):

```bash
annolid-run body-part-ethogram mouse_reg_demo/social_mice_demo \
  --fps 30.0 \
  --camera-view top \
  --contact-margin-px 6.0 \
  --min-bout-frames 3 \
  --max-uncertain-frames 10 \
  --output-prefix mouse_reg_demo/ethogram_csvs \
  --events-csv mouse_reg_demo/body_part_events.csv \
  --out-json mouse_reg_demo/body_part_ethogram_summary.json
```

### Outputs Produced

| Artifact | Contents & Columns |
| --- | --- |
| `<output_prefix>/body_part_body_part_kinematics.csv` | Per-frame, per-mouse `whole_area_px`, `elongation_ratio`, `head/torso/tail/limbs_area_ratio`, `head_yaw_deg`, `body_yaw_deg`, `head_body_deflection_deg`, `head_tail_span_ratio`, `curl_groom_index`, `rearing_index`, `posture_state`, and part confidences. |
| `<output_prefix>/body_part_body_part_contacts.csv` | Per-frame ordered dyadic boundary distances (`head_to_head_px`, `head_to_tail_px`, `torso_to_torso_px`) and boolean flags for `nose_to_nose`, `anogenital_sniff`, and `side_by_side_huddle`. |
| `<output_prefix>/body_part_body_part_bouts.csv` | Contiguous social-contact bouts (`actor`, `recipient`, `behavior`, `start_frame`, `end_frame`, `duration_frames`, `duration_s`, `min_distance_px`). |
| `body_part_events.csv` (`--events-csv`) | Canonical Annolid / BORIS behavior event table (`Recording time, Subject, Behavior, Event, Modifiers`) containing `start`/`stop` events for all social-contact bouts (`recipient=<name>`) and posture bouts (`posture_locomotion`, `posture_stationary_crouch`, `posture_curled_grooming`, `posture_rearing`)—ready for Annolid's **Timeline**, `annolid-run time-budget`, `annolid-run behavior-irr`, and `annolid-run behavior-cohort`. |
| `body_part_ethogram_summary.json` (`--out-json`) | Structured counts, total bout durations, `posture_frame_counts`, and ranked **`uncertain_frames`** (frames with low part confidence, missing `head`/`torso`, or abrupt `> 2×` head-area jumps for fast human-in-the-loop review). |

!!! note "Viewpoint-Aware Posture Disentanglement (`--camera-view`)"
    In overhead (`top`) recordings, upright bipedal rearing foreshortens both body area and elongation along the spine without lateral curling, whereas `curled_grooming` exhibits high `head_body_deflection_deg` and shortened `head_tail_span_ratio`. In `oblique` or `side` recordings, `body-part-ethogram` incorporates upward head pitch and visible limb/keypoint lift so rearing is cleanly separated from lateral grooming curls.

---

## Step 6: Quality Control, Downstream Analytics & Reproducible Datasets

### 1. Audit Body-Part Integrity with `annolid-run track-qc`

Annolid's Track QC distinguishes whole-animal polygons from child body-part polygons (identified by boolean `flags: {"is_body_part": true}`, `semantic_type: "body_part"`, `parent_instance`, and `part_label`):

```bash
annolid-run track-qc mouse_reg_demo/social_mice_demo \
  --expected-instances 2 \
  --review-csv mouse_reg_demo/review_queue.csv \
  --issues-csv mouse_reg_demo/track_issues.csv \
  --out mouse_reg_demo/track_qc_report.json
```

Child body parts will **not** trigger false whole-animal count or cross-animal overlap alerts; instead, Track QC runs three dedicated intra-instance checks:

- `body_part_outside_instance` — warns if `> 15%` of a body-part polygon spills outside its `parent_instance` polygon.
- `body_part_overlap` — warns if sibling parts of the same animal overlap with `IoU >= 0.10`.
- `body_part_missing_parent` — warns if a body-part polygon references a `parent_instance` absent on that frame.

### 2. Zone & Social Analytics with `anchor_part="head"`

Exporting `--export-csv` writes whole-mouse trajectories under `<instance>` (e.g., `resident`) and anatomical parts under `<instance>:<part>` (e.g., `resident:head`, `resident:snout`). Downstream zone and social analyzers (`GenericZoneEngine`, `TrackingResultsAnalyzer`, `compute_pairwise_centroid_summary`) automatically exclude `<instance>:<part>` rows from conspecific counts while letting you score head-entry zone occupancy (`anchor_part="head"` — for example novel-object or three-chamber investigation) with automatic fallback to whole-body centroids whenever a part is briefly occluded.

### 3. Build Multi-Format Training Datasets & Run Reproducible Benchmarks

When training external supervised body-part detectors (`YOLO11n-seg`, `COCO-Seg`, or compact temporal `CutieBodyPartSegHead`), use `annolid.data.body_part_dataset` to convert pixel-exact `(track_id, fine_part_id)` maps into synchronized:

1. **YOLO-Seg** hierarchical polygons (`resident`, `intruder`, `head`, `snout`, `ear`, `torso`, `tail`) with `expand_snout_muzzle_mask(...)` preventing tiny 2–4 px rhinarium tips from vanishing,
2. **COCO Instance Segmentation JSON** (`annotations/{train,val}.json`), and
3. **Packed 6-class semantic part masks** (`0=bg, 1=head, 2=snout, 3=ear, 4=torso, 5=tail`).

To reproduce Annolid's 5-experiment comparison (zero-shot ANTs SyN+, compact `MousePartMorphNet` PyTorch & ONNX, hybrid fusion, 1-frame seeded propagation, and supervised ROI U-Net baselines across in-domain, out-of-distribution, label-efficiency, and 7-keypoint pose decoding metrics):

```bash
# Quick CPU verification run (synthetic fallback if Three.js eval suite is absent)
.venv/bin/python scripts/run_body_part_paper_benchmark.py --quick --device cpu

# Full 9-scenario benchmark with bootstrap 95% CIs, Wilcoxon/McNemar tests, LaTeX tables & figures
.venv/bin/python scripts/run_body_part_paper_benchmark.py --device cpu
```

---

## End-to-End Offline Python Script (Run in 5 Seconds)

Run this self-contained script in `.venv` to exercise **single-animal seeded transfer**, **CalMS21 7-keypoint pose decoding**, and **body-part posture & social-contact ethogram analysis** offline:

```python
import cv2
import numpy as np
from annolid.postprocessing.body_part_ethogram import analyze_body_part_ethogram
from annolid.postprocessing.body_part_to_pose import (
    BodyPartPoseConfig,
    extract_pose_from_part_masks,
)
from annolid.segmentation import (
    BodyPartSegmentationConfig,
    InstanceBodyPartSegmenter,
    Mouse3DAtlas,
    Mouse3DPose,
)
from annolid.utils.body_part_shapes import build_body_part_shape_dict

H, W = 280, 350
atlas = Mouse3DAtlas()
r_res = atlas.render(
    Mouse3DPose(yaw_deg=18.0, elevation_deg=90.0, spine_bend=0.35, tx=-0.16, ty=-0.26, scale=0.68),
    image_size=(H, W),
    granularity="semantic",
)
r_int = atlas.render(
    Mouse3DPose(yaw_deg=-162.0, elevation_deg=90.0, spine_bend=-0.30, tx=0.18, ty=0.26, scale=0.66),
    image_size=(H, W),
    granularity="semantic",
)

rgb = np.full((H, W, 3), (218, 206, 186), dtype=np.uint8)
rgb[r_res.binary_mask] = (44, 48, 56)
rgb[r_int.binary_mask] = (230, 224, 216)
masks = {"resident": r_res.binary_mask, "intruder": r_int.binary_mask}

# 1. Seed ONLY 'resident' -> automatically share anatomical prototypes to 'intruder'
seed_parts = {
    "resident": {
        pname: (r_res.part_map == idx)
        for idx, pname in enumerate(r_res.part_names, start=1)
    }
}
segmenter = InstanceBodyPartSegmenter(
    BodyPartSegmentationConfig(
        mode="seeded",
        feature_backend="fast",
        share_seed_across_instances=True,
    )
)
segmenter.fit_seed_frame(rgb, masks, seed_parts)
preds = segmenter.segment_frame(rgb, masks)

# 2. Decode CalMS21 7-keypoint skeletons & package LabelMe shapes for ethogram scoring
shapes = []
for gid, (inst_lbl, inst_mask) in enumerate(masks.items(), start=1):
    cnts, _ = cv2.findContours(inst_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = [[float(p[0][0]), float(p[0][1])] for p in max(cnts, key=cv2.contourArea)]
    shapes.append({"label": inst_lbl, "points": poly, "group_id": gid, "shape_type": "polygon", "flags": {}})

    part_masks = {pname: pr.to_full_mask(H, W) for pname, pr in preds[inst_lbl].items()}
    kps, _ = extract_pose_from_part_masks(
        part_masks,
        instance_mask=inst_mask,
        config=BodyPartPoseConfig(chirality="calms21"),
    )
    print(f"{inst_lbl}: parts={sorted(part_masks.keys())} | decoded_kps={len(kps)}")

    for pname, pr in preds[inst_lbl].items():
        shapes.append(
            build_body_part_shape_dict(
                points=[[float(x), float(y)] for x, y in pr.polygon],
                parent_instance=inst_lbl,
                part_label=pname,
                group_id=gid,
                confidence=pr.confidence,
                area_ratio=pr.area_ratio,
                mode="seeded",
            )
        )

# 3. Compute body-part posture & social-contact ethogram
ethogram = analyze_body_part_ethogram([(0, {"shapes": shapes})], fps=30.0, camera_view="top")
print("Ethogram summary:", ethogram.to_summary_dict()["posture_frame_counts"])
```

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| **Unsupervised mode swaps `head` and `tail` on a stationary frame** | Pure axial `unsupervised` mode has no species-specific 3D template prior. | Switch to `--mode atlas_3d_syn` for mice, draw a single `head` seed polygon (`--mode seeded`), or supply at least 2 keypoints (`--mode keypoint_guided`). |
| **Seeded `head` polygon expands into the torso** | Full-instance partitioning forced on a partial seed, or loose area growth limit. | Pass `--partial-parts` and tighten `--max-area-growth 1.8`. |
| **Cross-coat seeded transfer misses fine features (`snout`/`ear`) on a different strain** | Fast Lab color cues differ sharply between a black C57 seed and a white BALB/c conspecific. | Switch `--backbone hybrid` (DINOv3 semantic cues + Lab edges), seed one frame containing both strains, or use `--mode atlas_3d_syn`. |
| **Cutie creates duplicate/conflicting `head` labels for two mice** | Bare duplicate labels saved without parent polygons or using an older custom checkpoint. | Keep whole-animal parent polygons on the seed frame (or use `group_id` / `<instance>:<part>` labels) and run **`Cutie (SAM3 Body Parts)`** (or default **`Cutie`** with auto-upgrade). |
| **Rearing is misclassified as `curled_grooming` in `body-part-ethogram`** | Default `camera_view="auto"` used on a strongly angled oblique/side rig. | Pass `--camera-view oblique` (or `side` / `top` / `bottom`) explicitly to `annolid-run body-part-ethogram`. |
| **Track QC flags `body_part_outside_instance`** | Manual part polygon was edited past the parent boundary or saved after an outdated parent mask. | Re-run `segment-body-parts` (which hard-clips parts strictly inside each parent mask) or update the parent polygon on the flagged frame. |
