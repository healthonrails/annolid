# Step-by-Step Tutorial: 3D Mouse Body-Part Registration (ANTs SyN) & Compact `MousePartMorphNet`

This tutorial walks step by step through Annolid's **mouse instance mask body-part registration** workflows—turning already-tracked whole-mouse masks (from Cutie, SAM2/SAM3, YOLO, or manual polygons) into anatomically registered body-part polygons (`head`, `snout`, `ear`, `torso`, `limbs`, `tail`, or fine 11-part anatomy) and optional 2D anatomical keypoints.

You will learn how to run all three registration engines across the **3D Mouse Body-Part Studio (GUI)**, the **`annolid-run` CLI**, and the **Python API**:

1. **Zero-shot 3D Mouse Atlas ANTs SyN (`atlas_3d_syn`)** — pure NumPy + OpenCV rigid → articulated 3D pose → multi-resolution Symmetric Diffeomorphic (`SyN-2D`) registration with Jacobian folding checks and **zero PyTorch or manual part seeds required**.
2. **Compact Trainable `MousePartMorphNet` (`morph_net`)** — lightweight depthwise-separable U-Net (`~105K–403K` params, `< 750 KB` FP16) combining VoxelMorph-style differentiable Stationary Velocity Field (`SVF`) atlas warping with dense segmentation, optional self-supervised ANTs SyN distillation on your video's real Cutie masks, and **zero-PyTorch ONNX Runtime** deployment.
3. **Hybrid (`atlas_hybrid`)** — fast neural initialization from `MousePartMorphNet` followed by diffeomorphic ANTs SyN refinement.

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>Zero-Shot ANTs SyN</strong>
    <span>Pure NumPy + OpenCV · 4 views · 4 schemas</span>
  </div>
  <div class="ann-stat">
    <strong>0.950 Dice · 0.00% Folds</strong>
    <span>Rigid (0.864) → SyN (0.950) with det(J) QC</span>
  </div>
  <div class="ann-stat">
    <strong>105K–403K MorphNet</strong>
    <span>VoxelMorph SVF + Seg · FP16 .pt &amp; .onnx</span>
  </div>
  <div class="ann-stat">
    <strong>Bidirectional Anchor</strong>
    <span>Automatic polarity consensus across huddles</span>
  </div>
</div>

For the broader body-part segmentation architecture, `seeded` / `keypoint_guided` / `unsupervised` modes, `Cutie (SAM3 Body Parts)` weights, and downstream ethograms, pair this guide with:

- [Mouse Instance Body-Part Segmentation, Part-to-Pose & Ethograms Tutorial](mouse_body_part_segmentation_tutorial.md)
- [Instance Body Part Segmentation Reference](../body_part_segmentation.md)

---

## How the 3-Stage Registration Pipeline Works

```mermaid
flowchart LR
    A["Tracked Mouse Mask\n(Cutie / SAM / YOLO / Polygon)"] --> B["Stage 1: Rigid + Articulated 3D Pose\n(Mouse3DAtlas: yaw, elev, spine, head, tail)"]
    B --> C["Stage 2: Multi-Res ANTs SyN-2D\n(Symmetric LNCC + Active Demons on Mask/SDF/RGB)"]
    C --> D["Stage 3: Diffeomorphic Pullback\n(Part Probs + 2D Keypoints + det(J) QC)"]
    D --> E["Disjoint Body-Part Polygons\n(AnnotationStore / JSON / CSV / Ethogram)"]
    D -. "Optional SyN Distillation" .-> F["Compact MousePartMorphNet\n(SVF Warp + Dense Seg -> .pt / .onnx)"]
    F -. "Fast Inference / Hybrid" .-> E
```

Every animal instance is cropped around its own padded bounding box and hard-masked to its parent silhouette, guaranteeing **zero cross-animal bleed** and **disjoint sibling body parts** even during tight social contact.

---

## Choose Your Method, Granularity, and Camera View

### Registration Methods (`--method`)

| Method | Requirements | Runtime & Footprint | Best For |
| --- | --- | --- | --- |
| **`atlas_3d_syn`** *(default)* | Pure NumPy + OpenCV (works in lean `annolid[gui]`) | ~80–180 ms/instance on CPU; zero weights needed | Immediate zero-shot estimation on any tracked mouse video, interactive QC, and generating pseudo-labels for distillation. |
| **`morph_net`** | Trained `.pt` (PyTorch) or `.onnx` (ONNX Runtime, **zero PyTorch**) | ~5–10 ms/instance; ~280–750 KB FP16 | High-throughput long videos, real-time CPU passes, or lab-adapted assays after synthetic + Cutie-mask distillation. |
| **`atlas_hybrid`** | `MousePartMorphNet` checkpoint (`.pt`/`.onnx`) + OpenCV | ~40–90 ms/instance | Combining fast neural appearance/posture recognition with strict diffeomorphic silhouette alignment. |

### Anatomical Granularities (`--granularity`) & Camera Views (`--camera-view`)

| Granularity | Predicted Part Labels | Typical Use Case |
| --- | --- | --- |
| `coarse` | `head`, `torso`, `tail` | Fast axial orientation, head-body deflection, and basic social-contact ethograms. |
| `coarse_limbs` | `head`, `torso`, `limbs`, `tail` | Oblique/side/bottom assays where limb area aids rearing or gait detection. |
| `semantic` *(default)* | `head`, `snout`, `ear`, `torso`, `tail` | Chirality-free murine anatomy matching `annolid.data.body_part_dataset` and 7-keypoint CalMS21 pose decoding. |
| `fine` | `head`, `snout`, `left_ear`, `right_ear`, `neck`, `torso`, `left_forelimb`, `right_forelimb`, `left_hindlimb`, `right_hindlimb`, `tail` | Full 11-part 3D mouse decomposition mirroring Annolid's `two_mice_model.js` digital twin. |

| Camera View | Elevation | When to Select |
| --- | --- | --- |
| `auto` *(default)* | Searches top / oblique / side hypotheses | Mixed or unknown camera elevation. |
| `top` | `90°` (dorsal) | Standard overhead open-field and home-cage rigs (fastest and sharpest prior). |
| `oblique` | `45°` | Angled home-cage or behavioral box cameras. |
| `side` | `0°` (lateral) | Side-view gait, rearing, or cylinder tests. |
| `bottom` | `-90°` (ventral) | Transparent-floor / glass-bottom gait rigs. |

![Four anatomical mouse body-part granularities registered by ANTs SyN on a curved mouse alongside four 3D camera viewpoint projections with projected 2D keypoints](../imgs/mouse_body_parts/04_multiview_granularity_showcase.png)
*Figure 1: Top row — zero-shot ANTs SyN registration across all four anatomical schemas (`coarse`, `coarse_limbs`, `semantic`, `fine`) on a curved top-down mouse mask (`Dice 0.94`). Bottom row — `Mouse3DAtlas` multi-view projections (`top`, `oblique`, `side`, `bottom`) with their 10 projected 3D→2D landmarks (`nose`, `left_ear`, `right_ear`, `neck`, `spine_mid`, `left_hip`, `right_hip`, `tail_base`, `tail_mid`, `tail_tip`).*

---

## Prerequisites & Optional 10-Second Offline Demo Clip

### Prerequisites

- **For `atlas_3d_syn` (GUI Studio & CLI):** Standard lean `annolid[gui]` (OpenCV + NumPy). No PyTorch or GPU required.
- **For `MousePartMorphNet` training / `.pt` inference:** PyTorch (`cpu`, Apple Silicon `mps`, or `cuda`).
- **For lightweight `.onnx` inference without PyTorch:** `onnxruntime` (plus `onnx` at export time).
- **Input data:** A mouse video (`.mp4`/`.avi`) with whole-mouse polygons already tracked into `<video_stem>/` (per-frame LabelMe `.json` files and/or `<video_stem>_annotations.ndjson` from Cutie, SAM3, YOLO, or manual labeling).

### Generate a Self-Contained Demo Video & Cutie Masks (Optional)

If you want to practice every GUI and CLI step immediately without a lab recording, run this snippet from your activated `.venv`. It creates `./mouse_reg_demo/social_mice_demo.mp4` and a tracked `AnnotationStore` containing 10 frames of two interacting mice (`resident` and `intruder`) whose masks match Cutie's exact on-disk contract:

```python
from pathlib import Path
import cv2
import numpy as np
from annolid.segmentation.mouse_3d_atlas import Mouse3DAtlas, Mouse3DPose
from annolid.utils.annotation_store import AnnotationStore

root = Path("mouse_reg_demo")
video_path = root / "social_mice_demo.mp4"
ann_dir = root / "social_mice_demo"
ann_dir.mkdir(parents=True, exist_ok=True)

H, W = 320, 420
atlas = Mouse3DAtlas()
writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (W, H))
store = AnnotationStore(ann_dir / f"{ann_dir.name}_annotations.ndjson")

for fidx in range(10):
    t = fidx / 9.0
    rgb = np.full((H, W, 3), (218, 206, 186), dtype=np.uint8)
    shapes = []
    specs = [
        ("resident", (42, 44, 52), Mouse3DPose(
            yaw_deg=22.0 + 18.0 * np.sin(t * np.pi), elevation_deg=90.0,
            spine_bend=0.45 * np.cos(t * np.pi), head_yaw=0.22,
            tail_curl=-0.65, tail_length_ratio=0.92, scale=0.68,
            tx=-0.36 + 0.14 * t, ty=-0.06,
        )),
        ("intruder", (232, 226, 218), Mouse3DPose(
            yaw_deg=-155.0 - 14.0 * t, elevation_deg=90.0,
            spine_bend=-0.38, head_yaw=-0.18,
            tail_curl=0.55, tail_length_ratio=0.88, scale=0.64,
            tx=0.34 - 0.16 * t, ty=0.10,
        )),
    ]
    for label, coat_rgb, pose in specs:
        rendered = atlas.render(pose, image_size=(H, W), granularity="semantic")
        mask = rendered.binary_mask
        shade = np.clip(0.55 + 0.65 * rendered.shading_map, 0.35, 1.20)
        coat = np.clip(np.asarray(coat_rgb, dtype=np.float32) * shade[..., None], 12, 250).astype(np.uint8)
        rgb[mask] = coat[mask]
        pink = (rendered.fine_part_map == 2) | (rendered.fine_part_map == 3) | (rendered.fine_part_map == 4) | (rendered.fine_part_map == 11)
        rgb[pink] = (176, 128, 136)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        poly = [[float(p[0][0]), float(p[0][1])] for p in max(cnts, key=cv2.contourArea)]
        shapes.append({
            "label": label, "points": poly, "group_id": None,
            "shape_type": "polygon", "flags": {}, "visible": True,
            "description": "CutieMask",
        })
    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    store.put_frame(fidx, {
        "frame": fidx, "version": "5.1.0", "flags": {},
        "imagePath": f"{ann_dir.name}_{fidx:09d}.png", "imageData": None,
        "imageHeight": H, "imageWidth": W, "shapes": shapes,
    })

writer.release()
print(f"Created demo clip: {video_path} + {store.store_path}")
```

---

## Step 1: Open 3D Mouse Body-Part Studio & Run Single-Frame Diagnostics (GUI)

Launch Annolid (`annolid`), open your tracked video (**File → Open Video**), and navigate to any frame that contains tracked mouse polygons (or `mask` / `rectangle` shapes).

Open **3D Mouse Body-Part Studio** from any of three entry points:

- **AI & Models → 3D Mouse Body-Part Studio (ANTs SyN / MorphNet)…**
- **Analysis → 3D Mouse Body-Part Studio (ANTs SyN / MorphNet)…**
- **Right-click any tracked mouse polygon on the canvas → Estimate Mouse Body Parts (3D Atlas / MorphNet)…** *(automatically selects that instance and launches a live preview).*

On **Tab 1: 1. Register & Preview (Current Frame)**:

1. **Select Target Instance(s):** Keep `All instances on current frame` (or choose one specific mouse, such as `resident`). Click **Refresh** after scrubbing to a different frame on the main canvas.
2. **Choose Method & Anatomy:**
   - **Method:** `3D Mouse Atlas (ANTs SyN — zero-shot)`
   - **Camera View:** `Top-Down (Dorsal)` (or `Auto (Top / Oblique / Side)` if unsure)
   - **Body-Part Schema:** `Semantic 5-part (head, snout, ear, torso, tail)`
   - **Tail Handling:** `Auto-detect tail in mask` (switch to `Body only (exclude tail)` if your tracker regularly drops the tail)
   - **Head/Tail Polarity:** `Auto`
3. **Configure ANTs SyN & Output Options:**
   - **Registration Grid:** `96 px (Balanced)` (`64 px` for rapid checks, `128 px` for fine ears/limbs)
   - **SyN Iterations:** `Coarse: 18`, `Fine: 12`, **Fluid Smoothness σ:** `2.60`
   - Keep **Edge-preserving Guided Filter + Potts refinement** checked for crisp boundaries inside the Cutie mask.
   - Optionally check **Also emit estimated 2D anatomical mouse keypoints** to project the 10 atlas landmarks (`nose`, `left_ear`, `right_ear`, `neck`, `spine_mid`, `left_hip`, `right_hip`, `tail_base`, `tail_mid`, `tail_tip`) onto the frame.
   - Optionally check **Qualify labels as `<instance>:<part>`** if you prefer explicit qualified polygon labels (`resident:head`) over bare part names (`head` + `parent_instance="resident"` metadata).
4. Click **Run Registration Preview on Frame**.

![3D Mouse Body-Part Studio Tab 1 showing ANTs 3D Atlas SyN registration on resident and intruder mice with four diagnostic panels: body-part overlay with keypoints, rigid versus SyN warped 3D atlas, diffeomorphic warp grid with Jacobian heatmap, and quantitative QC metrics](../imgs/mouse_body_parts/01_studio_tab1_ants_syn_preview.png)
*Figure 2: Tab 1 (**Register & Preview**) after zero-shot ANTs 3D Atlas SyN registration across two mice (`11` body-part polygons, mean Dice `0.957`, `352.5 ms` total on CPU). Inspecting `resident` confirms Rigid `0.864` → SyN `0.950` Dice, `0.00%` folded pixels (`min_jacobian = 0.549`), and high-confidence tail polarity (`0.362 [OK]`).*

### Reading the 4-Panel Registration Diagnostics

| Panel | What to Inspect | Healthy Range / Warning Sign |
| --- | --- | --- |
| **1. Cutie Mask → Estimated Body Parts** | Color-coded part overlay strictly clipped to the parent mask, plus diamond markers when keypoints are enabled. | Snout (magenta) sits at the anterior tip, ears (amber) flank the skull, and tail (coral) tracks the thin caudal extension. |
| **2. 3D Mouse Atlas (Rigid Fit \| SyN Warped)** | Left: Stage 1 rigid+articulated 3D template fit. Right: Stage 2 diffeomorphically warped atlas inside the target mask. | Warped silhouette should snugly match curled backs, tucked postures, and curved tails. |
| **3. ANTs SyN Warp Grid & Jacobian `det(J)`** | Regular lattice deformed by the SyN pullback field, shaded by local Jacobian determinant (`det(J) > 0` preserves topology). | Smooth grid lines without self-crossings; `folded=0.00%` (`min_jacobian > 0.25`). If folds appear, increase **Fluid Smoothness σ** (e.g., `2.6 → 3.4`). |
| **4. Registration QC Metrics & Fitted 3D Pose** | Before/after `Mask Dice`, `SDF NCC`, `Jacobian det(J)`, displacement, runtime, `Polarity Margin / Cue`, fitted 3D angles (`yaw`, `elev`, `spine_bend`, `head_yaw`, `tail_curl`), and per-part areas. | If polarity reads `[AMBIGUOUS — check Flip 180°]` (for example on a perfectly symmetric tailless huddled blob), click **Flip 180° & Re-run**. |

5. When the preview looks right, click **Apply Body Parts to Canvas** to write the predicted body-part polygons (and optional keypoints) onto the current frame in an **Undo-safe** (`Ctrl+Z`) edit.

---

## Step 2: Propagate Across an Entire Tracked Video (GUI & CLI)

Once you confirm your settings on one or two representative frames, propagate across the entire video. Annolid supports **three equivalent ways** to run batch registration:

### Option A — Studio Tab 2 (Recommended for Interactive QC)

Switch to **Tab 2: 2. Batch Video (Cutie Masks)**:

1. Confirm **Source Video** and **Tracked Results Folder** (auto-filled from the open session; works seamlessly with per-frame LabelMe `.json` files, `AnnotationStore` `*_annotations.ndjson`, or both).
2. Set **Frame Range** (`Start`, `End`, `Step` — test on a 50-frame slice first for long recordings).
3. Select your output contracts (Tab 2 automatically reuses your Tab 1 method, camera view, granularity, SyN parameters, and keypoint/label toggles):
   - **Write per-frame LabelMe `.json` files alongside AnnotationStore** *(optional — by default Annolid writes compactly to `*_annotations.ndjson` so long videos stay fast).*
   - **Export hierarchical `*_tracking.csv` (`<instance>:<part>`)** *(checked by default — adds child part rows such as `resident:head` without colliding with whole-animal `resident` rows).*
   - **Export body-part posture & social-contact ethogram CSV/JSON** *(computes `locomotion` / `stationary_crouch` / `curled_grooming` / `rearing` postures plus directed `nose_to_nose`, `anogenital_sniff`, and `side_by_side_huddle` bouts).*
4. Click **Run Batch Registration Across Video**.
5. After completion, review the log summary (`mean_dice`, `Bidirectional Polarity Anchor Frame`, `Ambiguous Polarity Frames Flagged`, and `Top uncertain frames`) and click **Jump to Most Uncertain Frame** to inspect any flagged frame directly on the main canvas!

![3D Mouse Body-Part Studio Tab 2 showing completed batch video registration across 10 frames and 20 mouse observations with tracking CSV, ethogram JSON, and active Jump to Most Uncertain Frame button](../imgs/mouse_body_parts/02_studio_tab2_batch_video.png)
*Figure 3: Tab 2 (**Batch Video**) after batch ANTs SyN propagation (`10 frames`, `20` mouse instances, `99` body-part polygons, `mean_dice = 0.9334`), exporting both hierarchical `*_tracking.csv` and `*_body_part_ethogram.json`.*

### Option B — Top Toolbar Quick Run (`Predict`)

For one-click zero-shot registration without opening the studio dialog:

1. Select **`3D Mouse Atlas Body Parts (ANTs SyN)`** in Annolid's top toolbar **AI Model** selector (also searchable under **More models…**).
2. Click **Predict** to register all tracked mouse instances across the active video range.

### Option C — Headless CLI (`annolid-run register-mouse-parts`)

Run reproducible, scriptable batch registration from the terminal:

```bash
# Zero-shot ANTs 3D Mouse Atlas SyN with semantic 5-part output, keypoints, CSV, and ethogram
annolid-run register-mouse-parts mouse_reg_demo/social_mice_demo.mp4 \
  --annotations mouse_reg_demo/social_mice_demo \
  --method atlas_3d_syn \
  --camera-view top \
  --granularity semantic \
  --tail-mode auto \
  --work-size 96 \
  --syn-iters-coarse 18 \
  --syn-iters-fine 12 \
  --syn-sigma 2.6 \
  --emit-keypoints \
  --export-csv \
  --export-ethogram \
  --out mouse_reg_demo/registration_report.json
```

!!! note "Automatic Bidirectional Polarity Anchoring in Batch Mode"
    When a recording starts with a huddled or tailless mouse (where frame `0` alone has weak anterior/posterior cues), `InstanceBodyPartVideoProcessor` pre-scans tracked trajectories via `prescan_atlas_polarity_anchor_and_velocities(...)` to locate the strongest unambiguous **polarity anchor frame** (visible thin tail, external keypoints, or brisk forward locomotion) and propagates temporal heading outward **both forward and backward** so early huddled frames inherit accurate head/tail orientation.

---

## Step 3: Design, Train & Distill a Compact `MousePartMorphNet`

Zero-shot `atlas_3d_syn` requires no training, but if you process hours of video on CPU—or want a fast model adapted to your specific arena, coat strain, and Cutie mask artifacts—train a compact **`MousePartMorphNet`**.

### Architecture Presets

Every preset uses a depthwise-separable residual U-Net with Squeeze-and-Excitation, multi-dilation ASPP context, a VoxelMorph-style differentiable **Stationary Velocity Field (SVF)** atlas-warping head (5 scaling-and-squaring steps), and a spatial gate fusing the warped 3D atlas prior with direct dense part logits:

| Preset | Input Size | Channels | Parameters (Semantic 5-part, with ASPP) | FP16 `.pt` Size | Best For |
| --- | --- | --- | --- | --- | --- |
| **`micro`** | `64 × 64` | `16, 32, 48, 64` | `104,625` | ~290 KB | Fastest real-time CPU videos & automatic on-demand bootstrapping. |
| **`balanced`** *(default for training)* | `64 × 64` | `24, 48, 72, 96` | `229,413` | ~636 KB | Best accuracy-speed balance for general top-down / multi-view sessions. |
| **`high_detail`** | `96 × 96` | `32, 64, 96, 128` | `402,521` | ~1.0 MB | Sharpest snout, pinnae (ears), and fine 11-part limb segmentation. |

Inputs are canonicalized per instance into either **8 channels** (`mask`, normalized `SDF`, local `thickness`, canonical `(x, y)` coordinates, and normalized `RGB`) or **5 geometry-only channels** (`--no-rgb` / unticking RGB) for strict coat- and lighting-invariance (such as IR night vs. daylight).

### Training in Studio Tab 3 (GUI)

Switch to **Tab 3: 3. Design & Train Small Network**:

1. Pick **Architecture Preset** (`Balanced`), **Target Part Schema** (`Semantic 5-part`), and **Camera Distribution** (`Top-Down (Dorsal)` or `Auto (Multi-View)`).
2. Leave **Use Mask + SDF + Appearance RGB (8ch)** checked (during training, 40% RGB dropout automatically keeps the network resilient to unseen coat colors and lighting).
3. Configure **3D Atlas Synthetic Data & Cutie-Mask Adaptation**:
   - **3D Atlas Samples:** `Train: 320`, `Val: 64` (or `192 / 32` for a quick 2-minute CPU pilot).
   - **Schedule:** `Epochs: 18`, `Batch: 16`, **Learning Rate:** `0.00250` (use `Device: Apple MPS` or `CUDA GPU` when available).
   - **Distill ANTs SyN on current video's Cutie masks:** Check this box (e.g., `12–40` crops) to harvest real Cutie instance masks from your video, pseudo-label high-Dice crops (`Dice >= 0.72`) with ANTs SyN, and mix them into training for domain adaptation with zero manual labeling!
   - **Also export companion `.onnx` model for lightweight deployment:** Check this box (with a save path set) to export a verified `.onnx` + `.onnx.meta.json` pair alongside the `.pt` checkpoint.
4. Click **Train / Optimize Small Network** and monitor the live pure-Qt chart (`Train Loss`, `Val Loss`, `Val Part Dice`, `Warp Sil Dice`).
5. Click **Use Trained Model** to automatically switch Tab 1 to `Small Network (MousePartMorphNet — fast)` with your new checkpoint loaded!

![3D Mouse Body-Part Studio Tab 3 showing live converging loss and Dice curves for a balanced 229,413-parameter MousePartMorphNet distilled on 12 Cutie crops and exported to FP16 PyTorch and ONNX](../imgs/mouse_body_parts/03_studio_tab3_train_morphnet.png)
*Figure 4: Tab 3 (**Design & Train Small Network**) after 16 CPU epochs on 192 synthetic 3D atlas crops + 12 ANTs SyN-distilled Cutie masks (`229,413` params, `636.0 KB` FP16 `.pt` + companion `.onnx`, best Val Part Dice `0.740`, Warp Silhouette Dice `0.893`).*

### Training & Running via CLI

```bash
# 1. Train & distill a balanced MousePartMorphNet + export companion ONNX model
annolid-run train-mouse-part-net \
  --preset balanced \
  --granularity semantic \
  --camera-view top \
  --train-samples 320 \
  --val-samples 64 \
  --epochs 18 \
  --adapt-video mouse_reg_demo/social_mice_demo.mp4 \
  --adapt-annotations mouse_reg_demo/social_mice_demo \
  --max-adapt-crops 24 \
  -o ~/.annolid/models/mouse_part_morph/mouse_balanced_top.pt \
  --export-onnx ~/.annolid/models/mouse_part_morph/mouse_balanced_top.onnx

# 2. Run fast pure-ONNX inference (zero PyTorch required at runtime!)
annolid-run register-mouse-parts mouse_reg_demo/social_mice_demo.mp4 \
  --method morph_net \
  --camera-view top \
  --granularity semantic \
  --morph-checkpoint ~/.annolid/models/mouse_part_morph/mouse_balanced_top.onnx \
  --export-csv

# 3. Or run Hybrid (MorphNet + diffeomorphic ANTs SyN refinement)
annolid-run register-mouse-parts mouse_reg_demo/social_mice_demo.mp4 \
  --method atlas_hybrid \
  --camera-view top \
  --granularity semantic \
  --morph-checkpoint ~/.annolid/models/mouse_part_morph/mouse_balanced_top.pt \
  --export-csv
```

!!! tip "Zero-Friction Auto-Bootstrapping"
    If you choose `--method morph_net` or `--method atlas_hybrid` **without** passing `--morph-checkpoint` (and without `--no-auto-bootstrap`), Annolid automatically trains and caches a compact default `micro` checkpoint under `~/.annolid/models/mouse_part_morph/` (configurable via `ANNOLID_MORPH_CACHE_DIR`) on first use and reuses it instantaneously on subsequent runs.

---

## Step 4: Python Scripting, Pure ONNX Runtime & Few-Shot Fine-Tuning

### Single-Frame Registration & Diagnostics

```python
import cv2
import numpy as np
from annolid.segmentation import (
    ANTsMouseAtlasRegistrar,
    ANTsRegistrationConfig,
    Mouse3DAtlas,
    Mouse3DPose,
)

# 1. Create or load a frame RGB image and boolean mouse mask
atlas = Mouse3DAtlas()
rendered = atlas.render(
    Mouse3DPose(yaw_deg=35.0, elevation_deg=90.0, spine_bend=0.45, tail_length_ratio=0.9),
    image_size=(160, 160),
    granularity="semantic",
)
frame_rgb = np.full((160, 160, 3), 220, dtype=np.uint8)
frame_rgb[rendered.binary_mask] = (45, 48, 55)

# 2. Register zero-shot with ANTs 3D Mouse Atlas SyN
registrar = ANTsMouseAtlasRegistrar(
    ANTsRegistrationConfig(
        camera_view="top",
        granularity="semantic",
        work_size=96,
        syn_iterations=(18, 12),
    )
)
crop, result = registrar.register_instance(
    frame_rgb,
    rendered.binary_mask,
    instance_label="mouse_1",
)
print(
    f"Dice: {result.metrics.dice_rigid:.3f} -> {result.metrics.dice_final:.3f} | "
    f"min_J={result.metrics.min_jacobian:.3f} | folded={result.metrics.folded_pixel_ratio:.4f}"
)
print("Parts:", result.part_names)
print("Estimated 2D keypoints (crop work coords):", sorted(result.keypoints_work.keys()))
```

### Pure ONNX Runtime Inference (Zero PyTorch Import)

Exported `.onnx` models ship with a sidecar `<model>.onnx.meta.json` and run directly through `MousePartMorphNetPredictor.from_checkpoint(...)` without importing `torch`:

```python
from annolid.segmentation.mouse_part_network import MousePartMorphNetPredictor

predictor = MousePartMorphNetPredictor.from_checkpoint(
    "~/.annolid/models/mouse_part_morph/mouse_balanced_top.onnx",
    device="cpu",
)
assert predictor.backend == "onnxruntime"

crop, result = predictor.predict_instance(
    frame_rgb,
    rendered.binary_mask,
    instance_label="mouse_1",
    velocity_xy=(6.0, 2.0),  # optional locomotion velocity cue for polarity
)
print("ONNX Dice:", result.metrics.dice_final, "Cue:", result.metrics.polarity_cue_used)
```

### Few-Shot Fine-Tuning with Synthetic 3D Atlas Replay

If you have even `5–25` manually corrected mouse body-part masks `(rgb_crop, inst_mask, part_map)` from a specialized rig (e.g., headstage, IR illumination, or unusual camera angle), fine-tune a pretrained `MousePartMorphNet` while mixing synthetic `atlas_replay_samples` to preserve out-of-distribution generalization:

```python
from annolid.segmentation.mouse_part_network import (
    export_morph_net_onnx,
    fine_tune_mouse_part_morph_net,
)

model, report = fine_tune_mouse_part_morph_net(
    labeled_samples,            # list of (rgb_crop, inst_mask, uint8 part_map 0..K)
    val_samples=val_samples,
    base_checkpoint="~/.annolid/models/mouse_part_morph/mouse_balanced_top.pt",
    epochs=20,
    atlas_replay_samples=64,    # prevents catastrophic forgetting on unseen postures
    save_path="~/.annolid/models/mouse_part_morph/mouse_lab_finetuned.pt",
)
export_morph_net_onnx(
    model,
    "~/.annolid/models/mouse_part_morph/mouse_lab_finetuned.onnx",
    verify_parity=True,
)
print(f"Best val Dice: {report.best_val_dice:.4f}")
```

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| **Head and tail swapped 180° on a single frame** | Mouse is huddled into a near-circular blob or tail is cropped/occluded. | In Studio Tab 1, click **Flip 180° & Re-run** (or pass `--polarity flip` on single-frame scripts). For full videos, run batch mode so **bidirectional polarity anchoring** transfers heading from moving/tail-visible frames. |
| **Non-zero `folded` pixels or jagged warp grid** | High deformation iterations with too little fluid smoothing on a noisy mask. | Increase **Fluid Smoothness σ** (`--syn-sigma 3.2`–`4.0`) or slightly reduce fine iterations (`--syn-iters-fine 8`). |
| **Tail region bleeds onto the rump when the tracker excludes tails** | `tail_mode="include"` forced on tailless masks. | Set **Tail Handling** to `Body only (exclude tail)` (`--tail-mode exclude`) or keep `auto`. |
| **Slow batch registration on a long 30 FPS video** | Running `work_size=128` SyN on every frame of a long clip. | Downsample the analysis copy to 5–10 FPS first ([Video Downsample Workflow](video_downsample_workflow.md)), use `--work-size 64`, or distill a `micro` / `balanced` `MousePartMorphNet` and run `--method morph_net` with `.onnx`. |
| **`MorphNet Checkpoint Required` dialog or `PyTorch is required` error** | Running `morph_net` without PyTorch or with auto-bootstrap disabled. | Either use zero-shot `atlas_3d_syn` (zero PyTorch needed), pass an already-exported `.onnx` checkpoint (`onnxruntime` only), or enable **Auto-bootstrap default MorphNet** in an environment with PyTorch installed. |
| **Two closely huddling mice merge into one parent mask** | Upstream whole-animal tracker merged both silhouettes on an occlusion frame. | Run `annolid-run segment-body-parts` with merged-parent splitting enabled (default), or repair the parent mask first — see [Mouse Instance Body-Part Segmentation Tutorial](mouse_body_part_segmentation_tutorial.md#step-2-handling-merged-parent-huddles-and-partial-part-seeds). |
