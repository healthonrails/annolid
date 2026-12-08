# DeepLabCut, SLEAP & External Pose Interoperability

Annolid provides bidirectional import and export for pose and keypoint tracking ecosystems used in behavioral neuroscience. For the complete end-to-end pose estimation workflow (k-means frame sampling, evaluation metrics, active-learning outliers, filtering/interpolation, pose kinematics, and labeled skeleton video export), see [Pose Estimation Workflow](pose_estimation_workflow.md). To anchor multi-animal DeepLabCut, SLEAP, or COCO pose predictions to Cutie tracked instance masks and minimize ID-swap proofreading, see [Cutie Mask-Guided Pose ID Audit](cutie_pose_id_audit.md) and its [Step-by-Step Tutorial](tutorials/cutie_pose_id_audit_tutorial.md).

| Ecosystem / Format | Import to Annolid | Export from Annolid | Notes |
| --- | --- | --- | --- |
| **DeepLabCut** analysis (`.csv`, `.h5`) | Single- & multi-animal (3- and 4-row headers), likelihood filtering, `config.yaml` skeleton | 3-row (single-animal) & 4-row (multi-animal) CSV (`--format deeplabcut-csv`) & HDF5 (`--format deeplabcut-h5`) | Auto-discovers `*DLC_*.csv` / `*DLC_*.h5`; reads and writes fixed-format `.h5` via `h5py` (no PyTables required). |
| **DeepLabCut** training (`labeled-data/CollectedData_*.{csv,h5}`) | Single- & multi-animal CSV/H5, cross-platform paths, `config.yaml` edges, LabelMe-safe flags | Full project (`labeled-data/<video>/CollectedData_<scorer>.{csv,h5}`, images, `config.yaml`) | Round-trips cleanly with `pose_schema.json` and `read_pose_dataset()`. |
| **Lightning Pose** (`.csv`, training projects) | Uses DLC 3- and 4-row CSV format | Same as DeepLabCut CSV / training project | Use `--format lightning-pose` or `--format auto`. |
| **SLEAP** projects (`.slp`, `.pkg.slp`) | Multi-video, `/tracks_json` track names, point/instance scores, skeleton edges & symmetry, occluded keypoints | `.slp` or self-contained `.pkg.slp` (`--embed-images`) | Prefers user labels over overlapping predictions on the same frame by default. |
| **SLEAP** Analysis HDF5 (`.analysis.h5`) | `/tracks`, `/node_names`, `/track_names`, `/edge_names`, `/point_scores`, `/instance_scores` | Standard SLEAP analysis HDF5 (`tracks`, `point_scores`, `instance_scores`, `track_occupancy`, `edge_names`, `edge_inds`) | Requires `h5py` (`pip install 'annolid[sleap]'`). |
| **SimBA / B-SOiD / VAME / Keypoint-MoSeq / `movement`** | Standard DLC CSV or SLEAP `.analysis.h5` | `--format deeplabcut-csv`, `--format simba`, `--format b-soid`, `--format vame`, `--format keypoint-moseq`, `--format movement`, or `--format sleap-h5` | Works directly from Annolid segmentation/detection LabelMe folders (polygons, masks, bboxes), `AnnotationStore` NDJSON, `*_tracking.csv` / `*_tracked.csv`, or pose keypoints. Use `--single-animal` for 3-row flattened CSVs and `--fill-missing-frames` for video-aligned `0..N-1` rows. |
| **Annolid Tracking CSV (`*_tracking.csv`)** | `*_tracking.csv` & `*_tracked.csv` (auto-discovers `pose_schema.json`, splits `<animal>:<part>` & multi-animal prefixes, filters mixed parent polygons cleanly) | `--format tracking-csv` / `--format annolid-tracking-csv` | Bidirectional bridge: export DeepLabCut / SLEAP / COCO pose predictions into Annolid `*_tracking.csv` for Annolid zone, kinematics, and Track QC post-processing. |
| **COCO Keypoints** (`.json`) | Keypoints + skeleton edges (with bbox-center fallback) and optional `pose_schema.json` export | COCO keypoints export with canonical `PoseSchema` order, 1-indexed `skeleton` edges, and `coco2deeplabcut` real DLC CSV export | Preserves visibility (`1=occluded`, `2=visible`) in both directions. |
| **`movement` / NWB (`ndx-pose`)** | Standard DLC/SLEAP/LabelMe sources | `annolid-run export-movement` (`.nc` via `xarray` or lean `.npz` + `.json`) & `annolid-run export-nwb` (`.nwb` via optional `pynwb` + `ndx-pose`) | Preserves physical calibration (`cm`), hardware `--timestamps-csv`, skeleton edges, and optional behavior `TimeIntervals`. |

---

## Exporting Annolid Segmentation & Tracking Models to Pose Formats

Annolid segmentation, detection, and VOS models (Mask R-CNN, YOLO, Cutie, SAM2/SAM3, body-part segmentation) output polygons, masks, bounding boxes, `*_annotations.ndjson`, and `*_tracking.csv` / `*_tracked.csv`. You can export these outputs directly into pose-model formats (DeepLabCut `.csv`/`.h5`, SLEAP `.analysis.h5`/`.slp`, SimBA, B-SOiD, VAME, Keypoint-MoSeq, `movement`, COCO Keypoints) using `--shape-mode`:

- **`auto` (default)**: Uses `point` keypoints when present; if a folder contains only polygon/mask/rectangle/circle outputs (no point shapes), automatically extracts their centroids. On mixed `*_tracking.csv` files containing both parent animal bounding polygons and point keypoints, keeps the keypoints cleanly without creating duplicate tracks.
- **`points`**: Strictly `point` keypoint shapes only.
- **`centroids`**: Extracts `(cx, cy)` centroids from non-zone polygon, mask, rectangle, and circle shapes.
- **`all`**: Combines `point` keypoints and non-point shape centroids (attaching parent animal polygons as `centroid` on the same animal track).
- **`body-parts`**: Converts Annolid body-part segmentation polygons/masks (`head`, `snout`, `ear`, `torso`, `tail` or insect `head`, `thorax`, `abdomen`) — from either a LabelMe/AnnotationStore folder or a `*_tracking.csv` containing COCO RLE masks in the `segmentation` column — into canonical 7-keypoint CalMS21/MARS mouse or 5-keypoint insect skeletons.

For downstream behavioral pipelines that index frames strictly by row position (`SimBA`, `B-SOiD`, `VAME`, `Keypoint-MoSeq`, `movement`), pass:

- `--fill-missing-frames` (optionally with `--video trial.mp4` or `--total-frames N`) to pad undetected frames (`0..N-1`) with `NaN` rows. When `--video` and `--total-frames` are omitted, Annolid automatically discovers a sibling video (e.g., `trial.mp4` beside `trial/` or `trial_tracking.csv`) so trailing undetected frames are padded to the exact video length.
- `--single-animal` to flatten multi-animal exports into a 3-row header (`scorer / bodyparts / coords`, e.g., `mouse_1_nose`, `mouse_2_nose`) without dropping animals.

---

## GUI Workflows

### DeepLabCut / Lightning Pose / SimBA

Open **Tools → DeepLabCut / Lightning Pose Import & Export…**:

1. **Import DLC / Lightning Pose analysis (CSV / H5 → LabelMe)**:
   - Pick a `.csv` or `.h5` file directly, or pick a video to auto-discover matching `*DLC_*.csv` / `*DLC_*.h5`.
   - Single-animal (3 header rows) and multi-animal (4 header rows: `scorer`, `individuals`, `bodyparts`, `coords`) layouts are auto-detected.
   - Optionally filter low-confidence predictions via **Min likelihood** and extract matching PNG frames.
2. **Import DLC / Lightning Pose training data**:
   - Select a `labeled-data` folder containing `CollectedData_*.csv` or `CollectedData_*.h5`.
   - If a sibling `config.yaml` exists, Annolid reads its `skeleton` edges and body-part ordering into `pose_schema.json`.
3. **Export Annolid LabelMe / Tracking → DeepLabCut / Lightning Pose / SimBA / B-SOiD**:
   - Select a LabelMe annotation directory (including `*_annotations.ndjson` `AnnotationStore` files with either keypoints or segmentation polygons/masks) or an Annolid `*_tracking.csv` / `*_tracked.csv`.
   - Choose **Analysis CSV** (for DeepLabCut, Lightning Pose, SimBA, B-SOiD, VAME, Keypoint-MoSeq, or `movement`), **Analysis HDF5 (`.h5`)**, or **Training Project** (`labeled-data/` + `config.yaml`).
   - Optionally select **Shape extraction** (`Auto`, `Keypoints only`, `Centroids`, `All`, or `Body-part masks → 7-kp`), **Header layout** (`Auto`, 3-row flattened single-animal, or 4-row multi-animal), and **Pad missing frames (`0..N-1`)**.
   - You can also export pose-model outputs in one click directly from **Convert → Export Tracking CSV(s)** via the optional **Also export pose-model compatible output** checkbox.

### SLEAP (`.slp`, `.pkg.slp`, `.analysis.h5`)

Open **Tools → SLEAP (.slp / .h5) Import & Export…**:

1. **Import SLEAP → LabelMe**:
   - Select a `.slp`, `.pkg.slp`, or `.analysis.h5` file.
   - Optionally supply an external video (for non-packaged `.slp` or `.analysis.h5`) or an existing `pose_schema.json` for keypoint name mapping.
   - Choose whether to prefer user-labeled instances over overlapping predictions and whether to preserve occluded keypoints (`visible=False` with finite coordinates → COCO/Annolid `kp_visibility=1`).
2. **Export Annolid → SLEAP**:
   - Select a LabelMe folder or `*_tracking.csv`.
   - Export to **SLEAP Analysis HDF5 (`.analysis.h5`)**, **SLEAP Project (`.slp`)**, or **Self-Contained Package (`.pkg.slp`)** with embedded frames.

### Direct Overlay Playback & Skeleton Visualization in the GUI

- **Auto-discovery**: Opening a video, an annotation directory, a labeled image, or a DeepLabCut/Lightning Pose overlay automatically loads a sibling `pose_schema.json` / `.yaml` / `.yml` (or `project.annolid.json` `pose_schema_path`, or a sibling DLC `config.yaml` skeleton) onto the canvas and Keypoint Sequencer.
- **Skeleton editing & presets**: Both the **Keypoint Sequencer** dock and the **New Project Wizard** provide built-in species presets (Mouse 5/9/11 keypoints, Fly, Fish, Human COCO 17), anatomical edge auto-inference, combo-based and click-to-toggle skeleton edge editing, and an anatomical left/right-aligned skeleton preview.
- **Canvas rendering**: When **Show pose skeleton (edges)** is enabled, bones are rendered with per-instance high-contrast colors in multi-animal scenes, dashed lines for occluded (`kp_visibility=1`) keypoints, skipped bones for missing (`kp_visibility=0`) keypoints, and emphasized strokes for selected or hovered keypoints.
- **DeepLabCut / Lightning Pose playback**: When opening a video alongside a DeepLabCut or Lightning Pose analysis `.csv` or `.h5` (single- or multi-animal), Annolid parses 3- and 4-level headers automatically and overlays labeled points and skeleton bones with multi-animal `group_id`, `instance_label`, and `score` metadata.
- **COCO Keypoints round-trip**: **Export LabelMe → COCO** in keypoints mode accepts (or auto-discovers) a `pose_schema.json` to emit canonical keypoint ordering, 1-indexed COCO `skeleton` pairs, and `kp_visibility`; **Convert COCO → LabelMe** can write `pose_schema.json` alongside converted images so skeletons render immediately on open.

---

## CLI Workflows (`annolid-run`)

### Import External Pose Data (`import-pose`)

```bash
# Auto-detect DeepLabCut / Lightning Pose CSV or H5 (single- or multi-animal)
annolid-run import-pose trialDLC_dlcrnet_filtered.csv \
  --video trial.mp4 \
  --min-likelihood 0.5 \
  -o ./trial_labelme

# Import a SLEAP project (.slp / .pkg.slp) or SLEAP Analysis HDF5 (.analysis.h5)
annolid-run import-pose predictions.analysis.h5 \
  --video trial.mp4 \
  -o ./sleap_labelme

# Import a SLEAP .pkg.slp and generate an Annolid dataset index JSONL
annolid-run import-pose labels.pkg.slp \
  -o ./sleap_labelme \
  --write-index

# Import a DeepLabCut / Lightning Pose training project (legacy command also supported)
annolid-run import-deeplabcut-training-data \
  --source-dir /path/to/dlc_project \
  --labeled-data labeled-data \
  --write-pose-schema \
  --pose-schema-preset auto
```

### Export Annolid Annotations or Tracking (`export-pose`)

```bash
# Export LabelMe folder (or AnnotationStore) to DeepLabCut / Lightning Pose / SimBA CSV
annolid-run export-pose ./trial_labelme \
  --format deeplabcut-csv \
  --scorer my_lab \
  -o ./trial_dlc.csv

# Export LabelMe folder to a complete DeepLabCut / Lightning Pose training project
annolid-run export-pose ./trial_labelme \
  --format deeplabcut-project \
  --scorer my_lab \
  --video-name trial \
  -o ./dlc_project

# Export Annolid tracking CSV or LabelMe folder to SLEAP Analysis HDF5
annolid-run export-pose ./trial_tracking.csv \
  --format sleap-h5 \
  --video ./trial.mp4 \
  -o ./trial.analysis.h5

# Export Annolid segmentation / mask / polygon outputs (centroids) to video-aligned 3-row SimBA / B-SOiD CSV
annolid-run export-pose ./trial_segmentation_results \
  --format b-soid \
  --shape-mode centroids \
  --single-animal \
  --fill-missing-frames \
  --video ./trial.mp4 \
  -o ./trial_bsoid.csv

# Export Annolid body-part segmentation masks directly to a 7-keypoint SLEAP Analysis HDF5
annolid-run export-pose ./trial_body_parts \
  --format sleap-h5 \
  --shape-mode body-parts \
  --video ./trial.mp4 \
  -o ./trial_7kp.analysis.h5

# Export external DeepLabCut / SLEAP predictions to Annolid *_tracking.csv for Annolid post-processing
annolid-run export-pose ./trialDLC_dlcrnet_filtered.csv \
  --format tracking-csv \
  -o ./trial_tracking.csv

# Export LabelMe folder to a self-contained SLEAP .pkg.slp
annolid-run export-pose ./trial_labelme \
  --format sleap-slp \
  --embed-images \
  -o ./trial.pkg.slp
```

### COCO Keypoints to DeepLabCut CSV

```bash
python -m annolid.annotation.coco2deeplabcut annotations.json output_dlc.csv --scorer my_lab
```

---

## Dependencies & Format Notes

- **CSV formats** (DeepLabCut / Lightning Pose / SimBA / Annolid tracking CSV) work with Annolid's core dependencies (`pandas`, `PyYAML`, `Pillow`).
- **HDF5 & ZIP formats** (SLEAP HDF5 `.slp` / `.pkg.slp` / `.analysis.h5`, ZIP-based `.slp` archives, and DeepLabCut `fixed` & `table` format `.h5`) require `h5py` for HDF5 containers:
  ```bash
  pip install "annolid[sleap]"
  ```
- **External HDF5 compression filters**: Standard uncompressed, `gzip`, and `lzf` DeepLabCut `.h5` files (both `fixed` and PyTables `table` formats) are read directly via `h5py` without requiring `tables`; files compressed with optional third-party filters such as `blosc` require `hdf5plugin` or `tables` (or use the sibling `.csv`).
- **LabelMe flag safety**: Imported point shapes store boolean-only values in `shape["flags"]` (`kp_visible`, `predicted`) and keep string/numeric metadata (`instance_label`, `display_label`, `kp_visibility`, `score`) as top-level shape fields so LabelMe and Annolid GUI flag widgets never fail.

## NWB (`ndx-pose`) Round-Trip Import & Multi-Camera 3D Triangulation

- **NWB Import**: `annolid.annotation.pose_interop.nwb_movement.import_pose_and_intervals_from_nwb` reads existing `.nwb` files containing `ndx-pose` `PoseEstimation` and `TimeIntervals` back into Annolid's canonical `PoseDataset` and interval records (requiring optional `pynwb` and `ndx-pose`).
- **Anipose Multi-Camera Calibration, Epipolar Lines & Robust 3D Pose Triangulation** (`annolid.postprocessing.multicam_3d`):
  - Reads and writes Anipose-compatible `calibration.toml` files (`load_anipose_calibration_toml`, `save_anipose_calibration_toml`).
  - Projects epipolar lines across synchronized camera views (`compute_fundamental_matrix`, `project_epipolar_line`, `epipolar_distance_px`) to guide multi-view annotation and verify cross-camera identities.
  - Performs RANSAC multi-view 3D triangulation with per-view reprojection outlier rejection, gap-aware smoothing, and calibrated 3D kinematics (3D speed, vertical rearing height *z*, and 3D head pitch/yaw):
    ```bash
    annolid-run triangulate-3d calibration.toml multiview_2d.json --fps 30 --reproj-threshold-px 8.0 --output-dir pose3d_out
    ```
