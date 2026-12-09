# Project Health, Diff, Merge, and Annotation Operations

Annolid includes an integrated suite of **dual-storage safety, diagnostics, comparison, and backup workflows** across the desktop GUI, the `annolid-run` CLI, and Annolid Bot.

Every operation works consistently across both annotation storage formats used by Annolid projects:

- **Per-frame LabelMe `.json` files** (commonly used for manually labeled seed frames and standalone image datasets).
- **Append-only `*_annotations.ndjson` stores** (used for high-speed video tracking output when `persist_json=False`).

By default, destructive or mutating operations support **dry-run previews**, **atomic writes**, **seed preservation**, and **timestamped `.bak` backups**.

---

## 1. Project & Storage Health Doctor

Use the Project Health Doctor before training, sharing a dataset, or archiving a long tracking session.

### What It Checks

- **Storage integrity:** corrupt or malformed LabelMe `.json` files, invalid JSON lines in `*_annotations.ndjson`, stale binary `.idx.json` sidecar indexes, and redundant append-only rows that can be compacted.
- **Image & geometry checks:** missing `imagePath` assets, empty or degenerate shapes, out-of-bounds coordinates, and unclosed/invalid polygons.
- **Training readiness (`--training-ready`):** works across **LabelMe/NDJSON**, **YOLO** (`data.yaml`, detection/segmentation/pose `.txt` labels, class IDs, normalized coordinates), and **COCO** (`annotations.json` / multi-split JSONs, image/category references, bbox validity). Checks class balance against `--min-class-examples` (default `5`) and flags **train/val/test split leakage** (both exact duplicate image filenames and frames from the same source video spanning multiple splits) before launching training.

### Desktop GUI

- Open **Tools → Project & Storage Health Doctor…** to scan the active workspace (or pick a `data.yaml` / COCO JSON via **YAML / COCO…**), create a pre-fix backup via **Snapshot Backup…**, preview fixes with **Dry Run**, toggle **Training Readiness**, and apply safe auto-fixes or NDJSON compaction without blocking the UI. If cross-split leakage or duplicate images are found, click **Fix Split Leakage…** to jump straight into the prefilled **Leakage-Free Split** tab.
- In the **Training Wizard**, click **Pre-Flight Dataset Check** to inspect your training dataset right before starting a training run (with a one-click **Fix Split Leakage…** shortcut if leakage is detected).

### CLI

```bash
# Read-only health check + training-readiness audit
annolid-run doctor ./my_project/ --training-ready

# Preview safe auto-fixes and NDJSON compaction without changing files
annolid-run doctor ./my_project/ --fix --compact --dry-run

# Apply fixes, rebuild stale indexes, compact redundant rows, and save JSON report
annolid-run doctor ./my_project/ --fix --compact --output doctor_report.json
```

Use `--strict` in CI or lab validation scripts to exit non-zero when warnings are present.

---

## 2. Compare Annotation Runs & Ghost Overlay

Compare two annotation or tracking runs (for example, a baseline tracker vs. a fine-tuned model, or two human raters) to quantify agreement and jump directly to the most divergent frames.

### Desktop GUI

1. Open **Tools → Compare Annotation Runs…** and select **Run A** (baseline) and **Run B** (candidate) — each can be a folder of LabelMe `.json` files, a single `.json`, or an `*_annotations.ndjson` store.
2. Inspect per-label **Bounding-Box IoU**, **Mask IoU**, and **Keypoint OKS / distance (px)** metrics alongside the ranked **Top Divergent Frames** table.
3. Click any frame (or use **Prev Divergent** / **Next Divergent**) to jump directly to that frame on the main canvas.
4. Enable the **Ghost Overlay** to render Run B's shapes semi-transparently over your current canvas shapes for side-by-side visual inspection.
5. Click **Adopt Run B on Frame** to copy Run B's shapes into the current frame as a normal **undoable (`Ctrl+Z`)** edit.
6. Export the comparison asynchronously to **CSV**, self-contained offline **HTML**, or **JSON**.

### CLI

```bash
annolid-run annotations diff ./baseline_results/ ./candidate_results/ \
    --iou-threshold 0.5 \
    --keypoint-sigma 10.0 \
    --review-csv divergent_frames.csv \
    --report-html diff_report.html \
    --output diff_report.json
```

---

## 3. Sync, Compact, Merge, and Batch Relabel

### Compact NDJSON Stores

Append-only `*_annotations.ndjson` files accumulate superseded frame versions during repeated editing or tracking runs. Compaction keeps only the latest valid record per frame, sorts by frame number, creates a `.bak` backup, and atomically replaces the store:

```bash
# Preview space and line savings
annolid-run annotations compact ./session_results/ --dry-run

# Compact stores and salvage any truncated/corrupt trailing lines
annolid-run annotations compact ./session_results/ --salvage-corrupt
```

### Materialize / Sync Between NDJSON and LabelMe JSON

Convert losslessly between `*_annotations.ndjson` and per-frame LabelMe `.json` files without clobbering existing manual seed frames (pass `--overwrite` only if you want to replace existing files):

```bash
# Export NDJSON records to per-frame LabelMe .json files
annolid-run annotations materialize ./session_results/ --to-json --output ./exported_json/

# Sync per-frame LabelMe .json files into a canonical *_annotations.ndjson store
annolid-run annotations materialize ./exported_json/ --to-ndjson --output ./session_results/
```

### Merge Two Annotation Runs

Combine two runs with explicit conflict resolution (`prefer-a`, `prefer-b`, or `union`), optional label filtering, and dry-run preview:

```bash
annolid-run annotations merge ./rater_a/ ./rater_b/ \
    --output ./merged_results/ \
    --strategy union \
    --dry-run
```

In the desktop GUI, both **Materialize / Sync** and **Merge Runs** are available under **Tools → Sync & Merge Annotations…**.

### Batch Rename Shape Labels

Atomically rename a label across both standalone LabelMe `.json` files and `*_annotations.ndjson` stores (including compound `<label>:<part>` names and `parent_instance` flags):

```bash
annolid-run annotations relabel ./session_results/ \
    --from mouse_old \
    --to mouse_1 \
    --dry-run
```

In the desktop GUI, use **Tools → Batch Rename Shape Labels…**.

### Leakage-Free Group-Aware Dataset Split

When `annolid-run doctor --training-ready` flags `training_split_leakage` or `training_split_duplicate_images`, use `annotations split` to rebuild a clean, reproducible, class-stratified `train`/`val`/`test` split where all frames from the same source video stay strictly inside a single split:

```bash
# Preview deterministic group assignment and verify zero leakage
annolid-run annotations split ./my_yolo/data.yaml \
    --output ./my_yolo_clean/ \
    --val-ratio 0.2 \
    --seed 42 \
    --dry-run

# Materialize clean dataset, data.yaml, and split_manifest.json
# (add --group-regex for non-standard video/session filename prefixes)
annolid-run annotations split ./my_yolo/data.yaml \
    --output ./my_yolo_clean/ \
    --val-ratio 0.2 \
    --seed 42 \
    --group-regex '^(mouse\d+)_'
```

Supports **YOLO** (`data.yaml` or `images/`+`labels/`), **COCO** (`annotations.json` or multi-split COCO JSONs, preserving keypoints/skeleton), and **LabelMe** dual-storage directories (standalone `.json` + `*_annotations.ndjson`). It rejects overlapping or nested output directories, removes cross-split duplicates automatically, normalizes LabelMe `imagePath` links without cross-group filename collisions, and supports `--link-mode copy|hardlink|symlink`. In the desktop GUI, use the **Leakage-Free Split** tab inside **Tools → Sync & Merge Annotations…**, or click **Fix Split Leakage…** from Project Doctor or the Training Wizard Pre-Flight Check to split and one-click **Re-Audit Clean Split** / **Use Clean Split & Re-Check**.

---

## 4. Checksummed Annotation Snapshots & Verified Restore

Before running bulk relabels, merges, or experimental re-tracking, create a portable, **SHA-256 checksummed `.zip` snapshot** of your project's annotations (`LabelMe .json`, `*_annotations.ndjson`, and `project.annolid.json` manifests). Active write-behind `AnnotationStore` buffers are flushed before hashing so snapshots are always consistent.

### Desktop GUI

Open **Tools → Sync & Merge Annotations…** and select the **Snapshot & Restore (SHA-256)** tab to run non-blocking snapshot previews, create checksummed `.zip` archives, verify and dry-run restore archives, or open the output folder directly from the dialog footer.

### Create a Snapshot (CLI)

```bash
# Preview which annotation files will be captured
annolid-run annotations snapshot ./my_project/ --dry-run

# Write a SHA-256 checksummed snapshot archive atomically
annolid-run annotations snapshot ./my_project/ --output ./backups/session1_snapshot.zip
```

### Verify and Restore a Snapshot

`annotations restore` validates every archive member against path-traversal and symlink escapes, verifies every file's SHA-256 digest against `annolid_snapshot_manifest.json` **before writing anything to disk**, preserves existing files by default, and creates timestamped `.bak` backups when `--overwrite` is requested:

```bash
# Verify SHA-256 checksums and preview what would be restored or skipped
annolid-run annotations restore ./backups/session1_snapshot.zip \
    --output ./my_project/ \
    --dry-run

# Restore missing files only (preserves existing manual seed files)
annolid-run annotations restore ./backups/session1_snapshot.zip \
    --output ./my_project/

# Restore and overwrite existing files (creates .bak backups automatically)
annolid-run annotations restore ./backups/session1_snapshot.zip \
    --output ./my_project/ \
    --overwrite
```

---

## 5. Background Tasks Dock

Long-running diagnostics, diff exports, sync/merge operations, and training or inference jobs run in the **Background Tasks** dock (**View → Background Tasks**) so the canvas stays responsive:

- Track live progress bars, status badges, and completion summaries for each task.
- Cancel cooperative jobs safely without corrupting annotation stores.
- Click **Open Folder** on completed export tasks to jump directly to the generated CSV, HTML, JSON, or merged output directory.

---

## 6. Annolid Bot Slash Commands & Agent Tools

In the Annolid Bot dock, quick slash commands route directly into these services:

| Slash command | Purpose |
| --- | --- |
| `/doctor [path] [--fix] [--compact] [--training-ready] [--dry-run]` | Run Project & Storage Health Doctor |
| `/compact [path] [--dry-run] [--salvage-corrupt]` | Compact `*_annotations.ndjson` stores |
| `/diff <run_a> <run_b> [--iou-threshold 0.5]` | Compare two annotation runs |
| `/materialize <source> [--to-json\|--to-ndjson] [--dry-run]` | Sync between NDJSON and LabelMe JSON |
| `/merge <run_a> <run_b> --output <dest> [--strategy prefer-a\|prefer-b\|union]` | Merge two annotation runs |
| `/snapshot [source] [output=<zip>] [--apply]` / `/snapshot restore <zip> output=<dir> [--apply]` | Preview, create, verify, or restore a SHA-256 checksummed annotation snapshot |
| `/split <source> output=<dir> [val_ratio=0.2] [seed=42] [group_regex=<re>] [--apply]` | Preview or build a leakage-free group-aware train/val[/test] split (YOLO/COCO/LabelMe) |

For autonomous or tool-calling workflows, Annolid Bot also exposes sandboxed typed tools enforcing workspace read/write boundaries (`dry_run=true` by default on mutating tools):

- `project_doctor`
- `compact_annotations`
- `diff_annotation_runs`
- `materialize_annotations`
- `merge_annotations`
- `relabel_annotations`
- `snapshot_annotations`
- `restore_annotations`
- `split_dataset_by_group`

See also [Reference](reference.md) and [Agent CLI with annolid-run](agent_annolid_run.md).
