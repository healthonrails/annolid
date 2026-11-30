# Local OCR with OCRia-nano-1 (Video Frames, Images & PDFs)

Annolid integrates [**`llamaindex/OCRia-nano-1`**](https://huggingface.co/llamaindex/OCRia-nano-1) — an 8.1M-parameter local CPU OCR pipeline from LlamaIndex — directly through **ONNX Runtime** with no PyTorch or cloud API requirement.

## What You Can OCR

- **Video frames & overlays:** Read burned-in camera timestamps, trial counters, cage IDs, arena displays, oscilloscope labels, or subtitles across sampled frames. Restrict OCR to a drawn canvas **ROI** for high speed, deduplicate unchanged consecutive frames into timeline events, jump straight to frames in the GUI, and export `.srt` captions, `.csv`, `.json`, per-frame LabelMe `.json` annotations, or Annolid's append-only `*_annotations.ndjson` `AnnotationStore` (non-destructively merging with existing manual shapes).
- **Images & image folders:** Detect oriented text lines and word bounding boxes on single images (`.png`, `.jpg`, `.tif`/`.tiff` including 12-bit/16-bit & float scientific TIFFs, `.webp`, `.bmp`) or entire folders, and add OCR polygons or rectangles directly onto the Annolid annotation canvas.
- **PDFs (born-digital, scanned & hybrid):** Reuse native text layers on digital pages via PyMuPDF and automatically run OCRia-nano-1 on scanned/image-only pages (`--pdf-mode auto`), force OCR on every page (`--pdf-mode ocr_only`), or merge digital text with OCR on embedded figures (`--pdf-mode hybrid`).
- **Native LayoutNet tables & document blocks (`--layout`):** Optional native ONNX Runtime execution of `tablenet.onnx` (~17.2 MB) detects spanning-cell tables (`rowspan`/`colspan`, header rows, Markdown/HTML output) and classifies lines/blocks into 13 semantic layout classes (`Title`, `Heading`, `Text`, `List`, `Table`, `Caption`, `Footnote`, `Code`, `Formula`, `KeyValue`, `FigureText`, `PageHeader`, `PageFooter`) on both scanned and born-digital pages — with no `liteparse` dependency required.
- **Multilingual scripts:** Automatically routes lines across four specialized int8 CTC recognizers (**Latin**, **CJK**, **RTL** Arabic/Hebrew with BiDi bracket mirroring and embedded LTR phrase handling, and **World** ~17 scripts) with automatic sideways/upside-down orientation handling, multi-column gutter splitting, adaptive small-print re-detection, and optional dense large-page tiling.

## Prerequisites & Model Weights

Install Annolid's lightweight ONNX extra (plus `pdf` for PDF OCR):

```bash
pip install "annolid[onnx,pdf]"
```

Download and SHA-256 verify the pinned `v1.0.0` ONNX weights (~13.3 MB multilingual, ~1.45 MB with `--latin-only`, plus optional ~17.2 MB `tablenet.onnx` with `--with-layout`):

```bash
# Full multilingual pack (Latin + CJK + RTL + World, ~13.3 MB)
annolid-run ocr download

# Multilingual + native ONNX LayoutNet (`tablenet.onnx`, +17.2 MB)
annolid-run ocr download --with-layout

# Compact Latin-only pack (~1.45 MB)
annolid-run ocr download --latin-only

# Check model & runtime status
annolid-run ocr status --with-layout --verify
```

Weights are stored under `~/.annolid/models/ocria_nano_1` (overridable via `ANNOLID_OCRIA_MODEL_DIR` or `--model-dir`). If you already pulled models with `lit models pull ocria-nano` (LiteParse), Annolid automatically detects and reuses `~/.cache/liteparse/models/ocria-nano`.

## GUI Workflow: AI Dropdown (`Pred`) & OCR Studio

### 1-Click Video & Image OCR from the AI Dropdown (Cutie-Style Workflow)

1. Open a video (or standalone image) in Annolid.
2. Select **`OCRia-nano-1 (ONNX OCR)`** from the main toolbar **AI Model** dropdown.
3. *(Optional)* To restrict video OCR to a burned-in timestamp or counter area, draw a rectangle/polygon labeled **`ocr_roi`** on the canvas (or type `x1,y1,x2,y2` into the text prompt box), and set the toolbar **Step Size** spinbox (e.g. `1` for every frame or `30` for every 30th frame).
4. Click the green **`Pred`** button — no seed label frame is required.
   - Progress updates live on the seekbar just like Cutie tracking, and clicking **`Stop`** cancels cooperatively while keeping completed frames.
   - Per-frame OCR polygons are saved non-destructively into `<video_stem>/<video_stem>_annotations.ndjson` (preserving any existing manual or Cutie tracking shapes) alongside `<video_stem>_ocr.csv`, `<video_stem>_ocr.srt`, `<video_stem>_ocr.json`, and `<video_stem>_ocr.md`.
   - When OCR finishes, the active frame reloads immediately and scrubbing or playing the video automatically loads and renders each frame's OCR boxes and text badges (and reopens them automatically next time you open the video).

### Full Workspace: OCR Studio

Open **AI & Models → OCR Studio (OCRia-nano-1)…** in Annolid for PDFs, image folders, LayoutNet tables, and model management:

1. **Frame / Image tab:** Click **OCR Active Canvas** to run OCR on the currently displayed image or video frame, optionally click **From Selection** to crop to the selected canvas rectangle/polygon, toggle **LayoutNet (tables)** for structured table & semantic block parsing, inspect per-line confidence/layout classes/bboxes, and click **Add OCR Boxes to Canvas** to create editable LabelMe shapes (guarded against stale frame switches).
2. **Video Frames tab:** Sample frames (`Start`, `End`, `Every N frames`), optionally limit OCR to a timestamp/label ROI, double-click any row to jump Annolid's video player to that frame, and export `.srt`, `.csv`, `.json`, `.md`, per-frame LabelMe JSONs, or an Annolid `*_annotations.ndjson` store.
3. **PDF & Batch tab:** OCR the currently open PDF or browse any PDF / image folder with `Auto`, `OCR Only`, or `Hybrid` mode (with optional **LayoutNet (tables)**) and export Markdown, Text, JSON, CSV, or LabelMe JSONs.
4. **Models & Settings tab:** Inspect individual ONNX artifacts (including `tablenet.onnx`), download/verify weights, switch between multilingual and Latin-only packs, or copy the equivalent `annolid-run ocr` command.

## CLI Reference (`annolid-run ocr`)

```bash
# Auto-detect input kind (image, video, PDF, or image folder)
annolid-run ocr run scan.pdf --layout --output scan.md
annolid-run ocr run frame.png --output frame.json --format labelme --shape-type polygon

# Read burned-in video timestamps from a top-left ROI every 30 frames -> SRT + NDJSON AnnotationStore
annolid-run ocr video session.mp4 --step 30 --roi 0,0,420,60 --output timestamps.srt
annolid-run ocr video session.mp4 --frames 0,150,300 --output session_annotations.ndjson --format ndjson

# Force OCRia-nano-1 + LayoutNet on a scanned PDF at 250 DPI
annolid-run ocr pdf lab_notebook_scan.pdf --pdf-mode ocr_only --layout --dpi 250 --output notebook.md
```

## Python API

```python
from annolid.domain.ocr import OCROptions
from annolid.services.ocr_service import ocr_image, ocr_pdf, ocr_video, export_ocr_result

# Single image or NumPy RGB frame (with optional native LayoutNet tables/blocks)
page = ocr_image("frame.png", options=OCROptions(enable_layout=True))
print(page.markdown)
print(len(page.tables), "table(s) detected")

# Video timestamps inside an ROI -> SRT + Annolid NDJSON AnnotationStore
vid_res = ocr_video("trial.mp4", step=30, roi=(0, 0, 420, 60), deduplicate=True)
export_ocr_result(vid_res, "trial_ocr.srt", fmt="srt")
export_ocr_result(vid_res, "trial_annotations.ndjson", fmt="ndjson", replace_existing_ocr=True)

# Scanned or born-digital PDF with LayoutNet tables
pdf_res = ocr_pdf("scanned_paper.pdf", mode="auto", dpi=200, options=OCROptions(enable_layout=True))
export_ocr_result(pdf_res, "scanned_paper.md", fmt="markdown")
```

## Annolid Bot Agent Tools

Annolid Bot exposes two workspace-sandboxed OCR tools:

- `ocr_status`: Check whether OCRia-nano-1 weights and local runtimes are installed.
- `run_ocr`: Run OCRia-nano-1 on any allowed workspace image, video, PDF, or image folder with optional ROI cropping and file export.
- `extract_pdf_text(..., ocr_fallback=True)`: Automatically falls back to OCRia-nano-1 on scanned PDF pages with no digital text layer.

## Attribution & License

- Model weights: [`llamaindex/OCRia-nano-1`](https://huggingface.co/llamaindex/OCRia-nano-1) by LlamaIndex (OCRia-nano-1 Model License, OpenRAIL-M).
- ONNX pipeline specification: aligned with LlamaIndex's Apache-2.0 [`run-llama/liteparse`](https://github.com/run-llama/liteparse) reference implementation.
