# Canvas Image Creation & Video Frame Editing with ByteDance/DreamLite2 (Step-by-Step Tutorial)

This step-by-step tutorial walks you through **generating new images onto a blank canvas** and **non-destructive video frame and image editing directly inside Annolid's main canvas** using **[ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2)** (a unified `0.39B` Hybrid DiT model with a `Qwen3.5-0.8B` text encoder and compact `TAEF2` VAE).

Opening the redesigned **Image Editing (DreamLite2)** studio dock automatically hides unrelated workspace panels for a distraction-free canvas (restoring them when you close the dock, while keeping the **Timeline** visible during video sessions). On an empty canvas, it lands directly in **Create** mode so you can synthesize a new image immediately without opening a file first. Over an open video or image, everything runs non-destructively without disturbing your annotations or overwriting your original recording: paint freehand masks directly on the frame, import selected polygon/box shapes into the edit mask, run fast 4-step **DreamLite2 Mobile** (via zero-PyTorch auto-cached **INT8 ONNX Runtime**) or 20-step dual-CFG **DreamLite2 Base** edits, drag an interactive **Before / After Split** wipe over your preserved annotations, undo/redo/revert individual frames, batch-edit frame ranges, and export a new **audio-preserving MP4/AVI video**.

<div class="ann-metrics-strip">
  <div class="ann-stat">
    <strong>Zero-PyTorch INT8 ONNX</strong>
    <span>Auto-downloads &amp; SHA-256 caches `dreamlite2-mobile-onnx-int8` (~1.39 GB)</span>
  </div>
  <div class="ann-stat">
    <strong>Empty-Canvas Create</strong>
    <span>Generate directly onto a blank canvas with auto-hidden unrelated docks</span>
  </div>
  <div class="ann-stat">
    <strong>Canvas Mask &amp; Wipe</strong>
    <span>Freehand brush/eraser, shape import &amp; live Before/After split</span>
  </div>
  <div class="ann-stat">
    <strong>Audio-Preserving Export</strong>
    <span>Non-destructive sidecar edits &amp; FFmpeg audio-remuxed MP4/AVI export</span>
  </div>
</div>

```mermaid
flowchart LR
    A["Empty Canvas<br/>or Open Video / Image"] --> B["Open Image Editing<br/>(Auto-Hides Unrelated Docks)"]
    B --> C["Create on Blank Canvas<br/>or Paint Mask / Select Shapes"]
    C --> D["Run DreamLite2<br/>(Auto-Cached ONNX INT8 / PyTorch)"]
    D --> E["Auto-Load to Canvas or<br/>Apply to Frame (Keeps Shapes)"]
    E --> F["Before / After Split,<br/>Batch Range &amp; Export Video"]
```

---

## Prerequisites & Installation

### 1. Fast Zero-PyTorch ONNX Runtime (Recommended for DreamLite2 Mobile)

For the fastest, lightest setup—no PyTorch, `diffusers`, `transformers`, or 2.5 GB Hugging Face download required—Annolid publishes the verified **DreamLite2 Mobile INT8 ONNX** bundle on GitHub Releases (`healthonrails/annolid`, tag `dreamlite2-onnx-v1`) and **automatically downloads, SHA-256 verifies, and caches it** into `~/.annolid/models/dreamlite2-mobile-onnx-int8` (or `$ANNOLID_MODELS_DIR`) on first use.

Install the lightweight `image_editing_onnx` runtime capability (`onnxruntime` + `tokenizers`, ~95 MB):

```bash
annolid-run runtime install image_editing_onnx
```

Or install the packages directly into your environment:

```bash
uv pip install -e ".[gui,onnx]" tokenizers
```

### 2. Optional PyTorch Runtime (for DreamLite2 Base or Custom ONNX Conversion)

Install the `image_editing` extra if you want **DreamLite2 Base** (20-step dual-CFG + negative prompts), CUDA/MPS PyTorch execution, or local ONNX re-export:

```bash
uv pip install -e ".[gui,image_editing]"
```

Or with the one-line installer (see [Installation](../installation.md) and [One-Line Installer](../one_line_install_choices.md)):

```bash
curl -fsSL https://raw.githubusercontent.com/healthonrails/annolid/main/install.sh | \
  bash -s -- --extras image_editing
```

### 3. Choose a DreamLite2 Variant & Runtime

| Variant | Default Runtime & Steps | Guidance | Best For |
| --- | --- | --- | --- |
| **DreamLite2 Mobile** (`mobile`, default) | **INT8 ONNX** (auto-cached from GitHub Releases) or PyTorch · `4` steps (4–8 supported) | CFG-free | Instant empty-canvas creation, interactive canvas inpainting, lighting edits, and multi-frame range passes |
| **DreamLite2 Base** (`base`) | PyTorch (`image_editing` extra, downloaded from `ByteDance/DreamLite2`) · `20` steps | Dual-CFG (`T2I CFG`, `Edit Text CFG`, `Edit Image CFG`, `Negative` prompt) | Maximum prompt adherence, nuanced multi-reference composition, and negative-prompt control |

!!! note "Weights License"
    The `ByteDance/DreamLite2` pretrained weights (including the pre-converted ONNX bundle) are distributed under **CC BY-NC 4.0 (non-commercial use only)**. Review the model card on Hugging Face before using generated outputs in commercial workflows.

---

## Quick Start: Generate a New Image on an Empty Canvas (No File Required)

You do **not** need to open an existing image or video before using Image Editing:

1. Launch Annolid (`annolid`) on a fresh empty workspace (or after **File → Close**).
2. Open **AI & Models → Image Editing…**.
3. Annolid automatically:
   - **Hides unrelated workspace docks** (such as Labels, Files, and Annolid Bot) to give the canvas maximum focus—and restores them cleanly when you close the Image Editing dock,
   - Switches the dock header to **`Empty Canvas · Ready to Create`** with the green **`ONNX`** engine pill (or downloads & caches the INT8 ONNX bundle automatically on your first run), and
   - Selects **Create** (`text_to_image`) in the top segmented mode bar.
4. Type a description in **Prompt** (or click one of the mode-aware quick-prompt chips such as **Lab mouse arena**, **Empty arena**, or **Studio photo**) and click **Generate Image** (or press **`⌘/Ctrl + Enter`**).
5. As soon as generation finishes, Annolid **automatically loads, enables, and fits the new image directly onto the empty canvas** so you can immediately:
   - Tweak the prompt in **Create** mode and run again (iterating on a clean, unannotated generated canvas image updates the canvas automatically at the requested resolution without aspect-ratio squashing),
   - Switch to **Inpaint** or **Edit** to refine details right over the generated canvas image, or
   - Start drawing polygons/keypoints and save (**File → Save As…**).

![Annolid workspace in distraction-free Create mode with unrelated docks auto-hidden, redesigned Image Editing dock showing Create active, green ONNX pill, Result Preview, quick-prompt chips, and generated arena image auto-loaded on canvas](../imgs/image_editing/00_empty_canvas_create_mode.png)
*Figure 1: Distraction-free **Create** workflow on an initially empty canvas. Unrelated workspace docks auto-hide while the studio dock is open and restore automatically on close. The generated image loads and activates directly on the canvas—ready for further editing, inpainting, or annotation.*

---

## Step 1: Open a Video Frame & Launch the Studio Dock

1. Open a video (**File → Open Video…**) or standalone image (**File → Open…**) and navigate to the frame you want to clean up or augment—your existing polygon, rectangle, or keypoint annotations stay live on the canvas.
2. Open **Image Editing (DreamLite2)** via either entry point:
   - **Menu bar:** **AI & Models → Image Editing…**
   - **Canvas right-click menu:** Right-click anywhere on the canvas and choose:
     - **Edit Frame in Canvas (DreamLite2)…** (opens in **Edit** mode),
     - **Inpaint Selected Region (DreamLite2)…** (shown automatically when a shape is selected or a mask is painted), or
     - **Paint Edit Mask on Frame** (opens in **Inpaint** mode and activates the mask brush immediately).
3. Unrelated side docks auto-hide to maximize canvas space while **Timeline** stays visible during video sessions so you can scrub between frames freely. Closing the Image Editing dock restores your previous workspace layout automatically.

### Studio Dock Layout (Progressive Disclosure)

- **Compact Header Bar:** Shows the active canvas status (`Empty Canvas · Ready to Create`, `Canvas Image · Original/Edited`, or `Video Frame #12 / 119 · Original/Edited`), a clickable **`ONNX` / `PyTorch`** engine pill (click to open **Model & Engine**), plus quick **`Edited`**, **`Split`**, **Undo (`↶`)**, **Redo (`↷`)**, and **`Revert`** controls.
- **Segmented Mode Bar:** Switch cleanly between **Inpaint**, **Edit**, **Compose**, and **Create**. Only controls relevant to the active mode are shown.
- **Prompt Card + Quick Chips:** Enter natural-language instructions, click mode-aware quick chips for common lab edits, or press **`⌘/Ctrl + Enter`** to run without leaving the keyboard.
- **Collapsible Drawers:** **Generation Settings** (variant, resolution presets, steps, CFG, seed, batch count), **Video Batch & Export**, and **Model & Engine** start collapsed with live summary pills (`Mobile · 4 steps · Auto`, `0 edited`, `ONNX · dreamlite2-mobile-onnx-int8`) so core tools and the primary action button stay above the fold.

![Annolid workspace showing a labeled mouse arena video frame with mouse_black and mouse_white polygons and the redesigned Image Editing studio dock with green ONNX pill, segmented mode bar, Edit Mask slider card, quick-prompt chips, and collapsed drawers](../imgs/image_editing/01_workspace_and_dock.png)
*Figure 2: Main Annolid workspace on `Video Frame #12 / 119 · Original`. Existing annotations (`mouse_black`, `mouse_white`) stay live on the canvas while the redesigned **Image Editing (DreamLite2)** studio dock keeps the green `ONNX` pill, segmented mode bar, mask tools, prompt chips, collapsed summary drawers, and primary CTA all visible above the fold.*

![Canvas right-click context menu highlighting Inpaint Selected Region (DreamLite2) and Paint Edit Mask on Frame actions](../imgs/image_editing/02_canvas_context_menu.png)
*Figure 3: Right-clicking the canvas gives one-click access to DreamLite2 inpainting, direct mask brush painting, mask clearing, and (once edited) reverting the active frame back to its original pixels.*

---

## Step 2: Paint an Edit Mask on the Frame (or Import Selected Shapes)

To localize an edit—such as removing a floor cable, glare reflection, tether tape, or background clutter while leaving the animals and rest of the arena pixel-identical—define an edit mask directly on the canvas:

1. Select **Inpaint** in the segmented mode bar and click **Brush** in the **Edit Mask** card (or right-click canvas → **Paint Edit Mask on Frame**).
2. Drag directly over the region you want DreamLite2 to replace:
   - Painted pixels display as a **semi-transparent crimson overlay with a crisp amber contour edge** so the mask remains legible on both bright and dark video frames.
   - A **live circular cursor ring** tracks your exact brush radius in image pixels (solid red for **Brush**, dashed cyan for **Eraser**).
3. Refine your mask with mouse, slider, and keyboard controls:
   - Drag the **Size** slider, edit the spinbox, or press **`[`** (smaller) and **`]`** (larger) while painting.
   - Click **Eraser** to trim over-painted edges.
   - Click **Undo Stroke** to step back through up to 20 brush/eraser/import/invert operations.
   - Click **From Shapes** to rasterize any selected polygon, box, circle, or mask annotation directly into the paintable mask buffer so you can further brush or erase around it.
   - Click **Invert** to edit everything *outside* the masked region (for example, select the animal polygons → **From Shapes** → **Invert** to augment only the arena background).
   - Click **Clear** to wipe the painted mask.
4. Press **`Esc`** (or click **Brush** again, or switch to any annotation tool like **Create Polygons** / **Edit Polygons**) to exit mask-painting mode cleanly.

!!! tip "Automatic Union of Painted Mask & Selected Shapes"
    In **Inpaint** mode, DreamLite2 automatically uses:
    - your **painted canvas mask**,
    - your **selected annotation shapes**, or
    - the **pixel-wise union of both** when both are present.

![Live canvas edit-mask painting over a dark floor cable and blue tape showing crimson overlay with amber border, circular red brush cursor preview, and synced Studio Dock Brush and 32 px slider controls](../imgs/image_editing/03_paint_mask_and_brush.png)
*Figure 4: Painting directly over the floor cable and tape artifact with **Brush** (`32 px`). The red/amber overlay and circular brush cursor render live in image coordinates, while the **Edit Mask** card updates coverage (`Painted (7.0% of frame)`) and synchronizes the slider and spinbox.*

---

## Step 3: Configure DreamLite2 & Run the Edit

Choose the workflow tab in the segmented mode bar:

| Mode Tab | Internal Mode | What It Does | Inputs Used |
| --- | --- | --- | --- |
| **Inpaint** | `inpaint` | Replaces only the masked region and seamlessly blends edges | Active frame + painted mask and/or selected shapes + prompt |
| **Edit** | `image_to_image` | Instruction-guided full-frame edit (lighting, contrast, style, arena texture) | Active frame + prompt |
| **Compose** | `ref_image_edit` | Multi-image composition combining up to 3 reference images (shown in a live thumbnail strip) with the current frame | Active frame + 1–3 reference images (`+ Add…`) + prompt |
| **Create** | `text_to_image` | Generates a new synthetic image from text alone—works directly on an empty canvas | Prompt + resolution preset |

### Recommended Settings for Clean Frame Inpainting

1. **Prompt:** Describe what should appear in the edited area (or click a quick chip to seed it)—for example:

   ```text
   remove dark floor cable and blue tape, restore clean light bedding
   ```

2. **Mask controls (Edit Mask card):**
   - **Expand (`2–8 px`):** Dilates the painted mask slightly so dark edges or shadows around cables/tethers are cleanly covered.
   - **Feather (`2–6 px`):** Softly blends the boundary transition.
   - **Preserve pixels outside mask** (checked by default): Composites the generated pixels strictly inside the feathered mask so unmasked regions—including your tracked animals—stay 100% untouched.
3. **Optional tuning (expand *Generation Settings*):**
   - Keep **DreamLite2 Mobile (4-step, Fast, CFG-free)** and **Auto (Match Frame / 1024×1024)** resolution for interactive edits (click **Match Frame** if you want explicit custom pixel dimensions, or click **Random** to pick a reproducible random seed).
   - Switch to **DreamLite2 Base** (PyTorch runtime) when you need negative prompts and dual-CFG tuning.
4. **Auto-apply vs. Preview first:**
   - Leave **Auto-apply edit to frame (keeps shapes)** unchecked to inspect **Result Preview** first (especially useful when generating `# Images > 1` variations and stepping through them with **`◀` / `▶`**).
   - Check it if you want every completed run to apply straight to the active frame automatically. (In **Create** mode on an empty or clean generated canvas, new images auto-load onto the canvas automatically.)
5. Click **Inpaint Masked Area** (or press **`⌘/Ctrl + Enter`**). Inference runs in a background thread so the GUI stays responsive, and **Cancel** aborts cleanly at any step—including during a first-time ONNX bundle download.

![Redesigned Studio Dock showing Result Preview thumbnail, 1/1 pager, Save As and dismiss buttons, Apply to Frame (Keep Shapes), Open as New, and completed status line](../imgs/image_editing/04_dreamlite2_preview_and_apply.png)
*Figure 5: After DreamLite2 finishes (`Done (DreamLite2-mobile, 1 image(s) in 2.4s)`), inspect the generated **Result Preview**, export it standalone with **Save As…**, load it via **Open as New**, or click **Apply to Frame (Keep Shapes)** to apply it non-destructively onto the active video frame.*

---

## Step 4: Inspect with Before / After Split & Non-Destructive History

Click **Apply to Frame (Keep Shapes)** (or enable **Auto-apply** before running). Annolid immediately:

- Resizes the edited image to the exact source frame dimensions if needed,
- Persists it atomically into the video's sidecar store (`<video_results>/edited_frames/frame_000000012.png` + `manifest.json`),
- Replaces the canvas display pixels **while preserving every polygon, rectangle, keypoint, and frame metadata entry**, and
- Automatically exits mask-brush mode so you can inspect the result right away.

### Compare, Toggle, Undo, Redo & Revert

1. Check **Split** in the top dock header:
   - The left side renders **`Original`** and the right side renders **`Edited`**, with all annotations drawn crisply on top of both halves.
   - Drag either the **vertical white divider handle directly on the canvas** or the **Before / After slider** that appears in the dock header—both stay synchronized in real time.
2. Uncheck **Edited** at any time to temporarily view raw source video frames across the entire video without deleting any saved edits; re-check it to restore your edited view.
3. Use **Undo (`↶`)**, **Redo (`↷`)**, and **Revert** (per-frame history, up to 16 revisions on disk; **Revert** is also undoable if you change your mind).
4. Scrub or play to other frames and jump back to Frame `#12`—Annolid automatically reloads persisted frame edits whenever you revisit an edited frame, even after closing and reopening the project.

![Full workspace with interactive Before / After Split divider at 35% showing Original floor cable on the left, clean Edited bedding on the right, preserved mouse_black and mouse_white polygons across both halves, and synced Studio Dock Before/After header slider](../imgs/image_editing/05_before_after_split_wipe.png)
*Figure 6: Active **Before / After Split** comparison on `Video Frame #12 / 119 · Edited`. Dragging the vertical handle right across the removed floor cable shows the original frame on the left and the DreamLite2-cleaned frame on the right while `mouse_black` and `mouse_white` annotations remain untouched.*

!!! note "Standalone Single-Image Mode"
    All canvas frame tools—mask brush/eraser, **Split**, **Edited**, **Undo (`↶`)**, **Redo (`↷`)**, and **Revert**—also work on standalone or newly generated images (no video open). Switching images or choosing **File → Close** resets the single-image history cleanly so edits never bleed across files.

---

## Step 5: Batch-Edit a Frame Range & Export an Edited Video (with Audio)

When a visual nuisance or augmentation spans multiple frames, expand the **Video Batch & Export** drawer:

1. Set **Start**, **End**, and **Step** (inclusive range—for example `Start 10`, `End 18`, `Step 2` edits frames `10, 12, 14, 16, 18`).
2. Keep your current DreamLite2 prompt, variant, mode (**Inpaint**, **Edit**, or **Compose**), and optional painted mask active.
3. Click **Edit Frame Range with DreamLite2**:
   - Annolid reads frames sequentially from the source video in a background worker, reuses the cached text-prompt embedding across frames, runs DreamLite2 on each frame in range, saves every result atomically to `edited_frames/`, and updates the progress bar.
   - Click **Cancel** at any time to stop cleanly; frames already completed remain safely saved.
4. Review your edits in the **Edited frames** list—**click any row** (e.g., `Frame 000014 · remove dark floor cable…`) to jump the canvas directly to that frame.
5. Click **Export Edited Video…** and choose a destination `.mp4` or `.avi` filename (must differ from the source video path so the original recording is never overwritten):
   - Annolid streams every frame of the original video, substitutes all frames saved in `edited_frames/`, writes atomically via a temporary file, and **automatically remuxes the original audio track via FFmpeg** (trying lossless stream copy first and falling back to AAC/PCM transcoding or video-only if the source has no audio).
   - The status line confirms the result, e.g.: `Exported arena_clip_edited.mp4 (5/120 edited frames, with audio, 1.4s).`
6. Click **Clear All** whenever you want to discard all saved DreamLite2 frame edits for the current video (with confirmation; original video and annotations stay intact).

![Expanded Video Batch & Export drawer showing 5 edited summary badge, Start 10, End 18, Step 2 range controls, clickable Edited frames list with 5 entries, Export Edited Video and Clear All buttons, and audio-preserving export status](../imgs/image_editing/06_video_sequence_and_export.png)
*Figure 7: The **Video Batch & Export** drawer showing 5 persisted edited frames (`Frame 000010`–`Frame 000018`), one-click frame navigation, and atomic audio-preserving export (`Exported arena_clip_edited.mp4 (5/120 edited frames, with audio, 1.4s)`).*

---

## Step 6: CLI & Python Automation

Every DreamLite2 generation, editing mode, and non-destructive video export step is also scriptable from the terminal or Python.

### CLI (`annolid-run predict image-edit`)

```bash
# 1. Inspect available ByteDance/DreamLite2 variants
annolid-run predict image-edit --list-variants

# 2. Generate a brand-new image from text (auto-uses cached/auto-downloaded INT8 ONNX!)
annolid-run predict image-edit \
  --mode text_to_image \
  --variant mobile \
  --prompt "top-down laboratory open-field arena with clean light bedding and two mice" \
  --width 512 \
  --height 512 \
  --seed 42 \
  --output arena_generated.png

# 3. Fast 4-step mask inpainting (DreamLite2 Mobile)
annolid-run predict image-edit \
  --mode inpaint \
  --variant mobile \
  --init-img arena_frame_012.png \
  --mask cable_mask.png \
  --mask-dilate 6 \
  --mask-feather 4 \
  --preserve-unmasked \
  --prompt "remove dark floor cable and blue tape, restore clean light bedding" \
  --seed 42 \
  --output arena_frame_012_clean.png

# 4. Full-frame instruction editing with DreamLite2 Base (dual-CFG + negative prompt, PyTorch)
annolid-run predict image-edit \
  --mode image_to_image \
  --variant base \
  --runtime pytorch \
  --init-img arena_frame_012.png \
  --prompt "bright balanced overhead laboratory lighting, crisp bedding detail" \
  --negative-prompt "blurry, overexposed, artifacts" \
  --steps 20 \
  --text-guidance-scale 4.0 \
  --image-guidance-scale 1.5 \
  --output arena_frame_012_lit.png

# 5. Multi-reference composition (up to 3 reference images)
annolid-run predict image-edit \
  --mode ref_image_edit \
  --init-img arena_frame_012.png \
  --ref-image novel_object.png \
  --prompt "place the reference object gently in the top-left corner of the arena" \
  --output arena_frame_012_composed.png
```

### Python API (Non-Destructive Frame Store + Audio-Preserving Video Export)

```python
from pathlib import Path
from PIL import Image
from annolid.image_editing import DreamLite2Backend, ImageEditRequest
from annolid.services.video_frame_edits import (
    VideoFrameEditStore,
    default_edit_storage_dir,
    export_edited_video,
)

video_path = Path("arena_clip.mp4")
store = VideoFrameEditStore(
    default_edit_storage_dir(video_path=video_path),
    video_path=video_path,
)

# runtime="auto" automatically uses/downloads the cached INT8 ONNX bundle for mobile
backend = DreamLite2Backend(variant="mobile", runtime="auto", device="auto", dtype="auto")
result = backend.run(
    ImageEditRequest(
        mode="inpaint",
        prompt="remove dark floor cable and restore clean light bedding",
        init_image=Image.open("arena_frame_012.png").convert("RGB"),
        mask_image=Image.open("cable_mask.png").convert("L"),
        mask_dilate=6,
        mask_feather=4,
        preserve_unmasked=True,
        seed=42,
    )
)

# Persist non-destructively to sidecar store (with per-frame undo/redo history)
store.apply_edit(
    12,
    result.images[0],
    prompt="remove dark floor cable",
    mode="inpaint",
    variant="mobile",
    seed=42,
)

# Export a new MP4 with edited frames substituted and original audio preserved
summary = export_edited_video(
    video_path,
    Path("arena_clip_edited.mp4"),
    store,
    preserve_audio=True,
)
print(summary)
# {'source_video': ..., 'output_video': ..., 'total_frames': 120,
#  'edited_frames_applied': 1, 'audio_preserved': True, ...}
```

---

## Step 7: Pre-Converted GitHub ONNX Auto-Download & Local Conversion (INT8 / Safe FP16 / Hybrid)

For fast CPU/Apple Silicon/CUDA execution, compact disk footprints, and **zero-PyTorch ONNX Runtime deployment**, Annolid publishes the verified `DreamLite2-mobile` INT8 ONNX bundle on GitHub Releases ([`dreamlite2-onnx-v1`](https://github.com/healthonrails/annolid/releases/tag/dreamlite2-onnx-v1), also registered in the [Pretrained Model Zoo](../model_zoo.md) as `dreamlite2_mobile_onnx_int8`) and **automatically downloads, SHA-256 verifies, and caches it** into `~/.annolid/models/dreamlite2-mobile-onnx-int8` (or `$ANNOLID_MODELS_DIR`) the first time you run Image Editing in the GUI or CLI.

- Subsequent launches automatically detect the cached bundle and display the green **`ONNX`** engine pill in the dock header—zero PyTorch, Diffusers, Transformers, or Hugging Face downloads required.
- Downloads are **resumable per file** (using isolated `.part` temporary files with atomic `os.replace`), cancellable from the dock's **Cancel** button, and verified against pinned SHA-256 digests before entering the cache.
- You can also prefetch the bundle via the Model Zoo CLI (`annolid-run model-zoo download dreamlite2_mobile_onnx_int8`), override its location via `ANNOLID_DREAMLITE2_ONNX_DIR`, or disable automatic network downloads via `ANNOLID_DREAMLITE2_ONNX_NO_AUTO_DOWNLOAD=1` or **Local cache only (offline)**.

![Expanded Model & Engine drawer showing ONNX Runtime (Optimized), cached dreamlite2-mobile-onnx-int8 path, ONNX EP selector, Local cache only checkbox, Optimize & Export ONNX, and Unload Model buttons](../imgs/image_editing/07_model_and_engine_onnx.png)
*Figure 8: Click the green **`ONNX`** engine pill (or expand **Model & Engine**) to inspect the cached ONNX bundle path, select an ONNX Execution Provider (`auto`, `cpu`, `cuda`, `coreml`, `dml`), toggle offline mode, convert custom weights via **Optimize & Export ONNX…**, or free memory with **Unload Model**.*

### How the ONNX Export Is Architected

To avoid duplicating weights across Create, Edit, Inpaint, and Compose while remaining compatible with dynamic resolutions and aspect-ratio buckets, DreamLite2 exports into 5 clean subgraphs:

- `vae_encoder.onnx` & `vae_decoder.onnx` — TAEF2 encoder/decoder kept in FP32 (`5.1 MB` each) to preserve crisp pixel fidelity.
- `transformer_down.onnx` — Shared U-DiT ConvNeXt Down wing (batched across target + reference images when shapes match).
- `transformer_core.onnx` — Caption projection, 3D M-RoPE linear & full attention Middle blocks, Up wing, and Unpatch head.
- `text_encoder.onnx` *(optional)* — Qwen3.5-0.8B text backbone exported with a numerically stable recursive 2×2 block unit-lower-triangular solver (zero custom ops, `< 5e-4` error across 24 layers), FP16 embedding-table compression, and weight-only per-channel symmetric INT8 (`W8A32`) so outlier LLM activations remain unclipped.

Both PyTorch and ONNX pipelines also enable a **Prompt Embedding LRU Cache** (16 entries), so multi-frame video range edits encode the text prompt only once instead of repeating Qwen3.5 on every frame.

### Measured `ByteDance/DreamLite2-mobile` (0.39B DiT + TAEF2 + Qwen3.5-0.8B) Results

| Optimization Profile (`--precision`) | Bundle Size (All 5 Components / VAE+DiT) | Compression vs. FP32 | Cosine Similarity vs. PyTorch FP32 | Runtime Behavior |
| --- | --- | --- | --- | --- |
| **FP32 Reference** (`fp32`) | `4,365.3 MB` / `1,488.8 MB` | `1.00×` | `1.000000` (`max_diff < 5e-4`) | Exact baseline |
| **Safe Mixed-Precision FP16** (`fp16`) | `2,191.3 MB` / **`751.2 MB`** | **`1.99×`** (`2.00×` on DiT) | DiT **`0.999999999986`**, Qwen3.5 **`0.999996`** | Protects norms, linear-attn `num/den`, and VAE in FP32 (zero NaNs) |
| **INT8 (`A8W8` DiT + `W8A32` Qwen3.5, default GitHub Release)** (`int8`) | **`1,393.1 MB`** (total bundle) / **`411.2 MB`** *(VAE+DiT, zero `.data` shards)* | **`3.16×`** (`3.75×` on Core, `2.97×` on Qwen3.5) | VAE **`1.0000`**, DiT **`0.9973`**, Qwen3.5 **`0.9987`** (`0.9982` trimmed edit tokens) | **`1.33×–1.47×` faster** DiT step (`150.5 → 112.8 ms`), **`1.46×` faster** CPU VAE decode (`176.8 → 121.5 ms`), and **`3.35×` faster** CoreML VAE decode (`204.8 → 61.2 ms`) on Apple Silicon |
| **Hybrid** (`hybrid`) | **`1,720.9 MB`** (W8A32 text + FP16 DiT + FP32 VAE) | **`2.54×`** | DiT **`0.999999999986`**, Qwen3.5 **`0.9987`** | Balanced footprint + near-exact DiT fidelity |

### Convert Locally from the GUI or CLI

- **GUI:** Expand **Model & Engine** (or click the engine pill in the dock header), click **Optimize & Export ONNX…**, choose **INT8**, **Safe FP16**, **Hybrid**, or **FP32**, pick an output folder, and click **OK**. Annolid automatically switches **Model path** and **Runtime** to the exported ONNX bundle when complete.
- **CLI:**

```bash
# 1. Export & optimize DreamLite2 Mobile to INT8 ONNX (requires image_editing extra)
annolid-run predict image-edit \
  --export-onnx ./dreamlite2_mobile_onnx_int8 \
  --variant mobile \
  --precision int8 \
  --verify-onnx \
  --benchmark-onnx

# 2. Run inference directly on any local ONNX bundle (auto-detected via onnx_manifest.json)
annolid-run predict image-edit \
  --model-id ./dreamlite2_mobile_onnx_int8 \
  --runtime onnx \
  --onnx-provider auto \
  --mode inpaint \
  --init-img arena_frame_012.png \
  --mask cable_mask.png \
  --prompt "remove dark floor cable and blue tape, restore clean light bedding" \
  --output arena_frame_012_onnx.png
```

---

## Quick Reference: Shortcuts, Storage & Troubleshooting

### Keyboard & Mouse Shortcuts

| Action | Shortcut / Interaction |
| --- | --- |
| Run DreamLite2 from prompt box | **`⌘ + Enter`** (macOS) / **`Ctrl + Enter`** (Windows/Linux) |
| Paint / erase edit mask | Left-click + drag while **Brush** or **Eraser** is active |
| Shrink / grow mask brush radius | **`[`** / **`]`** while Brush or Eraser is active |
| Exit mask brush mode | **`Esc`** (or switch to any polygon/box/edit tool) |
| Drag Before / After split line | Left-click + drag the vertical divider handle on the canvas |
| Open Model & Engine drawer | Click the **`ONNX` / `PyTorch`** engine pill in the dock header |
| Quick canvas DreamLite2 actions | Right-click canvas → **Inpaint Selected Region / Paint Edit Mask / Revert Frame** |
| Restore hidden workspace docks | Close or hide the **Image Editing (DreamLite2)** dock |

### Where Models & Edited Frames Are Stored

- **Auto-cached ONNX weights:** `~/.annolid/models/dreamlite2-mobile-onnx-int8/` (override via `ANNOLID_MODELS_DIR` or `ANNOLID_DREAMLITE2_ONNX_DIR`).
- **Non-destructive video frame edits:** Annolid leaves your original video untouched and writes sidecar edits to:

```text
<video_results_folder>/edited_frames/   (or <video_stem>_edited_frames/ when no results folder is set)
├── manifest.json                       # Frame indices, prompts, variants, seeds, relative PNG paths
├── frame_000000012.png                 # Active edited frame PNG (atomic write)
└── history/                            # Bounded per-frame undo/redo snapshots (up to 16 per frame)
    └── frame_000000012_rev_000001.png
```

### Troubleshooting

- **Low memory or switching to tracking/training:** Keep **Variant** on `mobile` with **ONNX Runtime (Optimized)**, or expand **Model & Engine** and click **Unload Model** after finishing edits to release RAM/VRAM immediately.
- **Offline / air-gapped workstation:** Copy `~/.annolid/models/dreamlite2-mobile-onnx-int8` (or a local `ByteDance/DreamLite2` PyTorch folder) onto the workstation, point **Model path** to it (or set `ANNOLID_DREAMLITE2_ONNX_DIR`), and enable **Local cache only (offline)** (or set `ANNOLID_DREAMLITE2_ONNX_NO_AUTO_DOWNLOAD=1`).
- **Exported video has no audio (`video-only`):** Either the source video has no audio track, or `ffmpeg` was unavailable. Annolid bundles `imageio-ffmpeg` by default and automatically falls back to system `ffmpeg` when installed on `PATH`.
- **Brush clicks don't select polygons:** Press **`Esc`** or click **Edit Polygons** / **Create Polygons**—Annolid automatically exits edit-mask brush mode whenever you switch drawing/editing tools.

See also: [Pretrained Model Zoo](../model_zoo.md), [Installation](../installation.md), [Workflows](../workflows.md), and [Tutorials Overview](../tutorials.md).
