"""Shared OCR orchestration service powered by ``llamaindex/OCRia-nano-1``.

Supports local CPU OCR across:
- Individual raster images (PNG, JPEG, TIFF, BMP, WEBP, PIL Image, NumPy array)
- Image directories / batches
- Video files and individual video frames (with optional ROI cropping, frame
  sampling, deduplicated timeline events, and SRT caption export)
- PDF documents (born-digital + scanned fallback, forced OCR, or hybrid mode)
- Structured exports to Markdown, plain text, JSON, CSV, SRT, and LabelMe JSON

All optional backends (``onnxruntime``, ``fitz``/PyMuPDF, ``liteparse``) are
imported lazily inside functions so lean ``annolid[gui]`` installs remain fast
and unaffected.
"""

from __future__ import annotations

import csv
import importlib.util
import inspect
import io
import json
from pathlib import Path
import re
import shlex
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from annolid.core.models.adapters.ocria_nano_onnx import (
    OcriaNanoOnnxEngine,
    default_ocria_model_dir,
    download_ocria_models,
    get_cached_ocria_engine,
    inspect_ocria_model_dir,
)
from annolid.domain.ocr import (
    OCRDocumentResult,
    OCRIA_NANO_MODEL_ID,
    OCRIA_SCRIPT_GROUPS,
    OCRLabelMode,
    OCRLine,
    OCROptions,
    OCRPageResult,
    OCRPdfMode,
    OCRShapeType,
    OCRWord,
    build_labelme_document,
    build_video_timeline_events,
    document_to_csv_rows,
    document_to_srt,
    format_layout_as_markdown,
    format_lines_as_markdown,
    format_lines_as_text,
    lines_to_labelme_shapes,
    parse_roi,
)
from annolid.services.frame_results import (
    BasePdfPageProcessor,
    BaseVideoFrameProcessor,
    FramePredictionOutput,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text
from annolid.utils.cancellation import InferenceCancelledError, is_stop_requested
from annolid.utils.logger import logger

ProgressCallback = Callable[[int, int | None, str], None]

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
)
VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".mpg", ".mpeg", ".m4v", ".webm"}
)
PDF_EXTENSIONS: frozenset[str] = frozenset({".pdf"})


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def ocr_status(
    model_dir: str | Path | None = None,
    *,
    scripts: Sequence[str] = OCRIA_SCRIPT_GROUPS,
    include_layout: bool = False,
    verify_checksums: bool = False,
) -> dict[str, Any]:
    """Return runtime and local model availability summary for OCRia-nano-1."""
    model_info = inspect_ocria_model_dir(
        model_dir,
        scripts=scripts,
        include_layout=include_layout,
        verify_checksums=verify_checksums,
    )
    ort_available = _module_available("onnxruntime")
    pymupdf_available = _module_available("pymupdf") or _module_available("fitz")
    liteparse_available = _module_available("liteparse")
    layout_ready = bool(ort_available and model_info.get("layout_ready", False))
    active_backend = (
        "ocria-nano-onnx"
        if ort_available
        else ("liteparse" if liteparse_available else "unavailable")
    )
    warnings: list[str] = []
    if not ort_available and not liteparse_available:
        warnings.append(
            'ONNX Runtime is not installed. Run `pip install "annolid[onnx]"` to run OCRia-nano-1.'
        )
    if not model_info["ready"]:
        warnings.append(
            "OCRia-nano-1 weights are not downloaded yet. Run `annolid-run ocr download`."
        )
    if include_layout and not model_info.get("layout_ready", False):
        warnings.append(
            "LayoutNet weights (`tablenet.onnx`) are not downloaded yet. "
            "Run `annolid-run ocr download --with-layout`."
        )
    if not pymupdf_available:
        warnings.append(
            'PyMuPDF is not installed (`pip install "annolid[pdf]"` needed for PDF OCR).'
        )
    return {
        "model_id": OCRIA_NANO_MODEL_ID,
        "active_backend": active_backend,
        "ready": bool((ort_available and model_info["ready"]) or liteparse_available),
        "layout_ready": layout_ready,
        "runtimes": {
            "onnxruntime": {
                "available": ort_available,
                "install_hint": 'pip install "annolid[onnx]"',
            },
            "pymupdf": {
                "available": pymupdf_available,
                "install_hint": 'pip install "annolid[pdf]"',
            },
            "liteparse": {
                "available": liteparse_available,
                "install_hint": "pip install liteparse",
            },
        },
        "models": model_info,
        "warnings": warnings,
    }


def download_ocria_nano_models(
    model_dir: str | Path | None = None,
    *,
    scripts: Sequence[str] = OCRIA_SCRIPT_GROUPS,
    include_layout: bool = False,
    force: bool = False,
    verify_checksums: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Download and verify OCRia-nano-1 ONNX artifacts from HuggingFace."""
    return download_ocria_models(
        model_dir,
        scripts=scripts,
        include_layout=include_layout,
        force=force,
        verify_checksums=verify_checksums,
        progress_callback=progress_callback,
    )


# ---------------------------------------------------------------------------
# Internal loading & backend helpers
# ---------------------------------------------------------------------------


def _pil_to_rgb_uint8(img: Any) -> np.ndarray:
    """Convert a PIL Image (including 16-bit/32-bit/float TIFFs) safely to RGB uint8."""
    mode = str(getattr(img, "mode", "") or "")
    if mode.startswith("I") or mode == "F":
        arr = np.asarray(img)
        return OcriaNanoOnnxEngine._ensure_rgb_uint8(arr)
    rgb = img.convert("RGB")
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))


def _load_rgb_array(
    source: str | Path | np.ndarray | Any,
    *,
    is_bgr: bool = False,
) -> tuple[np.ndarray, str | None]:
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 3 and arr.shape[2] == 3 and is_bgr:
            arr = arr[:, :, [2, 1, 0]]
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, [2, 1, 0]] if is_bgr else arr[:, :, :3]
        return OcriaNanoOnnxEngine._ensure_rgb_uint8(arr), None

    if isinstance(source, (bytes, bytearray, memoryview)):
        import io
        from PIL import Image, ImageOps

        raw_bytes = bytes(source)
        if not raw_bytes:
            raise ValueError("Empty image byte buffer supplied to OCR.")
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            return _pil_to_rgb_uint8(img), None

    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        from PIL import Image, ImageOps

        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return _pil_to_rgb_uint8(img), str(path)

    # PIL.Image.Image or array-like duck-type
    convert = getattr(source, "convert", None)
    if callable(convert):
        return _pil_to_rgb_uint8(source), None
    arr = np.asarray(source)
    if arr.ndim == 3 and arr.shape[2] == 3 and is_bgr:
        arr = arr[:, :, [2, 1, 0]]
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, [2, 1, 0]] if is_bgr else arr[:, :, :3]
    return OcriaNanoOnnxEngine._ensure_rgb_uint8(arr), None


def _resolve_backend(options: OCROptions) -> str:
    requested = str(options.backend or "auto").strip().lower()
    if requested == "onnx":
        return "onnx"
    if requested == "liteparse":
        return "liteparse"
    if _module_available("onnxruntime"):
        return "onnx"
    if _module_available("liteparse"):
        return "liteparse"
    return "onnx"


def _run_liteparse_file(
    path: Path,
    *,
    source_type: str,
    start_page: int = 1,
    end_page: int | None = None,
    max_pages: int | None = None,
    dpi: int = 200,
) -> OCRDocumentResult:
    """Optional interoperability adapter when ``liteparse`` is installed."""
    try:
        from liteparse import LiteParse  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "The optional `liteparse` backend is not installed. "
            "Install it with `pip install liteparse` or use `--backend onnx`."
        ) from exc

    kwargs: dict[str, Any] = {
        "output_format": "json",
        "ocr_enabled": True,
        "ocr_backend": "ocria-nano",
        "dpi": int(dpi),
    }
    if max_pages is not None:
        kwargs["max_pages"] = max(1, int(max_pages))
    if start_page > 1 or end_page is not None:
        if end_page is not None:
            kwargs["target_pages"] = f"{max(1, int(start_page))}-{int(end_page)}"
        elif max_pages is not None:
            kwargs["target_pages"] = (
                f"{max(1, int(start_page))}-{max(1, int(start_page)) + int(max_pages) - 1}"
            )
    parser = LiteParse(**kwargs)
    parsed = parser.parse(str(path))
    pages: list[OCRPageResult] = []
    for raw_page in getattr(parsed, "pages", []) or []:
        page_num = int(getattr(raw_page, "page_num", len(pages) + 1))
        pw = int(round(float(getattr(raw_page, "width", 0) or 0)))
        ph = int(round(float(getattr(raw_page, "height", 0) or 0)))
        lines: list[OCRLine] = []
        for item in getattr(raw_page, "text_items", []) or []:
            txt = str(getattr(item, "text", "") or "").strip()
            if not txt:
                continue
            x = float(getattr(item, "x", 0.0) or 0.0)
            y = float(getattr(item, "y", 0.0) or 0.0)
            w = float(getattr(item, "width", 0.0) or 0.0)
            h = float(getattr(item, "height", 0.0) or 0.0)
            lines.append(
                OCRLine(
                    text=txt,
                    bbox=(x, y, x + w, y + h),
                    confidence=float(getattr(item, "confidence", 1.0) or 1.0),
                    polygon=((x, y), (x + w, y), (x + w, y + h), (x, y + h)),
                    script="latin",
                )
            )
        page_text = str(getattr(raw_page, "text", "") or "") or format_lines_as_text(
            lines
        )
        pages.append(
            OCRPageResult(
                source_type="pdf_page" if source_type == "pdf" else "image",
                source_path=str(path),
                page_index=page_num if source_type == "pdf" else None,
                width=pw,
                height=ph,
                lines=tuple(lines),
                text=page_text.strip(),
                markdown=format_lines_as_markdown(lines) or page_text.strip(),
                backend="liteparse+ocria-nano",
                model_id=OCRIA_NANO_MODEL_ID,
                used_ocr=True,
            )
        )
    full_text = str(getattr(parsed, "text", "") or "").strip() or "\n\n".join(
        p.text for p in pages if p.text
    )
    full_md = _join_pages_markdown(pages)
    return OCRDocumentResult(
        source_type="pdf" if source_type == "pdf" else "image",
        source_path=str(path),
        pages=tuple(pages),
        text=full_text,
        markdown=full_md,
        backend="liteparse+ocria-nano",
        model_id=OCRIA_NANO_MODEL_ID,
        metadata={"total_pages": int(getattr(parsed, "total_pages", len(pages)))},
    )


def _join_pages_text(pages: Sequence[OCRPageResult]) -> str:
    parts: list[str] = []
    for page in pages:
        chunk = page.text.strip()
        if not chunk:
            continue
        if len(pages) == 1:
            parts.append(chunk)
        elif page.source_type == "pdf_page" and page.page_index is not None:
            parts.append(f"--- Page {page.page_index} ---\n{chunk}")
        elif page.source_type == "video_frame" and page.frame_index is not None:
            ts_str = (
                f" ({page.timestamp_s:.2f}s)" if page.timestamp_s is not None else ""
            )
            parts.append(f"--- Frame {page.frame_index}{ts_str} ---\n{chunk}")
        elif page.source_path:
            parts.append(f"--- {Path(page.source_path).name} ---\n{chunk}")
        else:
            parts.append(chunk)
    return "\n\n".join(parts).strip()


def _join_pages_markdown(pages: Sequence[OCRPageResult]) -> str:
    parts: list[str] = []
    for page in pages:
        chunk = page.markdown.strip()
        if not chunk:
            continue
        if len(pages) == 1:
            parts.append(chunk)
        elif page.source_type == "pdf_page" and page.page_index is not None:
            parts.append(f"## Page {page.page_index}\n\n{chunk}")
        elif page.source_type == "video_frame" and page.frame_index is not None:
            ts_str = (
                f" ({page.timestamp_s:.2f}s)" if page.timestamp_s is not None else ""
            )
            parts.append(f"## Frame {page.frame_index}{ts_str}\n\n{chunk}")
        elif page.source_path:
            parts.append(f"## {Path(page.source_path).name}\n\n{chunk}")
        else:
            parts.append(chunk)
    return "\n\n".join(parts).strip()


# ---------------------------------------------------------------------------
# Public OCR APIs: Image, Batch Images, PDF, Video, Unified Path
# ---------------------------------------------------------------------------


def ocr_image(
    source: str | Path | np.ndarray | Any,
    *,
    options: OCROptions | None = None,
    is_bgr: bool = False,
    engine: OcriaNanoOnnxEngine | None = None,
    source_type: str = "image",
    source_path: str | None = None,
    page_index: int | None = None,
    frame_index: int | None = None,
    timestamp_s: float | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OCRPageResult:
    """Run OCRia-nano-1 on a single image, PIL Image, or NumPy frame."""
    opts = options or OCROptions()
    if (
        engine is None
        and _resolve_backend(opts) == "liteparse"
        and isinstance(source, (str, Path))
        and opts.roi is None
    ):
        doc = _run_liteparse_file(Path(source).expanduser(), source_type="image")
        if doc.pages:
            return doc.pages[0]

    rgb, inferred_path = _load_rgb_array(source, is_bgr=is_bgr)
    active_engine = engine or get_cached_ocria_engine(
        opts, progress_callback=progress_callback
    )
    return active_engine.recognize_page(
        rgb,
        source_type=source_type,
        source_path=source_path or inferred_path,
        page_index=page_index,
        frame_index=frame_index,
        timestamp_s=timestamp_s,
        tiling=opts.enable_tiling,
        roi=opts.roi,
    )


def ocr_images(
    sources: str | Path | Sequence[str | Path],
    *,
    options: OCROptions | None = None,
    recursive: bool = False,
    engine: OcriaNanoOnnxEngine | None = None,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OCRDocumentResult:
    """Run OCRia-nano-1 across a folder of images or a list of image paths."""
    opts = options or OCROptions()
    source_dir: str | None = None
    if isinstance(sources, (str, Path)):
        root = Path(sources).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"Image directory not found: {root}")
        source_dir = str(root)
        iterator = root.rglob("*") if recursive else root.iterdir()
        paths = sorted(
            p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        paths = [Path(p).expanduser() for p in sources]

    active_engine = engine or get_cached_ocria_engine(
        opts, progress_callback=progress_callback
    )
    pages: list[OCRPageResult] = []
    total = len(paths)
    for idx, img_path in enumerate(paths, start=1):
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("Image batch OCR cancelled.")
        if progress_callback is not None:
            progress_callback(idx, total, f"OCR image {idx}/{total}: {img_path.name}")
        page = ocr_image(
            img_path,
            options=opts,
            engine=active_engine,
            source_type="image",
            source_path=str(img_path),
            page_index=idx,
        )
        pages.append(page)

    return OCRDocumentResult(
        source_type="image_dir",
        source_path=source_dir,
        pages=tuple(pages),
        text=_join_pages_text(pages),
        markdown=_join_pages_markdown(pages),
        backend=pages[0].backend if pages else "ocria-nano-onnx",
        model_id=OCRIA_NANO_MODEL_ID,
        metadata={"image_count": len(pages)},
    )


def _extract_fitz_digital_lines(page: Any, *, scale: float) -> list[OCRLine]:
    """Extract structured ``OCRLine`` entries from a PyMuPDF page's text layer."""
    try:
        page_dict = page.get_text("dict") or {}
    except Exception:
        return []
    lines_out: list[OCRLine] = []
    for block in page_dict.get("blocks") or []:
        if not isinstance(block, Mapping) or int(block.get("type", 0)) != 0:
            continue
        for line in block.get("lines") or []:
            spans = line.get("spans") or []
            text_parts: list[str] = []
            words_out: list[OCRWord] = []
            for span in spans:
                s_text = str(span.get("text") or "")
                if not s_text.strip():
                    continue
                text_parts.append(s_text)
                sb = span.get("bbox")
                if isinstance(sb, (list, tuple)) and len(sb) == 4:
                    words_out.append(
                        OCRWord(
                            text=s_text.strip(),
                            bbox=(
                                float(sb[0]) * scale,
                                float(sb[1]) * scale,
                                float(sb[2]) * scale,
                                float(sb[3]) * scale,
                            ),
                        )
                    )
            joined = " ".join("".join(text_parts).split()).strip()
            if not joined:
                continue
            lb = line.get("bbox")
            if not isinstance(lb, (list, tuple)) or len(lb) != 4:
                continue
            x0, y0, x1, y1 = (float(v) * scale for v in lb)
            lines_out.append(
                OCRLine(
                    text=joined,
                    bbox=(x0, y0, x1, y1),
                    confidence=1.0,
                    polygon=((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                    words=tuple(words_out),
                    script="latin",
                    faint=False,
                )
            )
    return lines_out


def _render_fitz_page_rgb(page: Any, *, dpi: int) -> np.ndarray:
    from annolid.core.media.pdf_render import render_pdf_page_rgb

    return render_pdf_page_rgb(page, dpi=dpi)


def _recognize_page_with_optional_layout(
    engine: Any,
    rgb: np.ndarray,
    *,
    enable_layout: bool | None = None,
    **kwargs: Any,
) -> OCRPageResult:
    call_kwargs = dict(kwargs)
    if enable_layout is not None:
        try:
            sig = inspect.signature(engine.recognize_page)
            has_param = "enable_layout" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            has_param = False
        if has_param:
            call_kwargs["enable_layout"] = bool(enable_layout)
    return engine.recognize_page(rgb, **call_kwargs)


def ocr_pdf(
    pdf_path: str | Path,
    *,
    start_page: int = 1,
    end_page: int | None = None,
    max_pages: int | None = None,
    dpi: int = 200,
    mode: OCRPdfMode = "auto",
    min_digital_chars: int = 20,
    options: OCROptions | None = None,
    engine: OcriaNanoOnnxEngine | None = None,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OCRDocumentResult:
    """Extract text from a PDF using PyMuPDF + OCRia-nano-1.

    Modes:
    - ``"auto"``: Reuse embedded PDF text on born-digital pages
      (``>= min_digital_chars`` non-whitespace characters) and run OCRia-nano-1
      on scanned/image-only pages.
    - ``"ocr_only"``: Render every page at ``dpi`` and run OCRia-nano-1.
    - ``"hybrid"``: Reuse embedded PDF text on born-digital pages and also run
      OCRia-nano-1 on sparse pages or embedded raster figure/table regions.
    """
    opts = options or OCROptions()
    path = Path(pdf_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if engine is None and _resolve_backend(opts) == "liteparse" and mode != "ocr_only":
        return _run_liteparse_file(
            path,
            source_type="pdf",
            start_page=start_page,
            end_page=end_page,
            max_pages=max_pages,
            dpi=dpi,
        )

    from annolid.core.media.pdf_render import import_pymupdf

    try:
        pymupdf = import_pymupdf(
            required=True,
            error_message=(
                "PyMuPDF (pymupdf) is required for PDF OCR. "
                'Install it with `pip install "annolid[pdf]"`.'
            ),
        )
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF (pymupdf) is required for PDF OCR. "
            'Install it with `pip install "annolid[pdf]"`.'
        ) from exc

    render_dpi = max(72, min(600, int(dpi or 200)))
    scale = float(render_dpi) / 72.0
    mode_norm = str(mode or "auto").strip().lower()
    if mode_norm not in {"auto", "ocr_only", "hybrid"}:
        raise ValueError(
            f"Unsupported PDF OCR mode {mode!r}; choose 'auto', 'ocr_only', or 'hybrid'."
        )

    active_engine: OcriaNanoOnnxEngine | None = engine
    pages: list[OCRPageResult] = []
    ocr_pages_count = 0
    digital_pages_count = 0

    with pymupdf.open(str(path)) as doc:
        if bool(getattr(doc, "needs_pass", False)):
            auth = getattr(doc, "authenticate", None)
            unlocked = bool(auth("")) if callable(auth) else False
            if not unlocked:
                raise RuntimeError(
                    "PDF file is password-protected and cannot be OCR'd "
                    f"without a password: {path}"
                )
        total_pages = int(getattr(doc, "page_count", len(doc)))
        start_idx = max(0, int(start_page or 1) - 1)
        if end_page is not None:
            stop_idx = min(total_pages, max(start_idx, int(end_page)))
        else:
            stop_idx = total_pages
        if max_pages is not None:
            stop_idx = min(stop_idx, start_idx + max(1, int(max_pages)))

        page_indices = list(range(start_idx, stop_idx))
        n_selected = len(page_indices)

        for step_idx, page_idx in enumerate(page_indices, start=1):
            if is_stop_requested(stop_event):
                raise InferenceCancelledError("PDF OCR cancelled.")
            page_num = page_idx + 1
            if progress_callback is not None:
                progress_callback(
                    step_idx,
                    n_selected,
                    f"Processing PDF page {page_num}/{total_pages}...",
                )
            page = doc.load_page(page_idx)
            rect = page.rect
            pw = max(1, int(round(float(rect.width) * scale)))
            ph = max(1, int(round(float(rect.height) * scale)))

            digital_lines: list[OCRLine] = []
            digital_chars = 0
            if mode_norm in {"auto", "hybrid"}:
                digital_lines = _filter_lines_by_roi(
                    _extract_fitz_digital_lines(page, scale=scale),
                    opts.roi,
                )
                digital_chars = sum(
                    len("".join(line.text.split())) for line in digital_lines
                )

            if mode_norm == "auto" and digital_chars >= int(min_digital_chars):
                digital_pages_count += 1
                t0 = time.perf_counter()
                tables: tuple[Any, ...] = ()
                layout_blocks: tuple[Any, ...] = ()
                page_backend = "pymupdf-text"
                page_meta: dict[str, Any] = {"dpi": render_dpi, "mode": mode_norm}
                if opts.enable_layout and digital_lines:
                    if active_engine is None:
                        active_engine = get_cached_ocria_engine(
                            opts, progress_callback=progress_callback
                        )
                    layout_net = getattr(active_engine, "_layout_net", None)
                    if layout_net is not None:
                        rgb_digital = _render_fitz_page_rgb(page, dpi=render_dpi)
                        digital_lines, tables, layout_blocks = layout_net.analyze(
                            rgb_digital, digital_lines, dpi=float(render_dpi)
                        )
                        page_backend = "pymupdf-text+layoutnet"
                        page_meta["layout_enabled"] = True
                lines_tuple = tuple(digital_lines)
                page_md = (
                    format_layout_as_markdown(lines_tuple, tables, layout_blocks)
                    if (tables or layout_blocks)
                    else format_lines_as_markdown(lines_tuple)
                )
                pages.append(
                    OCRPageResult(
                        source_type="pdf_page",
                        source_path=str(path),
                        page_index=page_num,
                        width=pw,
                        height=ph,
                        lines=lines_tuple,
                        text=format_lines_as_text(lines_tuple),
                        markdown=page_md,
                        backend=page_backend,
                        model_id=OCRIA_NANO_MODEL_ID,
                        duration_ms=(time.perf_counter() - t0) * 1000.0,
                        used_ocr=False,
                        tables=tables,
                        layout_blocks=layout_blocks,
                        metadata=page_meta,
                    )
                )
                continue

            if active_engine is None:
                active_engine = get_cached_ocria_engine(
                    opts, progress_callback=progress_callback
                )
            rgb = _render_fitz_page_rgb(page, dpi=render_dpi)
            will_merge_hybrid = mode_norm == "hybrid" and digital_chars >= int(
                min_digital_chars
            )
            ocr_page = _recognize_page_with_optional_layout(
                active_engine,
                rgb,
                source_type="pdf_page",
                source_path=str(path),
                page_index=page_num,
                tiling=opts.enable_tiling,
                roi=opts.roi,
                enable_layout=(False if will_merge_hybrid else None),
                metadata={"dpi": render_dpi, "mode": mode_norm},
            )

            if mode_norm == "hybrid" and digital_chars >= int(min_digital_chars):
                # Keep digital lines + append OCR lines that don't substantially overlap digital text.
                merged: list[OCRLine] = list(digital_lines)
                for oline in ocr_page.lines:
                    ox0, oy0, ox1, oy1 = oline.bbox
                    oarea = max(1.0, (ox1 - ox0) * (oy1 - oy0))
                    overlaps_digital = any(
                        max(0.0, min(ox1, dl.bbox[2]) - max(ox0, dl.bbox[0]))
                        * max(0.0, min(oy1, dl.bbox[3]) - max(oy0, dl.bbox[1]))
                        >= 0.3 * oarea
                        for dl in digital_lines
                    )
                    if not overlaps_digital:
                        merged.append(oline)
                tables_h: tuple[Any, ...] = ()
                blocks_h: tuple[Any, ...] = ()
                meta_h: dict[str, Any] = {"dpi": render_dpi, "mode": mode_norm}
                layout_net = getattr(active_engine, "_layout_net", None)
                if opts.enable_layout and layout_net is not None and merged:
                    merged, tables_h, blocks_h = layout_net.analyze(
                        rgb, merged, dpi=float(render_dpi)
                    )
                    meta_h["layout_enabled"] = True
                merged_tuple = tuple(merged)
                hybrid_md = (
                    format_layout_as_markdown(merged_tuple, tables_h, blocks_h)
                    if (tables_h or blocks_h)
                    else format_lines_as_markdown(merged_tuple)
                )
                digital_pages_count += 1
                ocr_pages_count += 1
                pages.append(
                    OCRPageResult(
                        source_type="pdf_page",
                        source_path=str(path),
                        page_index=page_num,
                        width=ocr_page.width,
                        height=ocr_page.height,
                        lines=merged_tuple,
                        text=format_lines_as_text(merged_tuple),
                        markdown=hybrid_md,
                        backend=(
                            "pymupdf+ocria-nano-onnx+layoutnet"
                            if meta_h.get("layout_enabled")
                            else "pymupdf+ocria-nano-onnx"
                        ),
                        model_id=OCRIA_NANO_MODEL_ID,
                        duration_ms=ocr_page.duration_ms,
                        used_ocr=True,
                        tables=tables_h,
                        layout_blocks=blocks_h,
                        metadata=meta_h,
                    )
                )
            else:
                ocr_pages_count += 1
                pages.append(ocr_page)

    used_layout = any(bool(p.metadata.get("layout_enabled")) for p in pages)
    backend_label = (
        "ocria-nano-onnx"
        if ocr_pages_count > 0 and digital_pages_count == 0
        else ("pymupdf+ocria-nano-onnx" if ocr_pages_count > 0 else "pymupdf-text")
    )
    if used_layout:
        backend_label = f"{backend_label}+layoutnet"
    return OCRDocumentResult(
        source_type="pdf",
        source_path=str(path),
        pages=tuple(pages),
        text=_join_pages_text(pages),
        markdown=_join_pages_markdown(pages),
        backend=backend_label,
        model_id=OCRIA_NANO_MODEL_ID,
        metadata={
            "total_pages": total_pages,
            "processed_pages": len(pages),
            "ocr_pages": ocr_pages_count,
            "digital_pages": digital_pages_count,
            "dpi": render_dpi,
            "mode": mode_norm,
            "layout_enabled": used_layout,
        },
    )


def ocr_video(
    video_path: str | Path,
    *,
    start_frame: int = 0,
    end_frame: int = -1,
    step: int = 30,
    frame_indices: Sequence[int] | None = None,
    roi: str | Sequence[int | float] | None = None,
    deduplicate: bool = True,
    options: OCROptions | None = None,
    engine: OcriaNanoOnnxEngine | None = None,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OCRDocumentResult:
    """Run OCRia-nano-1 across sampled frames (or explicit indices) of a video.

    ``end_frame`` is inclusive (``-1`` means the last frame of the video).
    """
    opts = options or OCROptions()
    resolved_roi = parse_roi(roi) if roi is not None else opts.roi
    path = Path(video_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0
        step_val = max(1, int(step or 1))

        if frame_indices is not None:
            targets = sorted(
                {
                    int(idx)
                    for idx in frame_indices
                    if int(idx) >= 0 and (total_frames <= 0 or int(idx) < total_frames)
                }
            )
        else:
            start_i = max(0, int(start_frame or 0))
            if total_frames > 0:
                end_i = (
                    total_frames - 1
                    if int(end_frame) < 0
                    else min(total_frames - 1, int(end_frame))
                )
                targets = (
                    list(range(start_i, end_i + 1, step_val))
                    if end_i >= start_i
                    else []
                )
            elif int(end_frame) >= 0:
                end_i = int(end_frame)
                targets = (
                    list(range(start_i, end_i + 1, step_val))
                    if end_i >= start_i
                    else []
                )
            else:
                targets = []

        active_engine = engine or get_cached_ocria_engine(
            opts, progress_callback=progress_callback
        )
        pages: list[OCRPageResult] = []
        n_targets = len(targets)

        for pos, fidx in enumerate(targets, start=1):
            if is_stop_requested(stop_event):
                raise InferenceCancelledError("Video OCR cancelled.")
            if progress_callback is not None:
                progress_callback(
                    pos,
                    n_targets,
                    f"OCR video frame {fidx} ({pos}/{n_targets})...",
                )
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(fidx))
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                logger.warning("Skipping unreadable frame %d in %s", fidx, path)
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ts_s = float(fidx) / fps
            page = active_engine.recognize_page(
                frame_rgb,
                source_type="video_frame",
                source_path=str(path),
                frame_index=fidx,
                timestamp_s=ts_s,
                tiling=opts.enable_tiling,
                roi=resolved_roi,
                metadata={"fps": fps},
            )
            pages.append(page)
    finally:
        cap.release()

    timeline_events = (
        build_video_timeline_events(pages, fps=fps, step_frames=step_val)
        if deduplicate
        else ()
    )
    return OCRDocumentResult(
        source_type="video",
        source_path=str(path),
        pages=tuple(pages),
        text=_join_pages_text(pages),
        markdown=_join_pages_markdown(pages),
        backend=pages[0].backend if pages else "ocria-nano-onnx",
        model_id=OCRIA_NANO_MODEL_ID,
        timeline_events=timeline_events,
        metadata={
            "total_frames": total_frames,
            "sampled_frames": len(pages),
            "fps": round(fps, 4),
            "step": step_val,
            "roi": list(resolved_roi) if resolved_roi is not None else None,
        },
    )


def ocr_path(
    path: str | Path,
    *,
    options: OCROptions | None = None,
    # PDF options
    start_page: int = 1,
    end_page: int | None = None,
    max_pages: int | None = None,
    dpi: int = 200,
    pdf_mode: OCRPdfMode = "auto",
    # Video options
    start_frame: int = 0,
    end_frame: int = -1,
    step: int = 30,
    frame_indices: Sequence[int] | None = None,
    deduplicate: bool = True,
    # Directory options
    recursive: bool = False,
    engine: OcriaNanoOnnxEngine | None = None,
    stop_event: threading.Event | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OCRDocumentResult:
    """Auto-detect input kind (image, PDF, video, or directory) and run OCRia-nano-1."""
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"OCR input path does not exist: {target}")
    if target.is_dir():
        return ocr_images(
            target,
            options=options,
            recursive=recursive,
            engine=engine,
            stop_event=stop_event,
            progress_callback=progress_callback,
        )
    suffix = target.suffix.lower()
    if suffix in PDF_EXTENSIONS:
        return ocr_pdf(
            target,
            start_page=start_page,
            end_page=end_page,
            max_pages=max_pages,
            dpi=dpi,
            mode=pdf_mode,
            options=options,
            engine=engine,
            stop_event=stop_event,
            progress_callback=progress_callback,
        )
    if suffix in VIDEO_EXTENSIONS:
        return ocr_video(
            target,
            start_frame=start_frame,
            end_frame=end_frame,
            step=step,
            frame_indices=frame_indices,
            deduplicate=deduplicate,
            options=options,
            engine=engine,
            stop_event=stop_event,
            progress_callback=progress_callback,
        )
    if suffix in IMAGE_EXTENSIONS:
        page = ocr_image(
            target,
            options=options,
            engine=engine,
            source_type="image",
            source_path=str(target),
            progress_callback=progress_callback,
        )
        return OCRDocumentResult(
            source_type="image",
            source_path=str(target),
            pages=(page,),
            text=page.text,
            markdown=page.markdown,
            backend=page.backend,
            model_id=page.model_id,
            metadata={"width": page.width, "height": page.height},
        )
    raise ValueError(
        f"Unsupported OCR input file type {suffix!r} for {target}. "
        "Supported: images (.png/.jpg/.tif/.webp/.bmp), PDFs (.pdf), videos (.mp4/.avi/.mov/.mkv/.webm), or an image folder."
    )


# ---------------------------------------------------------------------------
# Export helpers (Markdown, Text, JSON, CSV, SRT, LabelMe JSON, NDJSON Store)
# ---------------------------------------------------------------------------

_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_output_stem(raw: str | None, fallback: str = "ocr") -> str:
    """Sanitize a filename stem against path traversal and separator injection."""
    if not raw:
        return fallback
    # Strip any directory components (both POSIX and Windows separators).
    leaf = str(raw).replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _SAFE_STEM_RE.sub("_", leaf).strip("._-")
    if not cleaned or cleaned in {".", ".."} or ".." in cleaned:
        cleaned = cleaned.replace("..", "_").strip("._-")
    return cleaned or fallback


def _infer_export_format(output_path: Path, fmt: str) -> str:
    norm = str(fmt or "auto").strip().lower()
    if norm and norm != "auto":
        return norm
    suffix = output_path.suffix.lower()
    mapping = {
        ".md": "markdown",
        ".markdown": "markdown",
        ".txt": "txt",
        ".json": "json",
        ".ndjson": "ndjson",
        ".csv": "csv",
        ".srt": "srt",
    }
    if suffix in mapping:
        return mapping[suffix]
    return "markdown"


def export_ocr_result(
    result: OCRDocumentResult | OCRPageResult,
    output_path: str | Path,
    *,
    fmt: str = "auto",
    label_mode: OCRLabelMode = "fixed",
    label_prefix: str = "ocr_text",
    shape_type: OCRShapeType = "polygon",
    min_confidence: float = 0.0,
    replace_existing_ocr: bool = False,
) -> list[Path]:
    """Atomically write OCR results to Markdown, text, JSON, CSV, SRT, LabelMe JSON, or NDJSON."""
    if isinstance(result, OCRPageResult):
        doc = OCRDocumentResult(
            source_type="image",
            source_path=result.source_path,
            pages=(result,),
            text=result.text,
            markdown=result.markdown,
            backend=result.backend,
            model_id=result.model_id,
        )
    else:
        doc = result

    out = Path(output_path).expanduser()
    resolved_fmt = _infer_export_format(out, fmt)

    if resolved_fmt in {"markdown", "md"}:
        atomic_write_text(out, doc.markdown + ("\n" if doc.markdown else ""))
        return [out]

    if resolved_fmt in {"txt", "text"}:
        atomic_write_text(out, doc.text + ("\n" if doc.text else ""))
        return [out]

    if resolved_fmt == "json":
        atomic_write_json(out, doc.to_dict(), indent=2)
        return [out]

    if resolved_fmt == "csv":
        rows = document_to_csv_rows(doc)
        fieldnames = [
            "source_path",
            "source_type",
            "page_index",
            "frame_index",
            "timestamp_s",
            "line_index",
            "text",
            "confidence",
            "script",
            "faint",
            "x1",
            "y1",
            "x2",
            "y2",
            "used_ocr",
            "backend",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        atomic_write_text(out, buf.getvalue())
        return [out]

    if resolved_fmt == "srt":
        atomic_write_text(out, document_to_srt(doc))
        return [out]

    if resolved_fmt == "ndjson":
        from annolid.utils.annotation_store import AnnotationStore

        out.parent.mkdir(parents=True, exist_ok=True)
        store = AnnotationStore(out)
        base_stem = _safe_output_stem(
            Path(doc.source_path).stem if doc.source_path else "ocr"
        )
        records_to_put: dict[int, dict[str, Any]] = {}
        for idx, page in enumerate(doc.pages):
            if page.frame_index is not None:
                frame_idx = int(page.frame_index)
            elif page.page_index is not None and int(page.page_index) >= 1:
                frame_idx = int(page.page_index) - 1
            else:
                frame_idx = idx

            existing: Mapping[str, Any] | None = records_to_put.get(frame_idx)
            if existing is None and out.is_file():
                existing = store.get_frame_fast(frame_idx)

            if existing and existing.get("imagePath"):
                img_name = str(existing["imagePath"])
            elif page.source_type == "video_frame" and page.frame_index is not None:
                img_name = f"{base_stem}_{frame_idx:09d}.png"
            elif page.source_type == "pdf_page" and page.page_index is not None:
                img_name = f"{base_stem}_page_{int(page.page_index):04d}.png"
            elif page.source_path:
                img_name = Path(page.source_path).name
            else:
                img_name = f"{base_stem}_{frame_idx:09d}.png"

            payload = build_labelme_document(
                page,
                image_path=img_name,
                label_mode=label_mode,
                label_prefix=label_prefix,
                shape_type=shape_type,
                min_confidence=min_confidence,
                existing_doc=existing,
                replace_existing_ocr=replace_existing_ocr,
            )
            payload["frame"] = frame_idx
            records_to_put[frame_idx] = payload

        if records_to_put:
            store.put_frames(records_to_put)
        else:
            out.touch(exist_ok=True)
        return [out]

    if resolved_fmt == "labelme":
        written: list[Path] = []
        if len(doc.pages) == 1 and out.suffix.lower() == ".json":
            page = doc.pages[0]
            existing = None
            if out.is_file():
                try:
                    existing = json.loads(out.read_text(encoding="utf-8"))
                except Exception:
                    existing = None
            payload = build_labelme_document(
                page,
                label_mode=label_mode,
                label_prefix=label_prefix,
                shape_type=shape_type,
                min_confidence=min_confidence,
                existing_doc=existing,
                replace_existing_ocr=replace_existing_ocr,
            )
            atomic_write_json(out, payload, indent=2)
            return [out]

        # Multiple pages/frames or directory target: write one LabelMe JSON per item.
        out_dir = out.parent if out.suffix.lower() == ".json" else out
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dir_resolved = out_dir.resolve()
        base_stem = _safe_output_stem(
            Path(doc.source_path).stem if doc.source_path else "ocr"
        )
        for idx, page in enumerate(doc.pages):
            if page.source_type == "video_frame" and page.frame_index is not None:
                stem = _safe_output_stem(f"{base_stem}_{int(page.frame_index):09d}")
                img_name = f"{stem}.png"
            elif page.source_type == "pdf_page" and page.page_index is not None:
                stem = _safe_output_stem(f"{base_stem}_page_{int(page.page_index):04d}")
                img_name = f"{stem}.png"
            elif page.source_path:
                stem = _safe_output_stem(
                    Path(page.source_path).stem, fallback=f"{base_stem}_{idx:04d}"
                )
                img_name = Path(page.source_path).name
            else:
                stem = _safe_output_stem(f"{base_stem}_{idx:04d}")
                img_name = f"{stem}.png"
            target_json = (out_dir / f"{stem}.json").resolve()
            if not target_json.is_relative_to(out_dir_resolved):
                raise ValueError(
                    f"Refusing to write LabelMe output outside target directory: {target_json}"
                )
            existing = None
            if target_json.is_file():
                try:
                    existing = json.loads(target_json.read_text(encoding="utf-8"))
                except Exception:
                    existing = None
            payload = build_labelme_document(
                page,
                image_path=img_name,
                label_mode=label_mode,
                label_prefix=label_prefix,
                shape_type=shape_type,
                min_confidence=min_confidence,
                existing_doc=existing,
                replace_existing_ocr=replace_existing_ocr,
            )
            atomic_write_json(target_json, payload, indent=2)
            written.append(target_json)
        return written

    raise ValueError(
        f"Unsupported OCR export format {fmt!r}. "
        "Choose one of: markdown, txt, json, csv, srt, labelme, ndjson."
    )


def build_ocr_cli_command(
    input_path: str | Path,
    *,
    output_path: str | Path | None = None,
    fmt: str | None = None,
    dpi: int | None = None,
    pdf_mode: str | None = None,
    start_page: int | None = None,
    end_page: int | None = None,
    start_frame: int | None = None,
    end_frame: int | None = None,
    step: int | None = None,
    roi: tuple[int, int, int, int] | None = None,
    latin_only: bool = False,
    tiling: bool = False,
    enable_layout: bool = False,
    min_confidence: float | None = None,
) -> str:
    """Build a reproducible ``annolid-run ocr run ...`` command string."""
    parts = ["annolid-run", "ocr", "run", str(input_path)]
    if output_path:
        parts.extend(["--output", str(output_path)])
    if fmt and fmt != "auto":
        parts.extend(["--format", str(fmt)])
    if dpi is not None and int(dpi) != 200:
        parts.extend(["--dpi", str(int(dpi))])
    if pdf_mode and pdf_mode != "auto":
        parts.extend(["--pdf-mode", str(pdf_mode)])
    if start_page is not None and int(start_page) > 1:
        parts.extend(["--start-page", str(int(start_page))])
    if end_page is not None and int(end_page) > 0:
        parts.extend(["--end-page", str(int(end_page))])
    if start_frame is not None and int(start_frame) > 0:
        parts.extend(["--start-frame", str(int(start_frame))])
    if end_frame is not None and int(end_frame) >= 0:
        parts.extend(["--end-frame", str(int(end_frame))])
    if step is not None and int(step) != 30:
        parts.extend(["--step", str(int(step))])
    if roi is not None:
        parts.extend(["--roi", ",".join(str(int(v)) for v in roi)])
    if latin_only:
        parts.append("--latin-only")
    if tiling:
        parts.append("--tiling")
    if enable_layout:
        parts.append("--layout")
    if min_confidence is not None and float(min_confidence) > 0.0:
        parts.extend(["--min-conf", f"{float(min_confidence):.2f}"])
    return shlex.join(parts)


# ---------------------------------------------------------------------------
# Cutie-compatible video prediction processor (GUI Pred + AnnotationStore)
# ---------------------------------------------------------------------------


def _is_ocr_shape_record(shape: Mapping[str, Any]) -> bool:
    return bool((shape.get("flags") or {}).get("ocr")) or bool(shape.get("ocr_model"))


class OcriaVideoProcessor(BaseVideoFrameProcessor):
    """Video-frame OCR processor compatible with Annolid's GUI ``Pred`` pipeline.

    Subclasses :class:`annolid.services.frame_results.BaseVideoFrameProcessor`
    to run ``llamaindex/OCRia-nano-1`` across video frames, persist per-frame
    LabelMe annotations into the video's ``AnnotationStore`` via O(1)
    non-destructive merges (plus optional per-frame ``.json`` when
    ``persist_json=True``), and save companion ``_ocr.{csv,srt,json,md}``
    reports.
    """

    def __init__(
        self,
        video_path: str | Path,
        *,
        results_folder: str | Path | None = None,
        roi: str | Sequence[int | float] | None = None,
        options: OCROptions | None = None,
        label_mode: OCRLabelMode = "fixed",
        label_prefix: str = "ocr_text",
        shape_type: OCRShapeType = "polygon",
        persist_json: bool = False,
        replace_existing_ocr: bool = True,
        save_sidecars: bool = True,
        engine: OcriaNanoOnnxEngine | None = None,
    ) -> None:
        self.replace_existing_ocr = bool(replace_existing_ocr)
        super().__init__(
            video_path,
            results_folder=results_folder,
            persist_json=persist_json,
            merge_existing=True,
            replace_predicate=(
                _is_ocr_shape_record if self.replace_existing_ocr else None
            ),
            progress_label="OCR",
        )
        self.options = options or OCROptions()
        self.roi = parse_roi(roi) if roi is not None else self.options.roi
        self.label_mode: OCRLabelMode = label_mode
        self.label_prefix = str(label_prefix or "ocr_text")
        self.shape_type: OCRShapeType = shape_type
        self.save_sidecars = bool(save_sidecars)
        self._engine = engine
        self._pages: list[OCRPageResult] = []

        self.last_result: OCRDocumentResult | None = None
        self.last_total_lines: int = 0

    def empty_range_message(self) -> str:
        self.last_total_lines = 0
        return "No frames selected for OCR."

    def on_start(
        self,
        *,
        start_frame: int,
        end_frame: int,
        step: int,
        fps: float,
        total_frames: int,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        self._pages = []
        self._engine = self._engine or get_cached_ocria_engine(
            self.options, progress_callback=progress_callback
        )

    def infer_frame(
        self,
        frame_rgb: Any,
        *,
        frame_index: int,
        timestamp_s: float,
        fps: float,
    ) -> FramePredictionOutput:
        assert self._engine is not None
        page = self._engine.recognize_page(
            frame_rgb,
            source_type="video_frame",
            source_path=str(self.video_path),
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            tiling=self.options.enable_tiling,
            roi=self.roi,
            metadata={"fps": fps},
        )
        shapes = lines_to_labelme_shapes(
            page.lines,
            label_mode=self.label_mode,
            label_prefix=self.label_prefix,
            shape_type=self.shape_type,
            min_confidence=float(self.options.min_confidence or 0.0),
            model_id=page.model_id,
        )
        ocr_meta = {
            "model_id": page.model_id,
            "backend": page.backend,
            "text": page.text,
            "markdown": page.markdown,
            "mean_confidence": round(page.mean_confidence, 4),
        }
        return FramePredictionOutput(
            shapes=shapes,
            caption=page.text.strip() or None,
            other_data={"ocr": ocr_meta},
            payload=page,
        )

    def on_frame_saved(
        self,
        frame_index: int,
        output: FramePredictionOutput,
        saved_payload: dict[str, Any] | None,
    ) -> None:
        if isinstance(output.payload, OCRPageResult):
            self._pages.append(output.payload)

    def on_complete(
        self,
        *,
        processed_frames: int,
        total_shapes: int,
        start_frame: int,
        end_frame: int,
        step: int,
        fps: float,
        total_frames: int,
        stopped: bool,
    ) -> str | None:
        pages = list(self._pages)
        stem = _safe_output_stem(self.results_folder.name, fallback="video")
        timeline_events = build_video_timeline_events(pages, fps=fps, step_frames=step)
        doc = OCRDocumentResult(
            source_type="video",
            source_path=str(self.video_path),
            pages=tuple(pages),
            text=_join_pages_text(pages),
            markdown=_join_pages_markdown(pages),
            backend=pages[0].backend if pages else "ocria-nano-onnx",
            model_id=OCRIA_NANO_MODEL_ID,
            timeline_events=timeline_events,
            metadata={
                "total_frames": total_frames,
                "sampled_frames": len(pages),
                "start_frame": start_frame,
                "end_frame": end_frame,
                "fps": round(fps, 4),
                "step": step,
                "roi": list(self.roi) if self.roi is not None else None,
            },
        )
        self.last_result = doc
        self.last_total_lines = doc.total_lines

        outputs: dict[str, Path] = {"store": self.result_store.store_path}
        if self.save_sidecars and pages and not stopped:
            for key, suffix in (
                ("csv", f"{stem}_ocr.csv"),
                ("srt", f"{stem}_ocr.srt"),
                ("json", f"{stem}_ocr.json"),
                ("markdown", f"{stem}_ocr.md"),
            ):
                target = self.results_folder / suffix
                export_ocr_result(doc, target, fmt=key)
                outputs[key] = target
        self.last_output_paths = outputs
        return f"OCR completed: {len(pages)} frame(s), {doc.total_lines} text line(s)."


def _filter_lines_by_roi(
    lines: Sequence[OCRLine],
    roi: tuple[int, int, int, int] | None,
) -> list[OCRLine]:
    if roi is None:
        return list(lines)
    rx1, ry1, rx2, ry2 = (float(v) for v in roi)
    filtered: list[OCRLine] = []
    for line in lines:
        x0, y0, x1, y1 = (float(v) for v in line.bbox)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            filtered.append(line)
    return filtered


class OcriaPdfProcessor(BasePdfPageProcessor):
    """Multi-page PDF OCR processor compatible with Annolid's GUI ``Pred`` pipeline.

    Subclasses :class:`annolid.services.frame_results.BasePdfPageProcessor` to
    extract born-digital text (with pixel-accurate bounding boxes scaled to
    ``dpi``) and run ``llamaindex/OCRia-nano-1`` on scanned pages (or every page
    when ``mode="ocr_only"`` / ``mode="hybrid"``), persisting per-page LabelMe
    annotations into ``<pdf_stem>/<pdf_stem>_annotations.ndjson`` via O(1)
    non-destructive merges and exporting companion ``_ocr.{md,json,csv}``
    reports.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        *,
        results_folder: str | Path | None = None,
        dpi: int = 200,
        mode: OCRPdfMode = "auto",
        min_digital_chars: int = 20,
        roi: str | Sequence[int | float] | None = None,
        options: OCROptions | None = None,
        label_mode: OCRLabelMode = "fixed",
        label_prefix: str = "ocr_text",
        shape_type: OCRShapeType = "polygon",
        persist_json: bool = False,
        replace_existing_ocr: bool = True,
        save_sidecars: bool = True,
        engine: OcriaNanoOnnxEngine | None = None,
    ) -> None:
        mode_norm = str(mode or "auto").strip().lower()
        if mode_norm not in {"auto", "ocr_only", "hybrid"}:
            raise ValueError(
                f"Unsupported PDF OCR mode {mode!r}; choose 'auto', 'ocr_only', or 'hybrid'."
            )
        self.mode: OCRPdfMode = mode_norm  # type: ignore[assignment]
        self.min_digital_chars = max(0, int(min_digital_chars))
        self.replace_existing_ocr = bool(replace_existing_ocr)
        super().__init__(
            pdf_path,
            results_folder=results_folder,
            dpi=dpi,
            persist_json=persist_json,
            merge_existing=True,
            replace_predicate=(
                _is_ocr_shape_record if self.replace_existing_ocr else None
            ),
            progress_label="OCR PDF page",
        )
        self.options = options or OCROptions()
        self.roi = parse_roi(roi) if roi is not None else self.options.roi
        self.label_mode: OCRLabelMode = label_mode
        self.label_prefix = str(label_prefix or "ocr_text")
        self.shape_type: OCRShapeType = shape_type
        self.save_sidecars = bool(save_sidecars)
        self._engine = engine
        self._pages: list[OCRPageResult] = []
        self.last_result: OCRDocumentResult | None = None
        self.last_total_lines: int = 0
        self.last_ocr_pages: int = 0
        self.last_digital_pages: int = 0

    def empty_range_message(self) -> str:
        self.last_total_lines = 0
        self.last_ocr_pages = 0
        self.last_digital_pages = 0
        return "No PDF pages selected for OCR."

    def on_start(
        self,
        *,
        start_frame: int,
        end_frame: int,
        step: int,
        total_pages: int,
        dpi: int,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        del start_frame, end_frame, step, total_pages, dpi, progress_callback
        self._pages = []
        self.last_ocr_pages = 0
        self.last_digital_pages = 0

    def _get_engine(
        self, progress_callback: ProgressCallback | None = None
    ) -> OcriaNanoOnnxEngine:
        if self._engine is None:
            self._engine = get_cached_ocria_engine(
                self.options, progress_callback=progress_callback
            )
        return self._engine

    def infer_page(
        self,
        fitz_page: Any,
        *,
        page_index: int,
        page_number: int,
        total_pages: int,
        dpi: int,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[FramePredictionOutput, int, int]:
        del total_pages
        scale = float(dpi) / 72.0
        rect = fitz_page.rect
        pw = max(1, int(round(float(rect.width) * scale)))
        ph = max(1, int(round(float(rect.height) * scale)))

        digital_lines: list[OCRLine] = []
        digital_chars = 0
        if self.mode in {"auto", "hybrid"}:
            digital_lines = _filter_lines_by_roi(
                _extract_fitz_digital_lines(fitz_page, scale=scale),
                self.roi,
            )
            digital_chars = sum(
                len("".join(line.text.split())) for line in digital_lines
            )

        page_result: OCRPageResult
        if self.mode == "auto" and digital_chars >= self.min_digital_chars:
            self.last_digital_pages += 1
            t0 = time.perf_counter()
            tables: tuple[Any, ...] = ()
            layout_blocks: tuple[Any, ...] = ()
            page_backend = "pymupdf-text"
            page_meta: dict[str, Any] = {"dpi": dpi, "mode": self.mode}
            if self.options.enable_layout and digital_lines:
                active_engine = self._get_engine(progress_callback)
                layout_net = getattr(active_engine, "_layout_net", None)
                if layout_net is not None:
                    rgb_digital = _render_fitz_page_rgb(fitz_page, dpi=dpi)
                    pw, ph = int(rgb_digital.shape[1]), int(rgb_digital.shape[0])
                    digital_lines, tables, layout_blocks = layout_net.analyze(
                        rgb_digital, digital_lines, dpi=float(dpi)
                    )
                    page_backend = "pymupdf-text+layoutnet"
                    page_meta["layout_enabled"] = True
            lines_tuple = tuple(digital_lines)
            page_md = (
                format_layout_as_markdown(lines_tuple, tables, layout_blocks)
                if (tables or layout_blocks)
                else format_lines_as_markdown(lines_tuple)
            )
            page_result = OCRPageResult(
                source_type="pdf_page",
                source_path=str(self.pdf_path),
                page_index=page_number,
                frame_index=page_index,
                width=pw,
                height=ph,
                lines=lines_tuple,
                text=format_lines_as_text(lines_tuple),
                markdown=page_md,
                backend=page_backend,
                model_id=OCRIA_NANO_MODEL_ID,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
                used_ocr=False,
                tables=tables,
                layout_blocks=layout_blocks,
                metadata=page_meta,
            )
        else:
            active_engine = self._get_engine(progress_callback)
            rgb = _render_fitz_page_rgb(fitz_page, dpi=dpi)
            pw, ph = int(rgb.shape[1]), int(rgb.shape[0])
            will_merge_hybrid = (
                self.mode == "hybrid" and digital_chars >= self.min_digital_chars
            )
            ocr_page = _recognize_page_with_optional_layout(
                active_engine,
                rgb,
                source_type="pdf_page",
                source_path=str(self.pdf_path),
                page_index=page_number,
                frame_index=page_index,
                tiling=self.options.enable_tiling,
                roi=self.roi,
                enable_layout=(False if will_merge_hybrid else None),
                metadata={"dpi": dpi, "mode": self.mode},
            )
            if self.mode == "hybrid" and digital_chars >= self.min_digital_chars:
                merged: list[OCRLine] = list(digital_lines)
                for oline in ocr_page.lines:
                    ox0, oy0, ox1, oy1 = oline.bbox
                    oarea = max(1.0, (ox1 - ox0) * (oy1 - oy0))
                    overlaps_digital = any(
                        max(0.0, min(ox1, dl.bbox[2]) - max(ox0, dl.bbox[0]))
                        * max(0.0, min(oy1, dl.bbox[3]) - max(oy0, dl.bbox[1]))
                        >= 0.3 * oarea
                        for dl in digital_lines
                    )
                    if not overlaps_digital:
                        merged.append(oline)
                tables_h: tuple[Any, ...] = ()
                blocks_h: tuple[Any, ...] = ()
                meta_h: dict[str, Any] = {"dpi": dpi, "mode": self.mode}
                layout_net = getattr(active_engine, "_layout_net", None)
                if self.options.enable_layout and layout_net is not None and merged:
                    merged, tables_h, blocks_h = layout_net.analyze(
                        rgb, merged, dpi=float(dpi)
                    )
                    meta_h["layout_enabled"] = True
                merged_tuple = tuple(merged)
                hybrid_md = (
                    format_layout_as_markdown(merged_tuple, tables_h, blocks_h)
                    if (tables_h or blocks_h)
                    else format_lines_as_markdown(merged_tuple)
                )
                self.last_digital_pages += 1
                self.last_ocr_pages += 1
                page_result = OCRPageResult(
                    source_type="pdf_page",
                    source_path=str(self.pdf_path),
                    page_index=page_number,
                    frame_index=page_index,
                    width=pw,
                    height=ph,
                    lines=merged_tuple,
                    text=format_lines_as_text(merged_tuple),
                    markdown=hybrid_md,
                    backend=(
                        "pymupdf+ocria-nano-onnx+layoutnet"
                        if meta_h.get("layout_enabled")
                        else "pymupdf+ocria-nano-onnx"
                    ),
                    model_id=OCRIA_NANO_MODEL_ID,
                    duration_ms=ocr_page.duration_ms,
                    used_ocr=True,
                    tables=tables_h,
                    layout_blocks=blocks_h,
                    metadata=meta_h,
                )
            else:
                self.last_ocr_pages += 1
                page_result = ocr_page

        shapes = lines_to_labelme_shapes(
            page_result.lines,
            label_mode=self.label_mode,
            label_prefix=self.label_prefix,
            shape_type=self.shape_type,
            min_confidence=float(self.options.min_confidence or 0.0),
            model_id=page_result.model_id,
        )
        ocr_meta = {
            "model_id": page_result.model_id,
            "backend": page_result.backend,
            "page_index": page_number,
            "dpi": dpi,
            "used_ocr": bool(page_result.used_ocr),
            "text": page_result.text,
            "markdown": page_result.markdown,
            "mean_confidence": round(page_result.mean_confidence, 4),
        }
        return (
            FramePredictionOutput(
                shapes=shapes,
                caption=page_result.text.strip() or None,
                other_data={"ocr": ocr_meta},
                payload=page_result,
            ),
            pw,
            ph,
        )

    def on_page_saved(
        self,
        page_index: int,
        output: FramePredictionOutput,
        saved_payload: dict[str, Any] | None,
    ) -> None:
        del page_index, saved_payload
        if isinstance(output.payload, OCRPageResult):
            self._pages.append(output.payload)

    def on_complete(
        self,
        *,
        processed_pages: int,
        total_shapes: int,
        start_frame: int,
        end_frame: int,
        step: int,
        total_pages: int,
        dpi: int,
        stopped: bool,
    ) -> str | None:
        del processed_pages, total_shapes
        pages = list(self._pages)
        stem = _safe_output_stem(self.results_folder.name, fallback="document")
        used_layout = any(bool(p.metadata.get("layout_enabled")) for p in pages)
        backend_label = (
            "ocria-nano-onnx"
            if self.last_ocr_pages > 0 and self.last_digital_pages == 0
            else (
                "pymupdf+ocria-nano-onnx" if self.last_ocr_pages > 0 else "pymupdf-text"
            )
        )
        if used_layout:
            backend_label = f"{backend_label}+layoutnet"
        doc = OCRDocumentResult(
            source_type="pdf",
            source_path=str(self.pdf_path),
            pages=tuple(pages),
            text=_join_pages_text(pages),
            markdown=_join_pages_markdown(pages),
            backend=backend_label,
            model_id=OCRIA_NANO_MODEL_ID,
            metadata={
                "total_pages": total_pages,
                "processed_pages": len(pages),
                "ocr_pages": self.last_ocr_pages,
                "digital_pages": self.last_digital_pages,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "step": step,
                "dpi": dpi,
                "mode": self.mode,
                "roi": list(self.roi) if self.roi is not None else None,
                "layout_enabled": used_layout,
            },
        )
        self.last_result = doc
        self.last_total_lines = doc.total_lines

        outputs: dict[str, Path] = {"store": self.result_store.store_path}
        if self.save_sidecars and pages and not stopped:
            for key, suffix in (
                ("csv", f"{stem}_ocr.csv"),
                ("json", f"{stem}_ocr.json"),
                ("markdown", f"{stem}_ocr.md"),
            ):
                target = self.results_folder / suffix
                export_ocr_result(doc, target, fmt=key)
                outputs[key] = target
        self.last_output_paths = outputs
        return (
            f"PDF OCR completed: {len(pages)} page(s) "
            f"({self.last_ocr_pages} OCR, {self.last_digital_pages} digital), "
            f"{doc.total_lines} text line(s)."
        )


__all__ = [
    "IMAGE_EXTENSIONS",
    "PDF_EXTENSIONS",
    "VIDEO_EXTENSIONS",
    "OcriaPdfProcessor",
    "OcriaVideoProcessor",
    "build_ocr_cli_command",
    "default_ocria_model_dir",
    "download_ocria_nano_models",
    "export_ocr_result",
    "ocr_image",
    "ocr_images",
    "ocr_path",
    "ocr_pdf",
    "ocr_status",
    "ocr_video",
]
