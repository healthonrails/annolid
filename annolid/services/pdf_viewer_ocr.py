"""PyMuPDF-free OCRia-nano-1 assistance service for the embedded PDF.js viewer.

Runs OCRia-nano-1 directly on rendered PDF.js page images (PNG/JPEG data URLs,
raw image bytes, or RGB arrays), converts detected lines and CTC-aligned word
bounding boxes into viewport-independent normalized ``[0, 1]`` coordinates, and
persists per-document OCR page caches atomically on disk.

All heavy/optional dependencies (``onnxruntime``, ``cv2`` via ``ocr_service``)
are imported lazily inside functions so lean GUI installs remain unaffected.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import re
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.logger import logger

OCR_CACHE_SCHEMA_VERSION = 1
MAX_OCR_DATA_URL_BYTES = 20 * 1024 * 1024
MAX_OCR_IMAGE_PIXELS = 25_000_000
MAX_CACHED_OCR_PAGES = 256

_DATA_URL_RE = re.compile(
    r"^data:image/(?:png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_VIEWER_OCR_LOCK = threading.Lock()


def _clamp01(value: float) -> float:
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def _normalize_bbox(
    bbox: tuple[float, float, float, float] | list[float],
    width: int,
    height: int,
) -> list[float] | None:
    w = max(1.0, float(width or 0))
    h = max(1.0, float(height or 0))
    if len(bbox) < 4:
        return None
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    nx0 = _clamp01(min(x1, x2) / w)
    ny0 = _clamp01(min(y1, y2) / h)
    nx1 = _clamp01(max(x1, x2) / w)
    ny1 = _clamp01(max(y1, y2) / h)
    if nx1 <= nx0 or ny1 <= ny0:
        return None
    return [round(nx0, 6), round(ny0, 6), round(nx1, 6), round(ny1, 6)]


def _fallback_word_boxes(
    line_text: str,
    line_bbox_norm: list[float],
) -> list[dict[str, Any]]:
    """Build character-weighted word boxes when CTC word boxes are unavailable."""
    text = str(line_text or "").strip()
    if not text:
        return []
    tokens = [tok for tok in text.split() if tok]
    if not tokens:
        return []
    if len(tokens) == 1:
        return [{"text": tokens[0], "bbox": list(line_bbox_norm)}]

    nx0, ny0, nx1, ny1 = line_bbox_norm
    span_w = max(1e-6, nx1 - nx0)
    # Allocate proportional width including single inter-word space gaps.
    total_units = sum(max(1, len(tok)) for tok in tokens) + (len(tokens) - 1) * 0.55
    cursor = 0.0
    words_out: list[dict[str, Any]] = []
    for idx, tok in enumerate(tokens):
        w_units = float(max(1, len(tok)))
        wx0 = nx0 + span_w * (cursor / total_units)
        wx1 = nx0 + span_w * ((cursor + w_units) / total_units)
        cursor += w_units + 0.55
        if idx == len(tokens) - 1:
            wx1 = nx1
        if wx1 > wx0:
            words_out.append(
                {
                    "text": tok,
                    "bbox": [
                        round(_clamp01(wx0), 6),
                        round(ny0, 6),
                        round(_clamp01(wx1), 6),
                        round(ny1, 6),
                    ],
                }
            )
    return words_out


def decode_canvas_data_url_rgb(data_url: str) -> np.ndarray:
    """Decode a PDF.js ``canvas.toDataURL`` PNG/JPEG payload safely in memory."""
    raw_str = str(data_url or "").strip()
    if not raw_str:
        raise ValueError("Empty OCR image data URL.")
    if len(raw_str) > int(MAX_OCR_DATA_URL_BYTES * 1.45):
        raise ValueError(
            f"OCR image payload exceeds maximum allowed size ({MAX_OCR_DATA_URL_BYTES} bytes)."
        )
    match = _DATA_URL_RE.match(raw_str)
    if not match:
        raise ValueError(
            "Unsupported OCR image format; expected a base64 PNG, JPEG, or WebP data URL."
        )
    try:
        image_bytes = base64.b64decode(match.group(1), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Malformed base64 OCR image payload.") from exc

    if not image_bytes:
        raise ValueError("Decoded OCR image payload is empty.")
    if len(image_bytes) > MAX_OCR_DATA_URL_BYTES:
        raise ValueError(
            f"Decoded OCR image exceeds maximum size ({MAX_OCR_DATA_URL_BYTES} bytes)."
        )

    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(image_bytes)) as img:
        w, h = img.size
        if w <= 0 or h <= 0 or (int(w) * int(h)) > MAX_OCR_IMAGE_PIXELS:
            raise ValueError(
                f"OCR image dimensions {w}x{h} exceed safety limit ({MAX_OCR_IMAGE_PIXELS} pixels)."
            )
        img = ImageOps.exif_transpose(img)
        rgb = img.convert("RGB")
        return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))


def _line_block_id_map(result: Any) -> dict[int, int]:
    """Map OCR line index -> layout block id when LayoutNet blocks are present."""
    mapping: dict[int, int] = {}
    blocks = getattr(result, "layout_blocks", ()) or ()
    for block_idx, block in enumerate(blocks):
        line_indices = getattr(block, "line_indices", ()) or ()
        for line_idx in line_indices:
            try:
                mapping[int(line_idx)] = int(block_idx)
            except (TypeError, ValueError):
                continue
    return mapping


def ocr_result_to_viewer_payload(
    result: Any,
    *,
    page_num: int,
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Convert an ``OCRPageResult`` into a normalized ``[0, 1]`` PDF.js OCR payload."""
    width = max(1, int(getattr(result, "width", 0) or 1))
    height = max(1, int(getattr(result, "height", 0) or 1))
    block_ids = _line_block_id_map(result)

    lines_out: list[dict[str, Any]] = []
    word_count = 0
    for line_idx, line in enumerate(getattr(result, "lines", ()) or ()):
        text = str(getattr(line, "text", "") or "").strip()
        if not text:
            continue
        bbox_norm = _normalize_bbox(getattr(line, "bbox", ()), width, height)
        if bbox_norm is None:
            continue

        words_out: list[dict[str, Any]] = []
        raw_words = getattr(line, "words", ()) or ()
        for word in raw_words:
            w_text = str(getattr(word, "text", "") or "").strip()
            if not w_text:
                continue
            w_bbox = _normalize_bbox(getattr(word, "bbox", ()), width, height)
            if w_bbox is None:
                continue
            words_out.append({"text": w_text, "bbox": w_bbox})

        if not words_out:
            words_out = _fallback_word_boxes(text, bbox_norm)

        word_count += len(words_out)
        entry: dict[str, Any] = {
            "lineId": len(lines_out),
            "text": text,
            "bbox": bbox_norm,
            "words": words_out,
            "script": str(getattr(line, "script", "latin") or "latin"),
            "confidence": round(float(getattr(line, "confidence", 0.0) or 0.0), 4),
        }
        if line_idx in block_ids:
            entry["blockId"] = block_ids[line_idx]
        layout_cls = str(getattr(line, "layout_class", "") or "").strip()
        if layout_cls:
            entry["layoutClass"] = layout_cls
        lines_out.append(entry)

    mean_conf = float(getattr(result, "mean_confidence", 0.0) or 0.0)
    return {
        "schemaVersion": OCR_CACHE_SCHEMA_VERSION,
        "pageNum": int(page_num),
        "source": str(getattr(result, "model_id", "") or "ocria-nano-1"),
        "backend": str(getattr(result, "backend", "") or "ocria-nano-onnx"),
        "coordSpace": "normalized",
        "replaceExisting": bool(replace_existing),
        "meanConfidence": round(mean_conf, 4),
        "lineCount": len(lines_out),
        "wordCount": int(word_count),
        "lines": lines_out,
    }


def ocr_pdf_viewer_page(
    image_source: str | bytes | bytearray | np.ndarray,
    *,
    page_num: int,
    replace_existing: bool = True,
    enable_layout: bool = False,
    auto_download: bool = True,
    engine: Any = None,
    options: Any = None,
) -> dict[str, Any]:
    """Run OCRia-nano-1 on a rendered PDF.js page image and return normalized boxes."""
    if isinstance(image_source, str):
        rgb = decode_canvas_data_url_rgb(image_source)
    else:
        rgb = image_source

    from annolid.domain.ocr import OCROptions
    from annolid.services.ocr_service import get_cached_ocria_engine, ocr_image

    opts = (
        options
        if options is not None
        else OCROptions(
            backend="onnx",
            auto_download=bool(auto_download),
            split_gutters=True,
            enable_layout=bool(enable_layout),
        )
    )

    with _VIEWER_OCR_LOCK:
        active_engine = engine
        if active_engine is None:
            active_engine = get_cached_ocria_engine(opts)
        result = ocr_image(rgb, options=opts, engine=active_engine)

    return ocr_result_to_viewer_payload(
        result,
        page_num=int(page_num),
        replace_existing=replace_existing,
    )


def _pdf_fingerprint(pdf_path: Path) -> dict[str, Any]:
    try:
        st = pdf_path.stat()
        return {
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
        }
    except OSError:
        return {"size": 0, "mtime_ns": 0}


def pdf_ocr_cache_key(pdf_path: Path | str) -> str:
    try:
        resolved = str(Path(pdf_path).expanduser().resolve())
    except OSError:
        resolved = str(pdf_path)
    return hashlib.sha256(resolved.encode("utf-8", errors="ignore")).hexdigest()[:32]


def pdf_ocr_cache_path(
    pdf_path: Path | str,
    *,
    cache_dir: Optional[Path] = None,
    pdf_key: str = "",
) -> Path:
    base = (
        Path(cache_dir)
        if cache_dir is not None
        else (Path.home() / ".annolid" / "pdf_ocr_cache")
    )
    key = re.sub(r"[^a-fA-F0-9_-]", "", str(pdf_key or "")) or pdf_ocr_cache_key(
        pdf_path
    )
    return base / f"{key}.json"


def load_pdf_ocr_cache(
    pdf_path: Path | str,
    *,
    cache_dir: Optional[Path] = None,
    pdf_key: str = "",
) -> dict[int, dict[str, Any]]:
    """Load validated per-page OCR payloads for ``pdf_path`` if still current."""
    path = Path(pdf_path)
    cache_file = pdf_ocr_cache_path(path, cache_dir=cache_dir, pdf_key=pdf_key)
    if not cache_file.is_file():
        return {}
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("Ignoring unreadable PDF OCR cache %s: %s", cache_file, exc)
        return {}
    if not isinstance(raw, dict):
        return {}
    if int(raw.get("schemaVersion", 0) or 0) != OCR_CACHE_SCHEMA_VERSION:
        return {}
    current_fp = _pdf_fingerprint(path)
    saved_fp = raw.get("fingerprint")
    if not isinstance(saved_fp, dict):
        return {}
    if (
        int(saved_fp.get("size", -1)) != current_fp["size"]
        or int(saved_fp.get("mtime_ns", -1)) != current_fp["mtime_ns"]
    ):
        return {}
    pages_raw = raw.get("pages")
    if not isinstance(pages_raw, dict):
        return {}
    pages: dict[int, dict[str, Any]] = {}
    for key, payload in pages_raw.items():
        if not isinstance(payload, dict) or not isinstance(payload.get("lines"), list):
            continue
        try:
            page_num = int(key)
        except (TypeError, ValueError):
            continue
        if page_num > 0:
            pages[page_num] = dict(payload)
    return pages


def save_pdf_ocr_page_cache(
    pdf_path: Path | str,
    page_num: int,
    payload: Mapping[str, Any],
    *,
    cache_dir: Optional[Path] = None,
    pdf_key: str = "",
) -> Path:
    """Atomically merge and persist a single page's OCR payload for ``pdf_path``."""
    path = Path(pdf_path)
    cache_file = pdf_ocr_cache_path(path, cache_dir=cache_dir, pdf_key=pdf_key)
    existing = load_pdf_ocr_cache(path, cache_dir=cache_dir, pdf_key=pdf_key)
    existing[int(page_num)] = dict(payload)
    # Keep cache bounded for very large PDFs.
    if len(existing) > MAX_CACHED_OCR_PAGES:
        for stale_page in sorted(existing.keys())[:-MAX_CACHED_OCR_PAGES]:
            existing.pop(stale_page, None)
    document = {
        "schemaVersion": OCR_CACHE_SCHEMA_VERSION,
        "fingerprint": _pdf_fingerprint(path),
        "pages": {str(k): v for k, v in sorted(existing.items())},
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(cache_file, document, indent=None)
    return cache_file


__all__ = [
    "MAX_CACHED_OCR_PAGES",
    "MAX_OCR_DATA_URL_BYTES",
    "MAX_OCR_IMAGE_PIXELS",
    "OCR_CACHE_SCHEMA_VERSION",
    "decode_canvas_data_url_rgb",
    "load_pdf_ocr_cache",
    "ocr_pdf_viewer_page",
    "ocr_result_to_viewer_payload",
    "pdf_ocr_cache_key",
    "pdf_ocr_cache_path",
    "save_pdf_ocr_page_cache",
]
