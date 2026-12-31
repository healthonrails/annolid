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
DEFAULT_OCR_MAX_LONG_SIDE = 1800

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


def _xy_cut_order_normalized_boxes(
    boxes: list[list[float]],
    indices: list[int],
    *,
    depth: int = 0,
    max_depth: int = 8,
) -> list[int]:
    """Order normalized ``[x0, y0, x1, y1]`` boxes in multi-column reading order."""
    if len(indices) <= 1 or depth >= max_depth:
        return sorted(indices, key=lambda i: (boxes[i][1], boxes[i][0]))

    rx0 = min(boxes[i][0] for i in indices)
    rx1 = max(boxes[i][2] for i in indices)
    rw = max(1e-6, rx1 - rx0)

    spanning_thresh = rw * 0.62
    wide_idxs = [i for i in indices if (boxes[i][2] - boxes[i][0]) >= spanning_thresh]
    narrow_idxs = [i for i in indices if (boxes[i][2] - boxes[i][0]) < spanning_thresh]
    if wide_idxs and len(narrow_idxs) >= 2:
        wide_sorted = sorted(wide_idxs, key=lambda i: (boxes[i][1], boxes[i][0]))
        bands: list[tuple[str, list[int]]] = []
        remaining = list(narrow_idxs)
        for w_idx in wide_sorted:
            wy0, wy1 = boxes[w_idx][1], boxes[w_idx][3]
            wh = max(1e-6, wy1 - wy0)
            above: list[int] = []
            later: list[int] = []
            for n_idx in remaining:
                ny_mid = 0.5 * (boxes[n_idx][1] + boxes[n_idx][3])
                if ny_mid < wy0 + 0.25 * wh:
                    above.append(n_idx)
                else:
                    later.append(n_idx)
            if above:
                bands.append(("region", above))
            bands.append(("wide", [w_idx]))
            remaining = later
        if remaining:
            bands.append(("region", remaining))
        if len(bands) > 1:
            out: list[int] = []
            for kind, members in bands:
                if kind == "wide" or len(members) <= 1:
                    out.extend(members)
                else:
                    out.extend(
                        _xy_cut_order_normalized_boxes(
                            boxes, members, depth=depth + 1, max_depth=max_depth
                        )
                    )
            return out

    min_gutter = max(0.014 * rw, 0.012)
    inset_cap = 0.008 * rw
    x_intervals: list[tuple[float, float, int]] = []
    for i in indices:
        bx0, _, bx1, _ = boxes[i]
        bw = max(0.0, bx1 - bx0)
        inset = min(bw * 0.04, inset_cap)
        x_intervals.append((bx0 + inset, max(bx0 + inset, bx1 - inset), i))
    x_intervals.sort(key=lambda item: (item[0], item[1]))
    clusters: list[tuple[float, float, list[int]]] = []
    for x0, x1, idx in x_intervals:
        if not clusters or (x0 - clusters[-1][1]) >= min_gutter:
            clusters.append((x0, x1, [idx]))
        else:
            px0, px1, members = clusters[-1]
            members.append(idx)
            clusters[-1] = (px0, max(px1, x1), members)

    if len(clusters) >= 2:
        spans_y = [
            (min(boxes[i][1] for i in grp), max(boxes[i][3] for i in grp))
            for _, _, grp in clusters
        ]
        overlap_y = any(
            min(spans_y[a][1], spans_y[b][1]) - max(spans_y[a][0], spans_y[b][0]) > 0.0
            for a in range(len(spans_y))
            for b in range(a + 1, len(spans_y))
        )
        if overlap_y:
            out_cols: list[int] = []
            for _, _, grp in clusters:
                out_cols.extend(
                    _xy_cut_order_normalized_boxes(
                        boxes, grp, depth=depth + 1, max_depth=max_depth
                    )
                )
            return out_cols

    return sorted(indices, key=lambda i: (boxes[i][1], boxes[i][0]))


def _infer_geometric_blocks(
    lines_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Infer multi-column paragraph blocks from normalized line boxes when LayoutNet is absent."""
    if not lines_entries:
        return []
    boxes = [entry["bbox"] for entry in lines_entries]
    order = _xy_cut_order_normalized_boxes(boxes, list(range(len(lines_entries))))
    heights = sorted(max(1e-4, b[3] - b[1]) for b in boxes)
    med_h = heights[len(heights) // 2] if heights else 0.015

    blocks: list[dict[str, Any]] = []
    cur_indices: list[int] = []
    cur_bbox = [0.0, 0.0, 0.0, 0.0]
    last_bbox = [0.0, 0.0, 0.0, 0.0]

    def _flush() -> None:
        if not cur_indices:
            return
        blocks.append(
            {
                "blockId": len(blocks),
                "layoutClass": str(
                    lines_entries[cur_indices[0]].get("layoutClass") or "Text"
                ),
                "bbox": [round(v, 6) for v in cur_bbox],
                "lineIndices": list(cur_indices),
            }
        )

    for idx in order:
        b = boxes[idx]
        if not cur_indices:
            cur_indices = [idx]
            cur_bbox = list(b)
            last_bbox = list(b)
            continue
        gap_y = b[1] - last_bbox[3]
        h_prev = max(1e-4, last_bbox[3] - last_bbox[1])
        h_cur = max(1e-4, b[3] - b[1])
        ov_x = min(b[2], cur_bbox[2]) - max(b[0], cur_bbox[0])
        min_w = max(1e-4, min(b[2] - b[0], cur_bbox[2] - cur_bbox[0]))
        same_col = (ov_x / min_w) >= 0.25
        scale_jump = (h_cur >= h_prev * 1.4) or (h_prev >= h_cur * 1.4)
        cls_prev = str(lines_entries[cur_indices[-1]].get("layoutClass") or "")
        cls_cur = str(lines_entries[idx].get("layoutClass") or "")
        cls_changed = bool(cls_prev and cls_cur and cls_prev != cls_cur)

        if (
            not same_col
            or gap_y < -0.5 * min(h_prev, h_cur)
            or gap_y > max(med_h * 1.15, h_prev * 1.05)
            or scale_jump
            or cls_changed
        ):
            _flush()
            cur_indices = [idx]
            cur_bbox = list(b)
            last_bbox = list(b)
        else:
            cur_indices.append(idx)
            cur_bbox = [
                min(cur_bbox[0], b[0]),
                min(cur_bbox[1], b[1]),
                max(cur_bbox[2], b[2]),
                max(cur_bbox[3], b[3]),
            ]
            last_bbox = list(b)
    _flush()
    return blocks


def _resize_rgb_for_fast_ocr(
    rgb: np.ndarray, *, max_long_side: int = DEFAULT_OCR_MAX_LONG_SIDE
) -> np.ndarray:
    """Downscale oversized page images cleanly before ONNX OCR (boxes stay normalized)."""
    limit = int(max_long_side or 0)
    if limit <= 0 or rgb.ndim < 2:
        return rgb
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    longest = max(h, w)
    if longest <= limit:
        return rgb
    scale = float(limit) / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    try:
        import cv2

        return np.ascontiguousarray(
            cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        )
    except Exception:
        from PIL import Image

        with Image.fromarray(rgb) as pil_img:
            resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


def ocr_result_to_viewer_payload(
    result: Any,
    *,
    page_num: int,
    replace_existing: bool = True,
) -> dict[str, Any]:
    """Convert an ``OCRPageResult`` into a reading-ordered normalized ``[0, 1]`` payload."""
    width = max(1, int(getattr(result, "width", 0) or 1))
    height = max(1, int(getattr(result, "height", 0) or 1))
    raw_lines = list(getattr(result, "lines", ()) or ())
    raw_blocks = list(getattr(result, "layout_blocks", ()) or ())

    # Normalize each valid OCR line first, keyed by original index.
    indexed_entries: dict[int, dict[str, Any]] = {}
    for line_idx, line in enumerate(raw_lines):
        text = str(getattr(line, "text", "") or "").strip()
        if not text:
            continue
        bbox_norm = _normalize_bbox(getattr(line, "bbox", ()), width, height)
        if bbox_norm is None:
            continue

        words_out: list[dict[str, Any]] = []
        for word in getattr(line, "words", ()) or ():
            w_text = str(getattr(word, "text", "") or "").strip()
            if not w_text:
                continue
            w_bbox = _normalize_bbox(getattr(word, "bbox", ()), width, height)
            if w_bbox is None:
                continue
            words_out.append({"text": w_text, "bbox": w_bbox})

        if not words_out:
            words_out = _fallback_word_boxes(text, bbox_norm)

        entry: dict[str, Any] = {
            "lineId": line_idx,
            "text": text,
            "bbox": bbox_norm,
            "words": words_out,
            "script": str(getattr(line, "script", "latin") or "latin"),
            "confidence": round(float(getattr(line, "confidence", 0.0) or 0.0), 4),
        }
        layout_cls = str(getattr(line, "layout_class", "") or "").strip()
        if layout_cls:
            entry["layoutClass"] = layout_cls
        indexed_entries[line_idx] = entry

    lines_out: list[dict[str, Any]] = []
    layout_blocks_out: list[dict[str, Any]] = []
    word_count = 0

    if raw_blocks:
        # Order LayoutNet blocks in true multi-column academic reading order.
        normalized_blocks: list[tuple[dict[str, Any], list[int]]] = []
        for blk in raw_blocks:
            blk_bbox = _normalize_bbox(getattr(blk, "bbox", ()), width, height)
            member_orig = [
                int(li)
                for li in (getattr(blk, "line_indices", ()) or ())
                if int(li) in indexed_entries
            ]
            if not member_orig:
                continue
            if blk_bbox is None:
                xs0 = [indexed_entries[i]["bbox"][0] for i in member_orig]
                ys0 = [indexed_entries[i]["bbox"][1] for i in member_orig]
                xs1 = [indexed_entries[i]["bbox"][2] for i in member_orig]
                ys1 = [indexed_entries[i]["bbox"][3] for i in member_orig]
                blk_bbox = [min(xs0), min(ys0), max(xs1), max(ys1)]
            cls_name = str(getattr(blk, "layout_class", "") or "Text").strip() or "Text"
            normalized_blocks.append(
                ({"layoutClass": cls_name, "bbox": blk_bbox}, member_orig)
            )

        headers = [
            x for x in normalized_blocks if x[0]["layoutClass"].lower() == "pageheader"
        ]
        footers = [
            x for x in normalized_blocks if x[0]["layoutClass"].lower() == "pagefooter"
        ]
        footnotes = [
            x for x in normalized_blocks if x[0]["layoutClass"].lower() == "footnote"
        ]
        body = [
            x
            for x in normalized_blocks
            if x[0]["layoutClass"].lower()
            not in {"pageheader", "pagefooter", "footnote"}
        ]
        headers.sort(key=lambda x: (x[0]["bbox"][1], x[0]["bbox"][0]))
        footers.sort(key=lambda x: (x[0]["bbox"][1], x[0]["bbox"][0]))
        if len(body) > 1:
            body_boxes = [x[0]["bbox"] for x in body]
            order_b = _xy_cut_order_normalized_boxes(body_boxes, list(range(len(body))))
            body = [body[i] for i in order_b]
        if len(footnotes) > 1:
            fn_boxes = [x[0]["bbox"] for x in footnotes]
            order_f = _xy_cut_order_normalized_boxes(
                fn_boxes, list(range(len(footnotes)))
            )
            footnotes = [footnotes[i] for i in order_f]

        ordered_blocks = [*headers, *body, *footnotes, *footers]
        seen_orig: set[int] = set()
        for blk_meta, member_orig in ordered_blocks:
            blk_id = len(layout_blocks_out)
            emitted_line_ids: list[int] = []
            # Sort lines inside the block top-to-bottom, left-to-right.
            member_sorted = sorted(
                member_orig,
                key=lambda i: (
                    indexed_entries[i]["bbox"][1],
                    indexed_entries[i]["bbox"][0],
                ),
            )
            for orig_i in member_sorted:
                if orig_i in seen_orig:
                    continue
                seen_orig.add(orig_i)
                entry = dict(indexed_entries[orig_i])
                entry["lineId"] = len(lines_out)
                entry["blockId"] = blk_id
                if not entry.get("layoutClass"):
                    entry["layoutClass"] = blk_meta["layoutClass"]
                emitted_line_ids.append(entry["lineId"])
                word_count += len(entry["words"])
                lines_out.append(entry)
            if emitted_line_ids:
                layout_blocks_out.append(
                    {
                        "blockId": blk_id,
                        "layoutClass": blk_meta["layoutClass"],
                        "bbox": blk_meta["bbox"],
                        "lineIds": emitted_line_ids,
                    }
                )

        # Append any lines not covered by a layout block in reading order.
        leftovers = [i for i in indexed_entries if i not in seen_orig]
        if leftovers:
            left_boxes = [indexed_entries[i]["bbox"] for i in leftovers]
            left_order = _xy_cut_order_normalized_boxes(
                left_boxes, list(range(len(leftovers)))
            )
            for pos in left_order:
                entry = dict(indexed_entries[leftovers[pos]])
                entry["lineId"] = len(lines_out)
                word_count += len(entry["words"])
                lines_out.append(entry)
    else:
        raw_list = list(indexed_entries.values())
        geo_blocks = _infer_geometric_blocks(raw_list)
        for blk in geo_blocks:
            blk_id = len(layout_blocks_out)
            emitted_line_ids = []
            for local_idx in blk["lineIndices"]:
                entry = dict(raw_list[local_idx])
                entry["lineId"] = len(lines_out)
                entry["blockId"] = blk_id
                if not entry.get("layoutClass"):
                    entry["layoutClass"] = blk["layoutClass"]
                emitted_line_ids.append(entry["lineId"])
                word_count += len(entry["words"])
                lines_out.append(entry)
            if emitted_line_ids:
                layout_blocks_out.append(
                    {
                        "blockId": blk_id,
                        "layoutClass": blk["layoutClass"],
                        "bbox": blk["bbox"],
                        "lineIds": emitted_line_ids,
                    }
                )

    mean_conf = float(getattr(result, "mean_confidence", 0.0) or 0.0)
    return {
        "schemaVersion": OCR_CACHE_SCHEMA_VERSION,
        "pageNum": int(page_num),
        "source": str(getattr(result, "model_id", "") or "ocria-nano-1"),
        "backend": str(getattr(result, "backend", "") or "ocria-nano-onnx"),
        "coordSpace": "normalized",
        "replaceExisting": bool(replace_existing),
        "hasLayoutBlocks": bool(layout_blocks_out),
        "meanConfidence": round(mean_conf, 4),
        "lineCount": len(lines_out),
        "wordCount": int(word_count),
        "layoutBlocks": layout_blocks_out,
        "lines": lines_out,
    }


def ocr_pdf_viewer_page(
    image_source: str | bytes | bytearray | np.ndarray,
    *,
    page_num: int,
    replace_existing: bool = True,
    enable_layout: bool = True,
    auto_download: bool = True,
    max_long_side: int = DEFAULT_OCR_MAX_LONG_SIDE,
    engine: Any = None,
    options: Any = None,
) -> dict[str, Any]:
    """Run OCRia-nano-1 (+ LayoutNet when available) on a PDF.js page image."""
    if isinstance(image_source, str):
        rgb = decode_canvas_data_url_rgb(image_source)
    else:
        rgb = image_source

    if isinstance(rgb, np.ndarray):
        rgb = _resize_rgb_for_fast_ocr(rgb, max_long_side=max_long_side)

    from annolid.domain.ocr import OCROptions
    from annolid.services.ocr_service import get_cached_ocria_engine, ocr_image

    want_layout = (
        bool(enable_layout) if options is None else bool(options.enable_layout)
    )
    opts = (
        options
        if options is not None
        else OCROptions(
            backend="onnx",
            auto_download=bool(auto_download),
            split_gutters=True,
            enable_layout=want_layout,
        )
    )

    with _VIEWER_OCR_LOCK:
        active_engine = engine
        if active_engine is None:
            try:
                active_engine = get_cached_ocria_engine(opts)
            except Exception as exc:
                if want_layout and options is None:
                    logger.debug(
                        "LayoutNet unavailable for PDF viewer OCR (%s); falling back to geometric multi-column layout.",
                        exc,
                    )
                    opts = OCROptions(
                        backend="onnx",
                        auto_download=bool(auto_download),
                        split_gutters=True,
                        enable_layout=False,
                    )
                    active_engine = get_cached_ocria_engine(opts)
                else:
                    raise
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
    "DEFAULT_OCR_MAX_LONG_SIDE",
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
