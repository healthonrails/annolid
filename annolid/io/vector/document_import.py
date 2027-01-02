from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import logging
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

from .svg_import import ImportedVectorDocument, import_svg_document, import_svg_string

logger = logging.getLogger(__name__)

_GENERIC_LABEL_PREFIXES = ("path", "shape", "layer")
_MAX_PDF_LIKE_CACHE_ENTRIES = 8
_MAX_EXPORTED_SVG_BYTES = 50 * 1024 * 1024
_PDF_LIKE_CACHE_LOCK = threading.Lock()
_PDF_LIKE_CACHE: OrderedDict[
    str,
    tuple[
        tuple[int, int],
        str,
        list[dict[str, object]],
        tuple[float, float, float, float] | None,
        tuple[float, float, float, float] | None,
    ],
] = OrderedDict()
_PDF_META_CACHE: OrderedDict[
    str,
    tuple[
        tuple[int, int],
        tuple[float, float, float, float] | None,
        tuple[float, float, float, float] | None,
        list[dict[str, object]],
    ],
] = OrderedDict()


def _pdf_cache_key(path: Path) -> str:
    try:
        return str(path.expanduser().resolve())
    except OSError:
        return str(path.expanduser())


def _pdf_cache_get(path: Path):
    signature = _path_signature(path)
    if signature is None:
        return None
    cache_key = _pdf_cache_key(path)
    raw_key = str(path.expanduser())
    with _PDF_LIKE_CACHE_LOCK:
        for key in (cache_key, raw_key):
            cached = _PDF_LIKE_CACHE.get(key)
            if cached is not None and cached[0] == signature:
                _PDF_LIKE_CACHE.move_to_end(key)
                if len(cached) == 4:
                    return (cached[0], cached[1], cached[2], cached[3], None)
                return cached
    return None


def _pdf_cache_put(
    path: Path,
    signature: tuple[int, int],
    svg_text: str,
    text_items: list[dict[str, object]],
    page_box: tuple[float, float, float, float] | None,
    art_box: tuple[float, float, float, float] | None,
) -> None:
    cache_key = _pdf_cache_key(path)
    with _PDF_LIKE_CACHE_LOCK:
        _PDF_LIKE_CACHE[cache_key] = (
            signature,
            svg_text,
            list(text_items),
            page_box,
            art_box,
        )
        _PDF_LIKE_CACHE.move_to_end(cache_key)
        while len(_PDF_LIKE_CACHE) > _MAX_PDF_LIKE_CACHE_ENTRIES:
            _PDF_LIKE_CACHE.popitem(last=False)


def _load_fitz():
    from annolid.core.media.pdf_render import import_pymupdf

    return import_pymupdf(required=False)


def _looks_like_generic_label(value: str | None) -> bool:
    text = str(value or "").strip()
    if not text:
        return True
    lowered = text.lower()
    return any(lowered.startswith(prefix) for prefix in _GENERIC_LABEL_PREFIXES)


def _polygon_contains_point(
    points: list[tuple[float, float]],
    x: float,
    y: float,
) -> bool:
    if len(points) < 3:
        return False
    inside = False
    j = len(points) - 1
    for i, (xi, yi) in enumerate(points):
        xj, yj = points[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < ((xj - xi) * (y - yi) / (yj - yi)) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _shape_bounds(
    points: list[tuple[float, float]],
) -> tuple[float, float, float, float] | None:
    if not points:
        return None
    xs = [float(px) for px, _ in points]
    ys = [float(py) for _, py in points]
    return min(xs), min(ys), max(xs), max(ys)


def _distance_to_bounds(
    bounds: tuple[float, float, float, float],
    x: float,
    y: float,
) -> float:
    min_x, min_y, max_x, max_y = bounds
    dx = 0.0 if min_x <= x <= max_x else min(abs(x - min_x), abs(x - max_x))
    dy = 0.0 if min_y <= y <= max_y else min(abs(y - min_y), abs(y - max_y))
    return float((dx * dx + dy * dy) ** 0.5)


def _extract_pdf_metadata_single_open(
    path: Path,
) -> tuple[
    tuple[float, float, float, float] | None,
    tuple[float, float, float, float] | None,
    list[dict[str, object]],
]:
    cached = _pdf_cache_get(path)
    if cached is not None:
        return cached[3], cached[4], list(cached[2])

    signature = _path_signature(path)
    cache_key = _pdf_cache_key(path)
    if signature is not None:
        with _PDF_LIKE_CACHE_LOCK:
            meta_cached = _PDF_META_CACHE.get(cache_key)
            if meta_cached is not None and meta_cached[0] == signature:
                _PDF_META_CACHE.move_to_end(cache_key)
                return meta_cached[1], meta_cached[2], list(meta_cached[3])

    fitz = _load_fitz()
    if fitz is None:
        return None, None, []

    try:
        document = fitz.open(path)
    except Exception:
        logger.debug(
            "Failed opening PDF-like document for metadata: %s", path, exc_info=True
        )
        return None, None, []
    try:
        if document.page_count < 1:
            return None, None, []
        page = document.load_page(0)
        bound_fn = getattr(page, "bound", None)
        rect = getattr(page, "rect", None) or (
            bound_fn() if callable(bound_fn) else None
        )
        page_box = (
            (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            if rect is not None
            else None
        )
        art_box = _extract_pdf_art_box_from_page(page)
        text_items = _extract_pdf_text_labels_from_page(page)
        if signature is not None:
            with _PDF_LIKE_CACHE_LOCK:
                _PDF_META_CACHE[cache_key] = (
                    signature,
                    page_box,
                    art_box,
                    list(text_items),
                )
                _PDF_META_CACHE.move_to_end(cache_key)
                while len(_PDF_META_CACHE) > _MAX_PDF_LIKE_CACHE_ENTRIES:
                    _PDF_META_CACHE.popitem(last=False)
        return page_box, art_box, text_items
    finally:
        document.close()


def _extract_pdf_text_labels(path: Path) -> list[dict[str, object]]:
    cached = _pdf_cache_get(path)
    if cached is not None:
        return list(cached[2])
    _page_box, _art_box, text_items = _extract_pdf_metadata_single_open(path)
    return text_items


def _extract_pdf_page_box(path: Path) -> tuple[float, float, float, float] | None:
    cached = _pdf_cache_get(path)
    if cached is not None:
        return cached[3]
    page_box, _art_box, _text_items = _extract_pdf_metadata_single_open(path)
    return page_box


def _extract_pdf_art_box_from_page(
    page,
) -> tuple[float, float, float, float] | None:
    rect = getattr(page, "artbox", None) or None
    if rect is None:
        return None
    return (
        float(rect.x0),
        float(rect.y0),
        float(rect.x1),
        float(rect.y1),
    )


def _extract_pdf_art_box(path: Path) -> tuple[float, float, float, float] | None:
    cached = _pdf_cache_get(path)
    if cached is not None:
        return cached[4]
    _page_box, art_box, _text_items = _extract_pdf_metadata_single_open(path)
    return art_box


def _path_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return int(stat.st_mtime_ns), int(stat.st_size)


def _extract_pdf_text_labels_from_page(
    page,
) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    # Prefer line/span extraction because Illustrator/PDF labels often split
    # poorly in "words" mode (single-character fragments).
    text_dict = page.get_text("dict")
    blocks = list(text_dict.get("blocks") or []) if isinstance(text_dict, dict) else []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        if int(block.get("type", 0) or 0) != 0:
            continue
        for line in list(block.get("lines") or []):
            spans = list((line or {}).get("spans") or [])
            if not spans:
                continue
            parts = []
            x0 = y0 = x1 = y1 = None
            for span in spans:
                text = str((span or {}).get("text") or "").strip()
                if not text:
                    continue
                parts.append(text)
                bbox = list((span or {}).get("bbox") or [])
                if len(bbox) >= 4:
                    sx0, sy0, sx1, sy1 = map(float, bbox[:4])
                    x0 = sx0 if x0 is None else min(x0, sx0)
                    y0 = sy0 if y0 is None else min(y0, sy0)
                    x1 = sx1 if x1 is None else max(x1, sx1)
                    y1 = sy1 if y1 is None else max(y1, sy1)
            merged = " ".join(part for part in parts if part).strip()
            if not merged or x0 is None or y0 is None or x1 is None or y1 is None:
                continue
            items.append(
                {
                    "text": merged,
                    "center": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                    "bbox": (x0, y0, x1, y1),
                }
            )
    if items:
        return items

    for word in page.get_text("words"):
        if len(word) < 5:
            continue
        x0, y0, x1, y1, text = word[:5]
        text = str(text or "").strip()
        if not text:
            continue
        items.append(
            {
                "text": text,
                "center": (
                    (float(x0) + float(x1)) / 2.0,
                    (float(y0) + float(y1)) / 2.0,
                ),
                "bbox": (float(x0), float(y0), float(x1), float(y1)),
            }
        )
    return items


def _pdf_like_to_svg_and_labels_with_pymupdf(
    path: Path,
) -> tuple[
    str,
    list[dict[str, object]],
    tuple[float, float, float, float] | None,
]:
    pymupdf_mod = _load_fitz()
    if pymupdf_mod is None:
        raise ModuleNotFoundError("No module named 'pymupdf'")

    document = pymupdf_mod.open(path)
    try:
        if document.page_count < 1:
            raise ValueError(f"Vector document has no pages: {path}")
        page = document.load_page(0)
        svg_text = str(page.get_svg_image())
        text_items = _extract_pdf_text_labels_from_page(page)
        rect = getattr(page, "rect", None) or page.bound()
        page_box = (
            (
                float(rect.x0),
                float(rect.y0),
                float(rect.x1),
                float(rect.y1),
            )
            if rect is not None
            else None
        )
        art_box = _extract_pdf_art_box_from_page(page)
        signature = _path_signature(path)
        if signature is not None:
            _pdf_cache_put(path, signature, svg_text, text_items, page_box, art_box)
        return svg_text, text_items, page_box
    finally:
        document.close()


def _assign_text_labels_to_shapes(
    vector_document: ImportedVectorDocument,
    text_items: list[dict[str, object]],
) -> ImportedVectorDocument:
    if not text_items or not vector_document.shapes:
        return vector_document
    shapes = list(vector_document.shapes)
    candidate_meta: list[
        tuple[int, object, tuple[float, float, float, float], float, float, float]
    ] = []
    for index, shape in enumerate(shapes):
        if shape.kind == "text" or not shape.points:
            continue
        bounds = _shape_bounds(shape.points)
        if bounds is None:
            continue
        width = max(1.0, bounds[2] - bounds[0])
        height = max(1.0, bounds[3] - bounds[1])
        candidate_meta.append((index, shape, bounds, width, height, width * height))
    if not candidate_meta:
        return vector_document
    document_area = None
    if vector_document.view_box and len(vector_document.view_box) == 4:
        document_area = max(
            1.0, float(vector_document.view_box[2]) * float(vector_document.view_box[3])
        )
    elif vector_document.width and vector_document.height:
        document_area = max(
            1.0, float(vector_document.width) * float(vector_document.height)
        )

    assignments: dict[int, list[str]] = {}
    for text_item in text_items:
        text = str(text_item.get("text") or "").strip()
        center = tuple(text_item.get("center") or ())
        if not text or len(center) != 2:
            continue
        cx, cy = float(center[0]), float(center[1])
        containing: list[tuple[float, int]] = []
        nearby: list[tuple[float, int]] = []
        for index, shape, bounds, width, height, area in candidate_meta:
            min_x, min_y, max_x, max_y = bounds
            if (
                shape.kind == "polygon"
                and min_x <= cx <= max_x
                and min_y <= cy <= max_y
                and _polygon_contains_point(shape.points, cx, cy)
            ):
                containing.append((area, index))
                continue
            distance = _distance_to_bounds(bounds, cx, cy)
            threshold = max(12.0, min(width, height) * 0.35)
            if distance <= threshold:
                normalized = distance / max(1.0, min(width, height))
                nearby.append((normalized, index))
        chosen_index = None
        if containing:
            if document_area is not None:
                bounded = [
                    item for item in containing if item[0] <= document_area * 0.30
                ]
                if bounded:
                    containing = bounded
            containing.sort(key=lambda item: item[0])
            chosen_index = containing[0][1]
        elif nearby:
            nearby.sort(key=lambda item: item[0])
            chosen_index = nearby[0][1]
        if chosen_index is not None:
            assignments.setdefault(chosen_index, []).append(text)

    if not assignments:
        return vector_document

    updated_shapes = list(shapes)
    for index, labels in assignments.items():
        shape = updated_shapes[index]
        merged_label = "/".join(
            part for part in [str(item).strip() for item in labels] if part
        )
        if not merged_label:
            continue
        chosen_label = (
            merged_label
            if _looks_like_generic_label(shape.label)
            else str(shape.label or "").strip()
        )
        updated_shapes[index] = replace(shape, label=chosen_label, text=merged_label)
    return replace(vector_document, shapes=updated_shapes)


def _looks_like_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(5) == b"%PDF-"
    except OSError:
        return False


def _pdf_to_svg_text_with_pymupdf(path: Path) -> str:
    svg_text, _, _ = _pdf_like_to_svg_and_labels_with_pymupdf(path)
    return svg_text


def _pdf_to_svg_text_with_inkscape(path: Path) -> str:
    inkscape = shutil.which("inkscape")
    if not inkscape:
        raise RuntimeError("Inkscape is not available")
    resolved_src = path.expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="annolid_vector_") as tmpdir:
        output_path = Path(tmpdir) / "export.svg"
        command = [
            inkscape,
            str(resolved_src),
            "--export-type=svg",
            f"--export-filename={output_path}",
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if completed.returncode != 0 or not output_path.exists():
            stderr = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(
                stderr or f"Failed to convert vector document with Inkscape: {path}"
            )
        if output_path.stat().st_size > _MAX_EXPORTED_SVG_BYTES:
            raise ValueError(
                f"Converted SVG exceeds {_MAX_EXPORTED_SVG_BYTES} byte safety limit: {path}"
            )
        return output_path.read_text(encoding="utf-8")


def _pdf_like_to_svg_text(path: Path) -> str:
    errors: list[str] = []
    for converter in (_pdf_to_svg_text_with_pymupdf, _pdf_to_svg_text_with_inkscape):
        try:
            return converter(path)
        except Exception as exc:
            errors.append(str(exc))
    joined = "; ".join(item for item in errors if item)
    raise RuntimeError(
        "Could not convert PDF-compatible vector document to SVG. "
        "Install PyMuPDF or Inkscape. "
        f"Details: {joined}"
    )


def import_vector_document(path: str | Path) -> ImportedVectorDocument:
    resolved = Path(path).expanduser()
    suffix = resolved.suffix.lower()
    if suffix == ".svg":
        return import_svg_document(resolved)
    if suffix in {".pdf", ".ai"}:
        if suffix == ".ai" and not _looks_like_pdf(resolved):
            raise ValueError(
                "This Illustrator file is not PDF-compatible. Export it as SVG or save it with PDF compatibility enabled."
            )
        svg_text = _pdf_like_to_svg_text(resolved)
        document = import_svg_string(svg_text, source_path=str(resolved))
        page_box = _extract_pdf_page_box(resolved)
        art_box = _extract_pdf_art_box(resolved)
        document = replace(
            document,
            source_kind="ai" if suffix == ".ai" else "pdf",
            page_box=list(page_box) if page_box is not None else None,
            art_box=list(art_box) if art_box is not None else None,
        )
        text_items = _extract_pdf_text_labels(resolved)
        return _assign_text_labels_to_shapes(document, text_items)
    raise ValueError(f"Unsupported vector import format: {resolved.suffix}")
