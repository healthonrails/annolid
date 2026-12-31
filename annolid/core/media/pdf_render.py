"""Shared PyMuPDF import and PDF page RGB rendering helpers."""

from __future__ import annotations

import importlib.util
from typing import Any


def is_pymupdf_available() -> bool:
    """Return True when PyMuPDF is importable (preferring ``pymupdf`` over ``fitz``)."""
    for mod_name in ("pymupdf", "fitz"):
        try:
            if importlib.util.find_spec(mod_name) is not None:
                return True
        except (ImportError, ModuleNotFoundError, ValueError):
            continue
    return False


def import_pymupdf(*, required: bool = True, error_message: str = "") -> Any | None:
    """Lazily import PyMuPDF via ``import pymupdf`` without triggering deprecated ``fitz`` warnings.

    Falls back to ``import fitz`` only when ``pymupdf`` is unavailable (e.g. legacy
    PyMuPDF < 1.24 installations).
    """
    try:
        import pymupdf  # type: ignore[import-not-found]

        return pymupdf
    except ImportError as pymupdf_exc:
        try:
            import fitz  # type: ignore[import-not-found]

            return fitz
        except ImportError:
            if required:
                raise ImportError(
                    error_message
                    or (
                        "PyMuPDF (pymupdf) is required. "
                        'Install it with `pip install "annolid[pdf]"`.'
                    )
                ) from pymupdf_exc
            return None


def render_pdf_page_rgb(page: Any, *, dpi: int = 200) -> Any:
    """Render a PyMuPDF ``page`` to a contiguous ``H x W x 3`` RGB ``uint8`` array.

    Explicitly requests ``colorspace=pymupdf.csRGB`` and ``alpha=False`` so CMYK,
    grayscale, and alpha-bearing PDF pages always produce 3-channel RGB output.
    Falls back gracefully when PyMuPDF is unavailable (e.g. mocked page in tests)
    or when ``get_pixmap`` rejects ``colorspace``.
    """
    import numpy as np

    render_dpi = int(dpi) if int(dpi or 0) > 0 else 200
    pymupdf_mod = import_pymupdf(required=False)
    colorspace = (
        getattr(pymupdf_mod, "csRGB", None) if pymupdf_mod is not None else None
    )

    if colorspace is not None:
        try:
            pix = page.get_pixmap(
                dpi=render_dpi,
                colorspace=colorspace,
                alpha=False,
            )
        except TypeError:
            pix = page.get_pixmap(dpi=render_dpi, alpha=False)
    else:
        pix = page.get_pixmap(dpi=render_dpi, alpha=False)

    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        int(pix.height),
        int(pix.width),
        int(pix.n),
    )
    if int(pix.n) == 1:
        return np.ascontiguousarray(np.repeat(arr, 3, axis=2))
    if int(pix.n) == 4:
        return np.ascontiguousarray(arr[:, :, :3])
    return np.ascontiguousarray(arr.copy())


__all__ = ["import_pymupdf", "is_pymupdf_available", "render_pdf_page_rgb"]
