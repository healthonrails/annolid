"""Shared PDF page RGB rendering helper using PyMuPDF (``fitz``)."""

from __future__ import annotations

from typing import Any


def render_pdf_page_rgb(page: Any, *, dpi: int = 200) -> Any:
    """Render a PyMuPDF ``page`` to a contiguous ``H x W x 3`` RGB ``uint8`` array.

    Explicitly requests ``colorspace=fitz.csRGB`` and ``alpha=False`` so CMYK,
    grayscale, and alpha-bearing PDF pages always produce 3-channel RGB output.
    Falls back gracefully when ``fitz`` is unavailable (e.g. mocked page in tests)
    or when ``get_pixmap`` rejects ``colorspace``.
    """
    import numpy as np

    render_dpi = int(dpi) if int(dpi or 0) > 0 else 200
    try:
        import fitz  # type: ignore[import-not-found]

        colorspace = getattr(fitz, "csRGB", None)
    except Exception:
        colorspace = None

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


__all__ = ["render_pdf_page_rgb"]
