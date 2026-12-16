"""Shared publication-grade Matplotlib styling and formatting utilities for Annolid paper scripts."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Tuple

# Okabe-Ito colorblind-safe publication palette
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#475569",
    "gray": "#94A3B8",
    "dark": "#0F172A",
    "light": "#F8FAFC",
}


def ensure_mpl_config_dir(prefix: str = "mpl_annolid") -> Path:
    """Configure a writable, cross-platform MPLCONFIGDIR before importing matplotlib."""
    uid_fn = getattr(os, "getuid", None)
    tag = str(uid_fn()) if callable(uid_fn) else str(os.getpid())
    target = Path(
        os.environ.get("MPLCONFIGDIR")
        or (Path(tempfile.gettempdir()) / f"{prefix}_{tag}")
    )
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(target))
    return target


def apply_pub_style(
    *,
    font_size: float = 7.6,
    title_size: float = 8.3,
    label_size: float = 7.6,
    tick_size: float = 7.0,
    legend_size: float = 6.8,
    dpi: int = 300,
) -> None:
    """Apply consistent DejaVu Sans, Type-42 vector PDF/PS, and clean-spine rcParams."""
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": float(font_size),
            "axes.titlesize": float(title_size),
            "axes.titleweight": "bold",
            "axes.labelsize": float(label_size),
            "xtick.labelsize": float(tick_size),
            "ytick.labelsize": float(tick_size),
            "legend.fontsize": float(legend_size),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#334155",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 160,
            "savefig.dpi": int(dpi),
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def fmt_p(p: float, round_fn: Any) -> str:
    """Format a p-value with mantissa carry-over protection (never emits '10.0e-5')."""
    fp = float(p)
    if not math.isfinite(fp) or fp < 0.0:
        raise ValueError(f"p-value must be finite and >= 0, got {p!r}")
    if fp == 0.0:
        return "0"
    if fp < 1e-3:
        exp = int(math.floor(math.log10(abs(fp))))
        mant = fp / (10.0**exp)
        ms = round_fn(mant, 1)
        if ms == "10.0":
            ms = "1.0"
            exp += 1
        return f"{ms}e{exp}"
    if fp < 0.01:
        return round_fn(fp, 4)
    return round_fn(fp, 3)


def p_stars(p: float) -> str:
    """Return conventional significance stars for a p-value."""
    fp = float(p)
    if fp < 0.001:
        return "***"
    if fp < 0.01:
        return "**"
    if fp < 0.05:
        return "*"
    return "n.s."


def save_pdf_png(
    fig: Any,
    out_dir: Path,
    stem: str,
    *,
    png_dpi: int = 300,
    bbox_inches: str | None = "tight",
) -> Tuple[Path, Path]:
    """Save a figure as both vector PDF and raster PNG and close it cleanly."""
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    save_kw: Dict[str, Any] = {}
    if bbox_inches is not None:
        save_kw["bbox_inches"] = bbox_inches
    fig.savefig(pdf_path, **save_kw)
    fig.savefig(png_path, dpi=int(png_dpi), **save_kw)
    plt.close(fig)
    return pdf_path, png_path
