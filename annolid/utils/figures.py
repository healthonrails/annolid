from __future__ import annotations

import argparse
import logging
from pathlib import Path
import re

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_DIGIT_GROUP_RE = re.compile(r"(\d+)")


def create_figure_from_images(
    folder: str | Path,
    rows: int = 2,
    cols: int = 3,
    output_file: str | Path | None = None,
    dpi: int = 300,
    *,
    show: bool = False,
) -> Path:
    """Create and save a grid figure composed of evenly sampled PNG images.

    Args:
        folder: Directory containing PNG images.
        rows: Number of rows in the grid (must be >= 1).
        cols: Number of columns in the grid (must be >= 1).
        output_file: Output image path. Defaults to ``<folder_name>_figure.png``.
        dpi: Output DPI (must be >= 1).
        show: When True, display the figure interactively via ``plt.show()``.

    Returns:
        Path to the saved figure file.
    """
    rows_int = int(rows)
    cols_int = int(cols)
    dpi_int = int(dpi)
    if rows_int < 1 or cols_int < 1:
        raise ValueError(
            f"rows and cols must be >= 1, got rows={rows!r}, cols={cols!r}."
        )
    if dpi_int < 1:
        raise ValueError(f"dpi must be >= 1, got {dpi!r}.")

    folder_path = Path(folder)
    if not folder_path.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {folder_path}")

    image_files = sorted(
        p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() == ".png"
    )
    total_files = len(image_files)
    if total_files == 0:
        raise ValueError("No PNG files found in the specified folder.")

    grid_size = rows_int * cols_int
    if total_files > grid_size:
        indices = np.linspace(0, total_files - 1, grid_size, dtype=int)
        sampled_files = [image_files[int(i)] for i in indices]
    else:
        sampled_files = image_files

    loaded_images: list[np.ndarray] = []
    for img_path in sampled_files:
        with Image.open(img_path) as img:
            loaded_images.append(np.asarray(img))

    import matplotlib.pyplot as plt

    output_path = (
        Path(output_file)
        if output_file is not None
        else Path(f"{folder_path.resolve().name}_figure.png")
    )
    if output_path.parent and str(output_path.parent) not in ("", "."):
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, raw_axes = plt.subplots(
        rows_int, cols_int, figsize=(15, 10), constrained_layout=True
    )
    try:
        axes = np.atleast_1d(raw_axes).ravel()
        for idx, (ax, img_arr, img_path) in enumerate(
            zip(axes, loaded_images, sampled_files)
        ):
            ax.imshow(img_arr)
            ax.axis("off")

            digit_groups = _DIGIT_GROUP_RE.findall(img_path.name)
            if digit_groups:
                frame_number = str(int(digit_groups[-1]))
                panel_label = f"Frame: {frame_number}"
            else:
                panel_label = f"({chr(97 + (idx % 26))})"

            ax.text(
                0.02,
                0.98,
                panel_label,
                transform=ax.transAxes,
                fontsize=12,
                fontweight="bold",
                color="white",
                verticalalignment="top",
                bbox={"facecolor": "black", "edgecolor": "none", "pad": 3},
            )

        for ax in axes[len(loaded_images) :]:
            ax.axis("off")

        fig.savefig(output_path, dpi=dpi_int)
        if show:
            plt.show()
    finally:
        plt.close(fig)

    logger.info(
        "Figure saved as %s (total PNG files found: %d)", output_path, total_files
    )
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Create a figure from evenly sampled PNG images in a folder."
    )
    parser.add_argument("folder", help="Folder containing PNG images.")
    parser.add_argument(
        "--rows", type=int, default=2, help="Number of rows in the grid (default: 2)."
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=3,
        help="Number of columns in the grid (default: 3).",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output filename for the figure."
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="DPI for the output figure (default: 300)."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the generated figure in an interactive window.",
    )

    args = parser.parse_args(argv)
    out = create_figure_from_images(
        args.folder,
        args.rows,
        args.cols,
        args.output,
        args.dpi,
        show=bool(args.show),
    )
    print(f"Figure saved as {out}")


if __name__ == "__main__":
    main()
