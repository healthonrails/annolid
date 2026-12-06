#!/usr/bin/env python3
"""Reproducible 5-experiment publication benchmark:
3D Mouse Atlas Registration (ANTs SyN+) & Compact MousePartMorphNet v2
vs. Supervised Body-Part Segmentation Training.

Delegates directly to :func:`annolid.segmentation.body_part_benchmark.run_body_part_paper_benchmark`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from annolid.segmentation.body_part_benchmark import run_body_part_paper_benchmark

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THREEJS_DIR = REPO_ROOT / "output" / "two_mice_body_part_eval"
DEFAULT_TRAIN_DATASET_DIR = (
    REPO_ROOT / "output" / "sim2real_mouse083_pose" / "dataset_v3_bodyparts"
)
DEFAULT_OUT_DIR = REPO_ROOT / "output" / "mouse_3d_body_part_paper_benchmark"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the publication-grade benchmark comparing 3D Mouse Atlas SyN+ "
            "and MousePartMorphNet v2 against supervised body-part segmentation training."
        )
    )
    parser.add_argument(
        "--threejs-dir",
        type=Path,
        default=DEFAULT_THREEJS_DIR,
        help="Path to output/two_mice_body_part_eval (falls back to synthetic suite if absent).",
    )
    parser.add_argument(
        "--train-dataset-dir",
        type=Path,
        default=DEFAULT_TRAIN_DATASET_DIR,
        help="Path to clip-disjoint dataset_v3_bodyparts supervised training/val directory.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for JSON/CSV/Markdown/LaTeX tables and PDF/PNG figures.",
    )
    parser.add_argument("--device", default="cpu", help="cpu | mps | cuda | auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a fast reduced-epoch smoke pass for rapid verification.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip matplotlib PDF/PNG figure generation.",
    )
    args = parser.parse_args(argv)

    run_body_part_paper_benchmark(
        threejs_dir=args.threejs_dir,
        train_dataset_dir=args.train_dataset_dir,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        quick=bool(args.quick),
        render_figures=not bool(args.no_figures),
        verbose=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
