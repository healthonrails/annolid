"""MOTChallenge CSV conversion and py-motmetrics evaluation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

__all__ = [
    "convert_annolid_tracking_csv_to_mot",
    "extract_digits",
    "mot_metrics_enhanced_calculator",
]

logger = logging.getLogger(__name__)


def extract_digits(s: str) -> str:
    """Extract contiguous trailing ASCII digits from ``s`` (empty string if none)."""
    text = str(s)
    i = len(text) - 1
    while i >= 0 and text[i].isdigit():
        i -= 1
    return text[i + 1 :]


def _resolve_mot_object_id(instance_name: Any, tracking_id: Any) -> int:
    """Derive a numeric MOT object ID safely from ``instance_name`` or ``tracking_id``."""
    digits = extract_digits(str(instance_name or ""))
    if digits:
        return int(digits)
    if tracking_id is not None:
        tid_str = str(tracking_id).strip()
        if tid_str:
            try:
                return int(float(tid_str))
            except ValueError:
                tid_digits = extract_digits(tid_str)
                if tid_digits:
                    return int(tid_digits)
    return -1


def convert_annolid_tracking_csv_to_mot(
    input_filename: str | Path,
    output_filename: str | Path | None = None,
) -> Path:
    """Convert an Annolid tracking CSV to MOTChallenge 10-column CSV format."""
    import pandas as pd

    in_path = Path(input_filename)
    out_path = (
        Path(output_filename)
        if output_filename is not None
        else in_path.with_name(f"{in_path.stem}_mot.csv")
    )

    df = pd.read_csv(in_path)
    output_rows = []
    for _index, row in df.iterrows():
        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])
        object_id = _resolve_mot_object_id(
            row.get("instance_name", ""), row.get("tracking_id")
        )
        output_rows.append(
            [
                row["frame_number"],
                object_id,
                x1,
                y1,
                x2 - x1,
                y2 - y1,
                row["class_score"],
                -1,
                -1,
                -1,
            ]
        )

    output_df = pd.DataFrame(
        output_rows,
        columns=[
            "frame number",
            "object id",
            "bb_left",
            "bb_top",
            "bb_width",
            "bb_height",
            "confidence",
            "x",
            "y",
            "z",
        ],
    )
    output_df.to_csv(out_path, index=False)
    return out_path


def mot_metrics_enhanced_calculator(
    gt_source: str | Path,
    t_source: str | Path,
) -> str:
    """Compute and return a formatted MOTChallenge metrics summary via ``motmetrics``."""
    import motmetrics as mm
    import numpy as np

    gt = np.atleast_2d(np.loadtxt(str(gt_source), delimiter=",", skiprows=1))
    t = np.atleast_2d(np.loadtxt(str(t_source), delimiter=",", skiprows=1))

    acc = mm.MOTAccumulator(auto_id=True)
    max_frame = int(gt[:, 0].max()) if gt.size else 0
    for frame in range(1, max_frame + 1):
        gt_dets = gt[gt[:, 0] == frame, 1:6]
        t_dets = t[t[:, 0] == frame, 1:6]
        cost = mm.distances.iou_matrix(gt_dets[:, 1:], t_dets[:, 1:], max_iou=0.5)
        acc.update(
            gt_dets[:, 0].astype(int).tolist(),
            t_dets[:, 0].astype(int).tolist(),
            cost,
        )

    mh = mm.metrics.create()
    summary = mh.compute(
        acc,
        metrics=[
            "num_frames",
            "idf1",
            "idp",
            "idr",
            "recall",
            "precision",
            "num_objects",
            "mostly_tracked",
            "partially_tracked",
            "mostly_lost",
            "num_false_positives",
            "num_misses",
            "num_switches",
            "num_fragmentations",
            "mota",
            "motp",
        ],
        name="acc",
    )
    rendered = mm.io.render_summary(
        summary,
        namemap={
            "idf1": "IDF1",
            "idp": "IDP",
            "idr": "IDR",
            "recall": "Rcll",
            "precision": "Prcn",
            "num_objects": "GT",
            "mostly_tracked": "MT",
            "partially_tracked": "PT",
            "mostly_lost": "ML",
            "num_false_positives": "FP",
            "num_misses": "FN",
            "num_switches": "IDsw",
            "num_fragmentations": "FM",
            "mota": "MOTA",
            "motp": "MOTP",
        },
    )
    logger.info("\n%s", rendered)
    return str(rendered)
