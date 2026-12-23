from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

from annolid.domain.pose_metrics import (
    default_oks_sigmas,
    oks_from_error,
)
from annolid.segmentation.dino_kpseg.cli_utils import normalize_device
from annolid.segmentation.dino_kpseg.data import (
    _image_to_label_path,
    _image_to_labelme_path,
    _labelme_keypoint_instances_from_payload,
    _parse_yolo_pose_line,
    build_extractor,
    merge_feature_layers,
)
from annolid.segmentation.dino_kpseg.dataset_resolution import resolve_pose_dataset
from annolid.segmentation.dino_kpseg.keypoints import (
    infer_left_right_pairs,
    symmetric_pairs_from_flip_idx,
)
from annolid.segmentation.dino_kpseg.model import checkpoint_unpack
from annolid.utils.annotation_store import load_labelme_json
from annolid.utils.safe_torch_load import safe_torch_load

_AP_OKS_THRESHOLDS: Tuple[float, ...] = tuple(0.50 + 0.05 * i for i in range(10))


def _average_precision(
    scores: Sequence[float],
    is_true_positive: Sequence[bool],
    *,
    num_gt: int,
) -> float:
    if num_gt <= 0:
        return 0.0
    n = len(scores)
    if n == 0:
        return 0.0

    order = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    tp = [1.0 if bool(is_true_positive[i]) else 0.0 for i in order]
    fp = [0.0 if bool(is_true_positive[i]) else 1.0 for i in order]

    tp_cum: List[float] = []
    fp_cum: List[float] = []
    t, f = 0.0, 0.0
    for i in range(n):
        t += tp[i]
        f += fp[i]
        tp_cum.append(t)
        fp_cum.append(f)

    recalls = [tpi / float(num_gt) for tpi in tp_cum]
    precisions = [tpi / max(1e-12, (tpi + fpi)) for tpi, fpi in zip(tp_cum, fp_cum)]

    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    ap = 0.0
    for i in range(1, len(mrec)):
        ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return float(ap)


@dataclass
class _KeypointStats:
    count: int = 0
    error_sum: float = 0.0
    pck_counts: Dict[float, int] = field(default_factory=dict)


class DinoKPSEGEvalAccumulator:
    def __init__(
        self,
        *,
        kpt_count: int,
        thresholds_px: Sequence[float],
        keypoint_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.kpt_count = int(kpt_count)
        thresholds = [float(t) for t in thresholds_px]
        self.thresholds_px = sorted(set(thresholds))
        if not self.thresholds_px:
            raise ValueError("thresholds_px must be non-empty")
        self.keypoint_names = list(keypoint_names) if keypoint_names else None

        self.images_total = 0
        self.images_used = 0
        self.instances_total = 0
        self.keypoints_visible_total = 0
        self.error_sum = 0.0
        self.errors_px: List[float] = []
        self.pck_counts = {thr: 0 for thr in self.thresholds_px}

        self.swap_pairs_total = 0
        self.swap_pairs_swapped = 0

        self.keypoint_stats: Dict[int, _KeypointStats] = {
            idx: _KeypointStats(pck_counts={thr: 0 for thr in self.thresholds_px})
            for idx in range(self.kpt_count)
        }

    def update(
        self,
        *,
        pred_xy: Sequence[Tuple[float, float]],
        gt_instances: Sequence[np.ndarray],
        image_hw: Tuple[int, int],
        lr_pairs: Sequence[Tuple[int, int]],
    ) -> None:
        self.images_total += 1
        if not gt_instances:
            return

        self.images_used += 1
        self.instances_total += int(len(gt_instances))

        height, width = int(image_hw[0]), int(image_hw[1])
        if width <= 0 or height <= 0:
            return

        # Optional left/right swap rate: only meaningful for single-instance images.
        if len(gt_instances) == 1 and lr_pairs:
            gt = gt_instances[0]
            swaps, total = _count_swaps(
                pred_xy=pred_xy,
                gt_xy=gt,
                image_hw=(height, width),
                lr_pairs=lr_pairs,
            )
            self.swap_pairs_total += total
            self.swap_pairs_swapped += swaps

        for kpt_idx in range(self.kpt_count):
            if kpt_idx >= len(pred_xy):
                continue
            candidates = _collect_gt_candidates(
                gt_instances,
                kpt_idx=kpt_idx,
                image_hw=(height, width),
            )
            if not candidates:
                continue

            pred = pred_xy[kpt_idx]
            err = _min_error_px(pred, candidates)
            if err is None:
                continue

            self.keypoints_visible_total += 1
            self.error_sum += float(err)
            self.errors_px.append(float(err))
            for thr in self.thresholds_px:
                if err <= thr:
                    self.pck_counts[thr] += 1

            kp_stats = self.keypoint_stats.get(kpt_idx)
            if kp_stats is None:
                continue
            kp_stats.count += 1
            kp_stats.error_sum += float(err)
            for thr in self.thresholds_px:
                if err <= thr:
                    kp_stats.pck_counts[thr] += 1

    def update_multi_instance(
        self,
        *,
        pred_instances_xy: Sequence[Sequence[Tuple[float, float]]],
        gt_instances: Sequence[np.ndarray],
        image_hw: Tuple[int, int],
        lr_pairs: Sequence[Tuple[int, int]],
    ) -> None:
        """Evaluate multiple predicted instances against GT instances via Hungarian assignment."""
        self.images_total += 1
        if not gt_instances:
            return
        self.images_used += 1
        self.instances_total += int(len(gt_instances))

        height, width = int(image_hw[0]), int(image_hw[1])
        if width <= 0 or height <= 0 or not pred_instances_xy:
            return

        n_gt = len(gt_instances)
        n_pred = len(pred_instances_xy)
        cost = np.full((n_gt, n_pred), 1e6, dtype=np.float64)
        for gi, gt in enumerate(gt_instances):
            for pi, pred_xy in enumerate(pred_instances_xy):
                dists: List[float] = []
                for kpt_idx in range(
                    min(self.kpt_count, len(pred_xy), int(gt.shape[0]))
                ):
                    cands = _collect_gt_candidates(
                        [gt], kpt_idx=kpt_idx, image_hw=(height, width)
                    )
                    if not cands:
                        continue
                    err = _min_error_px(pred_xy[kpt_idx], cands)
                    if err is not None:
                        dists.append(float(err))
                if dists:
                    cost[gi, pi] = float(np.mean(dists))

        try:
            from scipy.optimize import linear_sum_assignment

            row_ind, col_ind = linear_sum_assignment(cost)
            pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
        except Exception:
            used_p: set[int] = set()
            pairs = []
            for gi in range(n_gt):
                best_pi = int(np.argmin(cost[gi]))
                if best_pi not in used_p and cost[gi, best_pi] < 1e5:
                    used_p.add(best_pi)
                    pairs.append((gi, best_pi))

        for gi, pi in pairs:
            if cost[gi, pi] >= 1e5:
                continue
            gt = gt_instances[gi]
            pred_xy = pred_instances_xy[pi]
            if lr_pairs:
                swaps, total = _count_swaps(
                    pred_xy=pred_xy,
                    gt_xy=gt,
                    image_hw=(height, width),
                    lr_pairs=lr_pairs,
                )
                self.swap_pairs_total += total
                self.swap_pairs_swapped += swaps

            for kpt_idx in range(min(self.kpt_count, len(pred_xy))):
                cands = _collect_gt_candidates(
                    [gt], kpt_idx=kpt_idx, image_hw=(height, width)
                )
                if not cands:
                    continue
                err = _min_error_px(pred_xy[kpt_idx], cands)
                if err is None:
                    continue
                self.keypoints_visible_total += 1
                self.error_sum += float(err)
                self.errors_px.append(float(err))
                for thr in self.thresholds_px:
                    if err <= thr:
                        self.pck_counts[thr] += 1
                kp_stats = self.keypoint_stats.get(kpt_idx)
                if kp_stats is not None:
                    kp_stats.count += 1
                    kp_stats.error_sum += float(err)
                    for thr in self.thresholds_px:
                        if err <= thr:
                            kp_stats.pck_counts[thr] += 1

    def summary(self, *, include_per_keypoint: bool = False) -> Dict[str, object]:
        mean_error = None
        rmse_error = None
        median_error = None
        p90_error = None
        p95_error = None
        if self.keypoints_visible_total > 0:
            mean_error = self.error_sum / float(self.keypoints_visible_total)
        if self.errors_px:
            arr = np.asarray(self.errors_px, dtype=np.float64)
            rmse_error = float(np.sqrt(np.mean(arr * arr)))
            median_error = float(np.percentile(arr, 50))
            p90_error = float(np.percentile(arr, 90))
            p95_error = float(np.percentile(arr, 95))

        pck = {
            str(thr): (
                self.pck_counts[thr] / float(self.keypoints_visible_total)
                if self.keypoints_visible_total > 0
                else None
            )
            for thr in self.thresholds_px
        }

        swap_rate = None
        if self.swap_pairs_total > 0:
            swap_rate = self.swap_pairs_swapped / float(self.swap_pairs_total)

        payload: Dict[str, object] = {
            "images_total": self.images_total,
            "images_used": self.images_used,
            "instances_total": self.instances_total,
            "keypoints_visible_total": self.keypoints_visible_total,
            "thresholds_px": [float(v) for v in self.thresholds_px],
            "mean_error_px": mean_error,
            "rmse_px": rmse_error,
            "median_error_px": median_error,
            "p90_error_px": p90_error,
            "p95_error_px": p95_error,
            "pck": pck,
            "pck_counts": {
                str(thr): int(self.pck_counts[thr]) for thr in self.thresholds_px
            },
            "swap_pairs_total": self.swap_pairs_total,
            "swap_pairs_swapped": self.swap_pairs_swapped,
            "swap_rate": swap_rate,
        }

        if include_per_keypoint:
            kp_payload: Dict[str, object] = {}
            for idx in range(self.kpt_count):
                stats = self.keypoint_stats.get(idx)
                if stats is None or stats.count <= 0:
                    continue
                name = (
                    self.keypoint_names[idx]
                    if self.keypoint_names and idx < len(self.keypoint_names)
                    else f"kp_{idx}"
                )
                kp_payload[name] = {
                    "count": stats.count,
                    "mean_error_px": stats.error_sum / float(stats.count),
                    "pck": {
                        str(thr): stats.pck_counts[thr] / float(stats.count)
                        for thr in self.thresholds_px
                    },
                    "pck_counts": {
                        str(thr): int(stats.pck_counts[thr])
                        for thr in self.thresholds_px
                    },
                }
            payload["per_keypoint"] = kp_payload
        return payload


def _float_or_none(value: object) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if not np.isfinite(out):
        return None
    return out


def _format_float(value: Optional[float], *, precision: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.{int(precision)}f}"


def _format_threshold_label(threshold_px: float) -> str:
    v = float(threshold_px)
    if abs(v - round(v)) < 1e-9:
        return f"{int(round(v))}"
    return f"{v:g}"


def _wilson_interval(
    successes: int, total: int, *, z: float = 1.96
) -> Tuple[Optional[float], Optional[float]]:
    n = int(total)
    if n <= 0:
        return (None, None)
    k = max(0, min(int(successes), n))
    p = float(k) / float(n)
    z2 = float(z) ** 2
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    spread = (z / denom) * (
        (p * (1.0 - p) / float(n) + z2 / (4.0 * float(n) * float(n))) ** 0.5
    )
    return (max(0.0, center - spread), min(1.0, center + spread))


def _paper_markdown_table(*, rows: Sequence[Tuple[str, str, str]]) -> str:
    lines = [
        "| Metric | Value | 95% CI |",
        "|---|---:|---:|",
    ]
    for metric, value, ci in rows:
        lines.append(f"| {metric} | {value} | {ci} |")
    return "\n".join(lines)


def _paper_latex_table(*, rows: Sequence[Tuple[str, str, str]]) -> str:
    out = [
        "\\begin{tabular}{lcc}",
        "\\hline",
        "Metric & Value & 95\\% CI \\\\",
        "\\hline",
    ]
    for metric, value, ci in rows:
        metric_esc = str(metric).replace("_", "\\_")
        value_esc = str(value).replace("%", "\\%")
        ci_esc = str(ci).replace("%", "\\%")
        out.append(f"{metric_esc} & {value_esc} & {ci_esc} \\\\")
    out.extend(["\\hline", "\\end{tabular}"])
    return "\n".join(out)


def _paper_csv(*, row: Dict[str, object]) -> str:
    headers = list(row.keys())
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=headers)
    writer.writeheader()
    writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in headers})
    return stream.getvalue()


def build_paper_report(
    *,
    summary: Dict[str, object],
    dataset_name: str,
    model_name: str,
    split: str,
) -> Dict[str, object]:
    pck_raw = summary.get("pck") or {}
    pck_counts_raw = summary.get("pck_counts") or {}
    if not isinstance(pck_raw, dict):
        pck_raw = {}
    if not isinstance(pck_counts_raw, dict):
        pck_counts_raw = {}

    kpt_visible = int(summary.get("keypoints_visible_total") or 0)
    rows: List[Tuple[str, str, str]] = []

    mean_error = _float_or_none(summary.get("mean_error_px"))
    rows.append(("Mean Error (px)", _format_float(mean_error, precision=3), "NA"))

    swap_rate = _float_or_none(summary.get("swap_rate"))
    if swap_rate is not None:
        rows.append(("Swap Rate", _format_float(swap_rate, precision=4), "NA"))

    csv_row: Dict[str, object] = {
        "dataset": dataset_name,
        "split": split,
        "model": model_name,
        "images_total": int(summary.get("images_total") or 0),
        "images_used": int(summary.get("images_used") or 0),
        "instances_total": int(summary.get("instances_total") or 0),
        "keypoints_visible_total": int(kpt_visible),
        "mean_error_px": ("" if mean_error is None else f"{float(mean_error):.6f}"),
        "swap_rate": ("" if swap_rate is None else f"{float(swap_rate):.6f}"),
    }

    threshold_values: List[float] = []
    for key in pck_raw.keys():
        try:
            threshold_values.append(float(key))
        except Exception:
            continue
    threshold_values = sorted(set(threshold_values))
    for thr in threshold_values:
        key = str(float(thr))
        pck_val = _float_or_none(pck_raw.get(key))
        pck_count = int(pck_counts_raw.get(key) or 0)
        low, high = _wilson_interval(pck_count, kpt_visible)
        label = _format_threshold_label(thr)
        ci_text = (
            "NA"
            if low is None or high is None
            else f"[{float(low):.4f}, {float(high):.4f}]"
        )
        rows.append((f"PCK@{label}px", _format_float(pck_val, precision=4), ci_text))
        csv_row[f"pck@{label}px"] = "" if pck_val is None else f"{float(pck_val):.6f}"
        csv_row[f"pck@{label}px_ci95_low"] = "" if low is None else f"{float(low):.6f}"
        csv_row[f"pck@{label}px_ci95_high"] = (
            "" if high is None else f"{float(high):.6f}"
        )

    markdown = _paper_markdown_table(rows=rows)
    latex = _paper_latex_table(rows=rows)
    csv_text = _paper_csv(row=csv_row)
    generated_at = datetime.now(timezone.utc).isoformat()

    return {
        "metadata": {
            "dataset": str(dataset_name),
            "split": str(split),
            "model": str(model_name),
            "generated_at_utc": generated_at,
        },
        "summary": summary,
        "paper_table": {
            "rows": [
                {"metric": metric, "value": value, "ci95": ci}
                for metric, value, ci in rows
            ],
            "markdown": markdown,
            "latex": latex,
            "csv": csv_text,
        },
    }


def write_paper_report_files(
    *,
    report: Dict[str, object],
    report_dir: Path,
    base_name: str = "paper_metrics",
) -> Dict[str, str]:
    out_dir = Path(report_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = str(base_name or "paper_metrics").strip() or "paper_metrics"
    if (
        "\x00" in stem
        or "/" in stem
        or "\\" in stem
        or ".." in stem
        or stem in {".", ".."}
        or Path(stem).name != stem
    ):
        raise ValueError(
            f"Invalid paper report base_name {base_name!r}: "
            "must not contain path separators or traversal segments."
        )
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    csv_path = out_dir / f"{stem}.csv"
    tex_path = out_dir / f"{stem}.tex"
    for out_path in (json_path, md_path, csv_path, tex_path):
        resolved_out = out_path.resolve()
        try:
            resolved_out.relative_to(out_dir)
        except ValueError as exc:
            raise ValueError(
                f"Resolved paper report path {resolved_out} escapes report_dir {out_dir}."
            ) from exc

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    paper_table = report.get("paper_table") if isinstance(report, dict) else None
    if not isinstance(paper_table, dict):
        paper_table = {}
    md_path.write_text(str(paper_table.get("markdown") or ""), encoding="utf-8")
    csv_path.write_text(str(paper_table.get("csv") or ""), encoding="utf-8")
    tex_path.write_text(str(paper_table.get("latex") or ""), encoding="utf-8")
    return {
        "json": str(json_path),
        "markdown": str(md_path),
        "csv": str(csv_path),
        "latex": str(tex_path),
    }


def _collect_gt_candidates(
    gt_instances: Sequence[np.ndarray],
    *,
    kpt_idx: int,
    image_hw: Tuple[int, int],
) -> List[Tuple[float, float]]:
    height, width = int(image_hw[0]), int(image_hw[1])
    candidates: List[Tuple[float, float]] = []
    for kpts in gt_instances:
        if kpts.ndim != 2 or kpts.shape[1] < 2:
            continue
        if kpt_idx >= int(kpts.shape[0]):
            continue
        x_norm = float(kpts[kpt_idx, 0])
        y_norm = float(kpts[kpt_idx, 1])
        v = float(kpts[kpt_idx, 2]) if kpts.shape[1] >= 3 else 2.0
        if v <= 0:
            continue
        if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
            continue
        candidates.append((x_norm * float(width), y_norm * float(height)))
    return candidates


def _gt_instance_scale_px(
    gt_kpts: np.ndarray,
    *,
    image_hw: Tuple[int, int],
) -> Optional[float]:
    if gt_kpts.ndim != 2 or gt_kpts.shape[1] < 2:
        return None
    height, width = int(image_hw[0]), int(image_hw[1])
    xs: List[float] = []
    ys: List[float] = []
    for i in range(int(gt_kpts.shape[0])):
        x_norm = float(gt_kpts[i, 0])
        y_norm = float(gt_kpts[i, 1])
        v = float(gt_kpts[i, 2]) if gt_kpts.shape[1] >= 3 else 2.0
        if v <= 0:
            continue
        if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
            continue
        xs.append(float(x_norm) * float(width))
        ys.append(float(y_norm) * float(height))
    if len(xs) < 2 or len(ys) < 2:
        return None
    box_w = max(xs) - min(xs)
    box_h = max(ys) - min(ys)
    raw_area = float(box_w) * float(box_h)
    if raw_area > 0.0:
        return float(math.sqrt(max(1.0, raw_area)))
    return float(max(1.0, float(box_w), float(box_h)))


def _min_error_and_scale_px(
    pred_xy: Tuple[float, float],
    gt_instances: Sequence[np.ndarray],
    *,
    kpt_idx: int,
    image_hw: Tuple[int, int],
) -> Optional[Tuple[float, float]]:
    px, py = float(pred_xy[0]), float(pred_xy[1])
    height, width = int(image_hw[0]), int(image_hw[1])
    best_err: Optional[float] = None
    best_scale: Optional[float] = None

    for kpts in gt_instances:
        if kpts.ndim != 2 or kpts.shape[1] < 2:
            continue
        if int(kpt_idx) >= int(kpts.shape[0]):
            continue
        x_norm = float(kpts[int(kpt_idx), 0])
        y_norm = float(kpts[int(kpt_idx), 1])
        v = float(kpts[int(kpt_idx), 2]) if kpts.shape[1] >= 3 else 2.0
        if v <= 0:
            continue
        if not (0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
            continue
        gx = float(x_norm) * float(width)
        gy = float(y_norm) * float(height)
        err = float(((px - gx) ** 2 + (py - gy) ** 2) ** 0.5)
        scale = _gt_instance_scale_px(kpts, image_hw=image_hw)
        if scale is None:
            continue
        if best_err is None or err < best_err:
            best_err = float(err)
            best_scale = float(scale)

    if best_err is None or best_scale is None:
        return None
    return (float(best_err), float(best_scale))


def _min_error_px(
    pred_xy: Tuple[float, float],
    gt_candidates: Iterable[Tuple[float, float]],
) -> Optional[float]:
    px, py = float(pred_xy[0]), float(pred_xy[1])
    best = None
    for gx, gy in gt_candidates:
        dx = float(px) - float(gx)
        dy = float(py) - float(gy)
        dist = float((dx * dx + dy * dy) ** 0.5)
        if best is None or dist < best:
            best = dist
    return best


def _count_swaps(
    *,
    pred_xy: Sequence[Tuple[float, float]],
    gt_xy: np.ndarray,
    image_hw: Tuple[int, int],
    lr_pairs: Sequence[Tuple[int, int]],
) -> Tuple[int, int]:
    if gt_xy.ndim != 2 or gt_xy.shape[1] < 2:
        return (0, 0)
    height, width = int(image_hw[0]), int(image_hw[1])
    swaps = 0
    total = 0
    for li, ri in lr_pairs:
        li = int(li)
        ri = int(ri)
        if li >= len(pred_xy) or ri >= len(pred_xy):
            continue
        if li >= int(gt_xy.shape[0]) or ri >= int(gt_xy.shape[0]):
            continue

        lvis = float(gt_xy[li, 2]) if gt_xy.shape[1] >= 3 else 2.0
        rvis = float(gt_xy[ri, 2]) if gt_xy.shape[1] >= 3 else 2.0
        if lvis <= 0 or rvis <= 0:
            continue

        lx = float(gt_xy[li, 0]) * float(width)
        ly = float(gt_xy[li, 1]) * float(height)
        rx = float(gt_xy[ri, 0]) * float(width)
        ry = float(gt_xy[ri, 1]) * float(height)

        pred_l = pred_xy[li]
        pred_r = pred_xy[ri]

        d_same = _min_error_px(pred_l, [(lx, ly)]) + _min_error_px(pred_r, [(rx, ry)])
        d_swap = _min_error_px(pred_l, [(rx, ry)]) + _min_error_px(pred_r, [(lx, ly)])
        total += 1
        if d_swap + 1e-6 < d_same:
            swaps += 1
    return swaps, total


def _load_pose_instances(
    label_path: Path,
    *,
    kpt_count: int,
    kpt_dims: int,
) -> List[np.ndarray]:
    if not label_path.exists():
        return []
    try:
        lines = label_path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    instances: List[np.ndarray] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        tokens = line.split()
        kpts = _parse_yolo_pose_line(
            tokens, kpt_count=int(kpt_count), dims=int(kpt_dims)
        )
        if kpts is not None:
            instances.append(kpts)
    return instances


def _load_pose_instances_labelme(
    json_path: Path,
    *,
    keypoint_names: Sequence[str],
    kpt_dims: int,
    image_hw: Tuple[int, int],
) -> List[np.ndarray]:
    if not Path(json_path).exists():
        return []
    try:
        payload = load_labelme_json(Path(json_path))
    except Exception:
        return []
    if not isinstance(payload, dict):
        return []
    return _labelme_keypoint_instances_from_payload(
        payload,
        keypoint_names=[str(x) for x in keypoint_names],
        kpt_dims=int(kpt_dims),
        image_hw=(int(image_hw[0]), int(image_hw[1])),
    )


def _predict_keypoints(
    probs: torch.Tensor,
    *,
    patch_size: int,
    subpixel_refine: bool = True,
) -> List[Tuple[float, float]]:
    if probs.ndim != 3:
        raise ValueError("Expected probs in KHW format")
    k, h_p, w_p = int(probs.shape[0]), int(probs.shape[1]), int(probs.shape[2])
    flat = probs.view(k, -1)
    best_idx = torch.argmax(flat, dim=1)
    y = (best_idx // max(1, w_p)).to(dtype=probs.dtype)
    x = (best_idx % max(1, w_p)).to(dtype=probs.dtype)
    dx = torch.zeros_like(x)
    dy = torch.zeros_like(y)
    if subpixel_refine and h_p >= 3 and w_p >= 3:
        for ki in range(k):
            xc = int(x[ki].item())
            yc = int(y[ki].item())
            p = probs[ki]
            if 0 < xc < w_p - 1:
                left = float(p[yc, xc - 1].item())
                center = float(p[yc, xc].item())
                right = float(p[yc, xc + 1].item())
                if left > 0.0 and right > 0.0 and max(left, right) >= 0.01 * center:
                    denom_x = 2.0 * (2.0 * center - left - right)
                    if abs(denom_x) > 1e-6:
                        dx[ki] = max(-0.5, min(0.5, (right - left) / denom_x))
            if 0 < yc < h_p - 1:
                top = float(p[yc - 1, xc].item())
                center = float(p[yc, xc].item())
                bottom = float(p[yc + 1, xc].item())
                if top > 0.0 and bottom > 0.0 and max(top, bottom) >= 0.01 * center:
                    denom_y = 2.0 * (2.0 * center - top - bottom)
                    if abs(denom_y) > 1e-6:
                        dy[ki] = max(-0.5, min(0.5, (bottom - top) / denom_y))
    scale = float(patch_size)
    x = (x + dx + 0.5) * scale
    y = (y + dy + 0.5) * scale
    return [(float(x_i), float(y_i)) for x_i, y_i in zip(x.tolist(), y.tolist())]


def _predict_keypoints_and_scores(
    probs: torch.Tensor,
    *,
    patch_size: int,
) -> Tuple[List[Tuple[float, float]], List[float]]:
    coords = _predict_keypoints(probs, patch_size=patch_size)
    flat = probs.view(int(probs.shape[0]), -1)
    best_idx = torch.argmax(flat, dim=1)
    scores = torch.gather(flat, 1, best_idx[:, None]).squeeze(1).tolist()
    return coords, [float(s) for s in scores]


def _parse_thresholds(value: str) -> List[float]:
    raw = str(value or "").strip()
    if not raw:
        return [4.0, 8.0, 16.0]
    out: List[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(float(token))
    return out if out else [4.0, 8.0, 16.0]


def _parse_threshold_grid(value: str) -> List[float]:
    raw = str(value or "").strip()
    if not raw:
        return [round(x, 2) for x in np.linspace(0.05, 0.95, 19).tolist()]
    if ":" in raw:
        parts = [p.strip() for p in raw.split(":")]
        if len(parts) >= 2:
            start = float(parts[0])
            stop = float(parts[1])
            step = float(parts[2]) if len(parts) >= 3 else 0.05
            if step <= 0:
                step = 0.05
            values: List[float] = []
            v = start
            while v <= stop + 1e-9:
                values.append(float(v))
                v += step
            return values
    out: List[float] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        out.append(float(token))
    return out if out else [round(x, 2) for x in np.linspace(0.05, 0.95, 19).tolist()]


def evaluate(
    *,
    data_yaml: Path,
    data_format: str = "auto",
    weights: Path,
    split: str = "val",
    thresholds_px: Sequence[float] = (4.0, 8.0, 16.0),
    device: Optional[str] = None,
    max_images: Optional[int] = None,
    include_per_keypoint: bool = False,
) -> Dict[str, object]:
    dataset_spec = resolve_pose_dataset(
        data_yaml=Path(data_yaml),
        data_format=str(data_format or "auto"),
        coco_temp_prefix="dino_kpseg_eval_coco_",
    )
    try:
        return _evaluate_resolved_dataset(
            dataset_spec=dataset_spec,
            weights=weights,
            split=split,
            thresholds_px=thresholds_px,
            device=device,
            max_images=max_images,
            include_per_keypoint=include_per_keypoint,
        )
    finally:
        cleanup = getattr(dataset_spec, "cleanup_staging", None)
        if callable(cleanup):
            cleanup()


def _evaluate_resolved_dataset(
    *,
    dataset_spec,
    weights: Path,
    split: str = "val",
    thresholds_px: Sequence[float] = (4.0, 8.0, 16.0),
    device: Optional[str] = None,
    max_images: Optional[int] = None,
    include_per_keypoint: bool = False,
) -> Dict[str, object]:
    label_format = str(dataset_spec.label_format)
    kpt_count = int(dataset_spec.kpt_count)
    kpt_dims = int(dataset_spec.kpt_dims)
    keypoint_names = list(dataset_spec.keypoint_names or [])
    split_norm = str(split or "val").strip().lower()
    flip_idx = dataset_spec.flip_idx
    if split_norm not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val', or 'test'")
    image_paths = dataset_spec.split_images(split_norm)
    label_paths = dataset_spec.split_labels(split_norm)
    if not image_paths:
        raise ValueError(f"No images found for split '{split_norm}'")

    payload = safe_torch_load(weights, map_location="cpu")
    head, meta = checkpoint_unpack(payload)
    if int(kpt_count) != int(meta.num_parts):
        raise ValueError(
            "Keypoint count mismatch between dataset and checkpoint: "
            f"dataset kpt_count={kpt_count} vs checkpoint num_parts={meta.num_parts}."
        )
    device_str = normalize_device(device)
    device_t = torch.device(device_str)

    extractor = build_extractor(
        model_name=meta.model_name,
        short_side=meta.short_side,
        layers=meta.layers,
        device=device_str,
    )

    head = head.to(device_t).eval()

    flip_idx = meta.flip_idx or flip_idx
    keypoint_names = meta.keypoint_names or keypoint_names or []
    lr_pairs = (
        infer_left_right_pairs(keypoint_names, flip_idx=flip_idx)
        if (keypoint_names and flip_idx)
        else []
    )
    if not lr_pairs and flip_idx:
        lr_pairs = symmetric_pairs_from_flip_idx(flip_idx)

    acc = DinoKPSEGEvalAccumulator(
        kpt_count=int(meta.num_parts),
        thresholds_px=thresholds_px,
        keypoint_names=meta.keypoint_names or keypoint_names,
    )
    oks_sigmas = default_oks_sigmas(
        kpt_count=int(meta.num_parts),
        keypoint_names=(meta.keypoint_names or keypoint_names),
    )
    det_scores: List[List[float]] = [[] for _ in range(int(meta.num_parts))]
    det_oks: List[List[float]] = [[] for _ in range(int(meta.num_parts))]
    gt_counts = [0 for _ in range(int(meta.num_parts))]

    limit = int(max_images) if max_images is not None else None
    for idx, image_path in enumerate(image_paths):
        if limit is not None and idx >= limit:
            break
        try:
            pil = Image.open(image_path)
        except Exception:
            continue
        pil = ImageOps.exif_transpose(pil.convert("RGB"))
        width, height = pil.size

        if label_format == "labelme":
            json_path = None
            if label_paths is not None and idx < len(label_paths):
                json_path = label_paths[idx]
            if json_path is None:
                json_path = _image_to_labelme_path(Path(image_path))
            gt_instances = _load_pose_instances_labelme(
                Path(json_path),
                keypoint_names=list(keypoint_names),
                kpt_dims=kpt_dims,
                image_hw=(height, width),
            )
        else:
            label_path = _image_to_label_path(Path(image_path))
            gt_instances = _load_pose_instances(
                label_path, kpt_count=kpt_count, kpt_dims=kpt_dims
            )
        if not gt_instances:
            acc.update(
                pred_xy=[],
                gt_instances=[],
                image_hw=(height, width),
                lr_pairs=lr_pairs,
            )
            continue

        feats = extractor.extract(pil, return_type="torch")
        feats = merge_feature_layers(feats, mode=str(meta.feature_merge))
        if feats.ndim != 3:
            continue
        if int(feats.shape[0]) != int(head.in_dim):
            raise RuntimeError(
                "DinoKPSEG checkpoint/backbone mismatch in eval: "
                f"checkpoint expects {head.in_dim} channels but extractor produced {int(feats.shape[0])}. "
                "Retrain with matching backbone/layers/feature_merge or clear the DinoKPSEG cache."
            )
        patch_size = int(extractor.patch_size)
        h_p, w_p = int(feats.shape[1]), int(feats.shape[2])
        resized_h, resized_w = h_p * patch_size, w_p * patch_size

        with torch.no_grad():
            logits = head(feats.unsqueeze(0).to(device_t, dtype=torch.float32))[0]
        probs = torch.sigmoid(logits).to("cpu")
        pred_resized, pred_scores = _predict_keypoints_and_scores(
            probs, patch_size=patch_size
        )

        pred_xy = []
        for x_res, y_res in pred_resized:
            x_orig = x_res * (float(width) / float(resized_w))
            y_orig = y_res * (float(height) / float(resized_h))
            pred_xy.append((float(x_orig), float(y_orig)))

        for kpt_idx in range(int(meta.num_parts)):
            if kpt_idx >= len(pred_xy):
                continue
            matched = _min_error_and_scale_px(
                pred_xy[kpt_idx],
                gt_instances,
                kpt_idx=int(kpt_idx),
                image_hw=(height, width),
            )
            if matched is None:
                continue
            err_px, scale_px = matched
            gt_counts[kpt_idx] += 1
            score = float(pred_scores[kpt_idx]) if kpt_idx < len(pred_scores) else 0.0
            sigma = float(oks_sigmas[kpt_idx]) if kpt_idx < len(oks_sigmas) else 0.067
            det_scores[kpt_idx].append(float(score))
            det_oks[kpt_idx].append(
                oks_from_error(
                    error_px=float(err_px),
                    scale_px=float(scale_px),
                    sigma=float(sigma),
                )
            )

        acc.update(
            pred_xy=pred_xy,
            gt_instances=gt_instances,
            image_hw=(height, width),
            lr_pairs=lr_pairs,
        )
    summary = acc.summary(include_per_keypoint=include_per_keypoint)

    ap50_list: List[float] = []
    ap5095_list: List[float] = []
    prec_list: List[float] = []
    rec_list: List[float] = []
    conf_gate = 0.01
    for i in range(int(meta.num_parts)):
        n_gt = int(gt_counts[i])
        if n_gt <= 0:
            continue
        scores_i = det_scores[i]
        oks_i = det_oks[i]
        ap_by_thr = []
        for thr in _AP_OKS_THRESHOLDS:
            tp_flags = [float(v) >= float(thr) for v in oks_i]
            ap_by_thr.append(_average_precision(scores_i, tp_flags, num_gt=n_gt))
        ap50_list.append(float(ap_by_thr[0] if ap_by_thr else 0.0))
        ap5095_list.append(float(sum(ap_by_thr) / max(1, len(ap_by_thr))))

        tp_i = 0
        fp_i = 0
        for score, oks_v in zip(scores_i, oks_i):
            if float(score) < float(conf_gate):
                continue
            if float(oks_v) >= 0.50:
                tp_i += 1
            else:
                fp_i += 1
        prec_list.append(float(tp_i / max(1, (tp_i + fp_i))))
        rec_list.append(float(tp_i / max(1, n_gt)))

    summary["metrics/precision(P)"] = (
        float(sum(prec_list) / len(prec_list)) if prec_list else 0.0
    )
    summary["metrics/recall(P)"] = (
        float(sum(rec_list) / len(rec_list)) if rec_list else 0.0
    )
    summary["metrics/mAP50(P)"] = (
        float(sum(ap50_list) / len(ap50_list)) if ap50_list else 0.0
    )
    summary["metrics/mAP50-95(P)"] = (
        float(sum(ap5095_list) / len(ap5095_list)) if ap5095_list else 0.0
    )
    summary["oks_thresholds"] = [float(v) for v in _AP_OKS_THRESHOLDS]
    summary["oks_sigmas"] = [float(v) for v in oks_sigmas]
    return summary


def calibrate_thresholds(
    *,
    data_yaml: Path,
    data_format: str = "auto",
    weights: Path,
    split: str = "val",
    metric: str = "pck",
    pck_px: float = 8.0,
    threshold_grid: Sequence[float] = (),
    device: Optional[str] = None,
    max_images: Optional[int] = None,
    per_keypoint: bool = False,
) -> Dict[str, object]:
    dataset_spec = resolve_pose_dataset(
        data_yaml=Path(data_yaml),
        data_format=str(data_format or "auto"),
        coco_temp_prefix="dino_kpseg_calibrate_coco_",
    )
    try:
        return _calibrate_thresholds_resolved_dataset(
            dataset_spec=dataset_spec,
            weights=weights,
            split=split,
            metric=metric,
            pck_px=pck_px,
            threshold_grid=threshold_grid,
            device=device,
            max_images=max_images,
            per_keypoint=per_keypoint,
        )
    finally:
        cleanup = getattr(dataset_spec, "cleanup_staging", None)
        if callable(cleanup):
            cleanup()


def _calibrate_thresholds_resolved_dataset(
    *,
    dataset_spec,
    weights: Path,
    split: str = "val",
    metric: str = "pck",
    pck_px: float = 8.0,
    threshold_grid: Sequence[float] = (),
    device: Optional[str] = None,
    max_images: Optional[int] = None,
    per_keypoint: bool = False,
) -> Dict[str, object]:
    label_format = str(dataset_spec.label_format)
    kpt_count = int(dataset_spec.kpt_count)
    kpt_dims = int(dataset_spec.kpt_dims)
    keypoint_names = list(dataset_spec.keypoint_names or [])
    split_norm = str(split or "val").strip().lower()
    if split_norm not in ("train", "val", "test"):
        raise ValueError("split must be 'train', 'val', or 'test'")
    image_paths = dataset_spec.split_images(split_norm)
    label_paths = dataset_spec.split_labels(split_norm)
    if not image_paths:
        raise ValueError(f"No images found for split '{split_norm}'")

    payload = safe_torch_load(weights, map_location="cpu")
    head, meta = checkpoint_unpack(payload)
    if int(kpt_count) != int(meta.num_parts):
        raise ValueError(
            "Keypoint count mismatch between dataset and checkpoint: "
            f"dataset kpt_count={kpt_count} vs checkpoint num_parts={meta.num_parts}."
        )
    device_str = normalize_device(device)
    device_t = torch.device(device_str)

    extractor = build_extractor(
        model_name=meta.model_name,
        short_side=meta.short_side,
        layers=meta.layers,
        device=device_str,
    )
    head = head.to(device_t).eval()

    keypoint_names = meta.keypoint_names or keypoint_names or []
    records: Dict[int, List[Tuple[float, float]]] = {
        idx: [] for idx in range(int(meta.num_parts))
    }

    limit = int(max_images) if max_images is not None else None
    for idx, image_path in enumerate(image_paths):
        if limit is not None and idx >= limit:
            break
        try:
            pil = Image.open(image_path)
        except Exception:
            continue
        pil = ImageOps.exif_transpose(pil.convert("RGB"))
        width, height = pil.size

        if label_format == "labelme":
            json_path = None
            if label_paths is not None and idx < len(label_paths):
                json_path = label_paths[idx]
            if json_path is None:
                json_path = _image_to_labelme_path(Path(image_path))
            gt_instances = _load_pose_instances_labelme(
                Path(json_path),
                keypoint_names=list(keypoint_names),
                kpt_dims=kpt_dims,
                image_hw=(height, width),
            )
        else:
            label_path = _image_to_label_path(Path(image_path))
            gt_instances = _load_pose_instances(
                label_path, kpt_count=kpt_count, kpt_dims=kpt_dims
            )
        if not gt_instances:
            continue

        feats = extractor.extract(pil, return_type="torch")
        feats = merge_feature_layers(feats, mode=str(meta.feature_merge))
        if feats.ndim != 3:
            continue
        if int(feats.shape[0]) != int(head.in_dim):
            raise RuntimeError(
                "DinoKPSEG checkpoint/backbone mismatch in calibration: "
                f"checkpoint expects {head.in_dim} channels but extractor produced {int(feats.shape[0])}. "
                "Retrain with matching backbone/layers/feature_merge or clear the DinoKPSEG cache."
            )
        patch_size = int(extractor.patch_size)
        h_p, w_p = int(feats.shape[1]), int(feats.shape[2])
        resized_h, resized_w = h_p * patch_size, w_p * patch_size

        with torch.no_grad():
            logits = head(feats.unsqueeze(0).to(device_t, dtype=torch.float32))[0]
        probs = torch.sigmoid(logits).to("cpu")
        pred_resized, scores = _predict_keypoints_and_scores(
            probs, patch_size=patch_size
        )

        pred_xy = []
        for x_res, y_res in pred_resized:
            x_orig = x_res * (float(width) / float(resized_w))
            y_orig = y_res * (float(height) / float(resized_h))
            pred_xy.append((float(x_orig), float(y_orig)))

        for kpt_idx in range(int(meta.num_parts)):
            if kpt_idx >= len(pred_xy):
                continue
            candidates = _collect_gt_candidates(
                gt_instances, kpt_idx=kpt_idx, image_hw=(height, width)
            )
            if not candidates:
                continue
            err = _min_error_px(pred_xy[kpt_idx], candidates)
            if err is None:
                continue
            score = float(scores[kpt_idx]) if kpt_idx < len(scores) else 0.0
            records[kpt_idx].append((score, float(err)))

    grid = (
        [float(v) for v in threshold_grid]
        if threshold_grid
        else [round(x, 2) for x in np.linspace(0.05, 0.95, 19).tolist()]
    )
    metric_name = str(metric or "pck").strip().lower()
    if metric_name not in ("pck", "ap"):
        metric_name = "pck"

    def _score_threshold(pairs: Sequence[Tuple[float, float]], thr: float) -> float:
        if not pairs:
            return 0.0
        if metric_name == "pck":
            hits = sum(1 for score, err in pairs if score >= thr and err <= pck_px)
            return float(hits) / float(len(pairs))
        scores = [float(score) for score, _ in pairs if score >= thr]
        oks = [float(err) <= pck_px for score, err in pairs if score >= thr]
        return _average_precision(scores, oks, num_gt=len(pairs))

    all_pairs: List[Tuple[float, float]] = []
    for pairs in records.values():
        all_pairs.extend(pairs)

    best_global = None
    best_global_metric = -1.0
    for thr in grid:
        value = _score_threshold(all_pairs, float(thr))
        if value > best_global_metric:
            best_global_metric = value
            best_global = float(thr)

    payload: Dict[str, object] = {
        "metric": metric_name,
        "pck_px": float(pck_px),
        "threshold_grid": [float(v) for v in grid],
        "best_threshold": best_global,
        "best_metric": float(best_global_metric),
    }

    if per_keypoint:
        per_payload: Dict[str, object] = {}
        for idx, pairs in records.items():
            best_thr = None
            best_val = -1.0
            for thr in grid:
                value = _score_threshold(pairs, float(thr))
                if value > best_val:
                    best_val = value
                    best_thr = float(thr)
            name = (
                keypoint_names[idx]
                if keypoint_names and idx < len(keypoint_names)
                else f"kp_{idx}"
            )
            per_payload[name] = {
                "best_threshold": best_thr,
                "best_metric": float(best_val),
                "count": len(pairs),
            }
        payload["per_keypoint"] = per_payload

    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate DinoKPSEG checkpoints on a pose dataset (YOLO, LabelMe, or COCO)."
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to dataset YAML (YOLO pose data.yaml or LabelMe spec.yaml)",
    )
    parser.add_argument(
        "--data-format",
        choices=("auto", "yolo", "labelme", "coco"),
        default="auto",
        help="Dataset annotation format (default: auto-detect from YAML).",
    )
    parser.add_argument(
        "--weights", required=True, help="Path to DinoKPSEG checkpoint (.pt)"
    )
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument(
        "--thresholds",
        default="4,8,16",
        help="Comma-separated PCK thresholds in pixels",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of images to evaluate",
    )
    parser.add_argument(
        "--per-keypoint",
        action="store_true",
        help="Include per-keypoint metrics in the output",
    )
    parser.add_argument(
        "--auto-threshold",
        action="store_true",
        help="Calibrate confidence thresholds on the split",
    )
    parser.add_argument(
        "--auto-threshold-metric",
        default="pck",
        choices=("pck", "ap"),
        help="Metric to optimize when calibrating thresholds",
    )
    parser.add_argument(
        "--auto-threshold-pck-px",
        type=float,
        default=8.0,
        help="Pixel radius for PCK/OKS positives during calibration",
    )
    parser.add_argument(
        "--auto-threshold-grid",
        default="0.05:0.95:0.05",
        help="Threshold grid (comma list or start:stop:step)",
    )
    parser.add_argument(
        "--auto-threshold-per-keypoint",
        action="store_true",
        help="Include per-keypoint threshold calibration",
    )
    parser.add_argument(
        "--out", default=None, help="Optional JSON output path (default: stdout)"
    )
    parser.add_argument(
        "--paper-report",
        action="store_true",
        help="Build paper-ready metrics tables (markdown/csv/latex).",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional dataset display name for paper report output.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional model display name for paper report output.",
    )
    parser.add_argument(
        "--report-dir",
        default=None,
        help="Optional directory to write paper report artifacts.",
    )
    parser.add_argument(
        "--report-basename",
        default="paper_metrics",
        help="Base name for files written by --report-dir.",
    )
    args = parser.parse_args(argv)

    thresholds = _parse_thresholds(args.thresholds)
    data_yaml = Path(args.data).expanduser().resolve()
    weights = Path(args.weights).expanduser().resolve()

    if bool(args.auto_threshold):
        if bool(args.paper_report):
            raise ValueError(
                "--paper-report is only supported for evaluation mode (without --auto-threshold)."
            )
        grid = _parse_threshold_grid(args.auto_threshold_grid)
        output = calibrate_thresholds(
            data_yaml=data_yaml,
            data_format=str(args.data_format),
            weights=weights,
            split=str(args.split),
            metric=str(args.auto_threshold_metric),
            pck_px=float(args.auto_threshold_pck_px),
            threshold_grid=grid,
            device=(str(args.device).strip() if args.device else None),
            max_images=(int(args.max_images) if args.max_images else None),
            per_keypoint=bool(args.auto_threshold_per_keypoint),
        )
    else:
        summary = evaluate(
            data_yaml=data_yaml,
            data_format=str(args.data_format),
            weights=weights,
            split=str(args.split),
            thresholds_px=thresholds,
            device=(str(args.device).strip() if args.device else None),
            max_images=(int(args.max_images) if args.max_images else None),
            include_per_keypoint=bool(args.per_keypoint),
        )
        if bool(args.paper_report):
            dataset_name = (
                str(args.dataset_name).strip() if args.dataset_name else data_yaml.stem
            )
            model_name = (
                str(args.model_name).strip() if args.model_name else weights.stem
            )
            report = build_paper_report(
                summary=summary,
                dataset_name=dataset_name,
                model_name=model_name,
                split=str(args.split),
            )
            if args.report_dir:
                report["artifacts"] = write_paper_report_files(
                    report=report,
                    report_dir=Path(args.report_dir),
                    base_name=str(args.report_basename),
                )
            output = report
        else:
            output = summary

    text = json.dumps(output, indent=2)
    out_path = args.out
    if out_path:
        Path(out_path).expanduser().resolve().write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
