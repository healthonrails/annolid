"""Self-contained HTML5, Markdown, JSON, and CSV results report generator for FastPose Studio."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import html as _html
import io
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

logger = logging.getLogger(__name__)

__all__ = [
    "FastPoseStudioReportOutcome",
    "FastPoseStudioReportRequest",
    "_build_fastpose_html_report",
    "_build_fastpose_markdown_report",
    "_fmt_opt",
    "_render_benchmark_bar_svg",
    "_render_per_keypoint_bar_svg",
    "_render_training_curve_svg",
    "generate_fastpose_results_report",
]


@dataclass(frozen=True)
class FastPoseStudioReportRequest:
    output_dir: str
    title: str = "Annolid FastPose Results Report"
    run_dir: Optional[str] = None
    predictions_source: Optional[str] = None
    ground_truth_source: Optional[str] = None
    tracking_csv_path: Optional[str] = None
    benchmark_json_path: Optional[str] = None
    pose_schema: Optional[str] = None
    pcutoff: float = 0.60
    oks_sigma: float = 0.05
    fps: float = 30.0
    include_kinematics: bool = True


@dataclass(frozen=True)
class FastPoseStudioReportOutcome:
    output_dir: str
    html_path: str
    markdown_path: str
    json_path: str
    csv_paths: Tuple[str, ...] = ()
    kpis: Dict[str, Any] = field(default_factory=dict)
    markdown_preview: str = ""
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _fmt_opt(val: Any, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return "n/a"
        return f"{fv:.{digits}f}{suffix}"
    except Exception:
        return str(val)


def _render_training_curve_svg(history: Sequence[Mapping[str, Any]]) -> str:
    """Render pure inline SVG training/validation loss & RMSE curve (zero matplotlib)."""
    if not history:
        return ""
    epochs = [float(r.get("epoch", i + 1)) for i, r in enumerate(history)]
    tr_loss = [
        (float(r.get("epoch", i + 1)), float(r["train_loss"]))
        for i, r in enumerate(history)
        if r.get("train_loss") is not None and math.isfinite(float(r["train_loss"]))
    ]
    va_loss = [
        (float(r.get("epoch", i + 1)), float(r["val_loss"]))
        for i, r in enumerate(history)
        if r.get("val_loss") is not None and math.isfinite(float(r["val_loss"]))
    ]
    if not tr_loss:
        return ""

    width, height = 660, 230
    pl, pr, pt, pb = 54, 24, 24, 34
    cw = width - pl - pr
    ch = height - pt - pb

    all_x = epochs
    x_min, x_max = min(all_x), max(max(all_x), min(all_x) + 1.0)
    all_y = [p[1] for p in tr_loss] + [p[1] for p in va_loss]
    y_min = 0.0
    y_max = max(max(all_y) * 1.08, 1e-4)

    def _sx(x: float) -> float:
        return pl + (x - x_min) / (x_max - x_min) * cw

    def _sy(y: float) -> float:
        return pt + ch - (y - y_min) / (y_max - y_min) * ch

    def _polyline(pts: Sequence[Tuple[float, float]]) -> str:
        return " ".join(f"{_sx(x):.1f},{_sy(y):.1f}" for x, y in pts)

    grid_lines: List[str] = []
    for k in range(5):
        yv = y_min + (y_max - y_min) * (k / 4.0)
        yy = _sy(yv)
        grid_lines.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{width - pr}" y2="{yy:.1f}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{pl - 6}" y="{yy + 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="#64748b">{yv:.2f}</text>'
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;background:#fff;'
        f'border:1px solid #e2e8f0;border-radius:8px;">',
        f'<text x="{pl}" y="16" font-size="12" font-weight="700" fill="#0f172a">'
        f"Training &amp; Validation Loss History</text>",
        *grid_lines,
        f'<line x1="{pl}" y1="{pt + ch}" x2="{width - pr}" y2="{pt + ch}" stroke="#94a3b8" stroke-width="1.2"/>',
        f'<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{_polyline(tr_loss)}"/>',
    ]
    if va_loss:
        parts.append(
            f'<polyline fill="none" stroke="#ea580c" stroke-width="2.2" '
            f'stroke-dasharray="5,3" points="{_polyline(va_loss)}"/>'
        )
        for vx, vy in va_loss:
            parts.append(
                f'<circle cx="{_sx(vx):.1f}" cy="{_sy(vy):.1f}" r="3" fill="#ea580c"/>'
            )
    parts.append(
        f'<rect x="{width - 190}" y="6" width="10" height="3" fill="#0d9488"/>'
        f'<text x="{width - 176}" y="11" font-size="10" fill="#334155">Train Loss</text>'
        f'<rect x="{width - 105}" y="6" width="10" height="3" fill="#ea580c"/>'
        f'<text x="{width - 91}" y="11" font-size="10" fill="#334155">Val Loss</text>'
        f'<text x="{pl + cw / 2:.1f}" y="{height - 6}" text-anchor="middle" '
        f'font-size="10" fill="#64748b">Epoch ({int(x_min)} → {int(x_max)})</text>'
        "</svg>"
    )
    return "\n".join(parts)


def _render_per_keypoint_bar_svg(per_kp: Sequence[Mapping[str, Any]]) -> str:
    """Render horizontal per-keypoint RMSE bar chart as inline SVG."""
    rows = [r for r in per_kp if r.get("rmse_px") is not None]
    if not rows:
        return ""
    max_val = max(float(r["rmse_px"]) for r in rows) or 1.0
    row_h = 24
    width = 660
    height = 38 + len(rows) * row_h + 14
    label_w = 130
    bar_max_w = width - label_w - 90

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;background:#fff;'
        f'border:1px solid #e2e8f0;border-radius:8px;">',
        '<text x="14" y="20" font-size="12" font-weight="700" fill="#0f172a">'
        "Per-Keypoint Euclidean RMSE (px)</text>",
    ]
    for i, r in enumerate(rows):
        y = 34 + i * row_h
        val = float(r["rmse_px"])
        bw = max(2.0, (val / max_val) * bar_max_w)
        kp = _html.escape(str(r.get("keypoint") or f"kp_{i}"))
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 13}" text-anchor="end" font-size="11" fill="#334155">{kp}</text>'
            f'<rect x="{label_w}" y="{y + 2}" width="{bw:.1f}" height="15" rx="3" fill="#0d9488"/>'
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 13}" font-size="10" fill="#0f172a">{val:.2f} px</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_benchmark_bar_svg(entries: Sequence[Mapping[str, Any]]) -> str:
    """Render FPS comparison bar chart for benchmark entries."""
    rows = [e for e in entries if e.get("fps_b1") is not None]
    if not rows:
        return ""
    max_fps = max(float(e.get("fps_b1") or 0.0) for e in rows) or 1.0
    row_h = 26
    width = 680
    height = 38 + len(rows) * row_h + 14
    label_w = 275
    bar_max_w = width - label_w - 125

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;background:#fff;'
        f'border:1px solid #e2e8f0;border-radius:8px;">',
        '<text x="14" y="20" font-size="12" font-weight="700" fill="#0f172a">'
        "Benchmark Throughput Comparison (FPS, batch=1)</text>",
    ]
    for i, e in enumerate(rows):
        y = 34 + i * row_h
        fps = float(e.get("fps_b1") or 0.0)
        bw = max(2.0, (fps / max_fps) * bar_max_w)
        raw_name = f"{e.get('model_name', '')} [{e.get('backend', '')}]"
        if len(raw_name) > 42:
            raw_name = raw_name[:41] + "…"
        name = _html.escape(raw_name)
        color = "#0d9488" if "fastpose" in raw_name.lower() else "#64748b"
        ap50 = e.get("oks_ap50")
        lbl_r = f"{fps:.1f} FPS" + (
            f" (AP50 {float(ap50):.2f})" if ap50 is not None else ""
        )
        parts.append(
            f'<text x="{label_w - 8}" y="{y + 14}" text-anchor="end" font-size="10" fill="#334155">{name}</text>'
            f'<rect x="{label_w}" y="{y + 2}" width="{bw:.1f}" height="16" rx="3" fill="{color}"/>'
            f'<text x="{label_w + bw + 6:.1f}" y="{y + 14}" font-size="10" fill="#0f172a">{lbl_r}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_fastpose_markdown_report(
    *,
    title: str,
    generated_at: str,
    kpis: Mapping[str, Any],
    tracking_eval: Optional[Mapping[str, Any]],
    per_kp_rows: Sequence[Mapping[str, Any]],
    benchmark_entries: Sequence[Mapping[str, Any]],
    kin_rows: Sequence[Mapping[str, Any]],
) -> str:
    md_lines = [
        f"# {title}",
        "",
        f"*Generated by Annolid FastPose Studio on {generated_at}*",
        "",
        "## Executive Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Backbone / Mode | `{kpis['backbone']}` / `{kpis['mode']}` |",
        f"| Parameters | `{kpis['num_parameters']:,}` |"
        if isinstance(kpis.get("num_parameters"), int)
        else "| Parameters | n/a |",
        f"| Training Time | {_fmt_opt(kpis.get('train_seconds'), 1, ' s')} |",
        f"| Inference Throughput | {_fmt_opt(kpis.get('inference_fps'), 1, ' FPS')} |",
        f"| Euclidean RMSE | {_fmt_opt(kpis.get('rmse_px'), 2, ' px')} |",
        f"| Median / p95 Error | {_fmt_opt(kpis.get('p50_px'), 2, ' px')} / {_fmt_opt(kpis.get('p95_px'), 2, ' px')} |",
        f"| OKS mAP / AP50 | {_fmt_opt(kpis.get('oks_map'), 3)} / {_fmt_opt(kpis.get('oks_ap50'), 3)} |",
        f"| Keypoint F1 | {_fmt_opt(kpis.get('keypoint_f1'), 3)} |",
        f"| L/R Swap Rate | {_fmt_opt((kpis['swap_rate'] * 100.0) if kpis.get('swap_rate') is not None else None, 2, '%')} |",
    ]
    if tracking_eval:
        md_lines.extend(
            [
                "",
                "## Temporal Tracking Evaluation",
                "",
                f"- Frames evaluated: **{tracking_eval.get('frames_evaluated', 0)}**",
                f"- Detection recall: **{_fmt_opt((tracking_eval.get('detection_recall') or 0.0) * 100.0, 1, '%')}**",
                f"- Centroid RMSE / p50: **{_fmt_opt(tracking_eval.get('centroid_rmse_px'), 2, ' px')}** / **{_fmt_opt(tracking_eval.get('centroid_p50_px'), 2, ' px')}**",
                f"- ID switches: **{tracking_eval.get('id_switches', 0)}**",
            ]
        )
    if per_kp_rows:
        md_lines.extend(
            [
                "",
                "## Per-Keypoint Localization Accuracy",
                "",
                "| Keypoint | Matched | Recall | RMSE (px) | p50 (px) | p90 (px) | p95 (px) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in per_kp_rows:
            rec = r.get("recall")
            md_lines.append(
                f"| `{r.get('keypoint')}` | {r.get('matched_count')}/{r.get('gt_count')} | "
                f"{_fmt_opt(rec * 100.0 if rec is not None else None, 1, '%')} | "
                f"{_fmt_opt(r.get('rmse_px'), 2)} | {_fmt_opt(r.get('p50_px'), 2)} | "
                f"{_fmt_opt(r.get('p90_px'), 2)} | {_fmt_opt(r.get('p95_px'), 2)} |"
            )
    if benchmark_entries:
        md_lines.extend(
            [
                "",
                "## Head-to-Head Model Benchmark",
                "",
                "| Model | Backend | Params | FPS (b1) | RMSE (px) | OKS mAP | AP50 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for e in benchmark_entries:
            md_lines.append(
                f"| {e.get('model_name')} | `{e.get('backend')}` | "
                f"{int(e.get('num_parameters') or 0):,} | {_fmt_opt(e.get('fps_b1'), 1)} | "
                f"{_fmt_opt(e.get('rmse_px'), 2)} | {_fmt_opt(e.get('oks_map'), 3)} | "
                f"{_fmt_opt(e.get('oks_ap50'), 3)} |"
            )
    if kin_rows:
        md_lines.extend(
            [
                "",
                "## Pose Kinematics Summary",
                "",
                "| Instance | Keypoint | Mean Speed (px/s) | Max Speed (px/s) | Path Length (px) |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for r in kin_rows[:24]:
            md_lines.append(
                f"| {r.get('instance', '')} | `{r.get('keypoint', '')}` | "
                f"{_fmt_opt(r.get('mean_speed_px_s'), 1)} | "
                f"{_fmt_opt(r.get('max_speed_px_s'), 1)} | "
                f"{_fmt_opt(r.get('total_distance_px'), 1)} |"
            )
    return "\n".join(md_lines) + "\n"


def _build_fastpose_html_report(
    *,
    title: str,
    generated_at: str,
    kpis: Mapping[str, Any],
    train_summary: Optional[Mapping[str, Any]],
    per_kp_rows: Sequence[Mapping[str, Any]],
    benchmark_entries: Sequence[Mapping[str, Any]],
    kin_rows: Sequence[Mapping[str, Any]],
) -> str:
    train_svg = _render_training_curve_svg((train_summary or {}).get("history") or ())
    kp_svg = _render_per_keypoint_bar_svg(per_kp_rows)
    bench_svg = _render_benchmark_bar_svg(benchmark_entries)

    def _card(label: str, value: str, sub: str = "") -> str:
        return (
            '<div class="card">'
            f'<div class="card-label">{_html.escape(label)}</div>'
            f'<div class="card-val">{_html.escape(value)}</div>'
            + (f'<div class="card-sub">{_html.escape(sub)}</div>' if sub else "")
            + "</div>"
        )

    cards_html = "".join(
        [
            _card("Backbone", str(kpis["backbone"]), f"mode={kpis['mode']}"),
            _card(
                "Inference Speed",
                _fmt_opt(kpis.get("inference_fps"), 1, " FPS"),
                f"train={_fmt_opt(kpis.get('train_seconds'), 1, ' s')}",
            ),
            _card(
                "Euclidean RMSE",
                _fmt_opt(kpis.get("rmse_px"), 2, " px"),
                f"p50={_fmt_opt(kpis.get('p50_px'), 2)} · p95={_fmt_opt(kpis.get('p95_px'), 2)}",
            ),
            _card(
                "OKS mAP / AP50",
                f"{_fmt_opt(kpis.get('oks_map'), 3)} / {_fmt_opt(kpis.get('oks_ap50'), 3)}",
                f"KP F1={_fmt_opt(kpis.get('keypoint_f1'), 3)}",
            ),
            _card(
                "L/R Swap Rate",
                _fmt_opt(
                    kpis["swap_rate"] * 100.0
                    if kpis.get("swap_rate") is not None
                    else None,
                    2,
                    "%",
                ),
                f"ID sw={kpis['id_switches']}"
                if kpis.get("id_switches") is not None
                else "",
            ),
        ]
    )

    kp_table_html = ""
    if per_kp_rows:
        rows_tr = []
        for r in per_kp_rows:
            rec = r.get("recall")
            rows_tr.append(
                "<tr>"
                f"<td><code>{_html.escape(str(r.get('keypoint')))}</code></td>"
                f"<td>{r.get('matched_count')}/{r.get('gt_count')}</td>"
                f"<td>{_fmt_opt(rec * 100.0 if rec is not None else None, 1, '%')}</td>"
                f"<td>{_fmt_opt(r.get('rmse_px'), 2)}</td>"
                f"<td>{_fmt_opt(r.get('p50_px'), 2)}</td>"
                f"<td>{_fmt_opt(r.get('p90_px'), 2)}</td>"
                f"<td>{_fmt_opt(r.get('p95_px'), 2)}</td>"
                "</tr>"
            )
        kp_table_html = (
            "<h2>Per-Keypoint Accuracy</h2>"
            + kp_svg
            + "<table><thead><tr><th>Keypoint</th><th>Matched</th><th>Recall</th>"
            "<th>RMSE (px)</th><th>p50</th><th>p90</th><th>p95</th></tr></thead>"
            f"<tbody>{''.join(rows_tr)}</tbody></table>"
        )

    bench_html = ""
    if benchmark_entries:
        brows = []
        for e in benchmark_entries:
            brows.append(
                "<tr>"
                f"<td>{_html.escape(str(e.get('model_name')))}</td>"
                f"<td><code>{_html.escape(str(e.get('backend')))}</code></td>"
                f"<td>{int(e.get('num_parameters') or 0):,}</td>"
                f"<td>{_fmt_opt(e.get('fps_b1'), 1)}</td>"
                f"<td>{_fmt_opt(e.get('rmse_px'), 2)}</td>"
                f"<td>{_fmt_opt(e.get('oks_map'), 3)}</td>"
                f"<td>{_fmt_opt(e.get('oks_ap50'), 3)}</td>"
                "</tr>"
            )
        bench_html = (
            "<h2>Model Benchmark Comparison</h2>"
            + bench_svg
            + "<table><thead><tr><th>Model</th><th>Backend</th><th>Params</th>"
            "<th>FPS (b1)</th><th>RMSE (px)</th><th>OKS mAP</th><th>AP50</th></tr></thead>"
            f"<tbody>{''.join(brows)}</tbody></table>"
        )

    kin_html = ""
    if kin_rows:
        krows = []
        for r in kin_rows[:24]:
            krows.append(
                "<tr>"
                f"<td>{_html.escape(str(r.get('instance', '')))}</td>"
                f"<td><code>{_html.escape(str(r.get('keypoint', '')))}</code></td>"
                f"<td>{_fmt_opt(r.get('mean_speed_px_s'), 1)}</td>"
                f"<td>{_fmt_opt(r.get('max_speed_px_s'), 1)}</td>"
                f"<td>{_fmt_opt(r.get('total_distance_px'), 1)}</td>"
                "</tr>"
            )
        kin_html = (
            "<h2>Pose Kinematics Summary</h2>"
            "<table><thead><tr><th>Instance</th><th>Keypoint</th>"
            "<th>Mean Speed (px/s)</th><th>Max Speed (px/s)</th>"
            "<th>Total Path (px)</th></tr></thead>"
            f"<tbody>{''.join(krows)}</tbody></table>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 28px; }}
  .container {{ max-width: 960px; margin: 0 auto; background: #fff; padding: 28px 34px; border-radius: 12px; box-shadow: 0 2px 12px rgba(15,23,42,0.06); }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #0f172a; border-bottom: 3px solid #0d9488; padding-bottom: 8px; }}
  h2 {{ margin-top: 26px; font-size: 16px; color: #0f766e; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 18px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 16px 0 22px; }}
  .card {{ background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 8px; padding: 12px 14px; }}
  .card-label {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: #0f766e; font-weight: 700; }}
  .card-val {{ font-size: 19px; font-weight: 800; color: #0f172a; margin-top: 4px; }}
  .card-sub {{ font-size: 11px; color: #475569; margin-top: 3px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #334155; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
  <h1>{_html.escape(title)}</h1>
  <div class="meta">Generated by Annolid FastPose Studio · {_html.escape(generated_at)}</div>
  <div class="cards">{cards_html}</div>
  {"<h2>Training Convergence</h2>" + train_svg if train_svg else ""}
  {kp_table_html}
  {bench_html}
  {kin_html}
</div>
</body>
</html>
"""


def generate_fastpose_results_report(
    request: FastPoseStudioReportRequest,
) -> FastPoseStudioReportOutcome:
    """Generate a unified HTML5 + Markdown + JSON + CSV results report bundle."""
    out_dir = Path(request.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_list: List[str] = []
    csv_paths: List[str] = []

    train_summary: Optional[Dict[str, Any]] = None
    val_eval_saved: Optional[Dict[str, Any]] = None
    infer_summary: Optional[Dict[str, Any]] = None
    eval_report_dict: Optional[Dict[str, Any]] = None
    tracking_eval: Optional[Dict[str, Any]] = None
    kinematics_dict: Optional[Dict[str, Any]] = None
    benchmark_entries: List[Dict[str, Any]] = []

    if request.run_dir:
        rdir = Path(request.run_dir).expanduser().resolve()
        ts = rdir / "train_summary.json"
        if ts.is_file():
            try:
                train_summary = json.loads(ts.read_text(encoding="utf-8"))
            except Exception as exc:
                warnings_list.append(f"Could not read train_summary.json: {exc}")
        ve = rdir / "val_evaluation.json"
        if ve.is_file():
            try:
                val_eval_saved = json.loads(ve.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                logger.debug(
                    "Failed to read FastPose validation evaluation summary %s",
                    ve,
                    exc_info=True,
                )

    if request.predictions_source:
        pdir = Path(request.predictions_source).expanduser().resolve()
        inf_p = (
            (pdir / "inference_summary.json")
            if pdir.is_dir()
            else (pdir.parent / "inference_summary.json")
        )
        if inf_p.is_file():
            try:
                infer_summary = json.loads(inf_p.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                logger.debug(
                    "Failed to read FastPose inference summary %s",
                    inf_p,
                    exc_info=True,
                )

    if request.ground_truth_source and request.predictions_source:
        try:
            from annolid.postprocessing.pose_evaluation import (
                evaluate_pose_predictions,
                write_pose_eval_report_bundle,
            )

            ev = evaluate_pose_predictions(
                request.ground_truth_source,
                request.predictions_source,
                pose_schema=request.pose_schema,
                pcutoff=float(request.pcutoff),
                oks_sigma=float(request.oks_sigma),
            )
            eval_report_dict = ev.to_dict()
            ev_artifacts = write_pose_eval_report_bundle(ev, out_dir / "pose_eval")
            for k in ("per_keypoint_csv", "worst_frames_csv"):
                if ev_artifacts.get(k):
                    csv_paths.append(str(ev_artifacts[k]))
        except Exception as exc:
            warnings_list.append(f"Pose evaluation failed: {exc}")
    elif val_eval_saved is not None:
        eval_report_dict = val_eval_saved

    if request.predictions_source and request.tracking_csv_path:
        try:
            from annolid.annotation.pose_interop.converters import read_pose_dataset
            from annolid.pose.temporal import evaluate_pose_tracking_vs_csv

            pred_ds = read_pose_dataset(
                request.predictions_source, pose_schema=request.pose_schema
            )
            tracking_eval = evaluate_pose_tracking_vs_csv(
                pred_ds, request.tracking_csv_path
            )
        except Exception as exc:
            warnings_list.append(f"Tracking CSV evaluation failed: {exc}")

    if request.include_kinematics and request.predictions_source:
        try:
            from annolid.postprocessing.pose_kinematics import (
                analyze_pose_kinematics,
                write_pose_kinematics_bundle,
            )

            kin = analyze_pose_kinematics(
                request.predictions_source,
                pose_schema=request.pose_schema,
                fps=float(request.fps or 30.0),
            )
            kinematics_dict = kin.to_dict()
            kin_artifacts = write_pose_kinematics_bundle(kin, out_dir / "kinematics")
            for p_str in kin_artifacts.values():
                if str(p_str).lower().endswith(".csv"):
                    csv_paths.append(str(p_str))
        except Exception as exc:
            warnings_list.append(f"Kinematics skipped: {exc}")

    if request.benchmark_json_path:
        bp = Path(request.benchmark_json_path).expanduser().resolve()
        if bp.is_file():
            try:
                bdata = json.loads(bp.read_text(encoding="utf-8"))
                if isinstance(bdata, dict) and isinstance(bdata.get("entries"), list):
                    benchmark_entries = list(bdata["entries"])
            except Exception as exc:
                warnings_list.append(f"Benchmark JSON parse failed: {exc}")

    cfg_dict = (train_summary or {}).get("config") or {}
    kpis: Dict[str, Any] = {
        "backbone": cfg_dict.get("backbone") or "n/a",
        "mode": cfg_dict.get("mode") or "n/a",
        "input_size": cfg_dict.get("input_size"),
        "num_parameters": (train_summary or {}).get("num_parameters"),
        "epochs_trained": (train_summary or {}).get("epochs_trained"),
        "train_seconds": (train_summary or {}).get("train_seconds"),
        "best_val_rmse_px": (train_summary or {}).get("best_val_rmse_px"),
        "inference_fps": (infer_summary or {}).get("fps")
        or (eval_report_dict or {}).get("val_fps_b1"),
        "rmse_px": (eval_report_dict or {}).get("rmse_px"),
        "p50_px": (eval_report_dict or {}).get("p50_px"),
        "p95_px": (eval_report_dict or {}).get("p95_px"),
        "oks_map": (eval_report_dict or {}).get("oks_map"),
        "oks_ap50": (eval_report_dict or {}).get("oks_ap50"),
        "keypoint_f1": (eval_report_dict or {}).get("keypoint_f1"),
        "swap_rate": (eval_report_dict or {}).get("swap_rate"),
        "id_switches": (tracking_eval or {}).get("id_switches"),
    }

    per_kp_rows = list((eval_report_dict or {}).get("per_keypoint") or [])
    if per_kp_rows:
        kp_csv = out_dir / "per_keypoint_metrics.csv"
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(
            [
                "keypoint",
                "matched",
                "gt",
                "recall",
                "rmse_px",
                "p50_px",
                "p90_px",
                "p95_px",
            ]
        )
        for r in per_kp_rows:
            w.writerow(
                [
                    r.get("keypoint"),
                    r.get("matched_count"),
                    r.get("gt_count"),
                    r.get("recall"),
                    r.get("rmse_px"),
                    r.get("p50_px"),
                    r.get("p90_px"),
                    r.get("p95_px"),
                ]
            )
        atomic_write_text(kp_csv, buf.getvalue(), encoding="utf-8")
        csv_paths.append(str(kp_csv))

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    payload = {
        "title": request.title,
        "generated_at": generated_at,
        "kpis": kpis,
        "train_summary": train_summary,
        "inference_summary": infer_summary,
        "evaluation": eval_report_dict,
        "tracking_evaluation": tracking_eval,
        "kinematics": kinematics_dict,
        "benchmark_entries": benchmark_entries,
        "warnings": warnings_list,
    }
    json_path = out_dir / "fastpose_report.json"
    atomic_write_json(json_path, payload, indent=2)

    kin_rows = list((kinematics_dict or {}).get("keypoint_kinematics") or [])
    md_text = _build_fastpose_markdown_report(
        title=request.title,
        generated_at=generated_at,
        kpis=kpis,
        tracking_eval=tracking_eval,
        per_kp_rows=per_kp_rows,
        benchmark_entries=benchmark_entries,
        kin_rows=kin_rows,
    )
    md_path = out_dir / "fastpose_report.md"
    atomic_write_text(md_path, md_text, encoding="utf-8")

    html_doc = _build_fastpose_html_report(
        title=request.title,
        generated_at=generated_at,
        kpis=kpis,
        train_summary=train_summary,
        per_kp_rows=per_kp_rows,
        benchmark_entries=benchmark_entries,
        kin_rows=kin_rows,
    )
    html_path = out_dir / "fastpose_report.html"
    atomic_write_text(html_path, html_doc, encoding="utf-8")

    return FastPoseStudioReportOutcome(
        output_dir=str(out_dir),
        html_path=str(html_path),
        markdown_path=str(md_path),
        json_path=str(json_path),
        csv_paths=tuple(csv_paths),
        kpis=kpis,
        markdown_preview=md_text,
        warnings=tuple(warnings_list),
    )
