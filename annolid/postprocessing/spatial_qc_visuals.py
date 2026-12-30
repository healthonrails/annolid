"""Median background frames, background-anchored trace overlays, occupancy heatmaps, and batch QC contact sheets.

Lean NumPy + OpenCV + stdlib implementation (zero Matplotlib/SciPy/PyTorch imports)
suitable for ``annolid[gui]`` and frozen desktop bundles.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import html
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from annolid.postprocessing._video_frame_ops import crop_and_downsample_frame
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    load_zone_shapes,
    rasterize_exclusion_masks,
)
from annolid.utils.atomic_io import atomic_write_text

__all__ = [
    "SpatialQCError",
    "BatchSpatialQCEntry",
    "compute_median_background",
    "render_trajectory_on_background",
    "render_occupancy_heatmap",
    "save_image_atomically",
    "build_batch_spatial_qc_contact_sheet",
]

# Distinct BGR track colors (high contrast over grayscale/arena backgrounds)
_TRACK_PALETTE_BGR: Tuple[Tuple[int, int, int], ...] = (
    (60, 80, 235),  # red-orange
    (235, 130, 37),  # blue
    (105, 185, 16),  # green
    (11, 158, 245),  # amber
    (237, 58, 124),  # violet
    (178, 145, 8),  # cyan-teal
)


class SpatialQCError(ValueError):
    """Raised when spatial QC visual inputs cannot be loaded or rendered."""


def save_image_atomically(image_bgr: np.ndarray, output_path: Union[Path, str]) -> Path:
    """Write a BGR/gray OpenCV image atomically using a sibling temp file + ``os.replace``."""
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image_bgr)
    if not ok:
        raise SpatialQCError(f"Failed encoding image for {target}")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.stem}.",
            suffix=suffix,
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded.tobytes())
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def _apply_crop_and_scale(
    frame: np.ndarray,
    *,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
) -> np.ndarray:
    return crop_and_downsample_frame(
        frame,
        crop_box=crop_box,
        downsample_scale=downsample_scale,
    )


def compute_median_background(
    video_path: Union[Path, str],
    *,
    num_frames: int = 50,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    frames: Optional[Sequence[int]] = None,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
    grayscale: bool = False,
) -> np.ndarray:
    """Compute a pixel-wise median background frame from sampled video frames.

    Removes moving animals from the arena image whenever the subject does not
    remain stationary in one spot for more than half of the sampled frames.
    """
    src = Path(video_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to open video file: {src}")

    try:
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        s_idx = max(0, int(start_frame))
        if total_frames > 0:
            s_idx = min(s_idx, total_frames - 1)
        if frames is not None and len(frames) > 0:
            target_indices = sorted(
                {
                    min(max(0, int(f)), total_frames - 1)
                    if total_frames > 0
                    else max(0, int(f))
                    for f in frames
                }
            )
        else:
            e_idx = int(end_frame) if end_frame is not None else total_frames
            if total_frames > 0:
                e_idx = min(e_idx, total_frames)
            if e_idx <= s_idx:
                e_idx = max(s_idx + 1, total_frames)
            count = max(1, min(int(num_frames), max(1, e_idx - s_idx)))
            raw_lin = np.linspace(s_idx, max(s_idx, e_idx - 1), num=count)
            target_indices = sorted({int(round(float(v))) for v in raw_lin})

        collected: List[np.ndarray] = []
        for fidx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if grayscale and frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            elif not grayscale and frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            proc = _apply_crop_and_scale(
                frame,
                crop_box=crop_box,
                downsample_scale=downsample_scale,
            )
            collected.append(proc)

        # Fallback: sequential scan from start if random seeking failed on a legacy codec
        if not collected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            limit = max(1, int(num_frames))
            for _ in range(limit):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if grayscale and frame.ndim == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                elif not grayscale and frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                collected.append(
                    _apply_crop_and_scale(
                        frame,
                        crop_box=crop_box,
                        downsample_scale=downsample_scale,
                    )
                )
    finally:
        cap.release()

    if not collected:
        raise SpatialQCError(
            f"No readable frames found in {src} to build median background."
        )

    stack = np.stack(collected, axis=0)
    median_img = np.median(stack, axis=0)
    return np.clip(np.rint(median_img), 0, 255).astype(np.uint8)


def _draw_dashed_polyline(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int],
    *,
    thickness: int = 2,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    if len(pts) < 2:
        return
    closed = np.vstack([pts, pts[0:1]])
    for i in range(len(closed) - 1):
        p0 = closed[i].astype(np.float64)
        p1 = closed[i + 1].astype(np.float64)
        seg = p1 - p0
        length = float(math.hypot(seg[0], seg[1]))
        if length <= 1e-3:
            continue
        unit = seg / length
        dist = 0.0
        while dist < length:
            a = p0 + unit * dist
            b = p0 + unit * min(length, dist + float(dash_len))
            cv2.line(
                canvas,
                (int(round(a[0])), int(round(a[1]))),
                (int(round(b[0])), int(round(b[1]))),
                color,
                thickness,
                cv2.LINE_AA,
            )
            dist += float(dash_len + gap_len)


def _normalize_trajectories_xy(
    trajectories: Mapping[str, Sequence[Sequence[float]]],
) -> Dict[str, np.ndarray]:
    """Normalize ``{label: [(x, y) | (frame, x, y), ...]}`` into finite ``(N, 2)`` XY arrays."""
    out: Dict[str, np.ndarray] = {}
    for label, pts in trajectories.items():
        xy_rows: List[Tuple[float, float]] = []
        for item in pts:
            if len(item) >= 3:
                x_v, y_v = float(item[1]), float(item[2])
            elif len(item) == 2:
                x_v, y_v = float(item[0]), float(item[1])
            else:
                continue
            if math.isfinite(x_v) and math.isfinite(y_v):
                xy_rows.append((x_v, y_v))
        out[str(label)] = (
            np.asarray(xy_rows, dtype=np.float64)
            if xy_rows
            else np.empty((0, 2), dtype=np.float64)
        )
    return out


def render_trajectory_on_background(
    background: np.ndarray,
    trajectories: Mapping[str, Sequence[Sequence[float]]],
    *,
    zones: Optional[Sequence[ZoneShapeSpec]] = None,
    zone_file: Optional[Union[Path, str]] = None,
    exclusion_masks: Optional[Sequence[ZoneShapeSpec]] = None,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
    title: Optional[str] = None,
    line_thickness: int = 2,
    alpha: float = 0.82,
    output_path: Optional[Union[Path, str]] = None,
) -> np.ndarray:
    """Overlay subject trajectories, dashed positive zones, and exclusion masks onto a background frame."""
    base = (
        cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
        if background.ndim == 2
        else background.copy()
    )
    h, w = base.shape[:2]
    crop_x = float(crop_box[0]) if crop_box is not None else 0.0
    crop_y = float(crop_box[1]) if crop_box is not None else 0.0
    scale = float(downsample_scale) if float(downsample_scale) > 0.0 else 1.0

    all_zones: List[ZoneShapeSpec] = list(zones or [])
    if zone_file is not None:
        import json

        zf = Path(zone_file).expanduser().resolve()
        if zf.is_file():
            all_zones.extend(
                load_zone_shapes(json.loads(zf.read_text(encoding="utf-8")))
            )

    positive_zones = [z for z in all_zones if not z.is_exclusion_mask]
    excl_specs = list(exclusion_masks or []) + [
        z for z in all_zones if z.is_exclusion_mask
    ]

    # Shade exclusion masks first
    if excl_specs:
        excl_bool = rasterize_exclusion_masks(
            excl_specs,
            (h, w),
            crop_box=crop_box,
            downsample_scale=scale,
        )
        if np.any(excl_bool):
            tint = base.copy()
            tint[excl_bool] = (30, 30, 175)
            base = cv2.addWeighted(base, 0.7, tint, 0.3, 0.0)

    # Draw positive zones with light fill + dashed border + label
    if positive_zones:
        zone_layer = base.copy()
        for z_spec in positive_zones:
            pts_raw = z_spec.analysis_points
            if len(pts_raw) < 3:
                continue
            pts = np.asarray(pts_raw, dtype=np.float64)
            pts[:, 0] = (pts[:, 0] - crop_x) * scale
            pts[:, 1] = (pts[:, 1] - crop_y) * scale
            poly_i32 = np.rint(pts).astype(np.int32)
            cv2.fillPoly(zone_layer, [poly_i32], (245, 220, 90))
        base = cv2.addWeighted(base, 0.85, zone_layer, 0.15, 0.0)
        for z_spec in positive_zones:
            pts_raw = z_spec.analysis_points
            if len(pts_raw) < 3:
                continue
            pts = np.asarray(pts_raw, dtype=np.float64)
            pts[:, 0] = (pts[:, 0] - crop_x) * scale
            pts[:, 1] = (pts[:, 1] - crop_y) * scale
            _draw_dashed_polyline(base, pts, (255, 230, 80), thickness=2)
            cx = int(round(float(np.mean(pts[:, 0]))))
            cy = int(round(float(np.mean(pts[:, 1]))))
            cv2.putText(
                base,
                z_spec.display_label[:20],
                (max(4, min(w - 80, cx - 20)), max(16, min(h - 6, cy))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 245, 160),
                1,
                cv2.LINE_AA,
            )

    # Draw trajectories with semi-transparent blending
    norm_tracks = _normalize_trajectories_xy(trajectories)
    track_layer = base.copy()
    for idx, (inst_name, xy) in enumerate(sorted(norm_tracks.items())):
        if len(xy) == 0:
            continue
        color = _TRACK_PALETTE_BGR[idx % len(_TRACK_PALETTE_BGR)]
        mapped = np.empty_like(xy)
        mapped[:, 0] = np.clip((xy[:, 0] - crop_x) * scale, 0.0, float(max(0, w - 1)))
        mapped[:, 1] = np.clip((xy[:, 1] - crop_y) * scale, 0.0, float(max(0, h - 1)))
        pts_i32 = np.rint(mapped).astype(np.int32).reshape(-1, 1, 2)
        if len(pts_i32) >= 2:
            cv2.polylines(
                track_layer,
                [pts_i32],
                isClosed=False,
                color=color,
                thickness=max(1, int(line_thickness)),
                lineType=cv2.LINE_AA,
            )
        sx, sy = int(pts_i32[0, 0, 0]), int(pts_i32[0, 0, 1])
        cv2.circle(track_layer, (sx, sy), 4, color, -1, cv2.LINE_AA)
        cv2.circle(track_layer, (sx, sy), 5, (255, 255, 255), 1, cv2.LINE_AA)

    eff_alpha = max(0.1, min(1.0, float(alpha)))
    rendered = cv2.addWeighted(base, 1.0 - eff_alpha, track_layer, eff_alpha, 0.0)

    if title:
        cv2.rectangle(
            rendered, (6, 6), (min(w - 6, 16 + len(title) * 8), 30), (15, 23, 42), -1
        )
        cv2.putText(
            rendered,
            title[:64],
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    if output_path is not None:
        save_image_atomically(rendered, output_path)
    return rendered


def render_occupancy_heatmap(
    shape_hw: Tuple[int, int],
    trajectories: Mapping[str, Sequence[Sequence[float]]],
    *,
    sigma: Optional[float] = None,
    background: Optional[np.ndarray] = None,
    blend_alpha: float = 0.6,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    downsample_scale: float = 1.0,
    title: Optional[str] = None,
    output_path: Optional[Union[Path, str]] = None,
) -> np.ndarray:
    """Render a Gaussian-smoothed spatial occupancy heatmap (bounds-safe and NaN-safe)."""
    h, w = max(1, int(shape_hw[0])), max(1, int(shape_hw[1]))
    crop_x = float(crop_box[0]) if crop_box is not None else 0.0
    crop_y = float(crop_box[1]) if crop_box is not None else 0.0
    scale = float(downsample_scale) if float(downsample_scale) > 0.0 else 1.0

    acc = np.zeros((h, w), dtype=np.float32)
    norm_tracks = _normalize_trajectories_xy(trajectories)
    for xy in norm_tracks.values():
        if len(xy) == 0:
            continue
        xs = np.rint((xy[:, 0] - crop_x) * scale).astype(np.int64)
        ys = np.rint((xy[:, 1] - crop_y) * scale).astype(np.int64)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if np.any(valid):
            np.add.at(acc, (ys[valid], xs[valid]), 1.0)

    eff_sigma = (
        float(sigma)
        if (sigma is not None and float(sigma) > 0.0)
        else max(2.0, 0.04 * float(0.5 * (h + w)))
    )
    if float(acc.max()) > 0.0:
        blurred = cv2.GaussianBlur(acc, (0, 0), sigmaX=eff_sigma, sigmaY=eff_sigma)
        peak = float(blurred.max())
        norm_u8 = (
            np.clip(np.rint((blurred / peak) * 255.0), 0, 255).astype(np.uint8)
            if peak > 0.0
            else np.zeros((h, w), dtype=np.uint8)
        )
    else:
        norm_u8 = np.zeros((h, w), dtype=np.uint8)

    cmap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    heat_bgr = cv2.applyColorMap(norm_u8, cmap)

    if background is not None:
        bg = (
            cv2.cvtColor(background, cv2.COLOR_GRAY2BGR)
            if background.ndim == 2
            else background.copy()
        )
        if bg.shape[:2] != (h, w):
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
        eff_alpha = max(0.0, min(1.0, float(blend_alpha)))
        # Keep zero-occupancy background unobstructed while blending hot regions
        intensity = (norm_u8.astype(np.float32) / 255.0)[..., None] * eff_alpha
        rendered = np.clip(
            bg.astype(np.float32) * (1.0 - intensity)
            + heat_bgr.astype(np.float32) * intensity,
            0.0,
            255.0,
        ).astype(np.uint8)
    else:
        rendered = heat_bgr

    if title:
        cv2.rectangle(
            rendered, (6, 6), (min(w - 6, 16 + len(title) * 8), 30), (15, 23, 42), -1
        )
        cv2.putText(
            rendered,
            title[:64],
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    if output_path is not None:
        save_image_atomically(rendered, output_path)
    return rendered


@dataclass(frozen=True)
class BatchSpatialQCEntry:
    """One video/arena row for a cohort spatial QC contact sheet."""

    session_id: str
    trace_image_path: str
    heatmap_image_path: str
    status: str = "PASS"
    metrics: Dict[str, Any] = field(default_factory=dict)
    warnings: Tuple[str, ...] = ()


def _png_file_to_data_uri(path: Union[Path, str]) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    return f"data:{mime};base64,{b64}"


def build_batch_spatial_qc_contact_sheet(
    entries: Sequence[BatchSpatialQCEntry],
    output_html: Union[Path, str],
    *,
    title: str = "Annolid Batch Spatial QC Contact Sheet",
    output_png: Optional[Union[Path, str]] = None,
    thumb_width: int = 360,
) -> Dict[str, str]:
    """Generate a self-contained HTML contact sheet (and optional PNG grid) of traces & heatmaps."""
    html_target = Path(output_html).expanduser().resolve()
    html_target.parent.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    cards_html: List[str] = []
    stitched_rows: List[np.ndarray] = []

    for entry in entries:
        trace_uri = _png_file_to_data_uri(entry.trace_image_path)
        heat_uri = _png_file_to_data_uri(entry.heatmap_image_path)
        status_norm = str(entry.status or "PASS").upper()
        badge_cls = (
            "badge-ok"
            if status_norm == "PASS"
            else ("badge-warn" if status_norm == "WARN" else "badge-fail")
        )
        metrics_html = "".join(
            f'<span class="metric"><b>{html.escape(str(k))}:</b> {html.escape(str(v))}</span>'
            for k, v in entry.metrics.items()
        )
        warn_html = ""
        if entry.warnings:
            warn_items = "".join(
                f"<li>{html.escape(str(w))}</li>" for w in entry.warnings
            )
            warn_html = f'<ul class="warn-list">{warn_items}</ul>'

        cards_html.append(
            f"""
            <section class="session-card">
              <div class="card-head">
                <h2>{html.escape(entry.session_id)}</h2>
                <span class="badge {badge_cls}">{html.escape(status_norm)}</span>
              </div>
              <div class="metrics-bar">{metrics_html}</div>
              {warn_html}
              <div class="img-pair">
                <figure>
                  <img src="{trace_uri or ""}" alt="Trace on median background" />
                  <figcaption>Trajectory &amp; Zones on Median Reference</figcaption>
                </figure>
                <figure>
                  <img src="{heat_uri or ""}" alt="Occupancy heatmap" />
                  <figcaption>Spatial Occupancy Heatmap</figcaption>
                </figure>
              </div>
            </section>
            """
        )

        if output_png is not None:
            t_img = cv2.imread(str(entry.trace_image_path))
            h_img = cv2.imread(str(entry.heatmap_image_path))
            if t_img is not None and h_img is not None:
                tw = max(120, int(thumb_width))
                th = max(80, int(round(t_img.shape[0] * (tw / max(1, t_img.shape[1])))))
                t_res = cv2.resize(t_img, (tw, th), interpolation=cv2.INTER_AREA)
                h_res = cv2.resize(h_img, (tw, th), interpolation=cv2.INTER_AREA)
                pair = np.hstack([t_res, h_res])
                header = np.full((28, pair.shape[1], 3), (24, 32, 48), dtype=np.uint8)
                cv2.putText(
                    header,
                    f"{entry.session_id} [{status_norm}]",
                    (10, 19),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (240, 244, 248),
                    1,
                    cv2.LINE_AA,
                )
                stitched_rows.append(np.vstack([header, pair]))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin: 0 0 12px 0; font-size: 20px; }}
  .subtitle {{ color: #94a3b8; margin-bottom: 18px; font-size: 13px; }}
  .session-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }}
  .card-head h2 {{ margin: 0; font-size: 15px; }}
  .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge-ok {{ background: #065f46; color: #d1fae5; }}
  .badge-warn {{ background: #92400e; color: #fef3c7; }}
  .badge-fail {{ background: #991b1b; color: #fee2e2; }}
  .metrics-bar {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: #cbd5e1; margin-bottom: 10px; }}
  .warn-list {{ margin: 0 0 10px 18px; padding: 0; color: #fcd34d; font-size: 12px; }}
  .img-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  figure {{ margin: 0; background: #0f172a; padding: 8px; border-radius: 6px; text-align: center; }}
  figure img {{ max-width: 100%; height: auto; border-radius: 4px; }}
  figcaption {{ margin-top: 6px; font-size: 11px; color: #94a3b8; }}
</style>
</head>
<body>
  <h1>{html.escape(title)}</h1>
  <div class="subtitle">{len(entries)} session(s) audited</div>
  {"".join(cards_html)}
</body>
</html>
"""
    atomic_write_text(html_target, doc, encoding="utf-8")
    artifacts["contact_sheet_html"] = str(html_target)

    if output_png is not None and stitched_rows:
        max_w = max(r.shape[1] for r in stitched_rows)
        padded: List[np.ndarray] = []
        for row in stitched_rows:
            if row.shape[1] < max_w:
                pad = np.full(
                    (row.shape[0], max_w - row.shape[1], 3),
                    (15, 23, 42),
                    dtype=np.uint8,
                )
                row = np.hstack([row, pad])
            padded.append(row)
        grid = np.vstack(padded)
        png_target = save_image_atomically(grid, output_png)
        artifacts["contact_sheet_png"] = str(png_target)

    return artifacts
