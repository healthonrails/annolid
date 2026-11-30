"""Trajectory motion analysis utilities (centroids, smoothed velocity, speed, and plots).

Common motion features supported across tracking pipelines include:
- Speed and traveling distance per frame/second
- Movement direction (radians)
- Rolling velocity correlation across instances
- Savitzky-Golay smoothed velocity respecting frame gaps
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


def _require_pandas():
    import pandas as pd

    return pd


def _require_pyplot():
    import matplotlib.pyplot as plt

    return plt


def _atomic_write_dataframe_csv(df: Any, output_path: Union[str, Path]) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            df.to_csv(handle, index=False)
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


def _load_tracking_dataframe(source: Union[str, Path, Any]):
    pd = _require_pandas()
    if isinstance(source, pd.DataFrame):
        return source.copy()
    return pd.read_csv(source)


def df_to_center_loc(
    tracking_csv: Union[str, Path, Any],
    *,
    return_labels: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, List[str]]]:
    """Load tracking CSV/DataFrame into a `(num_frames, num_instances, 2)` `(x, y)` array.

    Uses `cx`/`cy` columns when present and falls back to bounding-box centers
    from `x1`/`y1`/`x2`/`y2`. Rows are sorted by numeric `frame_number`, and
    `x`/`y` coordinates stay aligned per instance (avoiding MultiIndex reshape
    scrambling).
    """
    pd = _require_pandas()
    df = _load_tracking_dataframe(tracking_csv)
    if "frame_number" not in df.columns or "instance_name" not in df.columns:
        raise ValueError(
            "Tracking data must contain 'frame_number' and 'instance_name' columns."
        )

    work = pd.DataFrame(
        {
            "frame_number": pd.to_numeric(df["frame_number"], errors="coerce"),
            "instance_name": df["instance_name"].fillna("").astype(str).str.strip(),
        }
    )
    if {"cx", "cy"}.issubset(df.columns):
        work["cx"] = pd.to_numeric(df["cx"], errors="coerce")
        work["cy"] = pd.to_numeric(df["cy"], errors="coerce")
    elif {"x1", "y1", "x2", "y2"}.issubset(df.columns):
        work["cx"] = 0.5 * (
            pd.to_numeric(df["x1"], errors="coerce")
            + pd.to_numeric(df["x2"], errors="coerce")
        )
        work["cy"] = 0.5 * (
            pd.to_numeric(df["y1"], errors="coerce")
            + pd.to_numeric(df["y2"], errors="coerce")
        )
    else:
        raise ValueError(
            "Tracking data must contain either ('cx', 'cy') or ('x1', 'y1', 'x2', 'y2') columns."
        )

    work = work.dropna(subset=["frame_number"])
    work = work[work["instance_name"] != ""]
    if work.empty:
        empty = np.empty((0, 0, 2), dtype=np.float64)
        return (empty, []) if return_labels else empty

    work["frame_number"] = work["frame_number"].astype(np.int64)
    pivot_x = work.pivot_table(
        values="cx",
        index="frame_number",
        columns="instance_name",
        aggfunc="mean",
    ).sort_index()
    pivot_y = work.pivot_table(
        values="cy",
        index="frame_number",
        columns="instance_name",
        aggfunc="mean",
    ).reindex(index=pivot_x.index, columns=pivot_x.columns)

    labels = [str(col) for col in pivot_x.columns.tolist()]
    center_loc = np.stack(
        (
            pivot_x.to_numpy(dtype=np.float64),
            pivot_y.to_numpy(dtype=np.float64),
        ),
        axis=-1,
    )
    if return_labels:
        return center_loc, labels
    return center_loc


def _normalize_center_loc_tn2(center_loc: np.ndarray) -> np.ndarray:
    """Normalize `(T, 2)`, `(T, N, 2)`, or legacy `(T, 2, N)` arrays to `(T, N, 2)`."""
    arr = np.asarray(center_loc, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr[:, np.newaxis, :]
    if arr.ndim == 3:
        if arr.shape[2] == 2:
            return arr
        if arr.shape[1] == 2:
            return np.transpose(arr, (0, 2, 1))
    raise ValueError(
        f"Expected center_loc with shape (T, 2), (T, N, 2), or (T, 2, N); got {arr.shape}"
    )


def plot_center_locations(
    center_loc: np.ndarray,
    labels: Optional[Sequence[str]] = None,
    *,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
):
    """Plot center coordinates over time and 2D spatial tracks for one or more objects.

    Accepts `(num_frames, num_objects, 2)` (returned by `df_to_center_loc`) as well
    as legacy `(num_frames, 2, num_objects)` and single-object `(num_frames, 2)`.
    """
    plt = _require_pyplot()
    coords = _normalize_center_loc_tn2(center_loc)
    num_objects = coords.shape[1]

    if labels is None:
        resolved_labels = [f"object-{i}" for i in range(num_objects)]
    else:
        resolved_labels = [str(lbl) for lbl in labels]

    fig1, ax1 = plt.subplots(figsize=(12, 5))
    for i in range(num_objects):
        lbl = resolved_labels[i] if i < len(resolved_labels) else f"object-{i}"
        ax1.plot(coords[:, i, 0], color=f"C{i % 10}", label=f"{lbl} (x)")
        ax1.plot(
            -1.0 * coords[:, i, 1],
            color=f"C{i % 10}",
            linestyle="--",
            alpha=0.7,
            label=f"{lbl} (-y)",
        )
    if num_objects > 0:
        ax1.legend(loc="best")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("Position (px)")
    ax1.set_title("Center locations")

    fig2, ax2 = plt.subplots(figsize=(7, 7))
    for i in range(num_objects):
        lbl = resolved_labels[i] if i < len(resolved_labels) else f"object-{i}"
        ax2.plot(
            coords[:, i, 0],
            coords[:, i, 1],
            color=f"C{i % 10}",
            label=lbl,
        )
    if num_objects > 0:
        ax2.legend(loc="best")
    if xlim is not None:
        ax2.set_xlim(*xlim)
    if ylim is not None:
        ax2.set_ylim(*ylim)
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_xlabel("X (px)")
    ax2.set_ylabel("Y (px)")
    ax2.set_title("Center tracks")

    return [fig1, fig2]


def calculate_correlation(
    data_x: Sequence[float] | np.ndarray,
    data_y: Sequence[float] | np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Calculate the rolling Pearson correlation between two 1D time series."""
    win = int(window_size)
    if win < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    pd = _require_pandas()
    series_x = pd.Series(np.asarray(data_x, dtype=np.float64))
    series_y = pd.Series(np.asarray(data_y, dtype=np.float64))
    return series_y.rolling(win).corr(series_x).to_numpy(dtype=np.float64)


def plot_center_tracks_and_velocities(
    center_loc: np.ndarray,
    center_vel: np.ndarray,
    *,
    instance_index: int = 0,
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = None,
    show: bool = False,
):
    """Plot a trajectory alongside a scatter track colored by velocity magnitude."""
    plt = _require_pyplot()
    coords = _normalize_center_loc_tn2(center_loc)
    idx = max(0, min(int(instance_index), coords.shape[1] - 1))
    xy = coords[:, idx, :]

    vel = np.asarray(center_vel, dtype=np.float64)
    if vel.ndim == 3:
        vel_mag = np.linalg.norm(vel[:, idx, :], axis=-1)
    elif vel.ndim == 2 and vel.shape[1] == 2 and coords.shape[1] == 1:
        vel_mag = np.linalg.norm(vel, axis=-1)
    elif vel.ndim == 2:
        vel_mag = vel[:, min(idx, vel.shape[1] - 1)]
    else:
        vel_mag = vel.ravel()

    finite_vel = vel_mag[np.isfinite(vel_mag)]
    resolved_vmax = (
        float(vmax)
        if vmax is not None
        else (
            max(1e-6, float(np.percentile(finite_vel, 95)))
            if finite_vel.size > 0
            else 10.0
        )
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    ax1.plot(xy[:, 0], xy[:, 1])
    ax1.set_aspect("equal", adjustable="datalim")
    ax1.set_title("Center tracks")
    ax1.set_xlabel("X (px)")
    ax1.set_ylabel("Y (px)")

    sc = ax2.scatter(
        xy[:, 0],
        xy[:, 1],
        c=vel_mag,
        s=6,
        vmin=vmin,
        vmax=resolved_vmax,
    )
    ax2.set_aspect("equal", adjustable="datalim")
    ax2.set_title("Center tracks colored by velocity magnitude")
    ax2.set_xlabel("X (px)")
    ax2.set_ylabel("Y (px)")
    fig.colorbar(sc, ax=ax2, label="Velocity")
    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_covariance(
    center_vel1: np.ndarray,
    center_vel2: np.ndarray,
    *,
    window_size: int = 50,
    show: bool = False,
):
    """Plot two velocity time series and their rolling Pearson correlation."""
    plt = _require_pyplot()
    v1 = np.asarray(center_vel1, dtype=np.float64)
    v2 = np.asarray(center_vel2, dtype=np.float64)
    eff_win = max(2, min(int(window_size), min(len(v1), len(v2))))
    corr_vel = (
        calculate_correlation(v1, v2, window_size=eff_win)
        if min(len(v1), len(v2)) >= 2
        else np.array([], dtype=np.float64)
    )

    fig, ax = plt.subplots(2, 1, sharex=True, figsize=(14, 6))
    ax[0].plot(v1, "y", label="Instance 1")
    ax[0].plot(v2, "g", label="Instance 2")
    ax[0].legend()
    ax[0].set_title("Forward Velocity")

    ax[1].plot(corr_vel, "c")
    ax[1].set_ylim(-1.2, 1.2)
    ax[1].set_title(f"Rolling Velocity Correlation (window={eff_win})")
    ax[1].set_xlabel("Frame")

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def plot_center_velocities(
    center_loc: np.ndarray,
    center_vel: np.ndarray,
    *,
    instance_index: int = 0,
    vmax: Optional[float] = None,
    show: bool = False,
):
    """Plot x/y center positions and velocity heatmap strip for an instance."""
    plt = _require_pyplot()
    coords = _normalize_center_loc_tn2(center_loc)
    idx = max(0, min(int(instance_index), coords.shape[1] - 1))
    vel = np.asarray(center_vel, dtype=np.float64)
    vel_1d = vel[:, min(idx, vel.shape[1] - 1)] if vel.ndim == 2 else vel.ravel()
    finite_vel = vel_1d[np.isfinite(vel_1d)]
    resolved_vmax = (
        float(vmax)
        if vmax is not None
        else (
            max(1e-6, float(np.percentile(finite_vel, 95)))
            if finite_vel.size > 0
            else 10.0
        )
    )

    fig = plt.figure(figsize=(14, 7))
    ax1 = fig.add_subplot(211)
    ax1.plot(coords[:, idx, 0], "k", label="x")
    ax1.plot(-1.0 * coords[:, idx, 1], "b", alpha=0.8, label="-y")
    ax1.legend()
    ax1.set_title("Center Positions")

    ax2 = fig.add_subplot(212, sharex=ax1)
    ax2.imshow(vel_1d[:, np.newaxis].T, aspect="auto", vmin=0.0, vmax=resolved_vmax)
    ax2.set_yticks([])
    ax2.set_title("Velocity")
    ax2.set_xlabel("Frame")

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def _savgol_first_derivative(
    segment: np.ndarray, window_length: int, polyorder: int
) -> np.ndarray:
    """Compute first derivative along axis=0 via Savitzky-Golay (SciPy optional)."""
    try:
        from scipy.signal import savgol_filter

        return np.asarray(
            savgol_filter(
                segment,
                window_length=window_length,
                polyorder=polyorder,
                deriv=1,
                axis=0,
            ),
            dtype=np.float64,
        )
    except ImportError:
        pass

    # Pure-NumPy Savitzky-Golay 1st-derivative matching scipy mode='interp'.
    half = window_length // 2
    t_local = np.arange(-half, half + 1, dtype=np.float64)
    vander = np.vander(t_local, N=polyorder + 1, increasing=True)
    # Row 1 of pinv(vander) gives d/dt at t=0; reverse for discrete convolution.
    kernel = np.linalg.pinv(vander)[1][::-1]

    t_edge = np.arange(window_length, dtype=np.float64)
    out = np.empty_like(segment, dtype=np.float64)
    for col in range(segment.shape[1]):
        series = segment[:, col]
        deriv = np.convolve(series, kernel, mode="same")
        left_poly = np.polyder(
            np.polyfit(t_edge, series[:window_length], deg=polyorder)
        )
        deriv[:half] = np.polyval(left_poly, t_edge[:half])
        right_poly = np.polyder(
            np.polyfit(t_edge, series[-window_length:], deg=polyorder)
        )
        deriv[-half:] = np.polyval(right_poly, t_edge[-half:])
        out[:, col] = deriv
    return out


def calculate_smoothed_velocity(
    node_locations: np.ndarray,
    win: int = 25,
    poly: int = 3,
    *,
    frames: Optional[np.ndarray] = None,
    fps: float = 1.0,
) -> np.ndarray:
    """Calculate smoothed velocity magnitude from a `(frames, D)` trajectory array.

    Uses Savitzky-Golay differentiation within contiguous, finite runs so short
    tracks, NaN entries, or non-contiguous frame gaps never crash or smear
    derivatives across gaps.

    Parameters
    ----------
    node_locations : np.ndarray
        2D array with shape `(num_frames, D)` (typically `(num_frames, 2)`).
    win : int, optional
        Desired Savitzky-Golay window length (automatically clamped to an odd
        window `<= segment_length` for short contiguous runs). Default is 25.
    poly : int, optional
        Polynomial order for Savitzky-Golay fitting. Default is 3.
    frames : np.ndarray, optional
        1D integer frame indices corresponding to each row of `node_locations`.
        When provided, temporal smoothing is split across frame gaps (`diff != 1`).
    fps : float, optional
        Sampling rate multiplier (frames per second). Defaults to `1.0` (px/frame).

    Returns
    -------
    np.ndarray
        1D float64 array of velocity magnitudes with length `len(node_locations)`.
    """
    fps_f = float(fps)
    if not math.isfinite(fps_f) or fps_f <= 0.0:
        raise ValueError(f"fps must be a positive finite number, got {fps}")

    arr = np.asarray(node_locations, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D node_locations array, got shape {arr.shape}")

    n = arr.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    if n == 1:
        return np.array(
            [0.0 if np.all(np.isfinite(arr[0])) else np.nan], dtype=np.float64
        )

    frame_arr: Optional[np.ndarray] = None
    if frames is not None:
        frame_arr = np.asarray(frames, dtype=np.int64).ravel()
        if frame_arr.shape[0] != n:
            raise ValueError(
                f"frames length ({frame_arr.shape[0]}) must match node_locations ({n})"
            )

    req_win = max(1, int(win))
    if req_win % 2 == 0:
        req_win = max(1, req_win - 1)
    req_poly = max(1, int(poly))

    finite_row = np.all(np.isfinite(arr), axis=1)
    velocities = np.full(n, np.nan, dtype=np.float64)

    # Partition into maximal contiguous finite segments.
    idx = 0
    while idx < n:
        if not finite_row[idx]:
            idx += 1
            continue
        start = idx
        idx += 1
        while idx < n and finite_row[idx]:
            if frame_arr is not None and (frame_arr[idx] - frame_arr[idx - 1]) != 1:
                break
            idx += 1
        end = idx
        seg = arr[start:end]
        seg_len = end - start
        if seg_len == 1:
            velocities[start] = 0.0
            continue

        eff_win = min(req_win, seg_len)
        if eff_win % 2 == 0:
            eff_win -= 1

        if eff_win >= 3:
            eff_poly = min(req_poly, eff_win - 1)
            deriv = _savgol_first_derivative(seg, eff_win, eff_poly)
        else:
            deriv = np.gradient(seg, axis=0)

        velocities[start:end] = np.linalg.norm(deriv, axis=1) * fps_f

    return velocities


def calculate_object_motion(
    csv_path: Union[str, Path, Any],
    fps: float,
    save_path: Optional[Union[str, Path]] = None,
    *,
    position_source: str = "box_center",
) -> List[Dict[str, Any]]:
    """Calculate per-step speed, direction, and traveling distance per tracked instance.

    Accounts for actual frame gaps (`dt = (frame_end - frame_start) / fps`),
    skips duplicate/non-increasing frames and non-finite coordinates, and writes
    `save_path` atomically once after all instances are processed.

    Args:
        csv_path: Path to a tracking CSV or a preloaded DataFrame.
        fps: Video frame rate (must be positive and finite).
        save_path: Optional output CSV path written atomically once complete.
        position_source: Which reference point to track per detection:
            - ``"box_center"`` (default): bounding-box center ``((x1+x2)/2, (y1+y2)/2)``,
              falling back to ``(cx, cy)`` if box corners are absent.
            - ``"centroid"``: ``(cx, cy)`` columns, falling back to bounding-box center.
            - ``"top_left"``: legacy ``(x1, y1)`` bounding-box corner.
    """
    fps_f = float(fps)
    if not math.isfinite(fps_f) or fps_f <= 0.0:
        raise ValueError(f"fps must be a positive finite number, got {fps}")

    pos_mode = str(position_source or "box_center").strip().lower()
    if pos_mode not in {"box_center", "centroid", "top_left"}:
        raise ValueError(
            f"Unsupported position_source={position_source!r}; "
            "expected 'box_center', 'centroid', or 'top_left'."
        )

    pd = _require_pandas()
    df = _load_tracking_dataframe(csv_path)
    if "instance_name" not in df.columns or "frame_number" not in df.columns:
        raise ValueError(
            "Tracking CSV must contain 'instance_name' and 'frame_number' columns."
        )

    has_boxes = {"x1", "y1", "x2", "y2"}.issubset(df.columns)
    has_centers = {"cx", "cy"}.issubset(df.columns)
    if pos_mode == "top_left" and not has_boxes:
        raise ValueError(
            "position_source='top_left' requires ('x1', 'y1', 'x2', 'y2') columns."
        )
    if not has_boxes and not has_centers:
        raise ValueError(
            "Tracking CSV must contain ('x1', 'y1', 'x2', 'y2') or ('cx', 'cy') columns."
        )

    work = df.copy()
    work["frame_number"] = pd.to_numeric(work["frame_number"], errors="coerce")
    work["instance_name"] = work["instance_name"].fillna("").astype(str).str.strip()
    if has_boxes:
        for col in ("x1", "y1", "x2", "y2"):
            work[col] = pd.to_numeric(work[col], errors="coerce")
    if has_centers:
        for col in ("cx", "cy"):
            work[col] = pd.to_numeric(work[col], errors="coerce")

    work = work.dropna(subset=["frame_number"])
    work = work[work["instance_name"] != ""]

    objects: List[Dict[str, Any]] = []
    for instance_name, instance in work.groupby("instance_name", sort=True):
        inst_df = instance.sort_values(by="frame_number", kind="mergesort")
        inst_df = inst_df.drop_duplicates(subset=["frame_number"], keep="last")
        frames = inst_df["frame_number"].to_numpy(dtype=np.float64)

        if has_boxes:
            x1 = inst_df["x1"].to_numpy(dtype=np.float64)
            y1 = inst_df["y1"].to_numpy(dtype=np.float64)
            x2 = inst_df["x2"].to_numpy(dtype=np.float64)
            y2 = inst_df["y2"].to_numpy(dtype=np.float64)
            box_cx = 0.5 * (x1 + x2)
            box_cy = 0.5 * (y1 + y2)
        else:
            cx_only = inst_df["cx"].to_numpy(dtype=np.float64)
            cy_only = inst_df["cy"].to_numpy(dtype=np.float64)
            x1 = x2 = box_cx = cx_only
            y1 = y2 = box_cy = cy_only

        if pos_mode == "top_left":
            px, py = x1, y1
        elif pos_mode == "centroid" and has_centers:
            px = inst_df["cx"].to_numpy(dtype=np.float64)
            py = inst_df["cy"].to_numpy(dtype=np.float64)
            if has_boxes:
                bad_c = ~(np.isfinite(px) & np.isfinite(py))
                px = np.where(bad_c, box_cx, px)
                py = np.where(bad_c, box_cy, py)
        else:
            px, py = box_cx, box_cy
            if has_centers and has_boxes:
                cx_alt = inst_df["cx"].to_numpy(dtype=np.float64)
                cy_alt = inst_df["cy"].to_numpy(dtype=np.float64)
                bad_box = ~(np.isfinite(px) & np.isfinite(py))
                px = np.where(bad_box, cx_alt, px)
                py = np.where(bad_box, cy_alt, py)

        for i in range(1, len(frames)):
            f_prev = frames[i - 1]
            f_curr = frames[i]
            frame_diff = f_curr - f_prev
            if not (math.isfinite(frame_diff) and frame_diff > 0.0):
                continue
            if not (
                math.isfinite(px[i - 1])
                and math.isfinite(py[i - 1])
                and math.isfinite(px[i])
                and math.isfinite(py[i])
            ):
                continue

            dx = float(px[i] - px[i - 1])
            dy = float(py[i] - py[i - 1])
            distance = float(math.hypot(dx, dy))
            time_diff = float(frame_diff) / fps_f
            speed = distance / time_diff
            direction = float(math.atan2(dy, dx))

            prev_box = [
                float(x1[i - 1]),
                float(y1[i - 1]),
                float(x2[i - 1]),
                float(y2[i - 1]),
            ]
            curr_box = [
                float(x1[i]),
                float(y1[i]),
                float(x2[i]),
                float(y2[i]),
            ]
            frame_start_val: Any = (
                int(f_prev) if float(f_prev).is_integer() else float(f_prev)
            )
            frame_end_val: Any = (
                int(f_curr) if float(f_curr).is_integer() else float(f_curr)
            )

            objects.append(
                {
                    "instance_name": str(instance_name),
                    "frame_start": frame_start_val,
                    "frame_end": frame_end_val,
                    "box_start": prev_box,
                    "box_end": curr_box,
                    "speed": speed,
                    "direction": direction,
                    "distance": distance,
                }
            )

    if save_path:
        columns = [
            "instance_name",
            "frame_start",
            "frame_end",
            "box_start",
            "box_end",
            "speed",
            "direction",
            "distance",
        ]
        out_df = pd.DataFrame(objects, columns=columns)
        _atomic_write_dataframe_csv(out_df, save_path)

    return objects


if __name__ == "__main__":
    tracking_csv = "mask_rcnn_tracking_results_with_segmenation.csv"
    fps = 30
    motions = calculate_object_motion(
        tracking_csv, fps, tracking_csv.replace(".csv", "_speed.csv")
    )
