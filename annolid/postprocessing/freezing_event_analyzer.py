from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import tempfile
from typing import Optional, Union

import numpy as np
import pandas as pd


def _atomic_write_csv(df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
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


class FreezingEventAnalyzer:
    """
    A class to analyze freezing events in tracked data from a CSV file or DataFrame.

    Attributes:
        file_path (str | Path | pd.DataFrame): Path to the CSV file or a preloaded DataFrame.
        instance_name (str): The name of the instance to analyze.
        threshold (float): The threshold for the motion index to consider as freezing.
        min_duration (int): Minimum duration (in frames) to consider a freezing event.
        max_gap_frames (int): Maximum frame index delta between consecutive freezing
            observations to remain in the same bout (default 1 = strictly contiguous).
        fps (Optional[float]): Optional frame rate used to synthesize `start_time` /
            `end_time` (in seconds) when the input lacks a timestamp column.
    """

    def __init__(
        self,
        file_path: Union[str, Path, pd.DataFrame],
        instance_name: str,
        threshold: float = 0.5,
        min_duration: int = 10,
        *,
        max_gap_frames: int = 1,
        fps: Optional[float] = None,
    ):
        threshold_f = float(threshold)
        if not math.isfinite(threshold_f) or threshold_f < 0.0:
            raise ValueError(f"threshold must be finite and >= 0, got {threshold}")
        if fps is not None:
            fps_f = float(fps)
            if not math.isfinite(fps_f) or fps_f <= 0.0:
                raise ValueError(f"fps must be positive and finite, got {fps}")
            self.fps: Optional[float] = fps_f
        else:
            self.fps = None

        self.file_path = file_path
        self.instance_name = instance_name
        self.threshold = threshold_f
        self.min_duration = max(1, int(min_duration))
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.data: pd.DataFrame = pd.DataFrame()
        self.instance_data: pd.DataFrame = pd.DataFrame()

    def load_data(self) -> pd.DataFrame:
        """Loads the CSV data into a DataFrame (or copies a provided DataFrame)."""
        if isinstance(self.file_path, pd.DataFrame):
            self.data = self.file_path.copy()
        else:
            self.data = pd.read_csv(self.file_path)
        return self.data

    def preprocess_data(self) -> None:
        """Filters and sorts data for the specified instance."""
        required = ("instance_name", "frame_number", "motion_index")
        missing = [col for col in required if col not in self.data.columns]
        if missing:
            raise ValueError(
                f"Tracking data missing required column(s): {', '.join(missing)}"
            )

        filtered = self.data[self.data["instance_name"] == self.instance_name].copy()
        if filtered.empty:
            self.instance_data = filtered
            return
        filtered["frame_number"] = pd.to_numeric(
            filtered["frame_number"], errors="coerce"
        )
        filtered["motion_index"] = pd.to_numeric(
            filtered["motion_index"], errors="coerce"
        )
        filtered = filtered.dropna(subset=["frame_number"])
        if not filtered.empty:
            filtered["frame_number"] = filtered["frame_number"].astype(int)
            filtered = filtered.sort_values("frame_number", kind="mergesort")
            filtered = filtered.drop_duplicates(subset=["frame_number"], keep="last")
        self.instance_data = filtered.reset_index(drop=True)

    def identify_freezing_events(self) -> None:
        """Identifies and marks freezing events based on threshold, continuity, and duration."""
        if self.instance_data.empty:
            self.instance_data["is_freezing"] = pd.Series(dtype=bool)
            self.instance_data["freezing_group"] = pd.Series(dtype=int)
            self.instance_data["freezing_event"] = pd.Series(dtype=bool)
            return

        motion_vals = self.instance_data["motion_index"].to_numpy(dtype=np.float64)
        is_freezing = pd.Series(
            np.isfinite(motion_vals)
            & (motion_vals >= 0.0)
            & (motion_vals < self.threshold),
            index=self.instance_data.index,
            dtype=bool,
        )
        self.instance_data["is_freezing"] = is_freezing

        state_change = is_freezing != is_freezing.shift(
            fill_value=not bool(is_freezing.iloc[0])
        )
        frame_gap = (
            self.instance_data["frame_number"]
            .diff()
            .gt(self.max_gap_frames)
            .fillna(False)
        )
        self.instance_data["freezing_group"] = (state_change | frame_gap).cumsum()

        freezing_durations = self.instance_data.groupby("freezing_group")[
            "is_freezing"
        ].sum()
        valid_freezing_groups = freezing_durations[
            freezing_durations >= self.min_duration
        ].index
        self.instance_data["freezing_event"] = self.instance_data[
            "freezing_group"
        ].isin(valid_freezing_groups)

    def summarize_freezing_events(self) -> pd.DataFrame:
        """Summarizes the freezing events."""
        summary_columns = [
            "freezing_group",
            "start_frame",
            "end_frame",
            "start_time",
            "end_time",
        ]
        if (
            self.instance_data.empty
            or "freezing_event" not in self.instance_data.columns
        ):
            return pd.DataFrame(columns=summary_columns)

        active = self.instance_data[self.instance_data["freezing_event"]].sort_values(
            "frame_number", kind="mergesort"
        )
        if active.empty:
            return pd.DataFrame(columns=summary_columns)

        time_col = None
        for candidate in ("timestamps", "timestamp", "time"):
            if candidate in active.columns:
                time_col = candidate
                break

        if time_col is not None:
            # Use first/last on frame-sorted rows so string timestamps (e.g. "9.5" vs "10.0")
            # are never ordered lexicographically by min/max.
            freezing_events_summary = active.groupby(
                "freezing_group", as_index=False, sort=True
            ).agg(
                start_frame=("frame_number", "min"),
                end_frame=("frame_number", "max"),
                start_time=(time_col, "first"),
                end_time=(time_col, "last"),
            )
        else:
            freezing_events_summary = active.groupby(
                "freezing_group", as_index=False, sort=True
            ).agg(
                start_frame=("frame_number", "min"),
                end_frame=("frame_number", "max"),
            )
            if self.fps is not None:
                freezing_events_summary["start_time"] = (
                    freezing_events_summary["start_frame"].astype(float) / self.fps
                )
                freezing_events_summary["end_time"] = (
                    freezing_events_summary["end_frame"].astype(float) / self.fps
                )
            else:
                freezing_events_summary["start_time"] = None
                freezing_events_summary["end_time"] = None

        return freezing_events_summary[summary_columns]

    def analyze(self) -> pd.DataFrame:
        """Orchestrates the overall analysis process."""
        self.load_data()
        self.preprocess_data()
        self.identify_freezing_events()
        return self.summarize_freezing_events()


def main(
    file_path: str,
    instance_name: str,
    output_path: Optional[str] = None,
    threshold: float = 0.5,
    min_duration: int = 10,
    *,
    max_gap_frames: int = 1,
    fps: Optional[float] = None,
) -> pd.DataFrame:
    """
    Run freezing event analysis from the command line and save CSV atomically.
    """
    if output_path is None:
        base_name = os.path.splitext(file_path)[0]
        output_path = f"{base_name}_freezing_summary.csv"

    analyzer = FreezingEventAnalyzer(
        file_path,
        instance_name,
        threshold,
        min_duration,
        max_gap_frames=max_gap_frames,
        fps=fps,
    )
    summary = analyzer.analyze()
    _atomic_write_csv(summary, output_path)
    print(f"Freezing events summary saved to {output_path}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze freezing events in tracked data from a CSV file."
    )
    parser.add_argument(
        "file_path", type=str, help="Path to the CSV file containing the tracked data."
    )
    parser.add_argument(
        "instance_name", type=str, help="The name of the instance to analyze."
    )
    parser.add_argument(
        "--output_path",
        type=str,
        help="Path to save the CSV file with the summarized results (default is None).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="The threshold for the motion index to consider as freezing (default is 0.5).",
    )
    parser.add_argument(
        "--min_duration",
        type=int,
        default=10,
        help="Minimum duration (in frames) to consider a freezing event (default is 10).",
    )
    parser.add_argument(
        "--max_gap_frames",
        type=int,
        default=1,
        help="Max frame gap allowed inside a single freezing bout (default is 1).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional FPS to compute start_time/end_time when CSV has no timestamp column.",
    )

    args = parser.parse_args()
    main(
        args.file_path,
        args.instance_name,
        args.output_path,
        args.threshold,
        args.min_duration,
        max_gap_frames=args.max_gap_frames,
        fps=args.fps,
    )
