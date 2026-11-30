from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def _save_figure_atomically(fig: Any, output_path: Path, *, dpi: int = 150) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(output_path.parent),
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            fig.savefig(handle, format="png", dpi=dpi, bbox_inches="tight")
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return output_path


def analyze_motion_index(
    csv_path: str | Path,
    output_dir: str | Path = ".",
    *,
    resting_threshold: float = 0.01,
    high_activity_quantile: float = 0.95,
    outlier_multiplier: float = 1.5,
    save_plot: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Perform an analysis on a motion tracking CSV file, generating a dashboard
    and actionable outlier event summaries.

    Produces:
    1. A console report with statistics and outlier event bouts (start/end frames).
    2. A two-panel PNG dashboard (unless `save_plot=False`):
       - An Ethogram showing the activity profile over time, with top events annotated.
       - A Bar Chart summarizing the animal's "behavioral budget".

    Args:
        csv_path: Path to the tracked CSV file containing `frame_number` and `motion_index`.
        output_dir: Directory to save the output analysis plot.
        resting_threshold: Upper bound for Resting classification (default 0.01).
        high_activity_quantile: Quantile in (0, 1] for High Activity threshold (default 0.95).
        outlier_multiplier: Multiplier above effective high-activity threshold for outlier bouts.
        save_plot: Whether to render and atomically save the dashboard PNG.

    Returns:
        Summary dictionary with thresholds, state distribution, recommendations,
        and output plot path, or `None` if input data cannot be loaded/analyzed.
    """
    csv_file = Path(csv_path)
    resting_thresh = max(0.0, float(resting_threshold))
    q_high = float(np.clip(float(high_activity_quantile), 1e-6, 1.0))
    out_mult = max(1.0, float(outlier_multiplier))

    # --- 1. Load and Prepare Data ---
    print(f"🔬 Starting Analysis for: {csv_file.name}")
    print("-" * 60)

    try:
        df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"❌ ERROR: File not found at {csv_path}")
        return None

    missing_cols = [c for c in ("motion_index", "frame_number") if c not in df.columns]
    if missing_cols:
        print(
            f"❌ ERROR: Missing required column(s) {', '.join(missing_cols)} in {csv_path}"
        )
        return None

    df = df.copy()
    df["motion_index"] = pd.to_numeric(df["motion_index"], errors="coerce")
    df["frame_number"] = pd.to_numeric(df["frame_number"], errors="coerce")

    finite_motion = np.isfinite(df["motion_index"].to_numpy(dtype=np.float64))
    finite_frame = np.isfinite(df["frame_number"].to_numpy(dtype=np.float64))
    df_filtered = df.loc[
        finite_motion & finite_frame & (df["motion_index"] >= 0.0)
    ].copy()

    if df_filtered.empty:
        print("⚠️ No valid motion data (finite motion_index >= 0) found to analyze.")
        return None

    df_filtered = df_filtered.reset_index(drop=True)
    total_frames = len(df_filtered)
    print(f"✅ Data Loaded: Analyzing {total_frames} frames with valid motion data.")

    df_filtered["plot_motion_index"] = df_filtered["motion_index"].replace(0.0, 1e-9)

    # --- 2. Quantify Motion and Classify Behavioral States ---
    print("\n--- Motion Data Characterization ---")
    raw_high_activity_threshold = float(df_filtered["motion_index"].quantile(q_high))
    if not math.isfinite(raw_high_activity_threshold):
        raw_high_activity_threshold = resting_thresh
    high_activity_threshold = max(resting_thresh, raw_high_activity_threshold)

    exact_zeros = df_filtered[df_filtered["motion_index"] == 0.0]
    resting_frames = df_filtered[df_filtered["motion_index"] < resting_thresh]

    exact_zero_pct = len(exact_zeros) / total_frames * 100.0
    resting_pct = len(resting_frames) / total_frames * 100.0

    print(
        f"Frames with EXACTLY ZERO motion: {len(exact_zeros)} ({exact_zero_pct:.2f}%)"
    )
    print(
        f"Frames classified as RESTING (motion < {resting_thresh}): {len(resting_frames)} ({resting_pct:.2f}%)"
    )
    print(
        f"High Activity Threshold ({q_high * 100:.0f}th percentile): {high_activity_threshold:.4f}"
    )

    state_order = ["Resting", "Moderate Activity", "High Activity"]
    motion_vals = df_filtered["motion_index"].to_numpy(dtype=np.float64)
    df_filtered["behavioral_state"] = np.select(
        [
            motion_vals < resting_thresh,
            motion_vals >= high_activity_threshold,
        ],
        ["Resting", "High Activity"],
        default="Moderate Activity",
    )

    state_distribution = (
        df_filtered["behavioral_state"]
        .value_counts(normalize=True)
        .mul(100.0)
        .reindex(state_order, fill_value=0.0)
    )

    print("\n--- Behavioral Budget (% of Time) ---")
    print(state_distribution.to_string())

    # --- 3. Outlier Event Bout Detection and Reporting ---
    print("\n--- Outlier Motion Event Detection ---")
    outlier_threshold = high_activity_threshold * out_mult

    outlier_df = df_filtered[df_filtered["motion_index"] > outlier_threshold].copy()
    has_instance_col = "instance_name" in outlier_df.columns
    multiple_instances = (
        has_instance_col and outlier_df["instance_name"].dropna().nunique() > 1
    )

    recommendations = pd.DataFrame()
    if not outlier_df.empty:
        if has_instance_col:
            outlier_df["instance_name"] = (
                outlier_df["instance_name"].fillna("").astype(str)
            )
            outlier_df = outlier_df.sort_values(
                ["instance_name", "frame_number"], kind="mergesort"
            ).reset_index(drop=True)
            inst_change = outlier_df["instance_name"].ne(
                outlier_df["instance_name"].shift()
            )
            frame_gap = (
                outlier_df.groupby("instance_name", sort=False)["frame_number"]
                .diff()
                .gt(1)
                .fillna(False)
            )
            outlier_df["event_block"] = (inst_change | frame_gap).cumsum()
            event_summary = outlier_df.groupby("event_block", as_index=False).agg(
                instance_name=("instance_name", "first"),
                start_frame=("frame_number", "min"),
                end_frame=("frame_number", "max"),
                peak_motion=("motion_index", "max"),
            )
        else:
            outlier_df = outlier_df.sort_values(
                "frame_number", kind="mergesort"
            ).reset_index(drop=True)
            outlier_df["event_block"] = (
                outlier_df["frame_number"].diff().gt(1).fillna(True)
            ).cumsum()
            event_summary = outlier_df.groupby("event_block", as_index=False).agg(
                start_frame=("frame_number", "min"),
                end_frame=("frame_number", "max"),
                peak_motion=("motion_index", "max"),
            )

        peak_indices = outlier_df.groupby("event_block")["motion_index"].idxmax()
        peak_frames = outlier_df.loc[peak_indices, ["event_block", "frame_number"]]
        event_summary = event_summary.merge(peak_frames, on="event_block")
        event_summary.rename(columns={"frame_number": "peak_frame"}, inplace=True)

        rec_cols = (
            ["instance_name", "start_frame", "end_frame", "peak_frame", "peak_motion"]
            if has_instance_col
            else ["start_frame", "end_frame", "peak_frame", "peak_motion"]
        )
        recommendations = (
            event_summary.sort_values("peak_motion", ascending=False)
            .head(10)[rec_cols]
            .reset_index(drop=True)
        )

        print(
            f"Detected {len(event_summary)} significant motion bouts (motion > {outlier_threshold:.2f})."
        )
        print("Top 10 most intense event bouts recommended for review:")
        print(recommendations.to_string(index=False))
    else:
        print("No significant outlier motion events detected above the threshold.")

    output_filename: Optional[str] = None
    if save_plot:
        import matplotlib.pyplot as plt
        from matplotlib.ticker import ScalarFormatter

        try:
            import seaborn as sns
        except ImportError:
            sns = None

        print("\n📊 Generating the scientific dashboard...")
        style_ctx = sns.axes_style("whitegrid") if sns is not None else nullcontext()
        context_ctx = sns.plotting_context("talk") if sns is not None else nullcontext()
        with style_ctx, context_ctx:
            fig = plt.figure(figsize=(20, 14))
            try:
                gs = fig.add_gridspec(2, 1, height_ratios=(3, 1))
                fig.suptitle(
                    f"Behavioral Activity Dashboard: {csv_file.name}",
                    fontsize=24,
                    y=0.97,
                )

                # === Panel 1: The Ethogram ===
                ax1 = fig.add_subplot(gs[0, 0])
                state_palette = {
                    "Resting": "#2ca02c",
                    "Moderate Activity": "#ff7f0e",
                    "High Activity": "#d62728",
                }

                if sns is not None:
                    sns.scatterplot(
                        ax=ax1,
                        data=df_filtered,
                        x="frame_number",
                        y="plot_motion_index",
                        hue="behavioral_state",
                        palette=state_palette,
                        s=12,
                        alpha=0.8,
                        linewidth=0,
                        hue_order=state_order,
                        legend="full",
                    )
                else:
                    ax1.grid(True, alpha=0.3)
                    for state_name in state_order:
                        subset = df_filtered[
                            df_filtered["behavioral_state"] == state_name
                        ]
                        if not subset.empty:
                            ax1.scatter(
                                subset["frame_number"],
                                subset["plot_motion_index"],
                                c=state_palette[state_name],
                                s=12,
                                alpha=0.8,
                                label=state_name,
                            )

                ax1.set_yscale("log")
                ax1.set_ylabel("Motion Index (Log Scale)")
                ax1.set_title(
                    "Ethogram: Activity Profile Over Time", fontsize=18, pad=15
                )
                ax1.set_xlabel("")
                ax1.yaxis.set_major_formatter(ScalarFormatter())

                if not recommendations.empty:
                    for _idx, row in recommendations.head(5).iterrows():
                        frame = row["peak_frame"]
                        motion = max(float(row["peak_motion"]), 1e-9)
                        label_prefix = (
                            f"{row['instance_name']} @ "
                            if multiple_instances and row.get("instance_name")
                            else "Event at "
                        )
                        frame_label = int(frame) if float(frame).is_integer() else frame
                        ax1.annotate(
                            f"{label_prefix}Frame {frame_label}",
                            xy=(frame, motion),
                            xytext=(frame, motion * 1.5),
                            arrowprops=dict(
                                facecolor="black", shrink=0.05, width=1, headwidth=8
                            ),
                            ha="center",
                            fontsize=12,
                            bbox=dict(
                                boxstyle="round,pad=0.3",
                                fc="yellow",
                                ec="black",
                                lw=1,
                                alpha=0.8,
                            ),
                        )

                ax1.legend(title="Behavioral State", loc="upper left", frameon=True)

                # === Panel 2: The Behavioral Budget ===
                ax2 = fig.add_subplot(gs[1, 0])
                ordered_values = [
                    float(state_distribution.get(s, 0.0)) for s in state_order
                ]
                if sns is not None:
                    sns.barplot(
                        ax=ax2,
                        x=state_order,
                        y=ordered_values,
                        hue=state_order,
                        palette=state_palette,
                        order=state_order,
                        legend=False,
                    )
                else:
                    ax2.grid(True, axis="y", alpha=0.3)
                    ax2.bar(
                        state_order,
                        ordered_values,
                        color=[state_palette[s] for s in state_order],
                    )

                ax2.set_ylabel("% of Total Time")
                ax2.set_xlabel("Behavioral State")
                ax2.set_title("Behavioral Budget", fontsize=18, pad=15)
                ax2.set_ylim(0, 108)

                for index, value in enumerate(ordered_values):
                    ax2.text(
                        index,
                        value + 2.0,
                        f"{value:.1f}%",
                        ha="center",
                        va="bottom",
                        fontsize=14,
                        weight="bold",
                    )

                fig.tight_layout(rect=[0, 0, 1, 0.95])
                out_path = Path(output_dir) / f"{csv_file.stem}_dashboard.png"
                _save_figure_atomically(fig, out_path, dpi=150)
                output_filename = str(out_path)
                print(f"\n✅ Dashboard saved to: {output_filename}")
            finally:
                plt.close(fig)

    return {
        "output_path": output_filename,
        "total_frames": int(total_frames),
        "exact_zero_percent": float(exact_zero_pct),
        "resting_percent": float(resting_pct),
        "thresholds": {
            "resting": float(resting_thresh),
            "high_activity": float(high_activity_threshold),
            "outlier": float(outlier_threshold),
        },
        "state_distribution": {
            state: float(state_distribution.get(state, 0.0)) for state in state_order
        },
        "recommendations": recommendations,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate a communication-focused motion analysis dashboard."
    )
    parser.add_argument("csv_path", type=str, help="Path to the input CSV file.")
    parser.add_argument(
        "-o",
        "--output_dir",
        type=str,
        default=".",
        help="Directory to save the analysis plot.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    analyze_motion_index(args.csv_path, args.output_dir)


if __name__ == "__main__":
    main()
