from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from annolid.behavior.time_budget import (
    BehaviorInterval,
    compute_epoch_time_budget,
)
from annolid.core.media.timing import FrameTimestamps
from annolid.domain.epochs import (
    EpochSpec,
    EpochSpecificationError,
    epochs_from_behavior_events,
    parse_epoch_specs,
    resolve_epoch_bounds,
    write_epochs_json,
)
from annolid.postprocessing.kinematics_stats import (
    analyze_kinematics,
    summarize_kinematics_by_epochs,
)
from annolid.postprocessing.zone_analysis_engine import (
    GenericZoneEngine,
    summarize_zone_analysis_by_epochs,
)
from annolid.postprocessing.zone_assay_profiles import resolve_assay_profile
from annolid.postprocessing.zone_schema import (
    EXCLUSION_MASK_ZONE_KIND,
    build_zone_shape,
    load_exclusion_masks,
    load_zone_shapes,
    rasterize_exclusion_masks,
)


def test_parse_epoch_specs_inline_dict_json_csv_and_errors(tmp_path: Path) -> None:
    inline = parse_epoch_specs("Baseline=0:30,CS1=30:60,ITI1=60:90@frames")
    assert [e.name for e in inline] == ["Baseline", "CS1", "ITI1"]
    assert inline[0].unit == "seconds"
    assert inline[2].unit == "frames"
    assert inline[2].start == 60.0 and inline[2].end == 90.0

    from_dict = parse_epoch_specs({"Pre": (0, 10), "Stim": (10, 20)})
    assert len(from_dict) == 2 and from_dict[1].name == "Stim"

    json_path = write_epochs_json(inline[:2], tmp_path / "epochs.json")
    reloaded = parse_epoch_specs(json_path)
    assert [e.to_dict() for e in reloaded] == [e.to_dict() for e in inline[:2]]

    csv_path = tmp_path / "epochs.csv"
    csv_path.write_text(
        "name,start,end,unit\nBase,0,15,seconds\nTone1,15,45,seconds\n",
        encoding="utf-8",
    )
    from_csv = parse_epoch_specs(csv_path)
    assert len(from_csv) == 2
    assert from_csv[1].name == "Tone1" and from_csv[1].duration == 30.0

    with pytest.raises(EpochSpecificationError):
        EpochSpec(name="bad", start=10, end=5)
    with pytest.raises(EpochSpecificationError):
        EpochSpec(name="bad_unit", start=0, end=5, unit="minutes")
    with pytest.raises(EpochSpecificationError):
        parse_epoch_specs("not_valid_syntax")


def test_resolve_epoch_bounds_fps_and_vfr_timestamps() -> None:
    specs = parse_epoch_specs("A=0:2,B=2:5,C=10:25@frames")
    resolved_cfr = resolve_epoch_bounds(specs, fps=10.0, total_frames=60)
    assert (resolved_cfr[0].start_frame, resolved_cfr[0].end_frame) == (0, 20)
    assert (resolved_cfr[1].start_frame, resolved_cfr[1].end_frame) == (20, 50)
    assert (resolved_cfr[2].start_frame, resolved_cfr[2].end_frame) == (10, 25)
    assert resolved_cfr[2].start_s == pytest.approx(1.0)
    assert resolved_cfr[2].end_s == pytest.approx(2.5)

    # Variable frame timestamps: first 10 frames at 10 fps (0..0.9s), next 10 at 2 fps (1.5..6.0s)
    ts_s = np.concatenate([np.arange(10) * 0.1, 1.5 + np.arange(10) * 0.5])
    ts = FrameTimestamps(
        frame_indices=np.arange(20, dtype=np.int64),
        timestamps_s=ts_s,
        source_format="test",
    )
    resolved_vfr = resolve_epoch_bounds(
        [EpochSpec("Early", 0.0, 1.0), EpochSpec("Late", 2.0, 4.0)],
        timestamps=ts,
        total_frames=20,
    )
    assert resolved_vfr[0].start_frame == 0 and resolved_vfr[0].end_frame == 10
    assert resolved_vfr[1].start_frame == 11 and resolved_vfr[1].end_frame == 15


def test_epochs_from_behavior_events_and_epoch_time_budget(tmp_path: Path) -> None:
    ev_csv = tmp_path / "events.csv"
    ev_csv.write_text(
        "Recording time,Subject,Behavior,Event,Modifiers\n"
        "10.0,Chamber,Tone,start,\n"
        "20.0,Chamber,Tone,stop,\n"
        "40.0,Chamber,Tone,start,\n"
        "50.0,Chamber,Tone,stop,\n",
        encoding="utf-8",
    )
    derived = epochs_from_behavior_events(
        ev_csv,
        behavior_filter=["Tone"],
        pre_window_s=5.0,
        post_window_s=5.0,
        include_iti=True,
    )
    names = [e.name for e in derived]
    assert names == [
        "Pre_Tone_1",
        "Tone_1",
        "Post_Tone_1",
        "ITI_1",
        "Pre_Tone_2",
        "Tone_2",
        "Post_Tone_2",
    ]
    assert derived[3].start == 20.0 and derived[3].end == 40.0

    intervals = [
        BehaviorInterval(subject="M1", behavior="freezing", start=12.0, end=20.0),
        BehaviorInterval(subject="M1", behavior="freezing", start=40.0, end=45.0),
    ]
    rows = compute_epoch_time_budget(intervals, [derived[1], derived[3], derived[5]])
    by_ep = {r.epoch: r for r in rows}
    assert by_ep["Tone_1"].duration == pytest.approx(8.0)
    assert by_ep["Tone_1"].percent_of_epoch == pytest.approx(80.0)
    assert "ITI_1" not in by_ep
    assert by_ep["Tone_2"].duration == pytest.approx(5.0)
    assert by_ep["Tone_2"].percent_of_epoch == pytest.approx(50.0)


def test_exclusion_mask_zone_kind_excluded_from_occupancy_and_rasterized(
    tmp_path: Path,
) -> None:
    left_zone = build_zone_shape(
        "LeftChamber",
        [[0, 0], [50, 0], [50, 100], [0, 100]],
        zone_kind="chamber",
    )
    led_excl = build_zone_shape(
        "CueLED_Ignore",
        [[10, 10], [20, 10], [20, 20], [10, 20]],
        zone_kind="ignore_region",  # alias should normalize to exclusion_mask
    )
    payload = {"shapes": [left_zone, led_excl]}
    zpath = tmp_path / "arena_zones.json"
    zpath.write_text(json.dumps(payload), encoding="utf-8")

    all_zones = load_zone_shapes(payload)
    assert len(all_zones) == 2
    excl_specs = load_exclusion_masks(zpath)
    assert len(excl_specs) == 1
    assert excl_specs[0].zone_kind == EXCLUSION_MASK_ZONE_KIND
    assert excl_specs[0].is_exclusion_mask

    # Profile & GenericZoneEngine must exclude exclusion_mask from positive zone analytics
    profile = resolve_assay_profile("generic")
    assert len(profile.filter_zone_specs(all_zones)) == 1
    engine = GenericZoneEngine(all_zones, fps=10.0)
    assert [z.label for z in engine.zone_specs] == ["LeftChamber"]

    # Rasterization honors crop_box and downsample_scale
    mask_full = rasterize_exclusion_masks(excl_specs, (100, 100))
    assert mask_full[15, 15]
    assert not mask_full[5, 5]

    mask_crop_ds = rasterize_exclusion_masks(
        excl_specs,
        (25, 25),
        crop_box=(10, 10, 50, 50),
        downsample_scale=0.5,
    )
    assert mask_crop_ds[2, 2]
    assert not mask_crop_ds[20, 20]

    # Epoch-binned zone analysis and kinematics summary
    df = pd.DataFrame(
        {
            "frame_number": list(range(40)),
            "instance_name": ["M1"] * 40,
            "cx": [25.0] * 20 + [75.0] * 20,
            "cy": [50.0] * 40,
            "x1": [20.0] * 20 + [70.0] * 20,
            "y1": [45.0] * 40,
            "x2": [30.0] * 20 + [80.0] * 20,
            "y2": [55.0] * 40,
        }
    )
    zone_epochs = summarize_zone_analysis_by_epochs(
        engine, df, "M1", "Early=0:2,Late=2:4", fps=10.0
    )
    assert len(zone_epochs) == 2
    assert zone_epochs[0]["occupancy_frames__LeftChamber"] == 20
    assert zone_epochs[1]["occupancy_frames__LeftChamber"] == 0

    csv_path = tmp_path / "m1_tracking.csv"
    df.to_csv(csv_path, index=False)
    kin_report = analyze_kinematics(csv_path, fps=10.0, px_per_cm=10.0, smooth_window=1)
    kin_epochs = summarize_kinematics_by_epochs(kin_report, "Early=0:2,Late=2:4")
    assert len(kin_epochs) == 2
    assert kin_epochs[0]["epoch"] == "Early"
    assert kin_epochs[0]["distance_cm"] == pytest.approx(0.0)


def test_kinematics_epochs_use_full_resolution_above_plot_downsample_limit(
    tmp_path: Path,
) -> None:
    """Long trajectories (> 1500 frames) must keep exact full-res epoch frame/distance/freezing counts."""
    n = 3000  # Exceeds the 1500-point plot-downsampling stride threshold
    frames = np.arange(n, dtype=np.int64)
    # First 1500 frames: move steadily 2 px/frame; next 1500 frames: stationary (freezing)
    xs = np.concatenate(
        [np.arange(1500, dtype=np.float64) * 2.0, np.full(1500, 2998.0)]
    )
    ys = np.full(n, 50.0)
    df = pd.DataFrame(
        {
            "frame_number": frames,
            "instance_name": ["M1"] * n,
            "cx": xs,
            "cy": ys,
            "x1": xs - 5,
            "y1": ys - 5,
            "x2": xs + 5,
            "y2": ys + 5,
        }
    )
    csv_path = tmp_path / "long_track.csv"
    df.to_csv(csv_path, index=False)

    report = analyze_kinematics(
        csv_path,
        fps=30.0,
        smooth_window=1,
        freeze_speed_threshold=5.0,
        min_freeze_duration_s=1.0,
    )
    assert len(report.trajectories["M1"]) <= 1500  # plot trajectory is downsampled
    ep_rows = summarize_kinematics_by_epochs(report, "Active=0:50,Freeze=50:100")
    by_name = {r["epoch"]: r for r in ep_rows}
    # Full-resolution epoch counts must be exact (1500 frames each), NOT downsampled to ~750
    assert by_name["Active"]["observed_frames"] == 1500
    assert by_name["Freeze"]["observed_frames"] == 1500
    assert by_name["Active"]["distance_px"] == pytest.approx(1499.0 * 2.0, rel=1e-3)
    assert by_name["Freeze"]["distance_px"] == pytest.approx(0.0, abs=1e-3)
    assert by_name["Freeze"]["freezing_percent"] > 95.0
    assert by_name["Freeze"]["freezing_seconds"] > 48.0


def test_tracking_results_analyzer_filters_exclusion_masks_and_unified_report_embeds_bg_visuals(
    tmp_path: Path,
) -> None:
    import cv2

    from annolid.postprocessing.tracking_results_analyzer import (
        TrackingResultsAnalyzer,
    )
    from annolid.services.unified_reporting import build_unified_analysis_report
    from annolid.services.zone_analytics import run_zone_analysis

    # Create a tiny video + matching tracking CSV + zone file containing both positive zone and exclusion_mask
    vid_path = tmp_path / "arena_trial.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 90)
    )
    assert writer.isOpened()
    rows = ["frame_number,instance_name,x1,y1,x2,y2,cx,cy,class_score"]
    for f in range(15):
        fr = np.full((90, 120, 3), 185, dtype=np.uint8)
        cx = 20.0 + f * 5.0
        cy = 45.0
        cv2.circle(fr, (int(cx), int(cy)), 7, (30, 30, 30), -1)
        writer.write(fr)
        rows.append(f"{f},mouse_1,{cx - 6},{cy - 6},{cx + 6},{cy + 6},{cx},{cy},0.95")
    writer.release()

    csv_path = tmp_path / "arena_trial_tracking.csv"
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    zone_path = tmp_path / "arena_trial_zones.json"
    zone_path.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "LeftHalf",
                        [[0, 0], [60, 0], [60, 90], [0, 90]],
                        zone_kind="chamber",
                    ),
                    build_zone_shape(
                        "TimestampHUD",
                        [[90, 0], [120, 0], [120, 20], [90, 20]],
                        zone_kind="exclusion_mask",
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    analyzer = TrackingResultsAnalyzer(vid_path, zone_file=zone_path, fps=10.0)
    assert [z.label for z in analyzer.zone_specs] == ["LeftHalf"]
    assert [z.label for z in analyzer.exclusion_specs] == ["TimestampHUD"]
    assert list(analyzer.zone_time_dict.keys()) == ["LeftHalf"]

    bundle = run_zone_analysis(
        vid_path,
        zone_file=zone_path,
        fps=10.0,
        output_dir=tmp_path / "zone_out",
    )
    assert bundle.zone_labels == ("LeftHalf",)

    uni = build_unified_analysis_report(
        vid_path,
        zone_file=zone_path,
        fps=10.0,
        output_dir=tmp_path / "uni_out",
        include_plots=True,
    )
    kin_arts = uni.payload["sections"]["kinematics"]["artifacts"]
    assert Path(kin_arts["trace_on_background_plot"]).is_file()
    assert Path(kin_arts["occupancy_heatmap_plot"]).is_file()
    html_text = Path(uni.html_path).read_text(encoding="utf-8")
    assert "Trajectory on Median Background" in html_text
    assert "Spatial Occupancy Heatmap" in html_text
