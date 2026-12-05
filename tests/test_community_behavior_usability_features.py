"""Focused regression tests for community-requested animal behavior usability features.

Covers:
1. Standard behavioral assay presets (OFT, EPM, NOR, 3-Chamber, Y-Maze, MWM, Light-Dark),
   published assay indices, and body-overlap occupancy rules.
2. Interactive spatial calibration (ruler & 4-corner planar homography + unprojection).
3. Video timing integrity guard (VFR/dropped-frame diagnostics, Miniscope/Bonsai CSVs,
   and per-frame timestamp kinematics).
4. Zero-copy blinded scoring manifests (0o600 key, zero filename leakage, audit log,
   cohort unblinding) & ARRIVE 2.0 Methods/Provenance Card in unified reports.
5. Bento-grade Peri-Event Time Histograms (PETH), circular-shift permutation null CIs,
   SVG/CSV exports, and LED/TTL clock-drift fitting.
6. Bidirectional VOS disagreement verification, swap detection, and span resolution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat

import numpy as np
import pandas as pd
import pytest
from qtpy import QtGui, QtWidgets

from annolid.behavior.external_data import (
    ExternalDataStreamSpec,
    LoadedExternalStream,
    compute_peri_event_histogram,
    estimate_sync_offset_and_drift,
    render_peth_svg,
    write_peth_csv,
    write_peth_svg,
)
from annolid.behavior.time_budget import BehaviorInterval
from annolid.core.media.timing import load_frame_timestamps_csv
from annolid.engine.cli import main as cli_main
from annolid.gui.widgets.blinding_dialog import BlindingManagerDialog
from annolid.gui.widgets.spatial_calibration_dialog import SpatialCalibrationDialog
from annolid.gui.widgets.zone_manager_utils import (
    available_arena_layout_presets,
    generate_arena_layout_preset,
    write_zone_json,
)
from annolid.postprocessing.bidirectional_verification import (
    compare_bidirectional_tracks,
    resolve_disagreement_span,
)
from annolid.postprocessing.kinematics_stats import analyze_kinematics
from annolid.postprocessing.spatial_calibration import PlanarCalibration
from annolid.postprocessing.tracking_results_analyzer import TrackingResultsAnalyzer
from annolid.postprocessing.zone_analysis_engine import GenericZoneEngine
from annolid.postprocessing.zone_assay_profiles import (
    available_assay_profiles,
    resolve_assay_profile,
)
from annolid.postprocessing.zone_schema import build_zone_shape, load_zone_shapes
from annolid.services.blinding import (
    create_blinding_session,
    record_blinding_audit_event,
    resolve_blinded_media_path,
    summarize_blinding_status,
    unblind_to_cohort_metadata_csv,
)
from annolid.services.unified_reporting import build_unified_analysis_report


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Standard Behavioral Assay Presets, Indices & Body-Overlap Occupancy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset_key,expected_min_shapes",
    [
        ("open_field", 6),
        ("elevated_plus_maze", 5),
        ("three_chamber_social", 7),
        ("novel_object_recognition", 5),
        ("y_maze", 4),
        ("morris_water_maze", 5),
        ("light_dark_box", 3),
    ],
)
def test_standard_assay_arena_presets_generate_valid_zone_shapes(
    preset_key: str, expected_min_shapes: int
):
    keys = {p["key"] for p in available_arena_layout_presets()}
    assert preset_key in keys

    shapes = generate_arena_layout_preset(preset_key, 800, 600)
    assert len(shapes) >= expected_min_shapes
    labels = [s.label for s in shapes]
    assert len(labels) == len(set(labels))
    for shp in shapes:
        assert shp.flags["semantic_type"] == "zone"
        assert shp.flags["layout_tag"] == preset_key
        for pt in shp.points:
            assert 0.0 <= pt.x() <= 800.0
            assert 0.0 <= pt.y() <= 600.0


def test_assay_profile_aliases_and_published_indices():
    profile_names = {p.name for p in available_assay_profiles()}
    assert {
        "open_field",
        "elevated_plus_maze",
        "three_chamber_social",
        "novel_object_recognition",
        "y_maze",
        "morris_water_maze",
        "light_dark_box",
    }.issubset(profile_names)
    assert resolve_assay_profile("oft").name == "open_field"
    assert resolve_assay_profile("epm").name == "elevated_plus_maze"
    assert resolve_assay_profile("nor").name == "novel_object_recognition"
    assert resolve_assay_profile("ymaze").name == "y_maze"

    # Elevated Plus Maze indices
    epm_zones = load_zone_shapes(
        {
            "shapes": [
                build_zone_shape(
                    "center_platform", [[40, 40], [60, 60]], shape_type="rectangle"
                ),
                build_zone_shape(
                    "open_arm_north", [[40, 0], [60, 40]], shape_type="rectangle"
                ),
                build_zone_shape(
                    "closed_arm_west", [[0, 40], [40, 60]], shape_type="rectangle"
                ),
            ]
        }
    )
    epm_df = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "cx": 50, "cy": 50},
            {"frame_number": 1, "instance_name": "m1", "cx": 50, "cy": 20},
            {"frame_number": 2, "instance_name": "m1", "cx": 50, "cy": 15},
            {"frame_number": 3, "instance_name": "m1", "cx": 50, "cy": 50},
            {"frame_number": 4, "instance_name": "m1", "cx": 20, "cy": 50},
            {"frame_number": 5, "instance_name": "m1", "cx": 15, "cy": 50},
            {"frame_number": 6, "instance_name": "m1", "cx": 10, "cy": 50},
            {"frame_number": 7, "instance_name": "m1", "cx": 10, "cy": 50},
            {"frame_number": 8, "instance_name": "m1", "cx": 50, "cy": 50},
            {"frame_number": 9, "instance_name": "m1", "cx": 20, "cy": 50},
        ]
    )
    epm_res = GenericZoneEngine(
        epm_zones, fps=10.0, assay_profile="elevated_plus_maze"
    ).analyze_instance(epm_df, "m1")
    # 2 open frames vs 5 closed frames -> 2/7 = 28.5714%; 1 open entry vs 2 closed entries -> 33.3333%
    assert (
        pytest.approx(epm_res.assay_indices["epm_open_arm_time_pct"], rel=1e-3)
        == (2.0 / 7.0) * 100.0
    )
    assert (
        pytest.approx(epm_res.assay_indices["epm_open_arm_entry_pct"], rel=1e-3)
        == (1.0 / 3.0) * 100.0
    )
    assert epm_res.assay_indices["epm_anxiety_index"] is not None

    # Novel Object Recognition Discrimination Index: (T_novel - T_fam) / (T_novel + T_fam)
    nor_zones = load_zone_shapes(
        {
            "shapes": [
                build_zone_shape(
                    "novel_interaction_zone",
                    [[10, 10], [30, 30]],
                    shape_type="rectangle",
                ),
                build_zone_shape(
                    "familiar_interaction_zone",
                    [[70, 10], [90, 30]],
                    shape_type="rectangle",
                ),
            ]
        }
    )
    nor_df = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "cx": 20, "cy": 20},
            {"frame_number": 1, "instance_name": "m1", "cx": 20, "cy": 20},
            {"frame_number": 2, "instance_name": "m1", "cx": 20, "cy": 20},
            {"frame_number": 3, "instance_name": "m1", "cx": 80, "cy": 20},
        ]
    )
    nor_res = GenericZoneEngine(
        nor_zones, fps=10.0, assay_profile="novel_object_recognition"
    ).analyze_instance(nor_df, "m1")
    assert (
        pytest.approx(nor_res.assay_indices["nor_discrimination_index"], abs=1e-6)
        == 0.5
    )
    assert pytest.approx(nor_res.assay_indices["nor_preference_pct"], abs=1e-4) == 75.0

    # Y-Maze Spontaneous Alternation: A -> B -> C -> A -> B (5 entries, 3 triplets, 3 alternations = 100%)
    ym_zones = load_zone_shapes(
        {
            "shapes": [
                build_zone_shape(
                    "center_hub", [[40, 40], [60, 60]], shape_type="rectangle"
                ),
                build_zone_shape("arm_a", [[40, 0], [60, 40]], shape_type="rectangle"),
                build_zone_shape(
                    "arm_b", [[60, 40], [100, 60]], shape_type="rectangle"
                ),
                build_zone_shape("arm_c", [[0, 40], [40, 60]], shape_type="rectangle"),
            ]
        }
    )
    ym_pts = [
        (50, 20),
        (50, 50),
        (80, 50),
        (50, 50),
        (20, 50),
        (50, 50),
        (50, 20),
        (50, 50),
        (80, 50),
    ]
    ym_df = pd.DataFrame(
        [
            {"frame_number": i, "instance_name": "m1", "cx": x, "cy": y}
            for i, (x, y) in enumerate(ym_pts)
        ]
    )
    ym_res = GenericZoneEngine(
        ym_zones, fps=10.0, assay_profile="y_maze"
    ).analyze_instance(ym_df, "m1")
    assert ym_res.assay_indices["ymaze_arm_entries_total"] == 5
    assert ym_res.assay_indices["ymaze_valid_triplets"] == 3
    assert ym_res.assay_indices["ymaze_alternations"] == 3
    assert ym_res.assay_indices["ymaze_spontaneous_alternation_pct"] == 100.0


def test_min_body_overlap_fraction_prevents_head_poke_false_entry():
    zones = load_zone_shapes(
        {
            "shapes": [
                build_zone_shape(
                    "open_arm", [[50, 0], [100, 100]], shape_type="rectangle"
                ),
            ]
        }
    )
    # Frame 0: only 20% of animal bbox pokes into open_arm (x in [42, 52], width=10 -> 2/10 = 0.2)
    # Frame 1: 70% of animal bbox is inside open_arm (x in [47, 57], width=10 -> 7/10 = 0.7)
    df = pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "m1",
                "cx": 47,
                "cy": 50,
                "x1": 42,
                "y1": 45,
                "x2": 52,
                "y2": 55,
            },
            {
                "frame_number": 1,
                "instance_name": "m1",
                "cx": 52,
                "cy": 50,
                "x1": 47,
                "y1": 45,
                "x2": 57,
                "y2": 55,
            },
        ]
    )
    res = GenericZoneEngine(
        zones, fps=10.0, min_body_overlap_fraction=0.5
    ).analyze_instance(df, "m1")
    assert res.occupancy_frames.get("open_arm", 0) == 1
    assert res.first_entry_frames["open_arm"] == 1


def test_tracking_results_analyzer_exports_assay_indices_section(tmp_path: Path):
    video_path = tmp_path / "oft_trial.mp4"
    video_path.write_bytes(b"stub")
    df = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "cx": 50, "cy": 50},
            {"frame_number": 1, "instance_name": "m1", "cx": 50, "cy": 50},
            {"frame_number": 2, "instance_name": "m1", "cx": 10, "cy": 10},
            {"frame_number": 3, "instance_name": "m1", "cx": 10, "cy": 10},
        ]
    )
    df.to_csv(tmp_path / "oft_trial_tracked.csv", index=False)
    df.to_csv(tmp_path / "oft_trial_tracking.csv", index=False)

    zone_path = tmp_path / "oft_trial_zones.json"
    write_zone_json(
        zone_path,
        shapes=[
            build_zone_shape(
                "periphery_zone", [[0, 0], [100, 100]], shape_type="rectangle"
            ),
            build_zone_shape(
                "center_zone", [[25, 25], [75, 75]], shape_type="rectangle"
            ),
        ],
        image_path="frame.png",
        image_width=100,
        image_height=100,
    )
    analyzer = TrackingResultsAnalyzer(
        video_path, zone_file=zone_path, fps=10.0, assay_profile="open_field"
    )
    analyzer.read_csv_files()
    md_path = analyzer.save_assay_summary_report(tmp_path)
    assert md_path is not None
    md_text = Path(md_path).read_text(encoding="utf-8")
    assert "Assay-Specific Behavioral Indices" in md_text
    assert "oft_thigmotaxis_index" in md_text


# ---------------------------------------------------------------------------
# 2. Interactive Spatial Calibration (Ruler & 4-Corner Homography)
# ---------------------------------------------------------------------------


def test_planar_calibration_ruler_and_unproject_roundtrip(qapp, tmp_path: Path):
    cal_ruler = PlanarCalibration.from_ruler_points((10.0, 20.0), (110.0, 20.0), 25.0)
    assert cal_ruler.mode == "uniform"
    assert pytest.approx(cal_ruler.px_per_cm_nominal, rel=1e-6) == 4.0

    # Perspective quad corners
    src = [(120.0, 80.0), (520.0, 90.0), (580.0, 440.0), (60.0, 430.0)]
    cal_hom = PlanarCalibration.from_rectangle_corners(src, 50.0, 40.0)
    wx, wy = cal_hom.project_points([320.0, 200.0], [260.0, 180.0])
    rx, ry = cal_hom.unproject_points(wx, wy)
    assert np.allclose(rx, [320.0, 200.0], atol=1e-4)
    assert np.allclose(ry, [260.0, 180.0], atol=1e-4)

    # Headless GUI dialog round-trip
    qimg = QtGui.QImage(640, 480, QtGui.QImage.Format_RGB888)
    qimg.fill(QtGui.QColor("#1e293b"))
    dlg = SpatialCalibrationDialog(image=qimg)
    dlg.mode_combo.setCurrentIndex(1)  # homography mode
    dlg.width_cm_spin.setValue(50.0)
    dlg.height_cm_spin.setValue(40.0)
    dlg.canvas.set_points(src)
    assert dlg.calibration is not None
    assert dlg.calibration.mode == "homography"
    out_json = tmp_path / "arena_calibration.json"
    dlg.save_to_path(out_json)
    reloaded = PlanarCalibration.load(out_json)
    assert reloaded.mode == "homography"
    assert (
        pytest.approx(reloaded.px_per_cm_nominal, rel=1e-3) == cal_hom.px_per_cm_nominal
    )
    dlg.close()


# ---------------------------------------------------------------------------
# 3. Video Timing Guard & Hardware Timestamps in Kinematics
# ---------------------------------------------------------------------------


def test_hardware_timestamps_csv_and_variable_dt_kinematics(tmp_path: Path):
    # Miniscope-format CSV with a dropped-frame gap between frame 2 and frame 3
    ms_csv = tmp_path / "timeStamps.csv"
    ms_csv.write_text(
        "Frame Number,Time Stamp (ms),Buffer Index\n"
        "0,1000,0\n"
        "1,1100,0\n"
        "2,1200,0\n"
        "3,1700,0\n"  # 500ms gap (4 dropped frames at 10Hz)
        "4,1800,0\n",
        encoding="utf-8",
    )
    ts = load_frame_timestamps_csv(ms_csv)
    assert ts.source_format == "miniscope_ms"
    assert pytest.approx(ts.effective_fps(), rel=1e-3) == 10.0
    gaps = ts.dropped_frame_gaps(gap_factor=1.5)
    assert len(gaps) == 1
    assert gaps[0]["frame_before"] == 2
    assert gaps[0]["frame_after"] == 3
    assert ts.timing_diagnostics()["is_vfr"] is True

    # Bonsai ISO-8601 format
    bonsai_csv = tmp_path / "bonsai_ts.csv"
    bonsai_csv.write_text(
        "Timestamp\n"
        "2026-06-01T10:00:00.000Z\n"
        "2026-06-01T10:00:00.050Z\n"
        "2026-06-01T10:00:00.100Z\n",
        encoding="utf-8",
    )
    ts_b = load_frame_timestamps_csv(bonsai_csv)
    assert ts_b.source_format == "bonsai_iso"
    assert pytest.approx(ts_b.effective_fps(), rel=1e-3) == 20.0

    # Constant 10 px/s speed across the 0.5 s gap: animal moves 5 px over 0.5 s!
    # Without hardware timestamps (scalar 10 fps), speed across frame 2->3 would falsely jump to 50 px/s.
    track_csv = tmp_path / "session_tracking.csv"
    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse_1", "cx": 0.0, "cy": 0.0},
            {"frame_number": 1, "instance_name": "mouse_1", "cx": 1.0, "cy": 0.0},
            {"frame_number": 2, "instance_name": "mouse_1", "cx": 2.0, "cy": 0.0},
            {"frame_number": 3, "instance_name": "mouse_1", "cx": 7.0, "cy": 0.0},
            {"frame_number": 4, "instance_name": "mouse_1", "cx": 8.0, "cy": 0.0},
        ]
    ).to_csv(track_csv, index=False)

    rep_ts = analyze_kinematics(track_csv, timestamps=ms_csv, smooth_window=1)
    assert len(rep_ts.instances) == 1
    row = rep_ts.instances[0]
    assert pytest.approx(row.mean_speed_px_s, rel=1e-3) == 10.0
    assert pytest.approx(row.max_speed_px_s, rel=1e-3) == 10.0
    assert rep_ts.timing_diagnostics is not None
    assert rep_ts.timing_diagnostics["is_vfr"] is True


# ---------------------------------------------------------------------------
# 4. Zero-Copy Blinded Scoring + ARRIVE 2.0 Methods & Provenance Card
# ---------------------------------------------------------------------------


def test_zero_copy_blinding_and_arrive_provenance_report(qapp, tmp_path: Path):
    v1 = tmp_path / "KO_drug_mouse01.mp4"
    v2 = tmp_path / "WT_saline_mouse02.mp4"
    v1.write_bytes(b"v1")
    v2.write_bytes(b"v2")

    meta_csv = tmp_path / "study_meta.csv"
    meta_csv.write_text(
        "filename,group,subject,sex\n"
        "KO_drug_mouse01.mp4,KO_drug,m01,F\n"
        "WT_saline_mouse02.mp4,WT_saline,m02,M\n",
        encoding="utf-8",
    )

    blind_dir = tmp_path / "blinded_study"
    bundle = create_blinding_session(
        [v1, v2],
        output_dir=blind_dir,
        metadata_csv=meta_csv,
        seed=42,
        prefix="trial",
        study_name="OFT_Cohort_1",
    )
    assert bundle.session_count == 2
    assert bundle.aliases == ("trial_001", "trial_002")

    # Manifest must NEVER leak original filenames or group names
    manifest_raw = bundle.manifest_path.read_text(encoding="utf-8")
    assert "KO_drug" not in manifest_raw
    assert "WT_saline" not in manifest_raw
    assert "mouse01" not in manifest_raw

    # Private key must enforce restrictive 0o600 permissions on POSIX
    if os.name == "posix":
        mode = stat.S_IMODE(bundle.key_path.stat().st_mode)
        assert mode == 0o600

    # Resolve path, record audit event, and unblind to Cohort Metadata CSV
    resolved = resolve_blinded_media_path("trial_001", bundle.key_path)
    assert resolved in {v1.resolve(), v2.resolve()}
    record_blinding_audit_event(
        bundle.manifest_path,
        alias="trial_001",
        action="scored",
        annotator="CY",
        mark_status="completed",
    )
    status = summarize_blinding_status(bundle.manifest_path)
    assert status["status_counts"]["completed"] == 1
    assert status["annotators"] == ["CY"]

    unblind_csv = tmp_path / "unblinded.csv"
    unblind_to_cohort_metadata_csv(bundle.key_path, output_csv=unblind_csv)
    ub_df = pd.read_csv(unblind_csv)
    assert set(ub_df["recording"]) == {"trial_001", "trial_002"}
    assert set(ub_df["group"]) == {"KO_drug", "WT_saline"}

    # Headless BlindingManagerDialog loads queue without showing filenames
    dlg = BlindingManagerDialog()
    dlg.manifest_edit.setText(str(bundle.manifest_path))
    dlg.refresh_queue()
    assert dlg.queue_table.rowCount() == 2
    assert dlg.queue_table.item(0, 0).text() == "trial_001"
    dlg.close()

    # Unified report includes ARRIVE 2.0 Methods & Provenance Card
    t_csv = tmp_path / "session_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": i,
                "instance_name": "mouse_1",
                "cx": float(i * 2),
                "cy": 20.0,
            }
            for i in range(15)
        ]
    ).to_csv(t_csv, index=False)
    artifacts = build_unified_analysis_report(
        t_csv,
        output_dir=tmp_path / "unified_out",
        fps=30.0,
        px_per_cm=10.0,
        blinding_manifest=bundle.manifest_path,
        include_plots=False,
    )
    arrive = artifacts.payload.get("arrive_provenance")
    assert arrive is not None
    assert arrive["schema"] == "arrive_2_0_provenance/v1"
    assert "zero-copy blinding" in arrive["methods_paragraph"].lower()
    assert (
        "ARRIVE 2.0 Methods & Reproducibility Card"
        in artifacts.markdown_path.read_text(encoding="utf-8")
    )
    assert "ARRIVE 2.0 Methods" in artifacts.html_path.read_text(encoding="utf-8")

    # CLI round-trip for `annolid-run blind status`
    rc = cli_main(["blind", "status", str(bundle.manifest_path), "--json"])
    assert rc == 0


# ---------------------------------------------------------------------------
# 5. Bento-Grade PETH & Clock-Drift Sync
# ---------------------------------------------------------------------------


def test_clock_sync_drift_fit_and_peth_permutation_significance(tmp_path: Path):
    # True linear clock: t_ext = 1.0002 * t_vid + 1.500 (200 ppm drift)
    vid_pulses = np.array([10.0, 60.0, 120.0, 240.0, 360.0])
    ext_pulses = 1.0002 * vid_pulses + 1.5
    fit = estimate_sync_offset_and_drift(vid_pulses, ext_pulses)
    assert pytest.approx(fit.offset_s, abs=1e-5) == 1.5
    assert pytest.approx(fit.drift_ppm, abs=1e-2) == 200.0
    assert fit.rmse_ms < 0.01

    # Synthetic 20 Hz fiber photometry trace with clear +4 SD transients right after bout onset
    rng = np.random.default_rng(7)
    t = np.arange(0.0, 200.0, 0.05, dtype=np.float64)
    sig = rng.normal(0.0, 0.25, size=t.size)
    onsets = [20.0, 45.0, 75.0, 105.0, 135.0, 165.0]
    intervals = []
    for onset in onsets:
        sig += 2.5 * np.exp(-0.5 * ((t - (onset + 1.0)) / 0.4) ** 2)
        intervals.append(
            BehaviorInterval(
                subject="m1", behavior="sniff", start=onset, end=onset + 3.0
            )
        )

    stream = LoadedExternalStream(
        spec=ExternalDataStreamSpec(
            file_path=str(tmp_path / "dff.csv"), title="GCaMP dF/F"
        ),
        resolved_path=tmp_path / "dff.csv",
        times_raw=t,
        values=sig,
    )
    peth = compute_peri_event_histogram(
        stream,
        intervals,
        behavior="sniff",
        pre_s=3.0,
        post_s=5.0,
        bin_s=0.1,
        n_permutations=100,
        seed=123,
    )
    assert peth.n_trials == 6
    assert peth.post_auc > 3.0
    assert 0.6 <= peth.peak_latency_s <= 1.4
    assert int(np.sum(peth.significant_bins)) >= 5

    svg_path = write_peth_svg(peth, tmp_path / "peth.svg")
    csv_path = write_peth_csv(peth, tmp_path / "peth.csv")
    assert "<svg" in svg_path.read_text(encoding="utf-8")
    peth_df = pd.read_csv(csv_path)
    assert {
        "time_from_event_s",
        "mean",
        "sem",
        "perm_ci_low",
        "perm_ci_high",
        "significant",
    }.issubset(peth_df.columns)
    assert "<polyline" in render_peth_svg(peth)


# ---------------------------------------------------------------------------
# 6. Bidirectional VOS Disagreement Verification & Span Resolution
# ---------------------------------------------------------------------------


def _write_frame_json(
    folder: Path, frame_idx: int, boxes: dict[str, tuple[float, float, float, float]]
) -> None:
    shapes = []
    for label, (x1, y1, x2, y2) in boxes.items():
        shapes.append(
            {
                "label": label,
                "shape_type": "polygon",
                "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "flags": {},
            }
        )
    payload = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": f"frame_{frame_idx:06d}.png",
        "imageHeight": 200,
        "imageWidth": 200,
    }
    (folder / f"frame_{frame_idx:06d}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def test_bidirectional_verification_detects_swap_and_computes_review_burden(
    tmp_path: Path,
):
    fwd_dir = tmp_path / "forward"
    bwd_dir = tmp_path / "backward"
    merged_dir = tmp_path / "merged"
    fwd_dir.mkdir()
    bwd_dir.mkdir()

    box_a = (10.0, 10.0, 50.0, 50.0)
    box_b = (120.0, 120.0, 160.0, 160.0)
    box_div = (10.0, 10.0, 20.0, 20.0)  # tiny diverged mask -> low IoU

    for f in range(100):
        _write_frame_json(fwd_dir, f, {"mouse_1": box_a, "mouse_2": box_b})
        if f in {50, 51}:
            # Swapped identities between forward and backward passes
            _write_frame_json(bwd_dir, f, {"mouse_1": box_b, "mouse_2": box_a})
        elif f == 80:
            # Mask divergence without swap
            _write_frame_json(bwd_dir, f, {"mouse_1": box_div, "mouse_2": box_b})
        else:
            _write_frame_json(bwd_dir, f, {"mouse_1": box_a, "mouse_2": box_b})

    report_json = tmp_path / "bidir_report.json"
    res = compare_bidirectional_tracks(
        fwd_dir,
        bwd_dir,
        iou_threshold=0.5,
        merged_output_dir=merged_dir,
        report_path=report_json,
    )
    assert res.total_frames == 100
    assert res.agreed_frames == 97
    assert res.disagreement_frames == 3
    assert res.identity_swap_frames == 2
    assert res.mask_divergence_frames == 1
    assert pytest.approx(res.verified_frame_pct, abs=1e-4) == 97.0
    assert pytest.approx(res.review_burden_pct, abs=1e-4) == 3.0
    assert len(res.spans) == 2
    # Identity swap span must be ranked #1
    top = res.spans[0]
    assert top.rank == 1
    assert top.kind == "identity_swap"
    assert (top.frame_start, top.frame_end) == (50, 51)
    assert top.swapped_pairs == (("mouse_1", "mouse_2"),)
    assert report_json.is_file()

    # Resolve swap span by choosing backward pass
    updated = resolve_disagreement_span(
        merged_dir, fwd_dir, bwd_dir, frame_start=50, frame_end=51, choice="backward"
    )
    assert updated == 2
    fixed_payload = json.loads(
        (merged_dir / "frame_000050.json").read_text(encoding="utf-8")
    )
    assert fixed_payload["flags"]["bidirectional_verified"] is True
    assert fixed_payload["flags"]["bidirectional_status"] == "resolved_backward"

    # CLI check
    rc = cli_main(["verify-bidirectional", str(fwd_dir), str(bwd_dir), "--json"])
    assert rc == 0


# ---------------------------------------------------------------------------
# 7. Real Video FFmpeg Timing Audit + CFR Conversion & Bidirectional Runner/Dialog
# ---------------------------------------------------------------------------


def test_real_video_timing_audit_cfr_conversion_and_bidirectional_runner(
    qapp, tmp_path: Path
):
    import shutil
    import cv2

    from annolid.core.media.timing import convert_video_to_cfr, inspect_video_timing
    from annolid.gui.widgets.bidirectional_verify_dialog import (
        BidirectionalVerifyDialog,
    )
    from annolid.tracking.bidirectional_cutie import run_bidirectional_vos_segment

    # Create a real 20-frame MP4 video on disk
    vid_path = tmp_path / "synthetic_trial.mp4"
    writer = cv2.VideoWriter(
        str(vid_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        20.0,
        (160, 120),
    )
    assert writer.isOpened()
    for i in range(20):
        frame = np.full((120, 160, 3), (i * 10) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    timing_rep = inspect_video_timing(vid_path)
    assert timing_rep.is_vfr is False
    assert timing_rep.effective_fps is not None
    assert 18.0 <= timing_rep.effective_fps <= 22.0
    assert cli_main(["check-timing", str(vid_path), "--strict", "--json"]) == 0

    if shutil.which("ffmpeg"):
        cfr_path = convert_video_to_cfr(
            vid_path, tmp_path / "trial_cfr.mp4", target_fps=20.0
        )
        assert cfr_path.is_file()
        cfr_rep = inspect_video_timing(cfr_path)
        assert cfr_rep.is_vfr is False
        assert cfr_rep.effective_fps is not None
        assert pytest.approx(cfr_rep.effective_fps, abs=1.0) == 20.0

    # End-to-end bidirectional VOS segment runner with deterministic mock propagator
    seed_start = tmp_path / "seed_0.json"
    seed_end = tmp_path / "seed_9.json"
    box_a = [[10, 10], [50, 10], [50, 50], [10, 50]]
    box_b = [[90, 60], [130, 60], [130, 100], [90, 100]]
    base_seed = {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {"label": "mouse_1", "shape_type": "polygon", "points": box_a, "flags": {}},
            {"label": "mouse_2", "shape_type": "polygon", "points": box_b, "flags": {}},
        ],
        "imageHeight": 120,
        "imageWidth": 160,
    }
    seed_start.write_text(json.dumps(base_seed), encoding="utf-8")
    seed_end.write_text(json.dumps(base_seed), encoding="utf-8")

    def _mock_propagate(frame_seq, seed_payload, direction):
        out = {}
        for fnum, _rgb in frame_seq:
            if direction == "backward" and fnum == 5:
                out[fnum] = {
                    **base_seed,
                    "shapes": [
                        {
                            "label": "mouse_1",
                            "shape_type": "polygon",
                            "points": box_b,
                            "flags": {},
                        },
                        {
                            "label": "mouse_2",
                            "shape_type": "polygon",
                            "points": box_a,
                            "flags": {},
                        },
                    ],
                }
            else:
                out[fnum] = dict(base_seed)
        return out

    bidir_out = tmp_path / "bidir_seg"
    res = run_bidirectional_vos_segment(
        vid_path,
        start_seed_json=seed_start,
        end_seed_json=seed_end,
        output_dir=bidir_out,
        start_frame=0,
        end_frame=9,
        propagate_fn=_mock_propagate,
    )
    assert res.total_frames == 10
    assert res.identity_swap_frames == 1
    assert res.spans[0].frame_start == 5
    assert res.spans[0].kind == "identity_swap"

    # Headless BidirectionalVerifyDialog loads folders, emits jumpToFrameRequested, and resolves span
    dlg = BidirectionalVerifyDialog(
        forward_dir=bidir_out / "forward",
        backward_dir=bidir_out / "backward",
        merged_dir=bidir_out / "verified",
    )
    jumped: list[int] = []
    dlg.jumpToFrameRequested.connect(jumped.append)
    dlg.run_comparison()
    assert dlg.spans_table.rowCount() == 1
    dlg.spans_table.selectRow(0)
    dlg._jump_to_selected_span()
    assert jumped == [5]
    dlg._resolve_selected("forward")
    assert dlg.spans_table.item(0, 2).text() == "resolved_forward"
    dlg.close()


def test_blinding_alias_path_traversal_rejection(tmp_path: Path):
    from annolid.services.blinding import BlindingError

    v1 = tmp_path / "sample.mp4"
    v1.write_bytes(b"v")
    bundle = create_blinding_session([v1], output_dir=tmp_path / "b", seed=1)
    with pytest.raises(BlindingError):
        resolve_blinded_media_path("../escape", bundle.key_path)


# ---------------------------------------------------------------------------
# 8. Social Hierarchy (Elo, David's Score, Landau's h') & Repeated-Measures / 2-Way ANOVA
# ---------------------------------------------------------------------------


def test_social_hierarchy_metrics_svgs_and_cli(tmp_path: Path):
    from annolid.behavior.social_hierarchy import (
        DirectedInteraction,
        analyze_social_hierarchy,
        render_dominance_network_svg,
        render_elo_trajectories_svg,
        write_social_hierarchy_report,
    )

    # Strictly linear 4-mouse dominance hierarchy: alpha > beta > gamma > delta
    events = [
        DirectedInteraction("alpha", "beta", 1.0, "chase"),
        DirectedInteraction("alpha", "gamma", 2.0, "chase"),
        DirectedInteraction("alpha", "delta", 3.0, "chase"),
        DirectedInteraction("beta", "gamma", 4.0, "chase"),
        DirectedInteraction("beta", "delta", 5.0, "chase"),
        DirectedInteraction("gamma", "delta", 6.0, "chase"),
        DirectedInteraction("alpha", "beta", 7.0, "attack"),
        DirectedInteraction("beta", "delta", 8.0, "displacement"),
    ]
    rep = analyze_social_hierarchy(events)
    assert [r.subject for r in rep.individuals] == ["alpha", "beta", "gamma", "delta"]
    assert pytest.approx(rep.landau_h, abs=1e-6) == 1.0
    assert pytest.approx(rep.landau_h_prime, abs=1e-6) == 1.0
    assert rep.reciprocity == 0.0
    assert rep.individuals[0].elo_rating > rep.individuals[-1].elo_rating
    assert rep.individuals[0].norm_davids_score > rep.individuals[-1].norm_davids_score
    assert "<polyline" in render_elo_trajectories_svg(rep)
    assert "<circle" in render_dominance_network_svg(rep)

    out_files = write_social_hierarchy_report(rep, tmp_path / "hier_out")
    assert Path(out_files["json"]).is_file()
    assert Path(out_files["csv"]).is_file()

    # CLI test
    csv_in = tmp_path / "interactions.csv"
    csv_in.write_text(
        "timestamp_s,actor,recipient,behavior\n"
        "1.0,alpha,beta,chase\n"
        "2.0,beta,gamma,chase\n"
        "3.0,alpha,gamma,chase\n",
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "social-hierarchy",
                str(csv_in),
                "--output-dir",
                str(tmp_path / "cli_h"),
                "--json",
            ]
        )
        == 0
    )


def test_repeated_measures_and_two_way_factorial_anova():
    from annolid.behavior.stats import (
        friedman_test,
        paired_t_test,
        two_way_anova,
        wilcoxon_signed_rank_exact,
    )

    before = [10.0, 12.0, 11.0, 9.0, 13.0, 10.5, 11.5, 12.5]
    after = [18.0, 21.0, 19.5, 17.0, 22.0, 18.5, 20.0, 21.5]
    t_stat, p_t, mean_diff, dz = paired_t_test(before, after)
    assert t_stat > 10.0
    assert p_t < 1e-4
    assert mean_diff > 7.0
    assert dz > 3.0

    w_stat, p_w = wilcoxon_signed_rank_exact(before, after)
    assert w_stat == 0.0
    assert p_w < 0.02

    # Exact untied Wilcoxon branch (n=6, all positive diffs -> 2 / 2^6 = 0.03125)
    w_ex, p_ex = wilcoxon_signed_rank_exact(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [2.1, 4.3, 6.6, 9.0, 11.5, 14.1],
    )
    assert w_ex == 0.0
    assert abs(p_ex - (2.0 / 64.0)) < 1e-12

    # Friedman across 3 repeated days with monotonic increase (plus tied row variant)
    mat = np.array(
        [
            [1.0, 3.0, 6.0],
            [2.0, 4.0, 7.0],
            [1.5, 3.5, 6.5],
            [2.5, 5.0, 8.0],
            [1.2, 3.8, 7.2],
            [2.1, 4.4, 7.9],
        ]
    )
    q_stat, p_f = friedman_test(mat)
    assert q_stat > 10.0
    assert p_f < 0.01

    mat_tied = np.array(
        [
            [1.0, 1.0, 6.0],
            [2.0, 2.0, 7.0],
            [1.5, 1.5, 6.5],
            [2.5, 2.5, 8.0],
            [1.2, 1.2, 7.2],
            [2.1, 2.1, 7.9],
        ]
    )
    q_tied, p_tied = friedman_test(mat_tied)
    assert q_tied > 10.0
    assert p_tied < 0.01

    # 2x2 Genotype x Sex factorial design with strong interaction
    vals = [
        10.0,
        10.5,
        9.5,
        10.2,  # WT | F (~10)
        10.1,
        9.9,
        10.4,
        9.8,  # WT | M (~10)
        10.2,
        9.8,
        10.1,
        10.0,  # KO | F (~10)
        25.0,
        26.0,
        24.5,
        25.5,  # KO | M (~25 -> strong Genotype x Sex interaction!)
    ]
    geno = ["WT"] * 8 + ["KO"] * 8
    sex = ["F"] * 4 + ["M"] * 4 + ["F"] * 4 + ["M"] * 4
    anova = two_way_anova(vals, geno, sex)
    assert anova.df_a == 1
    assert anova.df_b == 1
    assert anova.df_interaction == 1
    assert anova.df_resid == 12
    assert anova.p_interaction < 1e-6
    assert anova.partial_eta2_interaction > 0.9


# ---------------------------------------------------------------------------
# 9. Multi-Arena Virtual ROI Splitter & Movement / NWB (ndx-pose) Exporters
# ---------------------------------------------------------------------------


def test_multi_arena_roi_splitter_csv_and_labelme(tmp_path: Path):
    from annolid.postprocessing.multi_arena import (
        grid_arena_rois,
        split_labelme_dir_by_arenas,
        split_tracking_csv_by_arenas,
    )

    arenas = grid_arena_rois(400, 400, rows=2, cols=2)
    assert len(arenas) == 4

    track_csv = tmp_path / "four_arenas_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "m1",
                "cx": 50.0,
                "cy": 50.0,
                "x1": 40,
                "y1": 40,
                "x2": 60,
                "y2": 60,
            },
            {
                "frame_number": 0,
                "instance_name": "m2",
                "cx": 250.0,
                "cy": 50.0,
                "x1": 240,
                "y1": 40,
                "x2": 260,
                "y2": 60,
            },
            {
                "frame_number": 0,
                "instance_name": "m3",
                "cx": 50.0,
                "cy": 250.0,
                "x1": 40,
                "y1": 240,
                "x2": 60,
                "y2": 260,
            },
            {
                "frame_number": 0,
                "instance_name": "m4",
                "cx": 250.0,
                "cy": 250.0,
                "x1": 240,
                "y1": 240,
                "x2": 260,
                "y2": 260,
            },
        ]
    ).to_csv(track_csv, index=False)

    res = split_tracking_csv_by_arenas(
        track_csv, arenas, tmp_path / "split_csv", rezero_origin=True
    )
    assert res.unassigned_count == 0
    assert sum(res.arena_row_counts.values()) == 4
    # Arena 4 has origin (200, 200), so (250, 250) re-zeroes to (50, 50)
    a4_df = pd.read_csv(res.arena_outputs["arena_4"])
    assert pytest.approx(float(a4_df["cx"].iloc[0]), abs=1e-6) == 50.0
    assert pytest.approx(float(a4_df["cy"].iloc[0]), abs=1e-6) == 50.0

    # LabelMe directory split
    lm_dir = tmp_path / "lm_multi"
    lm_dir.mkdir()
    _write_frame_json(
        lm_dir,
        0,
        {"m1": (20.0, 20.0, 60.0, 60.0), "m4": (220.0, 220.0, 260.0, 260.0)},
    )
    lm_res = split_labelme_dir_by_arenas(
        lm_dir, arenas, tmp_path / "split_lm", rezero_origin=True
    )
    assert lm_res.arena_row_counts["arena_1"] == 1
    assert lm_res.arena_row_counts["arena_4"] == 1
    a4_json = json.loads(
        (Path(lm_res.arena_outputs["arena_4"]) / "frame_000000.json").read_text(
            encoding="utf-8"
        )
    )
    assert a4_json["shapes"][0]["points"][0] == [20.0, 20.0]

    # CLI check
    rc = cli_main(
        [
            "split-arenas",
            str(track_csv),
            "-o",
            str(tmp_path / "cli_split"),
            "--grid",
            "2x2",
            "--image-width",
            "400",
            "--image-height",
            "400",
            "--json",
        ]
    )
    assert rc == 0


def test_movement_npz_and_nwb_ndx_pose_spec_export(tmp_path: Path):
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.nwb_movement import (
        build_nwb_pose_spec,
        export_pose_to_movement,
    )

    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(100.0, 50.0, score=0.95),
                            "tail_base": PosePoint(60.0, 50.0, score=0.90),
                        },
                    )
                ],
            ),
            PoseFrame(
                frame_index=2,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(120.0, 60.0, score=0.92),
                            "tail_base": PosePoint(80.0, 60.0, score=0.88),
                        },
                    )
                ],
            ),
        ],
        keypoints=["nose", "tail_base"],
        edges=[("nose", "tail_base")],
        instances=["mouse_1"],
    )

    out_mov = export_pose_to_movement(
        ds,
        tmp_path / "mouse_pose.npz",
        fps=20.0,
        px_per_cm=10.0,
        fill_missing_frames=True,
    )
    assert out_mov["format"] == "movement_npz"
    assert out_mov["shape"] == [3, 2, 2, 1]  # frames 0,1,2; x/y; 2 kps; 1 ind
    npz_data = np.load(out_mov["output_path"])
    assert (
        pytest.approx(float(npz_data["position"][0, 0, 0, 0]), abs=1e-6) == 10.0
    )  # 100px / 10px/cm
    assert np.isnan(npz_data["position"][1, 0, 0, 0])  # padded missing frame 1

    ev_csv = tmp_path / "etho.csv"
    ev_csv.write_text(
        "Recording time,Subject,Behavior,Event\n"
        "0.0,mouse_1,sniff,start\n"
        "1.5,mouse_1,sniff,stop\n",
        encoding="utf-8",
    )
    spec = build_nwb_pose_spec(
        ds,
        fps=20.0,
        px_per_cm=10.0,
        behavior_events_csv=ev_csv,
    )
    assert spec["skeleton"]["nodes"] == ["nose", "tail_base"]
    assert spec["skeleton"]["edges"] == [[0, 1]]
    assert spec["space_unit"] == "cm"
    assert len(spec["behavior_intervals"]) == 1
    assert spec["behavior_intervals"][0]["behavior"] == "sniff"

    # NWB spec round-trip back to canonical PoseDataset
    from annolid.annotation.pose_interop.nwb_movement import nwb_pose_spec_to_dataset

    rt_ds, rt_intervals = nwb_pose_spec_to_dataset(spec)
    assert rt_ds.keypoints == ["nose", "tail_base"]
    assert rt_ds.edges == [("nose", "tail_base")]
    assert rt_ds.instances == ["mouse_1"]
    assert len(rt_ds.frames) == 2
    assert (
        pytest.approx(rt_ds.frames[0].instances[0].keypoints["nose"].x, abs=1e-6)
        == 10.0
    )
    assert len(rt_intervals) == 1
    assert rt_intervals[0]["behavior"] == "sniff"


# ---------------------------------------------------------------------------
# 10. Wave 3: Study Manager & Profiles, Active/Motif/NBO, LED Sync, USV,
#     Social Primitives, Cohort Factorial/RM, Freezing Timestamps & 3D Multicam
# ---------------------------------------------------------------------------


def test_study_manager_profiles_resumable_batch_and_project_hub_ui(tmp_path: Path):
    from annolid.engine.cli import main as cli_main
    from annolid.gui.widgets.project_hub_dialog import ProjectHubDialog
    from annolid.services.study_manager import (
        discover_study_sessions,
        filter_study_sessions,
        get_workspace_profile,
        list_assay_recipes,
        load_study_manifest,
        run_study_batch,
        save_study_manifest,
    )

    assert (
        get_workspace_profile("behavioral_assay").default_assay_profile == "open_field"
    )
    assert len(list_assay_recipes()) >= 5

    vid_dir = tmp_path / "cohort_videos"
    vid_dir.mkdir()
    (vid_dir / "mouse_01.mp4").write_bytes(b"fake_mp4_1")
    (vid_dir / "mouse_02.mp4").write_bytes(b"fake_mp4_2")
    (vid_dir / "mouse_01_tracking.csv").write_text(
        "frame_number,instance_name,cx,cy\n0,m1,1,1\n", encoding="utf-8"
    )

    manifest = discover_study_sessions(
        vid_dir,
        study_name="OFT_Study",
        arena_ids=["arena_1", "arena_2"],
    )
    assert len(manifest.sessions) == 4
    mpath = save_study_manifest(manifest, tmp_path / "study_manifest.json")

    calls: list[str] = []

    def _runner(row):
        calls.append(row.session_id)
        if row.session_id.startswith("mouse_02") and len(calls) == 3:
            raise RuntimeError("transient gpu OOM")
        return {"tracked": True, "qc_warnings": 1 if "arena_2" in row.arena_id else 0}

    after_first = run_study_batch(mpath, session_runner=_runner, resume=True)
    assert after_first.summary_counts()["completed"] == 3
    assert after_first.summary_counts()["failed"] == 1

    # Resume with retry_failed=True should ONLY re-run the failed session
    calls.clear()
    after_resume = run_study_batch(
        mpath, session_runner=_runner, resume=True, retry_failed=True
    )
    assert len(calls) == 1
    assert after_resume.summary_counts()["completed"] == 4
    alerts = filter_study_sessions(after_resume, qc_alerts_only=True)
    assert len(alerts) == 2

    # CLI study init & status
    cli_manifest = tmp_path / "cli_study.json"
    assert (
        cli_main(["study", "init", str(vid_dir), "-o", str(cli_manifest), "--json"])
        == 0
    )
    assert cli_main(["study", "status", str(cli_manifest), "--refresh", "--json"]) == 0
    assert len(load_study_manifest(cli_manifest).sessions) == 2

    # Headless ProjectHubDialog Batch Study tab & QC alerts filter
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    dlg = ProjectHubDialog()
    dlg.set_study_manifest(after_resume, mpath)
    assert dlg.study_table.rowCount() == 4
    dlg.qc_alerts_only_check.setChecked(True)
    assert dlg.study_table.rowCount() == 2
    dlg.close()


def test_active_learning_classifier_motifs_and_nbo_registry(tmp_path: Path):
    from annolid.behavior.active_motif_workbench import (
        attach_nbo_annotations,
        discover_behavioral_motifs,
        extract_spatiotemporal_features,
        promote_motifs_to_events_csv,
        query_uncertain_bouts,
        suggest_nbo_terms,
        train_active_behavior_classifier,
    )
    from annolid.engine.cli import main as cli_main

    # NBO autocomplete & attachment
    groom_hits = suggest_nbo_terms("self_grooming")
    assert groom_hits and groom_hits[0].nbo_id == "NBO:0000017"
    nbo_map = attach_nbo_annotations(["freezing", "rearing", "social_investigation"])
    assert nbo_map["freezing"]["nbo_id"] == "NBO:0000370"
    assert nbo_map["social_investigation"]["nbo_id"] == "NBO:0000547"

    # Synthetic tracking CSV with immobile phase (frames 0..29) + fast locomotion phase (30..59)
    trk = tmp_path / "mouse_motion.csv"
    rows = ["frame_number,instance_name,cx,cy,x1,y1,x2,y2,area"]
    for f in range(60):
        if f < 30:
            cx, cy = 100.0 + 0.05 * (f % 2), 100.0
            w, h = 20.0, 20.0
        else:
            cx, cy = 100.0 + (f - 30) * 14.0, 100.0 + (f - 30) * 3.0
            w, h = 45.0, 16.0
        rows.append(
            f"{f},mouse_1,{cx:.2f},{cy:.2f},{cx - w / 2:.2f},{cy - h / 2:.2f},{cx + w / 2:.2f},{cy + h / 2:.2f},{w * h:.1f}"
        )
    trk.write_text("\n".join(rows) + "\n", encoding="utf-8")

    table = extract_spatiotemporal_features(trk, fps=30.0, px_per_cm=10.0)
    assert table.matrix.shape[0] == 60
    assert "speed" in table.feature_names

    # Build 2 source groups so leave-one-group-out CV runs cleanly
    X_all = np.vstack([table.matrix, table.matrix + 0.01])
    y_all = (["freezing"] * 30 + ["locomotion"] * 30) * 2
    groups = ["rec_A"] * 60 + ["rec_B"] * 60

    clf_rep = train_active_behavior_classifier(
        X_all,
        y_all,
        feature_names=table.feature_names,
        source_groups=groups,
        n_estimators=15,
    )
    assert clf_rep.split_mode == "source_group_leave_one_out"
    assert clf_rep.cv_accuracy >= 0.90
    assert clf_rep.cv_macro_f1 >= 0.90
    assert clf_rep.nbo_annotations["freezing"]["nbo_id"] == "NBO:0000370"

    exp = clf_rep.classifier.explain_frame(table.matrix[45])
    assert exp["predicted_class"] == "locomotion"
    assert len(exp["top_feature_contributions"]) >= 1

    unc = query_uncertain_bouts(
        clf_rep.classifier, table, top_k=5, entropy_quantile=0.8
    )
    assert len(unc) >= 1

    # Unsupervised motif discovery + promote to events CSV + CLI
    motifs = discover_behavioral_motifs(table, n_motifs=3, seed=7)
    assert motifs.n_motifs == 3
    assert len(motifs.bouts) >= 2
    ev_out = promote_motifs_to_events_csv(
        motifs, tmp_path / "promoted_motifs.csv", name_map={"Motif_01": "rest_state"}
    )
    assert ev_out.is_file()
    assert "rest_state" in ev_out.read_text(encoding="utf-8")

    rc = cli_main(
        [
            "discover-motifs",
            str(trk),
            "--fps",
            "30",
            "--n-motifs",
            "3",
            "--output-dir",
            str(tmp_path / "motif_cli"),
            "--json",
        ]
    )
    assert rc == 0
    assert (tmp_path / "motif_cli" / "motif_discovery.json").is_file()


def test_sync_led_detector_and_usv_behavior_coupling(tmp_path: Path):
    import cv2

    from annolid.behavior.external_data import extract_sync_led_pulses_from_video
    from annolid.behavior.usv_coupling import (
        analyze_usv_behavior_coupling,
        export_calls_to_whisperseg_json,
        load_deepsqueak_calls,
        load_whisperseg_calls,
        render_usv_coupling_svg,
    )
    from annolid.engine.cli import main as cli_main

    # Create synthetic video with bright LED flashes inside ROI (8, 8, 16, 16) at frames 5, 15, 25
    vid = tmp_path / "led_sync.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    assert writer.isOpened()
    for f in range(35):
        frame = np.full((64, 64, 3), 10, dtype=np.uint8)
        if f in {5, 6, 15, 16, 25, 26}:
            frame[8:24, 8:24] = 245
        writer.write(frame)
    writer.release()

    # External TTL pulses shifted by +1.20 s with +500 ppm clock drift
    expected_vid_t = [0.5, 1.5, 2.5]
    ext_ttls = [1.20 + 1.0005 * t for t in expected_vid_t]
    led_rep = extract_sync_led_pulses_from_video(
        vid,
        (8, 8, 16, 16),
        fps_override=10.0,
        external_ttl_times_s=ext_ttls,
    )
    assert list(led_rep.pulse_frames) == [5, 15, 25]
    assert led_rep.clock_fit is not None
    assert pytest.approx(led_rep.clock_fit.offset_s, abs=1e-3) == 1.20
    assert pytest.approx(led_rep.clock_fit.drift_ppm, abs=5.0) == 500.0

    assert (
        cli_main(
            [
                "sync-led",
                str(vid),
                "--roi",
                "8,8,16,16",
                "--fps",
                "10",
                "--ttl-times",
                ",".join(f"{t:.6f}" for t in ext_ttls),
                "--json",
            ]
        )
        == 0
    )

    # DeepSqueak CSV + WhisperSeg JSON round-trip & USV-behavior coupling
    ds_csv = tmp_path / "deepsqueak_calls.csv"
    ds_csv.write_text(
        "ID,Label,Accepted,Begin Time (s),End Time (s),Principal Frequency (kHz),Low Freq (kHz),High Freq (kHz),Score\n"
        "1,Flat,1,1.2,1.28,62.5,58.0,67.0,0.94\n"
        "2,Step,1,2.1,2.20,71.0,64.0,78.0,0.91\n"
        "3,Noise,0,3.0,3.10,20.0,18.0,22.0,0.10\n"
        "4,Trill,1,7.5,7.62,68.0,60.0,76.0,0.96\n",
        encoding="utf-8",
    )
    calls = load_deepsqueak_calls(ds_csv)
    assert len(calls) == 3  # Rejected call filtered out
    ws_json = export_calls_to_whisperseg_json(calls, tmp_path / "calls_ws.json")
    assert len(load_whisperseg_calls(ws_json)) == 3

    ev_csv = tmp_path / "social_events.csv"
    ev_csv.write_text(
        "Recording time,Subject,Behavior,Event\n"
        "1.0,mouse_1,sniffing,start\n"
        "3.0,mouse_1,sniffing,stop\n"
        "6.0,mouse_1,grooming,start\n"
        "10.0,mouse_1,grooming,stop\n",
        encoding="utf-8",
    )
    usv_rep = analyze_usv_behavior_coupling(calls, ev_csv, session_duration_s=10.0)
    assert usv_rep.total_calls == 3
    by_beh = {r.behavior: r for r in usv_rep.rows}
    assert by_beh["sniffing"].call_count == 2
    assert pytest.approx(by_beh["sniffing"].call_rate_hz, abs=1e-6) == 1.0
    assert by_beh["sniffing"].enrichment_ratio > 3.0
    assert "<svg" in render_usv_coupling_svg(usv_rep)

    assert (
        cli_main(
            [
                "usv-coupling",
                str(ds_csv),
                str(ev_csv),
                "--session-duration",
                "10",
                "--output-dir",
                str(tmp_path / "usv_cli"),
                "--json",
            ]
        )
        == 0
    )
    assert (tmp_path / "usv_cli" / "usv_behavior_coupling.svg").is_file()


def test_social_primitives_cohort_rm_factorial_and_unified_report(tmp_path: Path):
    import pandas as pd

    from annolid.behavior.cohort import (
        CohortRecordingSpec,
        analyze_behavior_cohort,
        compute_repeated_measures_comparisons,
        compute_two_way_cohort_anova,
    )
    from annolid.behavior.social_hierarchy import (
        analyze_social_hierarchy,
        extract_directed_social_interactions_from_tracking,
    )
    from annolid.behavior.usv_coupling import USVCall, analyze_usv_behavior_coupling
    from annolid.core.media.timing import FrameTimestamps
    from annolid.postprocessing.freezing_analyzer import summarize_freezing_bouts
    from annolid.services.unified_reporting import build_unified_analysis_report

    # 1. Automated directed social primitive extraction (Alpha chases Beta across 25 frames)
    trk = tmp_path / "chase_tracking.csv"
    lines = ["frame_number,instance_name,cx,cy"]
    for f in range(25):
        lines.append(f"{f},Alpha,{100.0 + f * 6.0:.2f},100.0")
        lines.append(f"{f},Beta,{140.0 + f * 6.0:.2f},100.0")
    trk.write_text("\n".join(lines) + "\n", encoding="utf-8")

    interactions = extract_directed_social_interactions_from_tracking(
        trk, fps=10.0, contact_distance=60.0, speed_threshold=20.0, min_bout_frames=3
    )
    assert any(
        ev.winner == "Alpha" and ev.loser == "Beta" and ev.behavior == "chase"
        for ev in interactions
    )
    hier_rep = analyze_social_hierarchy(interactions)
    assert hier_rep.individuals[0].subject == "Alpha"

    # 2. Cohort repeated-measures (paired Pre vs Post) + 2-way Genotype x Sex ANOVA
    specs: list[CohortRecordingSpec] = []
    # 12 subjects: 6 WT (3F, 3M), 6 KO (3F, 3M), each with Pre & Post sessions
    idx = 0
    for geno in ("WT", "KO"):
        for sex in ("F", "M"):
            for rep in range(3):
                subj = f"{geno}_{sex}_{rep}"
                for cond in ("Pre", "Post"):
                    idx += 1
                    ev_p = tmp_path / f"rec_{idx}.csv"
                    # Strong Genotype x Sex interaction in KO|M plus Pre->Post shift
                    dur = 2.0 + (0.2 * rep)
                    if geno == "KO" and sex == "M":
                        dur += 8.0
                    if cond == "Post":
                        dur += 3.5
                    ev_p.write_text(
                        f"Recording time,Subject,Behavior,Event\n"
                        f"0.0,{subj},groom,start\n"
                        f"{dur:.2f},{subj},groom,stop\n",
                        encoding="utf-8",
                    )
                    specs.append(
                        CohortRecordingSpec(
                            recording_id=f"{subj}_{cond}",
                            events_csv=ev_p,
                            group=geno,
                            session_duration_s=30.0,
                            metadata={"genotype": geno, "sex": sex, "condition": cond},
                        )
                    )
    cohort_rep = analyze_behavior_cohort(specs)
    rm_rows = compute_repeated_measures_comparisons(
        cohort_rep, condition_column="condition"
    )
    assert len(rm_rows) == 1
    assert rm_rows[0].parametric_test == "paired_t"
    assert rm_rows[0].n_subjects_complete == 12
    assert rm_rows[0].p_parametric is not None and rm_rows[0].p_parametric < 1e-6

    # 2-way ANOVA across Post-only recordings (or full with pseudoreplication warning!)
    anova_all = compute_two_way_cohort_anova(
        cohort_rep, factor_a_column="genotype", factor_b_column="sex"
    )
    assert len(anova_all) == 1
    assert "pseudoreplication" in anova_all[0].pseudoreplication_warning.lower()
    assert anova_all[0].result.p_interaction < 1e-4

    # 3. Hardware-timestamp freezing bout summary (variable dt = 0.2s per frame -> 5 frames = 1.0s)
    ts = FrameTimestamps(
        frame_indices=np.arange(10, dtype=np.int64),
        timestamps_s=np.arange(10, dtype=np.float64) * 0.2,
    )
    frz_df = pd.DataFrame(
        {
            "frame_number": list(range(10)),
            "instance_name": ["Alpha"] * 10,
            "freezing": [0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        }
    )
    frz_sum = summarize_freezing_bouts(frz_df, timestamps=ts, min_bout_duration_s=0.5)
    assert frz_sum["total_bouts"] == 1
    assert (
        pytest.approx(frz_sum["instances"]["Alpha"]["total_freezing_s"], abs=1e-4)
        == 1.0
    )

    # 4. Unified Report integrating bidirectional provenance + Social Hierarchy + USV SVGs
    usv_rep = analyze_usv_behavior_coupling(
        [USVCall(start_s=0.5, end_s=0.6, peak_freq_khz=65.0)],
        specs[0].events_csv,
        session_duration_s=30.0,
    )
    artifacts = build_unified_analysis_report(
        trk,
        output_dir=tmp_path / "unified_full",
        fps=10.0,
        bidirectional_summary={
            "bidirectional_verified_frame_pct": 99.72,
            "human_reviewed_spans": 2,
        },
        social_hierarchy_report=hier_rep,
        usv_coupling_report=usv_rep,
        include_plots=False,
    )
    arrive = artifacts.payload["arrive_provenance"]
    assert arrive["bidirectional_verified_frame_pct"] == 99.72
    assert arrive["human_reviewed_spans"] == 2
    html_text = artifacts.html_path.read_text(encoding="utf-8")
    assert "Social Hierarchy" in html_text
    assert "USV" in html_text
    assert "99.72%" in html_text


def test_multicam_3d_calibration_epipolar_ransac_and_kinematics(tmp_path: Path):
    from annolid.engine.cli import main as cli_main
    from annolid.postprocessing.multicam_3d import (
        CameraCalibration,
        MultiCameraCalibration,
        compute_3d_pose_kinematics,
        epipolar_distance_px,
        load_anipose_calibration_toml,
        matrix_to_rodrigues,
        project_epipolar_line,
        save_anipose_calibration_toml,
        triangulate_multiview_poses,
        triangulate_point_ransac,
    )

    def _look_at_cam(
        name: str, pos: np.ndarray, target: np.ndarray
    ) -> CameraCalibration:
        z_axis = target - pos
        z_axis = z_axis / np.linalg.norm(z_axis)
        up = np.array([0.0, 0.0, 1.0])
        x_axis = np.cross(z_axis, up)
        if np.linalg.norm(x_axis) < 1e-6:
            x_axis = np.array([1.0, 0.0, 0.0])
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R = np.vstack([x_axis, y_axis, z_axis])
        t = -(R @ pos)
        K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
        return CameraCalibration(
            name=name,
            matrix=K,
            distortions=np.zeros(5),
            rotation=matrix_to_rodrigues(R),
            translation=t,
            size=(640, 480),
        )

    target = np.array([0.0, 0.0, 2.0])
    calib = MultiCameraCalibration(
        cameras={
            "camA": _look_at_cam("camA", np.array([40.0, 0.0, 30.0]), target),
            "camB": _look_at_cam("camB", np.array([0.0, 40.0, 30.0]), target),
            "camC": _look_at_cam("camC", np.array([-35.0, -25.0, 35.0]), target),
        },
        metadata={"unit": "cm"},
    )

    toml_path = save_anipose_calibration_toml(calib, tmp_path / "calibration.toml")
    loaded = load_anipose_calibration_toml(toml_path)
    assert set(loaded.camera_names) == {"camA", "camB", "camC"}

    # Exact epipolar correspondence check
    pt_true = np.array([3.5, -2.0, 6.0])
    uv_a = loaded.get("camA").project_point(pt_true)
    uv_b = loaded.get("camB").project_point(pt_true)
    uv_c = loaded.get("camC").project_point(pt_true)

    assert (
        epipolar_distance_px(uv_a, uv_b, loaded.get("camA"), loaded.get("camB")) < 1e-5
    )
    assert (
        epipolar_distance_px(
            uv_a,
            (uv_b[0] + 60.0, uv_b[1] - 40.0),
            loaded.get("camA"),
            loaded.get("camB"),
        )
        > 10.0
    )
    epi_seg = project_epipolar_line(uv_a, loaded.get("camA"), loaded.get("camB"))
    assert epi_seg is not None

    # RANSAC must reject a 150px outlier in camC and recover exact 3D point from camA + camB
    tri_pt = triangulate_point_ransac(
        {
            "camA": uv_a,
            "camB": uv_b,
            "camC": (uv_c[0] + 150.0, uv_c[1] - 120.0),
        },
        loaded,
        reproj_threshold_px=5.0,
    )
    assert set(tri_pt.inlier_cameras) == {"camA", "camB"}
    assert np.allclose(tri_pt.xyz, pt_true, atol=1e-3)

    # Multi-frame 3D trajectory with vertical rearing (z climbs from 1.5 cm to 8.5 cm) + CLI
    obs_frames: dict[str, dict[str, dict[str, list[float]]]] = {}
    for f in range(10):
        nose_3d = np.array([float(f) * 0.5, 0.0, 1.5 + float(f) * 0.8])
        body_3d = np.array([float(f) * 0.5 - 3.0, 0.0, 1.5])
        obs_frames[str(f)] = {
            "nose": {
                c: list(loaded.get(c).project_point(nose_3d))
                for c in loaded.camera_names
            },
            "body_center": {
                c: list(loaded.get(c).project_point(body_3d))
                for c in loaded.camera_names
            },
        }
    obs_json = tmp_path / "multiview_obs.json"
    obs_json.write_text(json.dumps({"frames": obs_frames}), encoding="utf-8")

    tri_res = triangulate_multiview_poses(
        {
            int(fk): {
                kp: {c: (xy[0], xy[1]) for c, xy in cmap.items()}
                for kp, cmap in kpmap.items()
            }
            for fk, kpmap in obs_frames.items()
        },
        loaded,
        smooth_window=3,
    )
    kin3d = compute_3d_pose_kinematics(tri_res, fps=10.0, rearing_z_threshold=5.0)
    assert kin3d["rearing_frames"] >= 4
    assert kin3d["max_nose_height_z"] > 7.5
    assert kin3d["total_distance_3d"] > 3.5

    rc = cli_main(
        [
            "triangulate-3d",
            str(toml_path),
            str(obs_json),
            "--fps",
            "10",
            "--rearing-z-threshold",
            "5.0",
            "--output-dir",
            str(tmp_path / "pose3d_cli"),
            "--json",
        ]
    )
    assert rc == 0
    assert (tmp_path / "pose3d_cli" / "kinematics_3d.json").is_file()


# ---------------------------------------------------------------------------
# 11. Wave 4: Workspace Profile Host Wiring, Active Motif GUI, Epipolar Sync
#     Overlay, NOR Nose-Oriented Exploration & Video Timing Guard Dialog
# ---------------------------------------------------------------------------


def test_workspace_profile_host_dock_visibility_and_recipe():
    from qtpy import QtWidgets

    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    class _FakeSettings:
        def __init__(self):
            self.store = {}

        def setValue(self, k, v):
            self.store[k] = v

    class _StubHost(ProjectWorkflowMixin):
        def __init__(self):
            self.settings = _FakeSettings()
            self.file_dock = QtWidgets.QDockWidget("Files")
            self.timeline_dock = QtWidgets.QDockWidget("Timeline")
            self.pdf_reader_dock = QtWidgets.QDockWidget("PDF")
            self.florence_dock = QtWidgets.QDockWidget("OCR")
            self.pdf_reader_dock.setVisible(True)
            self.florence_dock.setVisible(True)
            self.status_messages = []

        def status(self, msg):
            self.status_messages.append(msg)

    host = _StubHost()
    assert host.apply_workspace_profile("behavioral_assay") is True
    assert host.settings.store["ui/workspace_profile"] == "behavioral_assay"
    assert host.file_dock.isHidden() is False
    assert host.timeline_dock.isHidden() is False
    assert host.pdf_reader_dock.isHidden() is True
    assert host.florence_dock.isHidden() is True

    assert host.apply_assay_recipe("novel_object_social") is True
    assert host._preferred_assay_profile == "three_chamber_social"
    assert host.apply_workspace_profile("nonexistent_profile") is False


def test_active_behavior_motif_dialog_headless_ui(tmp_path: Path):
    from qtpy import QtCore, QtWidgets

    from annolid.gui.widgets.active_motif_dialog import ActiveBehaviorMotifDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    trk = tmp_path / "gui_motif_track.csv"
    rows = ["frame_number,instance_name,cx,cy,x1,y1,x2,y2,area"]
    for f in range(50):
        if f < 25:
            cx, cy = 80.0, 80.0
        else:
            cx, cy = 80.0 + (f - 25) * 12.0, 80.0 + (f - 25) * 4.0
        rows.append(
            f"{f},mouse_1,{cx:.1f},{cy:.1f},{cx - 10:.1f},{cy - 10:.1f},{cx + 10:.1f},{cy + 10:.1f},400.0"
        )
    trk.write_text("\n".join(rows) + "\n", encoding="utf-8")

    ev = tmp_path / "gui_seed_events.csv"
    ev.write_text(
        "Recording time,Subject,Behavior,Event\n"
        "0.0,mouse_1,freezing,start\n"
        "2.4,mouse_1,freezing,stop\n"
        "2.5,mouse_1,locomotion,start\n"
        "4.9,mouse_1,locomotion,stop\n",
        encoding="utf-8",
    )

    dlg = ActiveBehaviorMotifDialog(tracking_csv=trk, events_csv=ev, fps=10.0)
    dlg.n_motifs_spin.setValue(3)
    motifs = dlg.run_motif_discovery()
    assert motifs is not None
    assert dlg.motif_table.rowCount() == 3

    dlg.motif_table.selectRow(0)
    dlg.nbo_query_edit.setText("grooming")
    dlg._assign_name_to_selected_motif()
    assert dlg.motif_table.item(0, 1).text() == "grooming"

    # Active-learning training & triage deck
    clf_rep = dlg.run_active_training()
    assert clf_rep is not None
    assert dlg.triage_table.rowCount() >= 1
    dlg.triage_table.selectRow(0)
    assert "Local Frame Feature Attributions" in dlg.explain_text.toPlainText()

    # Verify shortcuts are strictly widget-scoped (AGENTS.md §4.3)
    shortcuts = dlg.findChildren(QtWidgets.QShortcut)
    assert len(shortcuts) >= 1
    assert all(sc.context() == QtCore.Qt.WidgetWithChildrenShortcut for sc in shortcuts)
    dlg.close()


def test_boris_sync_dock_live_epipolar_line_projection(tmp_path: Path):
    import cv2
    from qtpy import QtWidgets

    from annolid.gui.widgets.boris_sync_dock import BorisSyncWidget
    from annolid.postprocessing.multicam_3d import (
        CameraCalibration,
        MultiCameraCalibration,
        matrix_to_rodrigues,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # Create tiny valid secondary camera video
    sec_vid = tmp_path / "camB.mp4"
    writer = cv2.VideoWriter(
        str(sec_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240)
    )
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.full((240, 320, 3), 40, dtype=np.uint8))
    writer.release()

    K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]])
    cam_a = CameraCalibration(
        name="camA",
        matrix=K,
        distortions=np.zeros(5),
        rotation=np.zeros(3),
        translation=np.array([0.0, 0.0, 50.0]),
        size=(320, 240),
    )
    theta = np.deg2rad(35.0)
    R_b = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ]
    )
    cam_b = CameraCalibration(
        name="camB",
        matrix=K,
        distortions=np.zeros(5),
        rotation=matrix_to_rodrigues(R_b),
        translation=np.array([-15.0, 0.0, 50.0]),
        size=(320, 240),
    )
    calib = MultiCameraCalibration(cameras={"camA": cam_a, "camB": cam_b}, metadata={})

    dock = BorisSyncWidget()
    tile = dock.add_secondary_video(sec_vid, camera_name="camB")
    dock.set_multicam_calibration(calib, primary_camera="camA")

    uv_a = cam_a.project_point(np.array([2.0, -1.0, 0.0]))
    projected = dock.project_epipolar_from_primary(uv_a, label="nose")
    assert "camB" in projected
    assert tile._epipolar_segment is not None
    dock.clear_epipolar_overlays()
    assert tile._epipolar_segment is None
    dock.clear_secondary_videos()
    dock.close()


def test_nor_nose_oriented_exploration_and_video_timing_guard_dialog():
    from qtpy import QtWidgets

    from annolid.core.media.timing import VideoTimingReport
    from annolid.gui.widgets.video_timing_dialog import VideoTimingGuardDialog
    from annolid.postprocessing.zone_assay_profiles import (
        compute_nor_nose_oriented_exploration,
    )

    # Novel object at (100, 100), Familiar object at (300, 100); object_radius=15, interaction_radius=40
    # Frame 0: nose at (70, 100), body at (40, 100) -> facing right directly toward novel (0 deg) -> VALID novel
    # Frame 1: nose at (70, 100), body at (82, 100) -> body outside object (d=18>15) & facing left AWAY (180 deg) -> REJECTED
    # Frame 2: nose at (110, 100), body at (100, 100) -> body inside object_radius (climbing) -> EXCLUDED
    # Frame 3: nose at (270, 100), body at (240, 95) -> facing toward familiar (~9.5 deg) -> VALID familiar
    res = compute_nor_nose_oriented_exploration(
        nose_xy=[(70.0, 100.0), (70.0, 100.0), (110.0, 100.0), (270.0, 100.0)],
        body_xy=[(40.0, 100.0), (82.0, 100.0), (100.0, 100.0), (240.0, 95.0)],
        novel_center_xy=(100.0, 100.0),
        familiar_center_xy=(300.0, 100.0),
        object_radius=15.0,
        interaction_radius=40.0,
        max_bearing_deg=45.0,
        exclude_climbing=True,
        fps=10.0,
    )
    assert res["novel_exploration_frames"] == [0]
    assert res["familiar_exploration_frames"] == [3]
    assert res["nor_excluded_climbing_frames"] == 1
    assert res["nor_oriented_discrimination_index"] == 0.0
    assert res["nor_oriented_preference_pct"] == 50.0

    # Headless VideoTimingGuardDialog rendering
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    dlg = VideoTimingGuardDialog()
    rep = VideoTimingReport(
        video_path="demo_vfr.mp4",
        probe_backend="ffprobe",
        is_vfr=True,
        nominal_fps=30.0,
        average_fps=29.4,
        effective_fps=29.8,
        probed_frames=300,
        duration_s=10.0,
        cv_dt=0.06,
        dropped_frame_gaps=({"frame_index": 42, "dt_s": 0.14, "estimated_dropped": 3},),
        warnings=("Detected 1 dropped-frame gap",),
        recommendation="Convert to CFR or attach hardware timestamps CSV.",
    )
    dlg.apply_timing_report(rep)
    assert "WARNING (VFR / Dropped Frames)" in dlg.summary_box.toPlainText()
    assert "Dropped-Frame Gaps" in dlg.summary_box.toPlainText()
    dlg.close()


# ---------------------------------------------------------------------------
# 12. Wave 5: Audio Clap Sync, NWB TimeSeries, Cohort Post-Hoc CLI, MWM/EPM
#     Sub-Metrics, Bidirectional Preview, Active Retrain, Canvas Epipolar Hook,
#     Blinding Dock Mask, ARRIVE SHA256/IRR, Batch Thread & Three.js 3D Export
# ---------------------------------------------------------------------------


def test_audio_clap_sync_and_nwb_external_timeseries(tmp_path: Path):
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.annotation.pose_interop.nwb_movement import build_nwb_pose_spec
    from annolid.behavior.external_data import estimate_audio_pulse_sync_offset

    sr = 8000.0
    n = int(sr * 2.0)
    rng = np.random.default_rng(123)
    sig_a = 0.01 * rng.standard_normal(n)
    sig_b = 0.01 * rng.standard_normal(n)
    # Place clap burst at t=0.50s in A and t=0.85s in B -> true lag = +0.35s
    burst = np.hanning(400)
    sig_a[4000:4400] += 2.0 * burst
    sig_b[6800:7200] += 2.0 * burst

    sync = estimate_audio_pulse_sync_offset(sig_a, sr, sig_b, sr, envelope_hz=200.0)
    assert pytest.approx(sync["offset_s"], abs=0.015) == 0.35
    assert sync["peak_correlation"] > 0.85

    ds = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={"nose": PosePoint(10.0, 20.0, score=0.9)},
                    )
                ],
            )
        ],
        keypoints=["nose"],
        instances=["mouse_1"],
    )
    spec = build_nwb_pose_spec(
        ds,
        fps=30.0,
        external_streams=[
            {
                "name": "gcamp_dff",
                "unit": "dF/F",
                "timestamps_s": [0.0, 0.5, 1.0],
                "values": [0.1, 2.2, 0.4],
            }
        ],
    )
    assert len(spec["external_timeseries"]) == 1
    assert spec["external_timeseries"][0]["name"] == "gcamp_dff"
    assert spec["external_timeseries"][0]["unit"] == "dF/F"


def test_cohort_posthoc_cli_and_mwm_epm_submetrics(tmp_path: Path, capsys):
    from shapely.geometry import Polygon

    from annolid.engine.cli import main as cli_main
    from annolid.postprocessing.zone_assay_profiles import (
        compute_epm_head_dip_and_sap,
        compute_mwm_gallagher_proximity,
    )

    # 1. CLI behavior-cohort with --repeated-measures and --two-way (plus posthoc_contrasts)
    manifest_rows = [
        "recording_id,events_csv,group,genotype,sex,condition,session_duration_s"
    ]
    idx = 0
    for geno in ("WT", "KO"):
        for sex in ("F", "M"):
            for rep in range(2):
                subj = f"{geno}_{sex}_{rep}"
                for cond in ("Pre", "Post"):
                    idx += 1
                    ev_p = tmp_path / f"c_{idx}.csv"
                    dur = (
                        2.0
                        + 0.3 * rep
                        + (6.0 if (geno == "KO" and sex == "M") else 0.0)
                        + (3.0 if cond == "Post" else 0.0)
                    )
                    ev_p.write_text(
                        f"Recording time,Subject,Behavior,Event\n0.0,{subj},groom,start\n{dur:.2f},{subj},groom,stop\n",
                        encoding="utf-8",
                    )
                    manifest_rows.append(
                        f"{subj}_{cond},{ev_p},{geno},{geno},{sex},{cond},30.0"
                    )
    manifest_csv = tmp_path / "cohort_manifest.csv"
    manifest_csv.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")

    rc = cli_main(
        [
            "behavior-cohort",
            "--manifest",
            str(manifest_csv),
            "--repeated-measures",
            "condition",
            "--two-way",
            "genotype,sex",
            "--json",
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert len(parsed["repeated_measures"]) == 1
    assert len(parsed["two_way_anova"]) == 1
    assert len(parsed["two_way_anova"][0]["posthoc_contrasts"]) == 6  # C(4, 2) cells

    # 2. MWM Gallagher proximity & CSE
    mwm = compute_mwm_gallagher_proximity(
        [(100.0, 0.0), (50.0, 0.0), (0.0, 0.0)],
        platform_center_xy=(0.0, 0.0),
        fps=10.0,
        px_per_cm=10.0,
    )
    assert mwm["unit"] == "cm"
    assert pytest.approx(mwm["mwm_gallagher_mean_proximity"], abs=1e-4) == 5.0
    assert pytest.approx(mwm["mwm_cumulative_search_error"], abs=1e-4) == 1.5

    # 3. EPM Head-dip & Stretch-Attend Posture (SAP)
    open_arm = Polygon([(0, 0), (100, 0), (100, 20), (0, 20)])
    epm = compute_epm_head_dip_and_sap(
        nose_xy=[(50, -5), (50, -6), (50, 10), (50, 10), (50, 10)],
        body_xy=[(50, 10), (50, 10), (50, 10), (51, 10), (51, 10)],
        open_arm_polygons=[open_arm],
        body_elongation=[1.1, 1.1, 1.9, 1.95, 1.9],
        sap_elongation_threshold=1.65,
        fps=10.0,
    )
    assert epm["epm_head_dip_frames"] == 2
    assert epm["epm_head_dip_bouts"] == 1
    assert epm["epm_sap_frames"] == 3
    assert epm["epm_sap_bouts"] == 1


def test_bidirectional_preview_and_active_retrain_loop(tmp_path: Path):
    from qtpy import QtWidgets

    from annolid.behavior.active_motif_workbench import discover_motifs_from_embeddings
    from annolid.gui.widgets.active_motif_dialog import ActiveBehaviorMotifDialog
    from annolid.gui.widgets.bidirectional_verify_dialog import (
        BidirectionalVerifyDialog,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Bidirectional side-by-side preview on swapped frame
    fwd_dir = tmp_path / "fwd"
    bwd_dir = tmp_path / "bwd"
    fwd_dir.mkdir()
    bwd_dir.mkdir()
    box_a = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]
    box_b = [[120.0, 10.0], [160.0, 10.0], [160.0, 50.0], [120.0, 50.0]]
    for f in range(4):
        swapped = f in {1, 2}
        (fwd_dir / f"frame_{f:04d}.json").write_text(
            json.dumps(
                {
                    "imageWidth": 200,
                    "imageHeight": 100,
                    "shapes": [
                        {"label": "M1", "shape_type": "polygon", "points": box_a},
                        {"label": "M2", "shape_type": "polygon", "points": box_b},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (bwd_dir / f"frame_{f:04d}.json").write_text(
            json.dumps(
                {
                    "imageWidth": 200,
                    "imageHeight": 100,
                    "shapes": [
                        {
                            "label": "M2" if swapped else "M1",
                            "shape_type": "polygon",
                            "points": box_a,
                        },
                        {
                            "label": "M1" if swapped else "M2",
                            "shape_type": "polygon",
                            "points": box_b,
                        },
                    ],
                }
            ),
            encoding="utf-8",
        )
    bdlg = BidirectionalVerifyDialog(forward_dir=fwd_dir, backward_dir=bwd_dir)
    res = bdlg.run_comparison()
    assert res is not None and len(res.spans) == 1
    assert len(bdlg.fwd_preview._shapes) == 2
    assert len(bdlg.bwd_preview._shapes) == 2
    bdlg.close()

    # 2. Active-learning iterative retrain loop + embedding motif discovery
    trk = tmp_path / "retrain_trk.csv"
    rows = ["frame_number,instance_name,cx,cy,x1,y1,x2,y2,area"]
    for f in range(50):
        if f < 20:
            cx = 50.0 + 0.1 * (f % 2)
        elif f < 30:
            cx = 50.0 + (f - 20) * 3.5
        else:
            cx = 85.0 + (f - 30) * 14.0
        rows.append(f"{f},m1,{cx:.1f},50.0,{cx - 10:.1f},40.0,{cx + 10:.1f},60.0,400.0")
    trk.write_text("\n".join(rows) + "\n", encoding="utf-8")
    ev = tmp_path / "retrain_ev.csv"
    ev.write_text(
        "Recording time,Subject,Behavior,Event\n"
        "0.0,m1,rest,start\n1.4,m1,rest,stop\n"
        "3.4,m1,run,start\n4.8,m1,run,stop\n",
        encoding="utf-8",
    )
    adlg = ActiveBehaviorMotifDialog(tracking_csv=trk, events_csv=ev, fps=10.0)
    assert adlg.run_active_training() is not None
    assert adlg._retrain_round == 1
    adlg.triage_table.selectRow(0)
    adlg._apply_selected_triage_label()
    rep2 = adlg.retrain_with_relabels()
    assert rep2 is not None
    assert adlg._retrain_round == 2
    adlg.close()

    # EmbeddingGemma / external embedding motif discovery
    rng = np.random.default_rng(9)
    emb = np.vstack([rng.normal(-3.0, 0.2, (30, 8)), rng.normal(3.0, 0.2, (30, 8))])
    mrep = discover_motifs_from_embeddings(emb, n_motifs=2, fps=15.0)
    assert mrep.n_motifs == 2
    assert len(mrep.bouts) >= 2


def test_canvas_epipolar_hook_blinding_dock_and_arrive_sha256_irr(tmp_path: Path):
    import cv2
    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.behavior_interaction_mixin import BehaviorInteractionMixin
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.widgets.boris_sync_dock import BorisSyncWidget
    from annolid.postprocessing.multicam_3d import (
        CameraCalibration,
        MultiCameraCalibration,
        matrix_to_rodrigues,
    )
    from annolid.services.unified_reporting import build_unified_analysis_report

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Canvas selection -> BorisSyncWidget live epipolar projection
    sec_vid = tmp_path / "sec_cam.mp4"
    writer = cv2.VideoWriter(
        str(sec_vid), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    for _ in range(3):
        writer.write(np.full((120, 160, 3), 30, dtype=np.uint8))
    writer.release()

    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    cam_a = CameraCalibration(
        "camA", K, np.zeros(5), np.zeros(3), np.array([0.0, 0.0, 40.0]), (160, 120)
    )
    th = np.deg2rad(30.0)
    R_b = np.array(
        [[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]]
    )
    cam_b = CameraCalibration(
        "camB",
        K,
        np.zeros(5),
        matrix_to_rodrigues(R_b),
        np.array([-10.0, 0.0, 40.0]),
        (160, 120),
    )

    class _FakeShape:
        label = "nose"
        points = [QtCore.QPointF(80.0, 60.0)]

    class _FakeCanvas:
        selectedShapes = [_FakeShape()]
        shapes = selectedShapes

    class _EpiHost(BehaviorInteractionMixin):
        pass

    ehost = _EpiHost()
    ehost.canvas = _FakeCanvas()
    ehost.boris_sync_widget = BorisSyncWidget()
    tile = ehost.boris_sync_widget.add_secondary_video(sec_vid, camera_name="camB")
    ehost.boris_sync_widget.set_multicam_calibration(
        MultiCameraCalibration({"camA": cam_a, "camB": cam_b}, {}),
        primary_camera="camA",
    )
    ehost._update_epipolar_guides_from_canvas()
    assert tile._epipolar_segment is not None
    ehost.boris_sync_widget.clear_secondary_videos()
    ehost.boris_sync_widget.close()

    # 2. Blinding file_dock masking
    class _BlindHost(ToolingDialogsMixin):
        pass

    bhost = _BlindHost()
    bhost.fileListWidget = QtWidgets.QListWidget()
    bhost.fileListWidget.addItem("WT_drugHigh_mouse04_0001.png")
    bhost.fileListWidget.addItem("WT_drugHigh_mouse04_0002.png")
    assert bhost._mask_file_dock_for_blinding("blind_007") == 2
    assert "WT_drugHigh" not in bhost.fileListWidget.item(0).text()
    assert "[BLINDED] blind_007" in bhost.fileListWidget.item(0).text()

    # 3. ARRIVE 2.0 checkpoint SHA-256 & IRR summary
    trk = tmp_path / "arrive_trk.csv"
    trk.write_text(
        "frame_number,instance_name,cx,cy\n0,m1,10,10\n1,m1,12,10\n", encoding="utf-8"
    )
    ckpt = tmp_path / "fastpose_nano.onnx"
    ckpt.write_bytes(b"deterministic_model_weights_bytes")
    arts = build_unified_analysis_report(
        trk,
        output_dir=tmp_path / "arrive_out",
        fps=30.0,
        include_plots=False,
        model_checkpoint_paths=[ckpt],
        irr_summary={"cohens_kappa": 0.91, "krippendorffs_alpha": 0.89},
    )
    arrive = arts.payload["arrive_provenance"]
    assert "fastpose_nano.onnx" in arrive["model_checkpoints_sha256"]
    assert len(arrive["model_checkpoints_sha256"]["fastpose_nano.onnx"]) == 64
    assert "Cohen's kappa=0.910" in arrive["methods_paragraph"]
    assert "Krippendorff's alpha=0.890" in arrive["methods_paragraph"]


def test_project_hub_batch_runner_workspace_restore_and_threejs_3d(tmp_path: Path):
    import time
    from qtpy import QtWidgets

    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
    from annolid.gui.widgets.project_hub_dialog import ProjectHubDialog
    from annolid.postprocessing.multicam_3d import (
        triangulated_poses_to_threejs_skeleton_json,
    )
    from annolid.services.study_manager import (
        discover_study_sessions,
        save_study_manifest,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Project Hub background QThread batch queue runner
    vdir = tmp_path / "batch_vids"
    vdir.mkdir()
    (vdir / "s1.mp4").write_bytes(b"v1")
    (vdir / "s2.mp4").write_bytes(b"v2")
    manifest = discover_study_sessions(vdir, study_name="BG_Study")
    mpath = save_study_manifest(manifest, tmp_path / "bg_study.json")

    hub = ProjectHubDialog()
    hub.set_study_manifest(manifest, mpath)
    started = hub.start_study_batch(
        session_runner=lambda _r: {"tracked": True, "qc_warnings": 0}
    )
    assert started is True
    deadline = time.monotonic() + 5.0
    while hub._batch_thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    assert hub._batch_thread is None
    assert hub._study_manifest is not None
    assert hub._study_manifest.summary_counts()["completed"] == 2
    hub.close()

    # 2. Startup workspace profile restore
    class _MemSettings:
        def __init__(self):
            self.d = {"ui/workspace_profile": "behavioral_assay"}

        def value(self, k, default=""):
            return self.d.get(k, default)

        def setValue(self, k, v):
            self.d[k] = v

    class _RestoreHost(ProjectWorkflowMixin):
        def __init__(self):
            self.settings = _MemSettings()
            self.file_dock = QtWidgets.QDockWidget("Files")
            self.pdf_reader_dock = QtWidgets.QDockWidget("PDF")
            self.pdf_reader_dock.setVisible(True)

    rhost = _RestoreHost()
    assert rhost.restore_saved_workspace_profile() == "behavioral_assay"
    assert rhost.pdf_reader_dock.isHidden() is True

    # 3. Three.js 3D skeleton JSON export
    tri = {
        "keypoints": ["nose", "body_center"],
        "frames": {
            "0": {
                "nose": {"x": 1.0, "y": 2.0, "z": 3.0},
                "body_center": {"x": 0.0, "y": 2.0, "z": 1.5},
            },
            "1": {
                "nose": {"x": 2.0, "y": 2.5, "z": 6.0},
                "body_center": {"x": 1.0, "y": 2.5, "z": 1.5},
            },
        },
    }
    tjs = triangulated_poses_to_threejs_skeleton_json(
        tri, edges=[("nose", "body_center")], fps=30.0
    )
    assert tjs["schema"] == "annolid_threejs_skeleton_3d/v1"
    assert tjs["edges"] == [[0, 1]]
    assert tjs["frame_count"] == 2
    assert tjs["bounds"]["max"][2] == 6.0


def test_wave6_swap_ids_here_and_bidirectional_triage_dialog(tmp_path: Path):
    import json
    from qtpy import QtWidgets

    from annolid.gui.widgets.bidirectional_verify_dialog import (
        BidirectionalVerifyDialog,
    )
    from annolid.postprocessing.bidirectional_verification import (
        compare_bidirectional_tracks,
        swap_span_identities,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    fwd_dir = tmp_path / "fwd"
    bwd_dir = tmp_path / "bwd"
    merged_dir = tmp_path / "merged"
    fwd_dir.mkdir()
    bwd_dir.mkdir()

    def _rect(x0: float, y0: float, label: str) -> dict:
        return {
            "label": label,
            "shape_type": "polygon",
            "points": [
                [x0, y0],
                [x0 + 20.0, y0],
                [x0 + 20.0, y0 + 20.0],
                [x0, y0 + 20.0],
            ],
        }

    # Frames 0..1 match; frames 2..3 have swapped identities in forward pass
    for f in range(4):
        if f < 2:
            fwd_shapes = [_rect(10.0, 10.0, "mouse_1"), _rect(80.0, 10.0, "mouse_2")]
        else:
            fwd_shapes = [_rect(10.0, 10.0, "mouse_2"), _rect(80.0, 10.0, "mouse_1")]
        bwd_shapes = [_rect(10.0, 10.0, "mouse_1"), _rect(80.0, 10.0, "mouse_2")]
        for d, shapes in ((fwd_dir, fwd_shapes), (bwd_dir, bwd_shapes)):
            (d / f"frame_{f:04d}.json").write_text(
                json.dumps(
                    {
                        "imagePath": f"frame_{f:04d}.jpg",
                        "imageWidth": 200,
                        "imageHeight": 200,
                        "shapes": shapes,
                    }
                ),
                encoding="utf-8",
            )

    report = compare_bidirectional_tracks(fwd_dir, bwd_dir, iou_threshold=0.5)
    assert len(report.spans) >= 1

    # Direct API swap into an output directory
    swap_out = tmp_path / "swap_api_out"
    n_swapped = swap_span_identities(
        swap_out,
        fwd_dir,
        frame_start=2,
        frame_end=3,
        label_a="mouse_1",
        label_b="mouse_2",
    )
    assert n_swapped == 2
    f2 = json.loads((swap_out / "frame_0002.json").read_text(encoding="utf-8"))
    # The left box (x=10) should now be mouse_1 again
    left_box = min(f2["shapes"], key=lambda s: s["points"][0][0])
    assert left_box["label"] == "mouse_1"

    # Dialog wiring: Swap IDs Here button swaps labels into merged_dir
    dlg = BidirectionalVerifyDialog(
        forward_dir=fwd_dir, backward_dir=bwd_dir, merged_dir=merged_dir
    )
    assert hasattr(dlg, "swap_ids_btn")
    dlg.run_comparison()
    assert dlg.spans_table.rowCount() >= 1
    dlg.spans_table.selectRow(0)
    dlg._swap_ids_selected()
    f2_after = json.loads((merged_dir / "frame_0002.json").read_text(encoding="utf-8"))
    assert (
        min(f2_after["shapes"], key=lambda s: s["points"][0][0])["label"] == "mouse_1"
    )
    dlg.close()


def test_wave6_motif_montage_clip_replay_embeddings_and_pose_zone_features(
    tmp_path: Path,
):
    import json
    from qtpy import QtCore, QtWidgets

    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.behavior.active_motif_workbench import (
        extract_spatiotemporal_features,
    )
    from annolid.gui.widgets.active_motif_dialog import (
        ActiveBehaviorMotifDialog,
        MotifMontageCanvas,
    )

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Tracking CSV + Zone JSON + PoseDataset -> enriched spatiotemporal features
    trk = tmp_path / "pose_zone_trk.csv"
    rows = ["frame_number,instance_name,cx,cy,x1,y1,x2,y2"]
    pose_frames = []
    for f in range(30):
        cx = 50.0 + f * 2.0
        cy = 50.0
        rows.append(
            f"{f},mouse_1,{cx:.1f},{cy:.1f},{cx - 10:.1f},{cy - 5:.1f},{cx + 10:.1f},{cy + 5:.1f}"
        )
        # Bend neck/head slightly on second half of frames
        nose_y = cy if f < 15 else cy + 8.0
        pose_frames.append(
            PoseFrame(
                frame_index=f,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(x=cx + 12.0, y=nose_y, score=0.95),
                            "neck": PosePoint(x=cx, y=cy, score=0.95),
                            "tail_base": PosePoint(x=cx - 12.0, y=cy, score=0.95),
                        },
                    )
                ],
            )
        )
    trk.write_text("\n".join(rows) + "\n", encoding="utf-8")

    zone_json = tmp_path / "arena_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "Center Arena",
                        "shape_type": "rectangle",
                        "points": [[40.0, 30.0], [80.0, 70.0]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    pose_ds = PoseDataset(
        keypoints=["nose", "neck", "tail_base"],
        frames=pose_frames,
    )
    ft = extract_spatiotemporal_features(
        trk,
        fps=10.0,
        zone_file=zone_json,
        pose_dataset=pose_ds,
    )
    assert "zone_dist_center_arena" in ft.feature_names
    assert "in_zone_center_arena" in ft.feature_names
    assert "pose_body_length" in ft.feature_names
    assert "pose_head_bend_rad" in ft.feature_names
    assert "pose_nose_offset" in ft.feature_names
    idx_in = ft.feature_names.index("in_zone_center_arena")
    assert ft.matrix[0, idx_in] == 1.0  # cx=50 inside [40, 80]
    assert ft.matrix[-1, idx_in] == 0.0  # cx=108 outside [40, 80]
    idx_bend = ft.feature_names.index("pose_head_bend_rad")
    assert ft.matrix[0, idx_bend] < 0.05  # straight
    assert ft.matrix[-1, idx_bend] > 0.3  # bent

    # 2. MotifMontageCanvas + load_embeddings_npz + Space clip replay signal
    dlg = ActiveBehaviorMotifDialog(tracking_csv=trk)
    assert isinstance(dlg.montage_canvas, MotifMontageCanvas)
    shortcuts = dlg.findChildren(QtWidgets.QShortcut)
    assert shortcuts
    assert all(sc.context() == QtCore.Qt.WidgetWithChildrenShortcut for sc in shortcuts)

    rng = np.random.default_rng(7)
    emb = np.vstack(
        [
            rng.normal(loc=[-3.0, 0.0, 0.0, 0.0], scale=0.2, size=(15, 4)),
            rng.normal(loc=[3.0, 0.0, 0.0, 0.0], scale=0.2, size=(15, 4)),
        ]
    )
    emb_npz = tmp_path / "lisbet_embeddings.npz"
    np.savez(emb_npz, embeddings=emb, frames=np.arange(30, dtype=np.int64))
    dlg.n_motifs_spin.setValue(2)
    rep = dlg.load_embeddings_npz(emb_npz)
    assert rep is not None
    assert rep.n_motifs == 2

    replayed: list[tuple[int, int]] = []
    dlg.replayBoutRequested.connect(lambda s, e: replayed.append((s, e)))
    dlg.motif_table.selectRow(0)
    dlg._on_replay_shortcut()
    assert len(replayed) == 1
    assert replayed[0][1] >= replayed[0][0]
    dlg.close()


def test_wave6_analysis_studio_exports_and_vfr_banner(tmp_path: Path):
    from qtpy import QtWidgets

    from annolid.core.media.timing import VideoTimingReport
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Analysis Studio direct export buttons exist on AnalysisStudioWidget
    studio_dlg = AnalysisStudioDialog()
    assert hasattr(studio_dlg.studio, "export_movement_btn")
    assert hasattr(studio_dlg.studio, "export_nwb_btn")
    assert hasattr(studio_dlg.studio, "export_peth_btn")
    assert hasattr(studio_dlg.studio, "events_csv_edit")
    studio_dlg.close()

    # 2. Auto VFR banner helper surfaces non-blocking warning in status bar
    class _VFRHost(QtWidgets.QMainWindow, ToolingDialogsMixin):
        pass

    host = _VFRHost()
    report = VideoTimingReport(
        video_path=str(tmp_path / "phone_clip.mp4"),
        probe_backend="ffprobe",
        is_vfr=True,
        nominal_fps=30.0,
        average_fps=27.6,
        effective_fps=27.4,
        probed_frames=120,
        duration_s=4.38,
        cv_dt=0.14,
        dropped_frame_gaps=(
            {"frame_before": 10, "frame_after": 12, "gap_s": 0.12},
            {"frame_before": 45, "frame_after": 47, "gap_s": 0.14},
        ),
        warnings=("Variable frame rate detected.",),
        recommendation="Transcode to CFR.",
    )
    host.show_vfr_timing_banner(report)
    assert "VFR" in host.statusBar().currentMessage()
    assert "dropped gaps=2" in host.statusBar().currentMessage()
    host.close()


def test_wave6_radial_undistortion_and_nor_engine_nose_orientation(tmp_path: Path):
    import pandas as pd
    from qtpy import QtWidgets

    from annolid.gui.widgets.spatial_calibration_dialog import (
        SpatialCalibrationDialog,
    )
    from annolid.postprocessing.spatial_calibration import PlanarCalibration
    from annolid.postprocessing.zone_analysis_engine import GenericZoneEngine
    from annolid.postprocessing.zone_schema import ZoneShapeSpec

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Brown-Conrady radial/tangential lens undistortion + homography round-trip
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    dist = np.array([-0.18, 0.04, 0.001, -0.001, 0.0], dtype=np.float64)

    def _distort(pts_ideal: np.ndarray) -> np.ndarray:
        out = []
        k1, k2, p1, p2, k3 = dist
        for u, v in pts_ideal:
            x = (u - K[0, 2]) / K[0, 0]
            y = (v - K[1, 2]) / K[1, 1]
            r2 = x * x + y * y
            rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            out.append([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]])
        return np.asarray(out, dtype=np.float64)

    # Ideal pinhole projection of a 40x40 cm square arena onto pixels [120..520, 40..440]
    world_corners = np.array(
        [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]], dtype=np.float64
    )
    ideal_px = np.array(
        [[120.0, 40.0], [520.0, 40.0], [520.0, 440.0], [120.0, 440.0]],
        dtype=np.float64,
    )
    distorted_px = _distort(ideal_px)

    base_cal = PlanarCalibration.from_correspondences(
        distorted_px, world_corners, unit="cm"
    )
    undist_cal = PlanarCalibration.from_correspondences(
        distorted_px,
        world_corners,
        unit="cm",
        camera_matrix=K,
        dist_coeffs=dist,
    )
    assert undist_cal.has_lens_distortion is True

    # Test interior distorted points corresponding to exact world points
    test_world = np.array([[20.0, 20.0], [30.0, 10.0], [10.0, 35.0]], dtype=np.float64)
    test_ideal_px = np.column_stack(
        [120.0 + test_world[:, 0] * 10.0, 40.0 + test_world[:, 1] * 10.0]
    )
    test_dist_px = _distort(test_ideal_px)

    rx, ry = undist_cal.project_points(test_dist_px[:, 0], test_dist_px[:, 1])
    recovered = np.column_stack([rx, ry])
    nx, ny = base_cal.project_points(test_dist_px[:, 0], test_dist_px[:, 1])
    naive = np.column_stack([nx, ny])
    assert np.max(np.abs(recovered - test_world)) < 0.05
    # Undistorted calibration must be dramatically more accurate than naive linear homography
    assert np.max(np.abs(recovered - test_world)) < np.max(np.abs(naive - test_world))

    # Persist & reload lens distortion parameters
    cal_path = undist_cal.save(tmp_path / "undist_cal.json")
    reloaded = PlanarCalibration.load(cal_path)
    assert reloaded.has_lens_distortion is True
    rlx, rly = reloaded.project_points(test_dist_px[:, 0], test_dist_px[:, 1])
    assert np.allclose(np.column_stack([rlx, rly]), test_world, atol=0.05)

    # SpatialCalibrationDialog lens distortion hook
    sdlg = SpatialCalibrationDialog()
    sdlg.set_lens_distortion(camera_matrix=K, dist_coeffs=dist)
    assert sdlg._lens_camera_matrix is not None
    assert sdlg._lens_dist_coeffs is not None
    sdlg.close()

    # 2. ZoneAnalysisEngine automatic NOR nose-oriented exploration enrichment
    novel_zone = ZoneShapeSpec.from_shape_dict(
        {
            "label": "Novel Object",
            "shape_type": "rectangle",
            "points": [[80.0, 80.0], [120.0, 120.0]],
            "flags": {"semantic_type": "zone", "zone_kind": "interaction_zone"},
        }
    )
    fam_zone = ZoneShapeSpec.from_shape_dict(
        {
            "label": "Familiar Object",
            "shape_type": "rectangle",
            "points": [[280.0, 80.0], [320.0, 120.0]],
            "flags": {"semantic_type": "zone", "zone_kind": "interaction_zone"},
        }
    )
    rows = []
    # 12 frames facing Novel Object (body at (72, 100), nose at (84, 100) pointing right toward (100,100))
    for f in range(12):
        rows.append(
            {"frame_number": f, "instance_name": "mouse_1", "cx": 72.0, "cy": 100.0}
        )
        rows.append(
            {
                "frame_number": f,
                "instance_name": "mouse_1:nose",
                "cx": 84.0,
                "cy": 100.0,
            }
        )
    # 4 frames facing Familiar Object (body at (272, 100), nose at (284, 100) pointing right toward (300,100))
    for f in range(12, 16):
        rows.append(
            {"frame_number": f, "instance_name": "mouse_1", "cx": 272.0, "cy": 100.0}
        )
        rows.append(
            {
                "frame_number": f,
                "instance_name": "mouse_1:nose",
                "cx": 284.0,
                "cy": 100.0,
            }
        )
    df = pd.DataFrame(rows)
    engine = GenericZoneEngine(
        [novel_zone, fam_zone], fps=4.0, assay_profile="novel_object_recognition"
    )
    results = engine.analyze_dataframe(df)
    assert "mouse_1" in results
    indices = results["mouse_1"].assay_indices
    assert "nor_oriented_discrimination_index" in indices
    assert indices["nor_oriented_discrimination_index"] > 0.4
    assert (
        indices["nor_oriented_novel_seconds"] > indices["nor_oriented_familiar_seconds"]
    )


def test_wave6_nwb_capability_stereo_calibration_and_threejs_3d_viewer():
    import cv2

    from annolid.gui.widgets.threejs_viewer import ThreeJsViewerWidget
    from annolid.infrastructure.capabilities import CAPABILITIES, check_capability
    from annolid.postprocessing.multicam_3d import (
        CameraCalibration,
        calibrate_multicam_stereo_rig,
        triangulated_poses_to_threejs_skeleton_json,
    )

    # 1. NWB capability registered cleanly
    assert "nwb" in CAPABILITIES
    status = check_capability("nwb")
    assert status.name == "nwb"
    dep_modules = set(CAPABILITIES["nwb"].import_names)
    assert {"pynwb", "ndx_pose"} <= dep_modules

    # 2. Synthetic 2-camera stereo checkerboard calibration recovers exact baseline
    K = np.array(
        [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    dist = np.zeros(5, dtype=np.float64)
    # Camera 1 is shifted +12 cm along X in world -> t_cam1 = -R * [12, 0, 0]
    theta = np.deg2rad(6.0)
    R1 = np.array(
        [
            [np.cos(theta), 0.0, np.sin(theta)],
            [0.0, 1.0, 0.0],
            [-np.sin(theta), 0.0, np.cos(theta)],
        ],
        dtype=np.float64,
    )
    t1 = (-R1 @ np.array([[12.0], [0.0], [0.0]])).reshape(3, 1)

    cols, rows = 6, 4
    sq = 2.0
    obj_board = np.zeros((cols * rows, 3), dtype=np.float32)
    obj_board[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float32) * sq

    shared_views: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    poses = [
        (np.array([0.1, -0.15, 0.05]), np.array([-4.0, -3.0, 38.0])),
        (np.array([-0.18, 0.12, -0.08]), np.array([-1.0, -2.0, 42.0])),
        (np.array([0.22, 0.18, 0.12]), np.array([-3.0, -4.0, 46.0])),
        (np.array([-0.12, -0.22, 0.15]), np.array([-2.0, -1.5, 40.0])),
        (np.array([0.05, 0.25, -0.14]), np.array([-5.0, -2.5, 44.0])),
        (np.array([-0.24, -0.08, 0.06]), np.array([-2.5, -3.5, 39.0])),
        (np.array([0.15, -0.20, -0.10]), np.array([-3.5, -1.0, 45.0])),
        (np.array([-0.08, 0.14, 0.20]), np.array([-1.5, -3.0, 41.0])),
    ]
    for rvec_b, tvec_b in poses:
        R_b, _ = cv2.Rodrigues(rvec_b.astype(np.float64))
        pts_w = (R_b @ obj_board.T).T + tvec_b.reshape(1, 3)
        img0, _ = cv2.projectPoints(pts_w, np.zeros((3, 1)), np.zeros((3, 1)), K, dist)
        rvec1, _ = cv2.Rodrigues(R1)
        img1, _ = cv2.projectPoints(pts_w, rvec1, t1, K, dist)
        shared_views.append(
            {
                "cam0": (obj_board, img0.reshape(-1, 2).astype(np.float32)),
                "cam1": (obj_board, img1.reshape(-1, 2).astype(np.float32)),
            }
        )

    intrinsics = {
        "cam0": CameraCalibration(
            name="cam0",
            matrix=K,
            distortions=dist,
            rotation=np.zeros(3),
            translation=np.zeros(3),
            size=(640, 480),
        ),
        "cam1": CameraCalibration(
            name="cam1",
            matrix=K,
            distortions=dist,
            rotation=np.zeros(3),
            translation=np.zeros(3),
            size=(640, 480),
        ),
    }
    rig, diagnostics = calibrate_multicam_stereo_rig(
        intrinsics,
        shared_views,
        reference_camera="cam0",
    )
    assert set(rig.cameras.keys()) == {"cam0", "cam1"}
    recovered_baseline = float(np.linalg.norm(rig.cameras["cam1"].translation))
    assert abs(recovered_baseline - 12.0) < 0.25
    assert diagnostics["cam0->cam1"] < 0.5

    # 3. Three.js 3D pose skeleton HTML builder
    tjs = triangulated_poses_to_threejs_skeleton_json(
        {
            "keypoints": ["nose", "tail_base"],
            "frames": {
                "0": {
                    "nose": {"x": 1.0, "y": 2.0, "z": 3.0},
                    "tail_base": {"x": 0.0, "y": 2.0, "z": 1.0},
                }
            },
        },
        edges=[("nose", "tail_base")],
    )
    html = ThreeJsViewerWidget.build_3d_pose_skeleton_html(tjs, title="Mouse 3D Rig")
    assert "Mouse 3D Rig" in html
    assert "annolid_threejs_skeleton_3d/v1" in html
    assert "OrbitControls" in html


def test_wave6_usv_spectral_whisperseg_onnx_and_project_dialog_nbo(
    tmp_path: Path, monkeypatch
):
    import sys
    import types
    from qtpy import QtWidgets

    from annolid.behavior.usv_coupling import (
        detect_usv_calls_spectral,
        detect_usv_calls_whisperseg_onnx,
    )
    from annolid.domain import ProjectSchema
    from annolid.gui.widgets.project_dialog import ProjectDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. Pure-NumPy STFT spectral USV detector on synthetic 250 kHz mouse audio
    sr = 250_000.0
    n_samples = int(sr * 0.5)
    t = np.arange(n_samples, dtype=np.float64) / sr
    rng = np.random.default_rng(123)
    audio = rng.normal(0.0, 0.01, size=n_samples)
    # Call 1: 55 kHz burst from 0.10s to 0.16s
    m1 = (t >= 0.10) & (t <= 0.16)
    audio[m1] += 0.4 * np.sin(2.0 * np.pi * 55_000.0 * t[m1])
    # Call 2: 72 kHz burst from 0.30s to 0.35s
    m2 = (t >= 0.30) & (t <= 0.35)
    audio[m2] += 0.4 * np.sin(2.0 * np.pi * 72_000.0 * t[m2])

    calls = detect_usv_calls_spectral(audio, sr, fmin_hz=20_000.0, fmax_hz=120_000.0)
    assert len(calls) == 2
    assert abs(calls[0].start_s - 0.10) < 0.015
    assert (
        calls[0].peak_freq_khz is not None and abs(calls[0].peak_freq_khz - 55.0) < 2.0
    )
    assert abs(calls[1].start_s - 0.30) < 0.015
    assert (
        calls[1].peak_freq_khz is not None and abs(calls[1].peak_freq_khz - 72.0) < 2.0
    )

    # 2. WhisperSeg ONNX wrapper with mocked onnxruntime session
    fake_onnx = tmp_path / "whisperseg.onnx"
    fake_onnx.write_bytes(b"mock_onnx")

    class _FakeInput:
        name = "spec"
        shape = [1, 200, 100]

    class _FakeSession:
        def __init__(self, _path, providers=None):
            self.providers = providers

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outs, feed):
            spec_t = feed["spec"]
            n_t = spec_t.shape[-1]
            probs = np.zeros((1, n_t), dtype=np.float32)
            probs[0, int(0.2 * n_t) : int(0.35 * n_t)] = 0.92
            return [probs]

    fake_ort = types.SimpleNamespace(InferenceSession=_FakeSession)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    onnx_calls = detect_usv_calls_whisperseg_onnx(audio, sr, fake_onnx)
    assert len(onnx_calls) == 1
    assert onnx_calls[0].source_format == "whisperseg_onnx"
    assert onnx_calls[0].score is not None and onnx_calls[0].score > 0.85

    # 3. ProjectDialog NBO autocomplete attaches standardized NBO ID cleanly
    dlg = ProjectDialog(ProjectSchema())
    dlg.nbo_search_edit.setText("groom")
    assert dlg.nbo_suggest_combo.count() >= 1
    nbo_id = dlg.apply_nbo_term_to_selected_behavior()
    assert nbo_id == "NBO:0000017"
    schema = dlg.get_schema()
    assert any("NBO:0000017" in b.description for b in schema.behaviors)
    dlg.close()


def test_wave6_residual_risks_calibration_nor_checkerboard_wav_and_xss(tmp_path: Path):
    import json
    import wave
    import pandas as pd

    from annolid.behavior.usv_coupling import (
        detect_usv_calls_from_wav,
        detect_usv_calls_spectral,
    )
    from annolid.gui.widgets.threejs_viewer import ThreeJsViewerWidget
    from annolid.postprocessing.multicam_3d import (
        detect_checkerboard_or_charuco_corners,
    )
    from annolid.postprocessing.spatial_calibration import PlanarCalibration
    from annolid.postprocessing.zone_analysis_engine import GenericZoneEngine
    from annolid.postprocessing.zone_schema import ZoneShapeSpec

    # 1. PlanarCalibration unproject_points round-trip, distorted area Jacobian, ruler mode, and load()
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    dist = np.array([-0.22, 0.06, 0.001, -0.001, 0.0], dtype=np.float64)
    world_corners = np.array(
        [[0.0, 0.0], [40.0, 0.0], [40.0, 40.0], [0.0, 40.0]], dtype=np.float64
    )
    ideal_px = np.array(
        [[120.0, 40.0], [520.0, 40.0], [520.0, 440.0], [120.0, 440.0]],
        dtype=np.float64,
    )
    # Use PlanarCalibration's own forward distortion via unproject_points on a uniform model
    cal_ideal = PlanarCalibration.from_correspondences(
        ideal_px, world_corners, unit="cm"
    ).with_lens_distortion(K, dist)
    dx_c, dy_c = cal_ideal.unproject_points(world_corners[:, 0], world_corners[:, 1])
    distorted_corners = np.column_stack([dx_c, dy_c])
    # Fit directly from distorted corners + intrinsics -> project & unproject must invert cleanly!
    cal = PlanarCalibration.from_correspondences(
        distorted_corners,
        world_corners,
        unit="cm",
        camera_matrix=K,
        dist_coeffs=dist,
    )
    probe_world = np.array([[5.0, 5.0], [20.0, 20.0], [35.0, 32.0]], dtype=np.float64)
    upx, upy = cal.unproject_points(probe_world[:, 0], probe_world[:, 1])
    rx, ry = cal.project_points(upx, upy)
    assert np.allclose(rx, probe_world[:, 0], atol=0.05)
    assert np.allclose(ry, probe_world[:, 1], atol=0.05)
    # Lens-distorted area Jacobian must be finite and positive, and differ at edge vs center
    areas_cm2 = cal.transform_areas(
        upx, upy, np.array([100.0, 100.0, 100.0], dtype=np.float64)
    )
    assert np.all(np.isfinite(areas_cm2)) and np.all(areas_cm2 > 0.0)
    assert abs(float(areas_cm2[0]) - float(areas_cm2[1])) > 0.02

    # Ruler calibration with lens distortion undistorts endpoints before measuring px/cm
    ruler_cal = PlanarCalibration.from_ruler_points(
        distorted_corners[0],
        distorted_corners[1],
        40.0,
        camera_matrix=K,
        dist_coeffs=dist,
    )
    assert ruler_cal.has_lens_distortion is True
    assert abs(ruler_cal.px_per_cm_nominal - 10.0) < 0.05

    # PlanarCalibration.load forwards camera_matrix/dist_coeffs from correspondence JSON
    corr_json = tmp_path / "corr_with_lens.json"
    corr_json.write_text(
        json.dumps(
            {
                "src_points_px": distorted_corners.tolist(),
                "dst_points_cm": world_corners.tolist(),
                "camera_matrix": K.tolist(),
                "dist_coeffs": dist.tolist(),
                "unit": "cm",
            }
        ),
        encoding="utf-8",
    )
    loaded_corr = PlanarCalibration.load(corr_json)
    assert loaded_corr.has_lens_distortion is True
    lrx, lry = loaded_corr.project_points(upx, upy)
    assert np.allclose(lrx, probe_world[:, 0], atol=0.05)
    assert np.allclose(lry, probe_world[:, 1], atol=0.05)

    # 2. GenericZoneEngine NOR nose-orientation with fps=None & custom frame/center columns
    novel_z = ZoneShapeSpec.from_shape_dict(
        {
            "label": "Novel Object",
            "shape_type": "rectangle",
            "points": [[80.0, 80.0], [120.0, 120.0]],
            "flags": {"semantic_type": "zone"},
        }
    )
    fam_z = ZoneShapeSpec.from_shape_dict(
        {
            "label": "Familiar Object",
            "shape_type": "rectangle",
            "points": [[280.0, 80.0], [320.0, 120.0]],
            "flags": {"semantic_type": "zone"},
        }
    )
    df_custom = pd.DataFrame(
        [
            {
                "frame": f,
                "instance_name": "mouse_1",
                "x": 72.0,
                "y": 100.0,
            }
            for f in range(6)
        ]
        + [
            {
                "frame": f,
                "instance_name": "mouse_1_nose",
                "x": 84.0,
                "y": 100.0,
            }
            for f in range(6)
        ]
    )
    eng = GenericZoneEngine(
        [novel_z, fam_z], fps=None, assay_profile="novel_object_recognition"
    )
    res_map = eng.analyze_dataframe(df_custom)
    assert "mouse_1" in res_map
    assert res_map["mouse_1"].assay_indices["nor_oriented_discrimination_index"] == 1.0

    # 3. Synthetic checkerboard image detection via detect_checkerboard_or_charuco_corners
    cols_in, rows_in, sq_px = 5, 4, 32
    board_img = np.full(
        ((rows_in + 3) * sq_px, (cols_in + 3) * sq_px), 255, dtype=np.uint8
    )
    for r in range(rows_in + 1):
        for c in range(cols_in + 1):
            if (r + c) % 2 == 0:
                y0, x0 = (r + 1) * sq_px, (c + 1) * sq_px
                board_img[y0 : y0 + sq_px, x0 : x0 + sq_px] = 0
    det = detect_checkerboard_or_charuco_corners(
        board_img, board_size=(cols_in, rows_in), square_size_cm=2.0
    )
    assert det is not None
    obj_pts, img_pts = det
    assert obj_pts.shape == (cols_in * rows_in, 3)
    assert img_pts.shape == (cols_in * rows_in, 2)

    # 4. Chunked STFT spectral USV detection + stdlib WAV file USV detection
    sr = 250_000
    n_samples = int(sr * 0.4)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(77)
    sig = rng.normal(0.0, 0.01, size=n_samples)
    burst = (t >= 0.12) & (t <= 0.18)
    sig[burst] += 0.45 * np.sin(2.0 * np.pi * 62_000.0 * t[burst])
    sig = np.clip(sig, -0.99, 0.99)
    wav_path = tmp_path / "mouse_usv.wav"
    pcm16 = (sig * 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    calls_chunked = detect_usv_calls_spectral(sig, float(sr), chunk_frames=128)
    calls_wav = detect_usv_calls_from_wav(wav_path)
    assert len(calls_chunked) == 1
    assert len(calls_wav) == 1
    assert calls_wav[0].peak_freq_khz is not None
    assert abs(calls_wav[0].peak_freq_khz - 62.0) < 2.0

    # 5. Three.js 3D pose skeleton HTML escapes </script> injection in payload & title
    evil_payload = {
        "schema": "annolid_threejs_skeleton_3d/v1",
        "fps": 30.0,
        "keypoints": ["nose</script><script>alert(1)</script>"],
        "edges": [],
        "bounds": {"min": [0, 0, 0], "max": [1, 1, 1], "center": [0, 0, 0]},
        "frame_count": 0,
        "frames": [],
    }
    safe_html = ThreeJsViewerWidget.build_3d_pose_skeleton_html(
        evil_payload, title="Rig </title><script>bad()</script>"
    )
    assert "</script><script>alert(1)" not in safe_html
    assert "\\u003c/script\\u003e" in safe_html
    assert "<script>bad()" not in safe_html


def test_wave6_residual_risks_studio_exports_replay_and_vfr_race(
    tmp_path: Path, monkeypatch
):
    import time
    from qtpy import QtWidgets

    from annolid.core.media.timing import VideoTimingReport
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.widgets.analysis_studio_dialog import AnalysisStudioDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    # 1. End-to-end Analysis Studio movement (.npz) & PETH (.svg) exports
    trk = tmp_path / "studio_trk.csv"
    trk.write_text(
        "frame_number,instance_name,cx,cy,x1,y1,x2,y2\n"
        "0,mouse_1,10,20,5,15,15,25\n"
        "1,mouse_1,14,22,9,17,19,27\n"
        "2,mouse_1,18,24,13,19,23,29\n",
        encoding="utf-8",
    )
    ev_csv = tmp_path / "studio_events.csv"
    ev_csv.write_text(
        "Recording time,Subject,Behavior,Event\n"
        "1.0,mouse_1,grooming,start\n"
        "2.0,mouse_1,grooming,stop\n"
        "4.0,mouse_1,grooming,start\n"
        "5.0,mouse_1,grooming,stop\n",
        encoding="utf-8",
    )
    sig_csv = tmp_path / "photometry.csv"
    sig_lines = ["time,dff"]
    for i in range(60):
        ts = i * 0.1
        val = 2.0 if (1.0 <= ts <= 2.0 or 4.0 <= ts <= 5.0) else 0.1
        sig_lines.append(f"{ts:.2f},{val:.3f}")
    sig_csv.write_text("\n".join(sig_lines) + "\n", encoding="utf-8")

    studio_dlg = AnalysisStudioDialog()
    studio = studio_dlg.studio
    studio.source_edit.setText(str(trk))
    studio.events_csv_edit.setText(str(ev_csv))
    studio.fps_spin.setValue(10.0)

    mov_out = tmp_path / "studio_pose.npz"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_a, **_k: (str(mov_out), "NPZ")),
    )
    studio._export_movement_from_studio()
    assert mov_out.is_file()
    assert "Exported movement" in studio.status_label.text()

    peth_svg = tmp_path / "studio_peth.svg"
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *_a, **_k: (str(sig_csv), "CSV")),
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *_a, **_k: (str(peth_svg), "SVG")),
    )
    studio._export_peth_from_studio()
    assert peth_svg.is_file()
    assert "<svg" in peth_svg.read_text(encoding="utf-8")
    studio_dlg.close()

    # 2. ToolingDialogsMixin._replay_frame_range steps through [start, end] cleanly
    class _Host(QtWidgets.QMainWindow, ToolingDialogsMixin):
        def __init__(self):
            super().__init__()
            self.fps = 60.0
            self.jumped: list[int] = []

        def _jump_to_frame_from_log(self, frame_idx: int) -> None:
            self.jumped.append(int(frame_idx))

    host = _Host()
    host._replay_frame_range(5, 8)
    deadline = time.monotonic() + 2.0
    while (
        getattr(host, "_bout_replay_timer", None) is not None
        and time.monotonic() < deadline
    ):
        app.processEvents()
        time.sleep(0.01)
    assert host.jumped == [5, 6, 7, 8]

    # 3. Stale VFR async probe dropped when sequence counter advances before completion
    monkeypatch.delenv("ANNOLID_DISABLE_AUTO_TIMING_CHECK", raising=False)
    fake_vid = tmp_path / "clip.mp4"
    fake_vid.write_bytes(b"mp4")
    vfr_rep = VideoTimingReport(
        video_path=str(fake_vid),
        probe_backend="ffprobe",
        is_vfr=True,
        nominal_fps=30.0,
        average_fps=27.0,
        effective_fps=27.0,
        probed_frames=60,
        duration_s=2.2,
        cv_dt=0.12,
        dropped_frame_gaps=({"frame_before": 5, "frame_after": 7, "gap_s": 0.1},),
        warnings=("VFR",),
        recommendation="Convert to CFR.",
    )
    import annolid.core.media.timing as timing_mod

    def _slow_probe(_path, max_packets=300):
        time.sleep(0.05)
        return vfr_rep

    monkeypatch.setattr(timing_mod, "inspect_video_timing", _slow_probe)
    host.audit_opened_video_timing_async(fake_vid)
    # Simulate opening a newer video before slow probe returns -> stale probe must NOT show banner
    host._vfr_timing_probe_seq += 1
    time.sleep(0.12)
    app.processEvents()
    assert getattr(host, "_vfr_timing_banner", None) is None
    host.close()
