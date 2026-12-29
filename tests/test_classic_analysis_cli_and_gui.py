from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from annolid.engine.cli import main as cli_main


def _make_test_video(path: Path, n_frames: int = 30) -> Path:
    h, w = 80, 120
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    for f in range(n_frames):
        frame = np.full((h, w, 3), 185, dtype=np.uint8)
        if f < 10:
            cx = 20 + f * 5
        elif f < 24:
            cx = 70  # freezing interval
        else:
            cx = 70 - (f - 24) * 5
        cv2.circle(frame, (cx, 40), 9, (25, 25, 25), -1)
        writer.write(frame)
    writer.release()
    return path


def test_cli_calibrate_pixel_freezing_track_bgsub_and_check_timing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vid = _make_test_video(tmp_path / "trial1.mp4", n_frames=30)

    # 1. check-timing --probe-decode --json
    rc_t = cli_main(["check-timing", str(vid), "--probe-decode", "--json"])
    assert rc_t == 0
    timing_out = json.loads(capsys.readouterr().out)
    assert timing_out["decode_preflight"]["ok"] is True

    # 2. calibrate-freezing --json
    rc_c = cli_main(
        [
            "calibrate-freezing",
            str(vid),
            "--num-frames",
            "10",
            "--start-frame",
            "11",
            "--output-dir",
            str(tmp_path / "cal_out"),
            "--json",
        ]
    )
    assert rc_c == 0
    cal_out = json.loads(capsys.readouterr().out)
    assert cal_out["recommended_motion_cutoff"] >= 0.5
    assert Path(cal_out["artifacts"]["histogram_svg"]).is_file()

    # 3. pixel-freezing --epochs ... --json
    rc_f = cli_main(
        [
            "pixel-freezing",
            str(vid),
            "--motion-cutoff",
            "12",
            "--freeze-threshold",
            "120",
            "--min-duration",
            "0.8",
            "--epochs",
            "Move1=0:1,Freeze=1:2.4,Move2=2.4:3.0",
            "--output-dir",
            str(tmp_path / "fz_out"),
            "--json",
        ]
    )
    assert rc_f == 0
    fz_out = json.loads(capsys.readouterr().out)
    assert fz_out["freezing_bout_count"] >= 1
    assert len(fz_out["epoch_summaries"]) == 3
    assert Path(fz_out["artifacts"]["events_csv"]).is_file()

    # 4. track-bgsub --polarity dark --preview-examples 2 --epochs ... --json
    rc_b = cli_main(
        [
            "track-bgsub",
            str(vid),
            "--polarity",
            "dark",
            "--percentile",
            "99.0",
            "--px-per-cm",
            "10.0",
            "--preview-examples",
            "2",
            "--epochs",
            "All=0:3.0",
            "--output-dir",
            str(tmp_path / "bg_out"),
            "--json",
        ]
    )
    assert rc_b == 0
    bg_out = json.loads(capsys.readouterr().out)
    assert bg_out["frame_count"] == 30
    assert bg_out["total_distance_cm"] > 5.0
    assert Path(bg_out["artifacts"]["tracking_csv"]).is_file()
    assert Path(bg_out["artifacts"]["preview_grid_png"]).is_file()
    assert Path(bg_out["artifacts"]["trace_on_background_png"]).is_file()
    assert Path(bg_out["artifacts"]["occupancy_heatmap_png"]).is_file()


def test_gui_spatial_calibration_median_bg_and_classic_analysis_dialog(
    tmp_path: Path,
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    vid = _make_test_video(tmp_path / "gui_trial.mp4", n_frames=25)

    # 1. SpatialCalibrationDialog median background extraction
    from annolid.gui.widgets.spatial_calibration_dialog import SpatialCalibrationDialog

    cal_dlg = SpatialCalibrationDialog(source_path=vid)
    cal_dlg._load_median_background()
    assert "Loaded median background frame" in cal_dlg.result_label.text()
    cal_dlg.close()

    # 2. ClassicAnalysisDialog synchronous completion & frame-jump signal
    from annolid.gui.widgets.classic_analysis_dialog import ClassicAnalysisDialog

    dlg = ClassicAnalysisDialog(initial_video=vid)
    dlg.motion_cutoff_spin.setValue(12.0)
    dlg.freeze_thresh_spin.setValue(120.0)
    dlg.min_dur_spin.setValue(0.8)

    from annolid.services.classic_analysis import (
        run_noise_floor_calibration,
        run_pixel_freezing_service,
    )

    cal_res = run_noise_floor_calibration(vid, num_frames=10, start_frame=11)
    dlg._on_task_finished("calibrate", cal_res)
    assert "recommended cutoff" in dlg.fz_summary_label.text()

    # Restore known cutoff and run freezing result presentation + double-click jump
    dlg.motion_cutoff_spin.setValue(12.0)
    fz_res = run_pixel_freezing_service(
        vid, config=dlg._build_freezing_config(), output_dir=tmp_path / "gui_fz"
    )
    dlg._on_task_finished("freezing", fz_res)
    assert dlg.fz_bouts_table.rowCount() >= 1

    jumped: list[int] = []
    dlg.jumpToFrameRequested.connect(jumped.append)
    dlg.fz_bouts_table.cellDoubleClicked.emit(0, 0)
    assert len(jumped) == 1 and jumped[0] >= 0

    # Verify background QThread dispatch via annolid.gui.qt_threads finishes cleanly
    done_flag: list[bool] = []
    orig_finished = dlg._on_task_finished

    def _wrapped_finished(name: str, payload: object) -> None:
        orig_finished(name, payload)
        done_flag.append(True)

    import time

    dlg._on_task_finished = _wrapped_finished  # type: ignore[method-assign]
    dlg._run_noise_calibration()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        app.processEvents()
        if done_flag and dlg._thread is None:
            break
        time.sleep(0.02)
    assert done_flag
    dlg.close()
