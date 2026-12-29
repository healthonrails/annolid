from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from annolid.core.media.timing import (
    check_video_decode_readability,
    inspect_video_timing,
)
from annolid.postprocessing.kinematics_stats import (
    analyze_kinematics,
    write_kinematics_report_bundle,
)
from annolid.postprocessing.spatial_qc_visuals import (
    BatchSpatialQCEntry,
    build_batch_spatial_qc_contact_sheet,
    compute_median_background,
    render_occupancy_heatmap,
    render_trajectory_on_background,
)
from annolid.postprocessing.zone_schema import build_zone_shape


def _make_moving_dot_video(path: Path, n_frames: int = 30) -> Path:
    h, w = 100, 140
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    for f in range(n_frames):
        frame = np.full((h, w, 3), 200, dtype=np.uint8)
        cx = int(20 + (f / max(1, n_frames - 1)) * 100)
        cy = int(25 + (f / max(1, n_frames - 1)) * 50)
        cv2.circle(frame, (cx, cy), 8, (20, 20, 20), -1)
        writer.write(frame)
    writer.release()
    return path


def test_median_background_removes_moving_subject_and_renders_qc_contact_sheet(
    tmp_path: Path,
) -> None:
    vid = _make_moving_dot_video(tmp_path / "arena.mp4", n_frames=30)
    bg = compute_median_background(vid, num_frames=20, grayscale=True)
    assert bg.shape == (100, 140)
    # Moving dark dot should be completely stripped out by pixel median
    assert float(np.median(bg)) > 185.0
    assert int(bg.min()) > 160

    bg_bgr = compute_median_background(vid, num_frames=20, grayscale=False)
    z_path = tmp_path / "arena_zones.json"
    z_path.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "Center", [[40, 25], [100, 25], [100, 75], [40, 75]]
                    ),
                    build_zone_shape(
                        "Glare",
                        [[0, 0], [15, 0], [15, 15], [0, 15]],
                        zone_kind="exclusion_mask",
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    trajs = {
        "Mouse1": [
            (0, 20.0, 25.0),
            (1, 60.0, 45.0),
            (2, float("nan"), float("nan")),
            (3, 9999.0, -50.0),  # out-of-bounds must never crash
            (4, 115.0, 70.0),
        ]
    }
    trace_png = tmp_path / "trace.png"
    heat_png = tmp_path / "heat.png"
    t_img = render_trajectory_on_background(
        bg_bgr, trajs, zone_file=z_path, title="Test Trace", output_path=trace_png
    )
    h_img = render_occupancy_heatmap(
        bg_bgr.shape[:2],
        trajs,
        background=bg_bgr,
        title="Test Heat",
        output_path=heat_png,
    )
    assert t_img.shape == (100, 140, 3)
    assert h_img.shape == (100, 140, 3)
    assert trace_png.is_file() and heat_png.is_file()

    sheet = build_batch_spatial_qc_contact_sheet(
        [
            BatchSpatialQCEntry(
                session_id="arena.mp4",
                trace_image_path=str(trace_png),
                heatmap_image_path=str(heat_png),
                status="PASS",
                metrics={"Distance (px)": "123.4"},
            )
        ],
        tmp_path / "qc_sheet.html",
        output_png=tmp_path / "qc_sheet.png",
    )
    html_text = Path(sheet["contact_sheet_html"]).read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "arena.mp4" in html_text
    assert Path(sheet["contact_sheet_png"]).is_file()


def test_decode_preflight_valid_and_corrupt_files(tmp_path: Path) -> None:
    vid = _make_moving_dot_video(tmp_path / "good.mp4", n_frames=20)
    preflight = check_video_decode_readability(vid, max_frames=20)
    assert preflight.ok
    assert preflight.frames_probed == 20
    assert preflight.failed_reads == 0
    assert preflight.random_seek_ok

    timing = inspect_video_timing(vid, probe_decode=True, decode_max_frames=20)
    assert timing.decode_preflight is not None
    assert timing.decode_preflight["ok"] is True

    bad_vid = tmp_path / "corrupt.mp4"
    bad_vid.write_bytes(b"not a real mp4 file")
    bad_pf = check_video_decode_readability(bad_vid)
    assert not bad_pf.ok
    assert len(bad_pf.warnings) >= 1


def test_kinematics_bundle_emits_epochs_and_background_heatmaps(tmp_path: Path) -> None:
    vid = _make_moving_dot_video(tmp_path / "session.mp4", n_frames=20)
    csv_path = tmp_path / "session_tracking.csv"
    rows = []
    for f in range(20):
        cx = 20.0 + f * 5.0
        cy = 25.0 + f * 2.0
        rows.append(
            {
                "frame_number": f,
                "instance_name": "Mouse1",
                "cx": cx,
                "cy": cy,
                "x1": cx - 5,
                "y1": cy - 5,
                "x2": cx + 5,
                "y2": cy + 5,
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report = analyze_kinematics(csv_path, fps=10.0, px_per_cm=5.0)
    arts = write_kinematics_report_bundle(
        report,
        tmp_path / "kin_out",
        epochs="FirstHalf=0:1,SecondHalf=1:2",
        video_path=vid,
    )
    assert Path(arts["epochs_csv"]).is_file()
    assert Path(arts["trace_on_background_plot"]).is_file()
    assert Path(arts["occupancy_heatmap_plot"]).is_file()
    ep_df = pd.read_csv(arts["epochs_csv"])
    assert list(ep_df["epoch"]) == ["FirstHalf", "SecondHalf"]
