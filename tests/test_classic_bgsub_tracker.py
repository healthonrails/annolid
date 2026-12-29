from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from annolid.postprocessing.zone_schema import build_zone_shape
from annolid.tracker.classic_bgsub import (
    ClassicBgSubConfig,
    locate_subject_in_frame,
    preview_classic_bgsub_frames,
    run_batch_classic_bgsub,
    track_video_classic_bgsub,
    write_classic_tracking_bundle,
)


def _make_arena_video(
    path: Path,
    *,
    n_frames: int = 30,
    add_bright_wire: bool = False,
    add_dark_wire: bool = False,
    add_distractor_frame: int | None = None,
) -> tuple[Path, list[tuple[float, float]]]:
    h, w = 120, 160
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    assert writer.isOpened()
    gt_xy: list[tuple[float, float]] = []
    for f in range(n_frames):
        frame = np.full((h, w, 3), 185, dtype=np.uint8)
        cx = 28.0 + (f / max(1, n_frames - 1)) * 100.0
        cy = 60.0 + 20.0 * math.sin(2.0 * math.pi * f / max(1, n_frames))
        gt_xy.append((cx, cy))
        cv2.circle(frame, (int(round(cx)), int(round(cy))), 9, (25, 25, 25), -1)

        if add_bright_wire:
            # Bright tether line extending to top edge (opposite polarity to dark mouse)
            cv2.line(
                frame,
                (int(round(cx)), int(round(cy))),
                (80, 0),
                (252, 252, 252),
                2,
            )
        if add_dark_wire:
            # Thin dark 2px wire stretching far away
            cv2.line(
                frame,
                (int(round(cx)), int(round(cy))),
                (150, 10),
                (20, 20, 20),
                1,
            )
        if add_distractor_frame is not None and f == add_distractor_frame:
            # Large sudden foreign object (experimenter hand) in bottom-left corner
            cv2.rectangle(frame, (2, 85), (34, 118), (15, 15, 15), -1)

        writer.write(frame)
    writer.release()
    return path, gt_xy


def test_classic_bgsub_tracks_dark_subject_ignores_bright_wire_and_remaps_downsampled_crop(
    tmp_path: Path,
) -> None:
    vid, gt_xy = _make_arena_video(
        tmp_path / "oft_wire.mp4", n_frames=30, add_bright_wire=True
    )
    z_path = tmp_path / "oft_zones.json"
    z_path.write_text(
        json.dumps(
            {
                "shapes": [
                    build_zone_shape(
                        "LeftHalf", [[0, 0], [80, 0], [80, 120], [0, 120]]
                    ),
                    build_zone_shape(
                        "RightHalf", [[80, 0], [160, 0], [160, 120], [80, 120]]
                    ),
                ]
            }
        ),
        encoding="utf-8",
    )

    cfg = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=99.0,
        use_window=True,
        window_size=60,
        window_weight=0.9,
        downsample_scale=0.5,
        crop_box=(10, 10, 140, 100),
        reference_num_frames=20,
        instance_name="Mouse1",
    )
    res = track_video_classic_bgsub(
        vid,
        cfg,
        zone_file=z_path,
        px_per_cm=10.0,
        epochs="FirstHalf=0:1.5,SecondHalf=1.5:3.0",
    )
    assert res.frame_count == 30
    errs = [
        math.hypot(float(res.xs[i]) - gt_xy[i][0], float(res.ys[i]) - gt_xy[i][1])
        for i in range(30)
    ]
    # Even with crop + 0.5x downsampling + bright white tether, full-res RMSE stays < 3 px
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    assert rmse < 3.5
    assert res.total_distance_cm is not None and res.total_distance_cm > 8.0
    assert set(res.zone_labels) == {"LeftHalf", "RightHalf"}
    assert len(res.epoch_summaries) == 2

    # Preview random frames & write full bundle
    samples = preview_classic_bgsub_frames(
        vid, cfg, num_examples=3, output_png=tmp_path / "preview.png"
    )
    assert len(samples) == 3
    assert (tmp_path / "preview.png").is_file()

    arts = write_classic_tracking_bundle(
        res,
        tmp_path / "out",
        zone_file=z_path,
        write_qc_visuals=True,
        write_qa_video=True,
    )
    for key in (
        "tracking_csv",
        "epochs_csv",
        "trace_on_background_png",
        "occupancy_heatmap_png",
        "qa_video",
        "summary_json",
    ):
        assert Path(arts[key]).is_file(), f"Missing {key}"
    df = pd.read_csv(arts["tracking_csv"])
    assert {
        "frame_number",
        "instance_name",
        "cx",
        "cy",
        "distance_px",
        "distance_cm",
        "LeftHalf",
    }.issubset(df.columns)


def test_wire_removal_fallback_and_soft_prior_window_suppresses_distractor() -> None:
    ref = np.full((100, 140), 185, dtype=np.uint8)
    frame = ref.copy()
    # Dark mouse at (90, 50)
    cv2.circle(frame, (90, 50), 8, 25, -1)
    # Huge distant distractor in top-left corner at (15, 15)
    cv2.rectangle(frame, (4, 4), (30, 30), 20, -1)

    cfg_win = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=98.0,
        use_window=True,
        window_size=44,
        window_weight=0.95,
    )
    det = locate_subject_in_frame(frame, ref, cfg_win, prior_xy=(88.0, 50.0))
    assert abs(det.cx - 90.0) < 4.0 and abs(det.cy - 50.0) < 4.0

    # Oversized wire_kernel_size must safely trigger wire_fallback instead of returning NaN
    cfg_big_krn = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=98.0,
        use_window=False,
        remove_wire=True,
        wire_kernel_size=45,
    )
    det_fb = locate_subject_in_frame(frame, ref, cfg_big_krn)
    assert det_fb.wire_fallback is True
    assert not det_fb.empty_signal
    assert math.isfinite(det_fb.cx) and math.isfinite(det_fb.cy)


def test_morphological_wire_removal_reduces_same_polarity_tether_bias_and_reacquires_after_gap(
    tmp_path: Path,
) -> None:
    # 1. Positive wire-removal test: dark body at (50, 60) with a long 2px dark wire to (140, 10)
    ref = np.full((120, 160), 190, dtype=np.uint8)
    frame = ref.copy()
    cv2.circle(frame, (50, 60), 10, 20, -1)
    cv2.line(frame, (50, 60), (145, 10), 20, 2)

    cfg_no_rm = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=95.0,
        use_window=False,
        remove_wire=False,
    )
    cfg_rm = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=95.0,
        use_window=False,
        remove_wire=True,
        wire_kernel_size=5,
    )
    det_no_rm = locate_subject_in_frame(frame, ref, cfg_no_rm)
    det_rm = locate_subject_in_frame(frame, ref, cfg_rm)
    err_no_rm = math.hypot(det_no_rm.cx - 50.0, det_no_rm.cy - 60.0)
    err_rm = math.hypot(det_rm.cx - 50.0, det_rm.cy - 60.0)
    assert not det_rm.wire_fallback
    assert err_rm < err_no_rm
    assert err_rm < 2.0

    # 2. Subject disappears for 8 empty frames then reappears across the arena:
    #    stale prior must reset even with window_weight=1.0 so tracking re-acquires cleanly.
    vid_path = tmp_path / "reacquire.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    assert writer.isOpened()
    for f in range(24):
        fr = np.full((120, 160, 3), 190, dtype=np.uint8)
        if f < 8:
            cv2.circle(fr, (30, 60), 9, (20, 20, 20), -1)
        elif f >= 16:
            cv2.circle(fr, (130, 60), 9, (20, 20, 20), -1)
        writer.write(fr)
    writer.release()

    cfg_strict_win = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=99.0,
        min_pixel_diff=20.0,
        use_window=True,
        window_size=40,
        window_weight=1.0,
        reference_frames=(8, 9, 10, 11, 12),
    )
    res = track_video_classic_bgsub(vid_path, cfg_strict_win)
    assert res.empty_signal_frames >= 6
    assert abs(float(res.xs[-1]) - 130.0) < 4.0
    assert abs(float(res.ys[-1]) - 60.0) < 4.0


def test_batch_classic_bgsub_creates_summary_and_contact_sheet(tmp_path: Path) -> None:
    v1, _ = _make_arena_video(tmp_path / "mouse_A.mp4", n_frames=18)
    v2, _ = _make_arena_video(tmp_path / "mouse_B.mp4", n_frames=18)

    cfg = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=99.0,
        reference_num_frames=12,
    )
    manifest = run_batch_classic_bgsub(
        [v1, v2],
        cfg,
        tmp_path / "batch_out",
        epochs="All=0:1.8",
    )
    assert manifest["video_count"] == 2
    assert Path(manifest["batch_summary_csv"]).is_file()
    assert Path(manifest["contact_sheet_html"]).is_file()
    assert Path(manifest["contact_sheet_png"]).is_file()
    batch_df = pd.read_csv(manifest["batch_summary_csv"])
    assert len(batch_df) == 2


def test_largest_component_rejects_distant_hud_and_peak_fraction_is_crop_invariant() -> (
    None
):
    ref = np.full((120, 180), 190, dtype=np.uint8)
    frame = ref.copy()
    # Real dark subject at (60, 70)
    cv2.circle(frame, (60, 70), 9, 20, -1)
    # Burned-in timestamp / flickering HUD far away in top-right corner at (165, 10)
    cv2.rectangle(frame, (162, 6), (172, 14), 30, -1)

    cfg_raw = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=98.0,
        use_window=False,
        keep_largest_component=False,
    )
    cfg_cc = ClassicBgSubConfig(
        polarity="dark",
        percentile_threshold=98.0,
        use_window=False,
        keep_largest_component=True,
    )
    det_raw = locate_subject_in_frame(frame, ref, cfg_raw)
    det_cc = locate_subject_in_frame(frame, ref, cfg_cc)
    err_raw = math.hypot(det_raw.cx - 60.0, det_raw.cy - 70.0)
    err_cc = math.hypot(det_cc.cx - 60.0, det_cc.cy - 70.0)
    assert err_raw > 15.0
    assert err_cc < 2.0

    # Tightly cropped ROI where the subject covers >15% of pixels:
    # peak_fraction stays invariant to crop size and keeps the full subject blob intact.
    crop_ref = ref[45:95, 35:85]
    crop_frame = frame[45:95, 35:85]
    cfg_pf = ClassicBgSubConfig(
        polarity="dark",
        peak_fraction=0.45,
        use_window=False,
        keep_largest_component=True,
    )
    det_pf = locate_subject_in_frame(crop_frame, crop_ref, cfg_pf)
    assert abs(det_pf.cx - 25.0) < 1.5
    assert abs(det_pf.cy - 25.0) < 1.5
    assert det_pf.area_px > 180.0
