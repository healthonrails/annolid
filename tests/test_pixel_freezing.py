from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from annolid.postprocessing.multi_arena import ArenaROISpec
from annolid.postprocessing.pixel_freezing import (
    PixelFreezingConfig,
    calibrate_motion_noise_floor,
    measure_multi_arena_pixel_freezing,
    measure_pixel_motion_and_freezing,
    render_noise_floor_histogram_svg,
    score_freezing_from_motion,
    write_pixel_freezing_bundle,
)
from annolid.postprocessing.zone_schema import build_zone_shape


def _write_bgr_video(path: Path, frames: list[np.ndarray], fps: float = 10.0) -> Path:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for fr in frames:
        writer.write(fr)
    writer.release()
    return path


def test_score_freezing_from_motion_backfill_and_gap_bridging() -> None:
    motion = [
        500,
        400,
        10,
        12,
        8,
        9,
        5,
        300,
        350,
        15,
        20,
        450,
        460,
        10,
        10,
        600,
        10,
        10,
    ]
    mask, bouts = score_freezing_from_motion(
        motion, freeze_threshold=50.0, min_duration_frames=4
    )
    # Only frames 2..6 (length 5) meet min_duration=4; all 5 frames must be marked True
    assert bouts == [(2, 6)]
    assert mask[2:7].all()
    assert not mask[0] and not mask[7] and not mask[9]

    # Bridging a 1-frame twitch at index 15 merges (13..14) and (16..17) into length 5,
    # while leaving the 2-frame active bursts (7..8 and 11..12) unbridged.
    mask_gap, bouts_gap = score_freezing_from_motion(
        motion, freeze_threshold=50.0, min_duration_frames=4, max_gap_frames=1
    )
    assert bouts_gap == [(2, 6), (13, 17)]
    assert mask_gap[15] and not mask_gap[7] and not mask_gap[11]


def test_calibrate_motion_noise_floor_and_histogram_svg(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    frames = []
    for _ in range(30):
        img = np.clip(120 + rng.normal(0.0, 2.0, size=(80, 100)), 0, 255).astype(
            np.uint8
        )
        frames.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    vid = _write_bgr_video(tmp_path / "empty_chamber.mp4", frames, fps=10.0)

    cal = calibrate_motion_noise_floor(
        vid, num_frames=25, sample_pixels=2000, gaussian_sigma=1.0, seed=7
    )
    assert cal.frames_sampled == 25
    assert cal.mean_diff >= 0.0
    assert cal.recommended_motion_cutoff == pytest.approx(
        max(0.5, 2.0 * cal.p99_99), rel=1e-4
    )
    svg = render_noise_floor_histogram_svg(cal, tmp_path / "hist.svg")
    assert "<svg" in svg
    assert (tmp_path / "hist.svg").is_file()


def test_pixel_freezing_detects_bouts_respects_exclusion_mask_and_writes_bundle(
    tmp_path: Path,
) -> None:
    # 60 frames @ 10 FPS (6.0 s):
    # - frames 0..19: animal moves horizontally (ACTIVE)
    # - frames 20..44: animal completely still (FREEZING, 25 frames = 2.5 s)
    # - frames 45..59: animal moves again (ACTIVE)
    # PLUS a bright blinking cue LED at top-right (x=100..118, y=4..22) flickering every frame!
    frames: list[np.ndarray] = []
    for f in range(60):
        img = np.full((90, 120, 3), 180, dtype=np.uint8)
        if f < 20:
            cx = 25 + (f % 10) * 6
        elif f < 45:
            cx = 55
        else:
            cx = 25 + ((f - 45) % 10) * 6
        cv2.circle(img, (cx, 55), 11, (20, 20, 20), -1)
        # Blinking cue LED in top-right corner
        led_val = 250 if (f % 2 == 0) else 10
        cv2.rectangle(img, (100, 4), (118, 22), (led_val, led_val, led_val), -1)
        frames.append(img)

    vid = _write_bgr_video(tmp_path / "fc_session.mp4", frames, fps=10.0)
    zone_json = tmp_path / "fc_zones.json"
    led_mask = build_zone_shape(
        "CueLED",
        [[96, 0], [120, 0], [120, 26], [96, 26]],
        zone_kind="exclusion_mask",
    )
    zone_json.write_text(json.dumps({"shapes": [led_mask]}), encoding="utf-8")

    cfg = PixelFreezingConfig(
        motion_cutoff=15.0,
        freeze_threshold=120.0,
        min_duration_s=1.0,
        gaussian_sigma=1.0,
        subject_name="MouseFC1",
    )

    # Without exclusion mask, blinking LED (~360 px) disrupts freezing detection
    res_unmasked = measure_pixel_motion_and_freezing(vid, cfg)
    assert res_unmasked.freezing_percent < 15.0

    # With exclusion mask over LED, the freezing bout in frames 20..44 is cleanly recovered
    res_masked = measure_pixel_motion_and_freezing(
        vid,
        cfg,
        zone_file=zone_json,
        epochs="Active1=0:2,FreezeEpoch=2:4.5,Active2=4.5:6",
    )
    assert res_masked.excluded_pixel_count > 0
    assert len(res_masked.bouts) == 1
    bout = res_masked.bouts[0]
    assert 19 <= bout.start_frame <= 22
    assert 43 <= bout.end_frame <= 45

    ep_by_name = {r["epoch"]: r for r in res_masked.epoch_summaries}
    assert ep_by_name["Active1"]["freezing_percent"] < 20.0
    assert ep_by_name["FreezeEpoch"]["freezing_percent"] > 80.0
    assert ep_by_name["Active2"]["freezing_percent"] < 20.0

    # Bundle + QA video export
    arts = write_pixel_freezing_bundle(
        res_masked,
        tmp_path / "fz_out",
        zone_file=zone_json,
        write_qa_video=True,
        qa_start_frame=15,
        qa_end_frame=35,
    )
    for key in (
        "frames_csv",
        "bouts_csv",
        "events_csv",
        "epochs_csv",
        "trace_svg",
        "qa_video",
        "summary_json",
    ):
        assert Path(arts[key]).is_file(), f"Missing artifact {key}"

    # Verify QA video is stacked double height
    cap = cv2.VideoCapture(arts["qa_video"])
    try:
        qa_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        qa_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    finally:
        cap.release()
    assert qa_h == 180 and qa_w == 120


def test_multi_arena_pixel_freezing_single_pass(tmp_path: Path) -> None:
    # Two chambers side-by-side: Left chamber freezes entire clip; Right chamber moves continuously.
    frames: list[np.ndarray] = []
    for f in range(35):
        img = np.full((80, 160, 3), 180, dtype=np.uint8)
        # Left animal stays still at (40, 40)
        cv2.circle(img, (40, 40), 10, (25, 25, 25), -1)
        # Right animal moves back and forth
        rx = 100 + (f % 8) * 6
        cv2.circle(img, (rx, 40), 10, (25, 25, 25), -1)
        frames.append(img)

    vid = _write_bgr_video(tmp_path / "two_chambers.mp4", frames, fps=10.0)
    arenas = [
        ArenaROISpec(name="Chamber_L", x1=0, y1=0, x2=80, y2=80, subject_id="M_Left"),
        ArenaROISpec(
            name="Chamber_R", x1=80, y1=0, x2=160, y2=80, subject_id="M_Right"
        ),
    ]
    cfg = PixelFreezingConfig(
        motion_cutoff=15.0,
        freeze_threshold=80.0,
        min_duration_s=1.0,
    )
    ma = measure_multi_arena_pixel_freezing(vid, arenas, cfg)
    assert ma.results_by_arena["Chamber_L"].freezing_percent > 90.0
    assert ma.results_by_arena["Chamber_R"].freezing_percent < 10.0


def test_pixel_freezing_single_frame_guard_vfr_timestamps_and_flow_exclusion_mask(
    tmp_path: Path,
) -> None:
    # 1. Single-frame video must not spuriously score freezing
    single_frame = [np.full((60, 80, 3), 150, dtype=np.uint8)]
    vid1 = _write_bgr_video(tmp_path / "one_frame.mp4", single_frame, fps=10.0)
    res1 = measure_pixel_motion_and_freezing(
        vid1,
        PixelFreezingConfig(
            motion_cutoff=10.0, freeze_threshold=100.0, min_duration_frames=1
        ),
    )
    assert res1.frame_count == 1
    assert res1.freezing_percent == 0.0
    assert len(res1.bouts) == 0
    assert any("1 frame" in w for w in res1.warnings)

    # 2. VFR hardware timestamps: frames 0..9 active at 0.1s/frame (1.0s total);
    #    frames 10..19 still at 0.5s/frame (5.0s total) => freezing_seconds ~ 5.0s (~83%), NOT 50%!
    from annolid.core.media.timing import FrameTimestamps

    frames: list[np.ndarray] = []
    for f in range(20):
        img = np.full((60, 80, 3), 180, dtype=np.uint8)
        cx = 20 + (f % 5) * 8 if f < 10 else 45
        cv2.circle(img, (cx, 30), 8, (20, 20, 20), -1)
        frames.append(img)
    vid_vfr = _write_bgr_video(tmp_path / "vfr.mp4", frames, fps=10.0)
    ts_s = np.concatenate([np.arange(10) * 0.1, 1.0 + np.arange(10) * 0.5])
    ts_obj = FrameTimestamps(
        frame_indices=np.arange(20, dtype=np.int64),
        timestamps_s=ts_s,
        source_format="test_vfr",
    )
    res_vfr = measure_pixel_motion_and_freezing(
        vid_vfr,
        PixelFreezingConfig(
            motion_cutoff=15.0, freeze_threshold=60.0, min_duration_frames=5
        ),
        timestamps=ts_obj,
        epochs="Active=0:1.0,Still=1.0:6.0",
    )
    # Frames 11..19 (9/20 = 45% of frames) span 4.5s out of 6.0s = 75% of real VFR time!
    assert res_vfr.freezing_seconds >= 4.4
    assert res_vfr.freezing_percent >= 74.0
    ep_map = {r["epoch"]: r for r in res_vfr.epoch_summaries}
    assert ep_map["Still"]["freezing_seconds"] >= 4.4

    # 3. Optical-flow FreezingAnalyzer honors exclusion_mask on a flickering region
    import pandas as pd
    import pycocotools.mask as mask_util
    from annolid.postprocessing.freezing_analyzer import FreezingAnalyzer

    flow_frames: list[np.ndarray] = []
    for f in range(8):
        img = np.full((64, 64, 3), 140, dtype=np.uint8)
        # Strong moving bar ONLY inside x=[40..60], y=[4..24]
        bx = 42 + (f % 4) * 3
        cv2.rectangle(img, (bx, 6), (bx + 8, 22), (25, 25, 25), -1)
        flow_frames.append(img)
    flow_vid = _write_bgr_video(tmp_path / "flow_excl.mp4", flow_frames, fps=10.0)

    full_mask = np.ones((64, 64), dtype=np.uint8)
    rle = mask_util.encode(np.asfortranarray(full_mask))
    rle["counts"] = rle["counts"].decode("utf-8")
    trk_csv = tmp_path / "flow_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "instance_name": "Mouse",
                "x1": 0,
                "y1": 0,
                "x2": 63,
                "y2": 63,
                "segmentation": json.dumps(rle),
            }
            for f in range(8)
        ]
    ).to_csv(trk_csv, index=False)

    excl = np.zeros((64, 64), dtype=bool)
    excl[0:32, 32:64] = True
    analyzer_masked = FreezingAnalyzer(
        flow_vid, trk_csv, exclusion_mask=excl, motion_threshold=0.5
    )
    df_masked = analyzer_masked.run(write_video=False)
    valid_motion = df_masked["motion_index"].dropna().to_numpy()
    assert len(valid_motion) > 0
    assert float(np.max(valid_motion)) < 0.05


def test_calibrate_motion_noise_floor_warns_on_contaminated_clip(
    tmp_path: Path,
) -> None:
    # Simulate an experimenter's hand / moving distractor inside a calibration clip
    frames: list[np.ndarray] = []
    for f in range(15):
        img = np.full((80, 100, 3), 180, dtype=np.uint8)
        cx = 20 + (f % 6) * 12
        cv2.circle(img, (cx, 40), 14, (20, 20, 20), -1)
        frames.append(img)
    vid = _write_bgr_video(tmp_path / "dirty_cal.mp4", frames, fps=10.0)
    cal = calibrate_motion_noise_floor(vid, num_frames=12, sample_pixels=3000)
    assert cal.p99_9 >= cal.p99
    assert any("elevated pixel motion" in w for w in cal.warnings)
