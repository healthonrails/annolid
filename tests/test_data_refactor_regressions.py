"""Comprehensive regression tests for data, media, behavior, tracking, and CLI hardening."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def _write_test_video(
    path: Path,
    *,
    num_frames: int = 24,
    width: int = 96,
    height: int = 72,
    fps: float = 20.0,
    bright_frames: set[int] | None = None,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Could not create test video at {path}"
    bright = bright_frames or set()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            x = 12 + (i * 3) % (width - 24)
            cv2.circle(frame, (x, height // 2), 8, (220, 180, 60), -1)
            if i in bright:
                frame[4:20, 4:20] = (255, 255, 255)
            writer.write(frame)
    finally:
        writer.release()
    return path


# ---------------------------------------------------------------------------
# 1. Core Media & Audio Guards
# ---------------------------------------------------------------------------


def test_audio_buffer_and_play_selected_part_guard_non_finite_inputs() -> None:
    from annolid.core.media.audio import (
        AudioBuffer,
        AudioTrackMixSpec,
        mix_synchronized_audio_buffers,
    )
    from annolid.data.audios import AudioLoader

    samples = np.sin(np.linspace(0.0, 2.0 * math.pi, 1600, dtype=np.float32))
    buf = AudioBuffer(audio_data=samples, sample_rate=16000, fps=20.0)

    buf_zero_sr = AudioBuffer(audio_data=samples, sample_rate=0, fps=20.0)
    assert buf_zero_sr.duration_sec == 0.0
    assert buf_zero_sr.frame_to_sample_index(10) == 0
    assert buf_zero_sr.slice_seconds(0.0, 0.05).size == 0

    buf_nan_fps = AudioBuffer(audio_data=samples, sample_rate=16000, fps=float("nan"))
    assert buf_nan_fps.frame_to_sample_index(10) == 0
    assert buf_nan_fps.frame_for_sample_index(100) == 0
    assert buf_nan_fps.samples_for_frame(0).size == 0
    assert buf_nan_fps.seconds_for_frame(5) is None
    assert buf_nan_fps.frame_time_span(5) == (None, None)

    assert buf.time_to_frame_index(float("nan")) == 0
    assert buf.time_to_frame_index(float("inf")) == 0
    assert buf.slice_seconds(float("nan"), 0.05).size == 0
    assert buf.slice_seconds(0.02, float("nan")).size == 0
    assert buf.rms_dbfs_at_time(float("nan")) is None

    mixed, sr = mix_synchronized_audio_buffers(
        [
            AudioTrackMixSpec(buffer=buf, offset_s=float("nan"), gain=1.0),
            AudioTrackMixSpec(buffer=buf, offset_s=0.0, gain=float("inf")),
        ],
        primary_start_sec=0.0,
        duration_sec=0.05,
        target_sample_rate=16000,
    )
    assert sr == 16000
    assert np.all(np.isfinite(mixed))

    loader = object.__new__(AudioLoader)
    loader._source_path = "mem.wav"
    loader._buffer = buf
    assert loader.play_selected_part(float("nan"), 0.05) is False
    assert loader.play_selected_part(0.01, float("inf")) is False


# ---------------------------------------------------------------------------
# 2. Data Augmentation (Pandas-Free, Stem Collision, Unhashable Labels)
# ---------------------------------------------------------------------------


def test_label_stats_and_augmentation_edge_cases(tmp_path: Path) -> None:
    from annolid.data.augmentation import Augmentation, LabelStats

    # LabelStats ignores empty, non-string, and unhashable labels.
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / "a_000000000.json").write_text(
        json.dumps(
            {
                "version": "5.0.1",
                "shapes": [
                    {"label": "mouse_1"},
                    {"label": ""},
                    {"label": None},
                    {"label": ["bad_list"]},
                    {"label": {"bad": "dict"}},
                    {"label": "mouse_1"},
                ],
            }
        ),
        encoding="utf-8",
    )
    counts = LabelStats(stats_dir).count()
    assert dict(counts) == {"mouse_1": 2}

    # Augmentation handles colliding stems, pandas-free mode, and resets augment_list.
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img = np.full((32, 32, 3), 120, dtype=np.uint8)
    for idx, label_name in enumerate(("common", "common", "common", "rare")):
        fname = f"frame_{idx:09d}.png"
        cv2.imwrite(str(img_dir / fname), img)
        (img_dir / f"frame_{idx:09d}.json").write_text(
            json.dumps(
                {
                    "version": "5.0.1",
                    "flags": {},
                    "shapes": [
                        {
                            "label": label_name,
                            "points": [[4.0, 4.0], [16.0, 4.0], [16.0, 16.0]],
                            "shape_type": "polygon",
                        }
                    ],
                    "imagePath": fname,
                    "imageData": None,
                    "imageHeight": 32,
                    "imageWidth": 32,
                }
            ),
            encoding="utf-8",
        )

    aug = Augmentation(img_dir, seed=7)
    aug.df = None  # Force pandas-free median path.
    aug.augment()
    first_len = len(aug.augment_list)
    assert first_len >= 1
    aug.augment()
    assert len(aug.augment_list) == first_len


# ---------------------------------------------------------------------------
# 3. Body-Part Dataset Correctness
# ---------------------------------------------------------------------------


def test_body_part_dataset_supercategories_polygons_yolo_and_keypoints(
    tmp_path: Path,
) -> None:
    from annolid.data.body_part_dataset import (
        BodyPartPolygonRecord,
        format_yolo_seg_lines,
        keypoints_and_mask_to_semantic_parts,
        mask_to_clean_polygons,
        summarize_body_part_dataset,
        write_coco_seg_split,
    )

    coco_out = tmp_path / "coco.json"
    write_coco_seg_split(
        coco_out,
        images=[],
        annotations=[],
        class_names=["mouse", "head", "custom_arena", "tail"],
        supercategories={"custom_arena": "environment"},
    )
    coco_payload = json.loads(coco_out.read_text(encoding="utf-8"))
    by_name = {c["name"]: c["supercategory"] for c in coco_payload["categories"]}
    assert by_name["mouse"] == "animal"
    assert by_name["head"] == "body_part"
    assert by_name["tail"] == "body_part"
    assert by_name["custom_arena"] == "environment"

    mask = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(mask, (32, 32), 14, 1, -1)
    assert mask_to_clean_polygons(mask, max_contours=0) == []
    polys = mask_to_clean_polygons(mask, max_contours=2, approx_epsilon=5.0)
    assert len(polys) >= 1
    assert all(len(p[0]) >= 3 for p in polys)

    # format_yolo_seg_lines validates dimensions and skips NaN / negative class_id.
    with pytest.raises(ValueError):
        format_yolo_seg_lines([], image_width=0, image_height=64)
    lines = format_yolo_seg_lines(
        [
            BodyPartPolygonRecord(
                class_id=-1,
                class_name="bad",
                points_xy=[(1.0, 1.0), (10.0, 1.0), (10.0, 10.0)],
                bbox_xywh=(1.0, 1.0, 9.0, 9.0),
                area=40.5,
                track_id=1,
            ),
            BodyPartPolygonRecord(
                class_id=0,
                class_name="nan_pts",
                points_xy=[(float("nan"), 1.0), (10.0, 1.0), (10.0, 10.0)],
                bbox_xywh=(1.0, 1.0, 9.0, 9.0),
                area=40.5,
                track_id=1,
            ),
            BodyPartPolygonRecord(
                class_id=1,
                class_name="head",
                points_xy=[(4.0, 4.0), (20.0, 4.0), (20.0, 20.0)],
                bbox_xywh=(4.0, 4.0, 16.0, 16.0),
                area=128.0,
                track_id=1,
            ),
        ],
        image_width=64,
        image_height=64,
    )
    assert len(lines) == 1
    assert lines[0].startswith("1 ")

    # Invisible COCO (x, y, 0) nose keypoint must be ignored rather than pulling head to (0, 0).
    part_map_invisible = keypoints_and_mask_to_semantic_parts(
        mask,
        keypoints_xy={
            "nose": (0.0, 0.0, 0),
            "neck": (32.0, 26.0, 2),
            "tail_base": (32.0, 44.0, 2),
        },
    )
    assert int(part_map_invisible[0, 0]) == 0
    # Visible keypoints produce semantic body-part regions cleanly.
    part_map_visible = keypoints_and_mask_to_semantic_parts(
        mask,
        keypoints_xy={
            "nose": (32.0, 18.0, 2),
            "neck": (32.0, 26.0, 2),
            "tail_base": (32.0, 44.0, 2),
        },
    )
    assert part_map_visible.shape == mask.shape
    assert np.any(part_map_visible > 0)

    # summarize_body_part_dataset handles data.yaml names and odd-token YOLO lines safely.
    ds_root = tmp_path / "bp_ds"
    (ds_root / "labels" / "train").mkdir(parents=True)
    (ds_root / "data.yaml").write_text(
        "names:\n  0: head\n  1: torso\n",
        encoding="utf-8",
    )
    (ds_root / "labels" / "train" / "f0.txt").write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.5 0.5 0.6\n",
        encoding="utf-8",
    )
    summary = summarize_body_part_dataset(ds_root)
    assert summary.polygons_by_class["head"] == 1
    assert "torso" not in summary.polygons_by_class


# ---------------------------------------------------------------------------
# 4. Video Media & Frame Extraction Hardening
# ---------------------------------------------------------------------------


def test_video_media_and_extraction_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.media.video as media_video
    import annolid.data.videos as data_videos

    vid = _write_test_video(tmp_path / "demo.mp4", num_frames=16, fps=20.0)

    # get_video_fps falls back to OpenCV when ffprobe returns "0/1".
    monkeypatch.setattr(
        media_video.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout="0/1\n", stderr=""),
    )
    fps = media_video.get_video_fps(str(vid))
    assert fps is not None and fps > 0.0

    # resolve_segment_frame_bounds handles end_frame=-1 and non-finite seconds.
    lo, hi = media_video.resolve_segment_frame_bounds(
        total_frames=20, fps=20.0, start_frame=2, end_frame=-1
    )
    assert (lo, hi) == (2, 19)
    with pytest.raises(ValueError):
        media_video.resolve_segment_frame_bounds(
            total_frames=20, fps=20.0, start_sec=float("nan")
        )

    # CV2Video.load_frame normalizes 2D grayscale and 4-channel BGRA frames.
    cv_vid = media_video.CV2Video(str(vid))
    try:
        monkeypatch.setattr(
            media_video,
            "read_capture_frame_bgr",
            lambda *_a, **_kw: (
                True,
                np.full((16, 20), 128, dtype=np.uint8),
                1,
                False,
            ),
        )
        rgb_gray = cv_vid.load_frame(0)
        assert rgb_gray is not None and rgb_gray.shape == (16, 20, 3)

        monkeypatch.setattr(
            media_video,
            "read_capture_frame_bgr",
            lambda *_a, **_kw: (
                True,
                np.full((16, 20, 4), 200, dtype=np.uint8),
                2,
                False,
            ),
        )
        rgb_bgra = cv_vid.load_frame(1)
        assert rgb_bgra is not None and rgb_bgra.shape == (16, 20, 3)
    finally:
        cv_vid.release()

    # ffmpeg_extract_subclip guards samefile, non-finite times, and "unset" binary.
    with pytest.raises(ValueError):
        data_videos.ffmpeg_extract_subclip(str(vid), 0.0, 0.5, targetname=str(vid))
    with pytest.raises(ValueError):
        data_videos.ffmpeg_extract_subclip(
            str(vid), float("nan"), 0.5, targetname=str(tmp_path / "out.mp4")
        )
    with pytest.raises(ValueError):
        data_videos.ffmpeg_extract_subclip(
            str(vid), 0.5, 0.2, targetname=str(tmp_path / "out.mp4")
        )
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", "unset")
    assert data_videos.get_ffmpeg_path() != "unset"

    # extract_frames_from_video honors empty frame_indices=[], num_frames=0, and rejects bad format.
    out_dir = tmp_path / "frames_out"
    assert (
        data_videos.extract_frames_from_video(str(vid), str(out_dir), frame_indices=[])
        == []
    )
    assert (
        data_videos.extract_frames_from_video(str(vid), str(out_dir), num_frames=0)
        == []
    )
    with pytest.raises(ValueError):
        data_videos.extract_frames_from_video(
            str(vid), str(out_dir), frame_indices=[0], image_format="../evil"
        )
    saved = data_videos.extract_frames_from_video(
        str(vid), str(out_dir), frame_indices=[0, 2], image_format="png"
    )
    assert len(saved) == 2
    assert all(Path(p).is_file() for p in saved)


def test_tiff_stack_video_nan_contrast_and_defensive_first_frame(
    tmp_path: Path,
) -> None:
    from PIL import Image
    from annolid.data.videos import TiffStackVideo

    page0 = np.full((32, 32), 0.5, dtype=np.float32)
    page0[0, 0] = np.nan
    page0[1, 1] = 1.0
    page0[2, 2] = 0.0
    page1 = np.full((32, 32), 0.75, dtype=np.float32)
    tiff_path = tmp_path / "nan_stack.tif"
    Image.fromarray(page0, mode="F").save(
        str(tiff_path),
        save_all=True,
        append_images=[Image.fromarray(page1, mode="F")],
    )

    tv = TiffStackVideo(str(tiff_path))
    try:
        f0 = tv.get_first_frame()
        assert f0 is not None
        assert f0.dtype == np.uint8
        assert int(f0[1, 1, 0]) == 255
        assert int(f0[2, 2, 0]) == 0
        f0[:] = 0
        # Mutating returned first frame must not corrupt internal cached frame.
        f0_again = tv.get_first_frame()
        assert f0_again is not None and int(f0_again.max()) == 255
    finally:
        tv.release()


# ---------------------------------------------------------------------------
# 5. Frame Sampling & Pose Outliers
# ---------------------------------------------------------------------------


def test_frame_sampling_edge_cases_and_duplicate_instances(tmp_path: Path) -> None:
    from annolid.annotation.keypoint_visibility import KeypointVisibility
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.data.frame_sampling import (
        _write_selected_frames,
        discover_labeled_frame_indices,
        extract_pose_outlier_frames,
        score_pose_outlier_frames,
        select_keyframe_indices,
    )

    vid = _write_test_video(tmp_path / "sample.mp4", num_frames=16)

    # max_frames=0 returns [].
    assert select_keyframe_indices(vid, max_frames=0) == []

    # discover_labeled_frame_indices ignores directories ending in .json.
    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    (ann_dir / "sample_000000001.json").mkdir()
    assert discover_labeled_frame_indices(ann_dir) == set()

    # _write_selected_frames rejects bad image_format and respects is_stopped.
    with pytest.raises(ValueError):
        _write_selected_frames(vid, tmp_path / "w_out", [0], image_format="../../png")
    stopped_idx, stopped_paths = _write_selected_frames(
        vid, tmp_path / "w_cancel", [0, 1, 2], is_stopped=lambda: True
    )
    assert stopped_idx == [] and stopped_paths == []

    # Duplicate identical instance names on the same frame should NOT cause false jumps.
    frames = []
    for fidx in range(6):
        frames.append(
            PoseFrame(
                frame_index=fidx,
                instances=[
                    PoseInstance(
                        instance_name="mouse",
                        keypoints={
                            "nose": PosePoint(
                                10.0 + fidx,
                                10.0,
                                score=0.95,
                                visibility=int(KeypointVisibility.VISIBLE),
                            )
                        },
                    ),
                    PoseInstance(
                        instance_name="mouse",
                        keypoints={
                            "nose": PosePoint(
                                80.0 + fidx,
                                60.0,
                                score=0.95,
                                visibility=int(KeypointVisibility.VISIBLE),
                            )
                        },
                    ),
                ],
            )
        )
    ds = PoseDataset(frames=frames, keypoints=["nose"], edges=[])
    scored = score_pose_outlier_frames(ds, jump_threshold_px=15.0)
    assert all(item.jump_count == 0 for item in scored)

    # extract_pose_outlier_frames uses safe <stem>_outliers default & honors overwrite=False.
    frames[2].instances[0].keypoints["nose"] = PosePoint(
        12.0, 10.0, score=0.1, visibility=int(KeypointVisibility.VISIBLE)
    )
    ds_low = PoseDataset(frames=frames, keypoints=["nose"], edges=[])
    res1 = extract_pose_outlier_frames(
        ds_low, vid, output_dir=None, num_frames=1, extract_images=True
    )
    assert Path(res1.output_dir).name == "sample_outliers"
    assert res1.frames_extracted == 1
    out_json = Path(res1.saved_images[0]).with_suffix(".json")
    assert out_json.is_file()
    out_json.write_text('{"custom": "preserved"}', encoding="utf-8")
    extract_pose_outlier_frames(
        ds_low,
        vid,
        output_dir=res1.output_dir,
        num_frames=1,
        extract_images=True,
        overwrite=False,
    )
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"custom": "preserved"}


# ---------------------------------------------------------------------------
# 6. Behavior Data Loading (Lazy Imports, Splits, Gaps, Strict Errors)
# ---------------------------------------------------------------------------


def test_behavior_data_loading_lazy_import_without_torch() -> None:
    probe = textwrap.dedent(
        """
        import importlib.abc, sys

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in {"torch", "torchvision"}:
                    raise ModuleNotFoundError(f"Blocked {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        import annolid.behavior.data_loading.video_splitter
        import annolid.behavior.data_loading.multimodal_data
        print("LAZY_BEHAVIOR_DATA_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LAZY_BEHAVIOR_DATA_OK" in proc.stdout


def test_video_splitter_find_gaps_unclosed_bout_and_multimodal_errors(
    tmp_path: Path,
) -> None:
    from annolid.behavior.data_loading.multimodal_data import load_jsonl
    from annolid.behavior.data_loading.video_splitter import (
        find_gaps,
        parse_behavior_events,
    )

    # Unclosed state start bout does not mutate stop_events and yields no bogus gap after it.
    starts = [
        {"behavior": "groom", "time": 2.0, "subject": "m1"},
        {"behavior": "rear", "time": 7.0, "subject": "m1"},
    ]
    stops = [{"behavior": "groom", "time": 5.0, "subject": "m1"}]
    stops_before = [dict(s) for s in stops]
    gaps = find_gaps(starts, stops, video_duration=10.0, gap_duration=1.0)
    assert stops == stops_before
    # Expected gaps: [0, 2] and [5, 7], NOT [7, 10] because "rear" at 7.0 runs to end!
    assert gaps == [(0.0, 2.0), (5.0, 7.0)]

    # UTF-8-SIG BOM + mixed-case tokens parse cleanly.
    csv_path = tmp_path / "events.csv"
    csv_path.write_text(
        "\ufeffRecording time,Event,Behavior,Subject\n"
        "1.0,State Start,grooming,mouse_1\n"
        "3.5,STATE STOP,grooming,mouse_1\n",
        encoding="utf-8",
    )
    s_ev, e_ev = parse_behavior_events(str(csv_path))
    assert len(s_ev) == 1 and len(e_ev) == 1
    assert s_ev[0]["behavior"] == "grooming" and s_ev[0]["time"] == pytest.approx(1.0)

    # multimodal_data.load_jsonl surfaces FileNotFoundError / ValueError on malformed JSON.
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "missing.jsonl")
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_jsonl(bad_jsonl)


def test_behavior_dataset_val_ratio_zero_and_temporal_split(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from annolid.behavior.data_loading.datasets import BehaviorDataset

    vid_dir = tmp_path / "vids"
    groom_dir = vid_dir / "groom"
    groom_dir.mkdir(parents=True)
    _write_test_video(groom_dir / "trialA_groom_0_1.mp4", num_frames=10, fps=10.0)
    _write_test_video(groom_dir / "trialA_groom_2_3.mp4", num_frames=10, fps=10.0)
    _write_test_video(groom_dir / "trialA_groom_4_5.mp4", num_frames=10, fps=10.0)
    _write_test_video(groom_dir / "trialA_groom_6_7.mp4", num_frames=10, fps=10.0)

    # split="val" with val_ratio=0.0 must not leak training samples into val.
    with pytest.raises(ValueError, match="No samples after split"):
        BehaviorDataset(
            video_folder=str(vid_dir),
            split="val",
            val_ratio=0.0,
            num_frames=4,
        )

    ds_train = BehaviorDataset(
        video_folder=str(vid_dir),
        split="train",
        val_ratio=0.25,
        num_frames=4,
    )
    ds_val = BehaviorDataset(
        video_folder=str(vid_dir),
        split="val",
        val_ratio=0.25,
        num_frames=4,
    )
    assert ds_train.create_split_indices("val", 0.0, 42) == []
    assert len(ds_train) + len(ds_val) == 4
    assert len(ds_train) > 0 and len(ds_val) > 0

    with pytest.raises(ValueError):
        BehaviorDataset(video_folder=str(vid_dir), val_ratio=1.0)


# ---------------------------------------------------------------------------
# 7. External Data Security, Sync & Vectorized PETH
# ---------------------------------------------------------------------------


def test_external_data_security_sync_and_peth_hardening(tmp_path: Path) -> None:
    from annolid.behavior.external_data import (
        ExternalDataError,
        ExternalDataStreamSpec,
        LoadedExternalStream,
        UnsafeConverterError,
        compile_safe_boris_converter,
        compute_peri_event_histogram,
        estimate_audio_pulse_sync_offset,
        estimate_sync_offset_and_drift,
        extract_sync_led_pulses_from_video,
        inspect_external_data_columns,
        load_external_data_stream,
    )
    from annolid.behavior.time_budget import BehaviorInterval

    # AST converter DoS bombs must be rejected with UnsafeConverterError.
    for bomb in (
        "OUTPUT = [0] * (10 ** 9)",
        "OUTPUT = 'a' * (10 ** 9)",
        "OUTPUT = 2 ** (2 ** 30)",
        "OUTPUT = ('aaaaaaaa' * 100).replace('a', 'b' * 1000)",
    ):
        fn = compile_safe_boris_converter(bomb)
        with pytest.raises(UnsafeConverterError):
            fn("1")

    # Header detection with leading text column + allowed_read_roots enforcement.
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_csv = tmp_path / "outside.csv"
    outside_csv.write_text("label,time,val\na,0.0,1.0\nb,1.0,2.0\n", encoding="utf-8")
    with pytest.raises(ExternalDataError, match="outside allowed read roots"):
        load_external_data_stream(
            ExternalDataStreamSpec(file_path=str(outside_csv), columns="2,3"),
            allowed_read_roots=[allowed_dir],
        )

    csv_in = allowed_dir / "sensor.csv"
    csv_in.write_text(
        "trial_tag,timestamp_s,dff\nrun1,0.0,1.5\nrun1,0.5,2.5\nrun1,1.0,3.5\n",
        encoding="utf-8",
    )
    cols = inspect_external_data_columns(csv_in)
    assert cols == ["1: trial_tag", "2: timestamp_s", "3: dff"]
    stream = load_external_data_stream(
        ExternalDataStreamSpec(file_path=str(csv_in), columns="2,3"),
        allowed_read_roots=[allowed_dir],
    )
    assert len(stream.times_raw) == 3
    assert stream.values[1] == pytest.approx(2.5)

    # Stereo 2D audio sync offset collapses to mono cleanly (no 2x lag error) & silent -> 0.0.
    sr = 1000.0
    t = np.arange(int(sr), dtype=np.float64) / sr
    pulse_a = np.exp(-0.5 * ((t - 0.30) / 0.01) ** 2)
    pulse_b = np.exp(-0.5 * ((t - 0.42) / 0.01) ** 2)
    stereo_a = np.column_stack([pulse_a, pulse_a])
    stereo_b = np.column_stack([pulse_b, pulse_b])
    sync_res = estimate_audio_pulse_sync_offset(stereo_a, sr, stereo_b, sr)
    assert abs(float(sync_res["offset_s"])) == pytest.approx(0.12, abs=0.02)
    silent_res = estimate_audio_pulse_sync_offset(
        np.zeros(int(sr), dtype=np.float64), sr, pulse_b, sr
    )
    assert float(silent_res["offset_s"]) == 0.0

    # Sparse LED pulse (<2% of frames) & out-of-bounds ROI error.
    led_vid = _write_test_video(
        tmp_path / "led.mp4", num_frames=100, fps=20.0, bright_frames={50}
    )
    led_report = extract_sync_led_pulses_from_video(
        led_vid, roi_xywh=(4, 4, 16, 16), fps_override=20.0
    )
    assert len(led_report.pulse_times_s) == 1
    assert led_report.pulse_times_s[0] == pytest.approx(50 / 20.0, abs=0.05)
    with pytest.raises(ExternalDataError, match="outside frame bounds"):
        extract_sync_led_pulses_from_video(led_vid, roi_xywh=(500, 500, 10, 10))

    # Mean-centered OLS handles Unix-epoch timestamps without catastrophic cancellation.
    t_vid = np.asarray([10.0, 20.0, 30.0, 40.0])
    t_ext = 1_700_000_000.0 + 1.0002 * t_vid
    fit = estimate_sync_offset_and_drift(t_vid, t_ext)
    assert fit.drift_scale == pytest.approx(1.0002, abs=1e-7)
    assert fit.offset_s == pytest.approx(1_700_000_000.0, abs=1e-4)

    # PETH to_dict exposes FDR fields cleanly.
    ts = np.linspace(0.0, 20.0, 201)
    vals = np.sin(ts)
    loaded = LoadedExternalStream(
        spec=ExternalDataStreamSpec(file_path=str(csv_in), title="dff"),
        resolved_path=csv_in,
        times_raw=ts,
        values=vals,
    )
    intervals = [
        BehaviorInterval(subject="m1", behavior="groom", start=s, end=s + 0.5)
        for s in (4.0, 8.0, 12.0, 16.0)
    ]
    peth = compute_peri_event_histogram(
        loaded,
        intervals,
        pre_s=1.0,
        post_s=1.0,
        bin_s=0.25,
        n_permutations=25,
        seed=7,
    )
    d = peth.to_dict()
    assert "perm_p_values" in d
    assert "perm_q_values_bh" in d
    assert "significant_bins_fdr" in d
    assert len(d["perm_p_values"]) == len(peth.bin_centers_s)


# ---------------------------------------------------------------------------
# 8. GUI Tracking Data Controller
# ---------------------------------------------------------------------------


def test_tracking_data_controller_hardening(tmp_path: Path, monkeypatch) -> None:
    from annolid.gui.controllers.tracking_data import (
        TrackingDataController,
        _TrackingSidecarWorker,
    )
    from annolid.gui.csv_table import SimpleCsvTable

    # 1. NaN/Inf timestamps and empty Behavior/Event rows are skipped.
    beh_table = SimpleCsvTable(
        columns=["Recording time", "Trial time", "Event", "Behavior", "Subject"],
        rows=[
            {
                "Recording time": 1.0,
                "Trial time": float("inf"),
                "Event": "STATE start",
                "Behavior": "groom",
                "Subject": "m1",
            },
            {
                "Recording time": float("nan"),
                "Trial time": 0.1,
                "Event": "STATE start",
                "Behavior": "groom",
                "Subject": "m1",
            },
            {
                "Recording time": float("inf"),
                "Trial time": 0.2,
                "Event": "STATE stop",
                "Behavior": "groom",
                "Subject": "m1",
            },
            {
                "Recording time": 2.0,
                "Trial time": 0.3,
                "Event": "   ",
                "Behavior": "groom",
                "Subject": "m1",
            },
            {
                "Recording time": 3.0,
                "Trial time": 0.4,
                "Event": "STATE stop",
                "Behavior": None,
                "Subject": "m1",
            },
        ],
    )
    extracted = TrackingDataController._extract_behavior_rows_from_dataframe(beh_table)
    assert extracted == [(None, 1.0, "m1", "groom", "STATE start")]

    # 2. Prefix boundary isolation (trial1 vs trial10) + DLC match + canonical ordering.
    (tmp_path / "trial1_aaa_notes.csv").write_text("col\n1\n", encoding="utf-8")
    (tmp_path / "trial1_behavior.csv").write_text(
        "Recording time,Event,Behavior\n0.5,start,rear\n", encoding="utf-8"
    )
    (tmp_path / "trial1DLC_resnet50.csv").write_text("scorer\n", encoding="utf-8")
    (tmp_path / "trial10_behavior.csv").write_text(
        "Recording time,Event,Behavior\n0.5,start,wrong\n", encoding="utf-8"
    )

    dummy_win = SimpleNamespace(
        behavior_controller=SimpleNamespace(
            clear=lambda: None,
            load_events_from_store=lambda **_kw: None,
            attach_slider=lambda _s: None,
            events_count=0,
            behavior_names=[],
            iter_events=lambda: [],
        ),
        behavior_log_widget=SimpleNamespace(
            clear=lambda: None, set_events=lambda *_a, **_kw: None
        ),
        pinned_flags={},
        _df=None,
        _labels_df=None,
        video_results_folder=None,
        seekbar=None,
        fps=30.0,
        loadFlags=lambda _f: None,
        _load_behavior=lambda *_a, **_kw: None,
    )
    ctrl = TrackingDataController(dummy_win)
    discovered = ctrl._discover_behavior_files(
        search_root=tmp_path, video_name="trial1"
    )
    names = [p.name for p in discovered]
    assert "trial10_behavior.csv" not in names
    assert "trial1DLC_resnet50.csv" in names
    assert names[0] == "trial1_behavior.csv"

    # 3. _build_sidecar_payload does not stop at an unrelated small CSV before canonical behavior CSV.
    payload = TrackingDataController._build_sidecar_payload(
        behavior_candidates=[
            tmp_path / "trial1_aaa_notes.csv",
            tmp_path / "trial1_behavior.csv",
        ],
        labels_file_path=None,
    )
    assert payload["loaded_behavior"] is True
    assert payload["fallback_behavior_path"] is None
    assert len(payload["behavior_rows"]) == 1

    # 4. Fractional/Inf frame_number rows do not crash or silently drop rows.
    frac_df = SimpleCsvTable(
        columns=["frame_number", "instance_name"],
        rows=[
            {"frame_number": 0.0, "instance_name": "a"},
            {"frame_number": 0.5, "instance_name": "b"},
            {"frame_number": 1.0, "instance_name": "c"},
        ],
    )
    ctrl._apply_tracking_dataframe(frac_df)
    assert len(ctrl.tracking_rows_for_frame(0)) == 2
    assert len(ctrl.tracking_rows_for_frame(1)) == 1
    assert ctrl.tracking_rows_for_frame(float("inf")) == []  # type: ignore[arg-type]

    # 5. Missing frame_number column does not re-read CSV repeatedly.
    bad_csv = tmp_path / "bad_tracking.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    read_calls = {"n": 0}
    orig_read = TrackingDataController._ensure_tracking_loaded_for_lookup
    _ = orig_read

    import annolid.gui.controllers.tracking_data as td_mod

    orig_pd_read = td_mod.pd.read_csv

    def _counting_read(path, *args, **kwargs):
        read_calls["n"] += 1
        return orig_pd_read(path, *args, **kwargs)

    monkeypatch.setattr(td_mod.pd, "read_csv", _counting_read)
    ctrl.load_tracking_results(tmp_path, str(tmp_path / "bad.mp4"))
    assert ctrl.tracking_rows_for_frame(0) == []
    assert ctrl.tracking_rows_for_frame(1) == []
    assert ctrl.tracking_rows_for_frame(2) == []
    assert read_calls["n"] == 1

    # 6. Pre-cancelled _TrackingSidecarWorker still emits `done`.
    done_hits: list[bool] = []
    worker = _TrackingSidecarWorker(
        request_token="t1", behavior_candidates=[], labels_file_path=None
    )
    worker.done.connect(lambda: done_hits.append(True))
    worker.cancel()
    worker.run()
    assert done_hits == [True]


# ---------------------------------------------------------------------------
# 9. Frame Selection Service Hardening
# ---------------------------------------------------------------------------


def test_frame_selection_stale_cache_negative_end_and_round2_structural(
    tmp_path: Path,
) -> None:
    from annolid.infrastructure import AnnotationStore
    from annolid.services.embedding_search import (
        VideoFrameEmbeddingIndex,
        default_video_index_cache_path,
    )
    from annolid.services.frame_selection import (
        FrameSelectionConfig,
        _resolve_video_bounds,
        find_cached_video_embedding_indices,
        materialize_selected_frames,
        select_frames_for_labeling,
    )

    vid = _write_test_video(tmp_path / "clip.mp4", num_frames=24, fps=20.0)
    cache_dir = tmp_path / "cache"
    stat = vid.stat()
    cpath = default_video_index_cache_path(
        video_path=vid,
        backend_key=("dinov3", "mock"),
        stride=1,
        max_frames=None,
        clip_frames=1,
        cache_dir=cache_dir,
    )
    VideoFrameEmbeddingIndex(
        frame_indices=np.arange(24, dtype=np.int64),
        embeddings=np.ones((24, 8), dtype=np.float32),
        metadata={
            "video_path": str(vid.resolve()),
            "video_size": int(stat.st_size) + 999,  # stale size!
            "video_mtime_ns": int(stat.st_mtime_ns),
            "backend_key": ["dinov3", "mock"],
            "completed": True,
        },
    ).save_npz(cpath)
    assert find_cached_video_embedding_indices(vid, cache_dir=cache_dir) == []

    # _resolve_video_bounds normalizes end_frame=-1 to last frame.
    total, _fps, lo, hi = _resolve_video_bounds(
        vid, start_seconds=None, end_seconds=None, start_frame=2, end_frame=-1
    )
    assert total == 24 and (lo, hi) == (2, 23)

    # Round-2 flow and keyframes with exclude_labeled=True still return k unlabeled frames.
    ann_dir = tmp_path / "clip"
    ann_dir.mkdir()
    r1_flow = select_frames_for_labeling(
        vid,
        config=FrameSelectionConfig(
            task="pose",
            algo="flow",
            num_frames=3,
            extract_images=False,
            annotation_dir=str(ann_dir),
            min_frame_gap=2,
            persist_queue_manifest=False,
        ),
    )
    assert len(r1_flow.selected_indices) == 3
    for fidx in r1_flow.selected_indices:
        (ann_dir / f"clip_{fidx:09d}.json").write_text(
            json.dumps(
                {
                    "version": "5.0.1",
                    "shapes": [
                        {"label": "nose", "points": [[10, 10]], "shape_type": "point"}
                    ],
                }
            ),
            encoding="utf-8",
        )
    r2_flow = select_frames_for_labeling(
        vid,
        config=FrameSelectionConfig(
            task="pose",
            algo="flow",
            num_frames=3,
            extract_images=False,
            annotation_dir=str(ann_dir),
            exclude_labeled=True,
            min_frame_gap=2,
            persist_queue_manifest=False,
        ),
    )
    assert len(r2_flow.selected_indices) == 3
    assert set(r2_flow.selected_indices).isdisjoint(set(r1_flow.selected_indices))

    # materialize_selected_frames deduplicates, preserves negative frames + otherData,
    # and does not overwrite manifest when cancelled.
    store = AnnotationStore(ann_dir / "custom_annotations.ndjson")
    store.append_frame(
        {
            "frame": 5,
            "version": "5.0.1",
            "flags": {"negative_frame": True},
            "shapes": [],
            "otherData": {"reviewer": "alice"},
            "imagePath": "clip_000000005.png",
        }
    )
    mat_dir = tmp_path / "mat_out"
    mat = materialize_selected_frames(
        vid,
        [5, 5, 6],
        mat_dir,
        copy_existing_labels=True,
        annotation_dir=ann_dir,
    )
    assert len(mat.selected_indices) == 2
    copied = json.loads((mat_dir / "clip_000000005.json").read_text(encoding="utf-8"))
    assert copied["flags"].get("negative_frame") is True
    assert copied.get("reviewer") == "alice"

    cancel_dir = tmp_path / "mat_cancel"
    cancelled = materialize_selected_frames(
        vid,
        [0, 1, 2],
        cancel_dir,
        is_stopped=lambda: True,
    )
    assert cancelled.cancelled is True
    assert cancelled.manifest_path is None
    assert not (cancel_dir / "frame_selection_manifest.json").exists()

    # num_frames=-1 with default filter_blur=True returns all frames via fast path.
    all_res = select_frames_for_labeling(
        vid,
        config=FrameSelectionConfig(
            task="general",
            algo="kmeans",
            num_frames=-1,
            filter_blur=True,
            extract_images=False,
            exclude_labeled=False,
            persist_queue_manifest=False,
        ),
    )
    assert len(all_res.selected_indices) == 24
    assert all_res.feature_backend == "none"


# ---------------------------------------------------------------------------
# 10. CLI Data I/O Parsers & Dispatch Hardening
# ---------------------------------------------------------------------------


def test_cli_data_io_presets_tristate_and_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.engine import cli as engine_cli

    vid = _write_test_video(tmp_path / "cli_preset.mp4", num_frames=16)

    # extract-frames --task pose resolves hybrid preset when --algo and --num-frames omitted.
    captured_cfg: dict[str, object] = {}

    def _fake_select(video_path, *, config, **_kw):
        from annolid.services.frame_selection import FrameSelectionResult

        captured_cfg["config"] = config
        return FrameSelectionResult(
            video_path=str(video_path),
            task=config.task,
            algo=config.algo,
            feature_backend=config.feature_backend,
            extract_images=config.extract_images,
            output_dir=config.output_dir,
            total_video_frames=16,
            fps=20.0,
            start_frame=0,
            end_frame=15,
            candidate_count=16,
            excluded_labeled_count=0,
            filtered_blur_count=0,
            selected_items=(),
        )

    import annolid.services.frame_selection as fs_mod

    monkeypatch.setattr(fs_mod, "select_frames_for_labeling", _fake_select)

    rc = engine_cli.main(
        [
            "extract-frames",
            str(vid),
            "--task",
            "pose",
            "--features",
            "embeddinggemma2_onnx",
            "--model-name",
            "my/custom-gemma",
            "--no-exclude-labeled",
            "--no-extract",
            "--json",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()
    cfg = captured_cfg["config"]
    assert cfg.algo == "hybrid"
    assert cfg.num_frames == 40
    assert cfg.exclude_labeled is False
    assert cfg.backend_params["model_id"] == "my/custom-gemma"
    assert cfg.backend_params["model_name"] == "my/custom-gemma"

    # --task segmentation respects --no-include-boundaries override.
    rc2 = engine_cli.main(
        [
            "extract-frames",
            str(vid),
            "--task",
            "segmentation",
            "--no-include-boundaries",
            "--no-extract",
            "--json",
        ]
    )
    assert rc2 == 0
    _ = capsys.readouterr()
    cfg2 = captured_cfg["config"]
    assert cfg2.algo == "hybrid"
    assert cfg2.num_frames == 25
    assert cfg2.include_boundaries is False

    # export-pose passes tri-state recursive=None / True / False.
    export_calls: list[object] = []

    import annolid.services.export as export_mod

    monkeypatch.setattr(
        export_mod,
        "export_pose_dataset",
        lambda *_a, **kw: (export_calls.append(kw.get("recursive")), {"ok": True})[1],
    )
    for extra_flag, expected_rec in (
        ([], None),
        (["--recursive"], True),
        (["--no-recursive"], False),
    ):
        rc_e = engine_cli.main(
            [
                "export-pose",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.csv"),
                "--format",
                "deeplabcut-csv",
                *extra_flag,
            ]
        )
        assert rc_e == 0
        _ = capsys.readouterr()
        assert export_calls[-1] is expected_rec

    # Conflicting flags are rejected by argparse (exit code 2).
    for bad_argv in (
        [
            "index-to-yolo",
            "--index-file",
            "a.jsonl",
            "--output-dir",
            "out",
            "--kpt-dims",
            "3",
            "--no-visibility",
        ],
        [
            "import-pose",
            "in.slp",
            "--user-only",
            "--keep-both-user-and-predicted",
        ],
        [
            "import-pose",
            "in.csv",
            "--multi-animal",
            "--single-animal",
        ],
        [
            "annotations",
            "relabel",
            str(tmp_path),
            "--from",
            "a",
            "--to",
            "b",
            "--no-json",
            "--no-store",
        ],
    ):
        with pytest.raises(SystemExit) as exc:
            engine_cli.main(bad_argv)
        assert exc.value.code == 2
        _ = capsys.readouterr()


# ---------------------------------------------------------------------------
# 11. Residual-Risk Hardening (tifffile Fallback, external_data_sync, yt-dlp, AudioLoader)
# ---------------------------------------------------------------------------


def test_tiff_stack_video_tifffile_fallback_for_float32_and_uint16_stacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.data.videos import TiffStackVideo

    # 3D float32 stack written by tifffile (Pillow cannot open multi-page float32 ImageJ stacks).
    stack = np.full((3, 24, 32), 0.5, dtype=np.float32)
    stack[0, 0, 0] = np.nan
    stack[0, 1, 1] = 1.0
    stack[0, 2, 2] = 0.0
    stack[1, :, :] = 0.25
    stack[1, 3, 3] = 0.75
    stack[2, :, :] = 10.0
    f32_path = tmp_path / "calcium_f32.tif"
    tifffile.imwrite(str(f32_path), stack)

    with TiffStackVideo(f32_path, fps=10.0) as tv:
        assert tv.total_frames() == 3
        assert tv.get_height() == 24 and tv.get_width() == 32
        f0 = tv.get_first_frame()
        assert f0.shape == (24, 32, 3) and f0.dtype == np.uint8
        assert int(f0[1, 1, 0]) == 255
        assert int(f0[2, 2, 0]) == 0
        assert int(f0[0, 0, 0]) == 0  # NaN mapped to finite floor, not 255
        f1 = tv.load_frame(1)
        assert f1.shape == (24, 32, 3) and int(f1[3, 3, 0]) == 255
        batch = tv.get_frames_between(0, 3)
        assert batch.shape == (3, 24, 32, 3)

    # 16-bit uint16 stack via tifffile fallback.
    u16_stack = np.zeros((2, 16, 16), dtype=np.uint16)
    u16_stack[0, 4, 4] = 4095
    u16_stack[1, 5, 5] = 65535
    u16_path = tmp_path / "microscopy_u16.tif"
    tifffile.imwrite(str(u16_path), u16_stack)
    with TiffStackVideo(u16_path) as tv16:
        assert tv16.total_frames() == 2
        assert int(tv16.load_frame(0)[4, 4, 0]) == 255
        assert int(tv16.load_frame(1)[5, 5, 0]) == 255

    # When tifffile is unavailable on an unreadable file, preserve Pillow's OSError.
    bad_file = tmp_path / "corrupt.tif"
    bad_file.write_bytes(b"not a real tiff")
    import builtins

    real_import = builtins.__import__

    def _block_tifffile(name, *args, **kwargs):
        if name == "tifffile":
            raise ImportError("blocked tifffile")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_tifffile)
    with pytest.raises(OSError):
        TiffStackVideo(bad_file)


def test_external_data_sync_standalone_import_and_reexport_parity() -> None:
    import annolid.behavior.external_data as ed
    import annolid.behavior.external_data_sync as eds

    for name in eds.__all__:
        assert getattr(ed, name) is getattr(eds, name)

    # Importing external_data_sync first in a fresh interpreter must have no circular import
    # and raise the exact annolid.behavior.external_data.ExternalDataError class.
    probe = textwrap.dedent(
        """
        import annolid.behavior.external_data_sync as eds
        import annolid.behavior.external_data as ed

        try:
            eds.estimate_sync_offset_and_drift([], [])
            raise AssertionError("Expected ExternalDataError")
        except ed.ExternalDataError:
            pass
        print("SYNC_SPLIT_IMPORT_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "SYNC_SPLIT_IMPORT_OK" in proc.stdout


def test_download_youtube_video_mocked_containment_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    from annolid.data.videos import download_youtube_video

    out_dir = tmp_path / "yt_out"
    out_dir.mkdir()
    outside_mp4 = tmp_path / "outside.mp4"
    outside_mp4.write_bytes(b"outside")

    # 1. Invalid URLs are rejected before touching yt_dlp.
    with pytest.raises(ValueError):
        download_youtube_video("file:///etc/passwd", output_dir=out_dir)
    with pytest.raises(ValueError):
        download_youtube_video("https://example.com/v\nmalicious", output_dir=out_dir)

    state: dict[str, object] = {
        "info": {"id": "abc123", "title": "demo"},
        "prepared": str(out_dir / "demo-abc123.mp4"),
        "download_called": 0,
        "download_result": None,
    }

    class _FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def extract_info(self, _url, download=False):
            if download:
                state["download_called"] = int(state["download_called"]) + 1
                return state["download_result"]
            return state["info"]

        def prepare_filename(self, _info):
            return str(state["prepared"])

        def process_ie_result(self, _info, download=True):
            if download:
                state["download_called"] = int(state["download_called"]) + 1
            return state["download_result"]

    monkeypatch.setitem(
        sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=_FakeYoutubeDL)
    )

    # 2. info=None raises RuntimeError.
    state["info"] = None
    with pytest.raises(RuntimeError, match="metadata"):
        download_youtube_video("https://example.com/watch?v=abc", output_dir=out_dir)

    # 3. Valid cache hit inside output_dir returns cached file without downloading.
    cached_mp4 = out_dir / "demo-abc123.mp4"
    cached_mp4.write_bytes(b"cached")
    state["info"] = {"id": "abc123", "title": "demo"}
    state["prepared"] = str(cached_mp4)
    state["download_called"] = 0
    got_cached = download_youtube_video(
        "https://example.com/watch?v=abc", output_dir=out_dir, overwrite=False
    )
    assert got_cached == cached_mp4.resolve()
    assert state["download_called"] == 0

    # 4. Symlink / traversal pointing outside output_dir is rejected on cache & post-download.
    cached_mp4.unlink()
    escape_link = out_dir / "escape-abc123.mp4"
    try:
        os.symlink(outside_mp4, escape_link)
        state["prepared"] = str(escape_link)
        state["download_result"] = {"filepath": str(escape_link)}
        with pytest.raises(RuntimeError, match="Failed to download"):
            download_youtube_video(
                "https://example.com/watch?v=abc", output_dir=out_dir
            )
    except (OSError, NotImplementedError):
        pass

    # 5. Post-download .webm inside output_dir succeeds.
    dl_webm = out_dir / "demo-abc123.webm"
    dl_webm.write_bytes(b"webm-data")
    state["prepared"] = str(out_dir / "missing-abc123.mp4")
    state["download_result"] = {"requested_downloads": [{"filepath": str(dl_webm)}]}
    got_webm = download_youtube_video(
        "https://example.com/watch?v=abc", output_dir=out_dir, overwrite=True
    )
    assert got_webm == dl_webm.resolve()


def test_audio_loader_playback_dispatch_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import annolid.data.audios as audios_mod
    from annolid.core.media.audio import AudioBuffer

    played: list[tuple[int, int, bool]] = []
    stopped: list[bool] = []

    def _fake_play(buf, sr, *, blocking=False):
        played.append((int(buf.size), int(sr), bool(blocking)))
        return True

    monkeypatch.setattr(audios_mod, "play_audio_buffer", _fake_play)
    monkeypatch.setattr(audios_mod, "stop_audio_playback", lambda: stopped.append(True))

    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    loader = object.__new__(audios_mod.AudioLoader)
    loader._source_path = "mock.wav"
    loader._buffer = AudioBuffer(audio_data=samples, sample_rate=16000, fps=20.0)

    # Non-finite or inverted selection never invokes playback.
    assert loader.play_selected_part(float("nan"), 0.05) is False
    assert loader.play_selected_part(0.05, 0.02) is False
    assert played == []

    # Valid selection dispatches exact sample slice and advances playhead.
    assert loader.play_selected_part(0.02, 0.05, blocking=False) is True
    assert played[-1] == (480, 16000, False)
    assert loader.buffer.playhead_sample == 320

    # play(start_frame=1) seeks playhead to frame 1 (800 samples at 16kHz / 20fps) and plays remaining 800 samples.
    assert loader.play(start_frame=1) is True
    assert played[-1] == (800, 16000, False)

    loader.stop()
    assert stopped == [True]
