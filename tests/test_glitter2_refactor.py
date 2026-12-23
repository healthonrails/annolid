from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pycocotools.mask as mask_util
import pytest

from annolid.postprocessing import glitter
from annolid.postprocessing.freezing_analyzer import FreezingAnalyzer


def _make_video(
    path: Path,
    *,
    num_frames: int = 3,
    width: int = 100,
    height: int = 80,
    fps: float = 10.0,
) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened(), f"Failed to open synthetic video writer at {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), 20 + idx * 5, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _make_rle(height: int, width: int, x1: int, y1: int, x2: int, y2: int) -> str:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    rle = mask_util.encode(np.asfortranarray(mask))
    return str(rle)


def test_tracks2nix_end_to_end_nix_schema_and_bugfixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = _make_video(tmp_path / "trial.mp4", num_frames=3, width=100, height=80)
    mouse_left_rle = _make_rle(80, 100, 10, 10, 45, 45)
    mouse_right_rle = _make_rle(80, 100, 55, 10, 90, 45)
    left_obj_rle = _make_rle(80, 100, 15, 15, 40, 40)
    right_obj_rle = _make_rle(80, 100, 60, 15, 85, 40)
    nose_rle = _make_rle(80, 100, 20, 20, 26, 26)

    rows = [
        # Frame 0: Mouse inside LeftZone, nose inside Mouse, grooming, LeftInteract, novel_object
        {
            "frame_number": 0,
            "x1": 10,
            "y1": 10,
            "x2": 45,
            "y2": 45,
            "instance_name": "Mouse",
            "class_score": 0.95,
            "segmentation": mouse_left_rle,
            "tracking_id": 1,
        },
        {
            "frame_number": 0,
            "x1": 15,
            "y1": 15,
            "x2": 40,
            "y2": 40,
            "instance_name": "LeftTeaball",
            "class_score": 0.9,
            "segmentation": left_obj_rle,
            "tracking_id": 2,
        },
        {
            "frame_number": 0,
            "x1": 20,
            "y1": 20,
            "x2": 26,
            "y2": 26,
            "instance_name": "nose",
            "class_score": 0.85,
            "segmentation": nose_rle,
            "tracking_id": 3,
        },
        {
            "frame_number": 0,
            "x1": 12,
            "y1": 12,
            "x2": 32,
            "y2": 32,
            "instance_name": "grooming",
            "class_score": 0.9,
            "segmentation": "",
            "tracking_id": 0,
        },
        {
            "frame_number": 0,
            "x1": 10,
            "y1": 10,
            "x2": 30,
            "y2": 30,
            "instance_name": "LeftInteract",
            "class_score": 0.9,
            "segmentation": "",
            "tracking_id": 0,
        },
        {
            "frame_number": 0,
            "x1": 60,
            "y1": 20,
            "x2": 80,
            "y2": 50,
            "instance_name": "novel_object",
            "class_score": 0.9,
            "segmentation": "",
            "tracking_id": 4,
        },
        # Malformed NaN row should be skipped cleanly without crashing.
        {
            "frame_number": 0,
            "x1": np.nan,
            "y1": np.nan,
            "x2": np.nan,
            "y2": np.nan,
            "instance_name": np.nan,
            "class_score": np.nan,
            "segmentation": np.nan,
            "tracking_id": np.nan,
        },
        # Frame 1: RightInteract + rearing (Mouse and RightTeaball overlap on right half)
        {
            "frame_number": 1,
            "x1": 55,
            "y1": 10,
            "x2": 90,
            "y2": 45,
            "instance_name": "Mouse",
            "class_score": 0.95,
            "segmentation": mouse_right_rle,
            "tracking_id": 1,
        },
        {
            "frame_number": 1,
            "x1": 60,
            "y1": 15,
            "x2": 85,
            "y2": 40,
            "instance_name": "RightTeaball",
            "class_score": 0.9,
            "segmentation": right_obj_rle,
            "tracking_id": 2,
        },
        {
            "frame_number": 1,
            "x1": 65,
            "y1": 15,
            "x2": 85,
            "y2": 35,
            "instance_name": "RightInteract",
            "class_score": 0.92,
            "segmentation": "",
            "tracking_id": 0,
        },
        {
            "frame_number": 1,
            "x1": 20,
            "y1": 20,
            "x2": 40,
            "y2": 40,
            "instance_name": "rearing",
            "class_score": 0.8,
            "segmentation": "",
            "tracking_id": 0,
        },
        # Frame 2: object_investigation
        {
            "frame_number": 2,
            "x1": 20,
            "y1": 20,
            "x2": 40,
            "y2": 40,
            "instance_name": "object_investigation",
            "class_score": 0.85,
            "segmentation": "",
            "tracking_id": 0,
        },
    ]
    tracking_csv = tmp_path / "trial_tracking.csv"
    pd.DataFrame(rows).to_csv(tracking_csv, index=False)

    zone_json = tmp_path / "trial_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "LeftZone",
                        "shape_type": "polygon",
                        "points": [[0, 0], [50, 0], [50, 80], [0, 80]],
                    },
                    {
                        "label": "RightZone",
                        "shape_type": "rectangle",
                        "points": [[55, 0], [99, 79]],
                    },
                    {
                        "label": "CenterCircle",
                        "shape_type": "circle",
                        "points": [[50, 40], [60, 40]],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # Guard that OpenCV HighGUI is never called in headless default mode.
    def _forbid_imshow(*_args, **_kwargs):
        raise AssertionError("cv2.imshow must not be called when show_window=False")

    monkeypatch.setattr(glitter.cv2, "imshow", _forbid_imshow)
    # Simulate codecs that report 0.0 for CAP_PROP_POS_MSEC on every frame.
    orig_compute_ts = glitter._compute_frame_timestamp

    class _ZeroMsecCap:
        def __init__(self, real_cap):
            self._cap = real_cap

        def get(self, prop_id):
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                return 0.0
            return self._cap.get(prop_id)

    monkeypatch.setattr(
        glitter,
        "_compute_frame_timestamp",
        lambda cap, fn, fps, last_ts: orig_compute_ts(
            _ZeroMsecCap(cap), fn, fps, last_ts
        ),
    )

    out_nix_csv = tmp_path / "nested" / "trial_nix.csv"
    result = glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_nix_csv,
        zone_info=zone_json,
    )

    assert not result.cancelled
    assert result.frames_processed == 3
    assert result.nix_csv_path == out_nix_csv
    assert out_nix_csv.is_file()
    assert result.tracked_video_path is not None
    assert result.tracked_video_path.is_file()

    out_df = pd.read_csv(out_nix_csv)
    # All 5 metadata rows preserved even on a 3-frame video!
    assert list(out_df["metadata"].dropna()) == [
        "filename",
        "pixels_per_meter",
        "video_width",
        "video_height",
        "saw_all_timestamps",
    ]
    # All 3 frame rows preserved with strictly monotonic timestamps!
    timestamps = out_df["timestamps"].dropna().tolist()
    assert len(timestamps) == 3
    assert timestamps[0] < timestamps[1] < timestamps[2]

    # Stray underscore column must no longer exist!
    assert "pos:interact_center_:x" not in out_df.columns
    assert "pos:interact_center_:y" not in out_df.columns
    assert "pos:interact_center:x" in out_df.columns
    assert "pos:interact_center:y" in out_df.columns

    # Events recorded accurately on each frame.
    assert out_df.loc[0, "event:Grooming"] == 1
    assert out_df.loc[0, "event:LeftInteract"] == 1
    assert out_df.loc[0, "event:Mouse_in_LeftZone"] == 1
    assert out_df.loc[0, "pos:animal_nose:x"] == 23
    assert out_df.loc[0, "pos:animal_nose:y"] == 57
    assert out_df.loc[1, "event:RightInteract"] == 1
    assert out_df.loc[1, "event:Rearing"] == 1
    assert out_df.loc[1, "pos:interact_center:x"] == 75
    assert out_df.loc[2, "event:Object_investigation"] == 1

    # Dynamic object zone includes both :property and :value columns with positive radius.
    # Circle center is emitted in top-left image coordinates (70, 35) so Glitter2's
    # _parse_zone flip (height - cy = 80 - 35 = 45) aligns with bottom-left pos channels.
    assert "zone:novel_object:property" in out_df.columns
    assert "zone:novel_object:value" in out_df.columns
    assert list(out_df["zone:novel_object:property"].dropna()) == [
        "type",
        "center",
        "radius",
    ]
    assert out_df.loc[1, "zone:novel_object:value"] == "70, 35"
    assert int(float(out_df.loc[2, "zone:novel_object:value"])) == 10

    # Strict Glitter2 NIX CSV contract validation (including static LabelMe zones + zero NaN event holes).
    validated = glitter.validate_nix_csv(out_nix_csv)
    assert (
        validated["metadata"]["video_width"] == 100
        or str(validated["metadata"]["video_width"]) == "100"
    )
    assert len(validated["timestamps"]) == 3
    assert set(validated["zones"]) >= {
        "LeftZone",
        "RightZone",
        "CenterCircle",
        "novel_object",
    }
    assert validated["zones"]["novel_object"]["type"] == "circle"
    assert validated["zones"]["novel_object"]["center"] == "70, 35"
    assert validated["zones"]["LeftZone"]["type"] == "polygon"
    parsed_g2 = _parse_with_upstream_glitter2_csv_reader(out_nix_csv)
    assert parsed_g2["zones"]["novel_object"]["imported_center"] == [70.0, 45.0]
    assert parsed_g2["zones"]["novel_object"]["imported_radius"] == 10.0
    # Dynamic event column must be 0 (not NaN) on frames where it did not occur.
    assert out_df.loc[1, "event:Mouse_in_LeftZone"] == 0
    assert out_df.loc[2, "event:Mouse_in_LeftZone"] == 0


def test_tracks2nix_polygon_string_zone_info_and_csv_only_mode(tmp_path: Path) -> None:
    video_path = _make_video(tmp_path / "clip.mp4", num_frames=2, width=80, height=60)
    mouse_rle = _make_rle(60, 80, 5, 5, 30, 30)
    tracking_csv = tmp_path / "clip_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 5,
                "y1": 5,
                "x2": 30,
                "y2": 30,
                "instance_name": "Mouse",
                "class_score": 0.9,
                "segmentation": mouse_rle,
            },
            {
                "frame_number": 1,
                "x1": 40,
                "y1": 20,
                "x2": 60,
                "y2": 40,
                "instance_name": "target_object",
                "class_score": 0.9,
                "segmentation": "",
            },
        ]
    ).to_csv(tracking_csv, index=False)

    out_nix = tmp_path / "clip_nix.csv"
    result = glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_nix,
        zone_info="0.0, 0.0, 80.0, 0.0, 80.0, 60.0, 0.0, 60.0",
        overlay_mask=False,
        write_video=False,
    )

    assert result.tracked_video_path is None
    assert not (tmp_path / "clip_tracked.mp4").exists()
    out_df = pd.read_csv(out_nix)
    assert list(out_df["zone:background:property"].dropna()) == ["type", "points"]
    assert out_df.loc[0, "zone:background:value"] == "polygon"
    assert "zone:target_object:property" in out_df.columns
    assert int(float(out_df.loc[2, "zone:target_object:value"])) == 10


def test_tracks2nix_overlay_mask_false_still_records_zone_events(
    tmp_path: Path,
) -> None:
    video_path = _make_video(tmp_path / "z.mp4", num_frames=1, width=80, height=60)
    mouse_rle = _make_rle(60, 80, 5, 5, 30, 30)
    tracking_csv = tmp_path / "z_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 5,
                "y1": 5,
                "x2": 30,
                "y2": 30,
                "instance_name": "Mouse",
                "class_score": 0.9,
                "segmentation": mouse_rle,
            }
        ]
    ).to_csv(tracking_csv, index=False)
    zone_json = tmp_path / "z_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "ArenaA",
                        "shape_type": "rectangle",
                        "points": [[0, 0], [40, 40]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    out_nix = tmp_path / "z_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_nix,
        zone_info=zone_json,
        overlay_mask=False,
        write_video=False,
    )
    out_df = pd.read_csv(out_nix)
    assert out_df.loc[0, "event:Mouse_in_ArenaA"] == 1


def test_tracks2nix_swap_left_right_toggle_and_missing_score_column(
    tmp_path: Path,
) -> None:
    video_path = _make_video(tmp_path / "swap.mp4", num_frames=1, width=100, height=80)
    mouse_rle = _make_rle(80, 100, 60, 10, 90, 40)
    zone_json = tmp_path / "swap_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "RightChamber",
                        "shape_type": "rectangle",
                        "points": [[50, 0], [99, 79]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    # Intentionally omit class_score column.
    tracking_csv = tmp_path / "swap_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 60,
                "y1": 10,
                "x2": 90,
                "y2": 40,
                "instance_name": "Left_mouse",
                "segmentation": mouse_rle,
            }
        ]
    ).to_csv(tracking_csv, index=False)

    swapped_csv = tmp_path / "swapped_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=swapped_csv,
        zone_info=zone_json,
        write_video=False,
        swap_left_right=True,
    )
    assert "event:Right_mouse_in_RightChamber" in pd.read_csv(swapped_csv).columns

    unswapped_csv = tmp_path / "unswapped_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=unswapped_csv,
        zone_info=zone_json,
        write_video=False,
        swap_left_right=False,
    )
    assert "event:Left_mouse_in_RightChamber" in pd.read_csv(unswapped_csv).columns


def test_tracks2nix_empty_csv_and_validation_and_cancellation(tmp_path: Path) -> None:
    video_path = _make_video(tmp_path / "empty.mp4", num_frames=4, width=64, height=48)
    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(
        columns=["frame_number", "x1", "y1", "x2", "y2", "instance_name", "class_score"]
    ).to_csv(empty_csv, index=False)

    out_nix = tmp_path / "empty_nix.csv"
    res = glitter.tracks2nix(
        video_file=video_path,
        tracking_results=empty_csv,
        out_nix_csv_file=out_nix,
        write_video=False,
    )
    assert res.frames_processed == 4
    assert out_nix.is_file()

    # Input validation
    with pytest.raises(ValueError, match="video_file"):
        glitter.tracks2nix(video_file=None, tracking_results=empty_csv)
    with pytest.raises(FileNotFoundError, match="Video file"):
        glitter.tracks2nix(
            video_file=tmp_path / "missing.mp4", tracking_results=empty_csv
        )
    with pytest.raises(FileNotFoundError, match="Tracking results CSV"):
        glitter.tracks2nix(
            video_file=video_path, tracking_results=tmp_path / "missing.csv"
        )

    # Cancellation cleans up temporary video and skips writing final artifacts.
    cancel_nix = tmp_path / "cancel_nix.csv"
    cancel_vid = tmp_path / "cancel_tracked.mp4"
    calls = {"count": 0}

    def _cancel_after_one() -> bool:
        calls["count"] += 1
        return calls["count"] >= 2

    cancel_res = glitter.tracks2nix(
        video_file=video_path,
        tracking_results=empty_csv,
        out_nix_csv_file=cancel_nix,
        out_video_file=cancel_vid,
        write_video=True,
        cancel_check=_cancel_after_one,
    )
    assert cancel_res.cancelled is True
    assert not cancel_nix.exists()
    assert not cancel_vid.exists()
    assert not list(tmp_path.glob("*_opencv_tmp*"))


def test_resolve_label_groups_extracts_all_body_parts_and_whole_names() -> None:
    rules, animals, behaviors, zones, body_parts = glitter._resolve_label_groups(
        subject_names="custom_mouse",
        behavior_names="custom_event",
    )
    assert rules
    assert animals[:3] == ["Mouse", "LeftTeaball", "RightTeaball"]
    assert "custom_mouse" in animals
    assert "grooming" in behaviors
    assert "LeftInteract" in behaviors
    assert "custom_event" in behaviors
    assert "LeftZone" in zones
    for rule in rules:
        assert rule[0] in body_parts
        assert rule[1] in body_parts
    assert all(isinstance(bp, str) for bp in body_parts)


def test_glitter_and_freezing_analyzer_work_without_torch(tmp_path: Path) -> None:
    # Static identical frames -> zero optical flow -> freezing detected without torch.
    video_path = tmp_path / "static.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48)
    )
    frame = np.full((48, 64, 3), 120, dtype=np.uint8)
    for _ in range(4):
        writer.write(frame)
    writer.release()

    rle = _make_rle(48, 64, 10, 10, 40, 35)
    tracking_csv = tmp_path / "static_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "x1": 10,
                "y1": 10,
                "x2": 40,
                "y2": 35,
                "instance_name": "Mouse",
                "class_score": 0.9,
                "segmentation": rle,
            }
            for f in range(4)
        ]
    ).to_csv(tracking_csv, index=False)

    out_nix = tmp_path / "static_nix.csv"
    probe = textwrap.dedent(
        f"""
        import importlib.abc
        import sys
        import pandas as pd

        class TorchBlocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] == "torch":
                    raise ModuleNotFoundError("torch blocked", name=fullname)
                return None

        sys.meta_path.insert(0, TorchBlocker())

        from annolid.services.export import export_glitter2_nix

        res = export_glitter2_nix(
            video_file={str(video_path)!r},
            tracking_results={str(tracking_csv)!r},
            out_nix_csv_file={str(out_nix)!r},
            motion_threshold=0.5,
            write_video=False,
        )
        assert res.nix_csv_path.is_file()
        assert res.motion_csv_path is not None and res.motion_csv_path.is_file()
        df_nix = pd.read_csv(res.nix_csv_path)
        assert int(df_nix["event:Freezing"].max()) == 1
        print("NO_TORCH_GLITTER_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "NO_TORCH_GLITTER_OK" in proc.stdout


def test_freezing_analyzer_handles_nan_masks_and_repeated_runs(tmp_path: Path) -> None:
    video_path = _make_video(
        tmp_path / "nan_motion.mp4", num_frames=3, width=64, height=48
    )
    tracking_csv = tmp_path / "nan_motion.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "x1": 5,
                "y1": 5,
                "x2": 20,
                "y2": 20,
                "instance_name": "Mouse",
                "segmentation": np.nan,
            }
            for f in range(3)
        ]
    ).to_csv(tracking_csv, index=False)

    analyzer = FreezingAnalyzer(
        str(video_path), str(tracking_csv), motion_threshold=0.5
    )
    df1 = analyzer.run(write_video=False)
    count1 = len(analyzer.motion_values)
    df2 = analyzer.run(write_video=False)
    assert len(analyzer.motion_values) == count1
    assert len(df1) == len(df2)
    assert (tmp_path / "nan_motion_motion.csv").is_file()


def test_glitter2_dialog_controls_validation_and_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtWidgets

    from annolid.gui.widgets.glitter2_dialog import Glitter2Dialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    video_path = _make_video(
        tmp_path / "session.mp4", num_frames=1, width=64, height=48
    )
    tracking_csv = tmp_path / "session_tracking.csv"
    tracking_csv.write_text("frame_number,instance_name\n", encoding="utf-8")
    zone_json = tmp_path / "session_zones.json"
    zone_json.write_text('{"shapes": []}', encoding="utf-8")

    # Dialog must NOT auto-show on construction and should auto-suggest companions.
    dlg = Glitter2Dialog(initial_video_file=video_path)
    try:
        assert not dlg.isVisible()
        assert dlg.video_file == str(video_path)
        assert dlg.tracking_results == str(tracking_csv)
        assert dlg.zone_info_json == str(zone_json)
        assert hasattr(dlg, "onPrtrainedModelButtonClicked")

        # Canceling file picker must preserve existing path.
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getOpenFileName",
            staticmethod(lambda *args, **kwargs: ("", "")),
        )
        dlg.onInputVideoFileButtonClicked()
        assert dlg.video_file == str(video_path)

        # Manual text entry updates attributes immediately.
        out_nix = tmp_path / "custom_out.csv"
        dlg.outputNixCsvLineEdit.setText(str(out_nix))
        dlg.subjectNamesLineEdit.setText("mouse_a, mouse_b")
        dlg.behaviorNamesLineEdit.setText("grooming, rearing")
        assert dlg.out_nix_csv_file == str(out_nix)
        assert dlg.subject_names == "mouse_a, mouse_b"
        assert dlg.behaviors == "grooming, rearing"

        # Slider <-> spinbox bidirectional sync.
        dlg.score_spinbox.setValue(0.42)
        assert dlg.score_threshold == pytest.approx(0.42)
        assert dlg.slider.value() == 42

        dlg.motion_slider.setValue(9)
        assert dlg.motion_threshold == pytest.approx(0.09)
        assert dlg.motion_spinbox.value() == pytest.approx(0.09)

        dlg.writeVideoCheckBox.setChecked(False)
        assert dlg.write_video is False
        assert not dlg.overlayMaskCheckBox.isEnabled()

        dlg.swapLeftRightCheckBox.setChecked(False)
        cfg = dlg.config()
        assert cfg.write_video is False
        assert cfg.swap_left_right is False
        assert dlg.validate() is None

        # Validation rejects missing required files.
        warnings_shown: list[tuple[Any, ...]] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            staticmethod(lambda *args: warnings_shown.append(args)),
        )
        dlg.inputFileLineEdit.setText(str(tmp_path / "missing.csv"))
        dlg.accept()
        assert len(warnings_shown) == 1
        assert dlg.result() != QtWidgets.QDialog.Accepted
    finally:
        dlg.close()


def test_workflow_actions_mixin_glitter2_async_and_error_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy import QtCore, QtWidgets

    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    video_path = _make_video(
        tmp_path / "gui_clip.mp4", num_frames=2, width=64, height=48
    )
    tracking_csv = tmp_path / "gui_clip_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 5,
                "y1": 5,
                "x2": 20,
                "y2": 20,
                "instance_name": "Mouse",
                "class_score": 0.9,
            }
        ]
    ).to_csv(tracking_csv, index=False)

    class _DummyWindow(WorkflowActionsMixin, QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.video_file = str(video_path)

    win = _DummyWindow()
    info_calls: list[tuple[Any, ...]] = []
    error_calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        staticmethod(lambda *args: info_calls.append(args)),
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        staticmethod(lambda *args: error_calls.append(args)),
    )

    class _FakeDialog:
        def __init__(self, *args, **kwargs):
            self.video_file = str(video_path)
            self.tracking_results = str(tracking_csv)
            self.out_nix_csv_file = str(tmp_path / "gui_out_nix.csv")
            self.zone_info_json = None
            self.score_threshold = 0.15
            self.motion_threshold = 0.0
            self.pretrained_model = None
            self.subject_names = None
            self.behaviors = None
            self.overlay_mask = True
            self.write_video = False
            self.swap_left_right = True

        def exec_(self):
            return True

    monkeypatch.setattr(
        "annolid.gui.mixins.workflow_actions_mixin.Glitter2Dialog",
        _FakeDialog,
    )

    try:
        assert win.glitter2(async_export=True) is True
        loop = QtCore.QEventLoop()
        timer = QtCore.QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(5000)
        while (
            getattr(win, "_glitter2_export_thread", None) is not None
            and timer.isActive()
        ):
            app.processEvents()
        timer.stop()

        assert getattr(win, "_glitter2_export_thread", None) is None
        assert getattr(win, "_glitter2_export_progress", None) is None
        assert (tmp_path / "gui_out_nix.csv").is_file()
        assert len(info_calls) == 1
        assert error_calls == []

        # Failure path cleans up thread/progress and reports critical error dialog.
        def _boom(**_kwargs):
            raise RuntimeError("simulated export failure")

        monkeypatch.setattr("annolid.services.export.export_glitter2_nix", _boom)
        assert win.glitter2(async_export=True) is True
        timer2 = QtCore.QTimer()
        timer2.setSingleShot(True)
        timer2.start(5000)
        while (
            getattr(win, "_glitter2_export_thread", None) is not None
            and timer2.isActive()
        ):
            app.processEvents()
        timer2.stop()

        assert getattr(win, "_glitter2_export_thread", None) is None
        assert len(error_calls) == 1
        assert "simulated export failure" in str(error_calls[0])
    finally:
        win.close()


def test_cli_entrypoints_and_batch_processing_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid import main as legacy_main
    from annolid.engine import cli as engine_cli
    from annolid.postprocessing import batch_processing

    video_path = _make_video(
        tmp_path / "cli_clip.mp4", num_frames=2, width=64, height=48
    )
    tracking_csv = tmp_path / "cli_clip_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 5,
                "y1": 5,
                "x2": 20,
                "y2": 20,
                "instance_name": "Mouse",
                "class_score": 0.9,
            }
        ]
    ).to_csv(tracking_csv, index=False)

    # 1. Legacy main.py requires --video when --tracks2glitter is given.
    monkeypatch.setattr(sys, "argv", ["annolid", "--tracks2glitter", str(tracking_csv)])
    with pytest.raises(ValueError, match="--tracks2glitter requires --video"):
        legacy_main.main()

    out_dir = tmp_path / "legacy_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "annolid",
            "--video",
            str(video_path),
            "--tracks2glitter",
            str(tracking_csv),
            "--to",
            str(out_dir),
        ],
    )
    legacy_main.main()
    assert (out_dir / "cli_clip_tracking_nix.csv").is_file()

    # 2. Modern annolid-run glitter2-export CLI subcommand.
    cli_out = tmp_path / "engine_cli_nix.csv"
    rc = engine_cli.main(
        [
            "glitter2-export",
            str(tracking_csv),
            "--video",
            str(video_path),
            "--output",
            str(cli_out),
            "--no-video",
            "--json",
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["nix_csv"] == str(cli_out)
    assert payload["tracked_video"] is None
    assert payload["frames_processed"] == 2

    # 3. batch_processing parses numeric thresholds as floats and keeps parse_arges alias.
    parsed = batch_processing.parse_arges(
        [
            "--video_folder",
            str(tmp_path),
            "--motion_threshold",
            "0.05",
            "--score_threshold",
            "0.25",
        ]
    )
    assert parsed.motion_threshold == pytest.approx(0.05)
    assert parsed.score_threshold == pytest.approx(0.25)
    assert isinstance(parsed.motion_threshold, float)
    assert isinstance(parsed.score_threshold, float)


def test_validate_nix_csv_rejects_malformed_exports(tmp_path: Path) -> None:
    bad_center = tmp_path / "bad_center.csv"
    pd.DataFrame(
        {
            "metadata": [
                "filename",
                "pixels_per_meter",
                "video_width",
                "video_height",
                "saw_all_timestamps",
            ],
            "value": ["a.mp4", 0, 100, 80, "TRUE"],
            "timestamps": [0.0, 0.1, np.nan, np.nan, np.nan],
            "event:Grooming": [0, 1, np.nan, np.nan, np.nan],
            "zone:obj:property": ["type", "center", "radius", np.nan, np.nan],
            "zone:obj:value": ["circle", "[10, 20]", 5, np.nan, np.nan],
        }
    ).to_csv(bad_center, index=False)
    with pytest.raises(ValueError, match="circle center"):
        glitter.validate_nix_csv(bad_center)

    bad_event_nan = tmp_path / "bad_event_nan.csv"
    pd.DataFrame(
        {
            "metadata": [
                "filename",
                "pixels_per_meter",
                "video_width",
                "video_height",
                "saw_all_timestamps",
            ],
            "value": ["a.mp4", 0, 100, 80, "TRUE"],
            "timestamps": [0.0, 0.1, np.nan, np.nan, np.nan],
            "event:Mouse_in_Zone": [np.nan, 1, np.nan, np.nan, np.nan],
        }
    ).to_csv(bad_event_nan, index=False)
    with pytest.raises(ValueError, match="contains NaN on frame rows"):
        glitter.validate_nix_csv(bad_event_nan)


def test_deep_deformation_flow_with_real_checkpoint_and_arbitrary_resolution(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from annolid.motion import deformation

    ckpt_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "motion"
        / "weights"
        / "deformation_latest.pt"
    )
    if not ckpt_path.is_file():
        pytest.skip(f"Optional local deformation checkpoint not present: {ckpt_path}")

    # Intentionally choose non-multiple-of-16 dimensions (50x66) different from
    # the checkpoint's training grid (672x1280) to verify cross-resolution support.
    video_path = _make_video(
        tmp_path / "odd_res.mp4", num_frames=3, width=66, height=50, fps=10.0
    )
    rle = _make_rle(50, 66, 8, 8, 36, 36)
    tracking_csv = tmp_path / "odd_res_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": f,
                "x1": 8,
                "y1": 8,
                "x2": 36,
                "y2": 36,
                "instance_name": "Mouse",
                "class_score": 0.95,
                "segmentation": rle,
            }
            for f in range(3)
        ]
    ).to_csv(tracking_csv, index=False)

    # 1. Direct build_model honors device="cpu" and runs eval/inference cleanly.
    model = deformation.build_model(
        vol_shape=(50, 66),
        pretrained_model=str(ckpt_path),
        device="cpu",
    )
    assert model is not None
    assert not model.training
    assert next(model.parameters()).device.type == "cpu"

    # Also supports wrapped state_dict checkpoints.
    wrapped_ckpt = tmp_path / "wrapped_deformation.pt"
    torch.save({"state_dict": model.state_dict()}, wrapped_ckpt)
    wrapped_model = deformation.build_model(
        vol_shape=(54, 70),
        pretrained_model=str(wrapped_ckpt),
        device="cpu",
    )
    assert wrapped_model is not None

    # 2. Full tracks2nix + FreezingAnalyzer deep flow pipeline with real weights.
    out_nix = tmp_path / "odd_res_nix.csv"
    res = glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_nix,
        motion_threshold=0.5,
        deep=True,
        pretrained_model=str(ckpt_path),
        device="cpu",
        write_video=False,
    )
    assert not res.cancelled
    assert res.warnings == []
    assert res.motion_csv_path is not None and res.motion_csv_path.is_file()
    assert res.nix_csv_path is not None and res.nix_csv_path.is_file()
    validated = glitter.validate_nix_csv(res.nix_csv_path)
    assert len(validated["timestamps"]) == 3

    # 3. Missing pretrained checkpoint emits a clear warning instead of silent fallback.
    missing_nix = tmp_path / "missing_ckpt_nix.csv"
    missing_res = glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=missing_nix,
        motion_threshold=0.5,
        deep=True,
        pretrained_model=str(tmp_path / "nonexistent_weights.pt"),
        device="cpu",
        write_video=False,
    )
    assert any("falling back to Farneback" in w for w in missing_res.warnings)


def test_annolid_run_tool_guards_glitter2_export(tmp_path: Path) -> None:
    import asyncio

    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    video_in = _make_video(workspace / "clip.mp4", num_frames=1, width=64, height=48)
    csv_in = workspace / "clip_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 5,
                "y1": 5,
                "x2": 20,
                "y2": 20,
                "instance_name": "Mouse",
                "class_score": 0.9,
            }
        ]
    ).to_csv(csv_in, index=False)

    tool = AnnolidRunTool(allowed_dir=workspace)

    # 1. Requires allow_mutation=True
    denied = json.loads(
        asyncio.run(
            tool.execute(
                argv=[
                    "glitter2-export",
                    str(csv_in),
                    "--video",
                    str(video_in),
                    "--no-video",
                ]
            )
        )
    )
    assert denied["ok"] is False
    assert "allow_mutation=true" in denied["error"]

    # 2. Blocks out-of-sandbox --output-video, --pretrained-model, --zone-info, and -v
    for bad_argv in (
        [
            "glitter2-export",
            str(csv_in),
            "--video",
            str(video_in),
            "--output-video",
            str(outside / "escape.mp4"),
        ],
        [
            "glitter2-export",
            str(csv_in),
            "--video",
            str(video_in),
            "--pretrained-model",
            str(outside / "secret.pt"),
            "--no-video",
        ],
        [
            "glitter2-export",
            str(csv_in),
            "--video",
            str(video_in),
            "--zone-info",
            str(outside / "zones.json"),
            "--no-video",
        ],
        [
            "glitter2-export",
            str(csv_in),
            "-v",
            str(outside / "secret.mp4"),
            "--no-video",
        ],
    ):
        blocked = json.loads(
            asyncio.run(tool.execute(argv=bad_argv, allow_mutation=True))
        )
        assert blocked["ok"] is False, f"Expected sandbox block for {bad_argv}"

    # 3. Allows in-workspace export including raw polygon coordinate string for --zone-info
    out_csv = workspace / "sandbox_nix.csv"
    allowed = json.loads(
        asyncio.run(
            tool.execute(
                argv=[
                    "glitter2-export",
                    str(csv_in),
                    "--video",
                    str(video_in),
                    "--output",
                    str(out_csv),
                    "--zone-info",
                    "0,0,64,0,64,48,0,48",
                    "--no-video",
                    "--json",
                ],
                allow_mutation=True,
            )
        )
    )
    assert allowed["ok"] is True, allowed
    assert out_csv.is_file()
    validated = glitter.validate_nix_csv(out_csv)
    assert validated["zones"]["background"]["type"] == "polygon"


def _parse_with_upstream_glitter2_csv_reader(csv_path: Path) -> dict[str, Any]:
    """Faithfully mirror ``glitter2.storage.imports.csv.read_csv`` validation."""
    with open(csv_path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))

    header = rows[0]
    done = [False] * len(header)
    data: list[list[str]] = [[] for _ in header]
    for row in rows[1:]:
        for col, value in enumerate(row):
            if done[col]:
                if value:
                    raise ValueError(
                        f"Got {value} for column {header[col]} after column was done"
                    )
                continue
            if not value:
                done[col] = True
                continue
            data[col].append(value)

    first_cols = ["metadata", "value", "timestamps"]
    if header[:3] != first_cols:
        raise ValueError(f"Expected the first three columns to be labeled {first_cols}")

    metadata = dict(zip(data[0], data[1]))
    for key in ("filename", "video_width", "video_height"):
        if key not in metadata:
            raise ValueError(f"Could not find {key} in the metadata")
    metadata["video_width"] = float(metadata["video_width"])
    metadata["video_height"] = float(metadata["video_height"])
    metadata["pixels_per_meter"] = float(metadata["pixels_per_meter"])
    if "saw_all_timestamps" in metadata:
        metadata["saw_all_timestamps"] = metadata["saw_all_timestamps"] in (
            "true",
            "TRUE",
            "True",
        )

    timestamps = np.array(data[2], dtype=np.float64)
    events: dict[str, np.ndarray] = {}
    pos: dict[str, np.ndarray] = {}
    zones: dict[str, dict[str, Any]] = {}

    i = 3
    while i < len(header):
        if header[i].startswith("event:"):
            state = np.array(data[i], dtype=np.uint8)
            assert len(state) == len(timestamps)
            events[header[i][6:]] = state
            i += 1
        elif header[i].startswith("pos:"):
            name = header[i][4:-2]
            if (
                not header[i].endswith(":x")
                or len(header) - 1 == i
                or header[i + 1] != f"pos:{name}:y"
            ):
                raise ValueError(
                    f'Expected two columns named "pos:{name}:x" and '
                    f'"pos:{name}:y" at columns ({i}, {i + 1})'
                )
            state = np.array([data[i], data[i + 1]], dtype=np.float64).T
            assert state.shape == (len(timestamps), 2)
            pos[name] = state
            i += 2
        elif header[i].startswith("zone:"):
            name = header[i][5:-9]
            if (
                not header[i].endswith(":property")
                or len(header) - 1 == i
                or header[i + 1] != f"zone:{name}:value"
            ):
                raise ValueError(
                    f'Expected two columns named "zone:{name}:property" and '
                    f'"zone:{name}:value" at columns ({i}, {i + 1})'
                )
            zone_meta = dict(zip(data[i], data[i + 1]))
            assert zone_meta["type"] in {"polygon", "circle"}
            height = metadata["video_height"]
            if zone_meta["type"] == "polygon":
                pts = [float(p.strip()) for p in zone_meta["points"].split(",")]
                assert len(pts) >= 6 and len(pts) % 2 == 0
                zone_meta["imported_points_y_flipped"] = [
                    (height - val if k % 2 == 1 else val) for k, val in enumerate(pts)
                ]
            else:
                center = [float(p.strip()) for p in zone_meta["center"].split(",")]
                assert len(center) == 2
                radius = float(zone_meta["radius"])
                # Mirrors upstream glitter2/storage/imports/csv.py line 72: center[1] = height - center[1]
                zone_meta["imported_center"] = [center[0], height - center[1]]
                zone_meta["imported_radius"] = radius
            zones[name] = zone_meta
            i += 2
        elif not header[i]:
            i += 1
        else:
            raise ValueError(f"Unrecognized column type with name {header[i]}")

    return {
        "metadata": metadata,
        "timestamps": timestamps,
        "events": events,
        "pos": pos,
        "zones": zones,
    }


def test_tracks2nix_glitter2_csv_compatibility_and_custom_mouse_pos_channels(
    tmp_path: Path,
) -> None:
    """Regression test for issue #51: remove illegal frame_number and export pos channels for custom mouse names."""
    video_path = _make_video(
        tmp_path / "issue51.mp4", num_frames=3, width=100, height=80
    )
    tracking_csv = tmp_path / "issue51_tracked.csv"
    pd.DataFrame(
        [
            # Frame 0: mouse_1 in Zone1 (with true cx/cy distinct from bbox midpoint) + low-score noise + higher-score duplicate
            {
                "frame_number": 0,
                "x1": 10,
                "y1": 10,
                "x2": 30,
                "y2": 30,
                "cx": 18,
                "cy": 14,
                "instance_name": "mouse_1",
                "class_score": 0.95,
                "segmentation": "",
                "tracking_id": 1,
            },
            {
                "frame_number": 0,
                "x1": 1,
                "y1": 1,
                "x2": 5,
                "y2": 5,
                "cx": 2,
                "cy": 2,
                "instance_name": "mouse_1",
                "class_score": 0.05,
                "segmentation": "",
                "tracking_id": 1,
            },
            {
                "frame_number": 0,
                "x1": 65,
                "y1": 20,
                "x2": 95,
                "y2": 50,
                "cx": 82,
                "cy": 33,
                "instance_name": "mouse_2",
                "class_score": 0.91,
                "segmentation": "",
                "tracking_id": 2,
            },
            # Frame 1: only mouse_1 moves to Zone2; mouse_2 missing -> (-1, -1)
            {
                "frame_number": 1,
                "x1": 35,
                "y1": 20,
                "x2": 65,
                "y2": 50,
                "cx": 48,
                "cy": 36,
                "instance_name": "mouse_1",
                "class_score": 0.93,
                "segmentation": "",
                "tracking_id": 1,
            },
        ]
    ).to_csv(tracking_csv, index=False)

    zone_json = tmp_path / "three_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "Zone1",
                        "shape_type": "rectangle",
                        "points": [[0, 0], [33, 79]],
                    },
                    {
                        "label": "Zone2",
                        "shape_type": "rectangle",
                        "points": [[34, 0], [66, 79]],
                    },
                    {
                        "label": "Zone3",
                        "shape_type": "rectangle",
                        "points": [[67, 0], [99, 79]],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 1. Auto-discovery (subject_names=None, as in batch inference)
    out_auto = tmp_path / "issue51_auto_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_auto,
        zone_info=zone_json,
        write_video=False,
    )
    out_df = pd.read_csv(out_auto)
    assert "frame_number" not in out_df.columns
    assert list(out_df.columns[:3]) == ["metadata", "value", "timestamps"]

    glitter.validate_nix_csv(out_auto)
    parsed = _parse_with_upstream_glitter2_csv_reader(out_auto)
    assert set(parsed["pos"]) >= {"animal_center", "mouse_1", "mouse_2"}
    assert set(parsed["zones"]) >= {"Zone1", "Zone2", "Zone3"}

    # True cx/cy converted to Glitter2 bottom-left space (height=80)
    assert parsed["pos"]["mouse_1"].tolist() == [
        [18.0, 66.0],
        [48.0, 44.0],
        [-1.0, -1.0],
    ]
    assert parsed["pos"]["mouse_2"].tolist() == [
        [82.0, 47.0],
        [-1.0, -1.0],
        [-1.0, -1.0],
    ]
    assert parsed["pos"]["animal_center"].tolist() == [
        [18.0, 66.0],
        [48.0, 44.0],
        [-1.0, -1.0],
    ]
    # Centroid-in-zone fallback works even without RLE masks.
    assert parsed["events"]["mouse_1_in_Zone1"].tolist() == [1, 0, 0]
    assert parsed["events"]["mouse_1_in_Zone2"].tolist() == [0, 1, 0]
    assert parsed["events"]["mouse_2_in_Zone3"].tolist() == [1, 0, 0]

    # 2. Explicit subject_names prioritizes the first listed subject for pos:animal_center.
    out_explicit = tmp_path / "issue51_explicit_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_explicit,
        subject_names="mouse_2,mouse_1",
        write_video=False,
    )
    parsed_explicit = _parse_with_upstream_glitter2_csv_reader(out_explicit)
    assert parsed_explicit["pos"]["animal_center"].tolist() == [
        [82.0, 47.0],
        [-1.0, -1.0],
        [-1.0, -1.0],
    ]
    assert parsed_explicit["pos"]["mouse_1"].tolist() == [
        [18.0, 66.0],
        [48.0, 44.0],
        [-1.0, -1.0],
    ]


def test_tracks2nix_multi_animal_same_class_tracking_ids_and_single_id_switch(
    tmp_path: Path,
) -> None:
    video_path = _make_video(tmp_path / "multi.mp4", num_frames=2, width=100, height=80)

    # A. Two mice sharing class "mouse" on the same frame with distinct tracking_ids.
    multi_csv = tmp_path / "multi_tracked.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 10,
                "y1": 10,
                "x2": 30,
                "y2": 30,
                "cx": 20,
                "cy": 20,
                "instance_name": "mouse",
                "class_score": 0.95,
                "tracking_id": 1,
            },
            {
                "frame_number": 0,
                "x1": 60,
                "y1": 30,
                "x2": 80,
                "y2": 50,
                "cx": 70,
                "cy": 40,
                "instance_name": "mouse",
                "class_score": 0.90,
                "tracking_id": 2,
            },
            {
                "frame_number": 1,
                "x1": 15,
                "y1": 15,
                "x2": 35,
                "y2": 35,
                "cx": 25,
                "cy": 25,
                "instance_name": "mouse",
                "class_score": 0.92,
                "tracking_id": 1,
            },
            {
                "frame_number": 1,
                "x1": 65,
                "y1": 35,
                "x2": 85,
                "y2": 55,
                "cx": 75,
                "cy": 45,
                "instance_name": "mouse",
                "class_score": 0.88,
                "tracking_id": 2,
            },
        ]
    ).to_csv(multi_csv, index=False)

    out_multi = tmp_path / "multi_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=multi_csv,
        out_nix_csv_file=out_multi,
        write_video=False,
    )
    glitter.validate_nix_csv(out_multi)
    parsed_multi = _parse_with_upstream_glitter2_csv_reader(out_multi)
    assert parsed_multi["pos"]["mouse_1"].tolist() == [[20.0, 60.0], [25.0, 55.0]]
    assert parsed_multi["pos"]["mouse_2"].tolist() == [[70.0, 40.0], [75.0, 35.0]]
    assert parsed_multi["pos"]["animal_center"].tolist() == [[20.0, 60.0], [25.0, 55.0]]

    # B. Single animal whose tracking_id switches between frames must NOT fragment into mice_1/mice_2.
    switch_csv = tmp_path / "switch_tracked.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "x1": 10,
                "y1": 10,
                "x2": 30,
                "y2": 30,
                "cx": 20,
                "cy": 20,
                "instance_name": "mice",
                "class_score": 0.95,
                "tracking_id": 1,
            },
            {
                "frame_number": 1,
                "x1": 20,
                "y1": 15,
                "x2": 40,
                "y2": 35,
                "cx": 30,
                "cy": 25,
                "instance_name": "mice",
                "class_score": 0.95,
                "tracking_id": 2,
            },
        ]
    ).to_csv(switch_csv, index=False)

    out_switch = tmp_path / "switch_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=switch_csv,
        out_nix_csv_file=out_switch,
        write_video=False,
    )
    glitter.validate_nix_csv(out_switch)
    parsed_switch = _parse_with_upstream_glitter2_csv_reader(out_switch)
    assert "mice" in parsed_switch["pos"]
    assert "mice_1" not in parsed_switch["pos"]
    assert "mice_2" not in parsed_switch["pos"]
    assert parsed_switch["pos"]["mice"].tolist() == [[20.0, 60.0], [30.0, 55.0]]
    assert parsed_switch["pos"]["animal_center"].tolist() == [
        [20.0, 60.0],
        [30.0, 55.0],
    ]


def test_tracks2nix_centroid_only_custom_behaviors_keypoints_and_colon_sanitization(
    tmp_path: Path,
) -> None:
    video_path = _make_video(tmp_path / "misc.mp4", num_frames=2, width=100, height=80)
    tracking_csv = tmp_path / "misc_tracked.csv"
    pd.DataFrame(
        [
            # Centroid-only subject with colon in label
            {
                "frame_number": 0,
                "cx": 42,
                "cy": 30,
                "instance_name": "mouse:A",
                "class_score": 0.9,
            },
            # Pure keypoint must not overwrite animal_center
            {
                "frame_number": 0,
                "cx": 12,
                "cy": 10,
                "instance_name": "left_ear",
                "class_score": 0.95,
            },
            # nose_to_nose is a behavior, NOT animal_nose!
            {
                "frame_number": 0,
                "cx": 50,
                "cy": 40,
                "instance_name": "nose_to_nose",
                "class_score": 0.85,
            },
            # User-specified custom behavior
            {
                "frame_number": 1,
                "cx": 55,
                "cy": 45,
                "instance_name": "custom_sniff",
                "class_score": 0.85,
            },
        ]
    ).to_csv(tracking_csv, index=False)

    out_nix = tmp_path / "misc_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_nix,
        behavior_names="custom_sniff",
        write_video=False,
    )
    glitter.validate_nix_csv(out_nix)
    parsed = _parse_with_upstream_glitter2_csv_reader(out_nix)
    assert parsed["pos"]["mouse_A"].tolist() == [[42.0, 50.0], [-1.0, -1.0]]
    assert parsed["pos"]["animal_center"].tolist() == [[42.0, 50.0], [-1.0, -1.0]]
    assert parsed["pos"]["left_ear"].tolist() == [[12.0, 70.0], [-1.0, -1.0]]
    assert parsed["pos"]["animal_nose"].tolist() == [[-1.0, -1.0], [-1.0, -1.0]]
    assert parsed["events"]["nose_to_nose"].tolist() == [1, 0]
    assert parsed["events"]["custom_sniff"].tolist() == [0, 1]


def test_validate_nix_csv_rejects_glitter2_incompatibilities(tmp_path: Path) -> None:
    # 1. Unrecognized column such as frame_number (issue #51)
    bad_frame_col = tmp_path / "bad_frame_col.csv"
    bad_frame_col.write_text(
        "metadata,value,timestamps,event:Grooming,pos:animal_center:x,pos:animal_center:y,frame_number\n"
        "filename,a.mp4,0.0,0,10,20,0\n"
        "pixels_per_meter,0,0.1,1,15,25,1\n"
        "video_width,100,,,,,\n"
        "video_height,80,,,,,\n"
        "saw_all_timestamps,TRUE,,,,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unrecognized column type.*frame_number"):
        glitter.validate_nix_csv(bad_frame_col)

    # 2. Wrong first-three column order
    bad_order = tmp_path / "bad_order.csv"
    bad_order.write_text(
        "timestamps,metadata,value,event:Grooming\n"
        "0.0,filename,a.mp4,0\n"
        "0.1,pixels_per_meter,0,1\n"
        ",video_width,100,\n"
        ",video_height,80,\n"
        ",saw_all_timestamps,TRUE,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="first three columns"):
        glitter.validate_nix_csv(bad_order)

    # 3. Non-adjacent pos:x / pos:y columns
    bad_pos_adj = tmp_path / "bad_pos_adj.csv"
    bad_pos_adj.write_text(
        "metadata,value,timestamps,pos:mouse:x,event:Grooming,pos:mouse:y\n"
        "filename,a.mp4,0.0,10,0,20\n"
        "pixels_per_meter,0,,,,\n"
        "video_width,100,,,,\n"
        "video_height,80,,,,\n"
        "saw_all_timestamps,TRUE,,,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unpaired or misordered position columns"):
        glitter.validate_nix_csv(bad_pos_adj)

    # 4. Float event strings ("0.0") rejected for Glitter2 uint8 compatibility
    bad_event_float = tmp_path / "bad_event_float.csv"
    bad_event_float.write_text(
        "metadata,value,timestamps,event:Grooming\n"
        "filename,a.mp4,0.0,0.0\n"
        "pixels_per_meter,0,0.1,1.0\n"
        "video_width,100,,\n"
        "video_height,80,,\n"
        "saw_all_timestamps,TRUE,,\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uint8"):
        glitter.validate_nix_csv(bad_event_float)


def test_batch_processing_get_tracking_csvs_and_glitter2_flags(tmp_path: Path) -> None:
    from annolid.postprocessing import batch_processing

    sub = tmp_path / "run1"
    sub.mkdir()
    legacy_csv = sub / "dataset_trialA_mask_rcnn_tracking_results.csv"
    modern_tracking = sub / "trialB_tracking.csv"
    modern_tracked = sub / "trialC_tracked.csv"
    predict_csv = sub / "trialD_mask_rcnn_tracking_results_with_segmentation.csv"
    ignored_nix = sub / "trialB_tracking_nix.csv"
    ignored_motion = sub / "trialB_tracking_motion.csv"
    for p in (
        legacy_csv,
        modern_tracking,
        modern_tracked,
        predict_csv,
        ignored_nix,
        ignored_motion,
    ):
        p.write_text("frame_number,instance_name\n", encoding="utf-8")

    found = batch_processing.get_tracking_csvs(str(tmp_path), "*/*.csv")
    assert found == {
        "trialA": str(legacy_csv),
        "trialB": str(modern_tracking),
        "trialC": str(modern_tracked),
        "trialD": str(predict_csv),
    }

    parsed = batch_processing.parse_args(
        [
            "--video_folder",
            str(tmp_path),
            "--subject_names",
            "mouse_1,mouse_2",
            "--behavior_names",
            "sniffing",
            "--zone_info",
            str(tmp_path / "zones.json"),
            "--no_video",
            "--no_swap_left_right",
        ]
    )
    assert parsed.subject_names == "mouse_1,mouse_2"
    assert parsed.behavior_names == "sniffing"
    assert parsed.zone_info == str(tmp_path / "zones.json")
    assert parsed.no_video is True
    assert parsed.no_swap_left_right is True


def test_tracks2nix_glitter2_circle_zone_alignment_relative_video_bom_and_zone_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pos/circle geometric alignment after Glitter2's Y-flip, relative video path resolution, BOM CSVs, and inf sanitization."""
    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    out_dir = tmp_path / "exports"
    out_dir.mkdir()
    video_path = _make_video(video_dir / "asym.mp4", num_frames=2, width=100, height=80)

    # Asymmetric vertical position near the top of the frame (cy=15 on height=80 -> Glitter2 y=65).
    # Write with UTF-8 BOM and whitespace-padded headers as produced by spreadsheet edits.
    tracking_csv = tmp_path / "asym_tracked.csv"
    tracking_csv.write_text(
        "\ufeff frame_number , x1 , y1 , x2 , y2 , cx , cy , instance_name , class_score , tracking_id \n"
        "0,60,5,80,25,70,15,mouse_1,0.95,1\n"
        "0,60,5,80,25,70,15,novel_object,0.95,2\n",
        encoding="utf-8",
    )

    zone_json = tmp_path / "asym_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "TopZone",
                        "shape_type": "rectangle",
                        "points": [[0, 0], [100, 30]],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Invoke using a relative video path while writing the NIX CSV to another directory.
    monkeypatch.chdir(tmp_path)
    out_top_left = out_dir / "asym_nix.csv"
    res = glitter.tracks2nix(
        video_file=Path("videos") / "asym.mp4",
        tracking_results=tracking_csv,
        out_nix_csv_file=out_top_left,
        zone_info=zone_json,
        write_video=False,
    )

    # Warning surfaces upstream Glitter2 polygon CSV X-flip quirk.
    assert any("glitter2/storage/imports/csv.py" in w for w in res.warnings)

    glitter.validate_nix_csv(out_top_left)
    parsed = _parse_with_upstream_glitter2_csv_reader(out_top_left)

    # Metadata filename is resolved to an absolute existing path so Glitter2 finds it from out_dir.
    meta_video = Path(parsed["metadata"]["filename"])
    assert meta_video.is_absolute()
    assert meta_video.resolve() == video_path.resolve()

    # After Glitter2's _parse_pos (no flip) and _parse_zone (flips circle Y),
    # the mouse pos and circle zone collide at exact bottom-left (70, 65) — zero double-flip!
    mouse_x, mouse_y = parsed["pos"]["mouse_1"][0].tolist()
    circle_x, circle_y = parsed["zones"]["novel_object"]["imported_center"]
    circle_r = parsed["zones"]["novel_object"]["imported_radius"]
    assert (mouse_x, mouse_y) == (70.0, 65.0)
    assert (circle_x, circle_y) == (70.0, 65.0)
    assert float(np.hypot(mouse_x - circle_x, mouse_y - circle_y)) <= circle_r

    # Polygon zone points in top-left coords become exact bottom-left [0,80,100,80,100,50,0,50] when Y-flipped.
    assert parsed["zones"]["TopZone"]["imported_points_y_flipped"] == [
        0.0,
        80.0,
        100.0,
        80.0,
        100.0,
        50.0,
        0.0,
        50.0,
    ]
    assert parsed["events"]["mouse_1_in_TopZone"].tolist() == [1, 0]

    # Explicit zone_y_origin="bottom_left" opt-in preserves legacy bottom-left zone coordinates.
    out_bottom_left = out_dir / "asym_bottom_left_nix.csv"
    glitter.tracks2nix(
        video_file=video_path,
        tracking_results=tracking_csv,
        out_nix_csv_file=out_bottom_left,
        zone_info=zone_json,
        zone_y_origin="bottom_left",
        write_video=False,
    )
    validated_bl = glitter.validate_nix_csv(out_bottom_left)
    assert validated_bl["zones"]["novel_object"]["center"] == "70, 65"
    assert (
        validated_bl["zones"]["TopZone"]["points"] == "0, 80, 100, 80, 100, 50, 0, 50"
    )

    with pytest.raises(ValueError, match="zone_y_origin"):
        glitter.tracks2nix(
            video_file=video_path,
            tracking_results=tracking_csv,
            out_nix_csv_file=out_dir / "invalid_origin.csv",
            zone_y_origin="invalid",
            write_video=False,
        )

    # Non-finite pos values (inf/-inf) are sanitized to -1 in GlitterNixExporter.
    exporter = glitter.GlitterNixExporter(
        str(video_path), 100, 80, None, pd.DataFrame()
    )
    exporter.init_frame(0.0, 0)
    exporter.record_position(0.0, "animal_center", float("inf"), float("-inf"))
    inf_csv = out_dir / "inf_sanitized_nix.csv"
    exporter.export(inf_csv)
    parsed_inf = _parse_with_upstream_glitter2_csv_reader(inf_csv)
    assert parsed_inf["pos"]["animal_center"].tolist() == [[-1.0, -1.0]]
