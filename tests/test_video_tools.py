"""Focused regression tests for video tools, zones, encoding, and postprocessing refactors."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from qtpy import QtCore, QtGui, QtWidgets

import annolid.postprocessing.tracking_reports as tracking_reports
import annolid.postprocessing.tracking_results_analyzer as analyzer_mod
import annolid.postprocessing.video_timestamp_annotator as vta_mod
import annolid.utils.tiff2video as tiff2video_mod
import annolid.utils.videos as videos_mod
from annolid.core.agent.tools.function_ffmpeg import VideoFFmpegProcessTool
from annolid.gui.shape import Shape
from annolid.gui.widgets.downsample_videos_dialog import VideoRescaleWidget
from annolid.gui.widgets.place_preference_dialog import TrackingAnalyzerDialog
from annolid.gui.widgets.segment_editor import SegmentEditorDialog
from annolid.gui.widgets.video_batch_overrides_dialog import VideoBatchReviewDialog
from annolid.gui.widgets.video_processing_settings_widget import (
    VideoProcessingSettingsWidget,
)
from annolid.gui.widgets.video_rescale_worker import VideoRescaleJob, VideoRescaleWorker
from annolid.gui.widgets.zone_dock import ZoneDockWidget
from annolid.gui.widgets.zone_panel import ZonePanelWidget
from annolid.jobs.tracking_jobs import TrackingSegment
from annolid.postprocessing.batch_processing import (
    fill_missing_predictions,
    get_tracking_csvs,
    get_videos,
)
from annolid.postprocessing.quality_control import TracksResults
from annolid.postprocessing.resample_polygons import resample_polygon
from annolid.postprocessing.zone_occupancy_policy import (
    ensure_zone_columns,
    zone_column_name_map,
)
from annolid.postprocessing.zone_schema import ZoneShapeSpec
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.video_processing_reports import save_processing_summary


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Video encoding, FFmpeg progress, overwrite & override regressions
# ---------------------------------------------------------------------------


def test_ffmpeg_progress_tracker_prefers_canonical_time_over_microsecond_out_time_ms() -> (
    None
):
    tracker = videos_mod._FfmpegProgressTracker()
    assert tracker.feed_line("out_time_us=5000000\n") is None
    assert tracker.feed_line("out_time_ms=5000000\n") is None
    assert tracker.feed_line("out_time=00:00:05.000000\n") is None
    assert tracker.feed_line("progress=continue\n") == 5000

    # Legacy mock streams that emit only out_time_ms remain supported.
    legacy_tracker = videos_mod._FfmpegProgressTracker()
    assert legacy_tracker.feed_line("out_time_ms=2500\n") is None
    assert legacy_tracker.feed_line("progress=continue\n") == 2500


def test_compress_and_rescale_guards_in_place_overwrite_and_stem_collisions(
    tmp_path: Path, monkeypatch
) -> None:
    folder = tmp_path / "clips"
    folder.mkdir()
    mp4_clip = folder / "clip.mp4"
    avi_clip = folder / "clip.avi"
    mp4_clip.write_bytes(b"original-mp4")
    avi_clip.write_bytes(b"original-avi")

    monkeypatch.setattr(videos_mod, "get_video_fps", lambda _p: 20.0)
    monkeypatch.setattr(videos_mod, "_probe_video_duration_ms", lambda _p: None)

    recorded_cmds: list[list[str]] = []

    def _fake_run(cmd, check, stdout, stderr, text, timeout=None):
        _ = check, stdout, stderr, text
        recorded_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"encoded")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(videos_mod.subprocess, "run", _fake_run)

    command_log = videos_mod.compress_and_rescale_video(
        str(folder),
        str(folder),
        scale_factor=0.5,
        fps=10.0,
        apply_denoise=False,
    )

    assert len(command_log) == 2
    assert mp4_clip.read_bytes() == b"original-mp4"
    assert avi_clip.read_bytes() == b"original-avi"
    for out_name in command_log:
        assert (folder / out_name).read_bytes() == b"encoded"
    # Verify encoding flags include yuv420p, faststart, and AAC audio.
    for cmd in recorded_cmds:
        assert "-pix_fmt" in cmd and "yuv420p" in cmd
        assert "-movflags" in cmd and "+faststart" in cmd
        assert "-c:a" in cmd and "aac" in cmd


def test_compress_and_rescale_cleans_temp_file_on_failure_and_handles_missing_ffmpeg(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    (input_dir / "clip.mp4").write_bytes(b"src")

    monkeypatch.setattr(videos_mod, "get_video_fps", lambda _p: 24.0)
    monkeypatch.setattr(videos_mod, "_probe_video_duration_ms", lambda _p: None)

    def _failing_run(cmd, check, stdout, stderr, text, timeout=None):
        _ = check, stdout, stderr, text
        Path(cmd[-1]).write_bytes(b"partial-corrupt")
        raise subprocess.CalledProcessError(1, cmd, stderr="encoder failure")

    monkeypatch.setattr(videos_mod.subprocess, "run", _failing_run)
    result = videos_mod.compress_and_rescale_video(
        str(input_dir), str(output_dir), scale_factor=0.5, fps=24.0
    )
    assert result == {}
    assert list(output_dir.iterdir()) == []

    def _missing_ffmpeg(cmd, check, stdout, stderr, text, timeout=None):
        _ = cmd, check, stdout, stderr, text
        raise FileNotFoundError("ffmpeg not found")

    monkeypatch.setattr(videos_mod.subprocess, "run", _missing_ffmpeg)
    result_missing = videos_mod.compress_and_rescale_video(
        str(input_dir), str(output_dir), scale_factor=0.5, fps=24.0
    )
    assert result_missing == {}


def test_compress_and_rescale_override_can_explicitly_disable_folder_crop(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    clip = input_dir / "clip.mp4"
    clip.write_bytes(b"src")

    monkeypatch.setattr(videos_mod, "get_video_fps", lambda _p: 20.0)
    monkeypatch.setattr(videos_mod, "_probe_video_duration_ms", lambda _p: None)

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, check, stdout, stderr, text, timeout=None):
        _ = check, stdout, stderr, text
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(videos_mod.subprocess, "run", _fake_run)

    videos_mod.compress_and_rescale_video(
        str(input_dir),
        str(output_dir),
        scale_factor=0.5,
        fps=20.0,
        crop_x=10,
        crop_y=20,
        crop_width=100,
        crop_height=80,
        per_video_overrides={str(clip): {"crop_params": None}},
    )

    assert len(captured_cmds) == 1
    vf = captured_cmds[0][captured_cmds[0].index("-vf") + 1]
    assert "crop=" not in vf


def test_compress_and_rescale_passes_progress_flags_for_streaming_popen(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    (input_dir / "clip.mp4").write_bytes(b"src")

    monkeypatch.setattr(videos_mod, "get_video_fps", lambda _p: 10.0)
    monkeypatch.setattr(videos_mod, "_probe_video_duration_ms", lambda _p: 10000)

    seen_cmds: list[list[str]] = []

    class _FakePipe:
        def __init__(self, lines: list[str]) -> None:
            self.lines = list(lines)

        def readline(self):
            return self.lines.pop(0) if self.lines else ""

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _FakePipe(
                [
                    "out_time_us=5000000\n",
                    "out_time_ms=5000000\n",
                    "out_time=00:00:05.000000\n",
                    "progress=continue\n",
                ]
            )
            self.stderr = _FakePipe([])

        def poll(self):
            return None if self.stdout.lines else 0

        def communicate(self):
            return ("", "")

        def wait(self, timeout=None):
            _ = timeout
            return 0

        def terminate(self):
            return None

        def kill(self):
            return None

    def _fake_popen(cmd, stdout=None, stderr=None, text=None, bufsize=None):
        _ = stdout, stderr, text, bufsize
        seen_cmds.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(videos_mod, "_resolve_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(videos_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        videos_mod.select,
        "select",
        lambda readable, _w, _e, _t: (
            [s for s in readable if getattr(s, "lines", None)],
            [],
            [],
        ),
    )

    events: list[tuple[int, int, str]] = []
    videos_mod.compress_and_rescale_video(
        str(input_dir),
        str(output_dir),
        scale_factor=0.5,
        fps=10.0,
        cancel_callback=lambda: False,
        progress_callback=lambda cur, tot, msg: events.append((cur, tot, msg)),
    )

    assert seen_cmds
    assert "-progress" in seen_cmds[0]
    assert "pipe:1" in seen_cmds[0]
    assert "-nostats" in seen_cmds[0]
    assert any(cur == 50 and tot == 100 for cur, tot, _ in events)


def test_video_helper_validations(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError):
        videos_mod.frame_to_timestamp([0, 1], 0.0)
    with pytest.raises(ValueError):
        videos_mod.compress_and_rescale_video(str(tmp_path), str(tmp_path), 0.0)

    # extract_frames_with_opencv should still extract when CAP_PROP_FRAME_COUNT == 0
    fake_video = tmp_path / "vfr.mp4"
    fake_video.write_bytes(b"fake")
    out_dir = tmp_path / "frames"

    class _ZeroCountCap:
        def __init__(self) -> None:
            self._frames = [np.zeros((8, 8, 3), dtype=np.uint8)]

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            return 0.0

        def read(self):
            if self._frames:
                return True, self._frames.pop(0)
            return False, None

        def release(self) -> None:
            return None

    monkeypatch.setattr(videos_mod.cv2, "VideoCapture", lambda _p: _ZeroCountCap())
    videos_mod.extract_frames_with_opencv(str(fake_video), output_dir=str(out_dir))
    assert (out_dir / "000000000.jpg").is_file()


def test_save_processing_summary_matches_non_mp4_overrides(
    tmp_path: Path, monkeypatch
) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_video = out_dir / "trial_fix.mp4"
    out_video.write_bytes(b"fake")
    monkeypatch.setattr(
        "annolid.utils.video_processing_reports.collect_video_metadata_for_paths",
        lambda _folder, video_paths=None: [
            {
                "video_name": "trial_fix.mp4",
                "width": 320,
                "height": 240,
                "fps": 15.0,
                "frame_count": 30,
                "codec": 0.0,
            }
        ],
    )

    save_processing_summary(
        str(out_dir),
        video_paths=[str(out_video)],
        scale_factor=0.5,
        per_video_overrides={
            "/data/raw/trial.avi": {
                "scale_factor": 0.25,
                "fps": 10.0,
                "apply_denoise": True,
                "auto_contrast": False,
                "auto_contrast_strength": 1.0,
                "crop_params": None,
            }
        },
    )

    md_text = (out_dir / "trial_fix.md").read_text(encoding="utf-8")
    assert "Per-video review selection: yes" in md_text
    assert "Effective Scale Factor: 0.25" in md_text


def test_video_rescale_worker_skips_summary_when_all_videos_fail(
    tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "unrelated.mp4").write_bytes(b"keep")

    monkeypatch.setattr(
        "annolid.gui.widgets.video_rescale_worker.compress_and_rescale_video",
        lambda *a, **k: {},
    )
    summary_called = False

    def _fail_if_called(*a, **k):
        nonlocal summary_called
        summary_called = True

    monkeypatch.setattr(
        "annolid.gui.widgets.video_rescale_worker.save_processing_summary",
        _fail_if_called,
    )

    job = VideoRescaleJob(
        selected_videos=[str(video)],
        input_mode="single video",
        input_source=str(video),
        input_folder=str(tmp_path),
        output_folder=str(out_dir),
        scale_factor=0.5,
        fps=15.0,
        collect_only=False,
        rescale=True,
        apply_denoise=False,
        auto_contrast=False,
        auto_contrast_strength=1.0,
        crop_params=None,
    )
    worker = VideoRescaleWorker(job)
    results: list[dict] = []
    worker.finished.connect(results.append)
    worker.run()

    assert summary_called is False
    assert results and results[0]["failed_count"] == 1
    assert "failed" in results[0]["summary"].lower()


@pytest.mark.anyio
async def test_function_ffmpeg_preserves_zero_contrast_and_validates_bounds(
    tmp_path: Path, monkeypatch
) -> None:
    tool = VideoFFmpegProcessTool(allowed_dir=tmp_path, allowed_read_roots=[tmp_path])
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    monkeypatch.setattr("annolid.core.media.video.get_video_fps", lambda _p: 30.0)

    captured: dict[str, object] = {}

    def _fake_compress(
        input_folder,
        output_folder,
        scale_factor,
        fps=None,
        apply_denoise=False,
        auto_contrast=False,
        auto_contrast_strength=1.0,
        crop_x=None,
        crop_y=None,
        crop_width=None,
        crop_height=None,
    ):
        _ = input_folder, fps, apply_denoise, auto_contrast
        _ = crop_x, crop_y, crop_width, crop_height
        captured["scale_factor"] = scale_factor
        captured["contrast_strength"] = auto_contrast_strength
        out = Path(output_folder) / "clip.mp4"
        out.write_bytes(b"ok")
        return {"clip.mp4": "ffmpeg ..."}

    monkeypatch.setattr(
        "annolid.utils.videos.compress_and_rescale_video", _fake_compress
    )

    ok_res = json.loads(
        await tool.execute(
            path=str(video),
            action="auto_contrast",
            contrast_strength=0.0,
            overwrite=True,
        )
    )
    assert ok_res["success"] is True
    assert captured["contrast_strength"] == 0.0

    bad_scale = json.loads(
        await tool.execute(path=str(video), scale_factor=0.0, overwrite=True)
    )
    assert "error" in bad_scale

    bad_action = json.loads(
        await tool.execute(path=str(video), action="nonexistent", overwrite=True)
    )
    assert "error" in bad_action


# ---------------------------------------------------------------------------
# 2. Downsample & Batch Review GUI regressions
# ---------------------------------------------------------------------------


def test_settings_widget_initial_state_and_validation() -> None:
    _ensure_qapp()
    widget = VideoProcessingSettingsWidget()

    assert widget.scale_factor_slider.value() == 50
    assert widget.scale_factor_text.text() == "0.5"
    assert widget.fps_text.text() == ""
    assert widget.fps_text.isEnabled() is False
    assert widget.override_fps_checkbox.isChecked() is False

    widget.scale_factor_text.setText("0.0")
    assert widget.collect_settings() is None


def test_downsample_dialog_crop_checkbox_enables_crop_fields() -> None:
    _ensure_qapp()
    dialog = VideoRescaleWidget()

    assert dialog.crop_x_text.isEnabled() is False
    dialog.crop_checkbox.setChecked(True)
    assert dialog.crop_x_text.isEnabled() is True
    assert dialog.crop_y_text.isEnabled() is True
    assert dialog.crop_width_text.isEnabled() is True
    assert dialog.crop_height_text.isEnabled() is True


def test_batch_review_dialog_sliders_sync_text_fields() -> None:
    _ensure_qapp()
    dialog = VideoBatchReviewDialog(
        video_paths=["/tmp/a.mp4"],
        default_settings={
            "scale_factor": 0.5,
            "fps": None,
            "apply_denoise": False,
            "auto_contrast": True,
            "auto_contrast_strength": 1.0,
            "crop_params": None,
        },
    )

    dialog.scale_factor_slider.setValue(30)
    assert dialog.scale_factor_text.text() == "0.3"
    dialog.auto_contrast_strength_slider.setValue(150)
    assert dialog.auto_contrast_strength_text.text() == "1.50"


# ---------------------------------------------------------------------------
# 3. Zones, Dock Lifecycle, & Zone Analytics regressions
# ---------------------------------------------------------------------------


class _FakeZoneCanvas(QtCore.QObject):
    newShape = QtCore.Signal()
    selectionChanged = QtCore.Signal(list)
    shapeMoved = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.shapes: list = []
        self.pixmap = None
        self.selectedShapes: list = []

    def loadShapes(self, shapes, replace=True) -> None:
        if replace:
            self.shapes = list(shapes)
        else:
            self.shapes.extend(shapes)

    def selectShapes(self, shapes) -> None:
        self.selectedShapes = list(shapes)

    def setEditing(self, _value: bool) -> None:
        return None


class _FakeZoneWindow(QtWidgets.QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.canvas = _FakeZoneCanvas()
        self.video_file: str | None = None
        self.filename: str | None = None
        self.load_shapes_calls: list[tuple[list, bool]] = []

    def loadShapes(self, shapes, replace=True) -> None:
        self.load_shapes_calls.append((list(shapes), replace))
        self.canvas.loadShapes(shapes, replace=replace)


def test_zone_dock_clears_zone_defaults_when_hidden_and_restores_when_visible() -> None:
    _ensure_qapp()
    window = _FakeZoneWindow()
    dock = ZoneDockWidget(window)

    assert getattr(window, "_zone_authoring_defaults", None) is None

    dock._on_visibility_changed(True)
    # Without a pixmap refresh returns early; simulate a visible pixmap so defaults publish.
    window.canvas.pixmap = QtGui.QPixmap(64, 64)
    dock._on_visibility_changed(True)
    assert isinstance(getattr(window, "_zone_authoring_defaults", None), dict)

    dock._on_visibility_changed(False)
    assert getattr(window, "_zone_authoring_defaults", None) is None


def test_zone_panel_circle_area_source_switch_load_sync_and_policy_frame_validation(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    window = _FakeZoneWindow()
    vid_a = tmp_path / "video_a.mp4"
    vid_b = tmp_path / "video_b.mp4"
    window.video_file = str(vid_a)
    window.canvas.pixmap = QtGui.QPixmap(64, 64)

    panel = ZonePanelWidget(window)
    assert panel._zone_file_path == tmp_path / "video_a_zones.json"

    # Circle area calculation
    circle = Shape(label="circle_zone", shape_type="circle", flags={"zone": True})
    circle.addPoint(QtCore.QPointF(10.0, 10.0))
    circle.addPoint(QtCore.QPointF(20.0, 10.0))
    assert math.isclose(panel._shape_area(circle), math.pi * 100.0, rel_tol=1e-6)

    # Switching video updates default save targets
    window.video_file = str(vid_b)
    panel.refresh_from_current_canvas()
    assert panel._zone_file_path == tmp_path / "video_b_zones.json"

    # load_zone_file routes through owner loadShapes
    zone_json = tmp_path / "sample_zones.json"
    zone_json.write_text(
        json.dumps(
            {
                "version": "5.0.0",
                "flags": {},
                "shapes": [
                    {
                        "label": "left_zone",
                        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                        "shape_type": "polygon",
                        "flags": {"semantic_type": "zone"},
                    }
                ],
                "imagePath": "frame.png",
                "imageData": None,
                "imageHeight": 100,
                "imageWidth": 100,
            }
        ),
        encoding="utf-8",
    )
    panel.load_zone_file(str(zone_json), replace=True)
    assert len(window.load_shapes_calls) == 1

    # Reject inverted frame range in policy rule
    warnings_shown: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text: warnings_shown.append(f"{title}: {text}"),
    )
    panel.policy_instance_edit.setText("mouse_1")
    panel.policy_mode_combo.setCurrentText("deny")
    panel.policy_zones_edit.setText("left_zone")
    panel.policy_start_frame_spin.setValue(50)
    panel.policy_end_frame_spin.setValue(10)
    panel.add_zone_policy_rule()
    assert panel.policy_rule_table.rowCount() == 0
    assert warnings_shown


def test_zone_schema_recognizes_zone_flag_and_occupancy_policy_preserves_duplicates() -> (
    None
):
    spec = ZoneShapeSpec.from_shape_dict(
        {
            "label": "roi_a",
            "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "shape_type": "polygon",
            "flags": {"zone": True},
        }
    )
    assert spec.is_zone is True
    assert spec.compatibility_mode == "explicit"

    spec_1 = ZoneShapeSpec.from_shape_dict(
        {
            "label": "chamber",
            "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "shape_type": "polygon",
            "flags": {"semantic_type": "zone"},
        }
    )
    spec_2 = ZoneShapeSpec.from_shape_dict(
        {
            "label": "chamber",
            "points": [[20, 0], [30, 0], [30, 10], [20, 10]],
            "shape_type": "polygon",
            "flags": {"semantic_type": "zone"},
        }
    )
    col_map = zone_column_name_map([spec_1, spec_2])
    assert col_map["chamber"] == "chamber"
    assert col_map["chamber_2"] == "chamber_2"

    df = pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "cx": 5.0, "cy": 5.0},
            {"frame_number": 1, "instance_name": "m1", "cx": 25.0, "cy": 5.0},
        ]
    )
    enriched = ensure_zone_columns(df, [spec_1, spec_2])
    assert list(enriched["chamber"]) == [1, 0]
    assert list(enriched["chamber_2"]) == [0, 1]


def test_place_preference_dialog_validations_and_cv2_release(
    tmp_path: Path, monkeypatch
) -> None:
    _ensure_qapp()
    dialog = TrackingAnalyzerDialog()

    released = {"count": 0}

    class _FakeCV2Video:
        def __init__(self, _path: str) -> None:
            pass

        def get_fps(self) -> float:
            return 25.0

        def release(self) -> None:
            released["count"] += 1

    monkeypatch.setattr(
        "annolid.gui.widgets.place_preference_dialog.CV2Video", _FakeCV2Video
    )
    video_file = tmp_path / "session.mp4"
    video_file.write_bytes(b"fake")
    fps, _ = dialog.extract_fps_and_find_zone_file(str(video_file))
    assert fps == 25.0
    assert released["count"] == 1

    # Invalid FPS rejected cleanly
    dialog.video_path_edit.setText(str(video_file))
    dialog.fps_edit.setText("-5")
    with pytest.raises(ValueError, match="FPS"):
        dialog._build_export_job(export_method_name="save_zone_metrics_to_csv")

    # Invalid latency reference frame shows warning instead of uncaught ValueError
    warnings_seen: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, _t, msg: warnings_seen.append(str(msg)),
    )
    dialog.fps_edit.setText("25")
    dialog.latency_reference_edit.setText("not_an_int")
    dialog.export_social_summary()
    assert warnings_seen and "integer" in warnings_seen[0].lower()


def test_tracking_results_analyzer_derived_paths_and_zone_priority(
    tmp_path: Path, monkeypatch
) -> None:
    parent_dir = tmp_path / "exp_tracking_batch"
    parent_dir.mkdir()
    video_path = parent_dir / "session.mp4"
    video_path.write_bytes(b"fake")

    # Place both an ordinary frame JSON with a zone and a dedicated *_zones.json.
    (parent_dir / "a_000000000.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "fallback_zone",
                        "points": [[0, 0], [5, 0], [5, 5], [0, 5]],
                        "shape_type": "polygon",
                        "flags": {"semantic_type": "zone"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    preferred_zone_file = parent_dir / "session_zones.json"
    preferred_zone_file.write_text(
        json.dumps(
            {
                "shapes": [
                    {
                        "label": "primary_zone",
                        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                        "shape_type": "polygon",
                        "flags": {"semantic_type": "zone"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    analyzer = analyzer_mod.TrackingResultsAnalyzer(video_path, fps=30.0)
    assert analyzer.zone_file == preferred_zone_file

    derived = analyzer._derived_output_csv("_zone_metrics")
    assert derived.parent == parent_dir
    assert derived.name == "session_zone_metrics.csv"

    monkeypatch.setattr(analyzer_mod, "plt", None)
    with pytest.raises(RuntimeError, match="matplotlib"):
        analyzer.plot_time_in_zones("mouse_1")


# ---------------------------------------------------------------------------
# 4. Postprocessing, QC, TIFF, Polygons, Batch, & Segment Editor regressions
# ---------------------------------------------------------------------------


def test_summarize_tracking_gaps_excludes_zone_shapes(tmp_path: Path) -> None:
    video_path = tmp_path / "trial.mp4"
    json_dir = tmp_path / "trial"
    json_dir.mkdir()
    for frame_idx in (0, 1, 2):
        shapes = [
            {
                "label": "left_zone",
                "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                "shape_type": "polygon",
                "flags": {"semantic_type": "zone"},
            }
        ]
        if frame_idx != 1:
            shapes.append(
                {
                    "label": "mouse_1",
                    "points": [[1, 1], [5, 1], [5, 5], [1, 5]],
                    "shape_type": "polygon",
                    "flags": {},
                }
            )
        (json_dir / f"trial_{frame_idx:09d}.json").write_text(
            json.dumps({"shapes": shapes}), encoding="utf-8"
        )

    summary = tracking_reports.summarize_tracking_gaps(video_path, fps=10.0)
    names = [inst["instance"] for inst in summary["instances"]]
    assert names == ["mouse_1"]
    assert summary["instances"][0]["missing_frames"] == 1


def test_timestamp_annotator_returns_counts_and_skips_empty_timestamps(
    tmp_path: Path, monkeypatch
) -> None:
    v1 = tmp_path / "trial_1.mp4"
    v1.write_bytes(b"fake")
    csv1 = tmp_path / "trial_1_tracking.csv"
    csv_unmatched = tmp_path / "other_tracking.csv"
    pd.DataFrame([{"frame_number": 0, "instance_name": "m1"}]).to_csv(csv1, index=False)
    pd.DataFrame([{"frame_number": 0, "instance_name": "m1"}]).to_csv(
        csv_unmatched, index=False
    )

    monkeypatch.setattr(vta_mod, "extract_frame_timestamps", lambda *_a, **_k: [])
    stats = vta_mod.process_directory(tmp_path)
    assert stats == {
        "videos_found": 1,
        "csvs_found": 2,
        "updated": 0,
        "skipped": 1,
        "unmatched": 1,
    }
    assert "real_timestamp_sec" not in pd.read_csv(csv1).columns


def test_quality_control_no_orphan_png_and_cleanup_on_early_exit(
    tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake")
    csv_path = tmp_path / "clip_tracking.csv"
    pd.DataFrame(
        [
            {
                "frame_number": 0,
                "instance_name": "mouse",
                "x1": 1.0,
                "y1": 1.0,
                "x2": 10.0,
                "y2": 10.0,
                "class_score": 0.0001,  # below threshold -> no predictions
                "segmentation": "",
            },
            {
                "frame_number": 1,
                "instance_name": "mouse",
                "x1": 1.0,
                "y1": 1.0,
                "x2": 10.0,
                "y2": 10.0,
                "class_score": 0.9,
                "segmentation": "",
            },
        ]
    ).to_csv(csv_path, index=False)

    released = {"count": 0}

    class _FakeCap:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 32.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 32.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 2.0
            return 0.0

        def set(self, _prop: int, _val: float) -> bool:
            return True

        def read(self):
            return True, np.zeros((32, 32, 3), dtype=np.uint8)

        def release(self) -> None:
            released["count"] += 1

    monkeypatch.setattr(
        "annolid.postprocessing.quality_control.cv2.VideoCapture", lambda _p: _FakeCap()
    )
    out_dir = tmp_path / "export"
    tr = TracksResults(str(video), str(csv_path))
    gen = tr.to_labelme_json(str(out_dir), skip_frames=1)
    first_progress, first_msg = next(gen)
    assert first_msg == "No predictions"
    assert 0.0 <= first_progress <= 99.0
    assert not (out_dir / "clip_000000000.png").exists()
    gen.close()
    assert released["count"] == 1

    empty_tr = TracksResults()
    assert empty_tr.fill_missing_instances("mouse") is None
    assert empty_tr.get_labels() == []


def test_tiff2video_handles_uint16_and_empty_folder(tmp_path: Path) -> None:
    u16 = np.linspace(0, 65535, 64, dtype=np.uint16).reshape(8, 8)
    out = tiff2video_mod.scale_with_contrast(u16)
    assert out.dtype == np.uint8
    assert out.shape == (8, 8, 3)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No TIFF"):
        tiff2video_mod.main(str(empty_dir), str(tmp_path / "out.mp4"))


def test_resample_polygon_edge_cases() -> None:
    assert resample_polygon([[0, 0], [10, 0], [10, 10]], 0) == []
    assert resample_polygon([[5.0, 6.0]], 3) == [[5.0, 6.0], [5.0, 6.0], [5.0, 6.0]]
    assert resample_polygon([[2.0, 2.0], [2.0, 2.0]], 2) == [[2.0, 2.0], [2.0, 2.0]]
    pts = resample_polygon([[0, 0], [10, 0], [10, 10], [0, 10]], 4)
    assert len(pts) == 4


def test_batch_processing_errors_and_fill_missing_predictions(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_videos(str(tmp_path), "*.mp4")
    with pytest.raises(FileNotFoundError):
        get_tracking_csvs(str(tmp_path), "*.csv")

    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["frame_number", "instance_name", "cx", "cy"]).to_csv(
        empty_csv, index=False
    )
    assert fill_missing_predictions(empty_csv).empty

    csv_path = tmp_path / "tracks.csv"
    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "m1", "cx": 1.0, "cy": 1.0},
            {"frame_number": 0, "instance_name": "m2", "cx": 5.0, "cy": 5.0},
            {"frame_number": 1, "instance_name": "m1", "cx": 2.0, "cy": 2.0},
            {"frame_number": 2, "instance_name": "m1", "cx": 3.0, "cy": 3.0},
            {"frame_number": 2, "instance_name": "m2", "cx": 7.0, "cy": 7.0},
        ]
    ).to_csv(csv_path, index=False)
    filled = fill_missing_predictions(csv_path, moving_window=1)
    m2_f1 = filled[(filled["frame_number"] == 1) & (filled["instance_name"] == "m2")]
    assert len(m2_f1) == 1
    assert float(m2_f1.iloc[0]["cx"]) == 7.0


def test_tracking_segment_supports_annotation_store_and_valid_html(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    video_path = tmp_path / "trial.mp4"
    video_path.write_bytes(b"fake")
    frame_dir = tmp_path / "trial"
    frame_dir.mkdir()

    seg = TrackingSegment(
        video_path=video_path,
        fps=30.0,
        annotated_frame=5,
        segment_start_frame=5,
        segment_end_frame=35,
    )
    assert seg.is_annotation_valid() is False

    store = AnnotationStore.for_frame_path(seg.annotation_json_path)
    store.put_frame(5, {"frame": 5, "shapes": [{"label": "mouse_1"}]})
    assert seg.is_annotation_valid() is True

    dialog = SegmentEditorDialog(
        active_video_path=video_path,
        active_video_fps=30.0,
        active_video_total_frames=100,
        current_annolid_frame=0,
    )
    assert dialog._validate_annotation_json(5) is True
    assert dialog._validate_annotation_json(9) is False
    assert "<font color='red'>" in dialog.annotation_status_label.text()
    assert "< font" not in dialog.annotation_status_label.text()


# ---------------------------------------------------------------------------
# 5. Audio fallback & real FFmpeg/ffprobe/video-writer end-to-end regressions
# ---------------------------------------------------------------------------


def test_compress_and_rescale_audio_fallback_from_missing_aac_to_copy_and_no_audio(
    tmp_path: Path, monkeypatch
) -> None:
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    (input_dir / "clip.mp4").write_bytes(b"src")

    monkeypatch.setattr(videos_mod, "get_video_fps", lambda _p: 20.0)
    monkeypatch.setattr(videos_mod, "_probe_video_duration_ms", lambda _p: None)

    # Case A: missing AAC encoder falls back to -c:a copy on the same video encoder.
    seen_copy_cmds: list[list[str]] = []

    def _missing_aac_then_copy_ok(cmd, check, stdout, stderr, text, timeout=None):
        _ = check, stdout, stderr, text
        seen_copy_cmds.append(list(cmd))
        if "aac" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="Unknown encoder 'aac'")
        Path(cmd[-1]).write_bytes(b"ok-copy")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(videos_mod.subprocess, "run", _missing_aac_then_copy_ok)
    log_copy = videos_mod.compress_and_rescale_video(
        str(input_dir), str(output_dir), scale_factor=0.5, fps=20.0
    )
    assert "clip.mp4" in log_copy
    assert len(seen_copy_cmds) == 2
    assert "-c:a" in seen_copy_cmds[1] and "copy" in seen_copy_cmds[1]
    assert "h264_videotoolbox" in seen_copy_cmds[1]

    # Case B: missing AAC and incompatible audio copy falls back to -an with warning.
    seen_an_cmds: list[list[str]] = []
    warnings_logged: list[str] = []

    def _missing_aac_and_bad_copy(cmd, check, stdout, stderr, text, timeout=None):
        _ = check, stdout, stderr, text
        seen_an_cmds.append(list(cmd))
        if "aac" in cmd:
            raise subprocess.CalledProcessError(1, cmd, stderr="Unknown encoder 'aac'")
        if "copy" in cmd:
            raise subprocess.CalledProcessError(
                1,
                cmd,
                stderr="Could not find tag for codec pcm_s16le in stream #1, codec not currently supported in container",
            )
        Path(cmd[-1]).write_bytes(b"ok-no-audio")
        return subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(videos_mod.subprocess, "run", _missing_aac_and_bad_copy)
    monkeypatch.setattr(
        videos_mod.logger,
        "warning",
        lambda msg, *args, **_k: warnings_logged.append(msg % args if args else msg),
    )
    out_dir_b = tmp_path / "out_b"
    log_an = videos_mod.compress_and_rescale_video(
        str(input_dir), str(out_dir_b), scale_factor=0.5, fps=20.0
    )
    assert "clip.mp4" in log_an
    assert len(seen_an_cmds) == 3
    assert "-an" in seen_an_cmds[2]
    assert any("without audio" in entry.lower() for entry in warnings_logged)


def _write_synthetic_mp4(
    path: Path,
    *,
    frames: int = 16,
    width: int = 64,
    height: int = 48,
    fps: float = 16.0,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    try:
        for idx in range(frames):
            frame = np.full((height, width, 3), (idx * 10) % 255, dtype=np.uint8)
            cv2.rectangle(frame, (4, 4), (width - 5, height - 5), (20, 180, 220), 1)
            writer.write(frame)
    finally:
        writer.release()


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None, reason="ffmpeg binary not available"
)
def test_real_ffmpeg_end_to_end_downsample_and_streaming_progress(
    tmp_path: Path,
) -> None:
    input_dir = tmp_path / "raw"
    output_dir = tmp_path / "downsampled"
    input_dir.mkdir()
    src_video = input_dir / "synthetic.mp4"
    _write_synthetic_mp4(src_video, frames=16, width=64, height=48, fps=16.0)

    events: list[tuple[int, int, str]] = []
    command_log = videos_mod.compress_and_rescale_video(
        str(input_dir),
        str(output_dir),
        scale_factor=0.5,
        fps=8.0,
        apply_denoise=True,
        auto_contrast=True,
        auto_contrast_strength=1.2,
        crop_x=4,
        crop_y=4,
        crop_width=40,
        crop_height=32,
        cancel_callback=lambda: False,
        progress_callback=lambda cur, tot, msg: events.append((cur, tot, msg)),
    )

    assert "synthetic_fix.mp4" in command_log
    out_video = output_dir / "synthetic_fix.mp4"
    assert out_video.is_file()
    # No stray temporary files should remain after atomic publish.
    assert [p.name for p in output_dir.iterdir()] == ["synthetic_fix.mp4"]

    cap = cv2.VideoCapture(str(out_video))
    try:
        assert cap.isOpened()
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 20
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 16
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 6
    finally:
        cap.release()

    assert events and events[0][2] == "Starting" and events[-1][2] == "Complete"
    assert all(0 <= cur <= max(tot, 1) for cur, tot, _ in events)


@pytest.mark.skipif(
    shutil.which("ffprobe") is None, reason="ffprobe binary not available"
)
def test_real_ffprobe_extract_frame_timestamps_and_annotate_csv(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "trial.mp4"
    _write_synthetic_mp4(video_path, frames=8, width=32, height=24, fps=8.0)

    timestamps = vta_mod.extract_frame_timestamps(video_path)
    assert len(timestamps) == 8
    assert all(math.isfinite(ts) for ts in timestamps)
    assert timestamps == sorted(timestamps)

    csv_path = tmp_path / "trial_tracking.csv"
    pd.DataFrame(
        [
            {"frame_number": 0, "instance_name": "mouse_1", "cx": 10.0, "cy": 10.0},
            {"frame_number": 4, "instance_name": "mouse_1", "cx": 12.0, "cy": 11.0},
        ]
    ).to_csv(csv_path, index=False)

    stats = vta_mod.process_directory(tmp_path)
    assert stats["updated"] == 1
    annotated = pd.read_csv(csv_path)
    assert "real_timestamp_sec" in annotated.columns
    assert (
        annotated.loc[1, "real_timestamp_sec"] > annotated.loc[0, "real_timestamp_sec"]
    )


def test_tiff2video_and_pose_video_renderer_real_end_to_end(tmp_path: Path) -> None:
    from annolid.annotation.pose_interop.model import (
        PoseDataset,
        PoseFrame,
        PoseInstance,
        PosePoint,
    )
    from annolid.postprocessing.pose_video_renderer import (
        PoseVideoRenderConfig,
        render_pose_video,
    )

    tiff_dir = tmp_path / "tiffs"
    tiff_dir.mkdir()
    for idx in range(3):
        img_u16 = np.full((32, 40), 1000 + idx * 10000, dtype=np.uint16)
        img_u16[8:24, 10:30] = 50000
        assert cv2.imwrite(str(tiff_dir / f"frame_{idx:03d}.tif"), img_u16)

    video_out = tmp_path / "from_tiffs.mp4"
    tiff2video_mod.main(str(tiff_dir), str(video_out), fps=10.0)
    assert video_out.is_file()
    assert not any(p.name.endswith(".tmp.mp4") for p in tmp_path.iterdir())

    dataset = PoseDataset(
        frames=[
            PoseFrame(
                frame_index=0,
                instances=[
                    PoseInstance(
                        instance_name="mouse_1",
                        keypoints={
                            "nose": PosePoint(x=12.0, y=12.0, visibility=2, score=0.95),
                            "tail": PosePoint(x=24.0, y=16.0, visibility=2, score=0.9),
                        },
                    )
                ],
            )
        ]
    )
    pose_out = tmp_path / "rendered_pose.mp4"
    result = render_pose_video(
        video_out,
        dataset,
        pose_out,
        config=PoseVideoRenderConfig(trail_length=2, fps=10.0),
    )
    assert result.frames_rendered == 3
    assert result.frames_with_pose == 1
    assert pose_out.is_file()
    assert not any(".tmp" in p.name for p in tmp_path.iterdir())
