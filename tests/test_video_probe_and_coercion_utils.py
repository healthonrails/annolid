"""Tests for shared numeric/timestamp coercion helpers and OpenCV video probing/seeking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from annolid.utils.coerce import safe_float, safe_int, utc_now_iso
from annolid.utils.video_probe import (
    VideoMetadata,
    open_video_capture,
    probe_capture_metadata,
    probe_video_metadata,
    seek_capture_frame,
)


def _write_synthetic_mp4(
    path: Path,
    *,
    num_frames: int = 12,
    width: int = 64,
    height: int = 48,
    fps: float = 24.0,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    assert writer.isOpened(), f"Could not create synthetic video at {path}"
    try:
        for idx in range(num_frames):
            frame = np.full(
                (height, width, 3), fill_value=(idx * 17) % 255, dtype=np.uint8
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_safe_float_handles_edge_cases_booleans_and_bounds() -> None:
    assert safe_float("3.25") == pytest.approx(3.25)
    assert safe_float("  -0.5  ") == pytest.approx(-0.5)
    assert safe_float(7) == 7.0
    assert safe_float(None) is None
    assert safe_float("") is None
    assert safe_float("   ") is None
    assert safe_float("N/A") is None
    assert safe_float("n/a", 1.5) == 1.5
    assert safe_float(True) is None
    assert safe_float(False, -1.0) == -1.0
    assert safe_float(True, reject_bool=False) == 1.0
    assert safe_float(float("nan"), 0.0) == 0.0
    assert safe_float(float("inf")) is None
    assert safe_float("inf", finite_only=False) == float("inf")
    assert safe_float(12.0, min_value=0.0, max_value=5.0) == 5.0
    assert safe_float(-3.0, min_value=0.0, max_value=5.0) == 0.0


def test_safe_int_handles_strict_vs_float_strings_and_bounds() -> None:
    assert safe_int("42") == 42
    assert safe_int(" -7 ") == -7
    assert safe_int(3.9) == 3
    assert safe_int(None) is None
    assert safe_int("") is None
    assert safe_int("N/A", 9) == 9
    assert safe_int(True) is None
    assert safe_int(True, reject_bool=False) == 1
    assert safe_int(float("nan"), 0) == 0
    assert safe_int(float("inf"), 0) == 0
    # Strict integer parsing rejects fractional strings unless opted in.
    assert safe_int("12.0") is None
    assert safe_int("12.0", allow_float_str=True) == 12
    assert safe_int("12.9", allow_float_str=True) == 12
    assert safe_int("nan", allow_float_str=True) is None
    assert safe_int(25, min_value=0, max_value=10) == 10
    assert safe_int(-4, min_value=0, max_value=10) == 0


def test_utc_now_iso_returns_valid_utc_timestamps() -> None:
    full_ts = utc_now_iso()
    sec_ts = utc_now_iso(timespec="seconds")

    parsed_full = datetime.fromisoformat(full_ts)
    parsed_sec = datetime.fromisoformat(sec_ts)
    assert parsed_full.tzinfo is not None
    assert parsed_sec.tzinfo is not None
    assert parsed_sec.microsecond == 0
    assert sec_ts.endswith("+00:00")


def test_open_video_capture_releases_handle_on_success_error_and_unopened() -> None:
    released: list[str] = []

    class _FakeCap:
        def __init__(self, *, opened: bool) -> None:
            self._opened = opened

        def isOpened(self) -> bool:
            return self._opened

        def release(self) -> None:
            released.append("released")

    fake_cv2_open = SimpleNamespace(VideoCapture=lambda _src: _FakeCap(opened=True))
    with open_video_capture("clip.mp4", cv2_module=fake_cv2_open) as cap:
        assert cap is not None
    assert len(released) == 1

    with pytest.raises(ValueError, match="boom"):
        with open_video_capture("clip.mp4", cv2_module=fake_cv2_open):
            raise ValueError("boom")
    assert len(released) == 2

    fake_cv2_closed = SimpleNamespace(VideoCapture=lambda _src: _FakeCap(opened=False))
    with open_video_capture(
        "missing.mp4", raise_on_error=False, cv2_module=fake_cv2_closed
    ) as cap:
        assert cap is None
    assert len(released) == 3

    with pytest.raises(RuntimeError, match="Unable to open video file"):
        with open_video_capture("missing.mp4", cv2_module=fake_cv2_closed):
            pass
    assert len(released) == 4


def test_probe_video_metadata_and_capture_metadata_handle_real_and_broken_streams(
    tmp_path: Path,
) -> None:
    video_path = _write_synthetic_mp4(
        tmp_path / "sample.mp4", num_frames=10, width=80, height=60, fps=20.0
    )
    meta = probe_video_metadata(video_path)
    assert isinstance(meta, VideoMetadata)
    assert meta.width == 80
    assert meta.height == 60
    assert meta.frame_count == 10
    assert meta.fps == pytest.approx(20.0, rel=0.05)
    assert meta.duration_sec == pytest.approx(0.5, rel=0.05)
    assert meta.duration_ms == 500

    assert probe_video_metadata(tmp_path / "does_not_exist.mp4") is None

    # Invalid/NaN FPS falls back to default_fps cleanly.
    fake_cv2 = SimpleNamespace(
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_FOURCC=6,
    )
    fake_cap = SimpleNamespace(
        get=lambda prop: {
            3: 640.0,
            4: 480.0,
            7: 120.0,
            5: float("nan"),
            6: 1234,
        }[prop]
    )
    sanitized = probe_capture_metadata(
        fake_cap, "stub.mp4", default_fps=30.0, cv2_module=fake_cv2
    )
    assert sanitized.width == 640
    assert sanitized.height == 480
    assert sanitized.frame_count == 120
    assert sanitized.fps == 30.0
    assert sanitized.codec == 1234


def test_seek_capture_frame_handles_exact_short_and_overshoot_seeks() -> None:
    fake_cv2 = SimpleNamespace(CAP_PROP_POS_FRAMES=1)

    class _ExactCap:
        def __init__(self) -> None:
            self.pos = 0

        def set(self, _prop, val) -> bool:
            self.pos = int(val)
            return True

        def get(self, _prop) -> float:
            return float(self.pos)

        def grab(self) -> bool:
            self.pos += 1
            return True

    exact = _ExactCap()
    assert seek_capture_frame(exact, 7, cv2_module=fake_cv2) is True
    assert exact.pos == 7

    class _KeyframeLagCap(_ExactCap):
        def set(self, _prop, val) -> bool:
            # Lands 3 frames earlier (e.g. previous keyframe).
            self.pos = max(0, int(val) - 3)
            return True

    lagging = _KeyframeLagCap()
    assert seek_capture_frame(lagging, 10, cv2_module=fake_cv2) is True
    assert lagging.pos == 10

    class _OvershootCap(_ExactCap):
        def set(self, _prop, val) -> bool:
            if int(val) == 0:
                self.pos = 0
                return True
            self.pos = int(val) + 5
            return True

    overshoot = _OvershootCap()
    assert seek_capture_frame(overshoot, 6, cv2_module=fake_cv2) is True
    assert overshoot.pos == 6


def test_migrated_helpers_preserve_module_contracts(tmp_path: Path) -> None:
    from annolid.colab.models import utc_now_iso as colab_utc_now_iso
    from annolid.core.agent.gui_backend.tool_handlers_video_workflow import (
        _video_fps_and_total_frames,
    )
    from annolid.postprocessing.track_qc_checks import (
        safe_float as qc_safe_float,
        safe_int as qc_safe_int,
    )
    from annolid.segmentation.yolos import InferenceProcessor
    from annolid.services.training_monitor import (
        safe_float as tm_safe_float,
        safe_int as tm_safe_int,
    )
    from annolid.sim2real.models import utc_now_iso as sim2real_utc_now_iso

    assert datetime.fromisoformat(colab_utc_now_iso()).microsecond == 0
    assert datetime.fromisoformat(sim2real_utc_now_iso()).microsecond == 0
    assert qc_safe_float("2.5") == 2.5
    assert qc_safe_float(True) is None
    assert qc_safe_int("7.0") == 7
    assert tm_safe_float("1.25") == 1.25
    assert tm_safe_int("9.0") == 9

    vid = _write_synthetic_mp4(tmp_path / "probe_test.mp4", num_frames=8, fps=16.0)
    fps, total = _video_fps_and_total_frames(vid)
    assert fps == pytest.approx(16.0, rel=0.05)
    assert total == 8
    assert InferenceProcessor._probe_video_frame_count(str(vid)) == 8
