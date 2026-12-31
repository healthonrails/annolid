from __future__ import annotations

import asyncio
import json
import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.models_registry import (
    get_realtime_model_registry,
    is_realtime_compatible_model,
)
from annolid.gui.widgets.ai_chat_actions_mixin import AIChatActionsMixin
from annolid.gui.widgets.realtime_control_widget import RealtimeControlWidget
from annolid.gui.widgets.realtime_manager import RealtimeManager
from annolid.gui.workers import PerceptionProcessWorker, RealtimeSubscriberWorker
from annolid.hardware.bpod.bpod_interface import BpodStateMachine
from annolid.realtime.action import ActionProcess
from annolid.realtime.config import Config
from annolid.realtime.decision import DecisionProcess, TrialState
from annolid.realtime.perception import (
    AsyncRemoteVideoPlayer,
    CameraSource,
    DetectionSegmentRecorder,
    PerceptionProcess,
    RecordingStateManager,
    create_config_from_args,
)
from annolid.realtime.processing import (
    EyeBlinkClassifier,
    RealtimeBotReportThrottle,
    format_realtime_status_event,
)


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


# ---------------------------------------------------------------------------
# 1. Perception, Sources & DetectionSegmentRecorder fixes
# ---------------------------------------------------------------------------


def test_camera_source_expands_http_main_cgi_candidates() -> None:
    cfg = Config(camera_index="http://camera.local/img/main.cgi?next_file=main.htm")
    source = CameraSource(cfg, RecordingStateManager(cfg))

    candidates = source._build_camera_candidates()

    assert candidates[0] == "http://camera.local/img/main.cgi?next_file=main.htm"
    assert "http://camera.local/img/video.mjpeg" in candidates
    assert "http://camera.local/img/mjpeg.cgi" in candidates
    # Never fall back to local camera index 0 for explicit HTTP streams.
    assert 0 not in candidates


def test_async_remote_video_player_disconnect_from_listener_task_does_not_deadlock() -> (
    None
):
    async def _run() -> bool:
        cfg = Config(camera_index=0)
        player = AsyncRemoteVideoPlayer(cfg, RecordingStateManager(cfg))
        closed_flag = False

        class _FakeWriter:
            def close(self) -> None:
                nonlocal closed_flag
                closed_flag = True

            async def wait_closed(self) -> None:
                return None

        player.writer = _FakeWriter()  # type: ignore[assignment]
        player._is_active = True
        player.frame_queue.put_nowait(("dummy", 0.0))

        async def _self_disconnect() -> None:
            await player.disconnect()

        task = asyncio.create_task(_self_disconnect())
        player._listener_task = task
        await task
        return closed_flag and player.frame_queue.empty() and not player._is_active

    assert asyncio.run(_run()) is True


def test_perception_setup_skips_ultralytics_for_mediapipe(monkeypatch) -> None:
    cfg = Config(model_base_name="mediapipe_face", viewer_only=False)
    process = PerceptionProcess(cfg)
    original_publisher = process.publisher

    def _fail_ultralytics():
        raise AssertionError("Ultralytics should not be loaded for MediaPipe models")

    class _FakePub:
        def __init__(self) -> None:
            self.bound = False

        async def bind(self) -> None:
            self.bound = True

    class _FakeSource:
        async def connect(self, *, raise_on_failure: bool = True) -> bool:
            _ = raise_on_failure
            return True

    monkeypatch.setattr(
        "annolid.realtime.perception._load_ultralytics_yolo_class", _fail_ultralytics
    )
    fake_pub = _FakePub()
    process.publisher = fake_pub  # type: ignore[assignment]
    process.video_source = _FakeSource()  # type: ignore[assignment]

    try:
        asyncio.run(process.setup())
        assert fake_pub.bound is True
    finally:
        original_publisher.context.destroy(linger=0)


def test_perception_cli_supports_camera_id_and_mask_encoding() -> None:
    cfg = create_config_from_args(
        [
            "--camera-id",
            "arena_2",
            "--camera-index",
            "1",
            "--mask-encoding",
            "polygon",
            "--max-fps",
            "0",
        ]
    )
    assert cfg.camera_id == "arena_2"
    assert cfg.camera_index == 1
    assert cfg.mask_encoding == "polygon"
    assert cfg.max_fps >= 0.1


def test_detection_segment_recorder_no_duplicate_trigger_frame_and_clean_label_rename(
    monkeypatch, tmp_path: Path
) -> None:
    written_shapes: list[tuple[int, int]] = []

    class _CountingWriter:
        def __init__(self, path: str, _fourcc: int, _fps: float, size) -> None:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.size = size
            self.frames = 0
            self._open = True

        def isOpened(self) -> bool:  # noqa: N802
            return self._open

        def write(self, frame) -> None:
            h, w = frame.shape[:2]
            written_shapes.append((w, h))
            self.frames += 1
            self.path.write_bytes(f"frames={self.frames}".encode("utf-8"))

        def release(self) -> None:
            self._open = False

    monkeypatch.setattr("annolid.realtime.perception.cv2.VideoWriter", _CountingWriter)
    monkeypatch.setattr(
        "annolid.realtime.perception.cv2.VideoWriter_fourcc", lambda *_a: 0
    )

    cfg = Config(
        save_detection_segments=True,
        detection_segment_targets=["person", "animal"],
        detection_segment_output_dir=str(tmp_path),
        detection_segment_prebuffer_sec=1.0,
        detection_segment_postbuffer_sec=1.0,
        detection_segment_min_duration_sec=0.0,
        detection_segment_max_duration_sec=30.0,
        max_fps=10.0,
    )
    recorder = DetectionSegmentRecorder(cfg)
    frame_a = np.zeros((24, 32, 3), dtype=np.uint8)
    frame_resized = np.zeros((48, 64, 3), dtype=np.uint8)

    # 1 prebuffer frame + 1 trigger frame ("person") + 1 second class ("cat", different size)
    recorder.update(frame_a, 1.0, [])
    recorder.update(frame_a, 1.2, ["person"])
    recorder.update(frame_resized, 1.4, ["cat"])
    recorder.close()

    # Exact count: 1 prebuffer + 1 trigger + 1 follow-up = 3 frames (trigger not written twice!)
    assert len(written_shapes) == 3
    assert all(shape == (32, 24) for shape in written_shapes)

    saved = list(tmp_path.glob("segment_*.mp4"))
    assert len(saved) == 1
    assert saved[0].stem.endswith("_cat_person")
    assert "_person_cat_person" not in saved[0].stem


# ---------------------------------------------------------------------------
# 2. Processing helpers (Blink, Bot Throttle, Status Formatting)
# ---------------------------------------------------------------------------


def test_eye_blink_classifier_tracks_open_closed_blink_cycle() -> None:
    classifier = EyeBlinkClassifier(
        enabled=True, ear_threshold=0.21, min_consecutive_frames=2
    )

    def _make_face_detection(eye_open_height: float) -> dict:
        pts = [[0.0, 0.0, 1.0] for _ in range(478)]
        for idx_group in (
            EyeBlinkClassifier.RIGHT_EYE_IDX,
            EyeBlinkClassifier.LEFT_EYE_IDX,
        ):
            p1, p2, p3, p4, p5, p6 = idx_group
            pts[p1] = [0.0, 0.0, 1.0]
            pts[p4] = [10.0, 0.0, 1.0]
            pts[p2] = [3.0, eye_open_height / 2.0, 1.0]
            pts[p6] = [3.0, -eye_open_height / 2.0, 1.0]
            pts[p3] = [7.0, eye_open_height / 2.0, 1.0]
            pts[p5] = [7.0, -eye_open_height / 2.0, 1.0]
        return {
            "behavior": "face",
            "keypoints_pixels": pts,
            "keypoint_labels": [f"face_{i}" for i in range(478)],
            "metadata": {},
        }

    out1 = classifier.apply([_make_face_detection(4.0)])[0]
    assert out1["behavior"] == "eyes_open"

    out2 = classifier.apply([_make_face_detection(0.5)])[0]
    assert out2["behavior"] == "eyes_closed"

    out3 = classifier.apply([_make_face_detection(0.5)])[0]
    assert out3["behavior"] == "eyes_closed"

    out4 = classifier.apply([_make_face_detection(4.0)])[0]
    assert out4["behavior"] == "eye_blink"
    assert out4["metadata"]["blink_count"] == 1


def test_bot_report_throttle_and_status_formatter() -> None:
    throttle = RealtimeBotReportThrottle(dedup_window_sec=20.0)
    throttle.configure(
        enabled=True,
        interval_sec=5.0,
        watch_labels="mouse, person",
        email_report=True,
        email_to="lab@example.com",
        email_min_interval_sec=60.0,
    )
    dets = [{"behavior": "mouse_1"}, {"behavior": "car"}]
    matched = throttle.filter_detections(dets)
    assert len(matched) == 1
    assert throttle.should_send(10.0, matched) is True
    throttle.mark_sent(10.0, matched, email_requested=True)
    # Same signature suppressed within dedup window
    assert throttle.should_send(16.0, matched) is False
    # Allowed once dedup window expires
    assert throttle.should_send(31.0, matched) is True

    msg, telemetry = format_realtime_status_event(
        {
            "event": "performance_report",
            "camera_id": "cam_a",
            "current_fps": "24.50",
            "avg_latency_ms": "12.30",
            "total_detections": 9,
            "source_state": "USING_LOCAL",
            "recording_state": "RECORDING",
        }
    )
    assert "[cam_a]" in msg
    assert "24.50 FPS" in msg
    assert telemetry["fps"] == "24.50"
    assert telemetry["latency_ms"] == "12.30"
    assert telemetry["source_state"] == "USING_LOCAL"


# ---------------------------------------------------------------------------
# 3. Closed-loop Decision, Action & Bpod hardware fixes
# ---------------------------------------------------------------------------


def test_decision_process_nonblocking_fsm_and_filters() -> None:
    proc = DecisionProcess(
        "tcp://127.0.0.1:5555",
        "tcp://127.0.0.1:5556",
        trial_timeout_s=5.0,
        iti_duration_s=2.0,
        target_behavior="freezing",
        min_confidence=0.6,
        camera_id="arena_1",
        reward_delay_s=0.5,
    )
    sent_commands: list[dict] = []

    class _FakePush:
        closed = False

        async def send_json(self, cmd: dict) -> None:
            sent_commands.append(cmd)

        def setsockopt(self, *_a) -> None:
            return None

        def close(self, *_a) -> None:
            self.closed = True

    proc.action_push = _FakePush()  # type: ignore[assignment]
    t0 = proc.last_state_change

    try:
        # Advance past ITI -> AWAITING_BEHAVIOR
        asyncio.run(proc.process_state_logic(now=t0 + 2.5))
        assert proc.state == TrialState.AWAITING_BEHAVIOR
        assert proc.trials_started == 1

        # Low-confidence or wrong-camera detections are ignored
        assert (
            asyncio.run(
                proc.handle_detection(
                    {
                        "behavior": "freezing",
                        "confidence": 0.4,
                        "metadata": {"camera_id": "arena_1"},
                    },
                    now=t0 + 3.0,
                )
            )
            is False
        )
        assert (
            asyncio.run(
                proc.handle_detection(
                    {
                        "behavior": "freezing",
                        "confidence": 0.9,
                        "metadata": {"camera_id": "arena_2"},
                    },
                    now=t0 + 3.0,
                )
            )
            is False
        )

        # Matching detection triggers reward and transitions non-blockingly to REWARD_PENDING
        assert (
            asyncio.run(
                proc.handle_detection(
                    {
                        "behavior": "Freezing",
                        "confidence": 0.85,
                        "metadata": {"camera_id": "arena_1"},
                    },
                    now=t0 + 3.1,
                )
            )
            is True
        )
        assert proc.state == TrialState.REWARD_PENDING
        assert len(sent_commands) == 1
        assert sent_commands[0]["action"] == "trigger_reward_valve"

        # After reward delay elapses -> returns to ITI
        asyncio.run(proc.process_state_logic(now=t0 + 3.7))
        assert proc.state == TrialState.INTER_TRIAL_INTERVAL
    finally:
        asyncio.run(proc._cleanup())


def test_action_process_dry_run_and_custom_handler() -> None:
    proc = ActionProcess("tcp://127.0.0.1:5556", "/dev/null", dry_run=True)
    handled: list[dict] = []
    proc.register_action("pulse_led", handled.append)

    assert proc.dispatch_command({"action": "trigger_reward_valve"}) is True
    assert proc.dispatch_command({"action": "pulse_led", "ms": 20}) is True
    assert proc.dispatch_command({"action": "unknown_cmd"}) is False
    assert len(handled) == 1
    assert len(proc.executed_commands) == 2


def test_bpod_state_machine_timeout_softcode_and_disconnect_safety(
    monkeypatch,
) -> None:
    class _FakeSerial:
        def __init__(self, responses: list[bytes], *, fail_write: bool = False):
            self._responses = list(responses)
            self._fail_write = fail_write
            self.closed = False
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> None:
            if self._fail_write:
                raise OSError("serial write failed")
            self.writes.append(data)

        def read(self, size: int = 1) -> bytes:
            if not self._responses:
                return b""
            chunk = self._responses.pop(0)
            return chunk[:size]

        def reset_input_buffer(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(
        "annolid.hardware.bpod.bpod_interface.time.sleep", lambda _s: None
    )

    def _connect_with_fake(fake_conn: _FakeSerial) -> BpodStateMachine:
        monkeypatch.setattr(
            "annolid.hardware.bpod.bpod_interface.serial.Serial",
            lambda *_a, **_k: fake_conn,
        )
        machine = BpodStateMachine("/dev/ttyFake")
        machine.connect()
        return machine

    # 1. Empty response on handshake must raise TimeoutError (not silently pass!)
    bpod = _connect_with_fake(_FakeSerial([]))
    with pytest.raises(TimeoutError):
        bpod.handshake()

    # 2. Missing hardware_config raises clear RuntimeError
    with pytest.raises(RuntimeError, match="Hardware configuration"):
        bpod.override_digital_output(0, 1)

    # 3. Soft code before event in run_state_machine must not raise UnboundLocalError
    bpod = _connect_with_fake(
        _FakeSerial(
            [
                b"\x01",  # confirmation
                struct.pack("<Q", 100),  # trial_start_timestamp
                b"\x02",  # op_code = 2 (soft code first!)
                b"\x07",  # soft code value
                b"\x01",  # op_code = 1 (event)
                b"\x01",  # n_events = 1
                b"\xff",  # exit state 255
                struct.pack("<I", 42),  # live event timestamp
                struct.pack("<I", 10),  # cycles
                struct.pack("<Q", 200),  # trial_end_timestamp
            ]
        )
    )
    bpod.timestamp_transmission_scheme = 1
    start_ts, events, cycles, end_ts, _post = bpod.run_state_machine()
    assert start_ts == 100
    assert end_ts == 200
    assert cycles == 10
    assert events == [([255], [42])]

    # 4. disconnect() closes serial even when send_command("Z") fails
    flaky = _FakeSerial([], fail_write=True)
    bpod = _connect_with_fake(flaky)
    bpod.disconnect()
    assert flaky.closed is True
    with pytest.raises(RuntimeError, match="Not connected"):
        bpod.read_response(1)


# ---------------------------------------------------------------------------
# 4. Model registry & Qt worker fixes
# ---------------------------------------------------------------------------


def test_realtime_model_registry_excludes_non_realtime_trackers() -> None:
    models = get_realtime_model_registry()
    ids = {m.identifier for m in models}
    assert "yolo11n" in ids
    assert "mediapipe_face" in ids
    assert "sam_hq" not in ids
    assert "Cutie" not in ids
    assert "CoTracker" not in ids
    assert all(is_realtime_compatible_model(m) for m in models)


def test_perception_worker_early_stop_request_exits_cleanly() -> None:
    _ensure_qapp()
    worker = PerceptionProcessWorker(Config(viewer_only=True))
    stopped_called: list[bool] = []
    errors: list[str] = []
    worker.stopped.connect(lambda: stopped_called.append(True))
    worker.error.connect(errors.append)

    worker.request_stop()
    worker.run()

    assert stopped_called == [True]
    assert errors == []


def test_subscriber_worker_tolerates_corrupt_jpeg_bytes() -> None:
    _ensure_qapp()
    worker = RealtimeSubscriberWorker("tcp://127.0.0.1:5555")
    received: list[tuple] = []
    worker.frame_received.connect(
        lambda img, meta, dets: received.append((img, meta, dets))
    )

    worker._handle_detection(
        [
            b"detections",
            json.dumps(
                {
                    "behavior": "mouse",
                    "metadata": {"frame_index": 5, "camera_id": "cam_a"},
                }
            ).encode("utf-8"),
        ]
    )
    worker._handle_frame(
        [
            b"frames",
            json.dumps({"frame_index": 5, "camera_id": "cam_a"}).encode("utf-8"),
            b"not-a-valid-jpeg",
        ]
    )

    assert len(received) == 1
    qimage, meta, dets = received[0]
    assert qimage is None
    assert meta["camera_id"] == "cam_a"
    assert len(dets) == 1


# ---------------------------------------------------------------------------
# 5. RealtimeControlWidget UI & UX improvements
# ---------------------------------------------------------------------------


def test_realtime_control_widget_presets_no_dialog_on_init_or_browse(
    monkeypatch,
) -> None:
    _ensure_qapp()
    dialog_calls: list[str] = []

    def _fake_open_file(*_args, **_kwargs):
        dialog_calls.append("open")
        return ("/tmp/custom_yolo.pt", "Realtime Models")

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", _fake_open_file)

    # Initializing with a custom model weight must NOT pop up a file dialog!
    widget = RealtimeControlWidget(
        config={"realtime": {"model_weight": "/tmp/existing_custom.pt"}}
    )
    try:
        assert dialog_calls == []
        assert widget.model_path_edit.text() == "/tmp/existing_custom.pt"
        # First preset must be a realtime-compatible model (never SAM_HQ/Cutie).
        first_preset = widget.model_combo.itemData(0)
        assert first_preset is not None
        assert is_realtime_compatible_model(first_preset)

        # Clicking Browse once must open QFileDialog ONLY ONCE (no duplicate dialog).
        widget.model_combo.setCurrentIndex(0)
        widget._browse_model_file()
        assert len(dialog_calls) == 1
        assert widget.model_path_edit.text() == "/tmp/custom_yolo.pt"
    finally:
        widget.deleteLater()


def test_realtime_control_widget_collapsible_viewer_only_blink_and_telemetry() -> None:
    _ensure_qapp()
    widget = RealtimeControlWidget(
        config={
            "realtime": {
                "model_weight": "yolo11n-seg.pt",
                "save_detection_segments": True,
                "bot_report_enabled": True,
            }
        }
    )
    try:
        # 1. Collapsing/expanding a section must NOT re-enable disabled child widgets.
        assert widget.log_check.isChecked() is False
        assert widget.log_path_edit.isEnabled() is False
        widget.recording_section.set_expanded(False)
        widget.recording_section.set_expanded(True)
        assert widget.log_path_edit.isEnabled() is False

        # 2. Non-destructive viewer-only toggle disables inference checks without erasing them.
        assert widget.save_detection_segments_check.isChecked() is True
        assert widget.bot_report_check.isChecked() is True
        widget.viewer_only_check.setChecked(True)
        assert widget.save_detection_segments_check.isEnabled() is False
        assert widget.bot_report_check.isEnabled() is False
        assert widget.gdrive_auto_upload_check.isEnabled() is False
        assert widget.save_detection_segments_check.isChecked() is True
        cfg, extras = widget._build_runtime_config()
        assert cfg.viewer_only is True
        assert cfg.save_detection_segments is False
        assert extras["bot_report_enabled"] is False
        # Toggling viewer-only back off restores user settings intact.
        widget.viewer_only_check.setChecked(False)
        assert widget.save_detection_segments_check.isEnabled() is True
        assert widget.save_detection_segments_check.isChecked() is True
        assert widget.bot_report_check.isChecked() is True

        # 3. Blink controls react to model_path_edit text AND classify_eye_blinks checkbox.
        widget.model_path_edit.setText("mediapipe_face")
        assert widget.classify_eye_blinks.isEnabled() is True
        assert widget.blink_ear_threshold_spin.isEnabled() is False
        widget.classify_eye_blinks.setChecked(True)
        assert widget.blink_ear_threshold_spin.isEnabled() is True
        assert widget.blink_min_frames_spin.isEnabled() is True

        # 4. Endpoint port mismatch warning.
        widget.publisher_edit.setText("tcp://*:5555")
        widget.subscriber_edit.setText("tcp://127.0.0.1:5599")
        assert widget.endpoint_warning_label.isHidden() is False
        widget.subscriber_edit.setText("tcp://127.0.0.1:5555")
        assert widget.endpoint_warning_label.isHidden() is True

        # 5. Telemetry & running state lock startup controls while keeping Eye/Hand interactive.
        widget.update_telemetry(
            fps="29.4",
            latency_ms="8.2",
            detections=3,
            source_state="USING_LOCAL",
            increment_segments=True,
        )
        assert "29.4" in widget.fps_metric_label.text()
        assert "8.2" in widget.latency_metric_label.text()
        assert "3" in widget.detections_metric_label.text()
        assert "1" in widget.segments_metric_label.text()
        widget.set_running(True)
        assert widget.model_section.content_widget.isEnabled() is False
        assert widget.enable_eye_control.isEnabled() is True
        assert widget.classify_eye_blinks.isEnabled() is False
    finally:
        widget.deleteLater()


# ---------------------------------------------------------------------------
# 6. RealtimeManager & Bot integration fixes
# ---------------------------------------------------------------------------


def test_realtime_manager_converts_3d_mediapipe_keypoints_and_validates_bundles(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    manager = RealtimeManager.__new__(RealtimeManager)
    manager.window = SimpleNamespace(_get_rgb_by_label=lambda _lbl: (10, 200, 30))

    # Odd count (21 hand landmarks) and even count (4 face landmarks) with [x, y, vis]
    hand_kps = [[float(i * 5), float(i * 3), 0.99] for i in range(21)]
    face_kps = [
        [10.0, 20.0, 1.0],
        [30.0, 40.0, 1.0],
        [50.0, 60.0, 1.0],
        [70.0, 80.0, 1.0],
    ]
    shapes = manager._convert_detections_to_shapes(
        [
            {"behavior": "hand", "keypoints_pixels": hand_kps},
            {"behavior": "face", "keypoints_pixels": face_kps},
        ],
        width=640,
        height=480,
    )
    kp_shapes = [s for s in shapes if s.shape_type == "points"]
    assert len(kp_shapes) == 2
    assert len(kp_shapes[0].points) == 21
    assert len(kp_shapes[1].points) == 4
    # Verify coordinates were NOT scrambled by reshape(-1, 2)
    assert (kp_shapes[1].points[1].x(), kp_shapes[1].points[1].y()) == (30.0, 40.0)

    # Validate .mlpackage and OpenVINO directories
    mlpkg = tmp_path / "yolo11n-seg.mlpackage"
    mlpkg.mkdir()
    (mlpkg / "Manifest.json").write_text("{}", encoding="utf-8")
    assert manager._validate_model_file(mlpkg) is True

    openvino_dir = tmp_path / "yolo11n_openvino_model"
    openvino_dir.mkdir()
    (openvino_dir / "model.xml").write_text("<net/>", encoding="utf-8")
    (openvino_dir / "model.bin").write_bytes(b"0" * 16)
    assert manager._validate_model_file(openvino_dir) is True

    tiny_file = tmp_path / "broken.pt"
    tiny_file.write_bytes(b"tiny")
    assert manager._validate_model_file(tiny_file) is False


def test_realtime_manager_counts_detections_accurately_and_skips_shapes_for_threejs() -> (
    None
):
    _ensure_qapp()
    statuses: list[str] = []
    bar_msgs: list[str] = []
    threejs_updates: list[tuple] = []

    class _StatusBar:
        def showMessage(self, text: str) -> None:  # noqa: N802
            bar_msgs.append(text)

    class _Canvas:
        def loadPixmap(self, *_a, **_k) -> None:  # noqa: N802
            return None

        def setRealtimeShapes(self, *_a, **_k) -> None:  # noqa: N802
            return None

        def update(self) -> None:
            return None

    class _Viewer:
        def isVisible(self) -> bool:  # noqa: N802
            return True

        def update_realtime_data(self, img, dets) -> None:
            threejs_updates.append((img, dets))

    manager = RealtimeManager.__new__(RealtimeManager)
    manager.realtime_running = True
    manager._classify_eye_blinks = False
    manager._bot_report_enabled = False
    manager._bot_watch_labels = set()
    manager.realtime_log_fp = None
    manager._realtime_shapes = []
    manager.realtime_control_widget = SimpleNamespace(set_status_text=statuses.append)
    manager.window = SimpleNamespace(
        tr=lambda s: s,
        statusBar=lambda: _StatusBar(),
        canvas=_Canvas(),
        threejs_manager=SimpleNamespace(viewer_widget=lambda: _Viewer()),
        _get_rgb_by_label=lambda _lbl: (0, 255, 0),
    )

    def _fail_convert(*_args, **_kwargs):
        raise AssertionError("Shape conversion must be skipped when Three.js is active")

    manager._convert_detections_to_shapes = _fail_convert  # type: ignore[method-assign]

    image = QtGui.QImage(32, 24, QtGui.QImage.Format_RGB888)
    image.fill(QtGui.QColor("black"))
    dets = [{"behavior": "mouse", "bbox_pixels": [1, 1, 10, 10], "confidence": 0.9}]

    RealtimeManager._on_realtime_frame(
        manager, image, {"frame_index": 7, "camera_id": "cam0"}, dets
    )

    assert len(threejs_updates) == 1
    assert any("detections: 1" in msg for msg in statuses)


def test_realtime_manager_gdrive_upload_runs_off_main_thread(monkeypatch) -> None:
    import time

    app = _ensure_qapp()
    caller_thread_id = threading.get_ident()
    worker_thread_ids: list[int] = []
    callback_thread_ids: list[int] = []
    finished_event = threading.Event()

    class _FakeDriveTool:
        def __init__(self, **_kwargs) -> None:
            return None

        async def execute(self, **_kwargs) -> str:
            worker_thread_ids.append(threading.get_ident())
            return "uploaded ok"

    monkeypatch.setattr(
        "annolid.gui.widgets.realtime_manager.load_config",
        lambda: SimpleNamespace(
            tools=SimpleNamespace(
                google_auth=SimpleNamespace(
                    credentials_file="", token_file="", allow_interactive_auth=False
                )
            )
        ),
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.realtime_manager.GoogleDriveTool", _FakeDriveTool
    )

    class _ProbeManager(RealtimeManager):
        def __init__(self) -> None:
            QtCore.QObject.__init__(self)
            self._gdrive_auto_upload_remote_folder = "annolid/realtime_detect"
            self._gdrive_auto_upload_skip_if_exists = True
            self._gdrive_pending_uploads = set()
            self._gdrive_lock = threading.Lock()
            self._gdrive_upload_finished.connect(self._on_done)

        def _on_done(self, *_args) -> None:
            callback_thread_ids.append(threading.get_ident())
            finished_event.set()

    mgr = _ProbeManager()
    mgr._upload_segment_to_gdrive("/tmp/segment_test.mp4")

    deadline = time.monotonic() + 3.0
    while not finished_event.is_set() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert finished_event.is_set() is True
    assert len(worker_thread_ids) == 1
    assert worker_thread_ids[0] != caller_thread_id
    assert callback_thread_ids == [caller_thread_id]


def test_bot_start_realtime_stream_ensures_manager_and_reports_start_failure() -> None:
    class _FakeManager:
        _last_start_error = "Publisher port 5555 is already in use."
        realtime_control_widget = None

        def _handle_realtime_start_request(self, _cfg, _extras) -> bool:
            return False

    class _FakeHost:
        video_file = ""
        realtime_manager = None

        def ensure_realtime_manager(self):
            self.realtime_manager = _FakeManager()
            return self.realtime_manager

    class _FakeChatWidget(AIChatActionsMixin):
        def __init__(self) -> None:
            self.host_window_widget = _FakeHost()
            self.status_label = SimpleNamespace(setText=lambda _t: None)
            self.results: dict[str, dict] = {}

        def _set_bot_action_result(self, name: str, payload: dict) -> None:
            self.results[name] = payload

    widget = _FakeChatWidget()
    widget.bot_start_realtime_stream(camera_source="0", model_name="yolo11n")

    assert widget.host_window_widget.realtime_manager is not None
    result = widget.results["start_realtime_stream"]
    assert result["ok"] is False
    assert "already in use" in str(result["error"])
