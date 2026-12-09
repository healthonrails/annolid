from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import zmq
import zmq.asyncio
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets.ai_chat_actions_mixin import AIChatActionsMixin
from annolid.gui.widgets.realtime_control_widget import RealtimeControlWidget
from annolid.gui.widgets.realtime_manager import RealtimeManager, _json_default
from annolid.gui.workers import RealtimeSubscriberWorker
from annolid.realtime.action import ActionProcess
from annolid.realtime.config import Config
from annolid.realtime.decision import DecisionProcess, TrialState
from annolid.realtime.mediapipe_engine import MediaPipeEngine
from annolid.realtime.perception import (
    CameraSource,
    DetectionPublisher,
    DetectionSegmentRecorder,
    HybridVideoSource,
    PerceptionProcess,
    RecordingStateManager,
    redact_stream_url_credentials,
)
from annolid.realtime.scripts.zone_editor import CONFIG_FILE_PATH, ZoneEditor


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _write_synthetic_video(
    path: Path, *, num_frames: int = 6, width: int = 64, height: int = 48
) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height)
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((height, width, 3), (i * 35) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (8, 8), (32, 32), (0, 255, 0), -1)
        writer.write(frame)
    writer.release()
    return path


# ---------------------------------------------------------------------------
# 1. Real End-to-End Video -> Perception -> ZMQ -> Subscriber -> Manager -> UI
# ---------------------------------------------------------------------------


def test_e2e_video_perception_zmq_subscriber_manager_ui_and_segment(
    tmp_path: Path,
) -> None:
    app = _ensure_qapp()
    video_path = _write_synthetic_video(tmp_path / "input.mp4", num_frames=8)
    seg_dir = tmp_path / "segments"
    ndjson_path = tmp_path / "realtime_log.ndjson"

    class _FakeArray:
        def __init__(self, data) -> None:
            self._arr = np.asarray(data, dtype=np.float32)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeBoxes:
        def __init__(self) -> None:
            self.cls = [0]
            self.conf = [np.float32(0.92)]
            self.xyxyn = [_FakeArray([0.1, 0.1, 0.5, 0.5])]
            self.xyxy = [_FakeArray([6.4, 4.8, 32.0, 24.0])]

        def __len__(self) -> int:
            return 1

    class _FakeModel:
        names = {0: "mouse"}

        def __call__(self, _frame, **_kwargs):
            return [SimpleNamespace(boxes=_FakeBoxes(), masks=None, keypoints=None)]

    shared_ctx = zmq.asyncio.Context()
    sync_ctx = zmq.Context.shadow(shared_ctx.underlying)
    pub_addr = f"inproc://e2e-realtime-{id(tmp_path)}"

    cfg = Config(
        camera_index=str(video_path),
        camera_id="arena_e2e",
        model_base_name="fake.pt",
        publisher_address=pub_addr,
        target_behaviors=["mouse"],
        max_fps=60.0,
        publish_frames=True,
        publish_annotated_frames=False,
        save_detection_segments=True,
        detection_segment_targets=["mouse"],
        detection_segment_output_dir=str(seg_dir),
        detection_segment_prebuffer_sec=0.5,
        detection_segment_postbuffer_sec=0.05,
        detection_segment_min_duration_sec=0.0,
        detection_segment_max_duration_sec=10.0,
    )

    process = PerceptionProcess(cfg)
    original_pub = process.publisher
    process.publisher = DetectionPublisher(
        pub_addr, camera_id="arena_e2e", context=shared_ctx
    )

    @asynccontextmanager
    async def _fake_model_context():
        process.class_names = _FakeModel.names
        yield _FakeModel()

    async def _fake_setup() -> None:
        await process.publisher.bind()
        assert await process.video_source.connect(raise_on_failure=True) is True

    process.setup = _fake_setup  # type: ignore[method-assign]
    process._model_context = _fake_model_context  # type: ignore[method-assign]

    # Set up real RealtimeControlWidget + lightweight RealtimeManager host
    control_widget = RealtimeControlWidget(
        config={"realtime": {"model_weight": "yolo11n-seg.pt"}}
    )
    loaded_pixmaps: list[QtGui.QPixmap] = []
    drawn_shapes: list[list] = []
    status_messages: list[str] = []

    class _CanvasStub:
        def loadPixmap(self, pixmap, clear_shapes=False) -> None:  # noqa: N802
            _ = clear_shapes
            loaded_pixmaps.append(pixmap)

        def setRealtimeShapes(self, shapes) -> None:  # noqa: N802
            drawn_shapes.append(list(shapes))

        def update(self) -> None:
            return None

    class _StatusBarStub:
        def showMessage(self, text: str) -> None:  # noqa: N802
            status_messages.append(text)

    manager = RealtimeManager.__new__(RealtimeManager)
    manager._disposed = False
    manager.realtime_running = True
    manager._multi_camera_workers = {}
    manager._active_display_camera_id = ""
    manager._classify_eye_blinks = False
    manager._bot_report_enabled = False
    manager._bot_watch_labels = set()
    manager._gdrive_auto_upload_enabled = False
    manager._realtime_shapes = []
    manager._realtime_log_last_flush_ts = 0.0
    manager._realtime_log_flush_interval_sec = 0.0
    manager.realtime_log_fp = open(ndjson_path, "a", encoding="utf-8")
    manager.realtime_log_path = ndjson_path
    manager.realtime_control_widget = control_widget
    manager.window = SimpleNamespace(
        tr=lambda s: s,
        image=QtGui.QImage(),
        _active_image_view="",
        canvas=_CanvasStub(),
        statusBar=lambda: _StatusBarStub(),
        threejs_manager=None,
        _get_rgb_by_label=lambda _lbl: (0, 255, 0),
        paintCanvas=lambda: None,
    )

    subscriber = RealtimeSubscriberWorker(pub_addr, context=sync_ctx)
    received_frames = 0

    def _on_frame(qimage, metadata, detections) -> None:
        nonlocal received_frames
        # Inject a numpy float32 scalar to verify NDJSON serialization never breaks.
        meta_with_np = dict(metadata or {})
        meta_with_np["np_score"] = np.float32(0.75)
        RealtimeManager._on_realtime_frame(manager, qimage, meta_with_np, detections)
        received_frames += 1
        if received_frames >= 3:
            process.request_stop()

    subscriber.frame_received.connect(_on_frame)
    subscriber.status_received.connect(
        lambda st: RealtimeManager._on_realtime_status(manager, st)
    )

    loop_done = threading.Event()

    def _run_perception() -> None:
        async def _entry() -> None:
            try:
                await process.run()
            finally:
                await process.shutdown()

        try:
            asyncio.run(_entry())
        finally:
            loop_done.set()

    try:
        # Bind publisher before connecting inproc subscriber
        asyncio.run(process.publisher.bind())
        subscriber.start()
        time.sleep(0.05)

        perc_thread = threading.Thread(target=_run_perception, daemon=True)
        perc_thread.start()

        deadline = time.monotonic() + 8.0
        while not loop_done.is_set() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)

        process.request_stop()
        perc_thread.join(timeout=3.0)
        subscriber.stop()
        subscriber.wait(2000)
        app.processEvents()
    finally:
        if manager.realtime_log_fp is not None:
            manager.realtime_log_fp.close()
        original_pub.context.destroy(linger=0)
        shared_ctx.term()
        control_widget.deleteLater()

    assert received_frames >= 3
    assert len(loaded_pixmaps) >= 3
    assert any(len(shapes) >= 1 for shapes in drawn_shapes)
    assert "Detections: 1" in control_widget.detections_metric_label.text()

    # Real NDJSON log written cleanly with numpy float32 serialized
    lines = [
        json.loads(line)
        for line in ndjson_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) >= 3
    assert abs(lines[0]["frame_metadata"]["np_score"] - 0.75) < 1e-4

    # Real MP4 segment recorded and readable by OpenCV
    saved_clips = list(seg_dir.glob("segment_*mouse*.mp4"))
    assert len(saved_clips) >= 1
    cap = cv2.VideoCapture(str(saved_clips[0]))
    try:
        assert cap.isOpened() is True
        ret, frame = cap.read()
        assert ret is True and frame is not None
    finally:
        cap.release()


def test_e2e_closed_loop_decision_to_action_over_zmq_inproc() -> None:
    shared_ctx = zmq.asyncio.Context()
    sync_ctx = zmq.Context.shadow(shared_ctx.underlying)
    perc_addr = f"inproc://e2e-dec-perc-{time.monotonic_ns()}"
    act_addr = f"inproc://e2e-dec-act-{time.monotonic_ns()}"

    pub_sock = sync_ctx.socket(zmq.PUB)
    pub_sock.setsockopt(zmq.LINGER, 0)
    pub_sock.bind(perc_addr)

    action_proc = ActionProcess(
        act_addr,
        "/dev/null",
        dry_run=True,
        poll_timeout_ms=20,
        context=sync_ctx,
    )
    action_ready = threading.Event()
    command_executed = threading.Event()
    orig_setup = action_proc._setup
    orig_record = action_proc._record_executed_command

    def _wrapped_setup() -> bool:
        ok = orig_setup()
        action_ready.set()
        return ok

    def _wrapped_record(command_msg: dict[str, object]) -> None:
        orig_record(command_msg)
        command_executed.set()

    action_proc._setup = _wrapped_setup  # type: ignore[method-assign]
    action_proc._record_executed_command = _wrapped_record  # type: ignore[method-assign]
    action_thread = threading.Thread(target=action_proc.run, daemon=True)
    action_thread.start()
    assert action_ready.wait(timeout=2.0) is True

    decision = DecisionProcess(
        perception_address=perc_addr,
        action_address=act_addr,
        trial_timeout_s=5.0,
        iti_duration_s=0.0,
        target_behavior="freezing",
        min_confidence=0.7,
        reward_delay_s=0.05,
        context=shared_ctx,
    )

    async def _drive() -> None:
        task = asyncio.create_task(decision.run())
        await asyncio.sleep(0.05)
        assert decision.state == TrialState.AWAITING_BEHAVIOR

        payload = json.dumps(
            {
                "behavior": "freezing",
                "confidence": 0.91,
                "metadata": {"camera_id": "cam0"},
            }
        ).encode("utf-8")
        pub_sock.send_multipart([b"detections", payload])

        assert await asyncio.to_thread(command_executed.wait, 2.0) is True

        decision.request_stop()
        await asyncio.wait_for(task, timeout=2.0)

    try:
        asyncio.run(_drive())
    finally:
        action_proc.request_stop()
        action_thread.join(timeout=2.0)
        pub_sock.close(0)
        shared_ctx.term()

    assert decision.rewards_triggered == 1
    assert len(action_proc.executed_commands) == 1
    assert action_proc.executed_commands[0]["action"] == "trigger_reward_valve"


# ---------------------------------------------------------------------------
# 2. Credential Redaction Across Logs, Status Events, Probes & Bot UI
# ---------------------------------------------------------------------------


def test_stream_credential_redaction_never_leaks_passwords_or_tokens() -> None:
    secret_url = (
        "rtsp://admin:TopSecretPass99@192.168.1.50:554/stream1"
        "?token=SecretTok42&channel=1"
    )
    redacted = redact_stream_url_credentials(secret_url)
    assert "TopSecretPass99" not in redacted
    assert "SecretTok42" not in redacted
    assert "channel=1" in redacted
    assert "192.168.1.50:554/stream1" in redacted

    cfg = Config(camera_index=secret_url)
    rec = RecordingStateManager(cfg)
    cam = CameraSource(cfg, rec)
    err_msg = cam._build_camera_open_failure_message()
    assert "TopSecretPass99" not in err_msg
    assert "SecretTok42" not in err_msg

    hybrid = HybridVideoSource(cfg, rec)
    hybrid._emit_status("reconnect_local_attempt", source=secret_url)
    events = hybrid.pop_status_events()
    assert len(events) == 1
    assert "TopSecretPass99" not in events[0]["source"]
    assert "SecretTok42" not in events[0]["source"]

    # Bot chat status label must also redact credentials
    status_texts: list[str] = []

    class _FakeManager:
        realtime_control_widget = None

        def _handle_realtime_start_request(self, _cfg, _extras) -> bool:
            return True

    class _FakeChat(AIChatActionsMixin):
        def __init__(self) -> None:
            self.host_window_widget = SimpleNamespace(
                video_file="", realtime_manager=_FakeManager()
            )
            self.status_label = SimpleNamespace(setText=status_texts.append)
            self.results: dict[str, dict] = {}

        def _set_bot_action_result(self, name: str, payload: dict) -> None:
            self.results[name] = payload

    chat = _FakeChat()
    chat.bot_start_realtime_stream(camera_source=secret_url, model_name="yolo11n")
    assert status_texts
    assert "TopSecretPass99" not in status_texts[-1]
    assert "SecretTok42" not in status_texts[-1]


# ---------------------------------------------------------------------------
# 3. RealtimeManager Lifecycle, Watchdog Stop, Async Auth & Multi-Camera Filter
# ---------------------------------------------------------------------------


def test_realtime_manager_watchdog_recovers_from_hung_worker_stop() -> None:
    app = _ensure_qapp()
    widget = RealtimeControlWidget(
        config={"realtime": {"model_weight": "yolo11n-seg.pt"}}
    )
    status_bar_msgs: list[str] = []

    class _HungWorker:
        def __init__(self) -> None:
            self.stop_requested = False
            self.finished = False

        def request_stop(self) -> None:
            self.stop_requested = True

        def wait(self, _ms: int) -> bool:
            return self.finished

        def isFinished(self) -> bool:  # noqa: N802
            return self.finished

    worker = _HungWorker()

    class _WatchdogManager(RealtimeManager):
        def __init__(self) -> None:
            QtCore.QObject.__init__(self)
            self._disposed = False
            self.realtime_running = True
            self._stopping = False
            self._multi_camera_workers = {}
            self._active_display_camera_id = ""
            self.realtime_perception_worker = worker
            self.realtime_subscriber_worker = None
            self._stop_watchdog_timer = None
            self._stop_watchdog_deadline = 0.0
            self.realtime_control_widget = widget
            self.window = SimpleNamespace(
                tr=lambda s: s,
                statusBar=lambda: SimpleNamespace(showMessage=status_bar_msgs.append),
                canvas=SimpleNamespace(setRealtimeShapes=lambda _s: None),
                loadPredictShapes=lambda *_a: None,
            )

    mgr = _WatchdogManager()
    try:
        mgr.stop_realtime_inference(wait_timeout_ms=60)
        assert worker.stop_requested is True
        assert mgr._stop_watchdog_timer is not None
        assert mgr._stop_watchdog_timer.isActive() is True

        # Force watchdog expiry -> UI controls unlock cleanly instead of deadlocking
        mgr._stop_watchdog_deadline = time.monotonic() - 1.0
        mgr._poll_stop_watchdog()
        app.processEvents()

        assert mgr._stop_watchdog_timer.isActive() is False
        assert mgr.realtime_running is False
        assert widget.start_button.isEnabled() is True
    finally:
        widget.deleteLater()


def test_realtime_manager_safe_emit_and_async_google_auth_preflight(
    monkeypatch,
) -> None:
    app = _ensure_qapp()
    caller_tid = threading.get_ident()
    preflight_tids: list[int] = []
    received_statuses: list[str] = []

    monkeypatch.setattr(
        "annolid.gui.widgets.realtime_manager.load_config",
        lambda: SimpleNamespace(
            tools=SimpleNamespace(
                google_auth=SimpleNamespace(credentials_file="", token_file="")
            )
        ),
    )

    def _fake_preflight(**_kwargs):
        preflight_tids.append(threading.get_ident())
        return True, ""

    monkeypatch.setattr(
        "annolid.gui.widgets.realtime_manager.GoogleOAuthHelper.preflight",
        _fake_preflight,
    )

    class _AuthManager(RealtimeManager):
        def __init__(self) -> None:
            QtCore.QObject.__init__(self)
            self._disposed = False
            self._auth_check_in_flight = False
            self.realtime_control_widget = SimpleNamespace(
                set_google_auth_status=received_statuses.append
            )
            self._google_auth_status_ready.connect(self._on_google_auth_status_ready)

    mgr = _AuthManager()
    mgr._check_google_auth_status()
    deadline = time.monotonic() + 3.0
    while not received_statuses and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    assert received_statuses == ["Google auth: ready"]
    assert len(preflight_tids) == 1
    assert preflight_tids[0] != caller_tid

    # Safe emit on disposed object never raises
    mgr._disposed = True
    assert mgr._safe_emit(mgr._google_auth_status_ready, "ignored") is False


def test_multi_camera_display_filter_renders_selected_camera_but_logs_all(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    widget = RealtimeControlWidget(
        config={"realtime": {"model_weight": "yolo11n-seg.pt"}}
    )
    rendered_frames: list[int] = []
    log_path = tmp_path / "multi.ndjson"

    manager = RealtimeManager.__new__(RealtimeManager)
    manager._disposed = False
    manager.realtime_running = True
    manager._multi_camera_workers = {"cam_a": {}, "cam_b": {}}
    manager._active_display_camera_id = "cam_b"
    manager._classify_eye_blinks = False
    manager._bot_report_enabled = False
    manager._bot_watch_labels = set()
    manager._realtime_shapes = []
    manager._realtime_log_last_flush_ts = 0.0
    manager._realtime_log_flush_interval_sec = 0.0
    manager.realtime_log_fp = open(log_path, "a", encoding="utf-8")
    manager.realtime_control_widget = widget
    manager.window = SimpleNamespace(
        tr=lambda s: s,
        image=QtGui.QImage(),
        _active_image_view="",
        canvas=SimpleNamespace(
            loadPixmap=lambda _pm, clear_shapes=False: rendered_frames.append(1),
            setRealtimeShapes=lambda _s: None,
            update=lambda: None,
        ),
        statusBar=lambda: SimpleNamespace(showMessage=lambda _m: None),
        threejs_manager=None,
        _get_rgb_by_label=lambda _lbl: (0, 255, 0),
        paintCanvas=lambda: None,
    )

    try:
        widget.set_cameras(["cam_a", "cam_b"])
        assert widget._camera_selector_row.isHidden() is False

        img = QtGui.QImage(16, 12, QtGui.QImage.Format_RGB888)
        img.fill(QtGui.QColor("black"))

        # Frame from cam_a: NOT rendered, STILL logged!
        RealtimeManager._on_realtime_frame(
            manager,
            img,
            {"camera_id": "cam_a", "frame_index": 1},
            [{"behavior": "mouse"}],
        )
        assert len(rendered_frames) == 0

        # Frame from cam_b: rendered AND logged!
        RealtimeManager._on_realtime_frame(
            manager,
            img,
            {"camera_id": "cam_b", "frame_index": 2},
            [{"behavior": "mouse"}],
        )
        assert len(rendered_frames) == 1
    finally:
        manager.realtime_log_fp.close()
        widget.deleteLater()

    logged = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [entry["frame_metadata"]["camera_id"] for entry in logged] == [
        "cam_a",
        "cam_b",
    ]
    assert _json_default(np.float32(1.5)) == 1.5
    assert _json_default(np.array([1, 2])) == [1, 2]


# ---------------------------------------------------------------------------
# 4. Recorder, MediaPipe & ZoneEditor Residual Risks
# ---------------------------------------------------------------------------


def test_detection_segment_recorder_bounds_prebuffer_and_uses_last_frame_ts(
    monkeypatch, tmp_path: Path
) -> None:
    class _StubWriter:
        def __init__(self, path: str, *_a) -> None:
            self.path = Path(path)
            self.path.write_bytes(b"ok")

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def write(self, _frame) -> None:
            return None

        def release(self) -> None:
            return None

    monkeypatch.setattr("annolid.realtime.perception.cv2.VideoWriter", _StubWriter)
    monkeypatch.setattr(
        "annolid.realtime.perception.cv2.VideoWriter_fourcc", lambda *_a: 0
    )

    cfg = Config(
        save_detection_segments=True,
        detection_segment_targets=["*"],
        detection_segment_output_dir=str(tmp_path),
        detection_segment_prebuffer_sec=2.0,
        detection_segment_postbuffer_sec=5.0,
        detection_segment_min_duration_sec=0.5,
        detection_segment_max_duration_sec=30.0,
        max_fps=10.0,
    )
    recorder = DetectionSegmentRecorder(cfg)
    recorder._max_prebuffer_frames = 5
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    # 20 frames with identical timestamp must still respect _max_prebuffer_frames cap
    for _ in range(20):
        recorder.update(frame, 100.0, [])
    assert len(recorder._prebuffer) == 5

    # Synthetic timestamps: 100.0 -> 101.2 => duration must be ~1.2s (not 1.7e9s!)
    recorder.update(frame, 100.0, [f"cls_{i}" for i in range(10)])
    recorder.update(frame, 101.2, [])
    recorder.close()

    completed = recorder.pop_completed_segments()
    assert len(completed) == 1
    assert abs(completed[0]["duration_sec"] - 1.2) < 1e-6
    assert "_etc.mp4" in completed[0]["path"]


def test_mediapipe_readonly_models_dir_fallback_and_empty_handedness(
    monkeypatch, tmp_path: Path
) -> None:
    readonly_dir = tmp_path / "readonly_pkg_models"
    fallback_root = tmp_path / "writable_cache"
    monkeypatch.setattr(
        "annolid.realtime.mediapipe_engine.model_downloads_dir",
        lambda: fallback_root,
    )
    monkeypatch.setattr(
        "annolid.realtime.mediapipe_engine.os.access", lambda *_a: False
    )

    resolved = MediaPipeEngine._resolve_writable_models_dir(readonly_dir)
    assert resolved == fallback_root / "mediapipe"
    assert resolved.is_dir()

    # Guard against empty handedness entry during hand landmark processing
    engine = MediaPipeEngine.__new__(MediaPipeEngine)
    engine.type = "hands"
    engine.names = {0: "hand"}

    class _FakeMP:
        class ImageFormat:
            SRGB = 1

        @staticmethod
        def Image(**_kwargs):  # noqa: N802
            return object()

    lm = SimpleNamespace(x=0.5, y=0.5, z=0.0, presence=0.9)
    engine.mp = _FakeMP
    engine.detector = SimpleNamespace(
        detect=lambda _img: SimpleNamespace(
            hand_landmarks=[[lm] * 21],
            handedness=[[]],  # empty list for hand 0 must not raise IndexError
        )
    )
    res = engine.process(np.zeros((32, 32, 3), dtype=np.uint8))
    assert len(res) == 1
    assert len(res[0].norm_landmarks) == 1


def test_zone_editor_anchored_path_deep_copy_reset_zero_dim_guard_and_atomic_save(
    tmp_path: Path,
) -> None:
    assert CONFIG_FILE_PATH.is_absolute()
    assert CONFIG_FILE_PATH.name == "events_config.yaml"

    cfg_file = tmp_path / "events.yaml"
    cfg_file.write_text(
        "zones:\n- name: z1\n  polygon:\n  - [0.1, 0.1]\n  - [0.5, 0.1]\n  - [0.5, 0.5]\nevents: []\n",
        encoding="utf-8",
    )

    editor = ZoneEditor.__new__(ZoneEditor)
    editor.config_path = cfg_file
    editor.frame_width = 0
    editor.frame_height = 0
    editor.is_drawing = False
    editor.current_polygon_pixels = []
    editor.zones = []
    editor.full_config = {}
    editor._load_zones()

    assert len(editor.zones) == 1
    with pytest.raises(ValueError, match="Frame dimensions"):
        editor._pixel_to_normalized((10, 10))

    # Mutating editor.zones must not corrupt saved snapshot; reset_unsaved_zones restores it
    editor.zones.append(
        {"name": "unsaved", "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2]]}
    )
    assert len(editor.zones) == 2
    editor.reset_unsaved_zones()
    assert [z["name"] for z in editor.zones] == ["z1"]

    # Atomic save preserves events key and updates YAML cleanly
    editor.frame_width = 100
    editor.frame_height = 100
    editor.zones.append(
        {
            "name": "z2",
            "polygon": [
                editor._pixel_to_normalized((20, 20)),
                editor._pixel_to_normalized((80, 20)),
                editor._pixel_to_normalized((80, 80)),
            ],
        }
    )
    editor._save_zones()
    reloaded = cfg_file.read_text(encoding="utf-8")
    assert "z2" in reloaded
    assert "events:" in reloaded
