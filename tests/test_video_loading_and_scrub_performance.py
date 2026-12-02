from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.behavior_controller import BehaviorController
from annolid.gui.controllers.tracking_data import TrackingDataController
from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
from annolid.gui.mixins.prediction_progress_mixin import PredictionProgressMixin
from annolid.gui.widgets.behavior_log import BehaviorEventLogWidget
from annolid.gui.widgets.depth_manager import DepthManager
from annolid.gui.widgets.frame_selection_queue_widget import FrameSelectionQueueWidget
from annolid.gui.widgets.optical_flow_tool import OpticalFlowTool
from annolid.gui.widgets.video_slider import VideoSlider
from annolid.gui.workers import LoadFrameThread
from annolid.postprocessing.zone_schema import build_zone_shape
from annolid.utils.annotation_store import AnnotationStore


def _ensure_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_load_events_from_rows_syncs_slider_once_with_slider_attached() -> None:
    _ensure_qapp()
    slider = VideoSlider(min=0, max=20000)
    ctrl = BehaviorController(lambda _b: (64, 160, 220))
    ctrl.attach_slider(slider)

    sync_calls = {"count": 0}
    orig_sync = ctrl.sync_marks

    def _counting_sync(*args, **kwargs):
        sync_calls["count"] += 1
        return orig_sync(*args, **kwargs)

    ctrl.sync_marks = _counting_sync  # type: ignore[method-assign]

    rows = []
    for idx in range(100):
        t0 = idx * 1.0
        t1 = idx * 1.0 + 0.5
        beh = "grooming" if idx % 2 == 0 else "rearing"
        rows.append((t0, t0, "Subject 1", beh, "state start"))
        rows.append((t1, t1, "Subject 1", beh, "state stop"))

    ctrl.load_events_from_rows(
        rows,
        time_to_frame=lambda t: int(round(t * 30.0)),
        persist=False,
    )

    assert sync_calls["count"] == 1
    assert ctrl.events_count == 200
    assert ctrl.behavior_names == {"grooming", "rearing"}

    # Re-attaching the exact same slider instance must not redundantly rebuild marks.
    ctrl.attach_slider(slider)
    assert sync_calls["count"] == 1


def test_load_events_from_store_uses_binary_scan_and_respects_latest_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    results_dir = tmp_path / "long_vid"
    results_dir.mkdir()
    store_path = results_dir / "long_vid_annotations.ndjson"

    with store_path.open("w", encoding="utf-8") as fh:
        for frame in range(300):
            other: dict = {}
            if frame == 5:
                other["annolid_behavior"] = {
                    "version": 1,
                    "events": [
                        {"behavior": "sniff", "event": "start", "timestamp": 0.5}
                    ],
                }
            elif frame == 20:
                other["annolid_behavior"] = {
                    "version": 1,
                    "events": [{"behavior": "sniff", "event": "end", "timestamp": 2.0}],
                }
            elif frame == 25:
                other["annolid_behavior"] = {
                    "version": 1,
                    "events": [
                        {"behavior": "deleted_beh", "event": "point", "timestamp": 2.5}
                    ],
                }
            rec = {
                "version": "annolid",
                "flags": {},
                "shapes": [{"label": "mouse", "points": [[1, 2], [3, 4]]}],
                "imagePath": f"long_vid_{frame:09d}.png",
                "otherData": other,
                "frame": frame,
            }
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        # Append a newer record for frame 25 with behavior events cleared.
        cleared_rec = {
            "frame": 25,
            "version": "annolid",
            "flags": {},
            "shapes": [{"label": "mouse", "points": [[1, 2], [3, 4]]}],
            "imagePath": "long_vid_000000025.png",
            "otherData": {},
        }
        fh.write(json.dumps(cleared_rec, separators=(",", ":")) + "\n")

    AnnotationStore.invalidate_cache()
    store = AnnotationStore(store_path)

    def _fail_load_records(self, force_reload: bool = False):  # noqa: ARG001
        raise AssertionError(
            "Full _load_records() should not run during behavior scan."
        )

    monkeypatch.setattr(AnnotationStore, "_load_records", _fail_load_records)

    slider = VideoSlider(min=0, max=500)
    ctrl = BehaviorController(lambda _b: (100, 180, 90))
    ctrl.attach_slider(slider)
    ctrl.attach_annotation_store(store)

    sync_calls = {"count": 0}
    orig_sync = ctrl.sync_marks

    def _counting_sync(*args, **kwargs):
        sync_calls["count"] += 1
        return orig_sync(*args, **kwargs)

    ctrl.sync_marks = _counting_sync  # type: ignore[method-assign]
    ctrl.load_events_from_store()

    assert sync_calls["count"] == 1
    assert ctrl.behavior_names == {"sniff"}
    assert ctrl.events_count == 2
    assert store.has_cached_index() is True


def test_tracking_data_controller_timestamps_csv_does_not_bloat_ndjson_on_open(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    video_path = tmp_path / "session.mp4"
    video_path.write_bytes(b"")
    results_dir = tmp_path / "session"
    results_dir.mkdir()

    store = AnnotationStore(results_dir / "session_annotations.ndjson")
    store.put_frames(
        {
            0: {"version": "annolid", "flags": {}, "shapes": [], "otherData": {}},
            30: {"version": "annolid", "flags": {}, "shapes": [], "otherData": {}},
        }
    )
    size_before = store.store_path.stat().st_size

    ts_csv = tmp_path / "session_timestamps.csv"
    pd.DataFrame(
        [
            {
                "Trial time": 0.0,
                "Recording time": 0.0,
                "Subject": "Subject 1",
                "Behavior": "explore",
                "Event": "state start",
            },
            {
                "Trial time": 1.0,
                "Recording time": 1.0,
                "Subject": "Subject 1",
                "Behavior": "explore",
                "Event": "state stop",
            },
        ]
    ).to_csv(ts_csv, index=False)

    slider = VideoSlider(min=0, max=1000)
    beh_ctrl = BehaviorController(lambda _b: (50, 120, 200))
    beh_ctrl.attach_annotation_store_for_video(results_dir)
    beh_ctrl.attach_slider(slider)
    log_widget = BehaviorEventLogWidget(color_getter=lambda _b: (50, 120, 200))

    window = SimpleNamespace(
        behavior_controller=beh_ctrl,
        behavior_log_widget=log_widget,
        pinned_flags={},
        _df=None,
        _labels_df=None,
        video_results_folder=results_dir,
        seekbar=slider,
        fps=30.0,
        loadFlags=lambda flags: None,
        _load_behavior=lambda *_a, **_kw: None,
    )
    controller = TrackingDataController(window)
    controller.load_tracking_results(tmp_path, str(video_path))

    assert beh_ctrl.events_count == 2
    assert store.store_path.stat().st_size == size_before


def test_annotation_store_cache_stays_warm_through_symlink_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_dir = tmp_path / "real_folder"
    real_dir.mkdir()
    link_dir = tmp_path / "linked_folder"
    try:
        os.symlink(real_dir, link_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks are unavailable in this environment.")

    AnnotationStore.invalidate_cache()
    store_via_link = AnnotationStore(link_dir / "linked_folder_annotations.ndjson")
    store_via_link.put_frames(
        {
            0: {"version": "annolid", "shapes": [], "flags": {}, "otherData": {}},
            1: {"version": "annolid", "shapes": [], "flags": {}, "otherData": {}},
        }
    )

    # Warm both full records cache and latest offsets cache via symlinked path.
    assert store_via_link.get_frame_fast(0) is not None
    assert store_via_link.has_cached_index() is True

    # Appending another frame must update the canonical cache entry rather than missing it.
    store_via_link.put_frame(
        2, {"version": "annolid", "shapes": [], "flags": {}, "otherData": {}}
    )
    assert store_via_link.has_cached_index() is True

    orig_open = Path.open
    full_scans = {"count": 0}

    def _counting_open(path_self: Path, mode="r", *args, **kwargs):
        if path_self == store_via_link.store_path and "rb" in str(mode):
            full_scans["count"] += 1
        return orig_open(path_self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)
    assert store_via_link.has_frame_fast(2) is True
    assert full_scans["count"] == 0


def test_annotation_store_prefix_and_suffix_frame_parse_skips_json_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail_loads(*_args, **_kwargs):
        raise AssertionError(
            "json.loads should not be called for prefix/suffix frame keys"
        )

    monkeypatch.setattr("annolid.utils.annotation_store.json.loads", _fail_loads)
    huge_payload = "x" * 20000
    prefix_line = f'{{"frame":42,"blob":"{huge_payload}"}}\n'.encode("utf-8")
    suffix_line = f'{{"blob":"{huge_payload}","frame":99}}\n'.encode("utf-8")

    assert AnnotationStore._frame_number_from_raw_bytes(prefix_line) == 42
    assert AnnotationStore._frame_number_from_raw_bytes(suffix_line) == 99


def test_video_slider_drag_signals_and_live_canvas_frame_sync() -> None:
    _ensure_qapp()
    slider = VideoSlider(min=0, max=1000)
    slider.resize(400, 40)
    slider.resizeEvent()

    pressed = []
    released = []
    values = []
    slider.sliderPressed.connect(lambda: pressed.append(slider.isDragging()))
    slider.sliderReleased.connect(lambda: released.append(slider.isDragging()))
    slider.valueChanged.connect(values.append)

    class _FakeFrameLoader:
        def __init__(self) -> None:
            self.requests: list[int] = []
            self.scrub_states: list[bool] = []

        def request(self, frame_number: int) -> None:
            self.requests.append(int(frame_number))

        def set_scrubbing(self, active: bool) -> None:
            self.scrub_states.append(bool(active))

    class _ScrubHost(FramePlaybackMixin):
        def __init__(self) -> None:
            self.num_frames = 1001
            self.frame_number = 0
            self.timeline_panel = None
            self.isPlaying = True
            self._suppress_audio_seek = False
            self.video_results_folder = None
            self.filename = ""
            self.video_loader = SimpleNamespace(get_time_stamp=lambda: 0.0)
            self.frame_loader = _FakeFrameLoader()
            self.caption_widget = None
            self.seekbar = slider
            self.frameJumpInput = None
            self.step_size = 1
            self.rendered: list[tuple[int, bool]] = []
            self.side_syncs: list[int] = []
            self.start_calls = 0
            self.stop_calls = 0

        def startPlaying(self) -> None:
            self.start_calls += 1
            self.isPlaying = True

        def stopPlaying(self) -> None:
            self.stop_calls += 1
            self.isPlaying = False

        def _update_audio_playhead(self, _frame_number: int) -> None:
            return

        def _active_audio_loader(self, ensure_ready: bool = False):  # noqa: ARG002
            return None

        def _update_embedding_query_frame(self) -> None:
            self.side_syncs.append(int(self.frame_number))

        def image_to_canvas(self, _qimage, _path, frame_number: int) -> None:
            self.rendered.append(
                (int(frame_number), self._is_slider_scrubbing_active())
            )

    host = _ScrubHost()
    slider.sliderPressed.connect(host._on_seekbar_slider_pressed)
    slider.sliderReleased.connect(host._on_seekbar_slider_released)
    slider.valueChanged.connect(host.set_frame_number)

    # Simulate dragging the slider handle across frames while playback was active.
    press_pos = QtCore.QPointF(80.0, 25.0)
    move_pos = QtCore.QPointF(240.0, 25.0)
    release_pos = QtCore.QPointF(300.0, 25.0)

    press_ev = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonPress,
        press_pos,
        QtCore.Qt.LeftButton,
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
    )
    slider.mousePressEvent(press_ev)
    assert pressed == [True]
    assert slider.isDragging() is True
    assert host.stop_calls == 1
    assert host.isPlaying is False
    assert host.frame_loader.scrub_states == [True]

    move_ev = QtGui.QMouseEvent(
        QtCore.QEvent.MouseMove,
        move_pos,
        QtCore.Qt.NoButton,
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoModifier,
    )
    slider.mouseMoveEvent(move_ev)

    # While dragging, a slightly lagging decoded frame (different from current host.frame_number)
    # must STILL paint to canvas instead of being dropped as stale!
    lagging_frame = max(0, int(host.frame_number) - 50)
    assert lagging_frame != int(host.frame_number)
    host._on_frame_loaded(lagging_frame, QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888))
    assert host.rendered == [(lagging_frame, True)]
    assert host.side_syncs == []  # deferred during drag

    release_ev = QtGui.QMouseEvent(
        QtCore.QEvent.MouseButtonRelease,
        release_pos,
        QtCore.Qt.LeftButton,
        QtCore.Qt.NoButton,
        QtCore.Qt.NoModifier,
    )
    slider.mouseReleaseEvent(release_ev)

    assert released == [False]
    assert slider.isDragging() is False
    assert host.frame_loader.scrub_states == [True, False]
    # Final target frame must be requested on release and side panels synced.
    assert host.frame_loader.requests[-1] == int(host.frame_number)
    assert host.side_syncs == [int(host.frame_number)]
    # Playback resumes automatically since it was playing before the drag.
    assert host.start_calls == 1
    assert host.isPlaying is True


def test_load_frame_thread_monotonic_seq_and_scrub_prefetch_suppression() -> None:
    _ensure_qapp()
    import numpy as np

    class _StubLoader:
        def total_frames(self) -> int:
            return 100

        def load_frame(self, idx: int):
            arr = np.zeros((4, 4, 3), dtype=np.uint8)
            arr[:, :, 0] = idx % 255
            return arr

        def get_time_stamp(self):
            return 0.0

    fl = LoadFrameThread(prefetch_enabled=True, prefetch_ahead=3)
    emitted: list[int] = []
    fl.res_frame.connect(lambda idx, _img: emitted.append(int(idx)))
    fl.set_video_loader(_StubLoader())

    # Cache frame 0 first.
    fl.request(0)
    fl.load()
    assert emitted == [0]

    # Enable scrubbing: prefetch must be suppressed.
    fl.set_scrubbing(True)
    fl.request(50)
    assert fl._prefetch_queue == LoadFrameThread()._prefetch_queue

    # Simulate cache hit on newer request (frame 0) while older request (50) finishes decoding:
    # set up frame 50 with seq=2 in queue, then request cached frame 0 with seq=3.
    fl.frame_queue.clear()
    fl._queued_frame_seqs.clear()
    fl._request_seq = 10
    fl.frame_queue.append(50)
    fl._queued_frame_seqs[50] = 10
    fl._last_emitted_seq = 11  # newer cached frame already emitted

    emitted.clear()
    fl.load()
    # Frame 50 gets cached, but must NOT overwrite newer already-emitted frame 0.
    assert emitted == []
    assert fl.get_cached_frame(50) is not None
    fl.shutdown()


def test_manual_seed_marks_and_zone_dir_cache_scale_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    folder = tmp_path / "clip"
    folder.mkdir()
    for idx in range(80):
        (folder / f"clip_{idx:09d}.png").write_bytes(b"")
        shapes = []
        if idx == 10:
            shapes.append(
                build_zone_shape(
                    "arena_zone",
                    [[0, 0], [10, 0], [10, 10], [0, 10]],
                    zone_kind="chamber",
                )
            )
        (folder / f"clip_{idx:09d}.json").write_text(
            json.dumps({"shapes": shapes}), encoding="utf-8"
        )

    # 1. Manual seed marks must call _update_visual_positions once, not M times.
    slider = VideoSlider(min=0, max=1000)
    pos_calls = {"count": 0}
    orig_pos = slider._update_visual_positions

    def _counting_pos():
        pos_calls["count"] += 1
        return orig_pos()

    slider._update_visual_positions = _counting_pos  # type: ignore[method-assign]

    class _SeedHost(PredictionProgressMixin):
        def __init__(self) -> None:
            self.seekbar = slider
            self.num_frames = 1000

    seed_host = _SeedHost()
    seed_host._refresh_manual_seed_slider_marks(folder)
    assert len(slider.getMarks(mark_type="manual_seed")) == 80
    assert pos_calls["count"] == 1

    # 2. Persistent zone directory cache avoids re-parsing all 80 JSONs on subsequent frames.
    class _ZoneHost(AnnotationLoadingMixin):
        def __init__(self) -> None:
            self._config = {"label_flags": {}}
            self.canvas = SimpleNamespace(shapes=[])
            self.zone_path = None
            self.video_file = None
            self.filename = None

    zone_host = _ZoneHost()
    first = zone_host._persistent_zone_shapes_for_frame(folder / "clip_000000000.png")
    assert [s.label for s in first] == ["arena_zone"]

    parse_calls = {"count": 0}
    orig_load_zone = zone_host._load_zone_payloads_from_file

    def _counting_load_zone(p: Path):
        parse_calls["count"] += 1
        return orig_load_zone(p)

    monkeypatch.setattr(zone_host, "_load_zone_payloads_from_file", _counting_load_zone)
    second = zone_host._persistent_zone_shapes_for_frame(folder / "clip_000000050.png")
    assert [s.label for s in second] == ["arena_zone"]
    assert parse_calls["count"] == 0


def test_depth_and_flow_ndjson_binary_indexers_skip_json_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    depth_path = tmp_path / "sample_depth.ndjson"
    flow_path = tmp_path / "sample_optical_flow.ndjson"
    blob = "A" * 50000

    with depth_path.open("w", encoding="utf-8") as fh:
        for idx in (0, 5, 12):
            fh.write(
                json.dumps({"frame_index": idx, "png_b64": blob}, separators=(",", ":"))
                + "\n"
            )

    with flow_path.open("w", encoding="utf-8") as fh:
        for idx, mag_max in ((0, 2.5), (1, 5.0), (2, 7.5), (3, 10.0), (4, 12.5)):
            fh.write(
                json.dumps(
                    {
                        "frame_index": idx,
                        "otherData": {
                            "flow_mag_raw": {"scale": {"min": 0.0, "max": mag_max}},
                            "blob": blob,
                        },
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    def _fail_loads(*_args, **_kwargs):
        raise AssertionError(
            "json.loads should not run on standard indexed NDJSON lines"
        )

    monkeypatch.setattr("annolid.gui.widgets.depth_manager.json.loads", _fail_loads)
    monkeypatch.setattr("annolid.gui.widgets.optical_flow_tool.json.loads", _fail_loads)

    d_path, d_offsets, d_bad = DepthManager.index_depth_ndjson_file(depth_path)
    assert d_path == depth_path
    assert sorted(d_offsets.keys()) == [0, 5, 12]
    assert d_bad == 0

    f_path, f_offsets, f_mag_max, f_bad = OpticalFlowTool.index_flow_ndjson_file(
        flow_path
    )
    assert f_path == flow_path
    assert sorted(f_offsets.keys()) == [0, 1, 2, 3, 4]
    assert f_mag_max == pytest.approx(10.0)
    assert f_bad == 0


def test_frame_selection_queue_refresh_targets_only_queued_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    results_dir = tmp_path / "long_vid"
    results_dir.mkdir()
    store = AnnotationStore(results_dir / "long_vid_annotations.ndjson")
    store.put_frames(
        {
            idx: {
                "version": "annolid",
                "flags": {"negative_frame": True} if idx == 40 else {},
                "shapes": [{"label": "mouse", "points": [[0, 0], [1, 1]]}]
                if idx == 10
                else [],
                "otherData": {},
            }
            for idx in range(100)
        }
    )
    AnnotationStore.invalidate_cache()

    def _fail_load_records(self, force_reload: bool = False):  # noqa: ARG001
        raise AssertionError("Queue refresh must not parse entire AnnotationStore.")

    monkeypatch.setattr(AnnotationStore, "_load_records", _fail_load_records)

    widget = FrameSelectionQueueWidget()
    widget._annotation_dir = results_dir
    widget._items_by_frame = {
        10: SimpleNamespace(frame_index=10, already_labeled=False),
        20: SimpleNamespace(frame_index=20, already_labeled=False),
        40: SimpleNamespace(frame_index=40, already_labeled=False),
    }
    widget.refresh_labeled_status()

    assert widget._labeled_frames == {10, 40}
    assert widget._negative_frames == {40}


def test_video_slider_cancels_drag_on_os_interruptions_and_modal_cancel() -> None:
    _ensure_qapp()
    slider = VideoSlider(min=0, max=1000)
    slider.resize(400, 40)
    slider.resizeEvent()

    released = []
    slider.sliderReleased.connect(lambda: released.append(slider.isDragging()))

    def _start_drag() -> None:
        ev = QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            QtCore.QPointF(100.0, 25.0),
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
        slider.mousePressEvent(ev)
        assert slider.isDragging() is True

    _start_drag()
    slider.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.FocusOut))
    assert slider.isDragging() is False
    assert len(released) == 1

    _start_drag()
    slider.hideEvent(QtGui.QHideEvent())
    assert slider.isDragging() is False
    assert len(released) == 2

    _start_drag()
    slider.setEnabled(False)
    assert slider.isDragging() is False
    assert len(released) == 3
    slider.setEnabled(True)

    ungrab_type = getattr(QtCore.QEvent, "UngrabMouse", None)
    if ungrab_type is not None:
        _start_drag()
        slider.event(QtCore.QEvent(ungrab_type))
        assert slider.isDragging() is False
        assert len(released) == 4

    # Dirty unsaved-change cancel during slider scrub must cancel drag and never resume playback.
    class _DirtyHost(FramePlaybackMixin):
        def __init__(self) -> None:
            self.num_frames = 1001
            self.frame_number = 25
            self.dirty = True
            self.isPlaying = True
            self._suppress_audio_seek = False
            self._is_slider_scrubbing = True
            self._resume_playback_after_scrub = True
            self.seekbar = slider
            self.frameJumpInput = None
            self.timeline_panel = None
            self.video_results_folder = None
            self.filename = "frame_25.png"
            self.video_loader = SimpleNamespace(get_time_stamp=lambda: 0.0)
            self.caption_widget = None
            self.scrub_states: list[bool] = []
            self.frame_loader = SimpleNamespace(
                request=lambda _f: None,
                set_scrubbing=lambda flag: self.scrub_states.append(bool(flag)),
            )
            self.start_calls = 0
            self.enrichment_calls: list[int] = []
            self.image = QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888)

        def mayContinue(self) -> bool:
            return False

        def startPlaying(self) -> None:
            self.start_calls += 1
            self.isPlaying = True

        def stopPlaying(self) -> None:
            self.isPlaying = False

        def _update_audio_playhead(self, _f: int) -> None:
            return

        def _active_audio_loader(self, ensure_ready: bool = False):  # noqa: ARG002
            return None

        def _update_embedding_query_frame(self) -> None:
            return

        def _run_frame_enrichment(
            self, *, frame_number: int, filename: Path, qimage
        ) -> bool:  # noqa: ARG002
            self.enrichment_calls.append(int(frame_number))
            return True

    host = _DirtyHost()
    slider.setValue(25)
    _start_drag()
    slider.sliderReleased.connect(host._on_seekbar_slider_released)
    assert host._confirm_unsaved_before_frame_change(200) is False
    assert slider.isDragging() is False
    assert host._is_slider_scrubbing is False
    assert host._resume_playback_after_scrub is False
    assert host.start_calls == 0
    assert slider.value() == 25
    assert False in host.scrub_states

    # When exact target frame is already rendered as scrub preview, release enriches in-place
    # without redundantly re-requesting a decode from frame_loader.
    requested: list[int] = []
    host.frame_loader = SimpleNamespace(
        request=lambda f: requested.append(int(f)),
        set_scrubbing=lambda _flag: None,
    )
    host._last_rendered_frame_number = 25
    host._last_rendered_was_scrub_preview = True
    host._on_seekbar_slider_released()
    assert requested == []
    assert host.enrichment_calls == [25]
    assert host._last_rendered_was_scrub_preview is False


def test_load_frame_thread_deduplicates_active_decode_and_uses_scrub_grab_skip() -> (
    None
):
    _ensure_qapp()
    import threading
    import numpy as np

    entered = threading.Event()
    allow_finish = threading.Event()
    calls: list[tuple[int, object]] = []

    class _BlockingLoader:
        def total_frames(self) -> int:
            return 200

        def load_frame(self, idx: int, *, max_forward_grab_skip=None):
            calls.append((int(idx), max_forward_grab_skip))
            if int(idx) == 40:
                entered.set()
                assert allow_finish.wait(timeout=5.0)
            arr = np.zeros((4, 4, 3), dtype=np.uint8)
            arr[:, :, 0] = int(idx) % 255
            return arr

        def get_time_stamp(self):
            return 0.0

    fl = LoadFrameThread(prefetch_enabled=False)
    emitted: list[int] = []
    fl.res_frame.connect(lambda idx, _img: emitted.append(int(idx)))
    fl.set_video_loader(_BlockingLoader())

    fl.request(40)
    worker = threading.Thread(target=fl.load)
    worker.start()
    assert entered.wait(timeout=5.0)

    # Requesting the same frame while it is actively being decoded must not enqueue a duplicate.
    fl.request(40)
    assert list(fl.frame_queue) == []
    allow_finish.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    _ensure_qapp().processEvents()

    assert emitted == [40]
    assert calls == [(40, None)]

    # Scrubbing mode passes widened max_forward_grab_skip to loaders that accept it.
    fl.set_scrubbing(True)
    fl.request(90)
    fl.load()
    assert calls[-1] == (90, LoadFrameThread._SCRUB_MAX_FORWARD_GRAB_SKIP)

    # Legacy loaders without max_forward_grab_skip kwarg must still work during scrubbing.
    class _LegacyLoader:
        def total_frames(self) -> int:
            return 200

        def load_frame(self, idx: int):
            arr = np.zeros((4, 4, 3), dtype=np.uint8)
            arr[:, :, 1] = int(idx) % 255
            return arr

    fl.set_video_loader(_LegacyLoader())
    fl.set_scrubbing(True)
    fl.request(12)
    fl.load()
    assert emitted[-1] == 12


def test_cv2video_load_frame_supports_per_call_max_forward_grab_skip() -> None:
    import threading
    import cv2
    import numpy as np
    from annolid.core.media.video import CV2Video

    class _FakeCap:
        def __init__(self, total: int = 100) -> None:
            self.total = total
            self.pos = 0
            self.grab_calls = 0
            self.seek_calls = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop_id: int) -> float:
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                return float(self.pos)
            if prop_id == cv2.CAP_PROP_FPS:
                return 30.0
            if prop_id == cv2.CAP_PROP_POS_MSEC:
                return (self.pos / 30.0) * 1000.0
            return 0.0

        def set(self, prop_id: int, val: float) -> bool:
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(val)
                self.seek_calls += 1
                return True
            return False

        def grab(self) -> bool:
            if self.pos >= self.total:
                return False
            self.pos += 1
            self.grab_calls += 1
            return True

        def read(self):
            if self.pos >= self.total:
                return False, None
            frame = np.full((4, 4, 3), self.pos % 255, dtype=np.uint8)
            self.pos += 1
            return True, frame

        def release(self) -> None:
            return

    video = CV2Video.__new__(CV2Video)
    video.video_file = Path("fake.mp4")
    video.cap = _FakeCap(100)
    video._lock = threading.RLock()
    video._released = False
    video._frame_count = 100
    video.frame_count = 100
    video._fps = 30.0
    video.current_frame_timestamp_msec = None
    video.current_frame_timestamp = None
    video._last_frame_index = None
    video._next_frame_index = 0
    video._max_forward_grab_skip = 16
    video._grab_skip_disabled = False
    video._cache_first_frame = False
    video._first_frame = None
    video._first_frame_timestamp_msec = None
    video._width = 4
    video._height = 4

    # Frame 0 -> sequential read (next_expected=1).
    video.load_frame(0)
    assert video.cap.seek_calls == 0

    # Jump 1 -> 30 (delta=29 > default 16) falls back to explicit seek.
    video.load_frame(30)
    assert video.cap.seek_calls == 1
    assert video.cap.grab_calls == 0

    # Jump 31 -> 55 (delta=24 <= 48) with scrub override grabs forward instead of seeking.
    video.load_frame(55, max_forward_grab_skip=48)
    assert video.cap.seek_calls == 1
    assert video.cap.grab_calls == 24

    # Explicit opt-out (_max_forward_grab_skip=0) is never overridden by caller hint.
    video._max_forward_grab_skip = 0
    video._grab_skip_disabled = True
    video.load_frame(65, max_forward_grab_skip=48)
    assert video.cap.seek_calls == 2


def test_zone_cache_invalidation_detects_inplace_json_edit(tmp_path: Path) -> None:
    _ensure_qapp()
    folder = tmp_path / "clip"
    folder.mkdir()
    img_path = folder / "clip_000000000.png"
    json_path = folder / "clip_000000000.json"
    img_path.write_bytes(b"")
    json_path.write_text(json.dumps({"shapes": []}), encoding="utf-8")

    class _ZoneHost(AnnotationLoadingMixin):
        def __init__(self) -> None:
            self.canvas = SimpleNamespace(shapes=[])
            self.zone_path = None
            self.video_file = str(tmp_path / "clip.mp4")
            self.filename = str(folder / "clip_000000010.png")
            self._display_zones_on_all_frames = True

    host = _ZoneHost()
    assert host._persistent_zone_shapes_for_frame(folder / "clip_000000010.png") == []

    # Edit existing JSON in place (parent directory mtime stays unchanged on NTFS/ext4/APFS).
    zone = build_zone_shape("new_zone", [[1.0, 1.0], [5.0, 1.0], [5.0, 5.0]])
    json_path.write_text(json.dumps({"shapes": [zone]}), encoding="utf-8")

    # Explicit invalidation (wired into saveLabels / ZonePanelWidget) refreshes immediately.
    host._invalidate_zone_overlay_cache(folder)
    refreshed = host._persistent_zone_shapes_for_frame(folder / "clip_000000010.png")
    assert [s.label for s in refreshed] == ["new_zone"]


def test_cold_store_deferral_guard_and_fallback_prevent_orphaned_frame0(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin

    results_dir = tmp_path / "long_vid"
    results_dir.mkdir()
    store_path = results_dir / "long_vid_annotations.ndjson"
    store_path.write_text('{"frame":0,"shapes":[]}\n', encoding="utf-8")
    AnnotationStore.invalidate_cache()

    class _Host(CanvasWorkflowMixin):
        _COLD_STORE_DEFER_BYTES = 1

        def __init__(self, controller) -> None:
            self.tracking_data_controller = controller
            self.video_results_folder = results_dir
            self.frame_number = 0
            self.filename = str(results_dir / "long_vid_000000000.png")
            self.enriched: list[int] = []

        def _run_frame_enrichment(
            self, *, frame_number: int, filename: Path, qimage
        ) -> bool:  # noqa: ARG002
            self.enriched.append(int(frame_number))
            return True

    # Without tracking_data_controller, deferral must not activate.
    host_no_ctrl = _Host(controller=None)
    assert (
        host_no_ctrl._should_defer_cold_store_enrichment(
            frame_number=0,
            filename=Path(host_no_ctrl.filename),
        )
        is False
    )

    # With an idle tracking_data_controller, fallback applies pending enrichment safely.
    idle_ctrl = SimpleNamespace(is_sidecar_loading=lambda: False)
    host_idle = _Host(controller=idle_ctrl)
    assert (
        host_idle._should_defer_cold_store_enrichment(
            frame_number=0,
            filename=Path(host_idle.filename),
        )
        is True
    )
    qimg = QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888)
    host_idle._pending_initial_store_enrichment = (0, host_idle.filename, qimg)
    host_idle._cold_store_fallback_token = "tok1"
    host_idle._run_cold_store_enrichment_fallback(
        token="tok1",
        frame_number=0,
        filename=host_idle.filename,
    )
    assert host_idle.enriched == [0]
    assert host_idle._pending_initial_store_enrichment is None


def test_optical_flow_indexer_handles_realistic_layouts_without_json_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    flow_path = tmp_path / "realistic_optical_flow.ndjson"
    huge_b64 = "A" * 120000
    records = [
        # Standard flow_runner.py layout: flow_dx_raw & flow_dy_raw precede flow_mag_raw.
        {
            "otherData": {
                "flow_dx_raw": {
                    "dtype": "int16",
                    "shape": [64, 64],
                    "scale": {"min": -5.0, "max": 99.0},
                    "data": huge_b64,
                },
                "flow_dy_raw": {
                    "dtype": "int16",
                    "shape": [64, 64],
                    "scale": {"min": -5.0, "max": 88.0},
                    "data": huge_b64,
                },
                "flow_mag_raw": {
                    "dtype": "uint16",
                    "shape": [64, 64],
                    "scale": {"min": 0.0, "max": 6.5},
                    "compressed": True,
                    "data": huge_b64,
                },
            },
            "frame_index": 0,
            "video_name": "vid",
        },
        # Sorted-keys layout: huge "data" precedes "scale" inside flow_mag_raw.
        {
            "frame_index": 1,
            "otherData": {
                "flow_mag_raw": {
                    "compressed": True,
                    "data": huge_b64,
                    "dtype": "uint16",
                    "scale": {"max": 11.25, "min": 0.0},
                    "shape": [64, 64],
                }
            },
        },
        # flow_mag_raw without scale followed by flow_dx_raw WITH scale: must NOT steal dx scale.
        {
            "frame_index": 2,
            "otherData": {
                "flow_mag_raw": {"dtype": "float32", "data": huge_b64},
                "flow_dx_raw": {
                    "dtype": "int16",
                    "scale": {"min": -1.0, "max": 77.0},
                    "data": huge_b64,
                },
            },
        },
    ]
    with flow_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _fail_loads(*_args, **_kwargs):
        raise AssertionError("json.loads should not run on realistic flow records")

    monkeypatch.setattr("annolid.gui.widgets.optical_flow_tool.json.loads", _fail_loads)

    resolved_path, offsets, global_mag_max, bad_lines = (
        OpticalFlowTool.index_flow_ndjson_file(flow_path)
    )
    assert resolved_path == flow_path
    assert sorted(offsets.keys()) == [0, 1, 2]
    assert bad_lines == 0
    # Max of [6.5, 11.25] (must not include 77.0 / 88.0 / 99.0 from flow_dx_raw/flow_dy_raw).
    assert global_mag_max == pytest.approx(11.25)


def test_embedding_widget_defers_hidden_large_list_and_timeline_coalesces_signal(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    from annolid.gui.widgets.embedding_search_widget import EmbeddingSearchWidget
    from annolid.gui.widgets.timeline_panel import (
        TimelineEvent,
        TimelineModel,
        TimelineTrack,
    )

    widget = EmbeddingSearchWidget()
    assert widget.isVisible() is False
    files = [tmp_path / f"frame_{i:06d}.png" for i in range(600)]
    widget.set_files(files)
    assert widget._file_list_dirty is True
    assert widget._file_list.count() == 0

    widget.show()
    assert widget._file_list_dirty is False
    assert widget._file_list.count() == 600
    widget.close()

    model = TimelineModel()
    changes = {"count": 0}
    model.changed.connect(lambda: changes.__setitem__("count", changes["count"] + 1))
    model.set_tracks_and_events(
        [TimelineTrack(track_id="b1", label="b1")],
        [TimelineEvent(track_id="b1", start_frame=0, end_frame=10, label="b1")],
    )
    assert changes["count"] == 1
    assert len(model.tracks) == 1
    assert len(model.events) == 1


def test_video_slider_click_suppresses_release_jitter_and_accepts_edge_clicks() -> None:
    _ensure_qapp()
    slider = VideoSlider(min=0, max=100_000)
    slider.resize(400, 40)
    slider.resizeEvent()

    emitted: list[int] = []
    slider.valueChanged.connect(emitted.append)

    # Pure click with 2px finger drift before release must not jump/double-seek.
    slider.mousePressEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            QtCore.QPointF(200.0, 25.0),
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    assert slider.isDragging() is True
    assert slider.hasDragged() is False
    clicked_frame = int(slider.value())
    assert len(emitted) == 1

    # 2px sub-threshold move is ignored as click jitter.
    slider.mouseMoveEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseMove,
            QtCore.QPointF(202.0, 25.0),
            QtCore.Qt.NoButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    assert slider.hasDragged() is False
    assert int(slider.value()) == clicked_frame
    assert len(emitted) == 1

    slider.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            QtCore.QPointF(202.0, 25.0),
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )
    assert slider.isDragging() is False
    assert slider.hasDragged() is False
    assert int(slider.value()) == clicked_frame
    assert len(emitted) == 1

    # Click in the bottom-right margin of the widget rect (outside shrunk box_rect) still works.
    margin_pt = QtCore.QPointF(float(slider.width() - 1), float(slider.height() - 1))
    slider.mousePressEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            margin_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    slider.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            margin_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )
    assert int(slider.value()) == 100_000


def test_slider_click_overlaps_decode_and_renders_immediately_without_flash() -> None:
    _ensure_qapp()
    from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin

    slider = VideoSlider(min=0, max=10_000)
    slider.resize(400, 40)
    slider.resizeEvent()

    events_order: list[str] = []

    class _FakeCanvas:
        def __init__(self) -> None:
            self.shapes = []
            self.defer_flags: list[bool] = []

        def setEnabled(self, _e: bool) -> None:
            return

        def setPatchSimilarityOverlay(self, _o) -> None:
            return

        def loadPixmap(self, _pix, *, defer_ai_sync: bool = False) -> None:
            self.defer_flags.append(bool(defer_ai_sync))

    class _ClickHost(FramePlaybackMixin, CanvasWorkflowMixin):
        def __init__(self) -> None:
            self.num_frames = 10_001
            self.frame_number = 0
            self.isPlaying = False
            self._suppress_audio_seek = False
            self.video_results_folder = None
            self.filename = ""
            self.video_file = "/tmp/long.mp4"
            self.video_loader = SimpleNamespace(get_time_stamp=lambda: 0.0)
            self.canvas = _FakeCanvas()
            self._viewer_stack = None
            self._config = {"keep_prev": False, "keep_prev_scale": False}
            self._fit_window_applied_video_key = "/tmp/long.mp4"
            self.zoom_values = {}
            self.zoomMode = 0
            self.zoomWidget = SimpleNamespace(value=lambda: 100)
            self.scroll_values = {}
            self.caption_widget = None
            self.seekbar = slider
            self.frameJumpInput = None
            self.timeline_panel = SimpleNamespace(
                set_current_frame=lambda f: events_order.append(f"timeline:{f}")
            )
            self.requests: list[int] = []
            self.frame_loader = SimpleNamespace(
                request=lambda f: (
                    self.requests.append(int(f)),
                    events_order.append(f"decode:{f}"),
                ),
                set_scrubbing=lambda _flag: None,
            )
            self.enriched: list[int] = []

        def resetState(self, clear_trails: bool = True) -> None:  # noqa: ARG002
            return

        def _deactivate_pca_map(self) -> None:
            return

        def setClean(self) -> None:
            return

        def setFitWindow(self, _v: bool) -> None:
            return

        def adjustScale(self, initial: bool = False) -> None:  # noqa: ARG002
            return

        def setZoom(self, _v: int) -> None:
            return

        def setScroll(self, _o, _v) -> None:
            return

        def _update_audio_playhead(self, _f: int) -> None:
            return

        def _active_audio_loader(self, ensure_ready: bool = False):  # noqa: ARG002
            return None

        def _update_embedding_query_frame(self) -> None:
            events_order.append(f"side:{self.frame_number}")

        def _run_frame_enrichment(
            self, *, frame_number: int, filename: Path, qimage
        ) -> bool:  # noqa: ARG002
            self.enriched.append(int(frame_number))
            return True

    host = _ClickHost()
    slider.sliderPressed.connect(host._on_seekbar_slider_pressed)
    slider.sliderReleased.connect(host._on_seekbar_slider_released)
    slider.valueChanged.connect(host.set_frame_number)

    # Direct programmatic jump starts decode BEFORE timeline & side panels.
    host.set_frame_number(42)
    assert events_order == ["decode:42", "timeline:42", "side:42"]

    # Click on slider bar without dragging: decode starts immediately on press.
    host.requests.clear()
    host.enriched.clear()
    click_pt = QtCore.QPointF(200.0, 25.0)
    slider.mousePressEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            click_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    target = int(host.frame_number)
    assert host.requests == [target]

    # A stale frame from an earlier click is dropped while holding a pure click.
    qimg = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888)
    host._on_frame_loaded(42, qimg)
    assert host.enriched == []

    # Exact clicked frame paints with full enrichment immediately (no blank scrub flash)
    # and defers heavy AI model sync for video frames.
    host._on_frame_loaded(target, qimg)
    assert host.enriched == [target]
    assert host._last_rendered_was_scrub_preview is False
    assert host.canvas.defer_flags[-1] is True

    # Mouse release does not re-request decode or redundantly re-enrich.
    slider.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            click_pt,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )
    assert host.requests == [target]
    assert host.enriched == [target]


def test_canvas_load_pixmap_defers_ai_and_sam_encoding_when_requested() -> None:
    _ensure_qapp()
    import numpy as np
    from annolid.gui.widgets.canvas import Canvas

    class _TrackingAiModel:
        def __init__(self) -> None:
            self.calls = 0

        def set_image(self, image) -> None:  # noqa: ARG002
            self.calls += 1

    class _TrackingSamPredictor:
        def __init__(self) -> None:
            self.set_image_calls = 0

        def set_image(self, image) -> None:  # noqa: ARG002
            self.set_image_calls += 1

        def predict(self, **_kwargs):
            mask = np.ones((1, 8, 8), dtype=bool)
            scores = np.array([1.0], dtype=np.float32)
            logits = np.zeros((1, 4, 4), dtype=np.float32)
            return mask, scores, logits

    canvas = Canvas()
    try:
        ai_model = _TrackingAiModel()
        sam_pred = _TrackingSamPredictor()
        canvas._ai_model = ai_model
        canvas.sam_predictor = sam_pred
        canvas.sam_config = {"maxside": 512}
        canvas.createMode = "polygonSAM"

        img = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB32)
        img.fill(QtGui.QColor(30, 60, 90))
        canvas.loadPixmap(
            QtGui.QPixmap.fromImage(img),
            clear_shapes=True,
            defer_ai_sync=True,
        )

        # Neither encoder runs synchronously during video frame navigation.
        assert ai_model.calls == 0
        assert sam_pred.set_image_calls == 0
        assert canvas._ai_model_image_dirty is True
        assert canvas._sam_embedding_dirty is True

        # Lazy sync runs on first AI prompt and first legacy SAM prompt.
        assert canvas._ensure_ai_model_initialized() is True
        assert ai_model.calls == 1
        assert canvas._ai_model_image_dirty is False

        canvas.samPrompt(np.array([[2.0, 2.0]]), np.array([1]))
        assert sam_pred.set_image_calls == 1
        assert canvas._sam_embedding_dirty is False
    finally:
        canvas.close()


def test_load_predict_shapes_reads_ndjson_store_once_per_clicked_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    results_dir = tmp_path / "clip"
    results_dir.mkdir()
    store = AnnotationStore(results_dir / "clip_annotations.ndjson")
    store.put_frame(
        15,
        {
            "version": "annolid",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "shape_type": "polygon",
                    "points": [[1.0, 1.0], [5.0, 1.0], [5.0, 5.0]],
                }
            ],
            "imagePath": "clip_000000015.png",
            "otherData": {},
        },
    )

    class _LoadHost(AnnotationLoadingMixin):
        def __init__(self) -> None:
            self.video_results_folder = results_dir
            self.annotation_dir = results_dir
            self.video_file = str(tmp_path / "clip.mp4")
            self.filename = str(results_dir / "clip_000000015.png")
            self.caption_widget = None
            self.zone_path = None
            self._display_zones_on_all_frames = False
            self._pred_res_folder_suffix = "_pred"
            self._config = {"keep_prev": False, "label_flags": None}
            self.frame_number = 15
            self.num_frames = 100
            self.canvas = SimpleNamespace(
                shapes=[],
                shapesBackups=[],
                setBehaviorText=lambda _v: None,
                setCaption=lambda _v: None,
            )
            self.loaded: list = []

        def loadShapes(self, shapes, replace=True) -> None:  # noqa: ARG002
            self.loaded = list(shapes)

        def update_flags_from_file(self, _lf) -> None:
            return

        def _enqueue_neighbor_label_prefetch(self, _f, _p) -> None:
            return

    host = _LoadHost()
    orig_fast = AnnotationStore.get_frame_fast
    calls = {"count": 0}

    def _counting_fast(self: AnnotationStore, frame_idx: int):
        calls["count"] += 1
        return orig_fast(self, frame_idx)

    monkeypatch.setattr(AnnotationStore, "get_frame_fast", _counting_fast)

    assert host.loadPredictShapes(15, str(results_dir / "clip_000000015.png")) is True
    assert len(host.loaded) == 1
    assert host.loaded[0].label == "mouse"
    assert calls["count"] == 1


def test_frame_selection_queue_set_current_frame_skips_unqueued_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    widget = FrameSelectionQueueWidget()
    widget._items_by_frame = {10: SimpleNamespace(frame_index=10)}
    item_calls = {"count": 0}
    orig_item = widget.frame_list.item

    def _counting_item(row: int):
        item_calls["count"] += 1
        return orig_item(row)

    monkeypatch.setattr(widget.frame_list, "item", _counting_item)
    widget.set_current_frame(999)
    assert item_calls["count"] == 0


def test_video_slider_linux_x11_modifiers_and_sloppy_focus_drag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    slider = VideoSlider(min=0, max=1000)
    slider.resize(400, 40)
    slider.resizeEvent()

    linux_extra_mods = QtCore.Qt.KeypadModifier
    group_switch = getattr(QtCore.Qt, "GroupSwitchModifier", None)
    if group_switch is not None:
        linux_extra_mods = linux_extra_mods | group_switch

    # Left-clicking with NumLock/Keypad/XKB GroupSwitch bits set must still seek & drag.
    slider.mousePressEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            QtCore.QPointF(200.0, 25.0),
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            linux_extra_mods,
        )
    )
    assert slider.isDragging() is True
    assert int(slider.value()) > 0

    # Linux focus-follows-mouse hover FocusOut while LeftButton is held preserves drag.
    monkeypatch.setattr(
        QtWidgets.QApplication,
        "mouseButtons",
        staticmethod(lambda: QtCore.Qt.LeftButton),
    )
    slider.focusOutEvent(
        QtGui.QFocusEvent(QtCore.QEvent.FocusOut, QtCore.Qt.MouseFocusReason)
    )
    assert slider.isDragging() is True

    # Modal/popup FocusOut still cancels the drag even if LeftButton is reported held.
    slider.focusOutEvent(
        QtGui.QFocusEvent(QtCore.QEvent.FocusOut, QtCore.Qt.PopupFocusReason)
    )
    assert slider.isDragging() is False


def test_linux_case_variant_behavior_csv_and_embedding_dir_symlink_guard(
    tmp_path: Path,
) -> None:
    from annolid.gui.mixins.behavior_interaction_mixin import BehaviorInteractionMixin

    # Case-variant uppercase .CSV sidecar must be discovered on case-sensitive Linux ext4/XFS.
    ts_upper = tmp_path / "trial_timestamps.CSV"
    ts_upper.write_text(
        "Recording time,Behavior,Event\n0.0,grooming,state start\n",
        encoding="utf-8",
    )
    dummy_window = SimpleNamespace(
        behavior_controller=SimpleNamespace(clear=lambda: None),
        behavior_log_widget=SimpleNamespace(clear=lambda: None),
        pinned_flags={},
        _df=None,
        _labels_df=None,
        video_results_folder=tmp_path / "trial",
    )
    controller = TrackingDataController(dummy_window)
    discovered = controller._discover_behavior_files(
        search_root=tmp_path,
        video_name="trial",
        allow_directory_scan=True,
    )
    assert ts_upper in discovered

    # _scan_embedding_image_files must skip directories and broken symlinks ending in .png.
    results_dir = tmp_path / "trial"
    results_dir.mkdir()
    real_img = results_dir / "trial_000000001.png"
    real_img.write_bytes(b"png")
    (results_dir / "subdir.png").mkdir()
    broken_link = results_dir / "dangling.png"
    try:
        os.symlink(results_dir / "nonexistent_target.png", broken_link)
    except (OSError, NotImplementedError):
        pass

    scanned = BehaviorInteractionMixin._scan_embedding_image_files(results_dir)
    assert [p.name for p in scanned] == ["trial_000000001.png"]


def test_sidecar_qthreads_avoid_pyqt5_incompatible_priority_kwarg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    import annolid.gui.controllers.tracking_data as tracking_data_mod

    started_calls: list[tuple[tuple, dict]] = []
    stack_sizes: list[int] = []

    class _StrictQThread:
        def __init__(self, _parent=None) -> None:
            self.started = SimpleNamespace(connect=lambda *_a, **_kw: None)
            self.finished = SimpleNamespace(connect=lambda *_a, **_kw: None)

        def setStackSize(self, size: int) -> None:
            stack_sizes.append(int(size))

        def start(self) -> None:  # Rejects keyword `priority=...` like Linux PyQt5 SIP
            started_calls.append(((), {}))

        def isRunning(self) -> bool:
            return False

        def quit(self) -> None:
            return

        def wait(self, _ms: int = 0) -> bool:
            return True

        def deleteLater(self) -> None:
            return

    monkeypatch.setattr(tracking_data_mod.QtCore, "QThread", _StrictQThread)
    monkeypatch.setattr(
        tracking_data_mod._TrackingSidecarWorker,
        "moveToThread",
        lambda self, _t: None,
    )

    video_path = tmp_path / "linux_vid.mp4"
    video_path.write_bytes(b"")
    ts_csv = tmp_path / "linux_vid_timestamps.csv"
    ts_csv.write_text("Recording time,Behavior,Event\n", encoding="utf-8")

    dummy_window = SimpleNamespace(
        behavior_controller=SimpleNamespace(clear=lambda: None),
        behavior_log_widget=SimpleNamespace(clear=lambda: None),
        pinned_flags={},
        _df=None,
        _labels_df=None,
        video_results_folder=tmp_path / "linux_vid",
    )
    controller = TrackingDataController(dummy_window)
    controller.load_tracking_results_async(tmp_path, str(video_path))

    assert len(started_calls) == 1
    assert stack_sizes and stack_sizes[0] >= 8 * 1024 * 1024


def test_encoder_profiles_enforce_seekable_gop_and_prefer_libx264_over_openh264() -> (
    None
):
    import annolid.utils.videos as videos_mod

    profiles = videos_mod._candidate_encoder_profiles(
        gop_size=videos_mod._resolve_encoder_gop_size(30.0)
    )
    names = [p.name for p in profiles]
    assert names[0] == "h264_videotoolbox"
    assert names.index("libx264") < names.index("libopenh264")
    for profile in profiles:
        assert "-g" in profile.args
        gop_idx = profile.args.index("-g")
        assert profile.args[gop_idx + 1] == "30"

    assert videos_mod._resolve_encoder_gop_size(120.0) == 60
    assert videos_mod._resolve_encoder_gop_size(15.0) == 15
    assert videos_mod._resolve_encoder_gop_size(None) == 30


def test_mp4_keyframe_index_parser_and_preemptible_same_gop_seek(
    tmp_path: Path,
) -> None:
    import struct
    import cv2
    import numpy as np
    from annolid.core.media.video import (
        FrameLoadCancelled,
        inspect_mp4_keyframe_index,
        read_capture_frame_bgr,
    )

    def _box(box_type: bytes, payload: bytes) -> bytes:
        return struct.pack(">I4s", 8 + len(payload), box_type) + payload

    def _make_minimal_mp4(
        path: Path,
        *,
        sample_count: int,
        stts_entries: list[tuple[int, int]],
        keyframes_1based: list[int] | None,
    ) -> None:
        hdlr = _box(b"hdlr", b"\x00" * 8 + b"vide" + b"\x00" * 12)
        stsz = _box(b"stsz", struct.pack(">III", 0, 0, sample_count))
        stts_body = struct.pack(">II", 0, len(stts_entries)) + b"".join(
            struct.pack(">II", c, d) for c, d in stts_entries
        )
        stts = _box(b"stts", stts_body)
        stbl_children = stsz + stts
        if keyframes_1based is not None:
            stss_body = struct.pack(">II", 0, len(keyframes_1based)) + b"".join(
                struct.pack(">I", k) for k in keyframes_1based
            )
            stbl_children += _box(b"stss", stss_body)
        stbl = _box(b"stbl", stbl_children)
        minf = _box(b"minf", stbl)
        mdia = _box(b"mdia", hdlr + minf)
        trak = _box(b"trak", mdia)
        moov = _box(b"moov", trak)
        path.write_bytes(_box(b"ftyp", b"isom\x00\x00\x02\x00isom") + moov)

    one_kf_mp4 = tmp_path / "one_kf.mp4"
    _make_minimal_mp4(
        one_kf_mp4,
        sample_count=5000,
        stts_entries=[(5000, 512)],
        keyframes_1based=[1],
    )
    info_1kf = inspect_mp4_keyframe_index(one_kf_mp4)
    assert info_1kf is not None
    assert info_1kf.is_cfr is True
    assert info_1kf.keyframes == (0,)
    assert info_1kf.keyframe_count == 1
    assert info_1kf.max_gop == 5000

    vfr_mp4 = tmp_path / "vfr.mp4"
    _make_minimal_mp4(
        vfr_mp4,
        sample_count=100,
        stts_entries=[(50, 512), (50, 1024)],
        keyframes_1based=[1, 31, 61],
    )
    info_vfr = inspect_mp4_keyframe_index(vfr_mp4)
    assert info_vfr is not None
    assert info_vfr.is_cfr is False

    # Fake capture verifying same-GOP forward grab avoids cap.set and supports cancellation.
    class _FakeCap:
        def __init__(self) -> None:
            self.pos = 100
            self.set_calls: list[int] = []
            self.grab_calls = 0

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                return float(self.pos)
            return 0.0

        def set(self, prop: int, value: float) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
                self.set_calls.append(int(value))
            return True

        def grab(self) -> bool:
            self.pos += 1
            self.grab_calls += 1
            return True

        def read(self):
            idx = self.pos
            self.pos += 1
            frame = np.full((4, 4, 3), idx % 255, dtype=np.uint8)
            return True, frame

    cap = _FakeCap()
    # Jump 100 -> 250 on a single-keyframe CFR stream: must forward-grab without cap.set!
    ok, frame, next_expected, grab_disabled = read_capture_frame_bgr(
        cap,
        250,
        expected_next=100,
        max_forward_grab_skip=16,
        cfr_keyframe_indices=(0,),
    )
    assert ok is True
    assert frame is not None
    assert int(frame[0, 0, 0]) == 250
    assert next_expected == 251
    assert grab_disabled is False
    assert cap.set_calls == []
    assert cap.grab_calls == 150

    # Cooperative cancellation mid-grab preserves intermediate frame index.
    cap2 = _FakeCap()
    cap2.pos = 10
    checks = {"n": 0}

    def _cancel_after_two_checks() -> bool:
        checks["n"] += 1
        return checks["n"] >= 3

    with pytest.raises(FrameLoadCancelled) as exc_info:
        read_capture_frame_bgr(
            cap2,
            500,
            expected_next=10,
            max_forward_grab_skip=16,
            cfr_keyframe_indices=(0,),
            should_cancel=_cancel_after_two_checks,
        )
    assert exc_info.value.current_frame == 42
    assert cap2.pos == 42
    assert cap2.set_calls == []


def test_real_one_keyframe_mp4_same_gop_seek_is_pixel_exact(tmp_path: Path) -> None:
    import subprocess
    import cv2
    import numpy as np
    from annolid.core.media.video import CV2Video

    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pytest.skip("imageio_ffmpeg not installed")

    video_path = tmp_path / "single_keyframe.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=12",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "99999",
            "-keyint_min",
            "99999",
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            str(video_path),
        ],
        check=True,
    )

    reader = CV2Video(video_path)
    try:
        stats = reader.keyframe_seek_stats()
        assert stats["is_sparse"] is True
        assert stats["keyframe_count"] == 1
        assert stats["is_cfr"] is True

        _ = reader.load_frame(0)
        f180 = reader.load_frame(180)
        f260 = reader.load_frame(260)

        # Compare pixel-for-pixel against fresh explicit OpenCV CAP_PROP_POS_FRAMES seeks.
        ref_cap = cv2.VideoCapture(str(video_path))
        try:
            ref_cap.set(cv2.CAP_PROP_POS_FRAMES, 180)
            ok1, ref180 = ref_cap.read()
            assert ok1 and ref180 is not None
            assert np.array_equal(f180, cv2.cvtColor(ref180, cv2.COLOR_BGR2RGB))

            ref_cap.set(cv2.CAP_PROP_POS_FRAMES, 260)
            ok2, ref260 = ref_cap.read()
            assert ok2 and ref260 is not None
            assert np.array_equal(f260, cv2.cvtColor(ref260, cv2.COLOR_BGR2RGB))
        finally:
            ref_cap.release()
    finally:
        reader.release()


def test_load_frame_thread_cancels_superseded_seek_and_fast_stops() -> None:
    _ensure_qapp()
    import numpy as np
    from annolid.core.media.video import FrameLoadCancelled

    cancelled_frames: list[int] = []
    emitted: list[int] = []
    errors: list[tuple[int, str]] = []

    class _PreemptibleLoader:
        def total_frames(self) -> int:
            return 1000

        def load_frame(
            self,
            frame_number: int,
            *,
            max_forward_grab_skip=None,
            should_cancel=None,
            progress_callback=None,
        ):
            _ = max_forward_grab_skip, progress_callback
            if frame_number == 500 and callable(should_cancel):
                # Simulate a newer click arriving mid-seek.
                loader.request(600)
                if should_cancel():
                    cancelled_frames.append(500)
                    raise FrameLoadCancelled(current_frame=128)
            return np.full((8, 8, 3), int(frame_number) % 255, dtype=np.uint8)

    loader = LoadFrameThread(prefetch_enabled=False)
    loader.set_video_loader(_PreemptibleLoader())
    loader.res_frame.connect(lambda idx, _img: emitted.append(int(idx)))
    loader.frame_error.connect(lambda idx, msg: errors.append((int(idx), msg)))

    loader.request(500)
    loader._optimized_load()
    loader._optimized_load()

    assert cancelled_frames == [500]
    assert emitted == [600]
    assert errors == []

    # request_stop marks shutdown before blocking shutdown invocation.
    loader.request_stop()
    assert loader._shutting_down is True
    loader.shutdown()


def test_seek_status_indicator_and_duplicate_frame_paint_guard() -> None:
    _ensure_qapp()
    status_messages: list[str] = []
    cleared = {"count": 0}
    painted: list[int] = []

    class _DummyStatusBar:
        def showMessage(self, msg: str, _timeout: int = 0) -> None:
            status_messages.append(msg)

        def clearMessage(self) -> None:
            cleared["count"] += 1

    class _DummyPlaybackWindow(FramePlaybackMixin):
        def __init__(self) -> None:
            self.frame_number = 0
            self.num_frames = 1000
            self.isPlaying = False
            self.dirty = False
            self.filename = ""
            self.video_results_folder = None
            self.timeline_panel = None
            self.caption_widget = None
            self.seekbar = None
            self.frameJumpInput = None
            self.fps = 30.0
            self.image = None
            self._last_rendered_frame_number = None
            self._last_rendered_was_scrub_preview = False
            self._status_bar = _DummyStatusBar()
            self.video_loader = SimpleNamespace(
                keyframe_seek_stats=lambda: {"is_sparse": True, "max_gop": 1000}
            )
            self.frame_loader = SimpleNamespace(
                get_cached_frame=lambda _f: None,
                get_cached_timestamp=lambda _f: None,
                request=lambda _f: None,
            )

        def statusBar(self):
            return self._status_bar

        def _sync_frame_side_panels(self, _frame_number: int) -> None:
            return

        def image_to_canvas(self, qimage, _filename, frame_number) -> None:
            self.image = qimage
            painted.append(int(frame_number))

    win = _DummyPlaybackWindow()
    win.set_frame_number(500)
    win._on_seek_status_timeout()
    assert status_messages
    assert "500" in status_messages[-1]
    assert "sparse keyframes" in status_messages[-1]

    win._on_frame_seek_progress(500, 200, 2000)
    assert "(200/500)" in status_messages[-1]

    qimg = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888)
    win._on_frame_loaded(500, qimg)
    assert painted == [500]
    assert cleared["count"] >= 1

    # Duplicate delivery of the exact same completed QImage is skipped.
    win._on_frame_loaded(500, qimg)
    assert painted == [500]


def test_middle_frame_cold_store_defers_enrichment_and_prefetch_skips_cold_scan(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    from collections import deque
    from annolid.gui.mixins.annotation_loading_mixin import AnnotationLoadingMixin
    from annolid.gui.mixins.canvas_workflow_mixin import CanvasWorkflowMixin

    results_dir = tmp_path / "long_vid"
    results_dir.mkdir()
    store_path = results_dir / "long_vid_annotations.ndjson"
    store_path.write_text('{"frame":500,"shapes":[]}\n', encoding="utf-8")

    enrichment_calls: list[int] = []
    pixmap_loads: list[int] = []

    class _DummyCanvas:
        def __init__(self) -> None:
            self.shapes = []
            self._updates = True

        def updatesEnabled(self) -> bool:
            return self._updates

        def setUpdatesEnabled(self, flag: bool) -> None:
            self._updates = bool(flag)

        def update(self) -> None:
            return

        def setEnabled(self, _flag: bool) -> None:
            return

        def loadPixmap(self, _pixmap, defer_ai_sync: bool = False) -> None:
            _ = defer_ai_sync
            pixmap_loads.append(1)

    class _DummyWindow(CanvasWorkflowMixin, AnnotationLoadingMixin):
        _COLD_STORE_DEFER_BYTES = 1

        def __init__(self) -> None:
            self.canvas = _DummyCanvas()
            self._config = {"keep_prev": False, "keep_prev_scale": False}
            self.video_file = str(tmp_path / "long_vid.mp4")
            self.video_results_folder = results_dir
            self.video_loader = object()
            self.tracking_data_controller = SimpleNamespace(
                is_sidecar_loading=lambda: True
            )
            self._defer_first_frame_enrichment = False
            self._fit_window_applied_video_key = self.video_file
            self.zoomMode = 0
            self.zoom_values = {}
            self.scroll_values = {}
            self.zoomWidget = SimpleNamespace(value=lambda: 100)
            self.frame_number = 500
            self.filename = str(results_dir / "long_vid_000000500.png")

        def resetState(self, clear_trails: bool = False) -> None:
            _ = clear_trails

        def _deactivate_pca_map(self) -> None:
            return

        def setClean(self) -> None:
            return

        def adjustScale(self, initial: bool = False) -> None:
            _ = initial

        def setFitWindow(self, _flag: bool) -> None:
            return

        def _run_frame_enrichment(self, *, frame_number: int, filename, qimage) -> bool:
            _ = filename, qimage
            enrichment_calls.append(int(frame_number))
            return True

    win = _DummyWindow()
    AnnotationStore.invalidate_cache(store_path)
    qimg = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888)

    # Clicking middle frame 500 while store is cold paints immediately without blocking.
    win.image_to_canvas(qimg, Path(win.filename), 500)
    assert pixmap_loads == [1]
    assert enrichment_calls == []
    assert win._pending_initial_store_enrichment is not None
    assert win._pending_initial_store_enrichment[0] == 500
    assert win.canvas.updatesEnabled() is True

    # Neighbor label prefetch must NOT synchronously scan the cold store on the GUI thread.
    prefetched: list[int] = []
    win._prefetch_label_for_frame = lambda idx, _p: prefetched.append(int(idx))
    win._frame_label_prefetch_queue = deque([501, 502])
    win._frame_label_prefetch_active = True
    win._drain_label_prefetch_queue(Path(win.filename), video_token=win.video_file)
    assert prefetched == []
    assert list(win._frame_label_prefetch_queue) == []

    # Once background indexing finishes, applying pending enrichment populates frame 500.
    win._apply_pending_initial_store_enrichment()
    assert enrichment_calls == [500]


def test_seek_proxy_gating_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from annolid.core.media.seek_proxy import (
        build_seek_proxy,
        should_build_seek_proxy,
    )

    monkeypatch.setenv("ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY", "1")
    assert (
        should_build_seek_proxy(
            keyframe_stats={"is_cfr": True, "is_sparse": True, "max_gop": 72430},
            total_frames=72430,
        )
        is True
    )
    assert (
        should_build_seek_proxy(
            keyframe_stats={"is_cfr": False, "is_sparse": True, "max_gop": 72430},
            total_frames=72430,
        )
        is False
    )
    assert (
        should_build_seek_proxy(
            keyframe_stats={"is_cfr": True, "is_sparse": False, "max_gop": 30},
            total_frames=72430,
        )
        is False
    )
    assert (
        should_build_seek_proxy(
            keyframe_stats={"is_cfr": True, "is_sparse": True, "max_gop": 400},
            total_frames=400,
        )
        is False
    )

    monkeypatch.setenv("ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY", "0")
    assert (
        should_build_seek_proxy(
            keyframe_stats={"is_cfr": True, "is_sparse": True, "max_gop": 72430},
            total_frames=72430,
        )
        is False
    )

    monkeypatch.setenv("ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY", "1")
    fake_video = tmp_path / "sparse.mp4"
    fake_video.write_bytes(b"placeholder")
    cancel_evt = threading.Event()
    cancel_evt.set()
    res = build_seek_proxy(
        fake_video,
        expected_frames=1000,
        cache_dir=tmp_path / "cache",
        cancel_event=cancel_evt,
    )
    assert res.cancelled is True
    assert res.proxy_path is None


def test_real_sparse_keyframe_mp4_builds_verified_seek_proxy_and_reuses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    from annolid.core.media.seek_proxy import (
        build_seek_proxy,
        resolve_cached_seek_proxy,
    )
    from annolid.core.media.video import CV2Video
    from annolid.gui.mixins.video_workflow_mixin import VideoWorkflowMixin

    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pytest.skip("imageio_ffmpeg not installed")

    cache_dir = tmp_path / "proxy_cache"
    monkeypatch.setenv("ANNOLID_SEEK_PROXY_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("ANNOLID_SPARSE_KEYFRAME_SEEK_PROXY", "1")

    # 21s @ 30fps = 630 frames with 1 single keyframe (triggers sparse-keyframe proxy).
    src_video = tmp_path / "iFNAc37_MC1_fix.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30:duration=21",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "99999",
            "-keyint_min",
            "99999",
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            str(src_video),
        ],
        check=True,
    )
    orig_stat = src_video.stat()

    orig_reader = CV2Video(src_video)
    try:
        assert orig_reader.keyframe_seek_stats()["is_sparse"] is True
        total_frames = orig_reader.total_frames()
        width = orig_reader._width
        height = orig_reader._height
    finally:
        orig_reader.release()

    result = build_seek_proxy(
        src_video,
        expected_frames=total_frames,
        expected_width=width,
        expected_height=height,
        cache_dir=cache_dir,
        ffmpeg_binary=ffmpeg,
    )
    assert result.cancelled is False
    assert result.from_cache is False
    assert result.proxy_path is not None and result.proxy_path.is_file()

    # Original video file must remain completely untouched.
    after_stat = src_video.stat()
    assert after_stat.st_size == orig_stat.st_size
    assert after_stat.st_mtime_ns == orig_stat.st_mtime_ns

    # Cached proxy resolves immediately and VideoWorkflowMixin opens onto it directly.
    cached = resolve_cached_seek_proxy(
        src_video,
        expected_frames=total_frames,
        expected_width=width,
        expected_height=height,
        cache_dir=cache_dir,
    )
    assert cached == result.proxy_path

    reused_loader = VideoWorkflowMixin._create_video_loader(str(src_video))
    try:
        assert reused_loader.video_file == result.proxy_path.resolve()
        assert getattr(reused_loader, "source_video_file", None) == src_video
        stats = reused_loader.keyframe_seek_stats()
        assert stats["is_sparse"] is False
        assert stats["max_gop"] is not None and int(stats["max_gop"]) <= 60
        assert reused_loader.total_frames() == total_frames
        frame_mid = reused_loader.load_frame(total_frames // 2)
        frame_back = reused_loader.load_frame(total_frames // 4)
        assert frame_mid.shape == (120, 160, 3)
        assert frame_back.shape == (120, 160, 3)
    finally:
        reused_loader.release()


def test_load_frame_thread_swap_video_loader_and_sparse_backward_prefetch_guard() -> (
    None
):
    _ensure_qapp()
    import numpy as np
    from annolid.core.media.video import FrameLoadCancelled

    released: list[str] = []
    emitted: list[tuple[int, int]] = []

    class _SparseSlowLoader:
        def total_frames(self) -> int:
            return 2000

        def keyframe_seek_stats(self) -> dict[str, object]:
            return {"is_sparse": True, "is_cfr": True, "max_gop": 2000}

        def load_frame(
            self,
            frame_number: int,
            *,
            max_forward_grab_skip=None,
            should_cancel=None,
            progress_callback=None,
        ):
            _ = max_forward_grab_skip, progress_callback
            if frame_number == 900 and callable(should_cancel):
                # Hot-swap onto fast proxy mid-seek!
                loader.swap_video_loader(fast_proxy, release_previous=True)
                if should_cancel():
                    raise FrameLoadCancelled(current_frame=100)
            return np.full((8, 8, 3), 11, dtype=np.uint8)

        def release(self) -> None:
            released.append("slow")

    class _FastProxyLoader:
        def total_frames(self) -> int:
            return 2000

        def keyframe_seek_stats(self) -> dict[str, object]:
            return {"is_sparse": False, "is_cfr": True, "max_gop": 30}

        def load_frame(
            self,
            frame_number: int,
            *,
            max_forward_grab_skip=None,
            should_cancel=None,
            progress_callback=None,
        ):
            _ = frame_number, max_forward_grab_skip, should_cancel, progress_callback
            return np.full((8, 8, 3), 77, dtype=np.uint8)

        def release(self) -> None:
            released.append("fast")

    slow_loader = _SparseSlowLoader()
    fast_proxy = _FastProxyLoader()

    loader = LoadFrameThread(prefetch_enabled=True, prefetch_ahead=2)
    loader.set_video_loader(slow_loader)

    # Backward step on sparse-keyframe stream must NOT enqueue backward idle prefetch.
    with loader.working_lock:
        loader._last_request_step = -1
        assert loader._enqueue_prefetch_locked(500) is False
        assert list(loader._prefetch_queue) == []
        # Forward sequential step still prefetches normally.
        loader._last_request_step = 1
        assert loader._enqueue_prefetch_locked(500) is True
        assert list(loader._prefetch_queue) == [501, 502]
        loader._prefetch_queue.clear()
        loader._prefetch_scheduled = False

    loader.res_frame.connect(
        lambda idx, img: emitted.append((int(idx), int(img.pixelColor(0, 0).red())))
    )
    # Seed cache with frame 0 to verify swap preserves cached frames.
    loader.request(0)
    loader._optimized_load()
    assert loader.get_cached_frame(0) is not None

    # Request frame 900 -> mid-seek swap cancels slow decode and re-queues onto fast proxy.
    loader.request(900)
    loader._optimized_load()
    loader._optimized_load()
    loader._release_retired_loaders()

    assert loader.get_cached_frame(0) is not None
    assert (900, 77) in emitted
    assert "slow" in released
    loader.shutdown()
    assert "fast" in released


def test_seek_proxy_ffmpeg_sync_probe_odd_dims_nvenc_and_tmp_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import time
    import annolid.core.media.seek_proxy as sp

    # 1. FFmpeg 5.1+/8.x vs 4.x passthrough sync option detection (must query `-h long`).
    sp._PASSTHROUGH_SYNC_ARGS_CACHE.clear()
    seen_help_cmds: list[list[str]] = []

    def _fake_help_fps_mode(cmd, *_a, **_kw):
        seen_help_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd, 0, stdout="  -fps_mode[:<stream_spec>]  set framerate mode", stderr=""
        )

    monkeypatch.setattr(sp.subprocess, "run", _fake_help_fps_mode)
    assert sp._resolve_passthrough_sync_args("/fake/ffmpeg8") == (
        "-fps_mode",
        "passthrough",
    )
    assert seen_help_cmds[-1] == ["/fake/ffmpeg8", "-hide_banner", "-h", "long"]

    monkeypatch.setattr(
        sp.subprocess,
        "run",
        lambda cmd, *_a, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout="  -vsync  video sync method", stderr=""
        ),
    )
    assert sp._resolve_passthrough_sync_args("/fake/ffmpeg4") == ("-vsync", "0")

    monkeypatch.setattr(
        sp.subprocess,
        "run",
        lambda cmd, *_a, **_kw: subprocess.CompletedProcess(
            cmd, 0, stdout="  -codec  force codec", stderr=""
        ),
    )
    assert sp._resolve_passthrough_sync_args("/fake/ffmpeg_minimal") == ()

    # 2. Odd-dimension videos pick yuv444p libx264; Linux even-dim tries h264_nvenc with -rc vbr.
    odd_profiles = sp._proxy_encoder_candidates(
        30, expected_width=641, expected_height=480, lossless=False
    )
    assert [name for name, _ in odd_profiles] == ["libx264"]
    assert "yuv444p" in odd_profiles[0][1]

    monkeypatch.setattr(sp.sys, "platform", "linux")
    linux_profiles = sp._proxy_encoder_candidates(
        30, expected_width=640, expected_height=480, lossless=False
    )
    assert linux_profiles[0][0] == "h264_nvenc"
    assert "-rc" in linux_profiles[0][1] and "vbr" in linux_profiles[0][1]
    assert "-cq" in linux_profiles[0][1] and "16" in linux_profiles[0][1]
    libx264_args = dict(linux_profiles)["libx264"]
    assert "-crf" in libx264_args and "16" in libx264_args

    # 3. Lossless cache key stays isolated from standard crf16 cache key.
    sample = tmp_path / "sample.mp4"
    sample.write_bytes(b"video")
    p_std = sp.seek_proxy_cache_path(sample, lossless=False, cache_dir=tmp_path)
    p_lossless = sp.seek_proxy_cache_path(sample, lossless=True, cache_dir=tmp_path)
    assert p_std is not None and p_lossless is not None and p_std != p_lossless

    # 4. Stale orphaned .tmp.*.mp4 files are swept while active recent .tmp files stay.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    stale_tmp = cache_dir / "dead.tmp.123.456.mp4"
    fresh_tmp = cache_dir / "active.tmp.999.111.mp4"
    stale_tmp.write_bytes(b"12345")
    fresh_tmp.write_bytes(b"12345")
    old_ts = time.time() - 7200.0
    os.utime(stale_tmp, (old_ts, old_ts))
    sp._prune_seek_proxy_cache(cache_dir, stale_tmp_age_sec=60.0)
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()


def test_seek_proxy_lossless_exactness_and_alignment_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import cv2
    import numpy as np
    from annolid.core.media.seek_proxy import build_seek_proxy, verify_seek_proxy

    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pytest.skip("imageio_ffmpeg not installed")

    cache_dir = tmp_path / "lossless_cache"
    monkeypatch.setenv("ANNOLID_SEEK_PROXY_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("ANNOLID_SEEK_PROXY_LOSSLESS", "1")

    src = tmp_path / "src_1kf.mp4"
    other = tmp_path / "different_content.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=128x96:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "9999",
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            str(src),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=128x96:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "30",
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            str(other),
        ],
        check=True,
    )

    # Alignment check must reject a visually mismatched proxy with identical dims/frames.
    assert (
        verify_seek_proxy(
            other,
            expected_frames=60,
            expected_width=128,
            expected_height=96,
            source_path=src,
        )
        is False
    )

    # Lossless mode produces bit-exact frame-for-frame proxy pixels (max_diff == 0).
    res = build_seek_proxy(
        src,
        expected_frames=60,
        expected_width=128,
        expected_height=96,
        cache_dir=cache_dir,
        ffmpeg_binary=ffmpeg,
    )
    assert res.proxy_path is not None and res.encoder == "libx264_lossless"

    cap_s = cv2.VideoCapture(str(src))
    cap_p = cv2.VideoCapture(str(res.proxy_path))
    try:
        cap_s.set(cv2.CAP_PROP_POS_FRAMES, 30)
        cap_p.set(cv2.CAP_PROP_POS_FRAMES, 30)
        ok_s, f_s = cap_s.read()
        ok_p, f_p = cap_p.read()
        assert ok_s and ok_p and f_s is not None and f_p is not None
        assert int(np.max(np.abs(f_s.astype(np.int16) - f_p.astype(np.int16)))) == 0
    finally:
        cap_s.release()
        cap_p.release()


def test_seek_proxy_hot_swap_guards_stale_video_and_frame_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.gui.mixins.video_workflow_mixin as vwm_mod
    from annolid.core.media.seek_proxy import SeekProxyBuildResult

    released: list[str] = []

    class _FakeProxyCV2:
        def __init__(self, path: str) -> None:
            self.video_file = Path(path)

        def total_frames(self) -> int:
            return 999  # Mismatches window's num_frames=1000

        def release(self) -> None:
            released.append(str(self.video_file))

    monkeypatch.setattr(vwm_mod.videos, "CV2Video", _FakeProxyCV2)

    orig_loader = object()

    class _DummyWindow(vwm_mod.VideoWorkflowMixin):
        def __init__(self) -> None:
            self.video_file = str(tmp_path / "a.mp4")
            self.num_frames = 1000
            self.video_loader = orig_loader
            self.frame_loader = None
            self._seek_proxy_token = "tok1"
            self._seek_proxy_video_filename = str(tmp_path / "a.mp4")

    win = _DummyWindow()
    win._handle_seek_proxy_finished(
        SeekProxyBuildResult(proxy_path=tmp_path / "proxy.mp4", from_cache=False),
        "tok1",
    )
    # Mismatched frame count must discard and release the proxy without swapping.
    assert win.video_loader is orig_loader
    assert released == [str(tmp_path / "proxy.mp4")]

    # Switched video must also ignore completion without opening proxy.
    released.clear()
    win._seek_proxy_token = "tok2"
    win._seek_proxy_video_filename = str(tmp_path / "old.mp4")
    win._handle_seek_proxy_finished(
        SeekProxyBuildResult(proxy_path=tmp_path / "proxy2.mp4", from_cache=False),
        "tok2",
    )
    assert win.video_loader is orig_loader
    assert released == []
