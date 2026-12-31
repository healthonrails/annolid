"""Wave 2B GUI regression tests: frozen-bundle pandas fallbacks, frame ordering,
unlabeled image reset, visibility timer/tiled undo, FlagTable cleanup, and
non-blocking dialogs.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

from qtpy import QtCore, QtGui, QtWidgets


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _pump_until(app: QtWidgets.QApplication, predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def _is_thread_done(thread: QtCore.QThread) -> bool:
    try:
        return not thread.isRunning()
    except RuntimeError:
        return True


# ---------------------------------------------------------------------------
# Group 1: Frozen-Bundle `pandas` Fallbacks
# ---------------------------------------------------------------------------


def test_simple_csv_table_core_operations_and_unnamed_column(tmp_path: Path) -> None:
    from annolid.gui.csv_table import (
        SimpleCsvTable,
        is_missing_value,
        is_tabular_table,
        read_csv_fallback,
    )

    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        ",instance_name,score,manual_frames,note\n"
        "0,mouse_a,0.9,3,ok\n"
        "1,mouse_b,,5,\n"
        "1,mouse_c,0.5,2,tail\n",
        encoding="utf-8",
    )

    table = read_csv_fallback(csv_path)
    assert isinstance(table, SimpleCsvTable)
    assert is_tabular_table(table) is True
    assert table.columns == [
        "Unnamed: 0",
        "instance_name",
        "score",
        "manual_frames",
        "note",
    ]
    assert len(table) == 3
    assert table.empty is False

    table.rename(columns={"Unnamed: 0": "frame_number"}, inplace=True)
    assert "frame_number" in table.columns
    assert table["frame_number"].is_monotonic_increasing is True
    assert table["manual_frames"].sum() == 10
    assert pytest.approx(table["score"].sum()) == 1.4
    assert is_missing_value(table.iloc[1]["score"]) is True
    assert is_missing_value(table.iloc[1]["note"]) is True

    rows_iter = list(table.iterrows())
    assert [idx for idx, _ in rows_iter] == [0, 1, 2]
    assert rows_iter[0][1]["instance_name"] == "mouse_a"

    filtered = table[table.frame_number == 1]
    assert [r["instance_name"] for r in filtered.to_dict(orient="records")] == [
        "mouse_b",
        "mouse_c",
    ]
    assert table.iloc[1:3].to_dict(orient="records") == filtered.to_dict(
        orient="records"
    )
    assert table.iloc[[0, 2]].to_dict(orient="records")[1]["instance_name"] == "mouse_c"
    assert table.groupby("frame_number", sort=False).indices == {0: [0], 1: [1, 2]}
    assert np.array_equal(table["frame_number"].to_numpy(), np.array([0, 1, 1]))
    assert len(table.head(2)) == 2

    empty_csv = tmp_path / "empty_header.csv"
    empty_csv.write_text("a,b\n", encoding="utf-8")
    empty_table = read_csv_fallback(empty_csv)
    assert empty_table.columns == ["a", "b"]
    assert empty_table.empty is True
    assert len(empty_table) == 0


def test_tracking_data_controller_works_without_pandas(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "pandas", None)

    from annolid.gui.controllers.tracking_data import TrackingDataController
    from annolid.gui.csv_table import SimpleCsvTable

    (tmp_path / "clip_tracking.csv").write_text(
        "frame_number,instance_name,score\n"
        "0,mouse_1,0.95\n"
        "2,mouse_1,0.88\n"
        "2,mouse_2,0.72\n",
        encoding="utf-8",
    )
    (tmp_path / "clip_timestamps.csv").write_text(
        "Recording time,Trial time,Event,Behavior,Subject\n"
        "0.5,0.2,STATE start,grooming,mouse_1\n"
        "1.5,,STATE stop,grooming,\n",
        encoding="utf-8",
    )
    (tmp_path / "clip_labels.csv").write_text(
        ",class_name\n0,arena\n1,nest\n",
        encoding="utf-8",
    )

    loaded_events: list = []

    class _BehaviorStub:
        def __init__(self) -> None:
            self.behavior_names = ["grooming"]
            self.events_count = 0

        def clear(self) -> None:
            loaded_events.clear()

        def load_events_from_rows(self, rows, **_kwargs) -> None:
            loaded_events.extend(rows)
            self.events_count = len(rows)

        def attach_slider(self, _slider) -> None:
            return None

        def iter_events(self):
            return list(loaded_events)

    window = SimpleNamespace(
        behavior_controller=_BehaviorStub(),
        behavior_log_widget=SimpleNamespace(
            clear=lambda: None,
            set_events=lambda *_a, **_kw: None,
        ),
        pinned_flags={},
        _df=None,
        _labels_df=None,
        video_results_folder=None,
        seekbar=None,
        fps=30.0,
        loadFlags=lambda _flags: None,
        _load_behavior=lambda *_a, **_kw: None,
    )

    controller = TrackingDataController(window)
    controller.load_tracking_results(tmp_path, str(tmp_path / "clip.mp4"))

    assert len(loaded_events) == 2
    assert loaded_events[0] == (0.2, 0.5, "mouse_1", "grooming", "STATE start")
    assert loaded_events[1] == (None, 1.5, None, "grooming", "STATE stop")

    assert isinstance(window._labels_df, SimpleCsvTable)
    assert "frame_number" in window._labels_df.columns

    frame2_rows = controller.tracking_rows_for_frame(2)
    assert frame2_rows == [
        {"frame_number": 2, "instance_name": "mouse_1", "score": 0.88},
        {"frame_number": 2, "instance_name": "mouse_2", "score": 0.72},
    ]
    assert controller.tracking_rows_for_frame(1) == []
    assert isinstance(controller.tracking_dataframe, SimpleCsvTable)


def test_tracking_stats_dashboard_renders_csvs_without_pandas(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "pandas", None)

    from annolid.gui.widgets.tracking_stats_dashboard_dialog import (
        TrackingStatsDashboardWidget,
    )

    overview_csv = tmp_path / "overview.csv"
    overview_csv.write_text(
        "video_id,manual_frames,abnormal_segment_events,bad_shape_events_unresolved\n"
        "vid_a,4,2,1\n"
        "vid_b,6,1,3\n",
        encoding="utf-8",
    )
    abnormal_csv = tmp_path / "abnormal.csv"
    abnormal_csv.write_text(
        "video_id,start_frame,status\nvid_a,12,halted\n",
        encoding="utf-8",
    )
    bad_shape_csv = tmp_path / "bad_shape.csv"
    bad_shape_csv.write_text(
        "video_id,frame,repair_source\nvid_a,12,\n",
        encoding="utf-8",
    )

    artifacts = SimpleNamespace(
        overview_csv=overview_csv,
        abnormal_segments_csv=abnormal_csv,
        bad_shape_events_csv=bad_shape_csv,
        manual_badshape_plot=None,
        abnormal_segments_plot=None,
        unresolved_bad_shapes_plot=None,
        output_dir=tmp_path,
    )

    widget = TrackingStatsDashboardWidget(initial_root_dir=tmp_path)
    try:
        widget._refresh_from_artifacts(artifacts)  # type: ignore[arg-type]
        assert widget.overview_table.rowCount() == 2
        assert widget.abnormal_table.rowCount() == 1
        assert widget.bad_shape_table.rowCount() == 1
        assert widget.bad_shape_table.item(0, 2).text() == ""
        assert widget.videos_card._value_label.text() == "2"
        assert widget.manual_frames_card._value_label.text() == "10"
        assert widget.abnormal_card._value_label.text() == "3"
        assert widget.unresolved_bad_card._value_label.text() == "4"

        # None dataframe populates empty table without requiring pandas.
        widget._populate_table(widget.overview_table, None)
        assert widget.overview_table.rowCount() == 0
    finally:
        widget.close()


def test_project_workflow_load_labels_falls_back_without_pandas(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "pandas", None)

    from annolid.gui.csv_table import SimpleCsvTable
    from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin

    labels_csv = tmp_path / "labels.csv"
    labels_csv.write_text(",label\n0,mouse\n5,zone\n", encoding="utf-8")

    class _Host(ProjectWorkflowMixin):
        def __init__(self) -> None:
            self._df = None

    host = _Host()
    host._load_labels(str(labels_csv))
    assert isinstance(host._df, SimpleCsvTable)
    assert host._df.columns == ["frame_number", "label"]
    assert host._df.to_dict(orient="records") == [
        {"frame_number": 0, "label": "mouse"},
        {"frame_number": 5, "label": "zone"},
    ]


def test_dlc_loaders_and_zone_policy_handle_missing_pandas_cleanly(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setitem(sys.modules, "pandas", None)

    from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
    from annolid.gui.mixins.schema_behavior_loader_mixin import (
        SchemaBehaviorLoaderMixin,
    )
    from annolid.gui.widgets.convert_labelme2csv_dialog import LabelmeJsonToCsvDialog

    # 1. SchemaBehaviorLoaderMixin._load_deeplabcut_table returns False cleanly.
    dlc_csv = tmp_path / "sample_dlc.csv"
    dlc_csv.write_text("scorer,s\nbodyparts,nose\ncoords,x\n0,1.0\n", encoding="utf-8")

    class _SchemaHost(SchemaBehaviorLoaderMixin):
        def __init__(self) -> None:
            self._df_deeplabcut = object()

    schema_host = _SchemaHost()
    assert schema_host._load_deeplabcut_table(str(dlc_csv)) is False
    assert schema_host._df_deeplabcut is None

    # 2. FramePlaybackMixin._load_deeplabcut_results returns safely without raising.
    class _PlaybackHost(FramePlaybackMixin):
        def __init__(self) -> None:
            self._df_deeplabcut = SimpleNamespace(empty=False)
            self.loaded_shapes: list = []

        def loadShapes(self, shapes) -> None:
            self.loaded_shapes.extend(shapes)

    pb_host = _PlaybackHost()
    pb_host._load_deeplabcut_results(0)
    assert pb_host.loaded_shapes == []

    # 3. LabelmeJsonToCsvDialog zone policy raises readable RuntimeError.
    tracked_csv = tmp_path / "session_tracked.csv"
    tracked_csv.write_text("frame_number,cx,cy\n0,1,2\n", encoding="utf-8")
    policy_json = tmp_path / "policy.json"
    policy_json.write_text("{}", encoding="utf-8")

    dialog = LabelmeJsonToCsvDialog()
    try:
        with pytest.raises(RuntimeError, match="pandas"):
            dialog._apply_zone_policy_to_tracked_csv(
                tracked_csv,
                json_folder_path=str(tmp_path / "session"),
                policy_path_raw=str(policy_json),
                zone_file_raw=None,
                export_audit=False,
            )
    finally:
        dialog.close()


def test_edited_gui_modules_import_without_pandas_or_matplotlib() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {"pandas", "matplotlib"}

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.gui.csv_table",
            "annolid.gui.controllers.tracking_data",
            "annolid.gui.widgets.tracking_stats_dashboard_dialog",
            "annolid.gui.mixins.project_workflow_mixin",
            "annolid.gui.mixins.frame_playback_mixin",
            "annolid.gui.mixins.schema_behavior_loader_mixin",
            "annolid.gui.widgets.convert_labelme2csv_dialog",
            "annolid.gui.widgets.flags",
            "annolid.gui.widgets.about_dialog",
            "annolid.gui.widgets.inference_wizard",
        ):
            importlib.import_module(mod)
        print("NO_PANDAS_GUI_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "NO_PANDAS_GUI_OK" in proc.stdout


# ---------------------------------------------------------------------------
# Group 2: Cache-Hit vs Queued Worker `res_frame` Backwards Flicker Guard
# ---------------------------------------------------------------------------


def test_cache_hit_beats_older_queued_worker_res_frame_and_stale_error(qapp) -> None:
    from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
    from annolid.gui.workers import LoadFrameThread

    class _StatusBarStub:
        def __init__(self) -> None:
            self.messages: list[str] = []
            self.clears = 0

        def showMessage(self, msg: str, _timeout: int = 0) -> None:
            self.messages.append(str(msg))

        def clearMessage(self) -> None:
            self.clears += 1

    class _Host(QtWidgets.QWidget, FramePlaybackMixin):
        def __init__(self, frame_loader: LoadFrameThread) -> None:
            super().__init__()
            self.frame_loader = frame_loader
            self.video_loader = SimpleNamespace(get_time_stamp=lambda: 0.0)
            self.video_results_folder = None
            self.filename = ""
            self.num_frames = 100
            self.frame_number = 0
            self.isPlaying = True
            self._suppress_audio_seek = True
            self.timeline_panel = None
            self.caption_widget = None
            self.frameJumpInput = None
            self.seekbar = None
            self._status = _StatusBarStub()
            self.rendered: list[int] = []
            self.image = None

        def statusBar(self):
            return self._status

        def _sync_frame_side_panels(self, _frame_number: int) -> None:
            return None

        def image_to_canvas(self, qimage, _path, frame_number: int) -> None:
            self.image = qimage
            self.rendered.append(int(frame_number))

    # Part A: Real worker thread queued res_frame(10) vs synchronous cache hit request(12)
    # connected via standard 2-arg `res_frame` (preserving exact signal signature!).
    decode_10_started = threading.Event()
    release_10 = threading.Event()

    class _SlowLoader:
        def load_frame(self, frame_number: int):
            if int(frame_number) == 10:
                decode_10_started.set()
                release_10.wait(timeout=3.0)
            return np.full((8, 8, 3), int(frame_number), dtype=np.uint8)

    worker_thread = QtCore.QThread()
    loader = LoadFrameThread(prefetch_enabled=False)
    loader.set_video_loader(_SlowLoader())
    cached_12 = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888)
    cached_12.fill(QtGui.QColor(12, 12, 12))
    loader._update_cache(12, cached_12)
    loader.moveToThread(worker_thread)
    worker_thread.start()

    host = _Host(loader)
    loader.res_frame.connect(host._on_frame_loaded)
    loader.frame_error.connect(host._on_frame_load_error)

    try:
        # Request uncached frame 10 -> worker starts decoding it on worker_thread.
        host.frame_number = 10
        loader.request(10)
        assert decode_10_started.wait(timeout=2.0)

        # Let worker finish decoding 10 and queue res_frame(10) onto GUI event queue,
        # without pumping GUI events yet.
        release_10.set()
        assert _pump_until(
            # Wait in Python without pumping Qt events so queued res_frame(10) stays pending!
            SimpleNamespace(processEvents=lambda: None),  # type: ignore[arg-type]
            lambda: loader.get_cached_frame(10) is not None,
            timeout=2.0,
        )

        # Before GUI processes queued res_frame(10), GUI synchronously hits cache for 12.
        host.frame_number = 12
        loader.request(12)
        assert host.rendered == [12]
        assert host._last_rendered_seq == 2

        # Now pump the GUI event loop to deliver the already-queued res_frame(10).
        for _ in range(5):
            qapp.processEvents()
            time.sleep(0.01)

        # Frame 10 MUST NOT overwrite newer synchronous cache-hit frame 12!
        assert host.rendered == [12]

        # Part B: Sequenced signal drop checks for stale frame & stale frame_error.
        qimg10 = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB888)
        qimg10.fill(QtGui.QColor(10, 10, 10))
        cur_gen = loader.current_generation
        host._on_frame_loaded(10, qimg10, generation=cur_gen, request_seq=1)
        assert host.rendered == [12]

        host._seek_status_message_active = True
        host._on_frame_load_error(
            12, "stale decode failure", generation=cur_gen, request_seq=1
        )
        assert host._status.messages == []
        assert host._status.clears == 0

        # Part C: Old generation frame is dropped even with high request_seq;
        # new generation frame (new_gen, 1) is accepted.
        loader.set_video_loader(_SlowLoader())
        new_gen = loader.current_generation
        assert new_gen > cur_gen
        host._on_frame_loaded(12, qimg10, generation=cur_gen, request_seq=999)
        assert host.rendered == [12]
        host._on_frame_loaded(12, qimg10, generation=new_gen, request_seq=1)
        assert host.rendered == [12, 12]
        assert host._last_rendered_token == (new_gen, 1)
    finally:
        loader.request_stop()
        worker_thread.quit()
        worker_thread.wait(2000)
        host.close()


def test_load_frame_thread_handle_error_suppresses_superseded_error(qapp) -> None:
    from annolid.gui.workers import LoadFrameThread

    worker = LoadFrameThread(prefetch_enabled=False)
    errors: list[tuple[int, str]] = []
    frames: list[int] = []
    worker.frame_error.connect(lambda idx, msg: errors.append((int(idx), msg)))
    worker.res_frame.connect(lambda idx, _img: frames.append(int(idx)))

    cached = QtGui.QImage(4, 4, QtGui.QImage.Format_RGB888)
    cached.fill(QtGui.QColor(5, 5, 5))
    worker._update_cache(0, cached)
    worker._last_frame = cached
    worker._last_emitted_seq = 5

    # Stale request_seq=2 error must not emit frame_error or fallback res_frame.
    worker._handle_error(1, "stale error", generation=worker._generation, request_seq=2)
    assert errors == []
    assert frames == []

    # Current request_seq=6 error emits both diagnostics and fallback once.
    worker._handle_error(1, "real error", generation=worker._generation, request_seq=6)
    assert errors == [(1, "real error")]
    assert frames == [1]


# ---------------------------------------------------------------------------
# Group 3: `loadFile()` Unlabeled Image State Reset
# ---------------------------------------------------------------------------


def test_load_file_unlabeled_image_clears_selected_shapes_and_tiled_view(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.gui.shape import Shape
    from annolid.gui.widgets.canvas import Canvas
    from annolid.gui.window_base import AnnolidWindowBase

    img_path = tmp_path / "unlabeled.png"
    img = QtGui.QImage(32, 24, QtGui.QImage.Format_RGB888)
    img.fill(QtGui.QColor(20, 40, 60))
    assert img.save(str(img_path))

    window = AnnolidWindowBase(config={})
    canvas = Canvas()
    try:
        window.canvas = canvas
        window.loadShapes = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        stale_shape = Shape(label="stale_mouse", shape_type="polygon")
        stale_shape.addPoint(QtCore.QPointF(1.0, 1.0))
        stale_shape.addPoint(QtCore.QPointF(10.0, 1.0))
        stale_shape.addPoint(QtCore.QPointF(10.0, 10.0))

        window.canvas.shapes = [stale_shape]
        window.canvas.selectedShapes = [stale_shape]
        window.canvas.selectedShapesCopy = [stale_shape.copy()]
        window.canvas.hShape = stale_shape

        tiled_calls: dict[str, list] = {"shapes": [], "selected": []}
        window.large_image_view = SimpleNamespace(
            clear=lambda: None,
            set_shapes=lambda shapes: tiled_calls["shapes"].append(list(shapes)),
            set_selected_shapes=lambda shapes: tiled_calls["selected"].append(
                list(shapes)
            ),
        )

        window.loadFile(str(img_path))

        assert window.canvas.shapes == []
        assert window.canvas.selectedShapes == []
        assert window.canvas.selectedShapesCopy == []
        assert window.canvas.hShape is None
        assert tiled_calls["shapes"] == [[]]
        assert tiled_calls["selected"] == [[]]
    finally:
        canvas.close()
        window.close()


# ---------------------------------------------------------------------------
# Group 4: Deferred Visibility Timer, Checkbox Revert, Tiled Cancel Undo
# ---------------------------------------------------------------------------


def test_reset_state_cancels_pending_visibility_timer_so_new_frame_stays_clean(
    qapp,
) -> None:
    from annolid.gui.mixins.label_panel_mixin import LabelPanelMixin
    from annolid.gui.mixins.playback_draw_mixin import PlaybackDrawMixin
    from annolid.gui.shape import Shape

    class _Host(QtWidgets.QWidget, PlaybackDrawMixin, LabelPanelMixin):
        def __init__(self) -> None:
            super().__init__()
            self.labelList = QtWidgets.QListWidget()
            self.canvas = SimpleNamespace(
                shapes=[],
                selectedShapes=[],
                resetState=lambda **_kw: None,
                setShapeVisible=lambda *_a: None,
                update=lambda: None,
            )
            self.large_image_view = None
            self.large_image_backend = None
            self._active_image_view = "canvas"
            self.dirty = False
            self.dirty_calls = 0

        def setDirty(self) -> None:
            self.dirty = True
            self.dirty_calls += 1

    host = _Host()
    try:
        shape = Shape(label="mouse", shape_type="polygon")
        host._pending_shape_visibility = {id(shape): (shape, False)}
        host._schedule_shape_visibility_apply()
        assert host._shape_visibility_timer is not None
        assert host._shape_visibility_timer.isActive() is True

        # Switch frames via resetState() before the deferred timer fires.
        host.resetState()
        assert host._shape_visibility_timer.isActive() is False
        assert host._shape_visibility_apply_pending is False
        assert host._pending_shape_visibility == {}

        for _ in range(3):
            qapp.processEvents()
        assert host.dirty is False
        assert host.dirty_calls == 0
    finally:
        host.close()


def test_file_list_item_changed_reverts_checked_state_when_may_continue_false(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.mixins.label_panel_mixin import LabelPanelMixin

    file1 = str(tmp_path / "img1.png")
    file2 = str(tmp_path / "img2.png")

    class _Host(QtWidgets.QWidget, LabelPanelMixin):
        def __init__(self) -> None:
            super().__init__()
            self.video_loader = None
            self.filename = file1
            self.imagePath = file1
            self.caption_widget = None
            self.fileListWidget = QtWidgets.QListWidget()
            self.item1 = QtWidgets.QListWidgetItem(file1)
            self.item1.setFlags(self.item1.flags() | QtCore.Qt.ItemIsUserCheckable)
            self.item1.setCheckState(QtCore.Qt.Checked)
            self.item2 = QtWidgets.QListWidgetItem(file2)
            self.item2.setFlags(self.item2.flags() | QtCore.Qt.ItemIsUserCheckable)
            self.item2.setCheckState(QtCore.Qt.Unchecked)
            self.fileListWidget.addItem(self.item1)
            self.fileListWidget.addItem(self.item2)
            self.fileListWidget.setCurrentItem(self.item2)
            self.fileListWidget.itemChanged.connect(self._on_file_list_item_changed)
            self.may_continue_calls = 0
            self.load_calls: list[str] = []

        def mayContinue(self) -> bool:
            self.may_continue_calls += 1
            return False

        def loadFile(self, path: str) -> None:
            self.load_calls.append(path)

        def _try_open_pdf_from_file_list_path(self, _path: str) -> bool:
            return False

        def _update_frame_display_and_emit_update(self) -> None:
            return None

    host = _Host()
    try:
        host.item2.setCheckState(QtCore.Qt.Checked)
        assert host.may_continue_calls == 1
        assert host.load_calls == []
        assert host.item2.checkState() == QtCore.Qt.Unchecked
    finally:
        host.close()


def test_new_shape_cancel_in_tiled_mode_does_not_pop_canvas_shapes_backups(
    qapp,
) -> None:
    from annolid.gui.mixins.shape_editing_mixin import ShapeEditingMixin

    class _FakeTiledEditor:
        def __init__(self) -> None:
            self.undo_calls = 0

        def undoLastLine(self) -> None:
            self.undo_calls += 1

    class _FakeCanvas:
        def __init__(self) -> None:
            self.createMode = "polygon"
            self.shapes = []
            self.shapesBackups = [["snap0"], ["snap1"]]
            self.undo_calls = 0

        def undoLastLine(self) -> None:
            self.undo_calls += 1

    class _Host(ShapeEditingMixin):
        def __init__(self, active_editor, canvas) -> None:
            self._editor = active_editor
            self.canvas = canvas
            self._config = {"display_label_popup": True, "validate_label": None}
            self.uniqLabelList = SimpleNamespace(selectedItems=lambda: [])
            self.labelDialog = SimpleNamespace(
                edit=SimpleNamespace(text=lambda: "prev", setText=lambda _t: None),
                popUp=lambda *_a, **_kw: ("", {}, None, ""),
            )

        def _active_shape_editor(self):
            return self._editor

        def _try_apply_keypoint_sequence_labeling(self) -> bool:
            return False

    canvas = _FakeCanvas()
    tiled = _FakeTiledEditor()

    # Tiled mode cancel: undoLastLine runs on tiled editor, canvas.shapesBackups untouched.
    tiled_host = _Host(tiled, canvas)
    tiled_host.newShape()
    assert tiled.undo_calls == 1
    assert canvas.shapesBackups == [["snap0"], ["snap1"]]

    # Canvas mode cancel: undoLastLine runs on canvas AND pops canvas.shapesBackups.
    canvas_host = _Host(canvas, canvas)
    canvas_host.newShape()
    assert canvas.undo_calls == 1
    assert canvas.shapesBackups == [["snap0"]]


# ---------------------------------------------------------------------------
# Group 5: `FlagTable` Cleanup Inside `FlagTableWidget`
# ---------------------------------------------------------------------------


def test_flag_table_widget_defers_shortcuts_removes_dead_methods_and_syncs_row_props(
    qapp,
) -> None:
    from annolid.gui.widgets.flags import FlagTable, FlagTableWidget

    # Broken save_changes and dead _animate_checkbox removed from FlagTable.
    assert not hasattr(FlagTable, "save_changes")
    assert not hasattr(FlagTable, "_animate_checkbox")
    assert not hasattr(FlagTableWidget, "_animate_checkbox")

    # Standalone FlagTable still owns scoped shortcuts; embedded FlagTable defers to FlagTableWidget.
    standalone = FlagTable()
    try:
        standalone_shortcuts = standalone.findChildren(
            QtWidgets.QShortcut
        ) or standalone.findChildren(QtGui.QShortcut)
        assert standalone_shortcuts
        assert all(
            sc.context() == QtCore.Qt.WidgetWithChildrenShortcut
            for sc in standalone_shortcuts
        )

        standalone.add_flag("alpha", False)
        standalone.add_flag("beta", False)
        standalone.add_flag("gamma", False)
        standalone.removeRow(0)
        assert standalone.rowCount() == 2
        assert standalone.cellWidget(0, FlagTable.COLUMN_START).property("row") == 0
        assert standalone.cellWidget(0, FlagTable.COLUMN_END).property("row") == 0
        assert standalone.cellWidget(1, FlagTable.COLUMN_START).property("row") == 1
        assert standalone.cellWidget(1, FlagTable.COLUMN_END).property("row") == 1

        # Clicking Start on shifted row 0 ("beta") activates row 0's checkbox.
        standalone.cellWidget(0, FlagTable.COLUMN_START).click()
        assert standalone.cellWidget(0, FlagTable.COLUMN_ACTIVE).isChecked() is True
        standalone.cellWidget(0, FlagTable.COLUMN_END).click()
        assert standalone.cellWidget(0, FlagTable.COLUMN_ACTIVE).isChecked() is False
    finally:
        standalone.close()

    widget = FlagTableWidget()
    try:
        embedded_shortcuts = widget._table.findChildren(
            QtWidgets.QShortcut
        ) or widget._table.findChildren(QtGui.QShortcut)
        assert embedded_shortcuts == []

        widget_shortcuts = widget.findChildren(
            QtWidgets.QShortcut
        ) or widget.findChildren(QtGui.QShortcut)
        assert widget_shortcuts
        assert all(
            sc.context() == QtCore.Qt.WidgetWithChildrenShortcut
            for sc in widget_shortcuts
        )

        started: list[str] = []
        ended: list[str] = []
        widget.startButtonClicked.connect(started.append)
        widget.endButtonClicked.connect(ended.append)

        widget.add_row("grooming", False)
        widget.add_row("rearing", False)
        widget.add_row("sniffing", False)
        widget._table.selectRow(0)
        widget.remove_selected_row()

        assert widget._table.rowCount() == 2
        assert widget._table.cellWidget(0, FlagTable.COLUMN_START).property("row") == 0
        assert widget._table.cellWidget(1, FlagTable.COLUMN_END).property("row") == 1

        widget._table.cellWidget(0, FlagTable.COLUMN_START).click()
        widget._table.cellWidget(1, FlagTable.COLUMN_END).click()
        assert started == ["rearing"]
        assert ended == ["sniffing"]
    finally:
        widget.close()


# ---------------------------------------------------------------------------
# Group 6: Non-Blocking `SystemInfoDialog` & `InferenceProgressPage`
# ---------------------------------------------------------------------------


def test_system_info_dialog_loads_conda_info_asynchronously_without_blocking(
    qapp, monkeypatch
) -> None:
    from annolid.gui.widgets import about_dialog

    probe_started = threading.Event()
    release_probe = threading.Event()
    probe_finished = threading.Event()
    probe_on_gui_thread: list[bool] = []

    def _slow_conda_version() -> str:
        probe_on_gui_thread.append(QtCore.QThread.currentThread() == qapp.thread())
        probe_started.set()
        release_probe.wait(timeout=5.0)
        probe_finished.set()
        return "conda 24.11.0"

    def _slow_conda_env() -> str:
        return "annolid-env"

    monkeypatch.setattr(about_dialog, "get_conda_version", _slow_conda_version)
    monkeypatch.setattr(about_dialog, "get_conda_env", _slow_conda_env)

    dialog = about_dialog.SystemInfoDialog()
    try:
        # __init__ must return while the conda subprocess probe is still blocked.
        assert not probe_finished.is_set()
        assert "Checking" in dialog.conda_version_label.text()
        assert "Checking" in dialog.conda_env_label.text()
        assert probe_started.wait(timeout=2.0)
        assert probe_on_gui_thread == [False]
        thread = dialog._conda_thread
        assert thread is not None and thread.parent() is None

        release_probe.set()
        assert _pump_until(
            qapp,
            lambda: "conda 24.11.0" in dialog.conda_version_label.text()
            and "annolid-env" in dialog.conda_env_label.text()
            and _is_thread_done(thread),
        )
    finally:
        release_probe.set()
        dialog.close()

    # Closing while a probe is still running must retire cleanly without hanging/crashing.
    gate2_started = threading.Event()
    gate2_release = threading.Event()

    def _blocked_conda_version() -> str:
        gate2_started.set()
        gate2_release.wait(timeout=3.0)
        return "conda late"

    monkeypatch.setattr(about_dialog, "get_conda_version", _blocked_conda_version)
    dlg2 = about_dialog.SystemInfoDialog()
    assert gate2_started.wait(timeout=2.0)
    thread2 = dlg2._conda_thread
    assert thread2 is not None
    dlg2.close()
    gate2_release.set()
    assert _pump_until(qapp, lambda: _is_thread_done(thread2))


def test_inference_progress_page_open_output_folder_uses_qdesktopservices(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.widgets.inference_wizard import InferenceProgressPage

    opened_urls: list[QtCore.QUrl] = []
    monkeypatch.setattr(
        QtGui.QDesktopServices,
        "openUrl",
        lambda url: opened_urls.append(url) or True,
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("subprocess.run must not be used to open output folder")
        ),
    )

    page = InferenceProgressPage()
    try:
        page._output_path = tmp_path
        page._open_output_folder()
        assert len(opened_urls) == 1
        assert Path(opened_urls[0].toLocalFile()).resolve() == tmp_path.resolve()
    finally:
        page.close()
