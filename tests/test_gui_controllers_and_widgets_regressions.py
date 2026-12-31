from __future__ import annotations

import gc
import inspect
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import weakref

import numpy as np
import pytest
import yaml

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
# Group 1: Shared GUI-thread bridge & moveToThread callback affinity
# ---------------------------------------------------------------------------


def test_gui_thread_bridge_delivers_on_gui_thread_and_releases_owner_gc(qapp) -> None:
    from annolid.gui.qt_threads import _ANCHORED_BY_ID, attach_worker_to_thread

    warnings: list[str] = []
    prev_handler = QtCore.qInstallMessageHandler(
        lambda _mode, _ctx, msg: warnings.append(str(msg))
    )

    class _Worker(QtCore.QObject):
        s0 = QtCore.Signal()
        s1 = QtCore.Signal(str)
        s2 = QtCore.Signal(int, object)
        done = QtCore.Signal()

        @QtCore.Slot()
        def run(self) -> None:
            self.s0.emit()
            self.s1.emit("payload")
            self.s2.emit(7, {"ok": True})
            self.done.emit()

    seen: list[tuple[bool, object]] = []

    def _run_and_release():
        owner = QtWidgets.QWidget()
        owner_ref = weakref.ref(owner)
        worker = _Worker()
        cleaned = {"called": False, "on_gui": False}

        def _on_finished() -> None:
            cleaned["called"] = True
            cleaned["on_gui"] = QtCore.QThread.currentThread() == qapp.thread()

        thread, bridge = attach_worker_to_thread(
            worker,
            owner=owner,
            on_thread_finished=_on_finished,
        )
        assert thread.parent() is None
        bridge.connect(
            worker.s0,
            lambda: seen.append(
                (QtCore.QThread.currentThread() == qapp.thread(), "s0")
            ),
            arity=0,
        )
        bridge.connect(
            worker.s1,
            lambda val: seen.append(
                (QtCore.QThread.currentThread() == qapp.thread(), val)
            ),
            arity=1,
        )
        bridge.connect(
            worker.s2,
            lambda idx, obj: seen.append(
                (QtCore.QThread.currentThread() == qapp.thread(), (idx, obj))
            ),
            arity=2,
        )
        worker.done.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.started.connect(worker.run)
        thread.start()

        assert _pump_until(qapp, lambda: cleaned["called"] and _is_thread_done(thread))
        assert cleaned["on_gui"] is True
        assert seen == [
            (True, "s0"),
            (True, "payload"),
            (True, (7, {"ok": True})),
        ]
        assert _pump_until(qapp, lambda: id(thread) not in _ANCHORED_BY_ID)
        owner.close()
        owner.deleteLater()
        return owner_ref

    try:
        owner_ref = _run_and_release()
        for _ in range(5):
            qapp.processEvents()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        gc.collect()
        assert owner_ref() is None
        thread_warnings = [
            w for w in warnings if "thread" in w.lower() or "movetothread" in w.lower()
        ]
        assert thread_warnings == []
    finally:
        QtCore.qInstallMessageHandler(prev_handler)


def test_retire_thread_anchors_running_thread_until_finished(qapp) -> None:
    from annolid.gui.qt_threads import (
        _ANCHORED_BY_ID,
        attach_worker_to_thread,
        retire_thread,
    )

    started = threading.Event()
    release = threading.Event()
    delivered: list[str] = []

    class _SlowWorker(QtCore.QObject):
        done = QtCore.Signal(str)

        @QtCore.Slot()
        def run(self) -> None:
            started.set()
            release.wait(timeout=3.0)
            self.done.emit("late")

    worker = _SlowWorker()
    thread, bridge = attach_worker_to_thread(worker)
    bridge.connect(worker.done, delivered.append, arity=1)
    worker.done.connect(thread.quit, QtCore.Qt.DirectConnection)
    thread.started.connect(worker.run)
    thread.start()

    assert started.wait(timeout=2.0)
    stopped_immediately = retire_thread(thread, worker, bridge=bridge, wait_ms=20)
    assert stopped_immediately is False
    assert id(thread) in _ANCHORED_BY_ID

    release.set()
    assert _pump_until(
        qapp, lambda: _is_thread_done(thread) and id(thread) not in _ANCHORED_BY_ID
    )
    assert delivered == []


def test_window_base_large_image_opt_finishes_on_gui_thread_and_cancels(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui import window_base as wb

    tif_path = tmp_path / "slide.ome.tif"
    tif_path.write_bytes(b"fake")
    cache_path = tmp_path / "slide_opt.tif"
    cache_path.write_bytes(b"opt")

    monkeypatch.setattr(wb, "is_large_tiff_path", lambda _p: True)
    monkeypatch.setattr(wb, "pyvips_optimization_available", lambda: (True, ""))
    monkeypatch.setattr(
        wb, "optimize_large_tiff_for_viewing", lambda _src, **_kw: str(cache_path)
    )

    applied: list[tuple[bool, Path]] = []

    class _Host(QtWidgets.QWidget):
        optimizeLargeImageForViewing = wb.AnnolidWindowBase.optimizeLargeImageForViewing
        _finishLargeImageOptimization = (
            wb.AnnolidWindowBase._finishLargeImageOptimization
        )
        _cancelLargeImageOptimization = (
            wb.AnnolidWindowBase._cancelLargeImageOptimization
        )

        def __init__(self) -> None:
            super().__init__()
            self.imagePath = str(tif_path)
            self.otherData = {}

        def largeImageCacheOptimizeOptions(self):
            return {}

        def _applyOptimizedLargeImageCache(self, _src: Path, out: Path) -> None:
            applied.append((QtCore.QThread.currentThread() == qapp.thread(), out))

        def status(self, _msg: str) -> None:
            return

    host = _Host()
    host.optimizeLargeImageForViewing()
    assert _pump_until(qapp, lambda: len(applied) == 1)
    assert applied == [(True, cache_path)]
    assert host._large_image_opt_thread is None

    # Now test cancellation while blocked.
    gate_started = threading.Event()
    gate_release = threading.Event()

    def _slow_opt(_src, **_kw):
        gate_started.set()
        gate_release.wait(timeout=3.0)
        return str(cache_path)

    monkeypatch.setattr(wb, "optimize_large_tiff_for_viewing", _slow_opt)
    host.optimizeLargeImageForViewing()
    assert gate_started.wait(timeout=2.0)
    thread = host._large_image_opt_thread
    assert thread is not None and thread.parent() is None
    host._cancelLargeImageOptimization(wait_ms=20)
    assert host._large_image_opt_thread is None
    gate_release.set()
    assert _pump_until(qapp, lambda: _is_thread_done(thread))
    assert len(applied) == 1
    host.close()


def test_viewer_tools_simulation_worker_finishes_on_gui_thread(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.mixins import viewer_tools_mixin as vtm

    shown: list[tuple[bool, str]] = []
    input_file = tmp_path / "pose.json"
    input_file.write_text("{}")
    mapping_file = tmp_path / "map.yaml"
    mapping_file.write_text("joints: {}")

    class _FakeManager:
        def show_simulation_in_viewer(self, path: str) -> None:
            shown.append((QtCore.QThread.currentThread() == qapp.thread(), path))

    monkeypatch.setattr(
        vtm,
        "run_simulation_workflow",
        lambda _req: str(tmp_path / "sim_out.ndjson"),
    )

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError(f"Unexpected warning: {_a}")
        ),
    )

    def _auto_accept_dialog(dlg):
        form = dlg.layout()
        if isinstance(form, QtWidgets.QFormLayout):
            for row in range(form.rowCount()):
                label_item = form.itemAt(row, QtWidgets.QFormLayout.LabelRole)
                field_item = form.itemAt(row, QtWidgets.QFormLayout.FieldRole)
                if label_item is None or field_item is None:
                    continue
                lbl = label_item.widget()
                fld = field_item.widget()
                if not isinstance(lbl, QtWidgets.QLabel) or fld is None:
                    continue
                text = lbl.text()
                edit = (
                    fld
                    if isinstance(fld, QtWidgets.QLineEdit)
                    else fld.findChild(QtWidgets.QLineEdit)
                )
                if edit is None:
                    continue
                if "Pose Input" in text:
                    edit.setText(str(input_file))
                elif "Mapping" in text:
                    edit.setText(str(mapping_file))
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(QtWidgets.QDialog, "exec_", _auto_accept_dialog)
    monkeypatch.setattr(QtWidgets.QDialog, "exec", _auto_accept_dialog)

    class _Host(QtWidgets.QMainWindow, vtm.ViewerToolsMixin):
        def _resolve_threejs_manager(self):
            return _FakeManager()

    host = _Host()
    host.run_simulation_3d_viewer()
    assert _pump_until(qapp, lambda: len(shown) == 1)
    assert shown == [(True, str(tmp_path / "sim_out.ndjson"))]
    host.close()


def test_polygon_workbench_worker_runs_callback_on_gui_thread(qapp) -> None:
    from annolid.gui.widgets.polygon_classifier_workbench import (
        PolygonClassifierWorkbench,
    )

    wb = PolygonClassifierWorkbench()
    seen: list[tuple[bool, object]] = []
    wb._run_worker(
        "UnitTest",
        lambda: {"ok": 42},
        lambda res: seen.append((QtCore.QThread.currentThread() == qapp.thread(), res)),
    )
    assert _pump_until(qapp, lambda: len(seen) == 1 and len(wb._threads) == 0)
    assert seen == [(True, {"ok": 42})]
    wb.close()


# ---------------------------------------------------------------------------
# Group 2: Premature worker.deleteLater(), parented QThread, Dashboard, Wizard
# ---------------------------------------------------------------------------


def test_tracking_data_cancel_sets_cancel_flag_and_anchors_thread(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.controllers.tracking_data import TrackingDataController

    started = threading.Event()
    release = threading.Event()
    applied: list[dict] = []

    def _slow_build(cls, **_kwargs):
        started.set()
        release.wait(timeout=3.0)
        return {"loaded_behavior": True}

    monkeypatch.setattr(
        TrackingDataController, "_build_sidecar_payload", classmethod(_slow_build)
    )

    beh_csv = tmp_path / "clip_behaviors.csv"
    beh_csv.write_text("Recording time,Event,Behavior\n0.0,start,groom\n")

    class _FakeTrackingWin(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.behavior_controller = SimpleNamespace(
                clear=lambda: None,
                load_events_from_store=lambda: None,
                attach_slider=lambda _s: None,
                events_count=0,
                behavior_names=[],
                iter_events=lambda: [],
            )
            self.behavior_log_widget = SimpleNamespace(
                clear=lambda: None,
                set_events=lambda *_a: None,
            )
            self.pinned_flags = {}
            self._df = None
            self.video_results_folder = None
            self.seekbar = None
            self.fps = 30.0

    window = _FakeTrackingWin()
    controller = TrackingDataController(window)
    monkeypatch.setattr(
        controller,
        "_apply_sidecar_payload",
        lambda **kw: applied.append(kw),
    )

    controller.load_tracking_results_async(tmp_path, "clip.mp4")
    assert started.wait(timeout=2.0)
    worker = controller._sidecar_worker
    thread = controller._sidecar_thread
    assert worker is not None and thread is not None
    assert thread.parent() is None

    controller._cancel_sidecar_worker()
    assert worker.is_cancelled() is True
    assert controller._sidecar_thread is None

    release.set()
    assert _pump_until(qapp, lambda: _is_thread_done(thread))
    assert applied == []
    window.close()


def test_audio_cancel_detection_worker_sets_stop_and_anchors(qapp, monkeypatch) -> None:
    from annolid.gui.widgets import audio as audio_mod
    from annolid.services.audio_analysis import EventDetectionConfig

    started = threading.Event()
    release = threading.Event()

    def _slow_detect(*_a, **_kw):
        started.set()
        release.wait(timeout=3.0)
        return []

    monkeypatch.setattr(audio_mod, "detect_acoustic_events", _slow_detect)
    widget = audio_mod.AudioWidget()
    widget._mono_samples = np.zeros(1600, dtype=np.float32)
    widget._sample_rate = 1600

    widget.run_event_detection(EventDetectionConfig(), synchronous=False)
    assert started.wait(timeout=2.0)
    worker = widget._detect_worker
    thread = widget._detect_thread
    assert worker is not None and thread is not None
    assert thread.parent() is None

    widget._cancel_detection_worker()
    assert worker.is_cancelled() is True
    release.set()
    assert _pump_until(qapp, lambda: _is_thread_done(thread))
    widget.close()


def test_training_dashboard_dedupes_manager_signals_and_unparents_export(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    from annolid.gui.widgets.training_dashboard import TrainingDashboardWidget

    class _FakeMgr(QtCore.QObject):
        training_started = QtCore.Signal(object)
        training_finished = QtCore.Signal(object)

    dash = TrainingDashboardWidget()
    mgr = _FakeMgr()
    started_calls: list[object] = []
    monkeypatch.setattr(dash, "_on_training_started", started_calls.append)

    dash.register_training_manager(mgr)
    dash.register_training_manager(mgr)
    mgr.training_started.emit({"task": "yolo"})
    qapp.processEvents()
    assert len(started_calls) == 1

    # Background export uses unparented QThread and survives cancel without abort.
    gate_started = threading.Event()
    gate_release = threading.Event()

    def _slow_export():
        gate_started.set()
        gate_release.wait(timeout=3.0)
        return "done"

    assert dash._start_background_export(
        label="Exporting",
        error_title="Err",
        fn=_slow_export,
        on_success=lambda _r: None,
    )
    assert gate_started.wait(timeout=2.0)
    thread = dash._export_thread
    assert thread is not None and thread.parent() is None
    dash._cancel_export_worker()
    gate_release.set()
    assert _pump_until(qapp, lambda: _is_thread_done(thread))
    dash.close()


def test_dataset_wizard_export_worker_signal_ndjson_and_open_url(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.widgets import dataset_wizard as dw

    # Must not shadow QThread.finished.
    assert dw.ExportWorker.export_finished is not QtCore.QThread.finished
    assert dw.ExportWorker.finished is QtCore.QThread.finished

    # _export_yolo must accept AnnotationStore *_annotations.ndjson when no .json exists.
    src_dir = tmp_path / "video_results"
    src_dir.mkdir()
    (src_dir / "clip_annotations.ndjson").write_text('{"frame": 0, "shapes": []}\n')
    out_dir = tmp_path / "yolo_out"
    out_dir.mkdir()

    converted_calls: list[dict] = []

    class _FakeLabelme2YOLO:
        def __init__(self, json_dir, **kwargs):
            self._output_dir = (
                Path(kwargs["output_dir"])
                if kwargs.get("output_dir") is not None
                else Path(json_dir) / "YOLO_dataset"
            )
            converted_calls.append({"json_dir": json_dir, **kwargs})

        def convert(self, **_kwargs):
            self._output_dir.mkdir(parents=True, exist_ok=True)
            (self._output_dir / "data.yaml").write_text(
                f"path: {self._output_dir}\nnames:\n  0: mouse\n"
            )

    import annolid.annotation.labelme2yolo as l2y_mod

    monkeypatch.setattr(l2y_mod, "Labelme2YOLO", _FakeLabelme2YOLO)

    worker = dw.ExportWorker(
        src_dir,
        recursive=True,
        fmt="yolo",
        config={
            "output_dir": str(out_dir),
            "train_split": 0.8,
            "val_split": 0.2,
            "test_split": 0.0,
        },
    )
    worker._export_yolo(src_dir, out_dir, worker.config)
    assert len(converted_calls) == 1
    assert (
        Path(converted_calls[0]["output_dir"]).resolve()
        == (out_dir / "YOLO_dataset").resolve()
    )
    assert (out_dir / "YOLO_dataset" / "data.yaml").exists()
    assert not (src_dir / "YOLO_dataset").exists()

    # _open_output_folder uses QDesktopServices.openUrl rather than subprocess.run.
    opened_urls: list[QtCore.QUrl] = []
    monkeypatch.setattr(
        QtGui.QDesktopServices,
        "openUrl",
        lambda url: opened_urls.append(url) or True,
    )
    page = dw.ExportProgressPage()
    page._output_path = out_dir
    page._open_output_folder()
    assert len(opened_urls) == 1
    assert Path(opened_urls[0].toLocalFile()).resolve() == out_dir.resolve()
    page.close()


# ---------------------------------------------------------------------------
# Group 3: PersistenceLifecycleMixin & LabelPanelMixin
# ---------------------------------------------------------------------------


def test_delete_file_standalone_image_no_unbound_local_error(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.mixins.persistence_lifecycle_mixin import (
        PersistenceLifecycleMixin,
    )

    img_path = tmp_path / "frame.png"
    img_path.write_bytes(b"png")
    json_path = tmp_path / "frame.json"
    json_path.write_text('{"shapes": []}')

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "exec_",
        lambda _self: QtWidgets.QMessageBox.Yes,
    )

    class _Host(QtWidgets.QWidget, PersistenceLifecycleMixin):
        def __init__(self) -> None:
            super().__init__()
            self.filename = str(img_path)
            self.video_file = None
            self.video_results_folder = None
            self.fileListWidget = QtWidgets.QListWidget()
            item = QtWidgets.QListWidgetItem(str(img_path))
            self.fileListWidget.addItem(item)
            self.fileListWidget.setCurrentItem(item)
            self.reset_called = 0

        def hasLabelFile(self) -> bool:
            return json_path.exists()

        def getLabelFile(self) -> str:
            return str(json_path)

        def resetState(self) -> None:
            self.reset_called += 1

    host = _Host()
    host.deleteFile()
    assert not json_path.exists()
    assert img_path.exists()
    assert host.reset_called == 1
    host.close()


def test_save_labels_and_item_changed_do_not_reload_active_file(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.mixins.label_panel_mixin import LabelPanelMixin
    from annolid.gui.mixins.persistence_lifecycle_mixin import (
        PersistenceLifecycleMixin,
    )

    img_path = tmp_path / "sample.png"
    qimg = QtGui.QImage(16, 16, QtGui.QImage.Format_RGB888)
    qimg.fill(QtGui.QColor(10, 20, 30))
    qimg.save(str(img_path))
    json_path = tmp_path / "sample.json"

    class _Host(QtWidgets.QWidget, PersistenceLifecycleMixin, LabelPanelMixin):
        def __init__(self) -> None:
            super().__init__()
            self.filename = str(img_path)
            self.imagePath = str(img_path)
            self.image = qimg
            self.imageData = None
            self.otherData = {}
            self.video_file = None
            self.video_loader = None
            self.frame_number = None
            self.flag_widget = None
            self.labelList = []
            self._config = {"store_data": False}
            self.canvas = SimpleNamespace(
                current_behavior_text=None,
                isNegativeFrame=lambda: False,
                getCaption=lambda: "",
            )
            self.fileListWidget = QtWidgets.QListWidget()
            item = QtWidgets.QListWidgetItem(str(img_path))
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Unchecked)
            self.fileListWidget.addItem(item)
            self.fileListWidget.setCurrentItem(item)
            self.fileListWidget.itemChanged.connect(self._on_file_list_item_changed)
            self.load_calls: list[str] = []
            self.caption_widget = None

        def loadFile(self, path: str) -> None:
            self.load_calls.append(path)

        def mayContinue(self) -> bool:
            return True

        def _try_open_pdf_from_file_list_path(self, _path: str) -> bool:
            return False

        def _update_frame_display_and_emit_update(self) -> None:
            return

    host = _Host()
    assert host.saveLabels(str(json_path), save_image_data=False) is True
    assert host.load_calls == []
    # Also direct itemChanged on already-active file must not reload.
    host._on_file_list_item_changed(host.fileListWidget.item(0))
    assert host.load_calls == []
    host.close()


# ---------------------------------------------------------------------------
# Group 4: LoadFrameThread.set_video_loader & TrackAll/FrameExtractor finished
# ---------------------------------------------------------------------------


def test_load_frame_thread_set_video_loader_releases_on_worker_thread(qapp) -> None:
    from annolid.gui.workers import LoadFrameThread

    release_threads: list[QtCore.QThread] = []

    class _TrackedLoader:
        def load_frame(self, _idx: int):
            return np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self) -> None:
            release_threads.append(QtCore.QThread.currentThread())

    thread = QtCore.QThread()
    worker = LoadFrameThread(prefetch_enabled=False)
    worker.moveToThread(thread)
    thread.start()
    try:
        loader_a = _TrackedLoader()
        loader_b = _TrackedLoader()
        worker.set_video_loader(loader_a)
        worker.set_video_loader(loader_b, release_previous=True)
        assert _pump_until(qapp, lambda: len(release_threads) == 1)
        assert release_threads[0] == thread
        assert release_threads[0] != qapp.thread()
    finally:
        thread.quit()
        thread.wait(2000)


def test_track_all_and_frame_extractor_emit_finished_once_on_error(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.workers import FrameExtractorWorker, TrackAllWorker

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"stub")

    # TrackAllWorker
    ta = TrackAllWorker([str(vid)])
    monkeypatch.setattr("annolid.gui.workers._get_torch", lambda: object())
    monkeypatch.setattr(
        ta,
        "process_single_video",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-track")),
    )
    ta_errors: list[str] = []
    ta_finished: list[str] = []
    ta.error.connect(ta_errors.append)
    ta.finished.connect(ta_finished.append)
    ta.run()
    assert len(ta_errors) == 1
    assert len(ta_finished) == 1
    assert ta.is_running is False

    # FrameExtractorWorker
    fe = FrameExtractorWorker([str(vid)], str(tmp_path / "out"), num_frames=2)
    monkeypatch.setattr(
        "annolid.gui.workers.extract_frames_from_video",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom-extract")),
    )
    fe_errors: list[str] = []
    fe_finished: list[str] = []
    fe.error.connect(fe_errors.append)
    fe.finished.connect(fe_finished.append)
    fe.run()
    assert len(fe_errors) == 1
    assert len(fe_finished) == 1
    assert fe.is_running is False


# ---------------------------------------------------------------------------
# Group 5: Async frame-seek race & mayContinue Discard
# ---------------------------------------------------------------------------


def test_async_frame_seek_guards_stale_save_and_cancels_autosave(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.mixins.frame_playback_mixin import FramePlaybackMixin
    from annolid.gui.mixins.persistence_lifecycle_mixin import (
        PersistenceLifecycleMixin,
    )

    results_dir = tmp_path / "clip"
    results_dir.mkdir()
    qimg0 = QtGui.QImage(16, 16, QtGui.QImage.Format_RGB888)
    qimg0.fill(QtGui.QColor(255, 0, 0))
    qimg5 = QtGui.QImage(16, 16, QtGui.QImage.Format_RGB888)
    qimg5.fill(QtGui.QColor(0, 255, 0))

    class _AsyncLoader:
        def __init__(self) -> None:
            self.requested: list[int] = []

        def request(self, idx: int) -> None:
            self.requested.append(int(idx))

    class _Host(QtWidgets.QWidget, FramePlaybackMixin, PersistenceLifecycleMixin):
        def __init__(self) -> None:
            super().__init__()
            self.num_frames = 20
            self.frame_number = 0
            self._last_rendered_frame_number = 0
            self.video_results_folder = results_dir
            self.video_file = str(tmp_path / "clip.mp4")
            self.video_loader = SimpleNamespace(get_time_stamp=lambda: 0.0)
            self.frame_loader = _AsyncLoader()
            self.filename = str(self._frame_image_path(0))
            self.imagePath = self.filename
            self.image = qimg0
            self.imageData = None
            self.otherData = {}
            self.dirty = False
            self.isPlaying = False
            self._config = {"auto_save": True, "store_data": False}
            self.labelList = []
            self.flag_widget = None
            self.fileListWidget = QtWidgets.QListWidget()
            self.caption_widget = None
            self.timeline_panel = None
            self.frameJumpInput = None
            self.seekbar = None
            self.canvas = SimpleNamespace(
                current_behavior_text=None,
                isNegativeFrame=lambda: False,
                getCaption=lambda: "",
            )
            self.video_manager_widget = SimpleNamespace(
                json_saved=SimpleNamespace(emit=lambda *_a: None)
            )
            self._autosave_timer = QtCore.QTimer(self)
            self._autosave_timer.setSingleShot(True)
            self._autosave_timer.start(5000)

        def _update_audio_playhead(self, _idx: int) -> None:
            return

        def _active_audio_loader(self, ensure_ready: bool = False):
            return None

        def _update_embedding_query_frame(self) -> None:
            return

        def image_to_canvas(self, qimage, path, frame_number: int) -> None:
            self.image = qimage
            self.imagePath = str(path)
            self.filename = str(path)
            self._last_rendered_frame_number = int(frame_number)

    host = _Host()
    assert host._autosave_timer.isActive()
    host.set_frame_number(5)
    # Autosave cancelled and pending seek blocks saving Frame 0 under Frame 5's name.
    assert not host._autosave_timer.isActive()
    assert host._pending_frame_seek == 5
    frame5_json = results_dir / "clip_000000005.json"
    assert host.saveLabels(str(frame5_json), save_image_data=False) is False
    assert not frame5_json.exists()

    # Once Frame 5 finishes loading, pending seek clears and saving works.
    host._on_frame_loaded(5, qimg5)
    assert host._pending_frame_seek is None
    assert host.saveLabels(str(frame5_json), save_image_data=False) is True
    assert frame5_json.exists()
    host.close()


def test_may_continue_discard_clears_dirty_preventing_double_prompt(
    qapp, monkeypatch
) -> None:
    from annolid.gui.window_base import AnnolidWindowBase

    prompt_count = {"n": 0}

    def _discard(*_a, **_kw):
        prompt_count["n"] += 1
        return QtWidgets.QMessageBox.Discard

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _discard)

    class _Host(QtWidgets.QWidget):
        mayContinue = AnnolidWindowBase.mayContinue

        def __init__(self) -> None:
            super().__init__()
            self.dirty = True
            self.autosave_cancelled = 0

        def _cancel_auto_save(self) -> None:
            self.autosave_cancelled += 1

    host = _Host()
    assert host.mayContinue() is True
    assert host.dirty is False
    assert host.autosave_cancelled == 1
    assert host.mayContinue() is True
    assert prompt_count["n"] == 1
    host.close()


# ---------------------------------------------------------------------------
# Group 6: WindowLifecycleMixin.closeFile()
# ---------------------------------------------------------------------------


def test_close_file_stops_timer_preserves_step_widget_and_removes_jump_controls(
    qapp,
) -> None:
    from annolid.gui.mixins.window_lifecycle_mixin import WindowLifecycleMixin
    from annolid.gui.widgets.step_size_widget import StepSizeWidget

    class _Base:
        def closeFile(self, _value=False):
            return None

    class _Host(WindowLifecycleMixin, _Base):
        def __init__(self) -> None:
            self._status_bar = QtWidgets.QStatusBar()
            self.seekbar = QtWidgets.QWidget()
            self.saveButton = QtWidgets.QPushButton("Save")
            self.playButton = QtWidgets.QPushButton("Play")
            self.frameJumpLabel = QtWidgets.QLabel("Frame:")
            self.frameJumpInput = QtWidgets.QSpinBox()
            for w in (
                self.seekbar,
                self.saveButton,
                self.playButton,
                self.frameJumpLabel,
                self.frameJumpInput,
            ):
                self._status_bar.addWidget(w)

            self.timer = QtCore.QTimer()
            self.timer.start(1000)
            self.isPlaying = True
            self.stepSizeWidget = StepSizeWidget(value=15)
            self.stepSizeWidget.setEnabled(False)
            self.stepSizeWidget.occclusion_checkbox.setChecked(False)
            self.behavior_controller = SimpleNamespace(
                attach_slider=lambda _s: None,
                attach_annotation_store=lambda _s: None,
                clear=lambda: None,
            )
            self.behavior_log_widget = SimpleNamespace(clear=lambda: None)
            self.canvas = SimpleNamespace(
                pixmap=object(),
                setEnabled=lambda _v: None,
                setDepthPreviewOverlay=lambda _v: None,
                setCaption=lambda _v: None,
            )
            self.actions = SimpleNamespace(
                saveAs=SimpleNamespace(setEnabled=lambda _v: None)
            )
            self.uniqLabelList = SimpleNamespace(clear=lambda: None)
            self.fileListWidget = SimpleNamespace(clear=lambda: None)
            self.caption_widget = None
            self.audio_widget = None
            self.audio_dock = None
            self._behavior_modifier_state = {}
            self.video_processor = None
            self.open_segment_editor_action = SimpleNamespace(
                setEnabled=lambda _v: None
            )
            self.stop_playing_called = 0

        def statusBar(self):
            return self._status_bar

        def _close_active_non_canvas_view(self) -> bool:
            return False

        def mayContinue(self) -> bool:
            return True

        def _closefile_handle_tracking_stop_prompt(
            self, *, suppress_tracking_prompt: bool = False
        ) -> bool:
            return True

        def _set_active_view(self, _name: str) -> None:
            return

        def resetState(self) -> None:
            return

        def setClean(self) -> None:
            return

        def toggleActions(self, _v: bool) -> None:
            return

        def _release_audio_loader(self) -> None:
            return

        def _apply_timeline_dock_visibility(self, *, video_open: bool) -> None:
            return

        def _stop_frame_loader(self) -> None:
            return

        def _stop_prediction_folder_watcher(self) -> None:
            return

        def stopPlaying(self) -> None:
            self.stop_playing_called += 1
            if self.timer is not None:
                self.timer.stop()
            self.isPlaying = False

    host = _Host()
    original_timer = host.timer
    original_step_widget = host.stepSizeWidget

    assert host.closeFile() is True
    assert host.stop_playing_called == 1
    assert not original_timer.isActive()
    assert host.timer is None
    assert host.stepSizeWidget is original_step_widget
    assert host.stepSizeWidget.step_size_spin_box.value() == 1
    assert host.stepSizeWidget.isEnabled() is True
    assert host.stepSizeWidget.occclusion_checkbox.isChecked() is True
    assert host.frameJumpLabel is None
    assert host.frameJumpInput is None


# ---------------------------------------------------------------------------
# Group 7: VideoWorkflowMixin cancel-before-close & non-canvas dirty check
# ---------------------------------------------------------------------------


def test_open_video_cancel_does_not_close_and_dirty_prompts_on_non_canvas(
    qapp,
) -> None:
    from annolid.gui.mixins.video_workflow_mixin import VideoWorkflowMixin

    class _Host(VideoWorkflowMixin):
        def __init__(self) -> None:
            self.dirty = True
            self.video_loader = object()
            self.confirm_calls = 0
            self.close_calls = 0
            self.non_canvas_closed = 0
            self.may_continue_calls = 0
            self.may_continue_result = False

        def _resolve_video_filename(self, **_kw):
            return ""

        def closeFile(self):
            self.close_calls += 1
            return True

        def _close_active_non_canvas_view(self) -> bool:
            self.non_canvas_closed += 1
            return True

        def mayContinue(self) -> bool:
            self.may_continue_calls += 1
            return self.may_continue_result

    host = _Host()
    # User cancels Open Video dialog -> current video must NOT be closed.
    host.openVideo()
    assert host.close_calls == 0
    assert host.may_continue_calls == 0

    # Dirty state must be prompted via mayContinue even if non-canvas tab is open.
    assert host._confirm_video_switch(programmatic_call=False) is False
    assert host.may_continue_calls == 1
    assert host.close_calls == 0

    host.may_continue_result = True
    assert host._confirm_video_switch(programmatic_call=False) is True
    assert host.non_canvas_closed == 1
    assert host.close_calls == 1


# ---------------------------------------------------------------------------
# Group 8: TiledImageView.set_backend(async_load=True)
# ---------------------------------------------------------------------------


def test_tiled_image_view_set_backend_uses_async_tile_scheduler(qapp) -> None:
    from annolid.gui.widgets.tiled_image_view import TiledImageView

    class _FakeBackend:
        def get_level_count(self) -> int:
            return 1

        def get_level_shape(self, _level: int) -> tuple[int, int]:
            return (64, 64)

        def get_level_downsample(self, _level: int) -> float:
            return 1.0

        def get_thumbnail(self, max_size: int = 2048):
            return np.zeros((64, 64, 3), dtype=np.uint8)

        def read_region(self, _x: int, _y: int, _w: int, _h: int, level: int = 0):
            return np.zeros((32, 32, 3), dtype=np.uint8)

    view = TiledImageView()
    try:
        view.set_backend(_FakeBackend())
        assert view._tile_scheduler._async_load is True
    finally:
        view._tile_scheduler.shutdown()
        view.close()


def test_tile_request_scheduler_cancel_and_reset_do_not_deadlock() -> None:
    from annolid.gui.tile_scheduler import TileRequestScheduler

    started = threading.Event()
    release = threading.Event()

    def _load(key: str) -> str:
        started.set()
        release.wait(timeout=3.0)
        return f"val:{key}"

    cache: dict[str, str] = {}
    scheduler = TileRequestScheduler(
        cache_get=cache.get,
        cache_put=cache.__setitem__,
        load_tile=_load,
        async_load=True,
        max_workers=1,
    )
    try:
        # Queue 3 keys on max_workers=1 so keys B and C are queued and cancellable.
        scheduler.schedule(["A", "B", "C"])
        assert started.wait(timeout=2.0)
        # Cancelling stale queued key C must not deadlock on _lock.
        scheduler.schedule(["A", "B"])
        # Resetting while queued key B is still pending must not deadlock on _lock.
        scheduler.reset()
    finally:
        release.set()
        scheduler.shutdown()


# ---------------------------------------------------------------------------
# Group 9: TrackingController video_file comparison & error disconnect
# ---------------------------------------------------------------------------


def test_tracking_controller_compares_video_file_and_disconnects_on_error(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.gui.controllers.tracking import TrackingController

    video_path = tmp_path / "trial.mp4"
    video_path.write_bytes(b"mp4")
    results_dir = tmp_path / "trial"
    results_dir.mkdir()
    frame_png = results_dir / "trial_000000000.png"

    open_calls: list[str] = []
    watched_dirs: list[str] = []

    class _FakeWindow(QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.video_file = str(video_path)
            self.filename = str(frame_png)
            self.video_results_folder = results_dir
            self.tracking_states: list[bool] = []

        def openVideo(self, **kw) -> None:
            open_calls.append(str(kw.get("video_path") or ""))

        def _setup_prediction_folder_watcher(self, path: str) -> None:
            watched_dirs.append(path)

        def set_tracking_ui_state(self, *, is_tracking: bool) -> None:
            self.tracking_states.append(is_tracking)

    win = _FakeWindow()
    ctrl = TrackingController(win)
    ctrl._handle_tracking_video_started_ui_update(str(video_path), str(results_dir))
    assert open_calls == []
    assert watched_dirs == [str(results_dir)]

    # Verify _on_tracking_job_error disconnects worker signals.
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *_a, **_kw: None)
    disconnected: list[object] = []
    monkeypatch.setattr(
        ctrl, "_disconnect_worker_signals", lambda w: disconnected.append(w)
    )

    class _DummyWorker(QtCore.QObject):
        err = QtCore.Signal(str)

    w = _DummyWorker()
    ctrl._active_worker = w
    w.err.connect(ctrl._on_tracking_job_error)
    w.err.emit("bad failure")
    assert disconnected == [w]
    assert ctrl._active_worker is None
    win.close()


# ---------------------------------------------------------------------------
# Group 10: Dual storage & prediction_adapters.py
# ---------------------------------------------------------------------------


def test_has_label_file_store_and_toolbar_default_icon_size(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.window_base import AnnolidToolBar, AnnolidWindowBase
    from annolid.utils.annotation_store import AnnotationStore

    sig = inspect.signature(AnnolidToolBar.add_stacked_action)
    assert sig.parameters["icon_size"].default is None

    results_dir = tmp_path / "trial"
    results_dir.mkdir()
    frame_png = results_dir / "trial_000000003.png"
    frame_json = results_dir / "trial_000000003.json"
    store = AnnotationStore.for_frame_path(frame_json)
    store.put_frame(
        3,
        {
            "shapes": [{"label": "mouse", "points": [[1.0, 2.0]]}],
            "imagePath": frame_png.name,
        },
    )
    assert not frame_json.exists()

    class _Host:
        hasLabelFile = AnnolidWindowBase.hasLabelFile

        def __init__(self) -> None:
            self.filename = str(frame_png)
            self.video_file = str(tmp_path / "trial.mp4")

        def _getLabelFile(self, path: str) -> str:
            return str(Path(path).with_suffix(".json"))

    assert _Host().hasLabelFile() is True


def test_prediction_adapters_dirty_on_removed_shapes_and_negative_last_sampled(
    qapp,
) -> None:
    from annolid.gui.prediction_adapters import (
        OcriaPredictionAdapter,
        PredictionContext,
        VideoFrameProcessorAdapter,
        _apply_shape_dicts_to_canvas,
    )

    class _FakeShape:
        def __init__(self, label: str) -> None:
            self.label = label

        def copy(self):
            return _FakeShape(self.label)

    dirty_calls = {"n": 0}
    loaded_shapes: list[list[_FakeShape]] = []
    canvas = SimpleNamespace(shapes=[_FakeShape("ocr_old"), _FakeShape("keep")])
    win = SimpleNamespace(
        canvas=canvas,
        loadShapes=lambda shapes, replace=True: loaded_shapes.append(list(shapes)),
        setDirty=lambda: dirty_calls.__setitem__("n", dirty_calls["n"] + 1),
    )
    count = _apply_shape_dicts_to_canvas(
        win,
        [],
        replace_predicate=lambda s: s.label == "ocr_old",
    )
    assert count == 0
    assert dirty_calls["n"] == 1
    assert [s.label for s in loaded_shapes[-1]] == ["keep"]

    # Negative last_sampled must yield target_end_frame=None (not -1).
    fake_proc = SimpleNamespace(process_video_frames=lambda **_kw: None)
    fake_win = SimpleNamespace(
        video_file="/tmp/v.mp4",
        video_results_folder="/tmp/v",
        num_frames=0,
        frame_number=0,
        step_size=1,
        tracker_runtime_config=None,
    )
    ctx = PredictionContext(
        window=fake_win,
        model_config=None,
        model_identifier="generic",
        model_weight="",
        model_family="generic",
        video_file="/tmp/v.mp4",
        video_results_folder=Path("/tmp/v"),
        frame_number=0,
        num_frames=0,
        step_size=1,
        persist_json=False,
    )
    adapter = VideoFrameProcessorAdapter(
        name="dummy",
        families=("generic",),
        processor_factory=lambda _ctx: fake_proc,
    )
    plan = adapter.build_video_plan(ctx)
    assert plan is not None
    assert plan.target_end_frame is None

    # Verify OcriaPredictionAdapter uses same guard for last_sampled < 0.
    src = inspect.getsource(OcriaPredictionAdapter.build_video_plan)
    assert "int(last_sampled) if last_sampled >= 0 else None" in src

    # Verify PredictionRunController (delegated by PredictionExecutionMixin) includes AnnotationStore when persist_json=False.
    from annolid.gui.controllers.prediction_run_controller import (
        PredictionRunController,
    )

    pred_src = inspect.getsource(PredictionRunController)
    assert "include_store=not persist_json" in pred_src


# ---------------------------------------------------------------------------
# Group 11: FlagsController writable home path & FlagTableWidget start button
# ---------------------------------------------------------------------------


def test_flags_controller_defaults_to_home_and_start_button_respects_controller(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    from annolid.behavior.project_schema import (
        BehaviorDefinition,
        ProjectSchema,
    )
    from annolid.gui.controllers.flags import FlagsController
    from annolid.gui.widgets.flags import FlagTableWidget

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    pkg_dir = tmp_path / "pkg"
    (pkg_dir / "gui").mkdir(parents=True)
    (pkg_dir / "configs").mkdir(parents=True)
    template_yaml = pkg_dir / "configs" / "behaviors.yaml"
    template_yaml.write_text(yaml.safe_dump({"pinned_flags": ["groom", "jump"]}))

    schema = ProjectSchema(
        behaviors=[
            BehaviorDefinition(code="groom", name="Groom", is_state=True),
            BehaviorDefinition(code="jump", name="Jump", is_state=False),
        ]
    )

    class _FakeWindow:
        def __init__(self) -> None:
            self.here = pkg_dir / "gui"
            self.project_schema = schema
            self.seekbar = None
            self.frame_number = 0
            self.event_type = None
            self.canvas = SimpleNamespace(setBehaviorText=lambda _t: None)

        def _update_modifier_controls_for_behavior(self, _name: str) -> None:
            return

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a: None)

    widget = FlagTableWidget()
    win = _FakeWindow()
    ctrl = FlagsController(window=win, widget=widget)
    ctrl.initialize()

    assert set(ctrl.pinned_flags.keys()) == {"groom", "jump"}
    assert ctrl._config_path == fake_home / ".annolid" / "behaviors.yaml"

    ctrl.save_flags({"groom": False, "jump": False, "rear": False})
    assert (fake_home / ".annolid" / "behaviors.yaml").exists()
    # Bundled template must remain untouched.
    assert yaml.safe_load(template_yaml.read_text()) == {
        "pinned_flags": ["groom", "jump"]
    }

    # Clicking Start on point behavior "jump" must NOT force checkbox True.
    jump_row = None
    for row in range(widget._table.rowCount()):
        edit = widget._table.cellWidget(row, widget.COLUMN_NAME)
        if isinstance(edit, QtWidgets.QLineEdit) and edit.text().strip() == "jump":
            jump_row = row
            break
    assert jump_row is not None
    widget.handle_start_button(jump_row)
    checkbox = widget._table.cellWidget(jump_row, widget.COLUMN_ACTIVE)
    assert checkbox.isChecked() is False
    widget.close()


# ---------------------------------------------------------------------------
# Group 12: web_viewer_tasks, pdf_speech_controller, segment_models, canvas,
#           fastpose_studio_dialog, realtime_launch
# ---------------------------------------------------------------------------


def test_web_viewer_tasks_contextvar_deleted_widget_and_executor_shutdown(
    qapp, monkeypatch
) -> None:
    from annolid.gui.widgets import pdf_speech_controller as psc
    from annolid.gui.widgets import web_viewer_tasks as wvt

    assert wvt._SYNC_PINNED_HOST_IPS.get() is None

    # Guard against deleted QObject raising RuntimeError.
    def _raise_deleted(*_a, **_kw):
        raise RuntimeError("Internal C++ object already deleted")

    monkeypatch.setattr(QtCore.QMetaObject, "invokeMethod", _raise_deleted)
    wvt._safe_invoke_widget(QtCore.QObject(), "_on_speak_finished")

    # Verify PMC PoW success path resets content_type = "application/pdf"
    # and both speech tasks use interruptible daemon threads rather than
    # ThreadPoolExecutor (whose atexit hook blocks Python shutdown).
    wvt_src = inspect.getsource(wvt)
    assert 'content_type = "application/pdf"' in wvt_src
    assert "ThreadPoolExecutor(" not in wvt_src
    assert "import ThreadPoolExecutor" not in wvt_src
    assert "daemon=True" in wvt_src

    psc_src = inspect.getsource(psc)
    assert "ThreadPoolExecutor(" not in psc_src
    assert "import ThreadPoolExecutor" not in psc_src
    assert "daemon=True" in psc_src


def test_segment_table_model_defaults_sorted_insert_and_layout_signals(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.segment_models import SegmentTableModel
    from annolid.jobs.tracking_jobs import TrackingSegment

    sig_row = inspect.signature(SegmentTableModel.rowCount)
    sig_col = inspect.signature(SegmentTableModel.columnCount)
    assert sig_row.parameters["parent"].default is None
    assert sig_col.parameters["parent"].default is None

    video_path = tmp_path / "v.mp4"
    model = SegmentTableModel()
    model.set_active_video_context(video_path, 30.0)

    inserted_rows: list[tuple[int, int]] = []
    model.rowsInserted.connect(
        lambda _parent, first, last: inserted_rows.append((first, last))
    )

    seg_later = TrackingSegment(
        video_path=video_path,
        annotated_frame=10,
        segment_start_frame=10,
        segment_end_frame=20,
        fps=30.0,
    )
    seg_earlier = TrackingSegment(
        video_path=video_path,
        annotated_frame=2,
        segment_start_frame=2,
        segment_end_frame=8,
        fps=30.0,
    )
    model.add_segment(seg_later)
    model.add_segment(seg_earlier)
    # Second insert must announce row 0 (sorted position), not row 1!
    assert inserted_rows == [(0, 0), (0, 0)]
    assert [s.segment_start_frame for s in model.get_all_segments()] == [2, 10]

    layout_events: list[str] = []
    model.layoutAboutToBeChanged.connect(lambda: layout_events.append("about_to"))
    model.layoutChanged.connect(lambda: layout_events.append("changed"))
    seg_updated = TrackingSegment(
        video_path=video_path,
        annotated_frame=25,
        segment_start_frame=25,
        segment_end_frame=30,
        fps=30.0,
    )
    assert model.update_segment_at_row(0, seg_updated) is True
    assert layout_events == ["about_to", "changed"]
    assert [s.segment_start_frame for s in model.get_all_segments()] == [10, 25]


def test_canvas_adjoining_source_shape_and_fastpose_dir_and_realtime_loopback(
    qapp, tmp_path: Path
) -> None:
    from annolid.gui.realtime_launch import (
        build_multi_camera_realtime_launch_payloads,
        build_realtime_launch_payload,
    )
    from annolid.gui.widgets.canvas import Canvas
    from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioWidget

    # Canvas typo fix
    canvas = Canvas()
    try:
        assert canvas._has_active_ai_prompt_state() is False
        canvas._adjoining_source_shape = object()
        assert canvas._has_active_ai_prompt_state() is True
    finally:
        canvas.close()

    # FastPoseStudioWidget default output for folder input vs file input
    src_fps = inspect.getsource(FastPoseStudioWidget._run_inference)
    assert "(in_p.parent if in_p.is_file() else in_p)" in src_fps

    # realtime_launch defaults to loopback tcp://127.0.0.1:5555
    cfg, _extras = build_realtime_launch_payload(camera_source="0")
    assert cfg.publisher_address == "tcp://127.0.0.1:5555"
    multi = build_multi_camera_realtime_launch_payloads(cameras=["0", "1"])
    assert multi[0][0].publisher_address == "tcp://127.0.0.1:5555"
    assert multi[1][0].publisher_address == "tcp://127.0.0.1:5556"
