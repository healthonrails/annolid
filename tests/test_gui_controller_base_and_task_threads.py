"""Tests for ``WindowControllerBase``, shared ``QThread`` task workers, and safe retirement."""

from __future__ import annotations

import os
import threading
import time
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")

from qtpy import QtCore, QtWidgets


def _pump_until(
    qapp: QtWidgets.QApplication,
    predicate,
    *,
    timeout_s: float = 4.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        if predicate():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    return bool(predicate())


def _is_thread_done(thread: QtCore.QThread) -> bool:
    try:
        return not thread.isRunning()
    except RuntimeError:
        return True


def test_window_controller_base_delegates_translation_status_and_methods(qapp) -> None:
    from annolid.gui.controllers._binding import WindowControllerBase

    window = QtWidgets.QMainWindow()
    window.setObjectName("main_test_window")
    window.custom_action = lambda x: x + 1
    ctrl = WindowControllerBase(window)

    assert ctrl._parent_widget() is window
    assert ctrl._parent_qobject() is window
    assert ctrl._is_window_alive() is True
    assert ctrl._tr("Export Complete") == "Export Complete"
    assert ctrl._win_method("custom_action", lambda x: x)(4) == 5
    assert ctrl._win_method("missing_action", lambda x: x * 2)(4) == 8

    ctrl._show_status_message("Saved CSV", 2500)
    assert window.statusBar().currentMessage() == "Saved CSV"
    ctrl._show_status("Ready")
    assert window.statusBar().currentMessage() == "Ready"

    window.close()
    window.deleteLater()
    qapp.processEvents()

    # Non-Qt partial host doubles and error-raising stubs stay safe.
    class _BrokenHost:
        def tr(self, _text: str) -> str:
            raise RuntimeError("destroyed")

        def statusBar(self):
            raise RuntimeError("no status bar")

    broken_ctrl = WindowControllerBase(_BrokenHost())
    assert broken_ctrl._parent_widget() is None
    assert broken_ctrl._parent_qobject() is None
    assert broken_ctrl._is_window_alive() is True
    assert broken_ctrl._tr("Fallback Text") == "Fallback Text"
    broken_ctrl._show_status_message("ignored")
    broken_ctrl._show_status("ignored", 1000)

    none_ctrl = WindowControllerBase(None)
    assert none_ctrl._is_window_alive() is False

    # Fake statusBar recording 1-arg vs 2-arg calls.
    recorded: list[tuple] = []
    fake_bar = SimpleNamespace(showMessage=lambda *args: recorded.append(args))
    fake_ctrl = WindowControllerBase(SimpleNamespace(statusBar=lambda: fake_bar))
    fake_ctrl._show_status("no timeout")
    fake_ctrl._show_status("with timeout", 1500)
    fake_ctrl._show_status_message("default timeout")
    assert recorded == [
        ("no timeout",),
        ("with timeout", 1500),
        ("default timeout", 4000),
    ]


def test_migrated_gui_controllers_inherit_window_controller_base() -> None:
    from annolid.gui.controllers._binding import WindowControllerBase
    from annolid.gui.controllers.behavior_time_budget_controller import (
        BehaviorTimeBudgetController,
    )
    from annolid.gui.controllers.boris_sync_controller import BorisSyncController
    from annolid.gui.controllers.brain3d_reconstruction_controller import (
        Brain3dReconstructionController,
    )
    from annolid.gui.controllers.canvas_enrichment_controller import (
        CanvasEnrichmentController,
    )
    from annolid.gui.controllers.csv_conversion_controller import (
        CsvConversionController,
    )
    from annolid.gui.controllers.depth_sam_proxy_controller import (
        DepthSamProxyController,
    )
    from annolid.gui.controllers.export_workflow_controller import (
        ExportWorkflowController,
    )
    from annolid.gui.controllers.frame_playback_controller import (
        FramePlaybackController,
    )
    from annolid.gui.controllers.label_visibility_list_controller import (
        LabelVisibilityListController,
    )
    from annolid.gui.controllers.prediction_folder_monitor_controller import (
        PredictionFolderMonitorController,
    )
    from annolid.gui.controllers.prediction_processor_controller import (
        PredictionProcessorController,
    )
    from annolid.gui.controllers.prediction_pruning_controller import (
        PredictionPruningController,
    )
    from annolid.gui.controllers.prediction_run_controller import (
        PredictionRunController,
    )
    from annolid.gui.controllers.project_lifecycle_controller import (
        ProjectLifecycleController,
    )
    from annolid.gui.controllers.raster_layer_controller import RasterLayerController
    from annolid.gui.controllers.shape_creation_controller import (
        ShapeCreationController,
    )
    from annolid.gui.controllers.simulation_viewer_controller import (
        SimulationViewerController,
    )
    from annolid.gui.controllers.studio_dialogs_controller import (
        StudioDialogsController,
    )
    from annolid.gui.controllers.training_launcher_controller import (
        TrainingLauncherController,
    )
    from annolid.gui.controllers.training_wizard_controller import (
        TrainingWizardController,
    )
    from annolid.gui.controllers.vector_overlay_dock_controller import (
        VectorOverlayDockController,
    )

    controllers = (
        BehaviorTimeBudgetController,
        BorisSyncController,
        Brain3dReconstructionController,
        CanvasEnrichmentController,
        CsvConversionController,
        DepthSamProxyController,
        ExportWorkflowController,
        FramePlaybackController,
        LabelVisibilityListController,
        PredictionFolderMonitorController,
        PredictionProcessorController,
        PredictionPruningController,
        PredictionRunController,
        ProjectLifecycleController,
        RasterLayerController,
        ShapeCreationController,
        SimulationViewerController,
        StudioDialogsController,
        TrainingLauncherController,
        TrainingWizardController,
        VectorOverlayDockController,
    )
    for cls in controllers:
        assert issubclass(cls, WindowControllerBase), f"{cls.__name__} missing base"
        instance = cls(SimpleNamespace())
        assert instance._parent_widget() is None
        assert instance._tr("sample") == "sample"


def test_callable_task_thread_emits_result_error_and_configures_stack(qapp) -> None:
    from annolid.gui.qt_threads import (
        CallableTaskThread,
        DEFAULT_WORKER_THREAD_STACK_SIZE,
    )

    results: list[object] = []
    errors: list[str] = []

    ok_worker = CallableTaskThread(lambda: {"rows": 42})
    assert ok_worker.stackSize() == DEFAULT_WORKER_THREAD_STACK_SIZE
    ok_worker.succeeded.connect(results.append)
    ok_worker.failed.connect(errors.append)
    ok_worker.start()
    assert _pump_until(qapp, lambda: bool(results) and _is_thread_done(ok_worker))
    assert results == [{"rows": 42}]
    assert errors == []

    def _boom() -> None:
        raise ValueError("export failed")

    err_worker = CallableTaskThread(_boom)
    err_worker.succeeded.connect(results.append)
    err_worker.failed.connect(errors.append)
    err_worker.start()
    assert _pump_until(qapp, lambda: bool(errors) and _is_thread_done(err_worker))
    assert errors == ["export failed"]


def test_named_task_thread_emits_task_name_result_and_error(qapp) -> None:
    from annolid.gui.qt_threads import NamedTaskThread

    results: list[tuple[str, object]] = []
    errors: list[tuple[str, str]] = []

    ok_worker = NamedTaskThread("eval_pose", lambda: 0.95)
    ok_worker.finishedResult.connect(lambda name, res: results.append((name, res)))
    ok_worker.failed.connect(lambda name, err: errors.append((name, err)))
    ok_worker.start()
    assert _pump_until(qapp, lambda: bool(results) and _is_thread_done(ok_worker))
    assert results == [("eval_pose", 0.95)]
    assert errors == []

    def _fail() -> None:
        raise RuntimeError("bad input")

    err_worker = NamedTaskThread("audit", _fail, log_errors=True)
    err_worker.failed.connect(lambda name, err: errors.append((name, err)))
    err_worker.start()
    assert _pump_until(qapp, lambda: bool(errors) and _is_thread_done(err_worker))
    assert errors == [("audit", "bad input")]


def test_studio_task_thread_delivers_logs_progress_and_cancellation(qapp) -> None:
    from annolid.gui.qt_threads import (
        DEFAULT_WORKER_THREAD_STACK_SIZE,
        StudioTaskThread,
    )

    logs: list[str] = []
    progress: list[tuple[int, str]] = []
    results: list[object] = []
    errors: list[object] = []

    def _task(*, log_callback, progress_callback, cancel_event):
        log_callback("starting")
        progress_callback(50, "halfway")
        return {"cancelled": cancel_event.is_set()}

    worker = StudioTaskThread(_task)
    assert worker.stackSize() == DEFAULT_WORKER_THREAD_STACK_SIZE
    worker.logLine.connect(logs.append)
    worker.progressChanged.connect(lambda pct, msg: progress.append((pct, msg)))
    worker.succeeded.connect(results.append)
    worker.failed.connect(errors.append)
    worker.start()
    assert _pump_until(qapp, lambda: bool(results) and _is_thread_done(worker))
    assert logs == ["starting"]
    assert progress == [(50, "halfway")]
    assert results == [{"cancelled": False}]
    assert errors == []

    def _failing_task(*, log_callback, progress_callback, cancel_event):
        raise KeyError("missing_key")

    fail_worker = StudioTaskThread(_failing_task)
    fail_worker.failed.connect(errors.append)
    fail_worker.start()
    assert _pump_until(qapp, lambda: bool(errors) and _is_thread_done(fail_worker))
    assert isinstance(errors[0], KeyError)


def test_retire_worker_thread_disconnects_cancels_and_anchors_slow_worker(qapp) -> None:
    from annolid.gui.qt_threads import (
        _ANCHORED_BY_ID,
        StudioTaskThread,
        retire_worker_thread,
    )

    started = threading.Event()
    release = threading.Event()
    saw_cancel = threading.Event()
    delivered: list[object] = []

    parent_widget = QtWidgets.QWidget()

    def _slow_job(*, log_callback, progress_callback, cancel_event):
        started.set()
        if cancel_event.wait(timeout=2.0):
            saw_cancel.set()
        release.wait(timeout=3.0)
        return "late-result"

    worker = StudioTaskThread(_slow_job, parent=parent_widget)
    worker.succeeded.connect(delivered.append)
    worker.start()
    assert started.wait(timeout=2.0)

    stopped_immediately = retire_worker_thread(
        worker,
        wait_ms=20,
        disconnect_pairs=((worker.succeeded, delivered.append),),
    )
    assert stopped_immediately is False
    assert saw_cancel.wait(timeout=1.0)
    assert worker.parent() is None
    assert id(worker) in _ANCHORED_BY_ID

    # Closing the parent while the worker is draining must not destroy the running QThread.
    parent_widget.close()
    parent_widget.deleteLater()
    qapp.processEvents()

    release.set()
    assert _pump_until(
        qapp, lambda: _is_thread_done(worker) and id(worker) not in _ANCHORED_BY_ID
    )
    assert delivered == []


def test_retire_worker_thread_returns_true_when_worker_finishes_within_wait(
    qapp,
) -> None:
    from annolid.gui.qt_threads import (
        _ANCHORED_BY_ID,
        StudioTaskThread,
        retire_worker_thread,
    )

    started = threading.Event()

    def _cooperative_job(*, log_callback, progress_callback, cancel_event):
        started.set()
        cancel_event.wait(timeout=2.0)
        return "stopped"

    worker = StudioTaskThread(_cooperative_job)
    worker.start()
    assert started.wait(timeout=2.0)

    stopped = retire_worker_thread(worker, wait_ms=1500)
    assert stopped is True
    assert id(worker) not in _ANCHORED_BY_ID
    assert _pump_until(qapp, lambda: _is_thread_done(worker))
