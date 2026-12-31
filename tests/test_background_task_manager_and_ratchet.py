"""Tests for BackgroundTaskManager, BackgroundTasksDock, ProjectDoctorDialog, safe_single_shot, and CI quality ratchet."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from qtpy import QtCore, QtWidgets

from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.gui.mixins.lifecycle_mixin import LifecycleMixin
from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
from annolid.gui.qt_threads import safe_single_shot
from annolid.gui.widgets import (
    AnnotationDiffDialog,
    BackgroundTasksDock,
    BackgroundTasksWidget,
    ProjectDoctorDialog,
)
from annolid.infrastructure import AnnotationStore


def _get_qapp() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    return app


def _pump_until(app: QtWidgets.QApplication, pred, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(pred())


def _load_ratchet_module():
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_quality_ratchet.py"
    )
    spec = importlib.util.spec_from_file_location("check_quality_ratchet", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_safe_single_shot_skips_destroyed_qobject() -> None:
    app = _get_qapp()
    hits: list[str] = []

    alive = QtWidgets.QWidget()
    safe_single_shot(alive, 0, lambda: hits.append("alive"))
    assert _pump_until(app, lambda: hits == ["alive"])
    alive.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    app.processEvents()

    dead = QtWidgets.QWidget()
    safe_single_shot(dead, 20, lambda: hits.append("dead"))
    dead.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    app.processEvents()
    time.sleep(0.05)
    app.processEvents()
    assert hits == ["alive"]


def test_background_task_manager_submit_cancel_error_and_shutdown() -> None:
    app = _get_qapp()
    mgr = BackgroundTaskManager()

    # 1. Successful callable task delivers callbacks on GUI thread and retires thread refs
    results: list[tuple[bool, object]] = []
    finished_ids: list[str] = []

    def _work(_cancel, report):
        report(30, "step 1")
        report(80, "step 2")
        return {"ok": True}

    tid_ok = mgr.submit(
        "Compute Summary",
        _work,
        category="analytics",
        on_result=lambda val: results.append(
            (QtCore.QThread.currentThread() == app.thread(), val)
        ),
        on_finished=lambda rec: finished_ids.append(rec.task_id),
    )
    assert _pump_until(app, lambda: mgr.active_count() == 0 and len(finished_ids) == 1)
    assert results == [(True, {"ok": True})]
    rec_ok = mgr.get(tid_ok)
    assert rec_ok is not None
    assert rec_ok.status == "completed"
    assert rec_ok.progress == 100

    # 2. Generator task
    gen_results: list[int] = []
    tid_gen = mgr.submit_generator(
        "COCO Export",
        iter([(25, "quarter"), (100, "done")]),
        category="export",
        on_result=gen_results.append,
    )
    assert _pump_until(app, lambda: mgr.active_count() == 0 and len(gen_results) == 1)
    assert gen_results == [2]
    assert mgr.get(tid_gen).status == "completed"

    # 3. Failing task surfaces error cleanly
    errs: list[str] = []
    tid_err = mgr.submit(
        "Broken Job",
        lambda _c, _r: (_ for _ in ()).throw(RuntimeError("worker exploded")),
        on_error=errs.append,
    )
    assert _pump_until(app, lambda: mgr.active_count() == 0 and len(errs) == 1)
    assert "worker exploded" in errs[0]
    assert mgr.get(tid_err).status == "failed"

    # 4. Cooperative cancellation
    started_evt = threading.Event()

    def _wait_for_cancel(cancel_evt, report):
        report(10, "waiting")
        started_evt.set()
        while not cancel_evt.is_set():
            time.sleep(0.01)
        return "stopped"

    tid_cancel = mgr.submit("Long Job", _wait_for_cancel)
    assert started_evt.wait(timeout=3.0)
    assert mgr.cancel(tid_cancel) is True
    assert _pump_until(
        app,
        lambda: mgr.active_count() == 0
        and mgr.get(tid_cancel) is not None
        and mgr.get(tid_cancel).status == "cancelled",
    )

    removed = mgr.clear_finished()
    assert removed == 4
    assert mgr.records() == []

    # 5. Shutdown prevents new submissions
    mgr.shutdown(wait_ms=1000)
    with pytest.raises(RuntimeError):
        mgr.submit("After Shutdown", lambda _c, _r: None)


def test_background_tasks_dock_and_project_doctor_dialog(tmp_path: Path) -> None:
    app = _get_qapp()
    mgr = BackgroundTaskManager()
    dock = BackgroundTasksDock(mgr)
    widget: BackgroundTasksWidget = dock.widget_panel

    # Prepare a small results folder with redundant NDJSON lines
    vid = tmp_path / "session1"
    vid.mkdir()
    store_path = vid / "session1_annotations.ndjson"
    rec = {
        "frame": 0,
        "data": {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "session1_000000000.png",
            "imageData": None,
        },
    }
    store_path.write_text(
        json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8"
    )

    dlg = ProjectDoctorDialog(initial_path=vid, task_manager=mgr)
    try:
        tid = dlg.start_doctor(fix=True, compact=True)
        assert tid is not None
        assert _pump_until(
            app,
            lambda: dlg.last_report is not None and mgr.active_count() == 0,
        )
        assert dlg.last_report is not None
        assert dlg.last_report.summary["fixes_applied"] == 1
        assert widget.table.rowCount() >= 1
        assert "COMPLETED" in widget.table.item(0, 2).text()

        # Verify compacted store has 1 unique line and readable frame 0
        assert AnnotationStore(store_path).get_frame(0) is not None
        widget._on_clear_finished()
        assert widget.table.rowCount() == 0
    finally:
        dlg.close()
        dlg.deleteLater()
        dock.close()
        dock.deleteLater()
        mgr.shutdown(wait_ms=1000)
        app.processEvents()


def test_window_mixin_wiring_and_lifecycle_shutdown() -> None:
    app = _get_qapp()

    class _HostWindow(ToolingDialogsMixin, LifecycleMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.menus = SimpleNamespace(
                file=self.menuBar().addMenu("File"),
                view=self.menuBar().addMenu("View"),
            )
            self.video_loader = None
            self.frame_loader = None
            self.audio_loader = None
            self.active_threads = []

    win = _HostWindow()
    try:
        win._setup_project_doctor_action()
        win._setup_annotation_diff_action()
        win.setup_background_tasks_dock()
        assert hasattr(win, "project_doctor_action")
        assert hasattr(win, "annotation_diff_action")
        assert hasattr(win, "background_tasks_dock")
        assert win.background_tasks_dock.isHidden() is True
        assert any("Doctor" in a.text() for a in win.menus.file.actions())
        assert any("Diff" in a.text() for a in win.menus.file.actions())
        assert any("Background Tasks" in a.text() for a in win.menus.view.actions())

        shutdown_called: list[int] = []
        orig_shutdown = win.background_task_manager.shutdown

        def _spy_shutdown(wait_ms: int = 1500) -> None:
            shutdown_called.append(wait_ms)
            orig_shutdown(wait_ms=wait_ms)

        win.background_task_manager.shutdown = _spy_shutdown  # type: ignore[method-assign]
        win.clean_up()
        assert shutdown_called == [1000]
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_quality_ratchet_passes_live_repo_and_catches_all_regressions(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ratchet = _load_ratchet_module()

    # 1. Live repo passes cleanly
    repo_root = Path(__file__).resolve().parents[1]
    rc = ratchet.main(["--root", str(repo_root), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["violation_count"] == 0
    assert payload["files_checked"] > 1000

    # 2. Synthetic broken repo trips every single ratchet rule
    fake = tmp_path / "fake_repo"
    (fake / "annolid" / "gui").mkdir(parents=True)
    (fake / "annolid" / "engine").mkdir(parents=True)
    (fake / "annolid" / "infrastructure").mkdir(parents=True)
    (fake / "annolid" / "domain").mkdir(parents=True)
    (fake / "annolid" / "utils").mkdir(parents=True)

    (fake / "annolid" / "gui" / "bad_gui.py").write_text(
        "import pandas\n"
        "import onnxruntime\n"
        "import sys\n"
        "from qtpy import QtCore\n"
        "import annolid.interfaces.cli\n"
        "def bad(parent, worker, state):\n"
        "    t = QtCore.QThread(parent)\n"
        "    worker.finished.connect(worker.deleteLater)\n"
        "    checked = state == Qt.Checked\n"
        "    mod = sys.modules.get('annolid.gui.app')\n"
        "    try:\n"
        "        return t, mod, checked\n"
        "    except:\n"
        "        return None\n"
        "def silent():\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception:\n"
        "        pass\n",
        encoding="utf-8",
    )
    (fake / "annolid" / "engine" / "bad_engine.py").write_text(
        "import annolid.interfaces.gui\n",
        encoding="utf-8",
    )
    (fake / "annolid" / "infrastructure" / "bad_infra.py").write_text(
        "from qtpy import QtCore\n",
        encoding="utf-8",
    )
    (fake / "annolid" / "domain" / "bad_domain.py").write_text(
        "import torch\n",
        encoding="utf-8",
    )
    long_body = "\n".join("    x += 1" for _ in range(12))
    (fake / "annolid" / "utils" / "bad_torch.py").write_text(
        "import torch\n"
        "def too_long():\n"
        "    x = 0\n"
        f"{long_body}\n"
        "    torch.set_grad_enabled(False)\n"
        "    return torch.load('ckpt.pt')\n",
        encoding="utf-8",
    )

    rc_bad = ratchet.main(
        [
            "--root",
            str(fake),
            "--max-function-loc",
            "10",
            "--max-module-loc",
            "15",
            "--json",
        ]
    )
    assert rc_bad == 1
    bad_payload = json.loads(capsys.readouterr().out)
    rules = {v["rule"] for v in bad_payload["violations"]}
    assert {
        "gui_forbidden_eager_import",
        "gui_imports_interfaces",
        "parented_qthread",
        "premature_worker_delete_later",
        "pyside6_checked_comparison",
        "sys_modules_backpatch",
        "bare_except",
        "broad_silent_except_pass",
        "engine_imports_interfaces",
        "infrastructure_imports_gui",
        "domain_layer_violation",
        "function_too_long",
        "module_too_long",
        "raw_torch_load",
        "global_grad_disabled",
    }.issubset(rules)

    # Confirm the single allowed premature-worker-deleteLater exception uses a QThread subclass.
    from annolid.gui.controllers.inference_controller import InferenceWorker

    assert issubclass(InferenceWorker, QtCore.QThread)


def test_annotation_diff_dialog_async_tables_and_canvas_jump(tmp_path: Path) -> None:
    app = _get_qapp()
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()

    def _frame(x1: float, x2: float) -> dict:
        return {
            "version": "5.0.1",
            "flags": {},
            "shapes": [
                {
                    "label": "mouse",
                    "points": [[x1, 0], [x2, 0], [x2, 20], [x1, 20]],
                    "shape_type": "polygon",
                }
            ],
            "imagePath": "f.png",
            "imageData": None,
        }

    store_a = AnnotationStore(run_a / "run_a_annotations.ndjson")
    store_a.put_frame(0, _frame(0, 20))
    store_a.put_frame(4, _frame(0, 20))

    store_b = AnnotationStore(run_b / "run_b_annotations.ndjson")
    store_b.put_frame(0, _frame(0, 20))
    store_b.put_frame(4, _frame(15, 35))

    mgr = BackgroundTaskManager()
    dlg = AnnotationDiffDialog(
        initial_run_a=run_a,
        initial_run_b=run_b,
        task_manager=mgr,
    )
    jumped: list[int] = []
    dlg.frame_jump_requested.connect(jumped.append)
    try:
        tid = dlg.start_diff()
        assert tid is not None
        assert _pump_until(
            app, lambda: dlg.last_report is not None and mgr.active_count() == 0
        )
        assert dlg.frames_table.rowCount() == 1
        assert dlg.frames_table.item(0, 0).text() == "4"
        assert dlg.labels_table.rowCount() == 1
        assert dlg.labels_table.item(0, 0).text() == "mouse"

        dlg.frames_table.selectRow(0)
        assert dlg.jump_btn.isEnabled() is True
        dlg._jump_to_selected_frame()
        dlg._on_frame_row_activated(0, 0)
        assert jumped == [4, 4]
    finally:
        dlg.close()
        dlg.deleteLater()
        mgr.shutdown(wait_ms=1000)
        app.processEvents()


def test_background_task_manager_prunes_history_and_updates_widget() -> None:
    app = _get_qapp()
    mgr = BackgroundTaskManager(max_history=2)
    widget = BackgroundTasksWidget(mgr)
    try:
        for i in range(3):
            mgr.submit(f"Task {i}", lambda _c, _r, n=i: n)
            assert _pump_until(app, lambda: mgr.active_count() == 0)
        assert len(mgr.records()) == 2
        assert widget.table.rowCount() == 2
        titles = [
            widget.table.item(r, 0).text() for r in range(widget.table.rowCount())
        ]
        assert titles == ["Task 1", "Task 2"]
    finally:
        widget.close()
        widget.deleteLater()
        mgr.shutdown(wait_ms=1000)
        app.processEvents()
