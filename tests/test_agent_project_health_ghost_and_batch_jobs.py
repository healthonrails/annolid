"""Tests for sandboxed project_health agent tools, /doctor /compact /diff slash commands,
non-destructive Canvas diff ghost overlays, and BackgroundTaskManager batch jobs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
from qtpy import QtGui, QtWidgets

from annolid.core.agent.gui_backend.command_registry import (
    build_root_slash_completion_entries,
    parse_direct_slash_command,
)
from annolid.core.agent.gui_backend.router import execute_direct_gui_command
from annolid.core.agent.tools import (
    AnnolidCompactAnnotationsTool,
    AnnolidDiffAnnotationRunsTool,
    AnnolidProjectDoctorTool,
    FunctionToolRegistry,
    register_nanobot_style_tools,
)
from annolid.gui.background_tasks import BackgroundTaskManager
from annolid.gui.controllers.canvas_enrichment_controller import (
    CanvasEnrichmentController,
)
from annolid.gui.mixins.lifecycle_mixin import LifecycleMixin
from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
from annolid.gui.widgets import AnnotationDiffDialog
from annolid.gui.widgets.canvas import Canvas
from annolid.infrastructure import AnnotationStore
from annolid.services.chat_project_health import (
    run_chat_compact_slash_tool,
    run_chat_diff_slash_tool,
    run_chat_doctor_slash_tool,
)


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


def _sample_frame(x1: float, x2: float, label: str = "mouse") -> dict:
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": [
            {
                "label": label,
                "points": [[x1, 5.0], [x2, 5.0], [x2, 25.0], [x1, 25.0]],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            },
            {
                "label": "nose",
                "points": [[x2 - 2.0, 15.0]],
                "group_id": None,
                "shape_type": "point",
                "flags": {},
            },
        ],
        "imagePath": "frame_000000000.png",
        "imageData": None,
        "imageHeight": 40,
        "imageWidth": 50,
    }


def test_agent_project_health_tools_registration_and_sandboxing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    writable_ws = tmp_path / "workspace"
    readonly_dir = tmp_path / "readonly_data"
    outside_dir = tmp_path / "outside"
    for d in (writable_ws, readonly_dir, outside_dir):
        d.mkdir(parents=True)

    # 1. Tools are registered cleanly in nanobot toolset
    registry = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            registry,
            allowed_dir=writable_ws,
            allowed_read_roots=[readonly_dir],
        )
    )
    assert {
        "project_doctor",
        "compact_annotations",
        "diff_annotation_runs",
    }.issubset(set(registry.tool_names))

    # Create stores inside writable_ws, readonly_dir, and outside_dir
    ws_run = writable_ws / "ws_run"
    ws_run.mkdir()
    ws_store = ws_run / "ws_run_annotations.ndjson"
    rec0 = json.dumps({"frame": 0, **_sample_frame(5, 25)})
    ws_store.write_text(f"{rec0}\n{rec0}\n{{corrupt\n", encoding="utf-8")

    ro_run = readonly_dir / "ro_run"
    ro_run.mkdir()
    AnnotationStore(ro_run / "ro_run_annotations.ndjson").put_frame(
        0, _sample_frame(15, 35)
    )

    out_run = outside_dir / "out_run"
    out_run.mkdir()
    AnnotationStore(out_run / "out_run_annotations.ndjson").put_frame(
        0, _sample_frame(0, 10)
    )

    # 2. ProjectDoctorTool sandboxing & execution
    doc_tool = AnnolidProjectDoctorTool(
        allowed_dir=writable_ws,
        allowed_read_roots=[readonly_dir],
    )
    # Blocked outside read roots
    res_out = json.loads(asyncio.run(doc_tool.execute(path=str(out_run))))
    assert res_out["ok"] is False
    assert "outside allowed read roots" in res_out["error"]

    # Allowed read-only audit on readonly_dir, but fix=True blocked outside writable_ws
    res_ro_read = json.loads(asyncio.run(doc_tool.execute(path=str(ro_run))))
    assert res_ro_read["ok"] is True
    assert res_ro_read["report"]["status"] == "healthy"

    res_ro_write = json.loads(asyncio.run(doc_tool.execute(path=str(ro_run), fix=True)))
    assert res_ro_write["ok"] is False
    assert "outside allowed directory" in res_ro_write["error"]

    # Allowed fix + JSON output inside writable_ws
    doc_out = writable_ws / "doctor.json"
    res_ws_fix = json.loads(
        asyncio.run(
            doc_tool.execute(
                path=str(ws_run),
                fix=True,
                compact=True,
                output=str(doc_out),
            )
        )
    )
    assert res_ws_fix["ok"] is True
    assert res_ws_fix["report"]["summary"]["unresolved_error_count"] == 0
    assert doc_out.is_file()

    # 3. CompactAnnotationsTool sandboxing & execution
    compact_tool = AnnolidCompactAnnotationsTool(
        allowed_dir=writable_ws,
        allowed_read_roots=[readonly_dir],
    )
    res_c_dry = json.loads(asyncio.run(compact_tool.execute(path=str(ro_run))))
    assert res_c_dry["ok"] is True
    res_c_ro_write = json.loads(
        asyncio.run(compact_tool.execute(path=str(ro_run), dry_run=False))
    )
    assert res_c_ro_write["ok"] is False
    assert "outside allowed directory" in res_c_ro_write["error"]

    # 4. DiffAnnotationRunsTool sandboxing & execution
    diff_tool = AnnolidDiffAnnotationRunsTool(
        allowed_dir=writable_ws,
        allowed_read_roots=[readonly_dir],
    )
    res_d_block = json.loads(
        asyncio.run(diff_tool.execute(run_a=str(ws_run), run_b=str(out_run)))
    )
    assert res_d_block["ok"] is False

    res_d_block_csv = json.loads(
        asyncio.run(
            diff_tool.execute(
                run_a=str(ws_run),
                run_b=str(ro_run),
                review_csv=str(outside_dir / "escape.csv"),
            )
        )
    )
    assert res_d_block_csv["ok"] is False

    csv_out = writable_ws / "diff_review.csv"
    res_d_ok = json.loads(
        asyncio.run(
            diff_tool.execute(
                run_a=str(ws_run),
                run_b=str(ro_run),
                review_csv=str(csv_out),
            )
        )
    )
    assert res_d_ok["ok"] is True
    assert res_d_ok["report"]["summary"]["frames_in_both"] == 1
    assert csv_out.is_file()


def test_slash_commands_doctor_compact_diff_parsing_completion_and_router(
    tmp_path: Path,
) -> None:
    entries = {
        entry["search"]: entry for entry in build_root_slash_completion_entries()
    }
    assert {"/doctor", "/compact", "/diff"}.issubset(set(entries.keys()))

    assert parse_direct_slash_command("/doctor /tmp/proj --fix --compact") == {
        "name": "doctor_slash",
        "args": {"path": "/tmp/proj", "fix": True, "compact": True},
    }
    assert parse_direct_slash_command(
        "/compact /tmp/res --apply --salvage-corrupt"
    ) == {
        "name": "compact_slash",
        "args": {"path": "/tmp/res", "dry_run": False, "salvage_corrupt": True},
    }
    assert parse_direct_slash_command("/diff /a /b iou=0.6 top_k=10 labels=mouse") == {
        "name": "diff_slash",
        "args": {
            "run_a": "/a",
            "run_b": "/b",
            "iou_threshold": 0.6,
            "top_k": 10,
            "labels": "mouse",
        },
    }
    assert parse_direct_slash_command("/diff /candidate")["args"]["run_a"] == ""
    assert (
        parse_direct_slash_command("/diff /candidate")["args"]["run_b"] == "/candidate"
    )

    # End-to-end router dispatch via chat_project_health service facade
    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    store_a = run_a / "run_a_annotations.ndjson"
    rec = json.dumps({"frame": 0, **_sample_frame(0, 20)})
    store_a.write_text(f"{rec}\n{rec}\n", encoding="utf-8")
    AnnotationStore(run_b / "run_b_annotations.ndjson").put_frame(
        0, _sample_frame(10, 30)
    )

    doc_msg = asyncio.run(
        execute_direct_gui_command(
            parse_direct_slash_command(f"/doctor {run_a}"),
            doctor_slash=lambda **kw: run_chat_doctor_slash_tool(
                **kw, allowed_dir=tmp_path
            ),
        )
    )
    assert "Annolid Project Doctor" in str(doc_msg)

    compact_msg = asyncio.run(
        execute_direct_gui_command(
            parse_direct_slash_command(f"/compact {run_a} --apply"),
            compact_slash=lambda **kw: run_chat_compact_slash_tool(
                **kw, allowed_dir=tmp_path
            ),
        )
    )
    assert "COMPACTED" in str(compact_msg)

    diff_msg = asyncio.run(
        execute_direct_gui_command(
            parse_direct_slash_command(f"/diff {run_b}"),
            diff_slash=lambda **kw: run_chat_diff_slash_tool(
                **kw, default_source=run_a, allowed_dir=tmp_path
            ),
        )
    )
    assert "Annotation Diff:" in str(diff_msg)


def test_canvas_non_destructive_diff_ghost_overlay_and_dialog_integration(
    tmp_path: Path,
) -> None:
    app = _get_qapp()
    canvas = Canvas()
    qimg = QtGui.QImage(64, 64, QtGui.QImage.Format_RGB888)
    qimg.fill(QtGui.QColor(30, 30, 30))
    canvas.loadPixmap(QtGui.QPixmap.fromImage(qimg))

    ghosts = [
        {
            "label": "mouse",
            "shape_type": "polygon",
            "points": [[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]],
        },
        {"label": "nose", "shape_type": "point", "points": [[38.0, 25.0]]},
    ]
    canvas.setDiffGhostShapes(ghosts)
    assert canvas.shapes == []  # strictly non-destructive
    assert len(canvas.diffGhostShapes()) == 2

    # Offscreen paintEvent smoke test exercises _draw_diff_ghost_overlay cleanly
    canvas.resize(80, 80)
    rendered = canvas.grab()
    assert not rendered.isNull()

    # CanvasEnrichmentController restores active ghost overlay on matching frame only
    host = SimpleNamespace(
        canvas=canvas,
        _active_diff_ghost_overlay=(4, ghosts),
    )
    ctrl = CanvasEnrichmentController(host)
    ctrl.image_to_canvas(qimg, tmp_path / "f4.png", 4)
    assert len(canvas.diffGhostShapes()) == 2
    assert canvas.shapes == []

    ctrl.image_to_canvas(qimg, tmp_path / "f5.png", 5)
    assert canvas.diffGhostShapes() == []

    # AnnotationDiffDialog emits ghost overlay on jump and clears on toggle/close
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    run_a.mkdir()
    run_b.mkdir()
    AnnotationStore(run_a / "a_annotations.ndjson").put_frame(4, _sample_frame(0, 20))
    AnnotationStore(run_b / "b_annotations.ndjson").put_frame(4, _sample_frame(15, 35))

    mgr = BackgroundTaskManager()
    dlg = AnnotationDiffDialog(
        initial_run_a=run_a,
        initial_run_b=run_b,
        task_manager=mgr,
    )
    ghost_events: list[tuple[int, list]] = []
    clear_events: list[bool] = []
    jump_events: list[int] = []
    dlg.diff_ghost_requested.connect(lambda f, g: ghost_events.append((f, g)))
    dlg.diff_ghost_cleared.connect(lambda: clear_events.append(True))
    dlg.frame_jump_requested.connect(jump_events.append)
    try:
        dlg.start_diff()
        assert _pump_until(
            app, lambda: dlg.last_report is not None and mgr.active_count() == 0
        )
        dlg.frames_table.selectRow(0)
        dlg._jump_to_selected_frame()
        assert jump_events == [4]
        assert len(ghost_events) == 1
        assert ghost_events[0][0] == 4
        assert len(ghost_events[0][1]) == 2

        dlg.ghost_overlay_checkbox.setChecked(False)
        assert len(clear_events) >= 1
    finally:
        dlg.close()
        dlg.deleteLater()
        canvas.deleteLater()
        mgr.shutdown(wait_ms=1000)
        app.processEvents()


def test_background_task_manager_batch_compaction_and_coco_export(
    tmp_path: Path,
) -> None:
    app = _get_qapp()

    class _BatchWindow(
        ToolingDialogsMixin,
        WorkflowActionsMixin,
        LifecycleMixin,
        QtWidgets.QMainWindow,
    ):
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

    win = _BatchWindow()
    try:
        win._setup_compact_annotations_action()
        assert hasattr(win, "compact_annotations_action")

        # 1. Background NDJSON compaction
        store_dir = tmp_path / "compact_me"
        store_dir.mkdir()
        store_path = store_dir / "compact_me_annotations.ndjson"
        rec = json.dumps({"frame": 0, **_sample_frame(0, 20)})
        store_path.write_text(f"{rec}\n{rec}\n", encoding="utf-8")

        tid = win.compact_annotation_stores_in_background(store_dir)
        assert tid is not None
        assert win.background_tasks_dock.isHidden() is False
        assert _pump_until(app, lambda: win.background_task_manager.active_count() == 0)
        rec_c = win.background_task_manager.get(tid)
        assert rec_c is not None and rec_c.status == "completed"
        non_empty = [
            line
            for line in store_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(non_empty) == 1

        # 2. Background COCO export + zip archival
        in_dir = tmp_path / "lm_export"
        in_dir.mkdir()
        for idx in range(2):
            img_name = f"frame_{idx:03d}.png"
            Image.fromarray(np.full((40, 50, 3), 100 + idx * 15, dtype=np.uint8)).save(
                in_dir / img_name
            )
            payload = _sample_frame(5, 25)
            payload["imagePath"] = img_name
            payload["shapes"] = [payload["shapes"][0]]
            (in_dir / f"frame_{idx:03d}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        export_dir = tmp_path / "coco_out"
        tid_coco = win._start_coco_export_background_task(
            input_anno_dir=str(in_dir),
            export_dir=export_dir,
            labels_file=None,
            num_train_frames=0.5,
            output_mode="segmentation",
            pose_schema_path=None,
        )
        assert _pump_until(
            app,
            lambda: win.background_task_manager.active_count() == 0,
            timeout_s=10.0,
        )
        coco_rec = win.background_task_manager.get(tid_coco)
        assert coco_rec is not None and coco_rec.status == "completed"
        assert (export_dir / "train" / "annotations.json").is_file()
        assert (tmp_path / "coco_out.zip").is_file()

        win.clean_up()
    finally:
        win.close()
        win.deleteLater()
        app.processEvents()


def test_polish_non_modal_diff_dialog_quoted_slash_paths_and_workspace_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _get_qapp()

    # 1. Quoted paths with spaces parse accurately for /doctor and /compact
    assert parse_direct_slash_command('/doctor "/tmp/my lab/proj" --fix --compact') == {
        "name": "doctor_slash",
        "args": {"path": "/tmp/my lab/proj", "fix": True, "compact": True},
    }
    assert parse_direct_slash_command(
        '/compact "/tmp/my lab/res" --apply --salvage-corrupt'
    ) == {
        "name": "compact_slash",
        "args": {
            "path": "/tmp/my lab/res",
            "dry_run": False,
            "salvage_corrupt": True,
        },
    }

    # 2. .annolid/workspace/... alias resolves against HOME
    monkeypatch.setenv("HOME", str(tmp_path))
    ws_dir = tmp_path / ".annolid" / "workspace" / "proj_a"
    ws_dir.mkdir(parents=True)
    AnnotationStore(ws_dir / "proj_a_annotations.ndjson").put_frame(
        0, _sample_frame(0, 20)
    )
    res_alias = run_chat_doctor_slash_tool(
        path=".annolid/workspace/proj_a",
        allowed_dir=tmp_path / ".annolid" / "workspace",
    )
    assert res_alias["ok"] is True
    assert res_alias["report"]["status"] == "healthy"

    # 3. Non-modal _open_annotation_diff_dialog reuses instance and cleans up on shutdown
    class _DiffHostWindow(ToolingDialogsMixin, LifecycleMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.menus = SimpleNamespace(
                file=self.menuBar().addMenu("File"),
                view=self.menuBar().addMenu("View"),
            )
            self.canvas = Canvas()
            self.frame_number = 4
            self.jumped_frames: list[int] = []
            self.video_loader = None
            self.frame_loader = None
            self.audio_loader = None
            self.active_threads = []

        def set_frame_number(self, idx: int) -> None:
            self.frame_number = int(idx)
            self.jumped_frames.append(int(idx))

    host = _DiffHostWindow()
    try:
        host._open_annotation_diff_dialog()
        dlg1 = host._annotation_diff_dialog
        assert dlg1 is not None
        assert dlg1.isModal() is False

        # Re-invoking reuses the open non-modal dialog
        host._open_annotation_diff_dialog()
        assert host._annotation_diff_dialog is dlg1

        # Emitting ghost + jump updates canvas and host frame
        ghosts = [
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[1.0, 1.0], [10.0, 1.0], [10.0, 10.0]],
            }
        ]
        dlg1.diff_ghost_requested.emit(4, ghosts)
        dlg1.frame_jump_requested.emit(4)
        assert host.jumped_frames == [4]
        assert len(host.canvas.diffGhostShapes()) == 1

        # clean_up closes the non-modal dialog and clears ghost overlay
        host.clean_up()
        app.processEvents()
        assert host._active_diff_ghost_overlay is None
        assert host.canvas.diffGhostShapes() == []
    finally:
        if getattr(host, "_annotation_diff_dialog", None) is not None:
            host._annotation_diff_dialog.close()
            host._annotation_diff_dialog.deleteLater()
        host.canvas.deleteLater()
        host.close()
        host.deleteLater()
        app.processEvents()
