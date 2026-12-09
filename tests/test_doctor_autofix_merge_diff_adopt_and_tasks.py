"""Regression tests for Doctor auto-fix/training-readiness, materialize/merge, diff adopt, and BackgroundTasks exports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import time

from qtpy import QtCore, QtGui, QtWidgets

from annolid.engine.cli import main as cli_main
from annolid.infrastructure import AnnotationStore, atomic_write_json


def _poly_shape(
    label: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    group_id: int | None = None,
    description: str = "",
) -> dict:
    return {
        "label": label,
        "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "group_id": group_id,
        "description": description,
        "shape_type": "polygon",
        "flags": {},
    }


def _frame_payload(image_path: str, shapes: list[dict], **extra) -> dict:
    payload = {
        "version": "5.0.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_path,
        "imageData": None,
        "imageHeight": 200,
        "imageWidth": 200,
    }
    payload.update(extra)
    return payload


def _spin_until(predicate, timeout_s: float = 5.0) -> bool:
    app = QtWidgets.QApplication.instance()
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if app is not None:
            app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    if app is not None:
        app.processEvents()
    return bool(predicate())


def test_project_doctor_safe_autofix_dry_run_and_apply_json_and_ndjson(
    tmp_path: Path,
) -> None:
    from annolid.services.project_doctor import run_project_doctor

    proj = tmp_path / "session_a"
    proj.mkdir()
    img_path = proj / "frame_000000000.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")

    valid_shape = _poly_shape("mouse", 10, 10, 50, 50)
    bad_2pt = {"label": "mouse", "shape_type": "polygon", "points": [[1, 1], [2, 2]]}
    zero_area = {
        "label": "mouse",
        "shape_type": "polygon",
        "points": [[0, 0], [10, 0], [20, 0]],
    }
    json_file = proj / "session_a_000000000.json"
    atomic_write_json(
        json_file,
        _frame_payload(
            "/moved/from/other/machine/frame_000000000.png",
            [valid_shape, dict(valid_shape), bad_2pt, zero_area],
        ),
    )

    store_path = proj / "session_a_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        1,
        _frame_payload(
            "frame_000000001.png", [valid_shape, dict(valid_shape), zero_area]
        ),
    )
    store.put_frame(
        1,
        _frame_payload(
            "frame_000000001.png", [valid_shape, dict(valid_shape), zero_area]
        ),
    )
    AnnotationStore.flush_active_buffers(store_path)

    original_json_text = json_file.read_text(encoding="utf-8")
    original_store_bytes = store_path.read_bytes()

    dry = run_project_doctor(proj, fix=True, compact=True, dry_run=True)
    assert dry.summary["dry_run"] is True
    assert dry.summary["fixes_applied"] == 0
    assert dry.summary["fixes_planned"] >= 3
    assert json_file.read_text(encoding="utf-8") == original_json_text
    assert store_path.read_bytes() == original_store_bytes
    assert "Planned Fixes (dry-run)" in dry.format_text()

    applied = run_project_doctor(
        proj, fix=True, compact=True, dry_run=False, backup=True
    )
    assert applied.summary["fixes_applied"] >= 3
    assert applied.summary["unresolved_error_count"] == 0
    assert list(proj.glob("session_a_000000000.json.*.bak"))
    assert list(proj.glob("session_a_annotations.ndjson.*.bak"))

    repaired_json = json.loads(json_file.read_text(encoding="utf-8"))
    assert repaired_json["imagePath"] == "frame_000000000.png"
    assert len(repaired_json["shapes"]) == 1

    repaired_store = AnnotationStore(store_path).get_frame_fast(1)
    assert repaired_store is not None
    assert len(repaired_store["shapes"]) == 1

    recheck = run_project_doctor(proj, fix=False, compact=False)
    assert recheck.status == "healthy"
    assert recheck.summary["error_count"] == 0
    assert recheck.summary["warning_count"] == 0


def test_project_doctor_training_readiness_cli_and_slash(
    tmp_path: Path, capsys
) -> None:
    from annolid.core.agent.gui_backend.command_registry import (
        parse_direct_slash_command,
    )
    from annolid.services.chat_project_health import run_chat_doctor_slash_tool
    from annolid.services.project_doctor import run_project_doctor

    root = tmp_path / "train_dataset"
    vid = root / "video_1"
    vid.mkdir(parents=True)
    img0 = vid / "f0.png"
    img0.write_bytes(b"\x89PNG\r\n\x1a\n")

    # Frame 0 exists on disk AND in NDJSON; disk .json must take precedence without double-counting.
    atomic_write_json(
        vid / "video_1_000000000.json",
        _frame_payload(
            "f0.png",
            [_poly_shape("mouse", i * 2, 0, i * 2 + 10, 10) for i in range(25)]
            + [_poly_shape("rare_behavior", 50, 50, 70, 70)],
        ),
    )
    store_path = vid / "video_1_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        0,
        _frame_payload("f0.png", [_poly_shape("mouse", 0, 0, 10, 10)]),
    )
    store.put_frame(
        1,
        _frame_payload("f1.png", []),
    )
    AnnotationStore.flush_active_buffers(store_path)

    report = run_project_doctor(root, training_ready=True, min_class_examples=5)
    tr = report.summary["training_readiness"]
    assert tr["ready"] is True
    assert tr["total_labeled_frames"] == 1
    assert tr["total_empty_frames"] == 1
    assert tr["label_counts"] == {"mouse": 25, "rare_behavior": 1}
    assert tr["source_group_count"] == 1
    assert tr["imbalance_ratio"] == 25.0
    codes = {iss.code for iss in report.issues}
    assert "training_single_source_group" in codes
    assert "training_rare_class" in codes
    assert "training_class_imbalance" in codes
    assert "Training Readiness [READY]" in report.format_text()

    rc = cli_main(["doctor", str(root), "--training-ready", "--json"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["summary"]["training_readiness"]["imbalance_ratio"] == 25.0

    parsed = parse_direct_slash_command(
        f'/doctor "{root}" --training-ready --fix --dry-run'
    )
    assert parsed["name"] == "doctor_slash"
    assert parsed["args"]["training_ready"] is True
    assert parsed["args"]["fix"] is True
    assert parsed["args"]["dry_run"] is True

    # Dry-run fix is allowed on a read-only root outside writable workspace,
    # whereas non-dry-run fix outside allowed_dir is rejected.
    writable = tmp_path / "workspace"
    writable.mkdir()
    ro_dry = run_chat_doctor_slash_tool(
        path=str(root),
        fix=True,
        dry_run=True,
        training_ready=True,
        allowed_dir=writable,
        allowed_read_roots=[root],
    )
    assert ro_dry["ok"] is True
    assert ro_dry["report"]["summary"]["training_readiness"]["unique_labels"] == 2

    ro_mut = run_chat_doctor_slash_tool(
        path=str(root),
        fix=True,
        dry_run=False,
        allowed_dir=writable,
        allowed_read_roots=[root],
    )
    assert ro_mut["ok"] is False
    assert "outside writable workspace" in ro_mut["error"]


def test_annotation_materialize_roundtrip_cli_and_agent_tool(
    tmp_path: Path, capsys
) -> None:
    from annolid.core.agent.tools.project_health import (
        AnnolidMaterializeAnnotationsTool,
    )
    from annolid.services.annotation_ops import materialize_annotation_store

    src_dir = tmp_path / "clip1_results"
    src_dir.mkdir()
    store_path = src_dir / "clip1_results_annotations.ndjson"
    store = AnnotationStore(store_path)
    for fnum in (0, 5, 10):
        store.put_frame(
            fnum,
            _frame_payload(
                f"frame_{fnum:09d}.png",
                [_poly_shape("mouse", fnum, 10, fnum + 20, 30)],
            ),
        )
    AnnotationStore.flush_active_buffers(store_path)

    # Pre-existing manual seed on frame 5 must be preserved when overwrite=False.
    out_json_dir = tmp_path / "exported_json"
    out_json_dir.mkdir()
    seed_file = out_json_dir / "clip1_results_000000005.json"
    atomic_write_json(
        seed_file,
        _frame_payload("frame_000000005.png", [_poly_shape("manual_seed", 0, 0, 5, 5)]),
    )

    res_to_json = materialize_annotation_store(
        src_dir,
        direction="to-json",
        output_path=out_json_dir,
        overwrite=False,
    )
    assert res_to_json.frames_seen == 3
    assert res_to_json.frames_written == 2
    assert res_to_json.frames_skipped == 1
    assert (out_json_dir / "clip1_results_000000000.json").is_file()
    assert (out_json_dir / "clip1_results_000000010.json").is_file()
    assert (
        json.loads(seed_file.read_text(encoding="utf-8"))["shapes"][0]["label"]
        == "manual_seed"
    )

    # Round-trip back to a new NDJSON store via CLI.
    rebuilt_store = tmp_path / "rebuilt_annotations.ndjson"
    rc = cli_main(
        [
            "annotations",
            "materialize",
            str(out_json_dir),
            "--to-ndjson",
            "--output",
            str(rebuilt_store),
            "--json",
        ]
    )
    assert rc == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["frames_written"] == 3
    rebuilt = AnnotationStore(rebuilt_store)
    assert rebuilt.get_frame_fast(5)["shapes"][0]["label"] == "manual_seed"
    assert rebuilt.get_frame_fast(10)["shapes"][0]["label"] == "mouse"

    # Sandboxed agent tool enforces allowed_dir and defaults dry_run=True.
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = AnnolidMaterializeAnnotationsTool(
        allowed_dir=ws, allowed_read_roots=[src_dir]
    )
    dry_out = json.loads(
        asyncio.run(
            tool.execute(
                source=str(src_dir),
                direction="to-json",
                output=str(ws / "dry_json"),
            )
        )
    )
    assert dry_out["ok"] is True
    assert dry_out["result"]["dry_run"] is True
    assert not (ws / "dry_json").exists()

    blocked = json.loads(
        asyncio.run(
            tool.execute(
                source=str(src_dir),
                direction="to-json",
                output=str(tmp_path / "escaped"),
                dry_run=False,
            )
        )
    )
    assert blocked["ok"] is False


def test_annotation_merge_strategies_html_diff_cli_and_tool(
    tmp_path: Path, capsys
) -> None:
    from annolid.core.agent.tools.project_health import (
        AnnolidDiffAnnotationRunsTool,
        AnnolidMergeAnnotationsTool,
    )
    from annolid.services.annotation_ops import (
        diff_annotation_runs,
        merge_annotation_runs,
        write_diff_report_html,
    )

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()

    shared_shape = _poly_shape("arena", 0, 0, 100, 100)
    mouse_a = _poly_shape("mouse", 10, 10, 40, 40)
    mouse_b = _poly_shape("mouse", 50, 50, 80, 80, group_id=2, description="rater_b")

    store_a = AnnotationStore(run_a / "run_a_annotations.ndjson")
    store_a.put_frame(0, _frame_payload("f0.png", [mouse_a]))
    store_a.put_frame(1, _frame_payload("f1.png", [shared_shape, mouse_a]))
    AnnotationStore.flush_active_buffers(store_a.store_path)

    store_b = AnnotationStore(run_b / "run_b_annotations.ndjson")
    store_b.put_frame(1, _frame_payload("f1.png", [shared_shape, mouse_b]))
    store_b.put_frame(2, _frame_payload("f2.png", [mouse_b]))
    AnnotationStore.flush_active_buffers(store_b.store_path)

    merged_union_path = tmp_path / "merged_union_annotations.ndjson"
    res_union = merge_annotation_runs(
        run_a,
        run_b,
        merged_union_path,
        strategy="union",
    )
    assert res_union.frames_only_a == 1
    assert res_union.frames_only_b == 1
    assert res_union.frames_overlapping == 1
    assert res_union.frames_conflicted == 1
    assert res_union.frames_written == 3

    union_store = AnnotationStore(merged_union_path)
    # shared_shape deduplicated; both mouse_a and mouse_b kept -> 3 shapes on frame 1.
    f1_shapes = union_store.get_frame_fast(1)["shapes"]
    assert len(f1_shapes) == 3

    # CLI merge with prefer-b into JSON folder.
    merged_json_dir = tmp_path / "merged_b_json"
    rc = cli_main(
        [
            "annotations",
            "merge",
            str(run_a),
            str(run_b),
            "--output",
            str(merged_json_dir),
            "--strategy",
            "prefer-b",
            "--format",
            "json",
            "--json",
        ]
    )
    assert rc == 0
    merge_cli_payload = json.loads(capsys.readouterr().out)
    assert merge_cli_payload["frames_written"] == 3
    f1_b = json.loads(
        (merged_json_dir / "merged_b_json_000000001.json").read_text(encoding="utf-8")
    )
    assert any(s.get("description") == "rater_b" for s in f1_b["shapes"])

    # HTML diff report via service, CLI, and sandboxed agent tool.
    diff_report = diff_annotation_runs(run_a, run_b, iou_threshold=0.5)
    html_file = tmp_path / "diff_report.html"
    write_diff_report_html(diff_report, html_file)
    html_text = html_file.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "Annolid Annotation Diff Report" in html_text
    assert "mouse" in html_text

    cli_html = tmp_path / "cli_diff.html"
    rc_diff = cli_main(
        [
            "annotations",
            "diff",
            str(run_a),
            str(run_b),
            "--report-html",
            str(cli_html),
            "--json",
        ]
    )
    assert rc_diff == 0
    assert cli_html.is_file()

    ws = tmp_path / "agent_ws"
    ws.mkdir()
    diff_tool = AnnolidDiffAnnotationRunsTool(
        allowed_dir=ws, allowed_read_roots=[run_a, run_b]
    )
    diff_out = json.loads(
        asyncio.run(
            diff_tool.execute(
                run_a=str(run_a),
                run_b=str(run_b),
                report_html=str(ws / "tool_diff.html"),
            )
        )
    )
    assert diff_out["ok"] is True
    assert (ws / "tool_diff.html").is_file()

    merge_tool = AnnolidMergeAnnotationsTool(
        allowed_dir=ws, allowed_read_roots=[run_a, run_b]
    )
    merge_out = json.loads(
        asyncio.run(
            merge_tool.execute(
                run_a=str(run_a),
                run_b=str(run_b),
                output=str(ws / "merged_out_annotations.ndjson"),
                strategy="prefer-b",
                dry_run=False,
            )
        )
    )
    assert merge_out["ok"] is True
    assert (ws / "merged_out_annotations.ndjson").is_file()


def test_diff_dialog_navigation_and_undoable_run_b_adopt(tmp_path: Path) -> None:
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.shape import Shape
    from annolid.gui.widgets.annotation_diff_dialog import AnnotationDiffDialog
    from annolid.gui.widgets.canvas import Canvas

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    run_a = tmp_path / "a_run"
    run_b = tmp_path / "b_run"
    run_a.mkdir()
    run_b.mkdir()
    sa = AnnotationStore(run_a / "a_run_annotations.ndjson")
    sa.put_frame(
        0,
        _frame_payload(
            "f0.png",
            [_poly_shape("arena", 0, 0, 100, 100), _poly_shape("mouse", 5, 5, 25, 25)],
        ),
    )
    sa.put_frame(2, _frame_payload("f2.png", [_poly_shape("mouse", 5, 5, 25, 25)]))
    AnnotationStore.flush_active_buffers(sa.store_path)

    sb = AnnotationStore(run_b / "b_run_annotations.ndjson")
    sb.put_frame(
        0,
        _frame_payload(
            "f0.png",
            [_poly_shape("mouse", 60, 60, 90, 90, group_id=7, description="better_b")],
        ),
    )
    sb.put_frame(
        2,
        _frame_payload("f2.png", [_poly_shape("mouse", 70, 70, 95, 95)]),
    )
    AnnotationStore.flush_active_buffers(sb.store_path)

    dlg = AnnotationDiffDialog(initial_run_a=run_a, initial_run_b=run_b)
    jumped: list[int] = []
    ghosts: list[tuple[int, list]] = []
    adopted_signals: list[tuple[int, list, str]] = []
    dlg.frame_jump_requested.connect(lambda f: jumped.append(int(f)))
    dlg.diff_ghost_requested.connect(lambda f, sh: ghosts.append((int(f), list(sh))))
    dlg.adopt_run_b_requested.connect(
        lambda f, sh, m: adopted_signals.append((int(f), list(sh), str(m)))
    )

    try:
        dlg.start_diff()
        assert _spin_until(lambda: dlg.last_report is not None)
        assert dlg.frames_table.rowCount() == 2
        assert dlg.prev_divergent_btn.isEnabled()
        assert dlg.next_divergent_btn.isEnabled()
        assert dlg.adopt_btn.isEnabled()
        assert dlg.export_html_btn.isEnabled()

        # Step Next / Prev through divergent frames
        first_frame = dlg._selected_frame_number()
        second_frame = dlg.step_divergent_frame(1)
        assert second_frame is not None and second_frame != first_frame
        assert dlg.step_divergent_frame(-1) == first_frame
        assert len(jumped) >= 2
        assert len(ghosts) >= 2

        # Select frame 0 explicitly and adopt into a real Canvas host.
        for row in range(dlg.frames_table.rowCount()):
            if int(dlg.frames_table.item(row, 0).text()) == 0:
                dlg.frames_table.selectRow(row)
                break

        class _Host(ToolingDialogsMixin):
            def __init__(self) -> None:
                self.frame_number = 0
                self.canvas = Canvas()
                self.dirty_calls = 0
                self.jumped_to: list[int] = []

            def set_frame_number(self, f: int) -> None:
                self.frame_number = int(f)
                self.jumped_to.append(int(f))

            def setDirty(self) -> None:
                self.dirty_calls += 1

        host = _Host()
        existing_arena = Shape(label="arena", shape_type="polygon")
        for x, y in ((0, 0), (100, 0), (100, 100), (0, 100)):
            existing_arena.addPoint(QtCore.QPointF(x, y))
        existing_arena.close()
        existing_mouse = Shape(label="mouse", shape_type="polygon")
        for x, y in ((5, 5), (25, 5), (25, 25), (5, 25)):
            existing_mouse.addPoint(QtCore.QPointF(x, y))
        existing_mouse.close()
        host.canvas.loadShapes([existing_arena, existing_mouse], replace=True)
        host.canvas.setDiffGhostShapes(
            [
                {
                    "label": "mouse",
                    "shape_type": "polygon",
                    "points": [[60, 60], [90, 60], [90, 90], [60, 90]],
                }
            ]
        )

        dlg.adopt_run_b_requested.connect(host._adopt_diff_run_b_shapes)
        adopted_count = dlg._adopt_selected_frame_run_b()
        assert adopted_count == 1
        assert adopted_signals[-1][2] == "replace_matching_labels"
        assert host.dirty_calls == 1
        assert host.canvas.diffGhostShapes() == []
        labels_after = sorted(s.label for s in host.canvas.shapes)
        assert labels_after == ["arena", "mouse"]
        adopted_mouse = next(s for s in host.canvas.shapes if s.label == "mouse")
        assert adopted_mouse.group_id == 7
        assert adopted_mouse.description == "better_b"
        assert adopted_mouse.points[0].x() == 60.0

        # Undo restores the exact pre-adopt frame shapes!
        host.canvas.restoreShape()
        restored_mouse = next(s for s in host.canvas.shapes if s.label == "mouse")
        assert restored_mouse.points[0].x() == 5.0

        # Replace-all mode replaces even non-matching labels.
        idx_all = dlg.adopt_mode_combo.findData("replace_all")
        dlg.adopt_mode_combo.setCurrentIndex(idx_all)
        dlg._adopt_selected_frame_run_b()
        assert [s.label for s in host.canvas.shapes] == ["mouse"]
    finally:
        dlg.close()


def test_background_task_manager_open_folder_and_async_exports(
    tmp_path: Path, monkeypatch
) -> None:
    from annolid.gui.background_tasks import BackgroundTaskManager
    from annolid.gui.controllers.boris_sync_controller import BorisSyncController
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
    from annolid.gui.widgets.background_tasks_dock import BackgroundTasksDock

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    manager = BackgroundTaskManager()
    dock = BackgroundTasksDock(manager)
    opened_urls: list[str] = []
    monkeypatch.setattr(
        QtGui.QDesktopServices,
        "openUrl",
        staticmethod(lambda url: opened_urls.append(url.toLocalFile()) or True),
    )

    try:
        out_dir = tmp_path / "export_out"
        out_dir.mkdir()
        tid = manager.submit(
            "Sample Export",
            lambda _ev, rep: (rep(100, "Exported"), {"output_path": str(out_dir)})[1],
            category="export",
        )
        assert _spin_until(
            lambda: (rec := manager.get(tid)) is not None and rec.status == "completed"
        )
        btn = dock.widget_panel.table.cellWidget(0, 5)
        assert isinstance(btn, QtWidgets.QPushButton)
        assert btn.isEnabled()
        assert btn.text() == "Open Folder"
        btn.click()
        assert opened_urls == [str(out_dir.resolve())]

        # Test ToolingDialogsMixin.materialize_annotation_store_in_background
        src_store_dir = tmp_path / "sync_src"
        src_store_dir.mkdir()
        st = AnnotationStore(src_store_dir / "sync_src_annotations.ndjson")
        st.put_frame(0, _frame_payload("f0.png", [_poly_shape("mouse", 0, 0, 10, 10)]))
        AnnotationStore.flush_active_buffers(st.store_path)

        sync_out = tmp_path / "sync_json_out"

        class _ExportHost(ToolingDialogsMixin, WorkflowActionsMixin):
            def __init__(self) -> None:
                self._background_task_manager = manager
                self.background_tasks_dock = dock
                self.filename = str(tmp_path / "clip.mp4")
                self.video_file = str(tmp_path / "clip.mp4")
                self.fps = 30.0
                self.project_schema = None
                self.behavior_controller = SimpleNamespace(
                    export_detailed_rows=lambda timestamp_fallback=None: [
                        {
                            "frame": 0,
                            "time": 0.0,
                            "behavior": "groom",
                            "subject": "mouse_1",
                            "status": "START",
                        }
                    ]
                )

            def tr(self, text: str) -> str:
                return text

            def statusBar(self):
                return None

        host = _ExportHost()
        sync_tid = host.materialize_annotation_store_in_background(
            src_store_dir, direction="to-json", output_path=sync_out
        )
        assert sync_tid is not None
        assert _spin_until(
            lambda: (rec := manager.get(sync_tid)) is not None
            and rec.status == "completed"
        )
        assert (sync_out / "sync_src_000000000.json").is_file()

        # Test WorkflowActionsMixin._start_coco_to_labelme_background_task
        coco_out = tmp_path / "coco_to_lm_out"
        coco_out.mkdir()
        from annolid.annotation import coco2labelme

        monkeypatch.setattr(
            coco2labelme,
            "convert_coco_annotations_dir_to_labelme_dataset",
            lambda *a, **k: {"converted_images": 2, "shapes_total": 4},
        )
        cfg = SimpleNamespace(
            annotations_dir=str(tmp_path),
            output_dir=str(coco_out),
            images_dir=None,
            recursive=False,
            link_mode="copy",
            write_pose_schema=True,
        )
        coco_tid = host._start_coco_to_labelme_background_task(cfg)
        assert _spin_until(
            lambda: (rec := manager.get(coco_tid)) is not None
            and rec.status == "completed"
        )
        assert manager.get(coco_tid).output_path == str(coco_out)

        # Test BorisSyncController async export via BackgroundTaskManager
        boris_csv = tmp_path / "events_out.csv"
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            staticmethod(
                lambda *a, **k: (str(boris_csv), "Annolid Behavior CSV (*.csv)")
            ),
        )
        boris_ctrl = BorisSyncController(host)
        before_ids = {r.task_id for r in manager.records()}
        boris_ctrl.save_timestamp_list()
        after_ids = [
            r.task_id for r in manager.records() if r.task_id not in before_ids
        ]
        assert len(after_ids) == 1
        assert _spin_until(
            lambda: (rec := manager.get(after_ids[0])) is not None
            and rec.status == "completed"
        )
        assert boris_csv.is_file()
        assert manager.get(after_ids[0]).output_path == str(boris_csv)
    finally:
        dock.close()
        manager.shutdown(wait_ms=1000)


def test_quality_ratchet_enforces_subprocess_run_timeout(tmp_path: Path) -> None:
    import importlib.util
    import sys

    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_quality_ratchet.py"
    )
    spec = importlib.util.spec_from_file_location(
        "check_quality_ratchet_mod", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    pkg = tmp_path / "annolid"
    pkg.mkdir()
    bad_file = pkg / "bad_subproc.py"
    bad_file.write_text(
        "import subprocess\ndef f():\n    return subprocess.run(['echo', 'hi'], check=True)\n",
        encoding="utf-8",
    )
    ok_file = pkg / "ok_subproc.py"
    ok_file.write_text(
        "import subprocess\ndef g():\n    return subprocess.run(['echo', 'hi'], check=True, timeout=10)\n",
        encoding="utf-8",
    )
    checked, violations = mod.run_quality_ratchet(tmp_path)
    assert checked == 2
    rules = [(v.rule, v.path) for v in violations]
    assert ("subprocess_missing_timeout", "annolid/bad_subproc.py") in rules
    assert not any(v.path == "annolid/ok_subproc.py" for v in violations)


def test_annotation_storage_tools_dialog_sync_merge_and_non_modal_reuse(
    tmp_path: Path,
) -> None:
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.widgets.annotation_storage_tools_dialog import (
        AnnotationStorageToolsDialog,
    )

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    run_a.mkdir()
    run_b.mkdir()
    sa = AnnotationStore(run_a / "run_a_annotations.ndjson")
    sa.put_frame(0, _frame_payload("f0.png", [_poly_shape("mouse", 0, 0, 20, 20)]))
    sa.put_frame(1, _frame_payload("f1.png", [_poly_shape("mouse", 10, 10, 30, 30)]))
    AnnotationStore.flush_active_buffers(sa.store_path)

    sb = AnnotationStore(run_b / "run_b_annotations.ndjson")
    sb.put_frame(1, _frame_payload("f1.png", [_poly_shape("mouse", 50, 50, 80, 80)]))
    sb.put_frame(2, _frame_payload("f2.png", [_poly_shape("mouse", 60, 60, 90, 90)]))
    AnnotationStore.flush_active_buffers(sb.store_path)

    sync_out = tmp_path / "sync_json"
    merge_out = tmp_path / "merged_out_annotations.ndjson"

    dlg = AnnotationStorageToolsDialog(initial_path=run_a)
    try:
        dlg.sync_output_edit.setText(str(sync_out))
        dlg.start_materialize(dry_run=True)
        assert _spin_until(lambda: dlg.last_materialize_result is not None)
        assert dlg.last_materialize_result.dry_run is True
        assert not sync_out.exists()

        dlg.start_materialize(dry_run=False)
        assert _spin_until(
            lambda: dlg.last_materialize_result is not None
            and not dlg.last_materialize_result.dry_run
        )
        assert (sync_out / "run_a_000000000.json").is_file()
        assert dlg.open_output_btn.isEnabled()

        # Tab 2: Merge preview + apply union
        dlg.merge_a_edit.setText(str(run_a))
        dlg.merge_b_edit.setText(str(run_b))
        dlg.merge_out_edit.setText(str(merge_out))
        idx_union = dlg.merge_strategy_combo.findData("union")
        dlg.merge_strategy_combo.setCurrentIndex(idx_union)

        dlg.start_merge(dry_run=True)
        assert _spin_until(lambda: dlg.last_merge_result is not None)
        assert dlg.last_merge_result.frames_conflicted == 1
        assert dlg.conflicts_table.rowCount() == 1
        assert not merge_out.exists()

        dlg.start_merge(dry_run=False)
        assert _spin_until(
            lambda: dlg.last_merge_result is not None
            and not dlg.last_merge_result.dry_run
        )
        assert merge_out.is_file()
        assert len(AnnotationStore(merge_out).get_frame_fast(1)["shapes"]) == 2
    finally:
        dlg.close()

    class _MenuHost(ToolingDialogsMixin):
        def __init__(self) -> None:
            self.video_results_folder = str(run_a)

    host = _MenuHost()
    host._open_annotation_storage_tools_dialog(initial_tab=1)
    first = getattr(host, "_annotation_storage_tools_dialog", None)
    assert isinstance(first, AnnotationStorageToolsDialog)
    assert first.tabs.currentIndex() == 1
    assert not first.isModal()
    host._open_annotation_storage_tools_dialog(initial_tab=0)
    assert getattr(host, "_annotation_storage_tools_dialog", None) is first
    assert first.tabs.currentIndex() == 0
    first.close()
    host.ensure_background_task_manager().shutdown(wait_ms=1000)


def test_training_wizard_preflight_dataset_check(tmp_path: Path) -> None:
    from annolid.gui.widgets.training_wizard import TrainingWizard

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    ds_dir = tmp_path / "train_ready_ds"
    ds_dir.mkdir()
    (ds_dir / "f0.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    atomic_write_json(
        ds_dir / "train_ready_ds_000000000.json",
        _frame_payload(
            "f0.png",
            [_poly_shape("mouse", 10, 10, 40, 40), _poly_shape("rare", 50, 50, 70, 70)],
        ),
    )

    wizard = TrainingWizard(dataset_path=str(ds_dir))
    try:
        tid = wizard.summary_page.run_preflight_check(ds_dir)
        assert tid is not None
        assert _spin_until(
            lambda: wizard.summary_page.last_preflight_report is not None
        )
        report = wizard.summary_page.last_preflight_report
        assert report.summary["training_readiness"]["ready"] is True
        assert report.summary["training_readiness"]["unique_labels"] == 2
        assert "Pre-Flight [READY]" in wizard.summary_page.preflight_label.text()
    finally:
        wizard.close()


def test_slash_commands_materialize_and_merge_parsing_completion_and_router(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.gui_backend import router as gui_router
    from annolid.core.agent.gui_backend.command_registry import (
        build_root_slash_completion_entries,
        parse_direct_slash_command,
    )
    from annolid.services.chat_project_health import (
        run_chat_materialize_slash_tool,
        run_chat_merge_slash_tool,
    )

    searches = {row["search"] for row in build_root_slash_completion_entries()}
    assert "/materialize" in searches
    assert "/merge" in searches

    parsed_mat = parse_direct_slash_command(
        '/materialize "/tmp/my lab/src" --to-ndjson output="/tmp/my lab/out" --apply --overwrite'
    )
    assert parsed_mat == {
        "name": "materialize_slash",
        "args": {
            "source": "/tmp/my lab/src",
            "direction": "to-ndjson",
            "output": "/tmp/my lab/out",
            "overwrite": True,
            "dry_run": False,
        },
    }

    parsed_merge = parse_direct_slash_command(
        '/merge "/tmp/a dir" "/tmp/b dir" output="/tmp/m dir" strategy=union format=json --apply'
    )
    assert parsed_merge == {
        "name": "merge_slash",
        "args": {
            "run_a": "/tmp/a dir",
            "run_b": "/tmp/b dir",
            "output": "/tmp/m dir",
            "strategy": "union",
            "output_format": "json",
            "labels": "",
            "dry_run": False,
        },
    }

    ws = tmp_path / "ws"
    ro = tmp_path / "ro"
    ws.mkdir()
    ro.mkdir()
    run_a = ro / "a"
    run_b = ro / "b"
    run_a.mkdir()
    run_b.mkdir()
    sa = AnnotationStore(run_a / "a_annotations.ndjson")
    sa.put_frame(0, _frame_payload("f0.png", [_poly_shape("mouse", 0, 0, 20, 20)]))
    AnnotationStore.flush_active_buffers(sa.store_path)
    sb = AnnotationStore(run_b / "b_annotations.ndjson")
    sb.put_frame(1, _frame_payload("f1.png", [_poly_shape("mouse", 30, 30, 60, 60)]))
    AnnotationStore.flush_active_buffers(sb.store_path)

    # Dry-run materialize allowed; mutating materialize outside ws rejected; inside ws succeeds.
    ro_blocked = run_chat_materialize_slash_tool(
        source=str(run_a),
        direction="to-json",
        output=str(ro / "escape_json"),
        dry_run=False,
        allowed_dir=ws,
        allowed_read_roots=[ro],
    )
    assert ro_blocked["ok"] is False

    mat_out = ws / "mat_json"
    mat_reply = asyncio.run(
        gui_router.execute_direct_gui_command(
            parse_direct_slash_command(
                f'/materialize "{run_a}" --to-json output="{mat_out}" --apply'
            ),
            materialize_slash=lambda **kw: run_chat_materialize_slash_tool(
                **kw, allowed_dir=ws, allowed_read_roots=[ro]
            ),
        )
    )
    assert "[MATERIALIZED]" in str(mat_reply)
    assert (mat_out / "a_000000000.json").is_file()

    merge_out = ws / "merged_annotations.ndjson"
    merge_reply = asyncio.run(
        gui_router.execute_direct_gui_command(
            parse_direct_slash_command(
                f'/merge "{run_a}" "{run_b}" output="{merge_out}" strategy=union --apply'
            ),
            merge_slash=lambda **kw: run_chat_merge_slash_tool(
                **kw, allowed_dir=ws, allowed_read_roots=[ro]
            ),
        )
    )
    assert "[MERGED]" in str(merge_reply)
    assert merge_out.is_file()
    assert len(AnnotationStore(merge_out).iter_records()) == 2
