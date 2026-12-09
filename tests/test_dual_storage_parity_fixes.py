"""Regression tests for dual-storage (*_annotations.ndjson + .json) parity across GUI, datasets, and sim2real."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np
from qtpy import QtWidgets

from annolid.infrastructure import AnnotationStore, atomic_write_json


def _poly(label: str, x0: float, y0: float, x1: float, y1: float) -> dict:
    return {
        "label": label,
        "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "group_id": None,
        "shape_type": "polygon",
        "flags": {},
    }


def _frame(image_path: str, shapes: list[dict], *, flags: dict | None = None) -> dict:
    return {
        "version": "5.0.0",
        "flags": dict(flags or {}),
        "shapes": shapes,
        "imagePath": image_path,
        "imageData": None,
        "imageHeight": 120,
        "imageWidth": 120,
    }


def test_training_wizard_counts_dual_storage_labelme_items_without_double_counting(
    tmp_path: Path,
) -> None:
    from annolid.gui.widgets.training_wizard import SelectDatasetPage

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    ds_dir = tmp_path / "clip_results"
    ds_dir.mkdir()
    # Non-LabelMe manifest must be ignored.
    atomic_write_json(ds_dir / "project.annolid.json", {"project_name": "demo"})

    # Frame 0 exists on disk AND in NDJSON; frames 1 & 2 exist only in NDJSON.
    atomic_write_json(
        ds_dir / "clip_results_000000000.json",
        _frame("f0.png", [_poly("mouse", 10, 10, 40, 40)]),
    )
    store_path = ds_dir / "clip_results_annotations.ndjson"
    store = AnnotationStore(store_path)
    for fnum in (0, 1, 2):
        store.put_frame(fnum, _frame(f"f{fnum}.png", [_poly("mouse", 10, 10, 40, 40)]))
    AnnotationStore.flush_active_buffers(store_path)

    page = SelectDatasetPage()
    try:
        assert page._count_labelme_items(str(ds_dir), tmp_path) == 3
        assert page._count_labelme_items(str(store_path), tmp_path) == 3
    finally:
        page.close()


def test_polygon_features_create_dataset_reads_ndjson_with_disk_precedence(
    tmp_path: Path,
) -> None:
    from annolid.datasets.polygon_features import create_dataset

    vid_dir = tmp_path / "video_a"
    vid_dir.mkdir()

    # Frame 0 on disk overrides NDJSON frame 0 ("attack" beats "groom").
    atomic_write_json(
        vid_dir / "video_a_000000000.json",
        _frame(
            "f0.png",
            [_poly("intruder", 0, 0, 20, 20), _poly("resident", 40, 0, 60, 20)],
            flags={"attack": True},
        ),
    )
    store_path = vid_dir / "video_a_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(
        0,
        _frame(
            "f0.png",
            [_poly("intruder", 0, 0, 20, 20), _poly("resident", 40, 0, 60, 20)],
            flags={"groom": True},
        ),
    )
    store.put_frame(
        1,
        _frame(
            "f1.png",
            [_poly("intruder", 10, 0, 30, 20), _poly("resident", 40, 0, 60, 20)],
            flags={"sniff": True},
        ),
    )
    AnnotationStore.flush_active_buffers(store_path)

    df = create_dataset(tmp_path, num_points=8, normalize=False)
    assert len(df) == 2
    assert list(df["label"]) == ["attack", "sniff"]
    assert float(df.iloc[0]["inter_animal_distance"]) == 40.0
    assert float(df.iloc[1]["inter_animal_distance"]) == 30.0
    assert float(df.iloc[1]["relative_velocity"]) == 10.0


def test_sim2real_evaluator_and_exporter_read_ndjson_dual_storage(
    tmp_path: Path,
) -> None:
    from annolid.sim2real.evaluator import (
        _collect_labelme_records,
        evaluate_iteration_outputs,
    )
    from annolid.sim2real.exporters import load_real_labelme_records

    pred_dir = tmp_path / "pred_run"
    gt_dir = tmp_path / "gt_run"
    pred_dir.mkdir()
    gt_dir.mkdir()

    # Create real PNG image next to NDJSON store for exporter mixing.
    img_path = pred_dir / "frame_000000000.png"
    cv2.imwrite(str(img_path), np.zeros((120, 120, 3), dtype=np.uint8))

    # Store predictions and GT solely in *_annotations.ndjson (no standalone .json files).
    pred_store = AnnotationStore(pred_dir / "clip_annotations.ndjson")
    pred_store.put_frame(
        0, _frame("frame_000000000.png", [_poly("mouse", 10, 10, 50, 50)])
    )
    pred_store.put_frame(
        1, _frame("frame_000000001.png", [_poly("mouse", 12, 10, 52, 50)])
    )
    AnnotationStore.flush_active_buffers(pred_store.store_path)

    gt_store = AnnotationStore(gt_dir / "clip_annotations.ndjson")
    gt_store.put_frame(
        0, _frame("frame_000000000.png", [_poly("mouse", 10, 10, 50, 50)])
    )
    gt_store.put_frame(
        1, _frame("frame_000000001.png", [_poly("mouse", 12, 10, 52, 50)])
    )
    AnnotationStore.flush_active_buffers(gt_store.store_path)

    assert len(_collect_labelme_records(pred_dir)) == 2
    assert len(_collect_labelme_records(pred_store.store_path)) == 2

    summary = evaluate_iteration_outputs(
        example_videos=[],
        prediction_dirs=[pred_dir],
        ground_truth_labelme_dir=gt_dir,
    )
    assert summary.evaluated_frames == 2
    assert summary.frames_with_detections == 2
    assert summary.supervised_miou == 1.0
    assert summary.supervised_f1 == 1.0

    # Exporter mixes real-world NDJSON frame when matching image exists on disk.
    real_samples = load_real_labelme_records(pred_dir, species="mouse")
    assert len(real_samples) == 1
    assert real_samples[0]["image_path"] == str(img_path)
    assert len(real_samples[0]["instances"]) == 1


def test_dataset_convert_skill_resolves_ndjson_labelme_dir(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "core"
        / "agent"
        / "skills"
        / "dataset-convert"
        / "scripts"
        / "convert_dataset.py"
    )
    spec = importlib.util.spec_from_file_location("convert_dataset_skill_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    root = tmp_path / "ndjson_nested"
    imgs = root / "images"
    imgs.mkdir(parents=True)
    (imgs / "images_annotations.ndjson").write_text("", encoding="utf-8")
    assert mod._resolve_labelme_input_dir(root) == imgs

    top = tmp_path / "ndjson_top"
    top.mkdir()
    (top / "top_annotations.ndjson").write_text("", encoding="utf-8")
    assert mod._resolve_labelme_input_dir(top) == top


def test_augmentation_label_stats_works_without_imgaug_and_reads_ndjson(
    tmp_path: Path,
) -> None:
    from annolid.data.augmentation import LabelStats

    ds_dir = tmp_path / "aug_dual"
    ds_dir.mkdir()
    atomic_write_json(ds_dir / "project.annolid.json", {"project_name": "demo"})
    # Disk frame 0 overrides NDJSON frame 0; frame 1 lives only in NDJSON.
    atomic_write_json(
        ds_dir / "aug_dual_000000000.json",
        _frame("f0.png", [_poly("mouse_a", 0, 0, 10, 10)]),
    )
    store = AnnotationStore(ds_dir / "aug_dual_annotations.ndjson")
    store.put_frame(0, _frame("f0.png", [_poly("stale_ndjson", 0, 0, 10, 10)]))
    store.put_frame(
        1,
        _frame(
            "f1.png",
            [_poly("mouse_a", 0, 0, 10, 10), _poly("mouse_b", 20, 20, 40, 40)],
        ),
    )
    AnnotationStore.flush_active_buffers(store.store_path)

    counts = dict(LabelStats(ds_dir).count())
    assert counts == {"mouse_a": 2, "mouse_b": 1}


def test_batch_relabel_cli_backups_and_agent_tool(tmp_path: Path, capsys) -> None:
    import asyncio
    import json

    from annolid.core.agent.tools.project_health import AnnolidRelabelAnnotationsTool
    from annolid.engine.cli import main as cli_main

    proj = tmp_path / "relabel_proj"
    proj.mkdir()
    atomic_write_json(proj / "ignored.idx.json", {"index": []})
    json_f = proj / "relabel_proj_000000000.json"
    atomic_write_json(
        json_f,
        _frame(
            "f0.png",
            [_poly("mouse_old", 0, 0, 20, 20), _poly("mouse_old:nose", 5, 5, 10, 10)],
        ),
    )
    store_path = proj / "relabel_proj_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(1, _frame("f1.png", [_poly("mouse_old", 10, 10, 30, 30)]))
    AnnotationStore.flush_active_buffers(store_path)

    rc_dry = cli_main(
        [
            "annotations",
            "relabel",
            str(proj),
            "--from",
            "mouse_old",
            "--to",
            "mouse_1",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["shapes_renamed"] == 3
    assert dry_payload["backups_created"] == 0

    rc_apply = cli_main(
        [
            "annotations",
            "relabel",
            str(proj),
            "--from",
            "mouse_old",
            "--to",
            "mouse_1",
            "--json",
        ]
    )
    assert rc_apply == 0
    apply_payload = json.loads(capsys.readouterr().out)
    assert apply_payload["shapes_renamed"] == 3
    assert apply_payload["backups_created"] == 2
    assert list(proj.glob("relabel_proj_000000000.json.*.bak"))
    assert list(proj.glob("relabel_proj_annotations.ndjson.*.bak"))

    updated_json = json.loads(json_f.read_text(encoding="utf-8"))
    assert [s["label"] for s in updated_json["shapes"]] == ["mouse_1", "mouse_1:nose"]
    assert (
        AnnotationStore(store_path).get_frame_fast(1)["shapes"][0]["label"] == "mouse_1"
    )

    # Sandboxed agent tool enforces allowed_dir and defaults dry_run=True.
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = AnnolidRelabelAnnotationsTool(allowed_dir=ws, allowed_read_roots=[proj])
    dry_res = json.loads(
        asyncio.run(
            tool.execute(path=str(proj), old_label="mouse_1", new_label="mouse_2")
        )
    )
    assert dry_res["ok"] is True
    assert dry_res["result"]["dry_run"] is True
    assert dry_res["result"]["shapes_renamed"] == 3

    blocked = json.loads(
        asyncio.run(
            tool.execute(
                path=str(proj),
                old_label="mouse_1",
                new_label="mouse_2",
                dry_run=False,
            )
        )
    )
    assert blocked["ok"] is False


def test_batch_relabel_dialog_async_background_task_manager(
    tmp_path: Path, monkeypatch
) -> None:
    import time

    from annolid.gui.background_tasks import BackgroundTaskManager
    from annolid.gui.widgets.batch_relabel_dialog import BatchRelabelDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: None)
    )

    proj = tmp_path / "dlg_relabel"
    proj.mkdir()
    store_path = proj / "dlg_relabel_annotations.ndjson"
    store = AnnotationStore(store_path)
    store.put_frame(0, _frame("f0.png", [_poly("old_lbl", 0, 0, 20, 20)]))
    AnnotationStore.flush_active_buffers(store_path)

    manager = BackgroundTaskManager()
    dlg = BatchRelabelDialog(initial_root=proj, task_manager=manager)
    try:
        dlg.old_label_edit.setText("old_lbl")
        dlg.new_label_edit.setText("new_lbl")
        tid = dlg.start_relabel(dry_run=False)
        assert tid is not None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            app.processEvents()
            if dlg.last_result is not None and not dlg.last_result.dry_run:
                break
            time.sleep(0.01)
        assert dlg.last_result is not None
        assert dlg.last_result.shapes_renamed == 1
        assert dlg.last_result.backups_created == 1
        assert "new_lbl" in dlg.results_box.toPlainText()
        assert (
            AnnotationStore(store_path).get_frame_fast(0)["shapes"][0]["label"]
            == "new_lbl"
        )
    finally:
        dlg.close()
        manager.shutdown(wait_ms=1000)
