"""Regression tests for YOLO/COCO dataset readiness, split-leakage auditing, and RealtimeControlWidget."""

from __future__ import annotations

import json
from pathlib import Path
import time

import yaml

from annolid.services.dataset_audit import (
    audit_coco_dataset,
    audit_yolo_dataset,
    detect_training_dataset_format,
    infer_source_group,
)
from annolid.services.project_doctor import run_project_doctor


def _touch_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG\r\n\x1a\n")


def _write_labelme_json(path: Path, image_name: str, label: str = "mouse_1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _touch_image(path.parent / image_name)
    payload = {
        "version": "5.1.1",
        "flags": {},
        "shapes": [
            {
                "label": label,
                "points": [[10.0, 10.0], [40.0, 10.0], [40.0, 40.0]],
                "shape_type": "polygon",
                "flags": {},
            }
        ],
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": 100,
        "imageWidth": 100,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _create_clean_yolo_dataset(root: Path, *, pose: bool = False) -> Path:
    for split, prefix in (("train", "videoA"), ("val", "videoB")):
        for idx in range(1, 6):
            stem = f"{prefix}_frame_{idx:05d}"
            _touch_image(root / "images" / split / f"{stem}.png")
            lbl = root / "labels" / split / f"{stem}.txt"
            lbl.parent.mkdir(parents=True, exist_ok=True)
            if pose:
                # class cx cy w h + 2 keypoints (x y v)
                lbl.write_text(
                    "0 0.5 0.5 0.2 0.2 0.45 0.45 2 0.55 0.55 2\n",
                    encoding="utf-8",
                )
            else:
                lbl.write_text(
                    "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n",
                    encoding="utf-8",
                )
    cfg: dict[str, object] = {
        "path": str(root),
        "train": "images/train",
        "val": "images/val",
        "nc": 1 if pose else 2,
        "names": ["mouse"] if pose else ["mouse_1", "mouse_2"],
    }
    if pose:
        cfg["kpt_shape"] = [2, 3]
    yaml_path = root / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return yaml_path


def test_infer_source_group_strips_frame_numbers() -> None:
    assert infer_source_group("mouse083_task1_000123.png") == "mouse083_task1"
    assert infer_source_group("sessionA_frame_0042.jpg") == "sessionA"
    assert infer_source_group("images/train/cage2/frame_0001.png") == "cage2"
    assert infer_source_group("frame_0001.png") == "default"


def test_yolo_dataset_audit_clean_detection_and_pose(tmp_path: Path) -> None:
    det_yaml = _create_clean_yolo_dataset(tmp_path / "yolo_det", pose=False)
    fmt, found = detect_training_dataset_format(det_yaml)
    assert fmt == "yolo"
    assert found == det_yaml

    report = run_project_doctor(det_yaml, training_ready=True, min_class_examples=5)
    assert report.status == "healthy"
    tr = report.summary["training_readiness"]
    assert tr["format"] == "yolo"
    assert tr["ready"] is True
    assert tr["total_labeled_frames"] == 10
    assert tr["unique_labels"] == 2
    assert tr["source_groups"] == ["videoA", "videoB"]
    assert tr["split_duplicate_stems"] == []
    assert tr["split_leakage_groups"] == []
    assert "Training Readiness [READY] (YOLO):" in report.format_text()

    # Also verify directory auto-detection and pose kpt_shape validation.
    pose_dir = tmp_path / "yolo_pose"
    _create_clean_yolo_dataset(pose_dir, pose=True)
    pose_report = run_project_doctor(
        pose_dir, training_ready=True, min_class_examples=5
    )
    assert pose_report.status == "healthy"
    assert pose_report.summary["training_readiness"]["ready"] is True
    assert pose_report.summary["training_readiness"]["format"] == "yolo"


def test_yolo_dataset_audit_detects_bad_rows_and_split_leakage(tmp_path: Path) -> None:
    root = tmp_path / "yolo_bad"
    yaml_path = _create_clean_yolo_dataset(root, pose=False)

    # Inject cross-split source-group leakage (videoA in val) AND exact duplicate stem.
    _touch_image(root / "images" / "val" / "videoA_frame_00001.png")
    (root / "labels" / "val" / "videoA_frame_00001.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    # Inject invalid class_id, degenerate box, malformed row, and out-of-range coords.
    (root / "labels" / "train" / "videoA_frame_00002.txt").write_text(
        "\n".join(
            [
                "9 0.5 0.5 0.2 0.2",
                "0 0.5 0.5 0.0 0.2",
                "0 0.5 0.5 0.2",
                "0 1.5 0.5 0.2 0.2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary, issues = audit_yolo_dataset(yaml_path, min_class_examples=5)
    codes = {item["code"] for item in issues}
    assert summary["ready"] is False
    assert "training_split_duplicate_images" in codes
    assert "training_split_leakage" in codes
    assert "yolo_invalid_class_id" in codes
    assert "yolo_degenerate_box" in codes
    assert "yolo_malformed_row" in codes
    assert "yolo_coords_out_of_range" in codes
    assert "videoA" in summary["split_leakage_groups"]
    assert "videoa_frame_00001.png" in summary["split_duplicate_stems"]


def test_coco_dataset_audit_clean_and_defects(tmp_path: Path) -> None:
    coco_root = tmp_path / "coco_clean"
    for split, prefix in (("train", "vid1"), ("val", "vid2")):
        split_dir = coco_root / split
        images = []
        anns = []
        for idx in range(1, 6):
            fname = f"{prefix}_frame_{idx:05d}.png"
            _touch_image(split_dir / fname)
            images.append({"id": idx, "file_name": fname, "width": 100, "height": 100})
            anns.append(
                {
                    "id": idx,
                    "image_id": idx,
                    "category_id": 1,
                    "bbox": [10, 10, 20, 20],
                }
            )
        payload = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": 1, "name": "mouse"}],
        }
        (split_dir / "annotations.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )

    clean_report = run_project_doctor(
        coco_root, training_ready=True, min_class_examples=5
    )
    assert clean_report.status == "healthy"
    tr = clean_report.summary["training_readiness"]
    assert tr["format"] == "coco"
    assert tr["ready"] is True
    assert tr["total_labeled_frames"] == 10
    assert tr["source_groups"] == ["vid1", "vid2"]

    # Now inject broken reference, invalid bbox, missing image, and cross-split leakage.
    val_json = coco_root / "val" / "annotations.json"
    val_data = json.loads(val_json.read_text(encoding="utf-8"))
    val_data["images"].append(
        {"id": 99, "file_name": "vid1_frame_00001.png", "width": 100, "height": 100}
    )
    val_data["annotations"].extend(
        [
            {"id": 90, "image_id": 99, "category_id": 999, "bbox": [1, 1, 5, 5]},
            {"id": 91, "image_id": 1, "category_id": 1, "bbox": [1, 1, -5, 5]},
        ]
    )
    val_json.write_text(json.dumps(val_data, indent=2), encoding="utf-8")

    bad_summary, bad_issues = audit_coco_dataset(coco_root, min_class_examples=5)
    bad_codes = {item["code"] for item in bad_issues}
    assert bad_summary["ready"] is False
    assert "coco_broken_reference" in bad_codes
    assert "coco_invalid_bbox" in bad_codes
    assert "training_missing_images" in bad_codes
    assert "training_split_duplicate_images" in bad_codes
    assert "training_split_leakage" in bad_codes


def test_labelme_multisplit_leakage_detected_by_doctor(tmp_path: Path) -> None:
    root = tmp_path / "labelme_splits"
    for idx in range(1, 6):
        _write_labelme_json(
            root / "train" / f"mouseA_frame_{idx:05d}.json",
            f"mouseA_frame_{idx:05d}.png",
        )
    # Same source group mouseA placed in val/ split.
    _write_labelme_json(
        root / "val" / "mouseA_frame_00099.json",
        "mouseA_frame_00099.png",
    )

    report = run_project_doctor(root, training_ready=True, min_class_examples=5)
    codes = {issue.code for issue in report.issues}
    assert "training_split_leakage" in codes
    assert "mouseA" in report.summary["training_readiness"]["split_leakage_groups"]


def test_cli_doctor_training_ready_on_yolo_yaml(tmp_path: Path, capsys) -> None:
    from annolid.engine import cli

    yaml_path = _create_clean_yolo_dataset(tmp_path / "cli_yolo")
    rc = cli.main(["doctor", str(yaml_path), "--training-ready", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["training_readiness"]["format"] == "yolo"
    assert payload["summary"]["training_readiness"]["ready"] is True


def test_training_wizard_preflight_audits_yolo_yaml_and_realtime_widget_builds(
    tmp_path: Path,
) -> None:
    from qtpy import QtWidgets
    from annolid.gui.widgets.realtime_control_widget import RealtimeControlWidget
    from annolid.gui.widgets.training_wizard import TrainingSummaryPage

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _pump_until(predicate, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        app.processEvents()

    yaml_path = _create_clean_yolo_dataset(tmp_path / "wiz_yolo")
    page = TrainingSummaryPage()
    try:
        page.run_preflight_check(dataset_path_override=yaml_path)
        _pump_until(
            lambda: page.last_preflight_report is not None
            and page._preflight_task_id is None
        )
        assert page.last_preflight_report is not None
        assert (
            page.last_preflight_report.summary["training_readiness"]["format"] == "yolo"
        )
        assert "Pre-Flight [READY] (YOLO):" in page.preflight_label.text()
    finally:
        page.cleanup_preflight()
        page.close()
        app.processEvents()

    # Smoke-test decomposed RealtimeControlWidget._build_ui section builders.
    widget = RealtimeControlWidget()
    try:
        assert widget.tabs.count() == 2
        assert widget.model_combo.count() >= 1
        assert widget.start_button is not None
        assert widget.stop_button is not None
        assert len(widget._startup_locked_widgets) == 6
    finally:
        widget.close()
        app.processEvents()


def test_yolo_missing_label_counter_empty_val_pose_vis_and_mixed_folder(
    tmp_path: Path,
) -> None:
    import argparse
    from annolid.engine.models.dino_kpseg import DinoKPSEGPlugin
    from annolid.services import (
        audit_yolo_dataset as lazy_audit_yolo,
        create_annotation_snapshot as lazy_create_snapshot,
    )

    assert lazy_audit_yolo is audit_yolo_dataset
    assert callable(lazy_create_snapshot)

    # 1. Pose dataset with invalid keypoint visibility flag, missing label file, and empty val split.
    pose_root = tmp_path / "pose_edge"
    pose_yaml = _create_clean_yolo_dataset(pose_root, pose=True)
    # Remove one train label (partial missing) and clear all val labels (empty val split).
    (pose_root / "labels" / "train" / "videoA_frame_00005.txt").unlink()
    for lbl in (pose_root / "labels" / "val").glob("*.txt"):
        lbl.write_text("", encoding="utf-8")
    # Put invalid visibility value (5) in one train pose row.
    (pose_root / "labels" / "train" / "videoA_frame_00001.txt").write_text(
        "0 0.5 0.5 0.2 0.2 0.45 0.45 5 0.55 0.55 2\n",
        encoding="utf-8",
    )

    summary, issues = audit_yolo_dataset(pose_yaml, min_class_examples=1)
    codes = {item["code"] for item in issues}
    assert summary["missing_label_files"] == 1
    assert "yolo_invalid_kpt_visibility" in codes
    assert "training_empty_val_split" in codes

    # 2. Mixed directory containing LabelMe JSON alongside data.yaml emits info hint.
    mixed = tmp_path / "mixed_dir"
    _create_clean_yolo_dataset(mixed, pose=False)
    _write_labelme_json(mixed / "frame_00001.json", "frame_00001.png")
    mixed_report = run_project_doctor(mixed, training_ready=True, min_class_examples=1)
    assert mixed_report.summary["training_readiness"]["format"] == "labelme"
    assert any(
        issue.code == "mixed_dataset_formats_detected" and issue.severity == "info"
        for issue in mixed_report.issues
    )

    # 3. Verify decomposed DinoKPSEGPlugin.add_train_args registers all argument groups.
    parser = argparse.ArgumentParser()
    DinoKPSEGPlugin().add_train_args(parser)
    ns = parser.parse_args(
        [
            "--data",
            str(pose_yaml),
            "--epochs",
            "12",
            "--no-balanced-bce",
            "--no-cos-lr",
            "--no-ema",
            "--no-augment",
            "--tb-projector",
            "--seed",
            "42",
        ]
    )
    assert ns.epochs == 12
    assert ns.balanced_bce is False
    assert ns.cos_lr is False
    assert ns.use_ema is False
    assert ns.augment is False
    assert ns.tb_projector is True
    assert ns.seed == 42


def test_group_split_repairs_leaky_yolo_dataset_and_passes_doctor(
    tmp_path: Path,
) -> None:
    from annolid.services.dataset_split import (
        assign_groups_to_splits,
        format_split_result,
        split_dataset_by_group,
    )

    # Pure assignment invariants + error validation.
    mapping = assign_groups_to_splits(
        {"g1": 10, "g2": 10, "g3": 10, "g4": 10},
        val_ratio=0.25,
        test_ratio=0.25,
        seed=7,
    )
    assert set(mapping.values()) == {"train", "val", "test"}
    assert mapping == assign_groups_to_splits(
        {"g1": 10, "g2": 10, "g3": 10, "g4": 10},
        val_ratio=0.25,
        test_ratio=0.25,
        seed=7,
    )

    # Build a leaky 4-group YOLO dataset with cross-split group leakage + exact duplicate.
    leaky = tmp_path / "leaky_yolo"
    for split, groups in (
        ("train", ("vidA", "vidB", "vidC")),
        ("val", ("vidA", "vidD")),
    ):
        for g in groups:
            for idx in range(1, 5):
                stem = f"{g}_frame_{idx:05d}"
                _touch_image(leaky / "images" / split / f"{stem}.png")
                lbl = leaky / "labels" / split / f"{stem}.txt"
                lbl.parent.mkdir(parents=True, exist_ok=True)
                lbl.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    leaky_yaml = leaky / "data.yaml"
    leaky_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(leaky),
                "train": "images/train",
                "val": "images/val",
                "nc": 1,
                "names": ["mouse"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    before = run_project_doctor(leaky_yaml, training_ready=True, min_class_examples=1)
    before_codes = {i.code for i in before.issues}
    assert "training_split_leakage" in before_codes
    assert "training_split_duplicate_images" in before_codes

    clean_out = tmp_path / "clean_yolo"
    dry = split_dataset_by_group(
        leaky_yaml, clean_out, val_ratio=0.25, seed=42, dry_run=True
    )
    assert dry.dry_run is True
    assert dry.verified_zero_leakage is True
    assert dry.duplicates_removed == 4
    assert dry.total_images == 16
    assert dry.total_groups == 4
    assert not clean_out.exists()
    assert "DRY-RUN" in format_split_result(dry)

    applied = split_dataset_by_group(
        leaky_yaml, clean_out, val_ratio=0.25, seed=42, dry_run=False
    )
    assert applied.verified_zero_leakage is True
    assert applied.data_yaml_path is not None and Path(applied.data_yaml_path).is_file()
    assert applied.manifest_path is not None and Path(applied.manifest_path).is_file()
    assert "SPLIT" in format_split_result(applied)

    after = run_project_doctor(
        Path(applied.data_yaml_path), training_ready=True, min_class_examples=1
    )
    assert after.status == "healthy"
    tr = after.summary["training_readiness"]
    assert tr["ready"] is True
    assert tr["split_duplicate_stems"] == []
    assert tr["split_leakage_groups"] == []
    assert tr["total_labeled_frames"] == 16


def test_group_split_labelme_handles_identical_basenames_across_groups(
    tmp_path: Path,
) -> None:
    from annolid.services.dataset_split import split_dataset_by_group

    src = tmp_path / "labelme_src"
    for grp in ("cage1", "cage2", "cage3"):
        for idx in range(1, 4):
            _write_labelme_json(
                src / grp / f"frame_{idx:05d}.json",
                f"frame_{idx:05d}.png",
                label="mouse_1",
            )

    out = tmp_path / "labelme_split"
    res = split_dataset_by_group(src, out, val_ratio=0.33, seed=11, dry_run=False)
    assert res.dataset_format == "labelme"
    assert res.verified_zero_leakage is True
    assert res.total_images == 9
    assert res.total_groups == 3

    report = run_project_doctor(out, training_ready=True, min_class_examples=1)
    assert report.status == "healthy"
    assert report.summary["training_readiness"]["split_duplicate_stems"] == []
    assert report.summary["training_readiness"]["split_leakage_groups"] == []


def test_cli_and_agent_tool_split_dataset_by_group(tmp_path: Path, capsys) -> None:
    import asyncio
    from annolid.core.agent.tools import AnnolidSplitDatasetTool
    from annolid.engine import cli

    ws = tmp_path / "ws"
    ws.mkdir()
    yolo_yaml = _create_clean_yolo_dataset(ws / "src_yolo")
    cli_out = ws / "cli_split"

    rc_dry = cli.main(
        [
            "annotations",
            "split",
            str(yolo_yaml),
            "--output",
            str(cli_out),
            "--val-ratio",
            "0.5",
            "--dry-run",
            "--json",
        ]
    )
    assert rc_dry == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["verified_zero_leakage"] is True
    assert not cli_out.exists()

    # Sandboxed agent tool defaults to dry_run=True and blocks escaping allowed_dir.
    tool = AnnolidSplitDatasetTool(allowed_dir=ws)
    blocked = json.loads(
        asyncio.run(
            tool.execute(source=str(yolo_yaml), output_dir=str(tmp_path / "escape"))
        )
    )
    assert blocked["ok"] is False

    preview = json.loads(
        asyncio.run(
            tool.execute(
                source=str(yolo_yaml), output_dir=str(ws / "tool_out"), val_ratio=0.5
            )
        )
    )
    assert preview["ok"] is True
    assert preview["result"]["dry_run"] is True
    assert not (ws / "tool_out").exists()

    applied = json.loads(
        asyncio.run(
            tool.execute(
                source=str(yolo_yaml),
                output_dir=str(ws / "tool_out"),
                val_ratio=0.5,
                dry_run=False,
            )
        )
    )
    assert applied["ok"] is True
    assert (ws / "tool_out" / "data.yaml").is_file()


def test_quality_ratchet_enforces_mutable_defaults_and_eval_exec(
    tmp_path: Path,
) -> None:
    import importlib.util
    import sys

    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "check_quality_ratchet.py"
    )
    spec = importlib.util.spec_from_file_location("_test_ratchet_v2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    fake_repo = tmp_path / "repo"
    pkg = fake_repo / "annolid" / "sample"
    pkg.mkdir(parents=True)
    (pkg / "cases.py").write_text(
        "\n".join(
            [
                "def bad_list(a=[]):",
                "    return a",
                "def bad_dict(*, cfg={}):",
                "    return cfg",
                "def bad_calls(model, s):",
                "    import tempfile",
                "    eval(s)",
                "    exec(s)",
                "    tempfile.mktemp()",
                "    model.eval()",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _, violations = mod.run_quality_ratchet(fake_repo)
    assert [(v.line, v.rule) for v in violations] == [
        (1, "mutable_default_arg"),
        (3, "mutable_default_arg"),
        (7, "unsafe_eval_exec"),
        (8, "unsafe_eval_exec"),
        (9, "unsafe_mktemp"),
    ]


def test_group_split_coco_repairs_leakage_preserves_keypoints_and_gui_tab(
    tmp_path: Path,
) -> None:
    from qtpy import QtWidgets
    from annolid.gui.widgets.annotation_storage_tools_dialog import (
        AnnotationStorageToolsDialog,
    )
    from annolid.services.dataset_split import split_dataset_by_group

    # Build a leaky multi-split COCO dataset (vidA in both train and val + exact duplicate + pose metadata).
    coco_src = tmp_path / "leaky_coco"
    for split, groups, cat_id in (
        ("train", ("vidA", "vidB", "vidC"), 1),
        ("val", ("vidA", "vidD"), 10),
    ):
        sdir = coco_src / split
        imgs = []
        anns = []
        img_id = 1
        ann_id = 1
        for g in groups:
            for idx in range(1, 4):
                fname = f"{g}_frame_{idx:05d}.png"
                _touch_image(sdir / fname)
                imgs.append(
                    {"id": img_id, "file_name": fname, "width": 100, "height": 100}
                )
                anns.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [10, 10, 20, 20],
                        "area": 400,
                        "iscrowd": 0,
                        "keypoints": [15, 15, 2, 25, 25, 2],
                        "num_keypoints": 2,
                    }
                )
                img_id += 1
                ann_id += 1
        (sdir / "annotations.json").write_text(
            json.dumps(
                {
                    "info": {"description": "test-coco"},
                    "licenses": [],
                    "images": imgs,
                    "annotations": anns,
                    "categories": [
                        {
                            "id": cat_id,
                            "name": "mouse",
                            "supercategory": "animal",
                            "keypoints": ["nose", "tail"],
                            "skeleton": [[1, 2]],
                        }
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    clean_coco = tmp_path / "clean_coco"
    res = split_dataset_by_group(
        coco_src, clean_coco, val_ratio=0.25, seed=42, dry_run=False
    )
    assert res.dataset_format == "coco"
    assert res.verified_zero_leakage is True
    assert res.duplicates_removed == 3
    assert res.total_images == 12
    assert res.total_groups == 4
    assert (clean_coco / "train" / "annotations.json").is_file()
    assert (clean_coco / "val" / "annotations.json").is_file()

    # Verify category remapping, keypoint preservation, and passing Doctor audit.
    train_coco = json.loads(
        (clean_coco / "train" / "annotations.json").read_text(encoding="utf-8")
    )
    assert train_coco["categories"][0]["keypoints"] == ["nose", "tail"]
    assert train_coco["annotations"][0]["keypoints"] == [15, 15, 2, 25, 25, 2]
    assert train_coco["annotations"][0]["category_id"] == 1

    doctor_after = run_project_doctor(
        clean_coco, training_ready=True, min_class_examples=1
    )
    assert doctor_after.status == "healthy"
    assert doctor_after.summary["training_readiness"]["format"] == "coco"
    assert doctor_after.summary["training_readiness"]["ready"] is True
    assert doctor_after.summary["training_readiness"]["split_duplicate_stems"] == []
    assert doctor_after.summary["training_readiness"]["split_leakage_groups"] == []

    # Verify GUI Leakage-Free Split tab (tab 3) executes preview & apply asynchronously.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _pump_until(predicate, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        app.processEvents()

    gui_out = tmp_path / "gui_split_out"
    dlg = AnnotationStorageToolsDialog(initial_path=coco_src, initial_tab=3)
    try:
        assert dlg.tabs.count() == 4
        assert dlg.tabs.currentIndex() == 3
        dlg.split_output_edit.setText(str(gui_out))
        dlg.split_val_ratio_spin.setValue(0.25)

        dlg.start_group_split(dry_run=True)
        _pump_until(
            lambda: dlg.last_split_result is not None and dlg._active_task_id is None
        )
        assert dlg.last_split_result is not None
        assert dlg.last_split_result.dry_run is True
        assert dlg.last_split_result.verified_zero_leakage is True
        assert not gui_out.exists()

        dlg.start_group_split(dry_run=False)
        _pump_until(
            lambda: dlg.last_split_result is not None
            and not dlg.last_split_result.dry_run
            and dlg._active_task_id is None
        )
        assert dlg.last_split_result is not None
        assert (gui_out / "split_manifest.json").is_file()
        assert dlg.open_output_btn.isEnabled() is True
    finally:
        dlg.close()
        app.processEvents()


def test_doctor_and_wizard_leakage_handoff_buttons_and_split_slash(
    tmp_path: Path,
) -> None:
    import asyncio
    from qtpy import QtWidgets
    from annolid.core.agent.gui_backend import router as gui_router
    from annolid.core.agent.gui_backend.command_registry import (
        build_root_slash_completion_entries,
        parse_direct_slash_command,
    )
    from annolid.gui.widgets.project_doctor_dialog import ProjectDoctorDialog
    from annolid.gui.widgets.training_wizard import TrainingSummaryPage
    from annolid.services.chat_project_health import run_chat_split_slash_tool

    # 1. Verify /split slash completion, parsing, routing, and sandboxing.
    entries = {row["search"] for row in build_root_slash_completion_entries()}
    assert "/split" in entries

    ws = tmp_path / "ws"
    ws.mkdir()
    yolo_yaml = _create_clean_yolo_dataset(ws / "src_yolo")
    # Inject leakage into src_yolo so Doctor & Wizard enable Fix Split Leakage.
    _touch_image(ws / "src_yolo" / "images" / "val" / "videoA_frame_00001.png")
    (ws / "src_yolo" / "labels" / "val" / "videoA_frame_00001.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    split_out = ws / "slash_split"

    parsed_dry = parse_direct_slash_command(
        f"/split {yolo_yaml} output={split_out} val_ratio=0.5 seed=7"
    )
    assert parsed_dry == {
        "name": "split_slash",
        "args": {
            "source": str(yolo_yaml),
            "output": str(split_out),
            "val_ratio": 0.5,
            "test_ratio": 0.0,
            "seed": 7,
            "link_mode": "copy",
            "dry_run": True,
        },
    }

    def split_handler(**kw):
        return run_chat_split_slash_tool(**kw, default_source=yolo_yaml, allowed_dir=ws)

    msg_dry = asyncio.run(
        gui_router.execute_direct_gui_command(parsed_dry, split_slash=split_handler)
    )
    assert "DRY-RUN" in str(msg_dry)
    assert not split_out.exists()

    parsed_apply = parse_direct_slash_command(
        f"/split {yolo_yaml} output={split_out} val_ratio=0.5 --apply"
    )
    msg_apply = asyncio.run(
        gui_router.execute_direct_gui_command(parsed_apply, split_slash=split_handler)
    )
    assert "SPLIT" in str(msg_apply)
    assert (split_out / "data.yaml").is_file()

    blocked = run_chat_split_slash_tool(
        source=str(yolo_yaml),
        output=str(tmp_path / "escape_split"),
        dry_run=False,
        allowed_dir=ws,
    )
    assert blocked["ok"] is False

    # 2. Verify ProjectDoctorDialog & TrainingSummaryPage Leakage handoff buttons.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _pump_until(predicate, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        app.processEvents()

    doctor_dlg = ProjectDoctorDialog(initial_path=yolo_yaml)
    storage_dlg = None
    snap_dlg = None
    try:
        assert doctor_dlg.fix_leakage_btn.isEnabled() is False
        doctor_dlg.training_ready_checkbox.setChecked(True)
        doctor_dlg.start_doctor(fix=False, compact=False)
        _pump_until(
            lambda: doctor_dlg.last_report is not None
            and doctor_dlg._active_task_id is None
        )
        assert doctor_dlg.fix_leakage_btn.isEnabled() is True
        storage_dlg = doctor_dlg.open_storage_tools_tab(3)
        assert storage_dlg.tabs.currentIndex() == 3
        assert storage_dlg.split_source_edit.text() == str(yolo_yaml)
        snap_dlg = doctor_dlg.open_storage_tools_tab(2)
        assert snap_dlg.tabs.currentIndex() == 2
        assert snap_dlg.snap_source_edit.text() == str(yolo_yaml.parent)
    finally:
        if snap_dlg is not None:
            snap_dlg.close()
        if storage_dlg is not None:
            storage_dlg.close()
        doctor_dlg.close()
        app.processEvents()

    page = TrainingSummaryPage()
    wiz_split_dlg = None
    try:
        page.run_preflight_check(dataset_path_override=yolo_yaml)
        _pump_until(
            lambda: page.last_preflight_report is not None
            and page._preflight_task_id is None
        )
        assert page.fix_split_leakage_btn.isEnabled() is True
        wiz_split_dlg = page.open_leakage_split_dialog()
        assert wiz_split_dlg.tabs.currentIndex() == 3
        assert wiz_split_dlg.split_source_edit.text() == str(yolo_yaml)
    finally:
        if wiz_split_dlg is not None:
            wiz_split_dlg.close()
        page.cleanup_preflight()
        page.close()
        app.processEvents()


def test_infer_source_group_flat_root_short_frames_and_custom_regex(
    tmp_path: Path,
) -> None:
    import pytest

    flat_root = tmp_path / "open_field_study"
    img_a = flat_root / "videoA_frame_00001.png"
    img_b = flat_root / "videoB_frame_12.png"
    _touch_image(img_a)
    _touch_image(img_b)

    # Flat non-generic split_root must NOT collapse all files into the root folder name.
    assert infer_source_group(img_a, split_root=flat_root) == "videoA"
    assert infer_source_group(img_b, split_root=flat_root) == "videoB"
    # Short frame indices with explicit frame keywords and nested relative paths.
    assert infer_source_group("vid1_f5.jpg") == "vid1"
    assert infer_source_group("sessionA/images/frame_0001.png") == "sessionA"
    # Explicit custom group_regex (capture group 1) overrides heuristics.
    assert (
        infer_source_group("mouse12_trial3_0042.png", group_regex=r"^(mouse\d+)_")
        == "mouse12"
    )
    with pytest.raises(ValueError, match="Invalid group_regex"):
        infer_source_group("mouse1_0001.png", group_regex="[unclosed")


def test_sandbox_blocks_referenced_yaml_txt_and_labelme_escapes(
    tmp_path: Path,
) -> None:
    import asyncio
    from annolid.core.agent.tools import (
        AnnolidProjectDoctorTool,
        AnnolidSplitDatasetTool,
    )
    from annolid.services.chat_project_health import (
        run_chat_doctor_slash_tool,
        run_chat_split_slash_tool,
    )

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    _touch_image(outside / "vidA_frame_00001.png")
    (outside / "vidA_frame_00001.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )

    # 1. Malicious data.yaml inside ws referencing outside directory.
    bad_yaml = ws / "escape_yolo" / "data.yaml"
    bad_yaml.parent.mkdir(parents=True)
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(outside),
                "train": str(outside),
                "val": str(outside),
                "nc": 1,
                "names": ["mouse"],
            }
        ),
        encoding="utf-8",
    )

    doc_tool = AnnolidProjectDoctorTool(allowed_dir=ws)
    split_tool = AnnolidSplitDatasetTool(allowed_dir=ws)
    doc_res = json.loads(
        asyncio.run(doc_tool.execute(path=str(bad_yaml), training_ready=True))
    )
    assert doc_res["ok"] is False
    assert "outside allowed read roots" in doc_res["error"]

    split_res = json.loads(
        asyncio.run(
            split_tool.execute(
                source=str(bad_yaml),
                output_dir=str(ws / "out_escape"),
                dry_run=True,
            )
        )
    )
    assert split_res["ok"] is False
    assert "outside allowed read roots" in split_res["error"]

    # 2. Malicious .txt split manifest inside ws referencing outside image.
    txt_dir = ws / "txt_escape"
    txt_dir.mkdir()
    train_txt = txt_dir / "train.txt"
    train_txt.write_text(str(outside / "vidA_frame_00001.png") + "\n", encoding="utf-8")
    txt_yaml = txt_dir / "data.yaml"
    txt_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(txt_dir),
                "train": "train.txt",
                "val": "train.txt",
                "nc": 1,
                "names": ["mouse"],
            }
        ),
        encoding="utf-8",
    )
    slash_doc = run_chat_doctor_slash_tool(
        path=str(txt_yaml), training_ready=True, allowed_dir=ws
    )
    assert slash_doc["ok"] is False
    assert "outside allowed read roots" in slash_doc["error"]

    slash_split = run_chat_split_slash_tool(
        source=str(txt_yaml),
        output=str(ws / "txt_out"),
        dry_run=True,
        allowed_dir=ws,
    )
    assert slash_split["ok"] is False
    assert "outside allowed read roots" in slash_split["error"]

    # 3. LabelMe JSON inside ws referencing outside absolute imagePath.
    lm_dir = ws / "lm_escape"
    lm_dir.mkdir()
    (lm_dir / "vidA_frame_00001.json").write_text(
        json.dumps(
            {
                "version": "5.1.1",
                "flags": {},
                "shapes": [
                    {
                        "label": "mouse",
                        "points": [[1.0, 1.0], [10.0, 1.0], [10.0, 10.0]],
                        "shape_type": "polygon",
                    }
                ],
                "imagePath": str(outside / "vidA_frame_00001.png"),
                "imageData": None,
                "imageHeight": 100,
                "imageWidth": 100,
            }
        ),
        encoding="utf-8",
    )
    lm_split = json.loads(
        asyncio.run(
            split_tool.execute(
                source=str(lm_dir),
                output_dir=str(ws / "lm_out"),
                dry_run=True,
            )
        )
    )
    assert lm_split["ok"] is False
    assert "outside allowed read roots" in lm_split["error"]

    # Doctor does not probe outside-root imagePath existence (reports non_portable_image_path).
    lm_doc = run_project_doctor(lm_dir, allowed_read_roots=[ws])
    assert any(i.code == "non_portable_image_path" for i in lm_doc.issues)


def test_split_overlap_guard_ndjson_parity_imagepath_cancel_and_group_regex(
    tmp_path: Path, capsys
) -> None:
    import pytest
    from annolid.engine import cli
    from annolid.infrastructure import AnnotationStore
    from annolid.services.dataset_split import (
        format_split_result,
        split_dataset_by_group,
    )

    # 1. Overlap/nesting guard rejects in-place, nested, and parent destinations.
    yolo_dir = tmp_path / "yolo_guard"
    yolo_yaml = _create_clean_yolo_dataset(yolo_dir)
    for bad_dest in (yolo_dir, yolo_dir / "nested_out", tmp_path):
        with pytest.raises(ValueError, match="output_dir"):
            split_dataset_by_group(yolo_dir, bad_dest, dry_run=True)
        with pytest.raises(ValueError, match="output_dir"):
            split_dataset_by_group(yolo_yaml, bad_dest, dry_run=True)

    # 2. Cooperative cancellation marks result.cancelled and omits manifests.
    cancel_out = tmp_path / "cancel_out"
    cancelled = split_dataset_by_group(
        yolo_yaml,
        cancel_out,
        val_ratio=0.5,
        dry_run=False,
        cancel_check=lambda: True,
    )
    assert cancelled.cancelled is True
    assert cancelled.data_yaml_path is None
    assert cancelled.manifest_path is None
    assert "[CANCELLED]" in format_split_result(cancelled)

    # 3. Flat LabelMe directory + non-sibling imagePath rewrite + nested split leakage detection.
    flat_lm = tmp_path / "open_field_study"
    raw_imgs = tmp_path / "shared_raw_imgs"
    for prefix in ("vidA", "vidB"):
        for idx in range(1, 4):
            img_name = f"{prefix}_frame_{idx:05d}.png"
            _touch_image(raw_imgs / img_name)
            jpath = flat_lm / f"{prefix}_frame_{idx:05d}.json"
            jpath.parent.mkdir(parents=True, exist_ok=True)
            jpath.write_text(
                json.dumps(
                    {
                        "version": "5.1.1",
                        "flags": {},
                        "shapes": [
                            {
                                "label": "mouse",
                                "points": [[1.0, 1.0], [20.0, 1.0], [20.0, 20.0]],
                                "shape_type": "polygon",
                            }
                        ],
                        "imagePath": f"../shared_raw_imgs/{img_name}",
                        "imageData": None,
                        "imageHeight": 100,
                        "imageWidth": 100,
                    }
                ),
                encoding="utf-8",
            )
    flat_out = tmp_path / "flat_lm_split"
    flat_res = split_dataset_by_group(flat_lm, flat_out, val_ratio=0.5, dry_run=False)
    assert flat_res.total_groups == 2
    assert flat_res.total_images == 6
    assert flat_res.verified_zero_leakage is True
    for split_json in flat_out.rglob("*.json"):
        if split_json.name == "split_manifest.json":
            continue
        written = json.loads(split_json.read_text(encoding="utf-8"))
        assert "/" not in written["imagePath"]
        assert (split_json.parent / written["imagePath"]).is_file()

    # 4. Dual-storage NDJSON parity: NDJSON-only project splits cleanly into train/val JSONs.
    ndjson_root = tmp_path / "ndjson_project"
    for vid in ("mouse1", "mouse2"):
        vdir = ndjson_root / f"{vid}_results"
        vdir.mkdir(parents=True)
        store = AnnotationStore(vdir / f"{vid}_annotations.ndjson")
        for fnum in (1, 2, 3):
            img_name = f"{vid}_frame_{fnum:06d}.png"
            _touch_image(vdir / img_name)
            store.put_frame(
                fnum,
                {
                    "version": "5.1.1",
                    "flags": {},
                    "shapes": [
                        {
                            "label": "mouse",
                            "points": [[2.0, 2.0], [18.0, 2.0], [18.0, 18.0]],
                            "shape_type": "polygon",
                        }
                    ],
                    "imagePath": img_name,
                    "imageData": None,
                    "imageHeight": 100,
                    "imageWidth": 100,
                },
            )
    ndjson_out = tmp_path / "ndjson_split"
    ndjson_res = split_dataset_by_group(
        ndjson_root, ndjson_out, val_ratio=0.5, dry_run=False
    )
    assert ndjson_res.dataset_format == "labelme"
    assert ndjson_res.total_groups == 2
    assert ndjson_res.total_images == 6
    assert ndjson_res.verified_zero_leakage is True
    ndjson_doctor = run_project_doctor(
        ndjson_out, training_ready=True, min_class_examples=1
    )
    assert ndjson_doctor.status == "healthy"

    # 5. CLI --group-regex + LabelMe nested split subfolder leakage check.
    regex_out = tmp_path / "cli_regex_out"
    rc = cli.main(
        [
            "annotations",
            "split",
            str(yolo_yaml),
            "--output",
            str(regex_out),
            "--val-ratio",
            "0.5",
            "--group-regex",
            r"^(video[AB])_",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["group_regex"] == r"^(video[AB])_"
    assert cli_payload["total_groups"] == 2

    nested_leaky = tmp_path / "nested_lm_leaky"
    _write_labelme_json(
        nested_leaky / "train" / "mouseA" / "frame_00001.json", "frame_00001.png"
    )
    _write_labelme_json(
        nested_leaky / "val" / "mouseA" / "frame_00002.json", "frame_00002.png"
    )
    nested_doc = run_project_doctor(
        nested_leaky, training_ready=True, min_class_examples=1
    )
    assert "mouseA" in nested_doc.summary["training_readiness"]["split_leakage_groups"]


def test_gui_closed_loop_clean_split_reaudit_and_wizard_switch(tmp_path: Path) -> None:
    from qtpy import QtWidgets
    from annolid.gui.widgets.project_doctor_dialog import ProjectDoctorDialog
    from annolid.gui.widgets.training_wizard import TrainingWizard

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def _pump_until(predicate, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        app.processEvents()

    yolo_dir = tmp_path / "leaky_loop"
    yolo_yaml = _create_clean_yolo_dataset(yolo_dir)
    _touch_image(yolo_dir / "images" / "val" / "videoA_frame_00001.png")
    (yolo_dir / "labels" / "val" / "videoA_frame_00001.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )

    # 1. ProjectDoctorDialog closed loop: detect leakage -> split -> Re-Audit Clean Split -> healthy.
    doctor_dlg = ProjectDoctorDialog(initial_path=yolo_yaml)
    split_dlg = None
    try:
        doctor_dlg.training_ready_checkbox.setChecked(True)
        doctor_dlg.start_doctor(fix=False, compact=False)
        _pump_until(
            lambda: doctor_dlg.last_report is not None
            and doctor_dlg._active_task_id is None
        )
        assert doctor_dlg.fix_leakage_btn.isEnabled() is True

        split_dlg = doctor_dlg.open_storage_tools_tab(3)
        clean_out = tmp_path / "doctor_clean_split"
        split_dlg.split_output_edit.setText(str(clean_out))
        split_dlg.split_val_ratio_spin.setValue(0.5)
        split_dlg.start_group_split(dry_run=False)
        _pump_until(
            lambda: split_dlg.last_split_result is not None
            and not split_dlg.last_split_result.dry_run
            and split_dlg._active_task_id is None
        )
        assert doctor_dlg.reaudit_split_btn.isEnabled() is True

        doctor_dlg.reaudit_last_clean_split()
        _pump_until(
            lambda: doctor_dlg.last_report is not None
            and doctor_dlg.last_report.target_path == str(clean_out / "data.yaml")
            and doctor_dlg._active_task_id is None
        )
        assert doctor_dlg.last_report is not None
        assert doctor_dlg.last_report.status == "healthy"
        assert doctor_dlg.fix_leakage_btn.isEnabled() is False
    finally:
        if split_dlg is not None:
            split_dlg.close()
        doctor_dlg.close()
        app.processEvents()

    # 2. TrainingWizard closed loop: detect leakage -> split -> Use Clean Split & Re-Check -> READY.
    wiz = TrainingWizard(dataset_path=str(yolo_yaml))
    wiz_split = None
    try:
        page = wiz.summary_page
        page.run_preflight_check()
        _pump_until(
            lambda: page.last_preflight_report is not None
            and page._preflight_task_id is None
        )
        assert page.fix_split_leakage_btn.isEnabled() is True

        wiz_split = page.open_leakage_split_dialog()
        wiz_clean_out = tmp_path / "wiz_clean_split"
        wiz_split.split_output_edit.setText(str(wiz_clean_out))
        wiz_split.split_val_ratio_spin.setValue(0.5)
        wiz_split.start_group_split(dry_run=False)
        _pump_until(
            lambda: wiz_split.last_split_result is not None
            and not wiz_split.last_split_result.dry_run
            and wiz_split._active_task_id is None
        )
        assert page.use_clean_split_btn.isEnabled() is True

        page.apply_clean_split_and_recheck()
        _pump_until(
            lambda: page.last_preflight_report is not None
            and page.last_preflight_report.target_path
            == str(wiz_clean_out / "data.yaml")
            and page._preflight_task_id is None
        )
        assert wiz.select_dataset_page.get_dataset_path() == str(
            wiz_clean_out / "data.yaml"
        )
        assert "Pre-Flight [READY] (YOLO):" in page.preflight_label.text()
        assert page.fix_split_leakage_btn.isEnabled() is False

        # Stale-state reset when dataset changes back on Page 1.
        wiz.select_dataset_page.yolo_picker.setPath(str(yolo_yaml))
        page.initializePage()
        assert page.preflight_label.text() == ""
        assert page.last_preflight_report is None
    finally:
        if wiz_split is not None:
            wiz_split.close()
        wiz.close()
        app.processEvents()
