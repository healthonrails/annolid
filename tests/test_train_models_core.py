"""Tests for training dataset inspection, command builders, Mask R-CNN/FastPose/behavior helpers, and training managers."""

from __future__ import annotations

import json

import os

from pathlib import Path

import sys

from typing import Any, Dict, List

from PIL import Image

import pytest

from qtpy import QtWidgets

from annolid.gui.dino_kpseg_training_manager import DinoKPSEGTrainingManager


from annolid.gui.training_launch import (
    build_keypoint_rcnn_train_command,
    build_maskrcnn_train_command,
    detect_project_training_dataset,
    inspect_dino_dataset,
    inspect_rcnn_dataset,
    normalize_training_backend,
    resolve_coco_training_dataset_dir,
)


from annolid.gui.yolo_training_manager import YOLOTrainingManager

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_QAPP = None


def _ensure_qapp() -> QtWidgets.QApplication:
    global _QAPP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _QAPP = app
    return _QAPP


def _make_torchvision_coco_dataset(
    root: Path,
    *,
    with_keypoints: bool = False,
    with_valid: bool = True,
) -> Path:
    train_dir = root / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24)).save(train_dir / "img1.png")

    cat: Dict[str, Any] = {"id": 1, "name": "mouse"}
    ann: Dict[str, Any] = {
        "id": 1,
        "image_id": 1,
        "category_id": 1,
        "bbox": [4, 4, 12, 12],
        "area": 144,
        "iscrowd": 0,
        "segmentation": [[4, 4, 16, 4, 16, 16, 4, 16]],
    }
    if with_keypoints:
        cat["keypoints"] = ["nose", "left_ear", "right_ear"]
        cat["skeleton"] = [[1, 2], [1, 3]]
        ann["keypoints"] = [8, 8, 2, 6, 10, 2, 10, 10, 2]
        ann["num_keypoints"] = 3

    payload = {
        "images": [{"id": 1, "file_name": "img1.png", "width": 32, "height": 24}],
        "annotations": [ann],
        "categories": [cat],
    }
    (train_dir / "annotations.json").write_text(json.dumps(payload), encoding="utf-8")

    if with_valid:
        val_dir = root / "valid"
        val_dir.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 24)).save(val_dir / "img1.png")
        (val_dir / "annotations.json").write_text(json.dumps(payload), encoding="utf-8")

    return root


def _make_yolo_pose_yaml(root: Path) -> Path:
    (root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24)).save(root / "images" / "train" / "t1.png")
    Image.new("RGB", (32, 24)).save(root / "images" / "val" / "v1.png")
    yaml_path = root / "data.yaml"
    yaml_path.write_text(
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: mouse\n"
        "kpt_shape: [3, 3]\n"
        "kpt_labels:\n"
        "  0: nose\n"
        "  1: left_ear\n"
        "  2: right_ear\n",
        encoding="utf-8",
    )
    return yaml_path


def test_resolve_coco_training_dataset_dir_handles_dir_and_nested_files(
    tmp_path: Path,
) -> None:
    ds_root = _make_torchvision_coco_dataset(tmp_path / "coco_masks")

    assert resolve_coco_training_dataset_dir(ds_root) == ds_root.resolve()
    assert resolve_coco_training_dataset_dir(ds_root / "train") == ds_root.resolve()
    assert (
        resolve_coco_training_dataset_dir(ds_root / "train" / "annotations.json")
        == ds_root.resolve()
    )
    assert (
        resolve_coco_training_dataset_dir(ds_root / "valid" / "annotations.json")
        == ds_root.resolve()
    )


def test_inspect_rcnn_dataset_checks_layout_and_keypoints(tmp_path: Path) -> None:
    mask_ds = _make_torchvision_coco_dataset(tmp_path / "masks", with_keypoints=False)
    res_mask = inspect_rcnn_dataset(mask_ds, require_keypoints=False)
    assert res_mask.is_valid is True
    assert res_mask.train_items == 1
    assert res_mask.val_items == 1
    assert res_mask.class_names == ("mouse",)

    res_mask_as_kp = inspect_rcnn_dataset(mask_ds, require_keypoints=True)
    assert res_mask_as_kp.is_valid is False
    assert any("keypoints" in issue.lower() for issue in res_mask_as_kp.issues)

    kp_ds = _make_torchvision_coco_dataset(tmp_path / "kpts", with_keypoints=True)
    res_kp = inspect_rcnn_dataset(kp_ds, require_keypoints=True)
    assert res_kp.is_valid is True
    assert res_kp.keypoint_names == ("nose", "left_ear", "right_ear")


def test_inspect_dino_dataset_supports_yolo_yaml_and_coco_folder(
    tmp_path: Path,
) -> None:
    pose_yaml = _make_yolo_pose_yaml(tmp_path / "yolo_pose")
    res_yaml = inspect_dino_dataset(pose_yaml)
    assert res_yaml.is_valid is True
    assert res_yaml.format_kind == "yolo"
    assert res_yaml.train_items == 1
    assert len(res_yaml.keypoint_names) == 3

    coco_kp = _make_torchvision_coco_dataset(tmp_path / "coco_kp", with_keypoints=True)
    res_coco = inspect_dino_dataset(coco_kp)
    assert res_coco.is_valid is True
    assert res_coco.format_kind == "coco"
    assert res_coco.keypoint_names == ("nose", "left_ear", "right_ear")


def test_rcnn_command_builders_fallback_to_python_module_and_pass_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_root = _make_torchvision_coco_dataset(tmp_path / "ds", with_keypoints=True)
    ckpt = tmp_path / "init.pth"
    ckpt.write_bytes(b"pth")
    out_dir = tmp_path / "out"

    monkeypatch.setattr("annolid.gui.training_launch.shutil.which", lambda _name: None)

    mask_cmd = build_maskrcnn_train_command(
        dataset_dir=ds_root / "train" / "annotations.json",
        output_dir=out_dir,
        max_iterations=1500,
        batch_size=4,
        weights=str(ckpt),
        base_lr=0.001,
        score_threshold=0.25,
        checkpoint_period=500,
        model_arch="resnet50_fpn",
    )
    assert mask_cmd[:3] == [sys.executable, "-m", "annolid.engine.cli"]
    assert "maskrcnn_detectron2" in mask_cmd
    assert f"--dataset-dir={ds_root.resolve()}" in mask_cmd
    assert "--max-iterations=1500" in mask_cmd
    assert "--batch-size=4" in mask_cmd
    assert "--base-lr=0.001" in mask_cmd
    assert "--score-threshold=0.25" in mask_cmd
    assert "--checkpoint-period=500" in mask_cmd
    assert "--model-arch=resnet50_fpn" in mask_cmd
    assert f"--weights={ckpt.resolve()}" in mask_cmd

    kp_cmd = build_keypoint_rcnn_train_command(
        dataset_dir=ds_root,
        output_dir=out_dir,
        max_iterations=800,
        batch_size=2,
        base_lr=0.002,
    )
    assert "keypoint_rcnn" in kp_cmd
    assert f"--dataset-dir={ds_root.resolve()}" in kp_cmd
    assert "--base-lr=0.002" in kp_cmd


def test_normalize_training_backend_and_project_dataset_detection(
    tmp_path: Path,
) -> None:
    assert normalize_training_backend("Detectron2") == "maskrcnn"
    assert normalize_training_backend("Keypoint RCNN") == "keypoint_rcnn"
    assert normalize_training_backend("DINO KPSEG") == "dino_kpseg"
    assert normalize_training_backend("YOLO") == "yolo"

    ann_dir = tmp_path / "project_ann"
    ann_dir.mkdir()
    data_yaml = ann_dir / "data.yaml"
    data_yaml.write_text("train: .\nval: .\n", encoding="utf-8")

    class _FakeWin:
        video_file = None
        annotation_dir = str(ann_dir)

    assert detect_project_training_dataset(_FakeWin()) == str(data_yaml)


def test_dino_training_manager_stop_training_and_coco_dir_prepare(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    window = QtWidgets.QMainWindow()
    manager = DinoKPSEGTrainingManager(window)
    try:
        # 1. COCO folder is accepted by prepare_data_config and produces a temp YAML
        coco_kp = _make_torchvision_coco_dataset(
            tmp_path / "coco_kp", with_keypoints=True
        )
        prepared = manager.prepare_data_config(str(coco_kp), data_format="auto")
        assert prepared is not None
        prepared_path = Path(prepared)
        assert prepared_path.is_file()
        assert prepared_path in manager._temp_configs

        # 2. stop_training signals active workers cleanly
        stopped: List[bool] = []

        class _FakeWorker:
            def request_stop(self) -> None:
                stopped.append(True)

            def deleteLater(self) -> None:
                pass

        manager._active_jobs.append((None, _FakeWorker()))  # type: ignore[arg-type]
        assert manager.stop_training() is True
        assert stopped == [True]
        manager._active_jobs.clear()
    finally:
        manager.cleanup()
        window.close()


def test_count_split_entries_respects_scan_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.gui.training_launch as tl

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for idx in range(6):
        (img_dir / f"f{idx}.png").write_bytes(b"png")

    monkeypatch.setattr(tl, "_MAX_DIR_SCAN_ENTRIES", 3)
    assert (
        tl._count_split_entries(str(img_dir), root_dir=img_dir, data_format="yolo") == 3
    )


def test_temp_config_falls_back_to_system_tempdir_on_readonly_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    _ensure_qapp()
    win = QtWidgets.QMainWindow()
    mgr = YOLOTrainingManager(win)
    try:
        orig_mkstemp = tempfile.mkstemp
        readonly_dir = tmp_path / "ro_dataset"
        readonly_dir.mkdir()
        fallback_dir = tmp_path / "sys_tmp"
        fallback_dir.mkdir()

        def _fake_mkstemp(*args: Any, **kwargs: Any):
            if kwargs.get("dir") == str(readonly_dir):
                raise PermissionError("Read-only file system")
            kwargs["dir"] = str(fallback_dir)
            return orig_mkstemp(*args, **kwargs)

        monkeypatch.setattr(tempfile, "mkstemp", _fake_mkstemp)
        out_path = Path(
            mgr._write_temp_config({"train": "images"}, readonly_dir / "data.yaml")
        )
        assert out_path.is_file()
        assert out_path.parent == fallback_dir
        assert out_path in mgr._temp_configs
    finally:
        mgr.cleanup()
        win.close()


def test_yolo_manager_rejects_empty_or_none_data_config_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_qapp()
    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warnings.append((title, text)),
    )
    win = QtWidgets.QMainWindow()
    mgr = YOLOTrainingManager(win)
    try:
        common_kwargs: Dict[str, Any] = {
            "yolo_model_file": "yolo11n.pt",
            "model_path": None,
            "epochs": 1,
            "image_size": 640,
            "batch_size": 2,
            "device": "cpu",
            "plots": False,
            "train_overrides": None,
            "out_dir": None,
        }
        assert (
            mgr.start_training(data_config_path=None, **common_kwargs) is False  # type: ignore[arg-type]
        )
        assert mgr.start_training(data_config_path="   ", **common_kwargs) is False
        assert len(warnings) == 2
        assert mgr.is_running() is False
    finally:
        mgr.cleanup()
        win.close()


def test_maskrcnn_arch_build_checkpoint_and_inference_autodetect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    tv_detection = pytest.importorskip("torchvision.models.detection")
    pytest.importorskip("cv2")
    pytest.importorskip("pandas")
    pytest.importorskip("pycocotools")

    from annolid.inference import predict as predict_mod
    from annolid.segmentation.maskrcnn import detectron2_train as train_mod

    assert train_mod._normalize_maskrcnn_arch("resnet50_fpn") == "resnet50_fpn"
    assert train_mod._normalize_maskrcnn_arch("resnet50_fpn_v2") == "resnet50_fpn_v2"
    assert train_mod._normalize_maskrcnn_arch(None) == "resnet50_fpn_v2"

    class _FakeMaskRCNN(torch.nn.Module):
        def __init__(self, arch_tag: str) -> None:
            super().__init__()
            self.arch_tag = arch_tag
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.roi_heads = torch.nn.Module()
            self.roi_heads.box_predictor = torch.nn.Module()
            self.roi_heads.box_predictor.cls_score = torch.nn.Linear(8, 2)
            self.roi_heads.mask_predictor = torch.nn.Module()
            self.roi_heads.mask_predictor.conv5_mask = torch.nn.Conv2d(8, 8, 1)

    called_factories: List[tuple[str, Any]] = []

    def _fake_fpn(weights=None):
        called_factories.append(("resnet50_fpn", weights))
        return _FakeMaskRCNN("resnet50_fpn")

    def _fake_fpn_v2(weights=None):
        called_factories.append(("resnet50_fpn_v2", weights))
        return _FakeMaskRCNN("resnet50_fpn_v2")

    monkeypatch.setattr(tv_detection, "maskrcnn_resnet50_fpn", _fake_fpn)
    monkeypatch.setattr(tv_detection, "maskrcnn_resnet50_fpn_v2", _fake_fpn_v2)

    # 1. Explicit resnet50_fpn selects classic FPN
    model_v1 = train_mod._build_model(
        num_classes=3, weights=None, model_arch="resnet50_fpn"
    )
    assert model_v1.arch_tag == "resnet50_fpn"
    assert called_factories[-1][0] == "resnet50_fpn"

    # 2. Saving a checkpoint records "model_arch"
    seg = object.__new__(train_mod.Segmentor)
    seg.out_put_dir = str(tmp_path)
    seg.model = model_v1
    seg.model_arch = "resnet50_fpn"
    seg.logger = train_mod.logger
    from annolid.utils.safe_torch_load import safe_torch_load

    ckpt_path = Path(seg._save_checkpoint(10, final=True))
    saved = safe_torch_load(str(ckpt_path), map_location="cpu")
    assert saved["model_arch"] == "resnet50_fpn"

    # 3. Loading checkpoint without explicit model_arch auto-detects resnet50_fpn in train & predict
    reloaded_train = train_mod._build_model(
        num_classes=3, weights=str(ckpt_path), model_arch=None
    )
    assert reloaded_train.arch_tag == "resnet50_fpn"

    reloaded_pred = predict_mod._build_model(
        num_classes=3, weights_path=str(ckpt_path), device="cpu", model_arch=None
    )
    assert reloaded_pred.arch_tag == "resnet50_fpn"

    # 4. Explicit model_arch override in predict is honored
    reloaded_override = predict_mod._build_model(
        num_classes=3,
        weights_path=str(ckpt_path),
        device="cpu",
        model_arch="resnet50_fpn_v2",
    )
    assert reloaded_override.arch_tag == "resnet50_fpn_v2"


def test_fastpose_and_behavior_launch_helpers_and_inspectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.gui.training_launch import (
        build_behavior_classifier_train_command,
        build_fastpose_train_command,
        build_polygon_classifier_train_command,
        build_tcn_behavior_train_command,
        inspect_behavior_video_folder,
        inspect_fastpose_dataset,
        inspect_polygon_classifier_input,
        inspect_tcn_behavior_config,
        normalize_cli_device,
    )

    assert normalize_training_backend("Annolid FastPose") == "fast_pose"
    assert normalize_training_backend("fastpose") == "fast_pose"
    assert normalize_training_backend("Behavior Classifier") == "behavior_classifier"
    assert normalize_training_backend("TCN Behavior") == "tcn_behavior"
    assert normalize_training_backend("Polygon Classifier") == "polygon_classifier"

    assert normalize_cli_device("") == "auto"
    assert normalize_cli_device("0") == "cuda:0"
    assert normalize_cli_device("0,1") == "cuda:0"
    assert normalize_cli_device("cpu") == "cpu"
    assert normalize_cli_device("mps") == "mps"

    # 1. FastPose inspector accepts LabelMe dir & COCO keypoints folder, rejects plain mask COCO
    lm_dir = tmp_path / "labelme_pose"
    lm_dir.mkdir()
    (lm_dir / "f0.json").write_text('{"shapes": [], "imagePath": "f0.png"}')
    assert inspect_fastpose_dataset(lm_dir).is_valid is True

    kp_coco = _make_torchvision_coco_dataset(
        tmp_path / "fp_kp_coco", with_keypoints=True
    )
    fp_coco_res = inspect_fastpose_dataset(kp_coco)
    assert fp_coco_res.is_valid is True
    assert fp_coco_res.keypoint_names == ("nose", "left_ear", "right_ear")

    mask_coco = _make_torchvision_coco_dataset(
        tmp_path / "fp_mask_coco", with_keypoints=False
    )
    assert inspect_fastpose_dataset(mask_coco).is_valid is False

    # 2. Behavior video folder inspector
    beh_dir = tmp_path / "behavior_videos"
    (beh_dir / "grooming").mkdir(parents=True)
    (beh_dir / "rearing").mkdir(parents=True)
    (beh_dir / "grooming" / "clip1.mp4").write_bytes(b"mp4")
    (beh_dir / "rearing" / "clip2.mp4").write_bytes(b"mp4")
    beh_res = inspect_behavior_video_folder(beh_dir)
    assert beh_res.is_valid is True
    assert beh_res.train_items == 2
    assert set(beh_res.class_names) == {"grooming", "rearing"}

    empty_beh = tmp_path / "empty_beh"
    empty_beh.mkdir()
    assert inspect_behavior_video_folder(empty_beh).is_valid is False

    # 3. TCN behavior YAML inspector
    tcn_yaml = tmp_path / "tcn.yaml"
    tcn_yaml.write_text(
        "labels: [background, grooming]\n"
        "sessions:\n"
        "  - id: s1\n"
        "    split: train\n"
        "    features: f1.csv\n"
        "  - id: s2\n"
        "    split: test\n"
        "    features: f2.csv\n",
        encoding="utf-8",
    )
    tcn_res = inspect_tcn_behavior_config(tcn_yaml)
    assert tcn_res.is_valid is True
    assert tcn_res.train_items == 1
    assert tcn_res.val_items == 1
    assert tcn_res.class_names == ("background", "grooming")

    # 4. Polygon classifier input inspector
    poly_csv = tmp_path / "train_poly.csv"
    poly_csv.write_text("frame,x0,y0,label\n0,1.0,2.0,groom\n", encoding="utf-8")
    poly_test_csv = tmp_path / "test_poly.csv"
    poly_test_csv.write_text("frame,x0,y0,label\n1,1.0,2.0,groom\n", encoding="utf-8")
    poly_res = inspect_polygon_classifier_input(poly_csv, test_csv=poly_test_csv)
    assert poly_res.is_valid is True
    assert poly_res.train_items == 1
    assert poly_res.val_items == 1

    # 5. CLI command builders
    monkeypatch.setattr("annolid.gui.training_launch.shutil.which", lambda _n: None)
    fp_cmd = build_fastpose_train_command(
        data_path=lm_dir,
        output_dir=tmp_path / "fp_out",
        backbone="shufflenet_v2",
        variant="nano",
        mode="single",
        input_size="192",
        epochs=25,
        batch_size=16,
        lr=0.002,
        device="0",
        pretrained=True,
        export_onnx=False,
    )
    assert fp_cmd[:3] == [sys.executable, "-m", "annolid.engine.cli"]
    assert "fast_pose" in fp_cmd
    assert "--backbone=shufflenet_v2" in fp_cmd
    assert "--device=cuda:0" in fp_cmd
    assert "--pretrained" in fp_cmd
    assert "--no-onnx" in fp_cmd

    beh_cmd = build_behavior_classifier_train_command(
        video_folder=beh_dir,
        output_dir=tmp_path / "beh_out",
        feature_backbone="dinov3",
        epochs=15,
        batch_size=2,
        unfreeze_dinov3=True,
        device="cpu",
    )
    assert "behavior_classifier" in beh_cmd
    assert f"--video-folder={beh_dir.resolve()}" in beh_cmd
    assert "--unfreeze-dinov3" in beh_cmd
    assert "--device=cpu" in beh_cmd

    tcn_cmd = build_tcn_behavior_train_command(
        config_path=tcn_yaml,
        output_dir=tmp_path / "tcn_out",
        epochs=40,
        device="0",
    )
    assert "tcn_behavior" in tcn_cmd
    assert f"--config={tcn_yaml.resolve()}" in tcn_cmd
    assert "--epochs=40" in tcn_cmd
    assert "--device=cuda:0" in tcn_cmd

    poly_cmd = build_polygon_classifier_train_command(
        input_path=poly_csv,
        test_csv=poly_test_csv,
        output_dir=tmp_path / "poly_out",
        model_type="convnet",
        num_epochs=30,
        batch_size=32,
        device="mps",
    )
    assert "polygon_classifier" in poly_cmd
    assert f"--train-csv={poly_csv.resolve()}" in poly_cmd
    assert f"--test-csv={poly_test_csv.resolve()}" in poly_cmd
    assert "--model-type=convnet" in poly_cmd
    assert "--num-epochs=30" in poly_cmd
    assert "--device=mps" in poly_cmd


def test_fastpose_plugin_allocate_run_dir_and_monitor_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse
    import types

    from annolid.engine.models.fast_pose import FastPosePlugin
    from annolid.services.training_monitor import (
        discover_training_runs,
        inspect_run_dir,
    )

    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    kp_coco = _make_torchvision_coco_dataset(tmp_path / "kp_coco", with_keypoints=True)

    captured: List[Dict[str, Any]] = []

    class _FakeCfg:
        variant = "small"
        mode = "single"

    class _FakeRes:
        config = _FakeCfg()
        train_seconds = 1.2
        num_parameters = 500_000
        best_epoch = 2
        best_val_loss = 0.25
        best_checkpoint = tmp_path / "best.pt"
        onnx_path = None

    def _fake_train_fastpose(data_source, output_dir, **kwargs):
        captured.append(
            {"data_source": Path(data_source), "output_dir": Path(output_dir), **kwargs}
        )
        return _FakeRes()

    fake_trainer_mod = types.ModuleType("annolid.pose.trainer")

    class _FakeTrainCfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_trainer_mod.FastPoseTrainConfig = _FakeTrainCfg
    fake_trainer_mod.train_fastpose = _fake_train_fastpose
    monkeypatch.setitem(sys.modules, "annolid.pose.trainer", fake_trainer_mod)

    # Verify FastPosePlugin.train() succeeds without --output (regression for allocate_run_dir bug)
    # and automatically resolves COCO folder -> train/annotations.json
    plugin = FastPosePlugin()
    args = argparse.Namespace(
        data=str(kp_coco),
        pose_schema=None,
        output=None,
        runs_root=str(runs_root),
        run_name="smoke",
        variant="small",
        backbone="resnet18",
        pretrained=True,
        mode="auto",
        input_size="256",
        epochs=5,
        batch=4,
        lr=0.002,
        device="cpu",
        seed=42,
        no_onnx=True,
        json=False,
    )
    assert plugin.train(args) == 0
    assert len(captured) == 1
    assert captured[0]["output_dir"].is_dir()
    assert captured[0]["output_dir"].is_relative_to(runs_root / "fast_pose")
    assert (
        captured[0]["data_source"] == (kp_coco / "train" / "annotations.json").resolve()
    )

    # Verify TrainingMonitor discovers FastPose run & picks MINIMUM val_rmse_px as best
    fp_run = runs_root / "fast_pose" / "resnet18_small" / "r1"
    fp_run.mkdir(parents=True)
    (fp_run / "pose_schema.json").write_text(
        '{"keypoints": ["nose"]}', encoding="utf-8"
    )
    (fp_run / "train_config.json").write_text(
        json.dumps(
            {"task": "fast_pose", "model": "fastpose_resnet18_small", "epochs": 3}
        ),
        encoding="utf-8",
    )
    (fp_run / "training_log.csv").write_text(
        "epoch,lr,train_loss,val_loss,val_rmse_px\n"
        "1,0.002,1.5,1.2,8.5\n"
        "2,0.001,0.9,0.7,3.2\n"
        "3,0.0005,0.6,0.8,4.1\n",
        encoding="utf-8",
    )
    discovered = discover_training_runs(runs_root)
    assert any(d.run_dir == fp_run.resolve() for d in discovered)
    inspected = inspect_run_dir(fp_run, runs_root=runs_root)
    assert inspected.task == "fast_pose"
    assert inspected.primary_metric_name == "val_rmse_px"
    assert inspected.best_metric_value == pytest.approx(3.2)
    assert inspected.best_metric_step == 2
