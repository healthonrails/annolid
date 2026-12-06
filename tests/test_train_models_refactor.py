"""Regression tests for Train Models refactor, bug fixes, and UI improvements."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

from PIL import Image
import pytest
from qtpy import QtCore, QtWidgets

from annolid.gui.dino_kpseg_training_manager import DinoKPSEGTrainingManager
from annolid.gui.mixins.project_workflow_mixin import ProjectWorkflowMixin
from annolid.gui.mixins.training_workflow_mixin import TrainingWorkflowMixin
from annolid.gui.training_launch import (
    build_keypoint_rcnn_train_command,
    build_maskrcnn_train_command,
    detect_project_training_dataset,
    inspect_dino_dataset,
    inspect_rcnn_dataset,
    normalize_training_backend,
    resolve_coco_training_dataset_dir,
)
from annolid.gui.widgets.train_model_dialog import TrainModelDialog
from annolid.gui.widgets.training_dashboard import TrainingDashboardWidget
from annolid.gui.widgets.training_wizard import TrainingWizard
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


# ---------------------------------------------------------------------------
# 1. Shared launch, dataset resolution & inspection helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 2. TrainModelDialog UI & state invariants
# ---------------------------------------------------------------------------


def test_train_model_dialog_validation_bindings_presets_and_bridges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, text, *_a, **_kw: warnings.append((title, text)),
    )

    ds_coco = _make_torchvision_coco_dataset(tmp_path / "coco", with_keypoints=True)
    dlg = TrainModelDialog()
    try:
        # Default backend is YOLO
        assert dlg.algo == "YOLO"
        assert dlg.tabs.isTabEnabled(1) is True

        # Editing a preset-controlled YOLO field flips preset combo to "custom"
        dlg.apply_yolo_preset("small_dataset")
        assert dlg.yolo_preset == "small_dataset"
        dlg.epochs_spin.setValue(77)
        assert dlg.yolo_preset == "custom"
        assert dlg.yolo_preset_combo.currentData() == "custom"

        # Typing into outDirLineEdit updates self.out_dir; cancelling directory dialog preserves it
        custom_out = str(tmp_path / "my_runs")
        dlg.outDirLineEdit.setText(custom_out)
        assert dlg.out_dir == custom_out
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getExistingDirectory",
            lambda *_a, **_kw: "",
        )
        dlg.on_out_dir_button_clicked()
        assert dlg.out_dir == custom_out

        # MaskRCNN enables Advanced tab, shows weights row and Folder button, validates empty dataset
        dlg.radio_btn_maskrcnn.setChecked(True)
        assert dlg.algo == "MaskRCNN"
        assert dlg.tabs.isTabEnabled(1) is True
        assert dlg.rcnn_hyperparams_groupbox.isHidden() is False
        assert dlg._io_model_row.isHidden() is False
        assert dlg.configFolderButton.isHidden() is False

        dlg.configFileLineEdit.setText("")
        dlg.accept()
        assert warnings and "Missing Dataset" in warnings[-1][0]

        # Setting valid COCO folder updates summary & config_file immediately via textChanged
        dlg.configFileLineEdit.setText(str(ds_coco))
        assert dlg.config_file == str(ds_coco)
        assert "Format: COCO" in dlg.yolo_dataset_summary_label.text()

        rcnn_opts = dlg.get_rcnn_train_options()
        assert rcnn_opts["model_arch"] == "resnet50_fpn_v2"
        assert rcnn_opts["base_lr"] == pytest.approx(0.0025)

        # DINO KPSEG organizes Advanced settings into 5 sub-tabs and builds full kwargs
        dlg.radio_btn_dino_kpseg.setChecked(True)
        assert dlg.dino_advanced_tabs.count() == 5
        dino_kwargs = dlg.get_dino_training_kwargs()
        assert dino_kwargs["model_name"] == dlg.dino_model_name
        assert dino_kwargs["epochs"] == dlg.dino_epochs
        assert dino_kwargs["head_type"] == dlg.dino_head_type

        # Workflow bridge signals emit standardized training config
        colab_cfgs: List[dict] = []
        wizard_cfgs: List[dict] = []
        monitor_clicks: List[bool] = []
        dlg.colab_requested.connect(colab_cfgs.append)
        dlg.open_wizard_requested.connect(wizard_cfgs.append)
        dlg.open_monitor_requested.connect(lambda: monitor_clicks.append(True))

        dlg.monitor_btn.click()
        assert monitor_clicks == [True]
        dlg.colab_btn.click()
        assert len(colab_cfgs) == 1
        assert colab_cfgs[0]["backend"] == "dino_kpseg"
        dlg.wizard_btn.click()
        assert len(wizard_cfgs) == 1
        assert wizard_cfgs[0]["backend"] == "dino_kpseg"
    finally:
        dlg.close()


# ---------------------------------------------------------------------------
# 3. TrainingWizard Keypoint R-CNN, DINO device, preset sync & theme-aware review
# ---------------------------------------------------------------------------


def test_training_wizard_supports_keypoint_rcnn_dino_device_and_light_theme(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    kp_ds = _make_torchvision_coco_dataset(tmp_path / "kp_coco", with_keypoints=True)

    wizard = TrainingWizard(dataset_path=str(kp_ds), initial_backend="keypoint_rcnn")
    try:
        assert wizard.select_backend_page.get_backend() == "keypoint_rcnn"
        wizard.select_backend_page.initializePage()
        assert wizard.select_backend_page.recommendation_banner.isHidden() is False

        wizard.configure_params_page.initializePage()
        assert wizard.configure_params_page.maskrcnn_arch_combo.isHidden() is True
        wizard.configure_params_page.maskrcnn_iter_spin.setValue(1200)
        wizard.configure_params_page.rcnn_lr_spin.setValue(0.0015)

        cfg = wizard.get_training_config()
        assert cfg["backend"] == "keypoint_rcnn"
        assert cfg["max_iterations"] == 1200
        assert cfg["base_lr"] == pytest.approx(0.0015)
        assert "model_arch" not in cfg

        wizard.summary_page.initializePage()
        html = wizard.summary_page.summary_text.toHtml()
        assert "Keypoint R-CNN" in html
        assert "1200" in html

        # DINO KPSEG exposes device combo and forwards device in config
        wizard.select_backend_page.set_backend("dino_kpseg")
        wizard.configure_params_page.initializePage()
        dino_cfg = wizard.get_training_config()
        assert dino_cfg["backend"] == "dino_kpseg"
        assert "device" in dino_cfg

        # YOLO preset switches back to Custom when user edits a hyperparameter
        wizard.select_backend_page.set_backend("yolo")
        wizard.configure_params_page.initializePage()
        wizard.configure_params_page._apply_yolo_train_preset("balanced")
        assert (
            wizard.configure_params_page.yolo_train_preset_combo.currentData()
            == "balanced"
        )
        wizard.configure_params_page.yolo_epochs_spin.setValue(42)
        assert (
            wizard.configure_params_page.yolo_train_preset_combo.currentData()
            == "custom"
        )
    finally:
        wizard.close()


# ---------------------------------------------------------------------------
# 4. DinoKPSEGTrainingManager stop_training & COCO directory preparation
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 5. End-to-end Wizard & Dialog R-CNN launch + Dashboard targeted stop
# ---------------------------------------------------------------------------


def test_wizard_launches_maskrcnn_and_keypoint_rcnn_via_shared_launcher(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    kp_ds = _make_torchvision_coco_dataset(tmp_path / "kp_ds", with_keypoints=True)
    launched_calls: List[Dict[str, Any]] = []
    dashboard_opens: List[Dict[str, Any]] = []

    class _FakeStatusBar:
        def showMessage(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    class _FakeWindow(ProjectWorkflowMixin, TrainingWorkflowMixin):
        def statusBar(self) -> _FakeStatusBar:
            return _FakeStatusBar()

        def tr(self, text: str) -> str:
            return text

        def _launch_monitored_cli_training(self, **kwargs: Any):
            launched_calls.append(kwargs)
            return object()

        def open_training_dashboard(self, **kwargs: Any):
            dashboard_opens.append(kwargs)
            return None

    win = _FakeWindow()
    win._on_training_requested(
        {
            "backend": "maskrcnn",
            "dataset_path": str(kp_ds),
            "output_dir": str(tmp_path / "out_mask"),
            "max_iterations": 1500,
            "batch": 4,
            "base_lr": 0.001,
            "score_threshold": 0.2,
            "model_arch": "resnet50_fpn_v2",
            "open_dashboard": True,
        }
    )
    assert len(launched_calls) == 1
    assert launched_calls[0]["task"] == "maskrcnn"
    assert f"--dataset-dir={kp_ds.resolve()}" in launched_calls[0]["cmd"]
    assert "--model-arch=resnet50_fpn_v2" in launched_calls[0]["cmd"]
    assert len(dashboard_opens) == 1

    win._on_training_requested(
        {
            "backend": "keypoint_rcnn",
            "dataset_path": str(kp_ds / "train" / "annotations.json"),
            "output_dir": str(tmp_path / "out_kp"),
            "max_iterations": 900,
            "batch": 2,
            "open_dashboard": False,
        }
    )
    assert len(launched_calls) == 2
    assert launched_calls[1]["task"] == "keypoint_rcnn"
    assert f"--dataset-dir={kp_ds.resolve()}" in launched_calls[1]["cmd"]


def test_dashboard_stop_targets_matching_training_manager_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    monkeypatch.setenv("ANNOLID_RUNS_ROOT", str(runs_root))

    yolo_run = runs_root / "yolo" / "m1" / "r1"
    dino_run = runs_root / "dino_kpseg" / "train" / "r2"
    yolo_run.mkdir(parents=True)
    dino_run.mkdir(parents=True)

    win = QtWidgets.QMainWindow()
    yolo_mgr = YOLOTrainingManager(win)
    dino_mgr = DinoKPSEGTrainingManager(win)
    dash = TrainingDashboardWidget()
    try:
        yolo_mgr._training_running = True
        yolo_mgr._active_run_dir = yolo_run
        dino_mgr._training_running = True
        dino_mgr._active_run_dir = dino_run

        stopped: List[str] = []
        monkeypatch.setattr(
            yolo_mgr, "stop_training", lambda: (stopped.append("yolo") or True)
        )
        monkeypatch.setattr(
            dino_mgr, "stop_training", lambda: (stopped.append("dino") or True)
        )

        dash.register_training_manager(yolo_mgr)
        dash.register_training_manager(dino_mgr)

        dash._on_training_started(
            {
                "task": "yolo",
                "model": "yolo11n",
                "run_dir": str(yolo_run),
                "total_steps": 50,
                "step_unit": "epoch",
            }
        )
        dash._on_training_started(
            {
                "task": "dino_kpseg",
                "model": "dinov3",
                "run_dir": str(dino_run),
                "total_steps": 100,
                "step_unit": "epoch",
            }
        )

        # Selected run is dino_run; clicking Stop must stop ONLY dino_mgr, not yolo_mgr.
        assert dash.stop_training_btn.isEnabled() is True
        dash._stop_selected_training()
        assert stopped == ["dino"]

        # Async stop must keep Stop button disabled with "Stopping…" across refreshes
        assert dash.stop_training_btn.isEnabled() is False
        assert "Stopping" in dash.stop_training_btn.text()
        dash._refresh_active_table()
        assert dash.stop_training_btn.isEnabled() is False
        assert "Stopping" in dash.stop_training_btn.text()

        # Finishing dino_run clears stopping state and resets Stop button label
        dino_mgr._training_running = False
        dash._on_training_finished({"run_dir": str(dino_run), "ok": False})
        assert dash.stop_training_btn.text() == "Stop Training"
        assert dash.stop_training_btn.isEnabled() is False

        # Selecting still-running yolo_run enables Stop Training again
        dash._select_run(str(yolo_run.resolve()), sync_from_disk=False)
        assert dash.stop_training_btn.text() == "Stop Training"
        assert dash.stop_training_btn.isEnabled() is True

        # Dashboard exposes Train Model quick-launch signal (wizard, dialog, fastpose_studio)
        requested: List[str] = []
        dash.train_model_requested.connect(requested.append)
        actions = dash.train_new_btn.menu().actions()
        assert len(actions) == 3
        actions[0].trigger()
        actions[1].trigger()
        actions[2].trigger()
        assert requested == ["wizard", "dialog", "fastpose_studio"]
    finally:
        dash.close()
        dash.deleteLater()
        yolo_mgr.cleanup()
        dino_mgr.cleanup()
        win.close()


# ---------------------------------------------------------------------------
# 6. Residual-risk regression tests (Turn 2 fixes)
# ---------------------------------------------------------------------------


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


def test_train_model_dialog_accept_validates_rcnn_dino_and_theme_polish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warnings.append((title, text)),
    )

    empty_dir = tmp_path / "empty_coco"
    empty_dir.mkdir()
    mask_only_coco = _make_torchvision_coco_dataset(
        tmp_path / "mask_only", with_keypoints=False
    )
    det_yaml = tmp_path / "det.yaml"
    det_yaml.write_text("train: images/train\nval: images/val\nnames: [mouse]\n")

    dlg = TrainModelDialog()
    try:
        # MaskRCNN rejects directory lacking train/annotations.json without closing
        dlg.radio_btn_maskrcnn.setChecked(True)
        dlg.configFileLineEdit.setText(str(empty_dir))
        dlg.accept()
        assert dlg.result() == QtWidgets.QDialog.Rejected
        assert warnings and "Invalid" in warnings[-1][0]

        # Keypoint RCNN rejects mask-only COCO dataset without keypoints
        dlg.radio_btn_keypoint_rcnn.setChecked(True)
        dlg.configFileLineEdit.setText(str(mask_only_coco))
        dlg.accept()
        assert dlg.result() == QtWidgets.QDialog.Rejected
        assert any("keypoints" in msg.lower() for _title, msg in warnings)

        # DINO KPSEG rejects non-pose YAML without closing
        dlg.radio_btn_dino_kpseg.setChecked(True)
        dlg.configFileLineEdit.setText(str(det_yaml))
        dlg.accept()
        assert dlg.result() == QtWidgets.QDialog.Rejected

        # Sticky DINO sub-tabs: each tab wraps a QScrollArea and sits outside _adv_non_dino_scroll
        assert dlg.dino_advanced_tabs.count() == 5
        for idx in range(dlg.dino_advanced_tabs.count()):
            assert isinstance(dlg.dino_advanced_tabs.widget(idx), QtWidgets.QScrollArea)
        assert (
            dlg.dino_hyperparams_groupbox.parentWidget() is not dlg._adv_non_dino_scroll
        )

        # Escaped ampersands (no accidental mnemonic underlines)
        assert "&&" in dlg.yolo_resume_checkbox.text()
        for idx in range(dlg.dino_advanced_tabs.count()):
            tab = dlg.dino_advanced_tabs.widget(idx)
            for grp in tab.findChildren(QtWidgets.QGroupBox):
                title = grp.title()
                stripped = title.replace("&&", "")
                assert "&" not in stripped, (
                    f"Unescaped '&' in QGroupBox title: {title!r}"
                )

        # Live theme changeEvent refreshes semantic styles without error
        dlg.changeEvent(QtCore.QEvent(QtCore.QEvent.PaletteChange))
    finally:
        dlg.close()


def test_training_wizard_macos_show_validation_scroll_and_auto_height(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warnings.append((title, text)),
    )

    bad_labelme = tmp_path / "bad_labelme.yaml"
    bad_labelme.write_text("not_a_valid_spec: 123\n", encoding="utf-8")

    labelme_train_dir = tmp_path / "lm_train"
    labelme_train_dir.mkdir()
    (labelme_train_dir / "frame0.json").write_text("{}", encoding="utf-8")
    good_labelme = tmp_path / "good_labelme.yaml"
    good_labelme.write_text(
        f"train: {labelme_train_dir}\nkpt_shape: [2, 3]\nkeypoint_names: [nose, ear]\n",
        encoding="utf-8",
    )

    mask_only_coco = _make_torchvision_coco_dataset(
        tmp_path / "mask_coco", with_keypoints=False
    )
    kp_coco = _make_torchvision_coco_dataset(tmp_path / "kp_coco", with_keypoints=True)

    wizard = TrainingWizard()
    try:
        # macOS Qt6 QWizard crash guard: ModernStyle + explicit BackgroundPixmap + safe show()
        assert wizard.wizardStyle() == QtWidgets.QWizard.ModernStyle
        assert not wizard.pixmap(QtWidgets.QWizard.BackgroundPixmap).isNull()
        wizard.show()
        QtWidgets.QApplication.processEvents()

        # Backend cards sit in a QScrollArea
        assert isinstance(
            wizard.select_backend_page.backend_scroll_area, QtWidgets.QScrollArea
        )

        # Invalid LabelMe spec blocks Next -> (isComplete is False); valid spec enables it
        wizard.select_dataset_page.source_tabs.setCurrentIndex(2)
        wizard.select_dataset_page.labelme_picker.setPath(str(bad_labelme))
        assert wizard.select_dataset_page.isComplete() is False

        wizard.select_dataset_page.labelme_picker.setPath(str(good_labelme))
        assert wizard.select_dataset_page.isComplete() is True

        # LabelMe + YOLO blocked in SelectBackendPage.validatePage()
        wizard.select_backend_page.set_backend("yolo")
        assert wizard.select_backend_page.validatePage() is False
        assert warnings and "Incompatible" in warnings[-1][0]

        # LabelMe + DINO KPSEG allowed
        wizard.select_backend_page.set_backend("dino_kpseg")
        assert wizard.select_backend_page.validatePage() is True

        # Mask-only COCO + Keypoint R-CNN blocked; + Mask R-CNN allowed
        wizard.select_dataset_page.source_tabs.setCurrentIndex(1)
        wizard.select_dataset_page.coco_picker.setPath(str(mask_only_coco))
        wizard.select_backend_page.set_backend("keypoint_rcnn")
        assert wizard.select_backend_page.validatePage() is False
        wizard.select_backend_page.set_backend("maskrcnn")
        assert wizard.select_backend_page.validatePage() is True

        # Keypoint COCO + Keypoint R-CNN allowed
        wizard.select_dataset_page.coco_picker.setPath(str(kp_coco))
        wizard.select_backend_page.set_backend("keypoint_rcnn")
        assert wizard.select_backend_page.validatePage() is True

        # Auto-height stacked widget matches the active page's sizeHint
        cfg_page = wizard.configure_params_page
        cfg_page.stack.setCurrentWidget(cfg_page.maskrcnn_widget)
        assert cfg_page.stack.sizeHint() == cfg_page.maskrcnn_widget.sizeHint()
        assert "&&" in cfg_page.yolo_resume_check.text()

        # Summary page handles PaletteChange cleanly
        wizard.summary_page.initializePage()
        wizard.summary_page.changeEvent(QtCore.QEvent(QtCore.QEvent.PaletteChange))
    finally:
        wizard.close()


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


# ---------------------------------------------------------------------------
# 7. Annolid FastPose & Behavior Classifiers (CLI, Monitor, Colab, GUI, Wizard)
# ---------------------------------------------------------------------------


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


def test_colab_fastpose_and_behavior_commands_packaging_and_prefill(
    tmp_path: Path,
) -> None:
    from annolid.colab.models import (
        PREDICT_MODEL_CHOICES,
        TRAIN_MODEL_CHOICES,
        ColabPredictRequest,
        ColabTrainRequest,
    )
    from annolid.colab.packaging import (
        build_remote_predict_command,
        build_remote_train_command,
        package_training_dataset,
    )
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog

    assert "fast_pose" in TRAIN_MODEL_CHOICES
    assert "fast_pose" in PREDICT_MODEL_CHOICES

    fp_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="fast_pose",
            dataset_path="x",
            epochs=35,
            batch=16,
            imgsz=256,
            extra_args=("--backbone", "shufflenet_v2", "--pretrained"),
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="dataset",
    )
    assert fp_cmd[:3] == ["annolid-run", "train", "fast_pose"]
    assert "--data" in fp_cmd and "/content/in/dataset" in fp_cmd
    assert "--output" in fp_cmd and "/content/out" in fp_cmd
    assert "--input-size" in fp_cmd and "256" in fp_cmd
    assert "--weights" not in fp_cmd

    fp_pred_cmd = build_remote_predict_command(
        ColabPredictRequest(
            model="fast_pose",
            source_path="vid.mp4",
            weights="best.pt",
            conf=0.3,
            batch=8,
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        source_entry="source/vid.mp4",
        weights_entry="weights/best.pt",
    )
    assert fp_pred_cmd[:3] == ["annolid-run", "predict", "fast_pose"]
    assert "--input" in fp_pred_cmd
    assert "--out" in fp_pred_cmd
    assert "--score-threshold" in fp_pred_cmd
    assert "--temporal-smooth" in fp_pred_cmd

    tcn_cmd = build_remote_train_command(
        ColabTrainRequest(model="tcn_behavior", dataset_path="tcn.yaml", epochs=50),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="tcn.yaml",
    )
    assert "--config" in tcn_cmd and "--output-dir" in tcn_cmd
    assert "--data" not in tcn_cmd

    beh_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="behavior_classifier", dataset_path="vids", epochs=12, batch=2
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="dataset",
    )
    assert "--video-folder" in beh_cmd and "--checkpoint-dir" in beh_cmd
    assert "--batch-size" in beh_cmd

    poly_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="polygon_classifier", dataset_path="train.csv", epochs=40, batch=16
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="dataset/train.csv",
    )
    assert "--train-csv" in poly_cmd and "--num-epochs" in poly_cmd

    # Packaging single-file pose input (.slp) works within allowed_read_roots
    slp_file = tmp_path / "labels.slp"
    slp_file.write_bytes(b"slp")
    bundle = package_training_dataset(
        slp_file,
        model="fast_pose",
        staging_dir=tmp_path / "stage",
        allowed_read_roots=[tmp_path],
    )
    assert bundle.archive_path.is_file()
    assert bundle.dataset_entry == "dataset/labels.slp"

    # ColabStudioDialog prefills fast_pose config & extra CLI flags
    _ensure_qapp()
    colab_dlg = ColabStudioDialog(auto_refresh_account=False)
    try:
        colab_dlg.prefill_training_config(
            {
                "backend": "fast_pose",
                "dataset_path": str(slp_file),
                "backbone": "shufflenet_v2",
                "variant": "nano",
                "mode": "single",
                "input_size": "192",
                "epochs": 25,
                "batch": 16,
                "pretrained": True,
                "export_onnx": False,
            }
        )
        assert colab_dlg.train_model_combo.currentData() == "fast_pose"
        assert colab_dlg.train_epochs_spin.value() == 25
        assert colab_dlg.train_imgsz_spin.value() == 192
        extra = colab_dlg.train_extra_args_edit.text()
        assert "--backbone shufflenet_v2" in extra
        assert "--pretrained" in extra
        assert "--no-onnx" in extra
    finally:
        colab_dlg.close()


def test_train_model_dialog_and_wizard_support_fastpose_and_behavior_backends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warnings.append((title, text)),
    )

    lm_dir = tmp_path / "lm_pose"
    lm_dir.mkdir()
    (lm_dir / "f0.json").write_text('{"shapes": [], "imagePath": "f0.png"}')

    beh_dir = tmp_path / "beh_vids"
    (beh_dir / "walk").mkdir(parents=True)
    (beh_dir / "groom").mkdir(parents=True)
    (beh_dir / "walk" / "a.mp4").write_bytes(b"mp4")
    (beh_dir / "groom" / "b.mp4").write_bytes(b"mp4")

    tcn_yaml = tmp_path / "tcn_cfg.yaml"
    tcn_yaml.write_text(
        "labels: [bg, walk]\nsessions:\n  - id: s1\n    split: train\n    features: a.csv\n",
        encoding="utf-8",
    )

    poly_csv = tmp_path / "poly_train.csv"
    poly_csv.write_text("frame,x0,y0,label\n0,1.0,2.0,walk\n", encoding="utf-8")
    poly_test_csv = tmp_path / "poly_test.csv"
    poly_test_csv.write_text("frame,x0,y0,label\n1,1.0,2.0,walk\n", encoding="utf-8")

    # 1. TrainModelDialog supports all 4 new backends, presets, validation & studio bridges
    dlg = TrainModelDialog()
    try:
        dlg.radio_btn_fast_pose.setChecked(True)
        assert dlg.algo == "Annolid FastPose"
        assert dlg.fastpose_model_groupbox.isHidden() is False
        dlg.apply_fastpose_preset("single_cpu_fast")
        assert dlg.fastpose_backbone == "shufflenet_v2"
        assert dlg.fastpose_epochs == 25
        dlg.epochs_spin.setValue(33)
        assert dlg.fastpose_preset == "custom"
        dlg.configFileLineEdit.setText(str(lm_dir))
        fp_cfg = dlg.get_training_config()
        assert fp_cfg["backend"] == "fast_pose"
        assert fp_cfg["epochs"] == 33

        studio_signals: List[str] = []
        dlg.open_fastpose_studio_requested.connect(studio_signals.append)
        dlg.fastpose_studio_btn.click()
        assert studio_signals == [str(lm_dir)]

        dlg.radio_btn_behavior_classifier.setChecked(True)
        dlg.configFileLineEdit.setText(str(beh_dir))
        assert dlg.get_training_config()["backend"] == "behavior_classifier"

        dlg.radio_btn_tcn_behavior.setChecked(True)
        dlg.configFileLineEdit.setText(str(tcn_yaml))
        assert dlg.get_training_config()["backend"] == "tcn_behavior"

        dlg.radio_btn_polygon_classifier.setChecked(True)
        dlg.configFileLineEdit.setText(str(poly_csv))
        assert dlg.get_training_config()["backend"] == "polygon_classifier"
    finally:
        dlg.close()

    # 2. TrainingWizard Tab 3 (Pose & Behavior), cards, validation, review, and mixin dispatch
    wiz = TrainingWizard(dataset_path=str(lm_dir), initial_backend="fast_pose")
    try:
        assert wiz.select_dataset_page.get_dataset_type() == "pose_behavior"
        assert wiz.select_dataset_page.isComplete() is True
        assert wiz.select_backend_page.get_backend() == "fast_pose"
        assert wiz.select_backend_page.validatePage() is True
        wiz.configure_params_page.initializePage()
        assert (
            wiz.configure_params_page.stack.currentWidget()
            is wiz.configure_params_page.fastpose_widget
        )
        wiz.summary_page.initializePage()
        assert "Annolid FastPose" in wiz.summary_page.summary_text.toHtml()
    finally:
        wiz.close()

    # 3. End-to-end ProjectWorkflowMixin._on_training_requested dispatches all 4 new backends
    launched: List[Dict[str, Any]] = []

    class _FakeStatusBar:
        def showMessage(self, *_a: Any, **_kw: Any) -> None:
            pass

    class _FakeWin(ProjectWorkflowMixin, TrainingWorkflowMixin):
        def statusBar(self) -> _FakeStatusBar:
            return _FakeStatusBar()

        def tr(self, text: str) -> str:
            return text

        def _launch_monitored_cli_training(self, **kwargs: Any):
            launched.append(kwargs)
            return object()

    win = _FakeWin()
    win._on_training_requested(
        {
            "backend": "fast_pose",
            "dataset_path": str(lm_dir),
            "output_dir": str(tmp_path / "out_fp"),
            "backbone": "resnet18",
            "epochs": 20,
            "batch": 8,
            "open_dashboard": False,
        }
    )
    win._on_training_requested(
        {
            "backend": "behavior_classifier",
            "dataset_path": str(beh_dir),
            "output_dir": str(tmp_path / "out_beh"),
            "feature_backbone": "resnet18",
            "epochs": 5,
            "batch": 2,
            "open_dashboard": False,
        }
    )
    win._on_training_requested(
        {
            "backend": "tcn_behavior",
            "dataset_path": str(tcn_yaml),
            "output_dir": str(tmp_path / "out_tcn"),
            "epochs": 15,
            "open_dashboard": False,
        }
    )
    win._on_training_requested(
        {
            "backend": "polygon_classifier",
            "dataset_path": str(poly_csv),
            "test_csv": str(poly_test_csv),
            "output_dir": str(tmp_path / "out_poly"),
            "model_type": "tcn",
            "epochs": 25,
            "open_dashboard": False,
        }
    )
    assert [item["task"] for item in launched] == [
        "fast_pose",
        "behavior_classifier",
        "tcn_behavior",
        "polygon_classifier",
    ]


def test_residual_risk_hardening_trainers_colab_and_wizard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from annolid.behavior.polygon_classifier_cli import _apply_run_config
    from annolid.colab.models import ColabTrainRequest
    from annolid.colab.packaging import (
        build_remote_train_command,
        package_training_dataset,
    )
    from annolid.engine.models.behavior_classifier import _resolve_device
    from annolid.engine.models.tcn_behavior import _read_config
    from annolid.gui.training_launch import inspect_polygon_classifier_input
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog
    from annolid.gui.widgets.training_dashboard import TrainingRunState

    # 1. Polygon CLI --run-config resolves relative CSV paths & honors CLI overrides
    poly_dir = tmp_path / "poly_proj"
    poly_dir.mkdir()
    (poly_dir / "train_feat.csv").write_text(
        "frame,x0,y0,label\n0,1,2,a\n", encoding="utf-8"
    )
    (poly_dir / "test_feat.csv").write_text(
        "frame,x0,y0,label\n1,1,2,a\n", encoding="utf-8"
    )
    poly_cfg = poly_dir / "run.yaml"
    poly_cfg.write_text(
        "train_csv: train_feat.csv\ntest_csv: test_feat.csv\nnum_epochs: 12\n",
        encoding="utf-8",
    )
    ns = argparse.Namespace(
        run_config=str(poly_cfg),
        train_csv=None,
        test_csv=None,
        train_video=[],
        test_video=[],
        csv_output_dir=None,
        model_type="tcn",
        device=None,
        num_epochs=None,
        batch_size=None,
        learning_rate=None,
        window_size=None,
        hidden_dim=None,
        num_residual_blocks=None,
        kernel_size=None,
        dropout=None,
    )
    merged = _apply_run_config(ns)
    assert Path(merged.train_csv).resolve() == (poly_dir / "train_feat.csv").resolve()
    assert Path(merged.test_csv).resolve() == (poly_dir / "test_feat.csv").resolve()
    assert merged.num_epochs == 12

    # Polygon inspector enforces test_csv when require_test_csv=True, warns when False;
    # FastPose inspector rejects generic polygon CSVs while accepting DeepLabCut CSVs.
    from annolid.gui.training_launch import inspect_fastpose_dataset

    assert inspect_fastpose_dataset(poly_dir / "train_feat.csv").is_valid is False
    dlc_csv = poly_dir / "CollectedData_scorer.csv"
    dlc_csv.write_text(
        "scorer,alice,alice\nbodyparts,nose,nose\ncoords,x,y\nimg0.png,10,20\n",
        encoding="utf-8",
    )
    assert inspect_fastpose_dataset(dlc_csv).is_valid is True
    assert (
        inspect_polygon_classifier_input(
            poly_dir / "train_feat.csv", require_test_csv=True
        ).is_valid
        is False
    )
    assert (
        inspect_polygon_classifier_input(
            poly_dir / "train_feat.csv", require_test_csv=False
        ).is_valid
        is True
    )

    # 2. TCN _read_config resolves relative session CSV paths against YAML parent dir
    tcn_dir = tmp_path / "tcn_proj"
    tcn_dir.mkdir()
    (tcn_dir / "feat.csv").write_text("f0,f1\n0.1,0.2\n", encoding="utf-8")
    (tcn_dir / "lbl.csv").write_text("bg,groom\n1,0\n", encoding="utf-8")
    tcn_yaml = tcn_dir / "tcn.yaml"
    tcn_yaml.write_text(
        "sessions:\n  - id: s1\n    split: train\n    features: feat.csv\n    labels: lbl.csv\n",
        encoding="utf-8",
    )
    parsed_tcn = _read_config(tcn_yaml)
    assert parsed_tcn.sessions[0].features == (tcn_dir / "feat.csv").resolve()
    assert parsed_tcn.sessions[0].labels == (tcn_dir / "lbl.csv").resolve()

    # 3. Behavior classifier _resolve_device handles "auto" and "cpu" safely
    torch = pytest.importorskip("torch")
    assert _resolve_device("cpu") == torch.device("cpu")
    assert _resolve_device("auto").type in {"cuda", "mps", "cpu"}

    # 4. Colab: directory-only models ignore stray data.yaml; FastPose avoids duplicate --input-size
    beh_dir = tmp_path / "beh_with_stray_yaml"
    (beh_dir / "walk").mkdir(parents=True)
    (beh_dir / "walk" / "a.mp4").write_bytes(b"mp4")
    (beh_dir / "data.yaml").write_text("train: .\n", encoding="utf-8")
    beh_bundle = package_training_dataset(
        beh_dir,
        model="behavior_classifier",
        staging_dir=tmp_path / "stage_beh",
        allowed_read_roots=[tmp_path],
    )
    assert beh_bundle.dataset_entry == "dataset"

    fp_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="fast_pose",
            dataset_path="x",
            epochs=20,
            batch=8,
            imgsz=640,
            extra_args=("--input-size", "192x320"),
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="dataset",
    )
    assert fp_cmd.count("--input-size") == 1
    assert "192x320" in fp_cmd

    # 5. ColabStudioDialog clears stale Extra CLI Args & weights across prefills
    _ensure_qapp()
    colab_dlg = ColabStudioDialog(auto_refresh_account=False)
    try:
        colab_dlg.prefill_training_config(
            {
                "backend": "fast_pose",
                "dataset_path": str(poly_dir),
                "backbone": "resnet18",
                "pretrained": True,
            }
        )
        assert "--backbone resnet18" in colab_dlg.train_extra_args_edit.text()
        assert colab_dlg.train_weights_combo.currentText() == ""

        colab_dlg.prefill_training_config(
            {
                "backend": "yolo",
                "dataset_path": str(poly_dir),
                "model": "yolo11n-seg.pt",
            }
        )
        assert colab_dlg.train_extra_args_edit.text() == ""
        assert colab_dlg.train_weights_combo.currentText() == "yolo11n-seg.pt"
    finally:
        colab_dlg.close()

    # 6. TrainingWizard auto-selects detected Tab 3 backend, blocks YOLO on Tab 3 non-YOLO,
    #    and blocks Polygon CSV without Test CSV on ConfigureParametersPage.validatePage()
    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warnings.append((title, text)),
    )
    wiz = TrainingWizard()
    try:
        wiz.select_dataset_page.source_tabs.setCurrentIndex(3)
        wiz.select_dataset_page.general_picker.setPath(str(poly_dir / "train_feat.csv"))
        wiz.select_backend_page.initializePage()
        assert wiz.select_backend_page.get_backend() == "polygon_classifier"

        # Switching manually to YOLO on a polygon CSV must be blocked
        wiz.select_backend_page.set_backend("yolo")
        assert wiz.select_backend_page.validatePage() is False

        # Switching back to polygon_classifier passes Page 2, fails Page 3 until Test CSV is set
        wiz.select_backend_page.set_backend("polygon_classifier")
        assert wiz.select_backend_page.validatePage() is True
        wiz.configure_params_page.initializePage()
        assert wiz.configure_params_page.validatePage() is False
        wiz.configure_params_page.polygon_test_csv_edit.setText(
            str(poly_dir / "test_feat.csv")
        )
        assert wiz.configure_params_page.validatePage() is True
    finally:
        wiz.close()

    # 7. TrainingDashboard finds FastPose root best.pt and routes Run Inference to FastPose Studio
    fp_run_dir = tmp_path / "fp_dash_run"
    fp_run_dir.mkdir()
    fp_ckpt = fp_run_dir / "best.pt"
    fp_ckpt.write_bytes(b"pt")

    studio_calls: List[tuple[str, str]] = []

    class _FakeHostWindow(QtWidgets.QMainWindow):
        def open_fastpose_studio(
            self,
            *,
            initial_tab: str = "train",
            initial_data_source: str | None = None,
            initial_weights: str | None = None,
        ) -> None:
            studio_calls.append((initial_tab, str(initial_weights or "")))

    host = _FakeHostWindow()
    dash = TrainingDashboardWidget(parent=host)
    try:
        st = TrainingRunState(
            run_dir=fp_run_dir,
            task="fast_pose",
            model="fastpose_resnet18_small",
            status="finished",
            started_at=0.0,
        )
        key = str(fp_run_dir.resolve())
        dash._runs[key] = st
        dash._selected_run_key = key
        assert dash._find_run_checkpoint(st) == fp_ckpt
        dash._run_inference_for_selected_run()
        assert studio_calls == [("infer", str(fp_ckpt))]
    finally:
        dash.close()
        dash.deleteLater()
        host.close()


def test_behavior_polygon_colab_and_dashboard_end_to_end_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end offline tests for BehaviorDataset/trainer, Polygon CLI/predict, Colab test-csv & monitor, and Dashboard routing."""
    import argparse
    import csv
    import json
    import sys
    import zipfile

    import cv2
    import numpy as np
    from qtpy import QtWidgets

    torch = pytest.importorskip("torch")
    pytest.importorskip("pandas")

    from annolid.behavior.data_loading.datasets import BehaviorDataset
    from annolid.behavior.polygon_classifier_cli import _apply_run_config
    from annolid.behavior.polygon_classifier_workflow import (
        build_polygon_feature_dataset,
        train_polygon_classifier,
    )
    from annolid.colab.models import ColabPredictRequest, ColabTrainRequest
    from annolid.colab.monitor import load_metrics_from_results_csv
    from annolid.colab.packaging import (
        build_remote_predict_command,
        build_remote_train_command,
        package_training_dataset,
    )
    from annolid.engine.models.behavior_classifier import BehaviorClassifierPlugin
    from annolid.engine.models.polygon_classifier import PolygonClassifierPlugin
    from annolid.gui.training_launch import inspect_behavior_video_folder
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog
    from annolid.gui.widgets.training_dashboard import (
        TrainingDashboardWidget,
        TrainingRunState,
    )
    from annolid.services.training_monitor import inspect_run_dir

    def _write_tiny_mp4(path: Path, frames: int = 4) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, 10.0, (16, 16))
        assert writer.isOpened()
        for idx in range(frames):
            frame = np.full((16, 16, 3), 40 * (idx + 1), dtype=np.uint8)
            writer.write(frame)
        writer.release()

    # 1a. BehaviorDataset supports BOTH class-subfolder clips and paired video+CSV without dropping 20%
    cls_root = tmp_path / "beh_subfolders"
    _write_tiny_mp4(cls_root / "groom" / "g1.mp4")
    _write_tiny_mp4(cls_root / "groom" / "g2.mp4")
    _write_tiny_mp4(cls_root / "rear" / "r1.mp4")
    _write_tiny_mp4(cls_root / "rear" / "r2.mp4")

    beh_insp = inspect_behavior_video_folder(cls_root)
    assert beh_insp.is_valid is True
    assert beh_insp.format_kind == "video_folder"
    assert beh_insp.train_items == 4

    ds_cls = BehaviorDataset(str(cls_root), num_frames=2, split="all", val_ratio=0.0)
    assert len(ds_cls) == 4
    sample_x, _sample_y, _sample_p = ds_cls[0]
    assert sample_x.shape[0] == 2

    paired_root = tmp_path / "beh_paired"
    _write_tiny_mp4(paired_root / "trial.mp4", frames=6)
    (paired_root / "trial.csv").write_text(
        "Trial time,Behavior\n0.0,groom\n0.2,rear\n", encoding="utf-8"
    )
    paired_insp = inspect_behavior_video_folder(paired_root)
    assert paired_insp.is_valid is True
    assert paired_insp.format_kind == "video_csv_pairs"
    assert paired_insp.train_items == 1
    ds_paired = BehaviorDataset(
        str(paired_root), num_frames=2, fps=10, split="all", val_ratio=0.0
    )
    assert len(ds_paired) == 2

    # 1b. BehaviorClassifierPlugin.train() honors --run-config AND runs cleanly with tensorboard absent
    class _TinyVideoNet(torch.nn.Module):
        def __init__(self, num_classes: int) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(3, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, C, H, W)
            pooled = x.mean(dim=(1, 3, 4))
            return self.fc(pooled)

    beh_cfg_dir = tmp_path / "beh_run_cfg"
    beh_cfg_dir.mkdir()
    beh_yaml = beh_cfg_dir / "run_config.yaml"
    beh_yaml.write_text(
        f"video_folder: {cls_root}\n"
        "feature_backbone: resnet18\n"
        "epochs: 1\n"
        "batch_size: 2\n"
        "validation_split: 0.25\n"
        "checkpoint_dir: out_run\n"
        "device: cpu\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "annolid.behavior.pipeline.build_classifier",
        lambda *, num_classes, device, **_kw: _TinyVideoNet(int(num_classes)).to(
            device
        ),
    )
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", None)
    beh_plugin = BehaviorClassifierPlugin()
    beh_parser = argparse.ArgumentParser()
    beh_plugin.add_train_args(beh_parser)
    beh_args = beh_parser.parse_args(["--run-config", str(beh_yaml)])
    assert beh_plugin.train(beh_args) == 0

    beh_out = beh_cfg_dir / "out_run"
    assert (beh_out / "train_config.json").is_file()
    assert (beh_out / "training_log.csv").is_file()
    assert (beh_out / "best_model.pth").is_file()
    beh_disc = inspect_run_dir(beh_out)
    assert beh_disc.task == "behavior_classifier"
    assert beh_disc.results_csv == (beh_out / "training_log.csv").resolve()
    assert any(p.name == "best_model.pth" for p in beh_disc.checkpoints)

    # 2. PolygonClassifierPlugin honors model_type in --run-config, writes direct run_dir + live CSV, and predicts
    poly_src_train = tmp_path / "poly_src" / "train" / "vid_a"
    poly_src_test = tmp_path / "poly_src" / "test" / "vid_b"
    poly_src_train.mkdir(parents=True)
    poly_src_test.mkdir(parents=True)
    for idx in range(6):
        lbl = "attack" if idx % 2 == 0 else "groom"
        payload = {
            "version": "5.0.0",
            "flags": {"attack": lbl == "attack", "groom": lbl == "groom"},
            "shapes": [
                {
                    "label": "intruder",
                    "shape_type": "polygon",
                    "points": [[0, 0], [10 + idx, 0], [10 + idx, 10], [0, 10]],
                },
                {
                    "label": "resident",
                    "shape_type": "polygon",
                    "points": [[20, 20], [30, 20], [30, 30], [20, 30]],
                },
            ],
            "imagePath": f"frame_{idx:06d}.png",
            "imageHeight": 40,
            "imageWidth": 40,
        }
        (poly_src_train / f"frame_{idx:06d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )
        (poly_src_test / f"frame_{idx:06d}.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    ds_out = build_polygon_feature_dataset(
        train_folder=tmp_path / "poly_src" / "train",
        test_folder=tmp_path / "poly_src" / "test",
        output_folder=tmp_path / "poly_csvs",
        num_points=4,
    )
    train_csv = Path(ds_out.train_csv)
    test_csv = Path(ds_out.test_csv)

    poly_cfg = tmp_path / "poly_convnet.yaml"
    poly_cfg.write_text(
        f"train_csv: {train_csv.name}\ntest_csv: {test_csv.name}\nmodel_type: convnet\n",
        encoding="utf-8",
    )
    poly_plugin = PolygonClassifierPlugin()
    poly_parser = argparse.ArgumentParser()
    poly_plugin.add_train_args(poly_parser)
    parsed_poly = poly_parser.parse_args(["--run-config", str(poly_cfg)])
    merged_poly = _apply_run_config(parsed_poly)
    assert merged_poly.model_type == "convnet"

    poly_run_dir = tmp_path / "poly_direct_run"
    poly_outcome = train_polygon_classifier(
        train_csv=train_csv,
        test_csv=test_csv,
        output_dir=poly_run_dir,
        model_type="tcn",
        num_epochs=1,
        batch_size=2,
        window_size=4,
        hidden_dim=8,
        num_residual_blocks=1,
        kernel_size=3,
        dropout=0.0,
        device="cpu",
        use_output_dir_directly=True,
    )
    assert Path(poly_outcome.run_dir).resolve() == poly_run_dir.resolve()
    assert (poly_run_dir / "train_config.json").is_file()
    assert (poly_run_dir / "training_log.csv").is_file()
    assert (poly_run_dir / "polygon_tcn_classifier_best.pt").is_file()
    poly_disc = inspect_run_dir(poly_run_dir)
    assert poly_disc.task == "polygon_classifier"
    assert poly_disc.results_csv == (poly_run_dir / "training_log.csv").resolve()
    assert any(
        p.name == "polygon_tcn_classifier_best.pt" for p in poly_disc.checkpoints
    )

    # Polygon predict CLI works end-to-end
    pred_parser = argparse.ArgumentParser()
    poly_plugin.add_predict_args(pred_parser)
    pred_out_csv = tmp_path / "poly_preds.csv"
    pred_args = pred_parser.parse_args(
        [
            "--input",
            str(test_csv),
            "--checkpoint-path",
            str(poly_outcome.checkpoint_path),
            "--output-csv",
            str(pred_out_csv),
            "--device",
            "cpu",
        ]
    )
    assert poly_plugin.predict(pred_args) == 0
    assert pred_out_csv.is_file()

    # 3. Colab packages polygon --test-csv safely (with allowed_read_roots), rewrites remote flags,
    #    supports predict polygon_classifier, replays training_log.csv, and guards predict shlex.split
    poly_bundle = package_training_dataset(
        train_csv,
        model="polygon_classifier",
        staging_dir=tmp_path / "stage_poly",
        extra_args=("--test-csv", str(test_csv), "--model-type", "convnet"),
        allowed_read_roots=[tmp_path],
    )
    assert poly_bundle.extra_dataset_entry == f"dataset/test_{test_csv.name}"
    with zipfile.ZipFile(poly_bundle.archive_path, "r") as zf:
        assert poly_bundle.extra_dataset_entry in zf.namelist()
    poly_remote_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="polygon_classifier",
            dataset_path=str(train_csv),
            epochs=5,
            extra_args=("--test-csv", str(test_csv), "--model-type", "convnet"),
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry=poly_bundle.dataset_entry,
        extra_dataset_entry=poly_bundle.extra_dataset_entry,
    )
    assert f"/content/in/{poly_bundle.extra_dataset_entry}" in poly_remote_cmd
    assert str(test_csv) not in poly_remote_cmd
    assert "--no-run-subdir" in poly_remote_cmd
    assert "--model-type" in poly_remote_cmd

    allowed_only_dir = tmp_path / "allowed_only_train"
    allowed_only_dir.mkdir()
    allowed_train_csv = allowed_only_dir / "train.csv"
    allowed_train_csv.write_text(
        train_csv.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(PermissionError):
        package_training_dataset(
            allowed_train_csv,
            model="polygon_classifier",
            staging_dir=tmp_path / "stage_poly_denied",
            extra_args=("--test-csv", str(test_csv)),
            allowed_read_roots=[allowed_only_dir],
        )

    poly_pred_cmd = build_remote_predict_command(
        ColabPredictRequest(
            model="polygon_classifier",
            source_path="features.csv",
            weights="weights/best.pt",
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        source_entry="source/features.csv",
        weights_entry="weights/best.pt",
    )
    assert poly_pred_cmd[:3] == ["annolid-run", "predict", "polygon_classifier"]
    assert "--input" in poly_pred_cmd
    assert "--checkpoint-path" in poly_pred_cmd
    assert "--output-csv" in poly_pred_cmd

    # Colab monitor replays training_log.csv and handles iteration rows safely
    iter_csv = tmp_path / "iter_out" / "training_log.csv"
    iter_csv.parent.mkdir(parents=True)
    with iter_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["iteration", "train_loss", "val_loss"])
        w.writeheader()
        w.writerow({"iteration": 10, "train_loss": 0.85, "val_loss": 0.90})
        w.writerow({"iteration": 20, "train_loss": 0.42, "val_loss": 0.50})
    pts = load_metrics_from_results_csv(iter_csv)
    assert len(pts) == 2
    assert pts[-1].step == 20
    assert pts[-1].train_loss == pytest.approx(0.42)

    _ensure_qapp()
    warn_msgs: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warn_msgs.append((title, text)),
    )
    colab_dlg = ColabStudioDialog(auto_refresh_account=False)
    try:
        colab_dlg._populate_monitor_outputs(str(iter_csv.parent))
        assert len(colab_dlg._monitor_parser.state.history) == 2
        colab_dlg.predict_source_edit.setText(str(test_csv))
        colab_dlg.predict_extra_args_edit.setText('--broken "unclosed')
        colab_dlg._start_predict_job(force_notebook=True)
        assert any("Extra CLI Args" in t for t, _ in warn_msgs)
    finally:
        colab_dlg.close()

    # 4. TrainingDashboard finds polygon checkpoint -> Polygon Workbench, and shows CLI hint for TCN
    wb_calls: List[tuple[str, str]] = []
    info_msgs: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda _p, title, text, *_a, **_kw: info_msgs.append((title, text)),
    )

    class _FakeHostWin(QtWidgets.QMainWindow):
        def open_polygon_classifier_workbench(
            self,
            *,
            initial_tab: str | None = None,
            initial_checkpoint: str | None = None,
        ) -> None:
            wb_calls.append((str(initial_tab or ""), str(initial_checkpoint or "")))

    host2 = _FakeHostWin()
    dash2 = TrainingDashboardWidget(parent=host2)
    try:
        st_poly = TrainingRunState(
            run_dir=poly_run_dir,
            task="polygon_classifier",
            model="polygon_tcn",
            status="finished",
            started_at=0.0,
        )
        key_poly = str(poly_run_dir.resolve())
        dash2._runs[key_poly] = st_poly
        dash2._selected_run_key = key_poly
        found_poly = dash2._find_run_checkpoint(st_poly)
        assert found_poly == (poly_run_dir / "polygon_tcn_classifier_best.pt")
        dash2._run_inference_for_selected_run()
        assert wb_calls == [("inference", str(found_poly))]

        tcn_run_dir = tmp_path / "tcn_dash_run"
        tcn_run_dir.mkdir()
        tcn_ckpt = tcn_run_dir / "best_model.pt"
        tcn_ckpt.write_bytes(b"pt")
        st_tcn = TrainingRunState(
            run_dir=tcn_run_dir,
            task="tcn_behavior",
            model="tcn_behavior",
            status="finished",
            started_at=0.0,
        )
        key_tcn = str(tcn_run_dir.resolve())
        dash2._runs[key_tcn] = st_tcn
        dash2._selected_run_key = key_tcn
        dash2._run_inference_for_selected_run()
        assert any("annolid-run predict tcn_behavior" in txt for _, txt in info_msgs)
    finally:
        dash2.close()
        dash2.deleteLater()
        host2.close()
