"""Tests for YOLO training manager, GUI converter dialogs, wizards, dashboard, and Colab integration."""

from __future__ import annotations


import os

from pathlib import Path


from types import SimpleNamespace

from typing import Any, Dict, List

import zipfile


from PIL import Image

import pytest

from qtpy import QtCore, QtWidgets

import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_QAPP = None


def _ensure_qapp() -> QtWidgets.QApplication:
    global _QAPP
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    _QAPP = app
    return _QAPP


def _make_minimal_yolo_dataset(root: Path, *, task: str = "detect") -> Path:
    (root / "images" / "train").mkdir(parents=True, exist_ok=True)
    (root / "images" / "val").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (root / "labels" / "val").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color=(80, 90, 100)).save(
        root / "images" / "train" / "vidA_0.png"
    )
    Image.new("RGB", (32, 32), color=(80, 90, 100)).save(
        root / "images" / "val" / "vidB_1.png"
    )
    if task == "obb":
        label_line = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
    elif task == "pose":
        label_line = "0 0.5 0.5 0.4 0.4 0.4 0.4 2 0.6 0.6 2\n"
    elif task == "seg":
        label_line = "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\n"
    else:
        label_line = "0 0.5 0.5 0.4 0.4\n"
    (root / "labels" / "train" / "vidA_0.txt").write_text(label_line, encoding="utf-8")
    (root / "labels" / "val" / "vidB_1.txt").write_text(label_line, encoding="utf-8")
    cfg: Dict[str, Any] = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": {0: "mouse"},
    }
    if task == "pose":
        cfg["kpt_shape"] = [2, 3]
        cfg["flip_idx"] = [1, 0]
    data_yaml = root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return data_yaml


def test_yolo_training_manager_cancel_order_detect_task_and_bundle_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from annolid.gui.yolo_training_manager import (
        YOLOTrainingManager,
        _TrainingCancelled,
    )

    win = QtWidgets.QMainWindow()
    mgr = YOLOTrainingManager(win)
    try:
        # _infer_expected_task preserves "detect" for detection weights
        assert mgr._infer_expected_task("yolo11n.pt", model_path=None) == "detect"
        assert mgr._infer_expected_task("yolo11n-seg.pt", model_path=None) == "seg"
        assert mgr._infer_expected_task("yolo11n-pose.pt", model_path=None) == "pose"

        # Pre-start cancellation ("Stopped" / _TrainingCancelled) never shows fake
        # success dialog, and cancelled=True leaves info_box untouched
        events: List[str] = []
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "information",
            lambda *_a, **_kw: events.append("info_box"),
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "warning",
            lambda *_a, **_kw: events.append("warn_box"),
        )
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "critical",
            lambda *_a, **_kw: events.append("crit_box"),
        )

        mgr._handle_finished_ui("Stopped", cancelled=True)
        assert events == []
        mgr._handle_finished_ui(_TrainingCancelled("cancelled"), cancelled=True)
        assert events == []

        # Verify _TrainingCancelled is a distinct exception
        assert issubclass(_TrainingCancelled, Exception)

        # cleanup resets _training_running
        mgr._training_running = True
        mgr.cleanup()
        assert mgr._training_running is False
    finally:
        mgr.cleanup()
        win.close()


def test_gui_converter_dialog_wizard_colab_inference_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from annolid.gui.controllers.training_wizard_controller import (
        TrainingWizardController,
    )
    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
    from annolid.gui.model_manager import AIModelManager
    from annolid.gui.models_registry import ModelConfig, is_realtime_compatible_model
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog
    from annolid.gui.widgets.convert_labelme2yolo import YOLOConverterWorker
    from annolid.gui.widgets.inference_wizard import InferenceWorker, SelectVideosPage
    from annolid.gui.widgets.train_model_dialog import TrainModelDialog
    from annolid.gui.widgets.training_wizard import TrainingWizard
    from annolid.gui.widgets.training_wizard_common import YOLO_TASKS

    warnings: List[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, text, *_a, **_kw: warnings.append((title, text)),
    )

    # 1. YOLO_TASKS includes OBB & Classification from shared catalog
    assert "Oriented Detection" in YOLO_TASKS
    assert YOLO_TASKS["Oriented Detection"] == "-obb"
    assert "Classification" in YOLO_TASKS
    assert YOLO_TASKS["Classification"] == "-cls"

    # 2. YOLOConverterWorker reports failure (not fake success) on empty folder
    empty_dir = tmp_path / "empty_lm"
    empty_dir.mkdir()
    worker = YOLOConverterWorker(str(empty_dir), val_size=0.2, test_size=0.0)
    done_results: List[tuple[bool, str]] = []
    worker.conversion_done.connect(lambda ok, msg: done_results.append((ok, msg)))
    worker.run()
    assert done_results and done_results[0][0] is False
    assert worker.had_error is True

    # 3. TrainModelDialog rejects invalid YOLO dataset in accept() & enables resume for local base weight
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("not_a_yolo_cfg: true\n", encoding="utf-8")
    local_pt = tmp_path / "local_last.pt"
    local_pt.write_bytes(b"pt")

    dlg = TrainModelDialog()
    try:
        dlg.radio_btn_yolo.setChecked(True)
        dlg.configFileLineEdit.setText(str(bad_yaml))
        dlg.accept()
        assert dlg.result() == QtWidgets.QDialog.Rejected
        assert any("Invalid YOLO" in t for t, _ in warnings)

        # Resume checkbox enables when local yolo_model_file is selected
        dlg.yolo_model_file = str(local_pt)
        dlg._update_yolo_resume_enabled()
        assert dlg.yolo_resume_checkbox.isEnabled() is True
    finally:
        dlg.close()

    # 4. TrainingWizard: 3-way cache combo, initial_weights preset protection, jsonl export handling
    valid_yaml = _make_minimal_yolo_dataset(tmp_path / "wiz_ds", task="detect")
    wiz = TrainingWizard(
        dataset_path=str(valid_yaml),
        initial_backend="yolo",
        initial_weights=str(local_pt),
    )
    try:
        wiz.configure_params_page.initializePage()
        assert (
            wiz.configure_params_page.yolo_train_preset_combo.currentData()
            == "small_dataset"
        )
        disk_idx = wiz.configure_params_page.yolo_cache_combo.findData("disk")
        assert disk_idx >= 0
        wiz.configure_params_page.yolo_cache_combo.setCurrentIndex(disk_idx)
        cfg = wiz.get_training_config()
        assert cfg["cache"] == "disk"

        # jsonl export without data.yaml does NOT put .jsonl into yolo_picker
        jsonl_dir = tmp_path / "jsonl_export"
        jsonl_dir.mkdir()
        (jsonl_dir / "dataset_index.jsonl").write_text("{}\n", encoding="utf-8")
        prev_path = wiz.select_dataset_page.yolo_picker.path()
        wiz.select_dataset_page._on_dataset_export_complete(jsonl_dir, "jsonl")
        assert wiz.select_dataset_page.yolo_picker.path() == prev_path
        assert "JSONL" in wiz.select_dataset_page.info_warnings.text()
    finally:
        wiz.close()

    # 5. TrainingWizardController warns on unknown backend instead of launching MaskRCNN
    mask_called: List[bool] = []

    class _FakeCtrlWin:
        def _start_maskrcnn_training_from_wizard(self, _cfg: dict) -> bool:
            mask_called.append(True)
            return True

    ctrl = TrainingWizardController(_FakeCtrlWin())
    ctrl.on_training_requested({"backend": "nonexistent_backend"})
    assert mask_called == []
    assert any("Unsupported Backend" in t for t, _ in warnings)

    # 6. WorkflowActionsMixin._show_training_dashboard_for_training honors open_dashboard=False
    dash_opened: List[bool] = []

    class _FakeDashWin(WorkflowActionsMixin):
        def open_training_dashboard(self, **_kw: Any):
            dash_opened.append(True)
            return SimpleNamespace(
                dashboard=SimpleNamespace(_on_training_started=lambda _p: None)
            )

    dwin = _FakeDashWin()
    dwin._show_training_dashboard_for_training({"open_dashboard": False})
    assert dash_opened == []

    # 7. ColabStudioDialog.prefill_training_config reads preset_key, avoids duplicating
    # preset defaults, and forwards custom YOLO hyperparams + --override flags
    colab_dlg = ColabStudioDialog(auto_refresh_account=False)
    try:
        colab_dlg.prefill_training_config(
            {
                "backend": "yolo",
                "dataset_path": str(valid_yaml),
                "model": "yolo11s-seg.pt",
                "preset_key": "small_dataset",
                "lr0": 0.005,
                "lrf": 0.05,
                "patience": 25,
                "freeze": 5,
                "optimizer": "SGD",
                "cos_lr": True,
                "cache": "disk",
                "close_mosaic": 5,
                "resume": True,
                "plots": False,
            }
        )
        assert colab_dlg.train_preset_combo.currentData() == "small_dataset"
        assert colab_dlg.train_plots_check.isChecked() is False
        extra = colab_dlg.train_extra_args_edit.text()
        assert "--lr0 0.005" in extra
        assert "--patience 25" in extra
        assert "--freeze 5" in extra
        assert "--optimizer SGD" in extra
        assert "--cache disk" in extra
        assert "--override lrf=0.05" in extra
        assert "--override close_mosaic=5" in extra
        assert "--resume" in extra
        # cos_lr=True matches small_dataset preset default so it is not duplicated
        assert "--cos-lr" not in extra
    finally:
        colab_dlg.close()

    # 8. InferenceWizard single-frame (0, 0) segment, EOF end_frame=None & supported tracker map
    vid_page = SelectVideosPage()
    try:
        assert vid_page.end_frame_spin.minimum() == -1
        assert vid_page.end_frame_spin.value() == -1
    finally:
        vid_page.close()

    assert "OC-SORT" not in InferenceWorker._TRACKER_MAP
    w_single = InferenceWorker({"segment": (0, 0)})
    assert w_single._resolve_segment(100) == (0, 0)
    w_end = InferenceWorker({"segment": (10, -1)})
    assert w_end._resolve_segment(100) == (10, None)

    # 9. Model registry & AIModelManager custom YOLO metadata + realtime compatibility
    custom_cfg = ModelConfig(
        display_name="Custom YOLO (best.pt)",
        identifier="custom_yolo_best",
        weight_file=str(local_pt),
        family="yolo",
        requires_seed_shapes=False,
        task="seg",
    )
    assert is_realtime_compatible_model(custom_cfg) is True

    settings = QtCore.QSettings(
        str(tmp_path / "mgr_settings.ini"), QtCore.QSettings.IniFormat
    )
    parent = QtWidgets.QWidget()
    combo = QtWidgets.QComboBox(parent)
    ai_mgr = AIModelManager(
        parent=parent,
        combo=combo,
        settings=settings,
        base_config={"ai": {}},
        canvas_getter=lambda: None,
    )
    ai_mgr.initialize()
    changed_signals: List[bool] = []
    ai_mgr.custom_models_changed.connect(lambda: changed_signals.append(True))
    added = ai_mgr.select_or_add_custom_model(local_pt)
    assert added is not None
    assert changed_signals == [True]
    matched_cfg = next(
        c for c in ai_mgr._custom_model_configs if c.display_name == added
    )
    assert matched_cfg.family == "yolo"
    assert matched_cfg.requires_seed_shapes is False
    parent.close()


def test_yolo_gui_registry_wizards_dashboard_and_colab_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_qapp()
    from annolid.colab.models import ColabTrainRequest
    from annolid.colab.packaging import build_remote_train_command
    from annolid.gui.models_registry import (
        ModelConfig,
        is_realtime_compatible_model,
        validate_model_registry_entries,
    )
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog
    from annolid.gui.widgets.dataset_wizard import DatasetExportWizard
    from annolid.gui.widgets.inference_wizard import InferenceWizard
    from annolid.gui.widgets.train_model_dialog import TrainModelDialog
    from annolid.gui.widgets.training_dashboard import TrainingDashboardWidget
    from annolid.gui.widgets.training_wizard import TrainingWizard

    # 1. is_realtime_compatible_model avoids description false-positives & validate_model_registry_entries catches exact dups
    non_yolo_with_yolo_desc = ModelConfig(
        display_name="Cutie VOS",
        identifier="cutie_desc_test",
        weight_file="cutie-base-mega.pth",
        family="cutie",
        description="Faster than YOLO for dense mask tracking.",
    )
    assert is_realtime_compatible_model(non_yolo_with_yolo_desc) is False

    zoo_yolo = ModelConfig(
        display_name="Model Zoo: Mouse Detector",
        identifier=str(tmp_path / "zoo_mouse.pt"),
        weight_file=str(tmp_path / "zoo_mouse.pt"),
        family="yolo",
    )
    assert is_realtime_compatible_model(zoo_yolo) is True

    valid, errs, _warns = validate_model_registry_entries([zoo_yolo, zoo_yolo])
    assert valid is False
    assert any("Duplicate model identifier" in e for e in errs)

    # 2. TrainingDashboardWidget.cleanup() disconnects managers so subsequent signals don't restart _timer
    class _FakeMgr(QtCore.QObject):
        training_started = QtCore.Signal(object)
        training_finished = QtCore.Signal(object)

    dash = TrainingDashboardWidget()
    mgr = _FakeMgr()
    try:
        dash.register_training_manager(mgr)
        dash.cleanup()
        mgr.training_started.emit(
            {"task": "yolo", "model": "yolo11n", "run_dir": str(tmp_path / "run_after")}
        )
        assert dash._timer.isActive() is False
        assert str((tmp_path / "run_after").resolve()) not in dash._runs
    finally:
        dash.close()

    # 3. DatasetExportWizard commit page on Page 3 & 3-way split normalization sums to 1.00
    ds_wiz = DatasetExportWizard()
    try:
        assert ds_wiz.configure_split_page.isCommitPage() is True
        assert ds_wiz.export_progress_page.isCommitPage() is False
        ds_wiz.configure_split_page.train_spin.setValue(1.0)
        ds_wiz.configure_split_page.val_spin.setValue(1.0)
        ds_wiz.configure_split_page.test_spin.setValue(1.0)
        ds_wiz.configure_split_page._normalize_splits()
        total = (
            ds_wiz.configure_split_page.train_spin.value()
            + ds_wiz.configure_split_page.val_spin.value()
            + ds_wiz.configure_split_page.test_spin.value()
        )
        assert round(total, 2) == 1.0
        ds_wiz.configure_split_page.output_edit.setText(str(tmp_path / "export_out"))
        assert ds_wiz.configure_split_page.isComplete() is True
    finally:
        ds_wiz.close()

    # 4. InferenceWizard commit page on Page 3, YOLO tracker filter, empty folder/reversed segment checks,
    #    pre-start cancellation guard, and failed-run UI status
    inf_wiz = InferenceWizard(recent_models=[])
    try:
        assert inf_wiz.configure_page.isCommitPage() is True
        assert inf_wiz.progress_page.isCommitPage() is False

        inf_wiz.configure_page.initializePage()
        tracker_items = [
            inf_wiz.configure_page.tracker_combo.itemText(i)
            for i in range(inf_wiz.configure_page.tracker_combo.count())
        ]
        assert "CUTIE (Segmentation)" not in tracker_items
        assert tracker_items == ["ByteTrack", "BoT-SORT"]

        empty_vid_dir = tmp_path / "empty_vids"
        empty_vid_dir.mkdir()
        inf_wiz.select_videos_page.folder_radio.setChecked(True)
        inf_wiz.select_videos_page.folder_edit.setText(str(empty_vid_dir))
        assert inf_wiz.select_videos_page.isComplete() is False

        dummy_vid = tmp_path / "demo.mp4"
        dummy_vid.write_bytes(b"mp4")
        inf_wiz.select_videos_page.set_single_video(str(dummy_vid))
        inf_wiz.select_videos_page.full_video_check.setChecked(False)
        inf_wiz.select_videos_page.start_frame_spin.setValue(20)
        inf_wiz.select_videos_page.end_frame_spin.setValue(10)
        assert inf_wiz.select_videos_page.isComplete() is False
        inf_wiz.select_videos_page.end_frame_spin.setValue(25)
        assert inf_wiz.select_videos_page.isComplete() is True

        # Cancel before 200ms pre-start timer fires -> _start_inference is a no-op
        inf_wiz.progress_page._cancelled_before_start = True
        inf_wiz.progress_page._start_inference()
        assert inf_wiz.progress_page._worker is None

        # Error status displayed when all videos fail
        inf_wiz.progress_page._on_worker_finished(
            {
                "total_videos": 1,
                "processed_videos": 0,
                "processed_frames": 0,
                "total_detections": 0,
                "errors": ["boom"],
                "output_dirs": [],
                "stopped": False,
            }
        )
        assert "failed" in inf_wiz.progress_page.current_video_label.text().lower()
    finally:
        inf_wiz.close()

    # 5. TrainingWizard: bare pretrained weight does NOT lock preset; Back/Next resets auto-selected backend
    valid_yaml = _make_minimal_yolo_dataset(tmp_path / "r3_wiz_ds", task="detect")
    wiz_pre = TrainingWizard(
        dataset_path=str(valid_yaml),
        initial_backend="yolo",
        initial_weights="yolo11n-seg.pt",
    )
    try:
        assert wiz_pre.configure_params_page._yolo_weights_locked is False
        wiz_pre.select_backend_page._user_selected_backend = False
        wiz_pre.select_backend_page.set_backend("fast_pose", mark_user=False)
        wiz_pre.select_backend_page.initializePage()
        assert wiz_pre.select_backend_page.get_backend() == "yolo"
    finally:
        wiz_pre.close()

    # 6. TrainModelDialog rejects remote dataset URL & stale hidden trained_model on non-YOLO/RCNN
    warnings_seen: List[str] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _p, title, _text, *_a, **_kw: warnings_seen.append(str(title)),
    )
    tmd = TrainModelDialog()
    try:
        tmd.configFileLineEdit.setText("https://example.com/dataset.yaml")
        tmd.accept()
        assert tmd.result() == QtWidgets.QDialog.Rejected
        assert any("Remote" in w for w in warnings_seen)

        # Resume checked without existing local checkpoint is blocked
        warnings_seen.clear()
        tmd.configFileLineEdit.setText(str(valid_yaml))
        tmd.trained_model = None
        tmd.yolo_model_file = "yolo11n.pt"
        tmd.yolo_resume = True
        tmd.accept()
        assert tmd.result() == QtWidgets.QDialog.Rejected
        assert any("Resume" in w for w in warnings_seen)
    finally:
        tmd.close()

    # 7. Colab build_remote_train_command deduplicates structured flags while keeping multiple --override
    req = ColabTrainRequest(
        model="yolo",
        dataset_path=str(valid_yaml),
        weights="yolo11s-seg.pt",
        epochs=50,
        batch=8,
        imgsz=640,
        plots=True,
        resume=True,
        extra_args=(
            "--resume",
            "--plots",
            "--epochs",
            "10",
            "--override",
            "lrf=0.05",
            "--override",
            "close_mosaic=5",
        ),
    )
    cmd = build_remote_train_command(
        req,
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="data.yaml",
    )
    assert cmd.count("--resume") == 1
    assert cmd.count("--plots") == 1
    assert cmd.count("--epochs") == 1
    assert cmd.count("--override") == 2

    # 8. ColabStudioDialog clears prefilled YOLO extra args and YOLO weights when switching to fast_pose
    cdlg = ColabStudioDialog(auto_refresh_account=False)
    try:
        cdlg.prefill_training_config(
            {
                "backend": "yolo",
                "dataset_path": str(valid_yaml),
                "model": "yolo26n-pose.pt",
                "lr0": 0.005,
                "resume": True,
            }
        )
        assert "--resume" in cdlg.train_extra_args_edit.text()
        fp_idx = cdlg.train_model_combo.findData("fast_pose")
        assert fp_idx >= 0
        cdlg.train_model_combo.setCurrentIndex(fp_idx)
        assert cdlg.train_extra_args_edit.text() == ""
        assert cdlg.train_weights_combo.currentText() == ""
    finally:
        cdlg.close()


def test_yolo_gui_wizards_dashboard_and_colab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui

    from annolid.colab.packaging import (
        _deduplicate_extra_args,
        _package_yolo_yaml_dataset,
    )
    from annolid.gui.model_manager import AIModelManager
    from annolid.gui.models_registry import infer_model_family
    from annolid.gui.widgets.colab_dialog import ColabStudioDialog
    from annolid.gui.widgets.dataset_wizard import ConfigureSplitPage
    from annolid.gui.widgets.inference_wizard import InferenceWizard
    from annolid.gui.widgets.training_dashboard import TrainingDashboardDialog
    from annolid.gui.yolo_training_manager import YOLOTrainingManager

    app = _ensure_qapp()

    # 1. InferenceWizard sets transparent BackgroundPixmap, detects DINO KPSEG .pt & .csv,
    # and closeEvent during active run prompts cleanly without locking up
    kpseg_pt = tmp_path / "dino_kpseg_best.pt"
    kpseg_pt.write_bytes(b"pt")
    wiz_dino = InferenceWizard(model_path=str(kpseg_pt))
    try:
        assert not wiz_dino.pixmap(QtWidgets.QWizard.BackgroundPixmap).isNull()
        assert wiz_dino.select_model_page.get_model_type() == "dino_kpseg"
    finally:
        wiz_dino.close()

    pred_csv = tmp_path / "preds.csv"
    pred_csv.write_text("frame,x,y\n", encoding="utf-8")
    wiz_csv = InferenceWizard(model_path=str(pred_csv))
    try:
        assert wiz_csv.select_model_page.get_model_type() == "predictions"
        wiz_csv.progress_page._running = True
        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *_a, **_kw: QtWidgets.QMessageBox.No,
        )
        ev_no = QtGui.QCloseEvent()
        wiz_csv.closeEvent(ev_no)
        assert not ev_no.isAccepted()
        assert wiz_csv.progress_page.is_running() is True

        monkeypatch.setattr(
            QtWidgets.QMessageBox,
            "question",
            lambda *_a, **_kw: QtWidgets.QMessageBox.Yes,
        )
        ev_yes = QtGui.QCloseEvent()
        wiz_csv.closeEvent(ev_yes)
        assert ev_yes.isAccepted()
        assert wiz_csv.progress_page.is_running() is False
    finally:
        wiz_csv.progress_page._running = False
        wiz_csv.close()

    # 2. YOLOTrainingManager: resume=True reuses checkpoint's run_dir; pre-start stop resets state cleanly
    valid_yaml = _make_minimal_yolo_dataset(tmp_path / "mgr_ds", task="detect")
    orig_run = tmp_path / "runs" / "yolo" / "yolo11n" / "run_001"
    (orig_run / "weights").mkdir(parents=True)
    last_ckpt = orig_run / "weights" / "last.pt"
    last_ckpt.write_bytes(b"pt")

    win = QtWidgets.QMainWindow()
    mgr = YOLOTrainingManager(win)
    started_payloads: List[dict] = []
    finished_payloads: List[dict] = []
    mgr.training_started.connect(started_payloads.append)
    mgr.training_finished.connect(finished_payloads.append)
    try:
        monkeypatch.setattr(mgr, "_confirm_preflight", lambda **_kw: True)
        monkeypatch.setattr(mgr, "_show_start_notification", lambda **_kw: None)
        ok = mgr.start_training(
            yolo_model_file="yolo11n.pt",
            model_path=str(last_ckpt),
            data_config_path=str(valid_yaml),
            epochs=5,
            image_size=640,
            batch_size=2,
            device="cpu",
            plots=False,
            train_overrides=None,
            out_dir=str(tmp_path / "runs"),
            resume=True,
            open_dashboard=False,
        )
        assert ok is True
        assert (
            started_payloads
            and Path(started_payloads[0]["run_dir"]) == orig_run.resolve()
        )
        # Cancel before deferred _start_if_active fires -> must reset _training_running & emit finished
        assert mgr.stop_training() is True
        for _ in range(40):
            app.processEvents()
            if finished_payloads:
                break
        assert finished_payloads and finished_payloads[0]["cancelled"] is True
        assert mgr._training_running is False
    finally:
        mgr.cleanup()
        win.close()

    # 3. TrainingDashboardDialog.reject() invokes dashboard.cleanup() & won't stop unrelated manager
    dash_dlg = TrainingDashboardDialog()
    try:
        stopped_unrelated: List[bool] = []
        unrelated_mgr = SimpleNamespace(
            is_running=lambda: True,
            stop_training=lambda: (stopped_unrelated.append(True) or True),
            active_run_dir=lambda: tmp_path / "other_run",
        )
        dash_dlg.dashboard.register_training_manager(unrelated_mgr)
        exited_proc = SimpleNamespace(poll=lambda: 0)
        sub_dir = tmp_path / "sub_run"
        sub_dir.mkdir()
        dash_dlg.dashboard.register_subprocess_run(
            task="maskrcnn",
            model="m",
            run_dir=sub_dir,
            process=exited_proc,
        )
        dash_dlg.dashboard._stop_selected_training()
        assert stopped_unrelated == []
        dash_dlg.reject()
        assert dash_dlg.dashboard._cleaned_up is True
    finally:
        dash_dlg.close()

    # 4. ColabStudioDialog: fast_pose ignores "custom" preset, non-YOLO clears YOLO weights, reject() stops timers
    cdlg = ColabStudioDialog(auto_refresh_account=False)
    try:
        cdlg.prefill_training_config(
            {
                "backend": "fast_pose",
                "dataset_path": str(valid_yaml),
                "preset_key": "custom",
            }
        )
        assert cdlg.train_preset_combo.currentData() == ""
        assert cdlg.train_weights_combo.currentText() == ""

        cdlg.prefill_inference_config(
            {
                "model_type": "detectron2",
                "source_path": str(pred_csv),
                "output_dir": str(tmp_path / "o1"),
                "classes": "mouse",
            }
        )
        assert cdlg.predict_weights_combo.currentText() == ""
        cdlg.prefill_inference_config(
            {
                "model_type": "detectron2",
                "source_path": str(pred_csv),
            }
        )
        assert cdlg.predict_output_edit.text() == ""
        assert cdlg.predict_classes_edit.text() == ""
        assert cdlg.predict_imgsz_spin.value() == 0

        cdlg._elapsed_timer.start()
        cdlg.reject()
        assert cdlg._closed is True
        assert not cdlg._elapsed_timer.isActive()
    finally:
        cdlg.close()

    # 5. Colab packaging: flat split dir routes .txt labels to labels/train/ and deduplicates negative values
    flat_ds = tmp_path / "flat_yolo"
    (flat_ds / "train").mkdir(parents=True)
    (flat_ds / "train" / "img1.png").write_bytes(b"img")
    (flat_ds / "train" / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    flat_yaml = flat_ds / "data.yaml"
    flat_yaml.write_text(
        "path: .\ntrain: train\nval: missing_val\nnames:\n  0: mouse\n",
        encoding="utf-8",
    )
    archive = tmp_path / "flat.zip"
    _package_yolo_yaml_dataset(flat_yaml, archive)
    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        assert "images/train/img1.png" in names
        assert "labels/train/img1.txt" in names
        cfg_in_zip = yaml.safe_load(zf.read("data.yaml").decode("utf-8"))
        assert "val" not in cfg_in_zip

    deduped = _deduplicate_extra_args(
        ["annolid-run", "train", "yolo", "--batch", "16"],
        ["--batch", "-1", "--patience", "20"],
    )
    assert deduped == ["--patience", "20"]

    # 6. DatasetExportWizard blocks train=0.0; model registry/manager recognizes exported dirs & dino_kpseg
    split_page = ConfigureSplitPage()
    try:
        split_page.output_edit.setText(str(tmp_path / "export_out"))
        split_page.train_spin.setValue(0.0)
        split_page.val_spin.setValue(0.5)
        split_page.test_spin.setValue(0.5)
        assert split_page.isComplete() is False
        assert "Training split" in split_page.split_warning.text()
    finally:
        split_page.close()

    assert infer_model_family("best_openvino_model", "best_openvino_model") == "yolo"
    settings = QtCore.QSettings(
        str(tmp_path / "mgr2_settings.ini"), QtCore.QSettings.IniFormat
    )
    parent = QtWidgets.QWidget()
    combo = QtWidgets.QComboBox(parent)
    ai_mgr = AIModelManager(
        parent=parent,
        combo=combo,
        settings=settings,
        base_config={"ai": {}},
        canvas_getter=lambda: None,
    )
    ai_mgr.initialize()
    added_dino = ai_mgr.select_or_add_custom_model(kpseg_pt)
    assert added_dino is not None
    dino_cfg = next(
        c for c in ai_mgr._custom_model_configs if c.display_name == added_dino
    )
    assert dino_cfg.family == "dino_kpseg"
    assert dino_cfg.requires_seed_shapes is False
    parent.close()
