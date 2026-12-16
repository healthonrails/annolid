"""Offscreen Qt GUI tests for ColabStudioDialog, WorkflowActionsMixin, and Wizard Colab bridges."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy import QtWidgets

from annolid.colab.auth import ColabAuthManager, ColabAuthRequiredError
from annolid.colab.models import ColabJobRecord
from annolid.colab.service import ColabWorkflowService
from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
from annolid.gui.widgets.colab_dialog import ColabSignInDialog, ColabStudioDialog
from annolid.gui.widgets.inference_wizard import InferenceWizard
from annolid.gui.widgets.training_wizard import TrainingWizard


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_colab_studio_dialog_prefill_and_notebook_generation(qapp, tmp_path: Path):
    ds_root = tmp_path / "yolo_ds"
    (ds_root / "images" / "train").mkdir(parents=True)
    (ds_root / "images" / "train" / "f1.jpg").write_bytes(b"img")
    data_yaml = ds_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(ds_root),
                "train": "images/train",
                "val": "images/train",
                "names": {0: "mouse"},
            }
        ),
        encoding="utf-8",
    )

    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "missing_creds.json"),
        token_file=str(tmp_path / "missing_token.json"),
    )
    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")
    dlg = ColabStudioDialog(service=svc)

    # Prefill from training config
    dlg.prefill_training_config(
        {
            "backend": "yolo",
            "dataset_path": str(data_yaml),
            "model": "yolo11s-seg.pt",
            "epochs": 42,
            "batch": 12,
            "imgsz": 640,
        }
    )
    assert dlg.tabs.currentIndex() == 1
    assert dlg.train_dataset_edit.text() == str(data_yaml)
    assert dlg.train_epochs_spin.value() == 42
    assert dlg.train_batch_spin.value() == 12

    # Prefill from inference config
    video = tmp_path / "vid.mp4"
    video.write_bytes(b"vid")
    dlg.prefill_inference_config(
        {
            "model_type": "yolo",
            "videos": [str(video)],
            "model_path": "yolo11n-seg.pt",
            "score_threshold": 0.4,
            "save_csv": True,
        }
    )
    assert dlg.tabs.currentIndex() == 2
    assert dlg.predict_source_edit.text() == str(video)
    assert dlg.predict_conf_spin.value() == pytest.approx(0.4)

    # Generate training notebook via background worker
    dlg.train_open_browser_check.setChecked(False)
    dlg.train_upload_drive_check.setChecked(False)
    dlg._start_train_job(force_notebook=True)

    # Wait for QThread to finish cleanly
    for _ in range(200):
        qapp.processEvents()
        if dlg._worker_thread is None:
            break
        dlg._worker_thread.wait(25)

    jobs = svc.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].status == "notebook_ready"
    assert Path(jobs[0].notebook_path).is_file()
    assert dlg.jobs_table.rowCount() == 1

    # Emitting openPredictionsRequested works when selecting a job with outputs
    out_dir = tmp_path / "pred_out"
    (out_dir / "predictions").mkdir(parents=True)
    jobs[0].local_output_dir = str(out_dir)
    svc.job_store.save(jobs[0])
    dlg.refresh_jobs()
    dlg.jobs_table.selectRow(0)

    emitted: list[str] = []
    dlg.openPredictionsRequested.connect(emitted.append)
    dlg._on_load_selected_predictions()
    assert emitted == [str(out_dir / "predictions")]
    dlg.close()


def test_workflow_actions_mixin_train_on_colab_opens_studio(qapp, tmp_path: Path):
    class _DummyWindow(WorkflowActionsMixin, QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.video_file = str(tmp_path / "session.mp4")
            self.annotation_dir = str(tmp_path)
            self.imported_dirs: list[str] = []

        def importDirImages(self, path: str):
            self.imported_dirs.append(path)

    win = _DummyWindow()
    dlg = win.train_on_colab()
    assert isinstance(dlg, ColabStudioDialog)
    assert dlg.tabs.currentIndex() == 1
    assert dlg.predict_source_edit.text() == str(tmp_path / "session.mp4")
    dlg.close()
    win.close()


def test_training_and_inference_wizards_emit_colab_requested(qapp, tmp_path: Path):
    train_wiz = TrainingWizard()
    captured_train: list[dict] = []
    train_wiz.colab_requested.connect(captured_train.append)
    train_wiz.request_colab_launch()
    assert len(captured_train) == 1
    assert "backend" in captured_train[0]
    train_wiz.close()

    inf_wiz = InferenceWizard(recent_models=[])
    captured_inf: list[dict] = []
    inf_wiz.colab_requested.connect(captured_inf.append)
    inf_wiz.request_colab_launch()
    assert len(captured_inf) == 1
    assert "model_type" in captured_inf[0]
    inf_wiz.close()


def test_colab_gui_sign_in_prompt_and_auto_resume(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ds_root = tmp_path / "yolo_ds"
    (ds_root / "images" / "train").mkdir(parents=True)
    (ds_root / "images" / "train" / "f1.jpg").write_bytes(b"img")
    data_yaml = ds_root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(ds_root),
                "train": "images/train",
                "val": "images/train",
                "names": {0: "mouse"},
            }
        ),
        encoding="utf-8",
    )

    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "missing_creds.json"),
        token_file=str(tmp_path / "missing_token.json"),
    )
    monkeypatch.setattr(auth, "find_colab_cli", lambda: None)
    monkeypatch.setattr(auth, "find_gcloud_cli", lambda: None)
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(tmp_path / "no_adc.json"))

    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")

    # Verify ColabSignInDialog options & default selection
    sign_in_dlg = ColabSignInDialog(
        reason="No credentials found.",
        auth_status=svc.auth_status(),
        allow_notebook_fallback=True,
    )
    assert sign_in_dlg.selected_action() == "personal"
    sign_in_dlg.close()

    dlg = ColabStudioDialog(service=svc)
    assert dlg.install_cli_btn.isEnabled() is True
    dlg.train_dataset_edit.setText(str(data_yaml))
    dlg.train_open_browser_check.setChecked(False)
    dlg.train_upload_drive_check.setChecked(False)

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(
            lambda _parent, title, msg: (_ for _ in ()).throw(
                AssertionError(f"Unexpected QMessageBox.warning({title!r}, {msg!r})")
            )
        ),
    )

    events: list[tuple[str, str]] = []

    def _fake_login(**kwargs):
        events.append(("login", str(kwargs.get("method"))))
        return {"ok": True, "method": kwargs.get("method"), "status": svc.auth_status()}

    def _fake_run_train(req, **_kwargs):
        events.append(("train", req.backend))
        ckpt = tmp_path / "out" / "train" / "weights" / "best.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"pt")
        rec = ColabJobRecord(
            job_id="train_resumed_1",
            kind="train",
            model=req.model,
            backend=req.backend,
            accelerator=req.accelerator,
            session_name="warm-gpu-1",
            status="completed",
            local_output_dir=str(tmp_path / "out"),
            downloaded_files=[str(ckpt)],
        )
        svc.job_store.save(rec)
        return rec

    monkeypatch.setattr(svc, "login", _fake_login)
    monkeypatch.setattr(svc, "run_train", _fake_run_train)
    monkeypatch.setattr(dlg, "_prompt_sign_in", lambda **_k: "colab-cli")
    dlg.train_keep_rt_check.setChecked(True)

    dlg._start_train_job(force_notebook=False)

    # Process both login thread and auto-resumed training thread
    for _ in range(300):
        qapp.processEvents()
        if ("train", "cli") in events and dlg._worker_thread is None:
            break
        if dlg._worker_thread is not None:
            dlg._worker_thread.wait(15)

    assert events == [("login", "colab-cli"), ("train", "cli")]
    assert dlg.jobs_table.rowCount() == 1
    # Auto-handoff fills Inference tab with trained best.pt and kept session name
    assert dlg.predict_weights_combo.currentText().endswith("best.pt")
    assert dlg.predict_session_edit.text() == "warm-gpu-1"

    # Verify mid-flight ColabAuthRequiredError triggers prompt and notebook fallback
    events.clear()
    monkeypatch.setattr(
        auth,
        "get_auth_status",
        lambda: {
            "recommended_backend": "api",
            "summary": "API ready",
            "colab_cli": {"installed": False},
            "oauth_colab": {"ready": True},
            "oauth_drive": {"ready": False},
            "adc": {"ready": False, "gcloud_installed": False},
            "cli_ready": False,
            "api_ready": True,
            "drive_ready": False,
            "credentials_file": str(tmp_path / "c.json"),
            "token_file": str(tmp_path / "t.json"),
        },
    )

    def _stale_then_notebook(req, **_kwargs):
        events.append(("train", req.backend))
        if req.backend != "notebook":
            raise ColabAuthRequiredError("Expired token", backend="api")
        rec = ColabJobRecord(
            job_id="train_fallback_nb",
            kind="train",
            model=req.model,
            backend="notebook",
            accelerator=req.accelerator,
            status="notebook_ready",
        )
        svc.job_store.save(rec)
        return rec

    monkeypatch.setattr(svc, "run_train", _stale_then_notebook)
    monkeypatch.setattr(dlg, "_prompt_sign_in", lambda **_k: "notebook")

    dlg._start_train_job(force_notebook=False)
    for _ in range(300):
        qapp.processEvents()
        if ("train", "notebook") in events and dlg._worker_thread is None:
            break
        if dlg._worker_thread is not None:
            dlg._worker_thread.wait(15)

    assert events == [("train", "auto"), ("train", "notebook")]
    dlg.close()


def test_colab_gui_personal_account_banner_switch_and_live_monitor(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from qtpy import QtGui

    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "missing_creds.json"),
        token_file=str(tmp_path / "missing_token.json"),
    )
    monkeypatch.setattr(auth, "find_colab_cli", lambda: None)
    monkeypatch.setattr(auth, "find_gcloud_cli", lambda: None)
    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")
    dlg = ColabStudioDialog(service=svc)

    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        staticmethod(
            lambda _parent, title, msg: (_ for _ in ()).throw(
                AssertionError(f"Unexpected warning: {title}: {msg}")
            )
        ),
    )

    # 1. Check personal account refresh populates header & Account tab
    acct_state = {
        "signed_in": True,
        "email": "alice@gmail.com",
        "provider": "colab-cli (oauth2)",
        "expires_in": "55m",
        "compute_balance": "12.50 compute units",
        "usage_rate": "0.00/hr",
        "active_assignments": 0,
    }
    monkeypatch.setattr(svc, "get_account_info", lambda: dict(acct_state))
    dlg._on_refresh_account_clicked()
    for _ in range(200):
        qapp.processEvents()
        if (
            "alice@gmail.com" in dlg.header_account_label.text()
            and dlg._worker_thread is None
        ):
            break
        if dlg._worker_thread is not None:
            dlg._worker_thread.wait(15)
    assert "alice@gmail.com" in dlg.header_account_label.text()
    assert "12.50 compute units" in dlg.account_balance_label.text()

    # 2. Switch Account clears previous credentials, signs in new personal account, and refreshes
    switch_events: list[str] = []

    def _fake_logout(**kwargs):
        switch_events.append("logout")
        assert kwargs.get("include_colab_cli") is True
        return {
            "ok": True,
            "removed_token": True,
            "token_file": "t",
            "status": svc.auth_status(),
        }

    def _fake_login(**kwargs):
        switch_events.append(f"login:{kwargs.get('method')}")
        acct_state["email"] = "bob@gmail.com"
        return {"ok": True, "method": kwargs.get("method"), "status": svc.auth_status()}

    monkeypatch.setattr(svc, "logout", _fake_logout)
    monkeypatch.setattr(svc, "login", _fake_login)
    dlg._on_switch_account_clicked()
    for _ in range(400):
        qapp.processEvents()
        if (
            "bob@gmail.com" in dlg.header_account_label.text()
            and dlg._worker_thread is None
        ):
            break
        if dlg._worker_thread is not None:
            dlg._worker_thread.wait(15)
    assert switch_events == ["logout", "login:personal"]
    assert "bob@gmail.com" in dlg.header_account_label.text()

    # 3. Live Monitor updates GPU, Colab URL, epoch bar, KPI cards, chart, and log filter
    dlg._reset_monitor(
        kind="train", model="yolo", session_name="annolid-gpu", total_steps=3
    )
    dlg._append_log(
        "Colab URL: https://colab.research.google.com/notebooks/empty.ipynb"
    )
    dlg._append_log(
        "|   0  Tesla T4                       Off |   00000000:00:04.0 Off | 0 |"
    )
    dlg._append_log(
        "| N/A   48C    P8             10W /   70W |       0MiB /  15360MiB | 0% |"
    )
    dlg._append_log(
        "        2/3     0.450G      1.800      3.400      3.600      1.500 0 40 320: 100% 9/9"
    )
    dlg._append_log(
        "                   all         18        198      0.400      0.350      0.380     0.2100      0.390      0.340      0.365     0.1950"
    )
    assert dlg.monitor_gpu_label.text() == "Tesla T4 (15360 MiB)"
    assert dlg.monitor_open_colab_btn.isEnabled() is True
    assert dlg._kpi_values["step"].text() == "2/3"
    assert dlg._kpi_values["map50"].text() == "0.3800"
    assert dlg._kpi_values["mask_map50"].text() == "0.3650"
    dlg.monitor_chart.repaint()

    # Log filter narrows displayed text without losing raw history
    dlg.log_filter_edit.setText("Tesla T4")
    assert "Tesla T4" in dlg.log_view.toPlainText()
    assert "0.450G" not in dlg.log_view.toPlainText()
    dlg.log_filter_edit.clear()
    assert "0.450G" in dlg.log_view.toPlainText()

    # 4. Inspect completed job loads results.csv + results.png into Live Monitor
    run_out = tmp_path / "completed_run" / "train"
    run_out.mkdir(parents=True)
    (run_out / "results.csv").write_text(
        "epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/mAP50(B)\n"
        "1,2.1,3.2,1.5,0.22\n"
        "2,1.4,2.1,1.1,0.58\n",
        encoding="utf-8",
    )
    img = QtGui.QImage(64, 48, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(30, 120, 200))
    img.save(str(run_out / "results.png"))

    rec = ColabJobRecord(
        job_id="train_inspect_1",
        kind="train",
        model="yolo",
        backend="cli",
        accelerator="T4",
        status="completed",
        local_output_dir=str(run_out.parent),
        downloaded_files=[str(run_out / "results.csv"), str(run_out / "results.png")],
        result_summary={"elapsed_seconds": 41.0},
    )
    dlg.inspect_job_in_monitor(rec)
    assert dlg.tabs.currentIndex() == 3
    assert dlg._kpi_values["map50"].text() == "0.5800"
    assert dlg.monitor_plot_combo.count() == 1
    assert dlg.monitor_open_output_btn.isEnabled() is True
    dlg.close()


def test_colab_gui_fastpose_preset_weights_and_drive_folder_pull(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from annolid.gui.widgets.colab_dialog_widgets import find_best_checkpoint

    assert find_best_checkpoint(["/tmp/a.csv", "/tmp/best.onnx"]) == "/tmp/best.onnx"

    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "missing_creds.json"),
        token_file=str(tmp_path / "missing_token.json"),
    )
    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")
    dlg = ColabStudioDialog(service=svc)

    # Prefilling FastPose switches preset combo to FastPose presets & preserves init_weights
    init_ckpt = tmp_path / "warm_start.pt"
    init_ckpt.write_bytes(b"ckpt")
    dlg.prefill_training_config(
        {
            "backend": "fast_pose",
            "dataset_path": str(tmp_path),
            "preset": "multi_v4_hrnet",
            "init_weights": str(init_ckpt),
            "epochs": 40,
            "batch": 8,
            "distill_cwd_weight": 0.5,
        }
    )
    assert dlg.train_model_combo.currentData() == "fast_pose"
    assert dlg.train_preset_combo.currentData() == "multi_v4_hrnet"
    assert dlg.train_weights_combo.currentText() == str(init_ckpt)
    assert "--distill-cwd-weight 0.5" in dlg.train_extra_args_edit.text()

    captured_reqs: list = []
    monkeypatch.setattr(
        dlg,
        "_launch_train_request",
        lambda req, **_k: captured_reqs.append(req),
    )
    dlg._start_train_job(force_notebook=True)
    assert len(captured_reqs) == 1
    assert captured_reqs[0].model == "fast_pose"
    assert captured_reqs[0].preset == "multi_v4_hrnet"
    assert captured_reqs[0].weights == str(init_ckpt)

    # Default YOLO weight preset is NOT forwarded to FastPose
    dlg.train_weights_combo.setCurrentText("yolo11n-seg.pt")
    dlg._start_train_job(force_notebook=True)
    assert captured_reqs[1].weights is None

    # Pull Drive Folder button invokes pull_results with user-entered Drive folder
    pulled_targets: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getText",
        staticmethod(lambda *_a, **_k: ("Annolid/colab/remote_job_99", True)),
    )
    monkeypatch.setattr(
        svc,
        "pull_results",
        lambda target, **_k: (
            pulled_targets.append(target),
            ColabJobRecord(
                job_id="pull_99",
                kind="pull",
                model="",
                backend="notebook",
                accelerator="",
                status="completed",
                drive_folder=target,
            ),
        )[1],
    )
    dlg._on_pull_drive_folder_clicked()
    for _ in range(200):
        qapp.processEvents()
        if pulled_targets and dlg._worker_thread is None:
            break
        if dlg._worker_thread is not None:
            dlg._worker_thread.wait(15)
    assert pulled_targets == ["Annolid/colab/remote_job_99"]

    # Sign-in dialog keeps personal Gmail + Drive as default even when gcloud is installed
    sign_in_with_gcloud = ColabSignInDialog(
        reason="Sign in required.",
        auth_status={
            "colab_cli": {"installed": True},
            "oauth_colab": {"has_credentials_file": False},
            "adc": {"gcloud_installed": True},
        },
        allow_notebook_fallback=True,
    )
    assert sign_in_with_gcloud.selected_action() == "personal"
    personal_radio_text = sign_in_with_gcloud._radios[0][1].text().lower()
    assert "personal gmail" in personal_radio_text
    assert "no google cloud" in personal_radio_text
    sign_in_with_gcloud.close()

    # Train tab Mount Drive checkbox forwards mount_drive=True
    dlg.train_mount_drive_check.setChecked(True)
    captured_reqs.clear()
    dlg._start_train_job(force_notebook=True)
    assert captured_reqs[0].mount_drive is True

    # Advanced sections start collapsed for a clean first-time experience
    assert dlg.train_advanced_toggle.isChecked() is False
    assert dlg.predict_advanced_toggle.isChecked() is False
    assert dlg.train_advanced_group.isHidden() is True
    assert dlg.predict_advanced_group.isHidden() is True
    dlg.train_advanced_toggle.setChecked(True)
    assert dlg.train_advanced_group.isHidden() is False

    # Sign-in dialog hides advanced Google Cloud / OAuth options behind toggle
    assert sign_in_with_gcloud.advanced_toggle.isChecked() is False
    assert sign_in_with_gcloud.advanced_group.isHidden() is True

    # Guided auth-code dialog cleans pasted URLs & toggles OK button state
    from annolid.gui.widgets.colab_dialog_widgets import (
        ColabAuthCodeDialog,
        format_friendly_colab_error,
    )

    code_dlg = ColabAuthCodeDialog(auth_url="https://accounts.google.com/o/oauth2/auth")
    assert code_dlg._ok_btn is not None
    assert code_dlg._ok_btn.isEnabled() is False
    code_dlg.code_edit.setText(
        "https://sdk.cloud.google.com/applicationdefaultauthcode.html?code=4%2F0A_clean_code&scope=openid"
    )
    assert code_dlg._ok_btn.isEnabled() is True
    assert code_dlg.authorization_code() == "4/0A_clean_code"
    code_dlg.close()

    # Plain-English error formatter preserves detail while adding guidance
    friendly_grant = format_friendly_colab_error("invalid_grant: expired")
    assert "sign-in code" in friendly_grant.lower()
    assert "invalid_grant: expired" in friendly_grant
    friendly_quota = format_friendly_colab_error("requires a quota project")
    assert "personal gmail" in friendly_quota.lower()
    dlg.close()


def test_colab_gui_open_target_monitor_replay_and_video_routing(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from qtpy import QtGui
    from annolid.gui.mixins.workflow_actions_mixin import WorkflowActionsMixin
    from annolid.gui.widgets.colab_dialog_widgets import (
        collect_monitor_plot_paths,
        resolve_colab_open_target,
    )

    out_dir = tmp_path / "colab_cutie_e2e"
    out_dir.mkdir()
    full_vid = out_dir / "mouse083_cutie_bodypart_finetuned_full.mp4"
    cmp_vid = out_dir / "mouse083_before_vs_after_300f.mp4"
    full_vid.write_bytes(b"x" * 200)
    cmp_vid.write_bytes(b"x" * 50)
    lm_dir = out_dir / "mouse083_bodyparts_labelme"
    lm_dir.mkdir()
    (lm_dir / "f0.json").write_text("{}", encoding="utf-8")
    (out_dir / "results.csv").write_text(
        "epoch,train_loss,val_fg_dice,lr\n"
        "2,0.8645,0.5300,0.001494\n"
        "48,0.5374,0.6853,0.0\n",
        encoding="utf-8",
    )
    mosaic_img = QtGui.QImage(64, 36, QtGui.QImage.Format_RGB32)
    mosaic_img.fill(QtGui.QColor("#336699"))
    mosaic_path = out_dir / "mouse083_highlight_mosaic.jpg"
    assert mosaic_img.save(str(mosaic_path))

    # resolve_colab_open_target prefers *_full.mp4 when no predictions/ dir exists
    assert resolve_colab_open_target(out_dir) == full_vid
    # collect_monitor_plot_paths discovers mosaic previews cleanly
    assert mosaic_path in collect_monitor_plot_paths(out_dir)

    # inspect_job_in_monitor loads GPU name, VRAM, 48-epoch curves, mosaic, and summary lines
    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "missing_creds.json"),
        token_file=str(tmp_path / "missing_token.json"),
    )
    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")
    rec = ColabJobRecord(
        job_id="colab_cutie_bodypart_mouse083_e2e",
        kind="train",
        model="cutie_bodypart_seg",
        backend="cli",
        accelerator="T4",
        status="completed",
        session_name="annolid-cutie-bp-e2e",
        local_output_dir=str(out_dir),
        downloaded_files=[str(full_vid), str(mosaic_path)],
        result_summary={
            "gpu_name": "Tesla T4",
            "gpu_vram_gb": 14.56,
            "elapsed_seconds": 1602.69,
            "artifact_count": 63,
            "summary_lines": ["Sem-5 mIoU: 0.5149 -> 0.6256 (+0.1107)"],
        },
    )
    svc.job_store.save(rec)
    dlg = ColabStudioDialog(service=svc, initial_tab="jobs")
    dlg.jobs_table.selectRow(0)
    dlg.inspect_job_in_monitor(rec)
    assert dlg.monitor_gpu_label.text() == "Tesla T4"
    assert dlg._kpi_values["train_loss"].text() == "0.5374"
    assert dlg._kpi_values["mask_map50"].text() == "0.6853"
    assert dlg._kpi_values["step"].text() == "48/48"
    assert "Sem-5 mIoU" in dlg.log_view.toPlainText()
    assert dlg.monitor_plot_combo.count() >= 1

    # Load Predictions emits the resolved full video path
    emitted: list[str] = []
    dlg.openPredictionsRequested.connect(emitted.append)
    dlg._on_load_selected_predictions()
    assert emitted == [str(full_vid)]
    dlg.close()

    # WorkflowActionsMixin routes video paths to openVideo and folders to importDirImages
    class _DummyHost(WorkflowActionsMixin):
        def __init__(self):
            self.opened_videos: list[str] = []
            self.opened_dirs: list[str] = []
            self.opened_files: list[str] = []

        def openVideo(
            self,
            _value=False,
            from_video_list=False,
            video_path=None,
            programmatic_call=False,
        ):
            _ = (_value, from_video_list, programmatic_call)
            self.opened_videos.append(str(video_path))

        def importDirImages(self, dirpath):
            self.opened_dirs.append(str(dirpath))

        def loadFile(self, filepath):
            self.opened_files.append(str(filepath))

    host = _DummyHost()
    host._open_colab_predictions_target(str(full_vid))
    host._open_colab_predictions_target(str(lm_dir))
    assert host.opened_videos == [str(full_vid)]
    assert host.opened_dirs == [str(lm_dir)]


def test_colab_studio_non_blocking_startup_passive_refresh_and_coalesced_logs(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    auth = ColabAuthManager(
        credentials_file=str(tmp_path / "missing_creds.json"),
        token_file=str(tmp_path / "missing_token.json"),
    )
    monkeypatch.setattr(auth, "find_colab_cli", lambda: "/usr/local/bin/colab")

    # Opening ColabStudioDialog must NEVER run a synchronous `colab version` subprocess on the UI thread
    monkeypatch.setattr(
        "annolid.colab.auth.subprocess.run",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("blocking subprocess.run called on UI thread")
        ),
    )
    svc = ColabWorkflowService(auth_manager=auth, home_dir=tmp_path / "colab_home")
    dlg = ColabStudioDialog(service=svc, initial_tab="auth")
    assert dlg.log_view.maximumBlockCount() == 4000

    # Passive account refresh updates account banner without locking action buttons
    monkeypatch.setattr(
        svc,
        "get_account_info",
        lambda: {
            "signed_in": True,
            "email": "researcher@gmail.com",
            "provider": "colab-cli (oauth2)",
            "compute_balance": "0.00 compute units",
            "active_assignments": 0,
        },
    )
    dlg._start_passive_account_refresh()
    assert dlg.run_train_btn.isEnabled() is True
    assert dlg.header_sign_in_btn.isEnabled() is True
    for _ in range(200):
        qapp.processEvents()
        if dlg._account_thread is None:
            break
        dlg._account_thread.wait(15)
    assert "researcher@gmail.com" in dlg.header_account_label.text()

    # Active worker coalesces rapid log lines until flush
    class _RunningThread:
        def isRunning(self) -> bool:
            return True

    dlg._worker_thread = _RunningThread()  # type: ignore[assignment]
    for i in range(1, 51):
        dlg._append_log(f"Epoch {i}/50 | train_loss=0.5000 | val_fg_dice=0.7000")
    assert len(dlg._pending_log_lines) == 50
    assert dlg._log_flush_timer.isActive() is True
    dlg._flush_pending_logs()
    assert dlg._pending_log_lines == []
    assert dlg._kpi_values["step"].text() == "50/50"
    assert "Epoch 50/50" in dlg.log_view.toPlainText()
    dlg._worker_thread = None
    dlg.close()


def test_colab_dialog_helpers_pure_non_qt_and_reexported() -> None:
    import ast

    from annolid.gui.widgets import colab_dialog_helpers, colab_dialog_widgets

    helpers_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "gui"
        / "widgets"
        / "colab_dialog_helpers.py"
    )
    tree = ast.parse(helpers_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("qtpy", "PySide6", "PyQt"))
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("qtpy", "PySide6", "PyQt"))

    assert list(colab_dialog_helpers.__all__) == sorted(colab_dialog_helpers.__all__)
    for sym in colab_dialog_helpers.__all__:
        assert getattr(colab_dialog_widgets, sym) is getattr(colab_dialog_helpers, sym)
