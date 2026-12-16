"""End-to-end service, report, lean-import, and headless Qt GUI tests for FastPose Studio."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import cv2
import pytest

_HAS_ONNX = importlib.util.find_spec("onnx") is not None
_HAS_ONNXRUNTIME = importlib.util.find_spec("onnxruntime") is not None
_HAS_ONNX_STACK = _HAS_ONNX and _HAS_ONNXRUNTIME


def test_fastpose_studio_lean_imports_avoid_eager_ml_and_plotting() -> None:
    """Importing FastPose Studio service & dialog must not pull in torch/pandas/matplotlib/onnx."""
    code = """
import sys
import annolid.services.fastpose_studio as svc
import annolid.gui.widgets.fastpose_studio_dialog as dlg
forbidden = [
    m for m in ("torch", "torchvision", "pandas", "matplotlib", "onnx", "onnxruntime", "scipy")
    if m in sys.modules
]
assert not forbidden, f"Eager optional imports leaked: {forbidden}"
assert svc.FASTPOSE_PRESETS
assert dlg.FastPoseStudioDialog is not None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "",
            "QT_QPA_PLATFORM": "offscreen",
            "ANNOLID_DISABLE_BOT_AUTOSTART": "1",
        },
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_fastpose_studio_end_to_end_train_infer_process_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from annolid.pose.synthetic import (
        SyntheticPoseDatasetSpec,
        generate_synthetic_pose_dataset,
    )
    from annolid.services.fastpose_studio import (
        FastPoseStudioInferRequest,
        FastPoseStudioProcessRequest,
        FastPoseStudioReportRequest,
        FastPoseStudioTrainRequest,
        discover_fastpose_models,
        generate_fastpose_results_report,
        inspect_fastpose_checkpoint,
        inspect_fastpose_source,
        postprocess_fastpose_predictions,
        run_fastpose_studio_inference,
        run_fastpose_studio_training,
    )

    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. Generate small synthetic single-animal dataset + matching short video.
    ds_dir = tmp_path / "synth_ds"
    art = generate_synthetic_pose_dataset(
        ds_dir,
        SyntheticPoseDatasetSpec(
            num_frames=12,
            image_size=(128, 128),
            min_animals=1,
            max_animals=1,
            negative_fraction=0.1,
            seed=17,
        ),
    )
    assert art.pose_schema_path.is_file()

    summary = inspect_fastpose_source(ds_dir)
    assert summary.source_kind == "dataset"
    assert summary.num_samples == 12
    assert summary.detected_mode == "single"
    assert len(summary.keypoints) == len(art.schema.keypoints)
    assert summary.recommended_input_hw[0] % 16 == 0

    # 2. Train with progress callback + holdout validation eval.
    run_dir = tmp_path / "run_fp"
    seen_epochs: list[int] = []
    outcome = run_fastpose_studio_training(
        FastPoseStudioTrainRequest(
            data_source=str(ds_dir),
            output_dir=str(run_dir),
            backbone="repres",
            variant="nano",
            pretrained=False,
            mode="single",
            input_size="128x128",
            epochs=2,
            batch_size=4,
            device="cpu",
            temporal_split=False,
            export_onnx=True,
            quantize_int8=False,
            run_val_eval=True,
        ),
        progress_callback=lambda ep, _tot, _m: seen_epochs.append(ep),
    )
    assert outcome.cancelled is False
    assert seen_epochs == [1, 2]
    assert Path(outcome.best_checkpoint).is_file()
    assert (run_dir / "train_summary.json").is_file()
    assert (run_dir / "val_evaluation.json").is_file()
    assert outcome.val_eval is not None
    assert outcome.val_fps_b1 is not None and outcome.val_fps_b1 > 0

    # Checkpoint inspection & discovery
    info = inspect_fastpose_checkpoint(outcome.best_checkpoint)
    assert info.backbone == "repres"
    assert info.mode == "single"
    assert info.input_size == (128, 128)
    discovered = discover_fastpose_models(extra_roots=[tmp_path])
    assert any(Path(m.path) == Path(outcome.best_checkpoint) for m in discovered)

    # 3. Verify cooperative cancellation stops early cleanly without crashing.
    cancel_ev = threading.Event()
    cancel_ev.set()
    cancel_out = run_fastpose_studio_training(
        FastPoseStudioTrainRequest(
            data_source=str(ds_dir),
            output_dir=str(tmp_path / "run_cancelled"),
            backbone="repres",
            variant="nano",
            pretrained=False,
            mode="single",
            input_size="128",
            epochs=5,
            batch_size=4,
            device="cpu",
            export_onnx=False,
            run_val_eval=False,
        ),
        cancel_event=cancel_ev,
    )
    assert cancel_out.cancelled is True
    assert cancel_out.epochs_trained == 0
    assert Path(cancel_out.best_checkpoint).is_file()

    # 4. Run video inference + temporal smoothing + NDJSON + tracking CSV + skeleton video + kinematics.
    vid_path = tmp_path / "demo_clip.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (128, 128)
    )
    assert writer.isOpened()
    for p in sorted(ds_dir.glob("*.png"))[:6]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert img is not None
        writer.write(img)
    writer.release()

    infer_dir = tmp_path / "infer_video"
    infer_steps: list[int] = []
    infer_out = run_fastpose_studio_inference(
        FastPoseStudioInferRequest(
            weights_path=outcome.best_checkpoint,
            input_path=str(vid_path),
            output_dir=str(infer_dir),
            backend="torch",
            device="cpu",
            batch_size=3,
            score_threshold=0.0,
            temporal_smooth=True,
            confidence_weighted=True,
            viterbi_heading=False,
            save_ndjson=True,
            save_tracking_csv=True,
            render_labeled_video=True,
            compute_kinematics=True,
        ),
        progress_callback=lambda done, _tot, _m: infer_steps.append(done),
    )
    assert infer_out.cancelled is False
    assert infer_out.frames_processed == 6
    assert infer_steps and infer_steps[-1] == 6
    assert infer_out.ndjson_path and Path(infer_out.ndjson_path).is_file()
    assert infer_out.tracking_csv_path and Path(infer_out.tracking_csv_path).is_file()
    assert infer_out.labeled_video_path and Path(infer_out.labeled_video_path).is_file()
    assert infer_out.kinematics_dir and Path(infer_out.kinematics_dir).is_dir()
    assert (infer_dir / "inference_summary.json").is_file()

    # 5. Standalone post-processing (temporal mode & filter mode)
    proc_temp = postprocess_fastpose_predictions(
        FastPoseStudioProcessRequest(
            pose_source=str(infer_dir),
            output_dir=str(tmp_path / "proc_temporal"),
            pose_schema=outcome.pose_schema_path,
            fps=20.0,
            mode="temporal",
            confidence_weighted=True,
            viterbi_heading=True,
            compute_kinematics=True,
        )
    )
    assert proc_temp.frames_processed == 6
    assert proc_temp.kinematics_dir and Path(proc_temp.kinematics_dir).is_dir()

    proc_filt = postprocess_fastpose_predictions(
        FastPoseStudioProcessRequest(
            pose_source=str(infer_dir),
            output_dir=str(tmp_path / "proc_filter"),
            pose_schema=outcome.pose_schema_path,
            fps=20.0,
            mode="filter",
            smooth_method="savgol",
            smooth_window=5,
        )
    )
    assert proc_filt.frames_processed == 6

    # 6. Directory inference against GT + unified HTML5/SVG + Markdown + JSON + CSV report
    dir_preds = tmp_path / "infer_dir"
    dir_infer_out = run_fastpose_studio_inference(
        FastPoseStudioInferRequest(
            weights_path=outcome.best_checkpoint,
            input_path=str(ds_dir),
            output_dir=str(dir_preds),
            backend="torch",
            device="cpu",
            batch_size=4,
            score_threshold=0.0,
            gt_eval_source=str(ds_dir),
        )
    )
    assert dir_infer_out.frames_processed == 12
    assert dir_infer_out.eval_summary is not None

    rep_dir = tmp_path / "unified_report"
    rep = generate_fastpose_results_report(
        FastPoseStudioReportRequest(
            output_dir=str(rep_dir),
            title="Test FastPose Report",
            run_dir=str(run_dir),
            predictions_source=str(dir_preds),
            ground_truth_source=str(ds_dir),
            tracking_csv_path=infer_out.tracking_csv_path,
            pose_schema=outcome.pose_schema_path,
            include_kinematics=True,
        )
    )
    html_p = Path(rep.html_path)
    md_p = Path(rep.markdown_path)
    json_p = Path(rep.json_path)
    assert html_p.is_file()
    assert md_p.is_file()
    assert json_p.is_file()
    html_txt = html_p.read_text(encoding="utf-8")
    assert "Test FastPose Report" in html_txt
    assert "<svg" in html_txt  # pure inline SVG charts
    assert "Training &amp; Validation Loss History" in html_txt
    rep_json = json.loads(json_p.read_text(encoding="utf-8"))
    assert rep_json["kpis"]["backbone"] == "repres"
    assert len(rep.csv_paths) >= 1


def test_fastpose_studio_benchmark_and_optional_export_quantize(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    from annolid.services.fastpose_studio import (
        FastPoseStudioBenchmarkRequest,
        export_and_quantize_fastpose_model,
        run_fastpose_studio_benchmark,
    )

    bench_dir = tmp_path / "bench_smoke"
    bench = run_fastpose_studio_benchmark(
        FastPoseStudioBenchmarkRequest(
            output_dir=str(bench_dir),
            mode="synthetic",
            preset="single_mouse",
            num_frames=12,
            image_size="128x128",
            epochs=1,
            batch_size=4,
            variants=("nano",),
            device="cpu",
            seed=9,
        )
    )
    assert len(bench.entries) == (3 if _HAS_ONNX_STACK else 2)
    assert Path(bench.report_json_path).is_file()
    assert Path(bench.report_csv_path).is_file()
    assert Path(bench.report_md_path).is_file()

    if _HAS_ONNX_STACK:
        ckpt = bench_dir / "single_mouse" / "fastpose_nano" / "best.pt"
        exp = export_and_quantize_fastpose_model(
            ckpt,
            output_dir=tmp_path / "exported",
            quantize_int8=True,
            benchmark_speed=True,
        )
        assert Path(exp.onnx_path).is_file()
        assert exp.int8_onnx_path and Path(exp.int8_onnx_path).is_file()
        assert exp.fp32_size_mb > 0 and (exp.int8_size_mb or 0) > 0
        assert exp.fp32_cpu_fps and exp.fp32_cpu_fps > 0


def test_fastpose_studio_dialog_headless_ui_and_workbench_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtWidgets

    from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog
    from annolid.gui.widgets.pose_workbench_dialog import PoseWorkbenchDialog
    from annolid.services.fastpose_studio import FastPoseStudioReportOutcome

    monkeypatch.setenv("HOME", str(tmp_path))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    opened_studio_tabs: list[str] = []
    opened_wb_tabs: list[str] = []
    fake_video = tmp_path / "trial.mp4"
    fake_video.write_bytes(b"")
    owner = SimpleNamespace(
        video_file=str(fake_video),
        output_dir=str(tmp_path),
        lastOpenDir=str(tmp_path),
        pose_schema_path="",
        open_fastpose_studio=lambda **kw: opened_studio_tabs.append(
            str(kw.get("initial_tab", "train"))
        ),
        open_pose_workbench=lambda **kw: opened_wb_tabs.append(
            str(kw.get("initial_tab", "eval"))
        ),
    )

    dlg = FastPoseStudioDialog(owner_window=owner, initial_tab="train")
    try:
        st = dlg.studio
        assert st.tabs.count() == 4
        assert st.train_src_edit.text().strip() == str(fake_video)
        assert st.infer_input_edit.text().strip() == str(fake_video)
        assert "Device:" in st.hardware_label.text()

        # Quick preset selection updates model settings cleanly
        idx_fast = st.train_preset_combo.findData("single_cpu_fast")
        assert idx_fast > 0
        st.train_preset_combo.setCurrentIndex(idx_fast)
        assert st.train_backbone_combo.currentData() == "shufflenet_v2"
        assert st.train_quantize_int8_cb.isChecked() is True

        idx_ins = st.train_preset_combo.findData("insect_compact")
        st.train_preset_combo.setCurrentIndex(idx_ins)
        assert st.train_backbone_combo.currentData() == "mobilenet_v3_small"
        assert st.train_quantize_int8_cb.isChecked() is False

        # Live training progress updates both pure-Qt charts cleanly
        st._on_worker_progress(
            "train",
            1,
            10,
            {"epoch": 1.0, "train_loss": 1.4, "val_loss": 1.2, "val_rmse_px": 14.5},
        )
        st._on_worker_progress(
            "train",
            2,
            10,
            {"epoch": 2.0, "train_loss": 0.9, "val_loss": 0.85, "val_rmse_px": 9.2},
        )
        assert len(st._train_history) == 2
        assert len(st.loss_chart._series) == 2
        assert len(st.rmse_chart._series) == 1

        # Tab switching & report UI population
        st.select_tab("report")
        assert st.tabs.currentIndex() == 3
        fake_html = tmp_path / "fastpose_report.html"
        fake_html.write_text("<html><body>OK</body></html>", encoding="utf-8")
        st._populate_report_outcome(
            FastPoseStudioReportOutcome(
                output_dir=str(tmp_path),
                html_path=str(fake_html),
                markdown_path=str(tmp_path / "fastpose_report.md"),
                json_path=str(tmp_path / "fastpose_report.json"),
                kpis={
                    "backbone": "resnet18",
                    "mode": "multi",
                    "inference_fps": 72.8,
                    "rmse_px": 15.69,
                    "oks_map": 0.335,
                    "oks_ap50": 0.790,
                },
                markdown_preview="# FastPose Report\n\nAll metrics green.",
            )
        )
        assert "resnet18" in st.rep_kpi_label.text()
        assert st.rep_open_html_btn.isEnabled() is True

        # Open Pose Workbench button emits signal
        sig_tabs: list[str] = []
        dlg.openPoseWorkbenchRequested.connect(sig_tabs.append)
        st.open_workbench_btn.click()
        assert sig_tabs == ["eval"]

        # Verify demo dataset helper populates paths cleanly and QGroupBox titles escape '&'
        from annolid.services.fastpose_studio import generate_fastpose_demo_dataset

        demo = generate_fastpose_demo_dataset(
            tmp_path / "demo_gen",
            multi_animal=False,
            num_frames=16,
            image_size=(128, 128),
        )
        assert Path(demo["dataset_dir"]).is_dir()
        assert demo["video_path"] and Path(demo["video_path"]).is_file()
        st._populate_demo_dataset(demo)
        assert st.train_src_edit.text().strip() == demo["dataset_dir"]
        assert st.infer_input_edit.text().strip() == demo["video_path"]
        for gb in dlg.findChildren(QtWidgets.QGroupBox):
            title = gb.title()
            assert " & " not in title, (
                f"Unescaped '&' mnemonic in QGroupBox title: {title!r}"
            )
    finally:
        dlg.close()

    # PoseWorkbenchDialog -> FastPose Studio button delegates cleanly
    wb = PoseWorkbenchDialog(owner_window=owner)
    try:
        wb.workbench.open_fastpose_studio_btn.click()
        assert opened_studio_tabs == ["train"]
    finally:
        wb.close()


def test_fastpose_studio_dialog_milestone_controls_and_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Tab 1-3 milestone controls preserve safe defaults and build exact service requests."""
    from qtpy import QtWidgets

    import annolid.gui.widgets.fastpose_studio_dialog as dlg_mod
    from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog

    monkeypatch.setenv("HOME", str(tmp_path))
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    ds_dir = tmp_path / "pose_ds"
    ds_dir.mkdir()
    fake_ckpt = tmp_path / "best.pt"
    fake_ckpt.write_bytes(b"pt")
    fake_vid = tmp_path / "clip.mp4"
    fake_vid.write_bytes(b"mp4")

    dlg = FastPoseStudioDialog(owner_window=None, initial_tab="train")
    try:
        st = dlg.studio

        # Safe backward-compatible defaults across Tabs 1-3
        assert st.train_preprocess_combo.currentData() == "standard"
        assert st.train_curled_aug_cb.isChecked() is False
        assert st.infer_reid_cb.isChecked() is False
        assert st.infer_max_animals_spin.value() == 0
        assert st.exp_quant_mode_combo.currentData() == "ptq_a8w8"
        assert st.exp_calib_method_combo.currentData() == "minmax"

        captured: dict[str, object] = {}

        def _capture_train(req, **_kw):
            captured["train_req"] = req
            return SimpleNamespace()

        def _capture_infer(req, **_kw):
            captured["infer_req"] = req
            return SimpleNamespace()

        def _capture_export(ckpt, **kw):
            captured.setdefault("export_calls", []).append((ckpt, kw))
            return SimpleNamespace()

        monkeypatch.setattr(dlg_mod, "run_fastpose_studio_training", _capture_train)
        monkeypatch.setattr(dlg_mod, "run_fastpose_studio_inference", _capture_infer)
        monkeypatch.setattr(
            dlg_mod, "export_and_quantize_fastpose_model", _capture_export
        )
        monkeypatch.setattr(
            st,
            "_start_job",
            lambda _name, fn, cancellable=False: fn(lambda *_a: None, None),
        )

        # Tab 1: CLAHE-Blend + Curled-Posture Aug
        st.train_src_edit.setText(str(ds_dir))
        st.train_preprocess_combo.setCurrentIndex(
            st.train_preprocess_combo.findData("clahe_blend")
        )
        st.train_curled_aug_cb.setChecked(True)
        st._run_training()
        train_req = captured["train_req"]
        assert train_req.preprocess_mode == "clahe_blend"
        assert train_req.anisotropic_scale_jitter == pytest.approx(0.18)
        assert train_req.local_contrast_prob == pytest.approx(0.35)

        # Tab 2: Mask-Free Appearance Re-ID + Max Animals
        st.infer_weights_edit.setText(str(fake_ckpt))
        st.infer_input_edit.setText(str(fake_vid))
        st.infer_out_edit.setText(str(tmp_path / "preds"))
        st.infer_reid_cb.setChecked(True)
        st.infer_max_animals_spin.setValue(2)
        st._run_inference()
        infer_req = captured["infer_req"]
        assert infer_req.appearance_reid is True
        assert infer_req.max_animals == 2

        # Tab 3: CLE+PTQ, CLE+STE QAT, and A16W8 modes
        st.exp_ckpt_edit.setText(str(fake_ckpt))
        st.exp_calib_edit.setText(str(ds_dir))
        st.exp_int8_cb.setChecked(True)

        st.exp_quant_mode_combo.setCurrentIndex(
            st.exp_quant_mode_combo.findData("cle_ptq")
        )
        st.exp_calib_method_combo.setCurrentIndex(
            st.exp_calib_method_combo.findData("percentile")
        )
        st.exp_excl_cb.setChecked(False)
        st._run_export_quantize()

        st.exp_quant_mode_combo.setCurrentIndex(
            st.exp_quant_mode_combo.findData("cle_qat")
        )
        st.exp_calib_method_combo.setCurrentIndex(
            st.exp_calib_method_combo.findData("minmax")
        )
        st.exp_excl_cb.setChecked(True)
        st._run_export_quantize()

        st.exp_quant_mode_combo.setCurrentIndex(
            st.exp_quant_mode_combo.findData("ptq_a16w8")
        )
        st.exp_excl_cb.setChecked(False)
        st._run_export_quantize()

        calls = captured["export_calls"]
        assert len(calls) == 3
        _, cle_ptq_kw = calls[0]
        assert cle_ptq_kw["apply_cle"] is True
        assert cle_ptq_kw["qat_epochs"] == 0
        assert cle_ptq_kw["activation_bits"] == 8
        assert cle_ptq_kw["calibration_method"] == "percentile"

        _, cle_qat_kw = calls[1]
        assert cle_qat_kw["qat_epochs"] == 12
        assert cle_qat_kw["qat_data_source"] == str(ds_dir)
        assert cle_qat_kw["exclude_heads_only"] is True
        assert cle_qat_kw["activation_bits"] == 8
        assert cle_qat_kw["calibration_method"] == "minmax"

        _, a16w8_kw = calls[2]
        assert a16w8_kw["activation_bits"] == 16
        assert a16w8_kw["exclude_sensitive_ops"] is True
        assert a16w8_kw["qat_epochs"] == 0
    finally:
        dlg.close()


def test_fastpose_studio_milestones_service_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end service check for clahe_blend + curled aug, appearance Re-ID, and CLE/QAT export."""
    pytest.importorskip("torch")
    from annolid.pose.synthetic import (
        SyntheticPoseDatasetSpec,
        generate_synthetic_pose_dataset,
    )
    from annolid.services.fastpose_studio import (
        FastPoseStudioInferRequest,
        FastPoseStudioTrainRequest,
        export_and_quantize_fastpose_model,
        run_fastpose_studio_inference,
        run_fastpose_studio_training,
    )
    from annolid.utils.safe_torch_load import safe_torch_load

    monkeypatch.setenv("HOME", str(tmp_path))

    ds_dir = tmp_path / "multi_ds"
    generate_synthetic_pose_dataset(
        ds_dir,
        SyntheticPoseDatasetSpec(
            num_frames=8,
            image_size=(128, 128),
            min_animals=2,
            max_animals=2,
            negative_fraction=0.0,
            seed=23,
        ),
    )

    run_dir = tmp_path / "run_mv3_milestones"
    train_out = run_fastpose_studio_training(
        FastPoseStudioTrainRequest(
            data_source=str(ds_dir),
            output_dir=str(run_dir),
            backbone="mobilenet_v3_small",
            variant="nano",
            pretrained=False,
            mode="multi",
            input_size="128x128",
            epochs=1,
            batch_size=4,
            device="cpu",
            temporal_split=False,
            export_onnx=_HAS_ONNX,
            quantize_int8=False,
            run_val_eval=False,
            preprocess_mode="clahe_blend",
            anisotropic_scale_jitter=0.15,
            local_contrast_prob=0.25,
        )
    )
    ckpt = Path(train_out.best_checkpoint)
    assert ckpt.is_file()
    payload = safe_torch_load(ckpt, map_location="cpu")
    assert payload["config"]["preprocess_mode"] == "clahe_blend"
    if train_out.onnx_path:
        sidecar = Path(train_out.onnx_path).with_suffix(".fastpose.json")
        assert sidecar.is_file()
        assert (
            json.loads(sidecar.read_text(encoding="utf-8"))["config"]["preprocess_mode"]
            == "clahe_blend"
        )

    # Video inference with mask-free Voronoi appearance Re-ID + max_animals
    vid_path = tmp_path / "multi_clip.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (128, 128)
    )
    assert writer.isOpened()
    for p in sorted(ds_dir.glob("*.png"))[:6]:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        assert img is not None
        writer.write(img)
    writer.release()

    infer_out = run_fastpose_studio_inference(
        FastPoseStudioInferRequest(
            weights_path=str(ckpt),
            input_path=str(vid_path),
            output_dir=str(tmp_path / "infer_reid"),
            backend="torch",
            device="cpu",
            batch_size=3,
            score_threshold=0.0,
            temporal_smooth=True,
            appearance_reid=True,
            max_animals=2,
            save_ndjson=True,
            save_tracking_csv=True,
        )
    )
    assert infer_out.frames_processed == 6
    assert infer_out.ndjson_path and Path(infer_out.ndjson_path).is_file()
    assert infer_out.tracking_csv_path and Path(infer_out.tracking_csv_path).is_file()

    if _HAS_ONNX_STACK:
        cle_exp = export_and_quantize_fastpose_model(
            ckpt,
            output_dir=tmp_path / "exp_cle",
            quantize_int8=True,
            apply_cle=True,
            calibration_source=ds_dir,
            benchmark_speed=False,
        )
        assert Path(cle_exp.onnx_path).is_file()
        assert cle_exp.int8_onnx_path and Path(cle_exp.int8_onnx_path).is_file()
        cle_sidecar = Path(cle_exp.int8_onnx_path).with_suffix(".fastpose.json")
        assert cle_sidecar.is_file()
        assert (
            json.loads(cle_sidecar.read_text(encoding="utf-8"))["config"][
                "preprocess_mode"
            ]
            == "clahe_blend"
        )

        qat_exp = export_and_quantize_fastpose_model(
            ckpt,
            output_dir=tmp_path / "exp_qat",
            quantize_int8=True,
            qat_epochs=1,
            qat_data_source=ds_dir,
            qat_device="cpu",
            benchmark_speed=False,
        )
        assert Path(qat_exp.onnx_path).is_file()
        assert qat_exp.int8_onnx_path and Path(qat_exp.int8_onnx_path).is_file()
        assert qat_exp.int8_size_mb and qat_exp.int8_size_mb > 0


def test_fastpose_studio_v4_presets_regime_advisor_and_gui_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify v4 presets, wide-field <7% Nyquist advisor, transfer/KD GUI wiring, and QAT head protection."""
    import numpy as np
    from qtpy import QtWidgets

    import annolid.gui.widgets.fastpose_studio_dialog as dlg_mod
    from annolid.gui.training_launch import (
        FASTPOSE_BACKBONE_CHOICES,
        FASTPOSE_PRESET_SPECS,
        build_fastpose_train_command,
    )
    from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog
    from annolid.services.fastpose_studio import (
        FASTPOSE_PRESETS,
        inspect_fastpose_source,
    )

    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. Verify paper Regime Guide presets & HRNet backbones are registered across Studio and Train Dialog
    for key in (
        "single_cpu_fast",
        "single_v4_accuracy",
        "multi_v4_hrnet",
        "multi_peak_accuracy",
        "insect_compact",
        "offline_scratch",
    ):
        assert key in FASTPOSE_PRESETS
        assert key in FASTPOSE_PRESET_SPECS
    bb_keys = [val for _lbl, val in FASTPOSE_BACKBONE_CHOICES]
    assert "hrnet_w18_small_v2" in bb_keys
    assert "hrnet_w32" in bb_keys

    # 2. Wide-field tiny-animal dataset (<7% frame span) triggers Nyquist aliasing Regime Guide warning
    wf_dir = tmp_path / "widefield_tiny"
    wf_dir.mkdir()
    img = np.full((512, 512, 3), 220, dtype=np.uint8)
    for idx in range(4):
        img_name = f"f{idx:03d}.png"
        cv2.imwrite(str(wf_dir / img_name), img)
        cx, cy = 250.0 + idx * 4.0, 250.0
        (wf_dir / f"f{idx:03d}.json").write_text(
            json.dumps(
                {
                    "version": "5.0.1",
                    "flags": {},
                    "shapes": [
                        {
                            "label": "nose",
                            "points": [[cx - 10.0, cy]],
                            "group_id": None,
                            "shape_type": "point",
                            "flags": {},
                        },
                        {
                            "label": "tail_base",
                            "points": [[cx + 10.0, cy]],
                            "group_id": None,
                            "shape_type": "point",
                            "flags": {},
                        },
                    ],
                    "imagePath": img_name,
                    "imageData": None,
                    "imageHeight": 512,
                    "imageWidth": 512,
                }
            ),
            encoding="utf-8",
        )
    wf_summary = inspect_fastpose_source(wf_dir)
    assert wf_summary.median_animal_span_frac is not None
    assert wf_summary.median_animal_span_frac < 0.07
    assert "Nyquist" in wf_summary.regime_recommendation
    assert max(wf_summary.recommended_input_hw) >= 320

    # 3. Headless GUI v4 controls, presets, transfer/KD panel, infer controls, and default QAT leaf protection
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    fake_pt = tmp_path / "teacher.pt"
    fake_pt.write_bytes(b"pt")
    fake_vid = tmp_path / "clip.mp4"
    fake_vid.write_bytes(b"mp4")

    dlg = FastPoseStudioDialog(owner_window=None, initial_tab="train")
    try:
        st = dlg.studio
        captured: dict[str, object] = {}

        monkeypatch.setattr(
            dlg_mod,
            "run_fastpose_studio_training",
            lambda req, **_kw: captured.setdefault("trains", []).append(req)
            or SimpleNamespace(),
        )
        monkeypatch.setattr(
            dlg_mod,
            "run_fastpose_studio_inference",
            lambda req, **_kw: captured.__setitem__("infer", req) or SimpleNamespace(),
        )
        monkeypatch.setattr(
            dlg_mod,
            "export_and_quantize_fastpose_model",
            lambda ckpt, **kw: captured.__setitem__("export", (ckpt, kw))
            or SimpleNamespace(),
        )
        monkeypatch.setattr(
            st,
            "_start_job",
            lambda _name, fn, cancellable=False: fn(lambda *_a: None, None),
        )

        # Multi-animal HRNet-W18s v4 preset + collapsible transfer/KD wiring
        st.train_src_edit.setText(str(wf_dir))
        idx_h18 = st.train_preset_combo.findData("multi_v4_hrnet")
        assert idx_h18 > 0
        st.train_preset_combo.setCurrentIndex(idx_h18)
        assert st.train_backbone_combo.currentData() == "hrnet_w18_small_v2"
        assert st.train_v3_scale_oks_cb.isChecked() is True
        assert st.train_v4_repvgg_cb.isChecked() is True
        assert st.train_polinv_cb.isChecked() is True
        assert st.train_sppf_cb.isChecked() is False

        st.train_transfer_box.setChecked(True)
        st.train_init_weights_edit.setText(str(fake_pt))
        st.train_memory_replay_cb.setChecked(True)
        st.train_teacher_weights_edit.setText(str(fake_pt))
        st.train_distill_weight_spin.setValue(0.5)
        st.train_distill_cwd_spin.setValue(0.25)
        st._run_training()

        # Single-animal ResNet-18 Compact v4 preset
        idx_s18 = st.train_preset_combo.findData("single_v4_accuracy")
        assert idx_s18 > 0
        st.train_preset_combo.setCurrentIndex(idx_s18)
        assert st.train_backbone_combo.currentData() == "resnet18"
        assert st.train_compact_relu_cb.isChecked() is True
        st.train_transfer_box.setChecked(False)
        st._run_training()

        trains = captured["trains"]
        assert len(trains) == 2
        req_multi, req_single = trains[0], trains[1]
        assert req_multi.backbone == "hrnet_w18_small_v2"
        assert req_multi.fuse_hrnet_s32 is True
        assert req_multi.kp_stride == 4
        assert req_multi.predict_scale is True
        assert req_multi.oks_weight == pytest.approx(1.0)
        assert req_multi.polarity_invert_prob == pytest.approx(0.15)
        assert req_multi.bg_washout_prob == pytest.approx(0.08)
        assert req_multi.use_repvgg_heads is True
        assert req_multi.init_weights == str(fake_pt)
        assert req_multi.memory_replay is True
        assert req_multi.teacher_weights == str(fake_pt)
        assert req_multi.distill_cwd_weight == pytest.approx(0.25)

        assert req_single.backbone == "resnet18"
        assert req_single.head_act == "relu"
        assert req_single.compact_heads is True
        assert req_single.single_v4_loss is True
        assert req_single.init_weights is None
        assert req_single.teacher_weights is None

        # Tab 2: v4 Pose Rescore alpha & ORT CPU thread cap
        st.infer_weights_edit.setText(str(fake_pt))
        st.infer_input_edit.setText(str(fake_vid))
        st.infer_out_edit.setText(str(tmp_path / "preds"))
        st.infer_rescore_alpha_spin.setValue(0.40)
        st.infer_ort_threads_spin.setValue(4)
        st._run_inference()
        infer_req = captured["infer"]
        assert infer_req.pose_rescore_alpha == pytest.approx(0.40)
        assert infer_req.ort_num_threads == 4

        # Tab 3: CLE+QAT enforces leaf-head protection by default even when exp_excl_cb is unchecked
        st.exp_ckpt_edit.setText(str(fake_pt))
        st.exp_calib_edit.setText(str(wf_dir))
        st.exp_int8_cb.setChecked(True)
        st.exp_quant_mode_combo.setCurrentIndex(
            st.exp_quant_mode_combo.findData("cle_qat")
        )
        st.exp_excl_cb.setChecked(False)
        st._run_export_quantize()
        _ckpt, qat_kw = captured["export"]
        assert qat_kw["qat_epochs"] == 12
        assert qat_kw["exclude_heads_only"] is True

        # Ensure all QGroupBox titles still escape '&'
        for gb in dlg.findChildren(QtWidgets.QGroupBox):
            assert " & " not in gb.title()
    finally:
        dlg.close()

    # 4. build_fastpose_train_command forwards --preset cleanly when selected
    cmd = build_fastpose_train_command(
        data_path=wf_dir,
        output_dir=tmp_path / "run_preset",
        preset="multi_v4_hrnet",
        backbone="hrnet_w18_small_v2",
        pretrained=True,
        cli_prefix=["annolid-run"],
    )
    assert "--preset=multi_v4_hrnet" in cmd
    assert "--backbone=hrnet_w18_small_v2" in cmd


def test_fastpose_cli_v4_presets_predict_and_quantize_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI --preset, v3/v4 flags, predict v4 flags, Colab --preset, and quantize-pose QAT defaults."""
    import argparse
    import types

    from annolid.colab.models import ColabTrainRequest
    from annolid.colab.packaging import build_remote_train_command
    from annolid.engine.cli_commands.behavior_ops import _cmd_quantize_pose
    from annolid.engine.cli_commands.parsers_tracking_pose import (
        register_tracking_pose_subparsers,
    )
    from annolid.engine.models.fast_pose import FastPosePlugin

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    fake_pt = tmp_path / "best.pt"
    fake_pt.write_bytes(b"pt")
    fake_vid = tmp_path / "clip.mp4"
    fake_vid.write_bytes(b"mp4")

    plugin = FastPosePlugin()
    train_parser = argparse.ArgumentParser()
    plugin.add_train_args(train_parser)

    # Parse --preset multi_v4_hrnet with explicit --epochs override + --teacher-weights
    t_args = train_parser.parse_args(
        [
            "--data",
            str(ds_dir),
            "--output",
            str(tmp_path / "out_h18s"),
            "--preset",
            "multi_v4_hrnet",
            "--epochs",
            "12",
            "--teacher-weights",
            str(fake_pt),
            "--distill-cwd-weight",
            "0.25",
            "--no-val-best",
        ]
    )
    captured_cfg: dict[str, object] = {}

    class _FakeRes:
        config = SimpleNamespace(variant="small", mode="multi")
        train_seconds = 0.5
        num_parameters = 4_280_000
        best_epoch = 12
        best_val_loss = 0.1
        best_checkpoint = fake_pt
        onnx_path = None

    fake_trainer_mod = types.ModuleType("annolid.pose.trainer")

    class _CaptureCfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_trainer_mod.FastPoseTrainConfig = _CaptureCfg
    fake_trainer_mod.train_fastpose = (
        lambda _src, _out, **kw: captured_cfg.update(kw) or _FakeRes()
    )
    monkeypatch.setitem(sys.modules, "annolid.pose.trainer", fake_trainer_mod)

    assert plugin.train(t_args) == 0
    cfg = captured_cfg["config"]
    assert cfg.backbone == "hrnet_w18_small_v2"
    assert cfg.epochs == 12
    assert cfg.pretrained is True
    assert cfg.use_sppf is False
    assert cfg.kp_stride == 4
    assert cfg.fuse_hrnet_s32 is True
    assert cfg.predict_scale is True
    assert cfg.use_repvgg_heads is True
    assert cfg.adaptive_ema is True
    assert cfg.select_best_on_val is False
    assert cfg.teacher_weights == str(fake_pt)
    assert cfg.distill_cwd_weight == pytest.approx(0.25)
    assert cfg.augment.polarity_invert_prob == pytest.approx(0.15)
    assert cfg.augment.bg_washout_prob == pytest.approx(0.08)

    # Verify predict parser + v4 forwarding
    pred_parser = argparse.ArgumentParser()
    plugin.add_predict_args(pred_parser)
    p_args = pred_parser.parse_args(
        [
            "--weights",
            str(fake_pt),
            "--input",
            str(fake_vid),
            "--out",
            str(tmp_path / "preds"),
            "--ort-provider",
            "cpu",
            "--ort-threads",
            "4",
            "--pose-rescore-alpha",
            "0.35",
            "--temporal-smooth",
            "--confidence-weighted",
            "--viterbi-heading",
            "--no-ndjson",
        ]
    )
    pred_captured: dict[str, object] = {}

    class _FakePredictor:
        backend = "onnx"

        def __init__(self, weights, **kw):
            pred_captured["init"] = kw

        def predict_video(self, inp, out, **kw):
            pred_captured["video"] = kw
            return {"backend": "onnx", "fps": 120.0}

    fake_pred_mod = types.ModuleType("annolid.pose.predictor")
    fake_pred_mod.FastPosePredictor = _FakePredictor
    monkeypatch.setitem(sys.modules, "annolid.pose.predictor", fake_pred_mod)

    assert plugin.predict(p_args) == 0
    assert pred_captured["init"]["ort_provider"] == "cpu"
    assert pred_captured["init"]["ort_num_threads"] == 4
    assert pred_captured["init"]["pose_rescore_alpha"] == pytest.approx(0.35)
    assert pred_captured["video"]["confidence_weighted"] is True
    assert pred_captured["video"]["viterbi_heading"] is True
    assert pred_captured["video"]["save_ndjson"] is False

    # Verify quantize-pose defaults exclude_heads_only_onnx=True for QAT unless --quantize-heads is passed
    root_parser = argparse.ArgumentParser()
    sub = root_parser.add_subparsers(dest="cmd")
    register_tracking_pose_subparsers(sub, lambda name: name)
    q_args = root_parser.parse_args(
        ["quantize-pose", str(fake_pt), "--data", str(ds_dir), "--qat-epochs", "12"]
    )
    qat_captured: dict[str, object] = {}

    fake_ds_mod = types.ModuleType("annolid.pose.dataset")
    fake_ds_mod.load_pose_samples = lambda *_a, **_kw: ([object(), object()], None)
    fake_ds_mod.split_pose_samples = lambda s, **_kw: (s[:1], s[1:])
    monkeypatch.setitem(sys.modules, "annolid.pose.dataset", fake_ds_mod)

    fake_qat_mod = types.ModuleType("annolid.pose.qat")

    class _FakeQatCfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class _FakeQatRes:
        max_hidden_act_before = 98.7
        max_hidden_act_after = 27.0
        int8_a8w8_onnx_path = tmp_path / "best_int8.onnx"

        def to_dict(self):
            return {"int8_a8w8_onnx_path": str(self.int8_a8w8_onnx_path)}

    fake_qat_mod.FastPoseQATConfig = _FakeQatCfg
    fake_qat_mod.finetune_fastpose_qat = (
        lambda *_a, **kw: qat_captured.update(kw) or _FakeQatRes()
    )
    monkeypatch.setitem(sys.modules, "annolid.pose.qat", fake_qat_mod)

    assert _cmd_quantize_pose(q_args) == 0
    assert qat_captured["config"].epochs == 12
    assert qat_captured["config"].exclude_heads_only_onnx is True

    # Verify Colab packaging forwards --preset for fast_pose
    colab_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="fast_pose",
            dataset_path=str(ds_dir),
            preset="single_v4_accuracy",
            epochs=30,
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="ds",
    )
    assert "--preset" in colab_cmd
    assert "single_v4_accuracy" in colab_cmd


def test_fastpose_residual_risk_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression coverage for CLI auto-size/guards, Colab ONNX sidecars, Wizard sync, and Studio cues."""
    import argparse
    import types
    import zipfile

    import numpy as np
    from qtpy import QtWidgets

    from annolid.colab.models import ColabTrainRequest
    from annolid.colab.packaging import (
        build_remote_train_command,
        package_inference_inputs,
    )
    from annolid.engine.models.fast_pose import FastPosePlugin
    from annolid.gui.training_launch import FASTPOSE_PRESET_SPECS
    from annolid.gui.widgets.fastpose_studio_dialog import FastPoseStudioDialog
    from annolid.gui.widgets.training_wizard import TrainingWizard
    from annolid.services.fastpose_studio import (
        FastPoseSourceSummary,
        FastPoseStudioTrainRequest,
        _build_train_config_from_request,
    )

    monkeypatch.setenv("HOME", str(tmp_path))

    # 1. CLI --input-size auto probes native aspect ratio + guards mode/backbone cross-talk + 0.5 CWD default
    wide_dir = tmp_path / "wide_ds"
    wide_dir.mkdir()
    cv2.imwrite(str(wide_dir / "f0.png"), np.zeros((320, 640, 3), dtype=np.uint8))

    plugin = FastPosePlugin()
    parser = argparse.ArgumentParser()
    plugin.add_train_args(parser)
    args = parser.parse_args(
        [
            "--data",
            str(wide_dir),
            "--output",
            str(tmp_path / "out_guard"),
            "--preset",
            "multi_v4_hrnet",
            "--backbone",
            "resnet18",
            "--mode",
            "single",
        ]
    )
    seen: dict[str, object] = {}

    class _FakeRes:
        config = SimpleNamespace(variant="small", mode="single")
        train_seconds = 0.2
        num_parameters = 3_000_000
        best_epoch = 1
        best_val_loss = 0.2
        best_checkpoint = tmp_path / "best.pt"
        onnx_path = None

    fake_trainer_mod = types.ModuleType("annolid.pose.trainer")

    class _CapCfg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    fake_trainer_mod.FastPoseTrainConfig = _CapCfg
    fake_trainer_mod.train_fastpose = lambda _s, _o, **kw: seen.update(kw) or _FakeRes()
    monkeypatch.setitem(sys.modules, "annolid.pose.trainer", fake_trainer_mod)

    assert plugin.train(args) == 0
    cli_cfg = seen["config"]
    assert cli_cfg.input_size == (
        128,
        256,
    )  # 320x640 aspect preserved, not hardcoded 192x320
    assert cli_cfg.fuse_hrnet_s32 is False  # guarded for resnet18 override
    assert cli_cfg.kp_stride == 2  # guarded for explicit single mode
    assert cli_cfg.predict_scale is False
    assert cli_cfg.oks_weight == pytest.approx(0.0)
    assert cli_cfg.distill_cwd_weight == pytest.approx(0.5)

    # 2. Service _build_train_config_from_request guards mode/backbone mismatches
    svc_cfg = _build_train_config_from_request(
        FastPoseStudioTrainRequest(
            data_source=str(wide_dir),
            backbone="resnet18",
            fuse_hrnet_s32=True,
            kp_stride=4,
            predict_scale=True,
            scale_normalized_loss=True,
            oks_weight=1.0,
            scale_weight=0.25,
        ),
        in_hw=(256, 256),
        inferred_mode="single",
    )
    assert svc_cfg.fuse_hrnet_s32 is False
    assert svc_cfg.kp_stride == 2
    assert svc_cfg.predict_scale is False
    assert svc_cfg.oks_weight == pytest.approx(0.0)

    # 3. Colab packaging bundles .fastpose.json sidecar alongside .onnx weights & forwards --init-weights
    w_dir = tmp_path / "weights_src"
    w_dir.mkdir()
    onnx_w = w_dir / "best_int8.onnx"
    onnx_w.write_bytes(b"onnx-bytes")
    sidecar_w = w_dir / "best_int8.fastpose.json"
    sidecar_w.write_text('{"format": "annolid_fastpose_onnx_v1"}', encoding="utf-8")
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"mp4")

    staged = package_inference_inputs(
        vid,
        staging_dir=tmp_path / "staging",
        weights=str(onnx_w),
        allowed_read_roots=[tmp_path],
    )
    with zipfile.ZipFile(staged.archive_path, "r") as zf:
        names = set(zf.namelist())
    assert "weights/best_int8.onnx" in names
    assert "weights/best_int8.fastpose.json" in names

    colab_train_cmd = build_remote_train_command(
        ColabTrainRequest(
            model="fast_pose",
            dataset_path=str(wide_dir),
            weights="panoptic.pt",
        ),
        remote_input_root="/content/in",
        remote_output_root="/content/out",
        dataset_entry="dataset",
        weights_entry="weights/panoptic.pt",
    )
    assert "--init-weights" in colab_train_cmd
    assert "/content/in/weights/panoptic.pt" in colab_train_cmd

    # 4. TrainingWizard syncs initial FastPose preset and widgets cleanly on creation
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    wiz = TrainingWizard(dataset_path=str(wide_dir), initial_backend="fast_pose")
    try:
        page = wiz.configure_params_page
        init_key = str(page.fastpose_preset_combo.currentData())
        assert init_key == "multi_peak_accuracy"
        spec = FASTPOSE_PRESET_SPECS[init_key]
        assert page.fastpose_backbone_combo.currentData() == spec["backbone"]
        assert page.fastpose_epochs_spin.value() == int(spec["epochs"])
        assert page.fastpose_input_size_combo.currentText() == str(spec["input_size"])
    finally:
        wiz.close()

    # 5. FastPose Studio dynamic QAT spinbox state & wide-field amber alert styling
    dlg = FastPoseStudioDialog(owner_window=None, initial_tab="process")
    try:
        st = dlg.studio
        # FastPose Studio dynamic QAT spinbox state, collapsible transfer box & wide-field amber alert styling
        assert st.train_transfer_box.isChecked() is False
        assert st.train_transfer_content.isHidden() is True
        st.train_transfer_box.setChecked(True)
        assert st.train_transfer_content.isHidden() is False
        st.train_transfer_box.setChecked(False)
        assert st.train_transfer_content.isHidden() is True

        assert st.exp_qat_epochs_spin.isEnabled() is False
        st.exp_quant_mode_combo.setCurrentIndex(
            st.exp_quant_mode_combo.findData("cle_qat")
        )
        assert st.exp_qat_epochs_spin.isEnabled() is True
        st.exp_int8_cb.setChecked(False)
        assert st.exp_qat_epochs_spin.isEnabled() is False

        st._populate_source_summary(
            FastPoseSourceSummary(
                source_path=str(wide_dir),
                source_kind="dataset",
                num_samples=20,
                num_negative_frames=0,
                detected_mode="single",
                keypoints=("nose", "tail_base"),
                native_hw=(576, 928),
                recommended_input_hw=(208, 320),
                orientation_summary="Free-roaming",
                recommended_preset="single_cpu_fast",
                median_animal_span_frac=0.063,
                regime_recommendation="Wide-field tiny-animal geometry: Nyquist warning",
            )
        )
        assert "#fffbeb" in st.train_source_info_label.styleSheet()
        st._populate_source_summary(
            FastPoseSourceSummary(
                source_path=str(wide_dir),
                source_kind="dataset",
                num_samples=20,
                num_negative_frames=0,
                detected_mode="single",
                keypoints=("nose", "tail_base"),
                native_hw=(256, 256),
                recommended_input_hw=(256, 256),
                orientation_summary="Free-roaming",
                recommended_preset="single_cpu_fast",
                median_animal_span_frac=0.25,
                regime_recommendation="",
            )
        )
        assert st.train_source_info_label.styleSheet() == ""
    finally:
        dlg.close()


def test_fastpose_studio_extracted_components_reexports_and_lean_imports() -> None:
    """Guard modular FastPose Studio service & GUI tab extractions."""
    import ast

    from annolid.gui.widgets import fastpose_studio_dialog, fastpose_studio_tabs
    from annolid.services import (
        fastpose_studio,
        fastpose_studio_export,
        fastpose_studio_inspect,
        fastpose_studio_models,
    )

    repo_root = Path(__file__).resolve().parents[1]
    module_pairs = (
        (
            repo_root / "annolid" / "services" / "fastpose_studio.py",
            fastpose_studio,
        ),
        (
            repo_root / "annolid" / "services" / "fastpose_studio_models.py",
            fastpose_studio_models,
        ),
        (
            repo_root / "annolid" / "services" / "fastpose_studio_inspect.py",
            fastpose_studio_inspect,
        ),
        (
            repo_root / "annolid" / "services" / "fastpose_studio_export.py",
            fastpose_studio_export,
        ),
        (
            repo_root / "annolid" / "gui" / "widgets" / "fastpose_studio_dialog.py",
            fastpose_studio_dialog,
        ),
        (
            repo_root / "annolid" / "gui" / "widgets" / "fastpose_studio_tabs.py",
            fastpose_studio_tabs,
        ),
    )
    forbidden = (
        "pandas",
        "matplotlib",
        "torch",
        "torchvision",
        "ultralytics",
        "onnx",
        "onnxruntime",
        "scipy",
        "annolid.core.agent",
    )

    for path, mod in module_pairs:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        all_literals = list(mod.__all__)
        assert all_literals == sorted(all_literals), (
            f"{path.name} __all__ must be sorted"
        )
        for name in all_literals:
            assert hasattr(mod, name), f"{path.name} missing {name!r}"
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden), (
                        f"Forbidden eager import {alias.name!r} in {path.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden), (
                    f"Forbidden eager import {node.module!r} in {path.name}"
                )

    for sym in (
        "FASTPOSE_PRESETS",
        "FastPoseHardwareSummary",
        "FastPoseStudioTrainRequest",
        "FastPoseStudioInferRequest",
    ):
        assert getattr(fastpose_studio, sym) is getattr(fastpose_studio_models, sym)
    for sym in (
        "detect_fastpose_hardware_summary",
        "discover_fastpose_models",
        "inspect_fastpose_checkpoint",
        "inspect_fastpose_source",
    ):
        assert getattr(fastpose_studio, sym) is getattr(fastpose_studio_inspect, sym)
    for sym in (
        "export_and_quantize_fastpose_model",
        "postprocess_fastpose_predictions",
        "run_fastpose_studio_benchmark",
    ):
        assert getattr(fastpose_studio, sym) is getattr(fastpose_studio_export, sym)

    assert issubclass(
        fastpose_studio_dialog.FastPoseStudioWidget,
        fastpose_studio_tabs.FastPoseStudioTabsMixin,
    )
    assert (
        fastpose_studio_dialog.FastPoseStudioTabsMixin
        is fastpose_studio_tabs.FastPoseStudioTabsMixin
    )
    assert fastpose_studio_dialog._scroll_wrap is fastpose_studio_tabs._scroll_wrap
