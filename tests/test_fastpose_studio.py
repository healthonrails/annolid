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
