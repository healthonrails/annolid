"""Comprehensive regression tests for the YOLO review, refactor, and hardening wave."""

from __future__ import annotations

import json
import os
from pathlib import Path
import pickle
from types import SimpleNamespace
from typing import Any, Dict, List
import zipfile

import numpy as np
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


# ---------------------------------------------------------------------------
# Phase 1: Core annolid/yolo package
# ---------------------------------------------------------------------------


def test_yolo_catalog_windows_paths_args_yaml_and_yolo12(tmp_path: Path) -> None:
    from annolid.yolo.catalog import (
        compute_yolo_weight_name,
        infer_yolo_task,
        is_prompt_free_yoloe,
        is_yoloe_model,
    )

    # Bare task tokens and Windows-style paths
    assert infer_yolo_task("segment") == "seg"
    assert infer_yolo_task("pose") == "pose"
    assert infer_yolo_task("detect") == "detect"
    assert infer_yolo_task("obb") == "obb"
    assert infer_yolo_task("classify") == "cls"
    assert infer_yolo_task(r"C:\runs\yolo11n-seg\weights\best.pt") == "seg"

    # Sibling args.yaml must beat misleading ancestor directory names
    run_dir = tmp_path / "detect_project" / "exp1"
    weights_dir = run_dir / "weights"
    weights_dir.mkdir(parents=True)
    best_pt = weights_dir / "best.pt"
    best_pt.write_bytes(b"stub")
    (run_dir / "args.yaml").write_text("task: pose\n", encoding="utf-8")
    assert infer_yolo_task(str(best_pt)) == "pose"

    # YOLO12 support
    assert compute_yolo_weight_name("Detection", "s", family="yolo12") == "yolo12s.pt"
    assert (
        compute_yolo_weight_name("Pose Estimation", "m", family="yolo12")
        == "yolo12m-pose.pt"
    )

    # Filename-only YOLOE detection (parent dir name must not cause false positive)
    assert is_yoloe_model("/tmp/yoloe_experiment/best.pt") is False
    assert is_prompt_free_yoloe("/tmp/yoloe_pf_dir/best.pt") is False
    assert is_yoloe_model("/tmp/runs/yoloe-11s-seg.pt") is True
    assert is_prompt_free_yoloe("/tmp/runs/yoloe-11s-seg-pf.pt") is True


def test_yolo_runtime_security_exports_cache_and_export_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.yolo import runtime

    # 1. Malicious pickle global inside a .pt zip archive is blocked
    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    evil_pt = tmp_path / "evil.pt"
    with zipfile.ZipFile(evil_pt, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(_Evil()))
    with pytest.raises(ValueError, match="unsafe"):
        runtime.validate_yolo_weight_source(evil_pt)

    # Clean checkpoint passes pre-scan
    safe_pt = tmp_path / "safe.pt"
    with zipfile.ZipFile(safe_pt, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"epoch": 1, "names": {0: "a"}}))
    runtime.validate_yolo_weight_source(safe_pt)

    # Untrusted URL schemes rejected
    for bad_url in ("http://example.com/a.pt", "file:///etc/passwd", "ftp://a/b.pt"):
        with pytest.raises(ValueError):
            runtime.validate_yolo_weight_source(bad_url)

    # 2. Export format detection supports directory exports
    ov_dir = tmp_path / "model_openvino_model"
    ov_dir.mkdir()
    mlpkg = tmp_path / "model.mlpackage"
    mlpkg.mkdir()
    assert runtime.is_exported_yolo_model(ov_dir) is True
    assert runtime.is_exported_yolo_model(mlpkg) is True
    assert runtime.is_exported_yolo_model(tmp_path / "model.onnx") is True
    assert runtime.is_exported_yolo_model(safe_pt) is False

    # 3. Explicit path isolation: nonexistent explicit path must not silently match cache
    cache_dir = tmp_path / "weights_cache"
    cache_dir.mkdir()
    (cache_dir / "best.pt").write_bytes(b"cached")
    monkeypatch.setenv("ANNOLID_CACHE_DIR", str(tmp_path / "cache_root"))
    missing_explicit = tmp_path / "nonexistent_run" / "best.pt"
    resolved = runtime.resolve_weight_path(
        str(missing_explicit), search_roots=[cache_dir]
    )
    assert resolved.resolve() == missing_explicit.expanduser().resolve()
    assert not resolved.exists()

    # 4. Path traversal rejected in ensure_ultralytics_asset_cached
    with pytest.raises(ValueError):
        runtime.ensure_ultralytics_asset_cached("../escape.pt")

    # 5. export_yolo_weights handles imgsz=None and forces half=False on CPU
    captured_export: Dict[str, Any] = {}

    class _FakeModel:
        def export(self, **kwargs: Any) -> str:
            captured_export.update(kwargs)
            out = tmp_path / "safe.onnx"
            out.write_bytes(b"onnx")
            return str(out)

    monkeypatch.setattr(
        runtime,
        "import_ultralytics_symbol",
        lambda _name, **_kw: (lambda *_a, **_kw2: _FakeModel()),
    )
    exported = runtime.export_yolo_weights(
        safe_pt, format="onnx", imgsz=None, device="cpu", half=True
    )
    assert Path(exported).name == "safe.onnx"
    assert "imgsz" not in captured_export
    assert captured_export["half"] is False


def test_yolo_ultralytics_cli_commands_and_venv_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.yolo import ultralytics_cli

    # Symlinked venv python should prefer its own bin/yolo over resolved system python
    venv_bin = tmp_path / "venv" / "bin"
    sys_bin = tmp_path / "sys" / "bin"
    venv_bin.mkdir(parents=True)
    sys_bin.mkdir(parents=True)
    real_py = sys_bin / "python3"
    real_py.write_text("#!/bin/sh\n", encoding="utf-8")
    real_py.chmod(0o755)
    venv_py = venv_bin / "python"
    venv_py.symlink_to(real_py)
    venv_yolo = venv_bin / "yolo"
    venv_yolo.write_text("#!/bin/sh\n", encoding="utf-8")
    venv_yolo.chmod(0o755)
    sys_yolo = sys_bin / "yolo"
    sys_yolo.write_text("#!/bin/sh\n", encoding="utf-8")
    sys_yolo.chmod(0o755)

    monkeypatch.setattr(ultralytics_cli.sys, "executable", str(venv_py))
    assert ultralytics_cli.locate_yolo_cli() == [str(venv_yolo)]

    # Train command: float auto-batch, explicit freeze=0/resume=False block override leak
    cmd = ultralytics_cli.build_yolo_train_command(
        model="yolo11n.pt",
        data="data.yaml",
        epochs=10,
        imgsz=640,
        batch=0.6,
        freeze=0,
        resume=False,
        overrides={"freeze": 12, "resume": True, "lr0": 0.003},
        yolo_cmd=["yolo"],
    )
    assert "batch=0.6" in cmd
    assert "lr0=0.003" in cmd
    assert "freeze=12" not in cmd
    assert "resume=True" not in cmd

    with pytest.raises(ValueError, match="Invalid Ultralytics override key"):
        ultralytics_cli.build_yolo_train_command(
            model="yolo11n.pt",
            data="data.yaml",
            epochs=1,
            imgsz=640,
            overrides={"bad;key": 1},
            yolo_cmd=["yolo"],
        )

    # Export command builder
    export_cmd = ultralytics_cli.build_yolo_export_command(
        model="best.pt",
        export_format="onnx",
        imgsz=640,
        half=False,
        yolo_cmd=["yolo"],
    )
    assert export_cmd[:2] == ["yolo", "export"]
    assert "format=onnx" in export_cmd
    assert "imgsz=640" in export_cmd


def test_yolo_tensorboard_logger_thread_safety_and_forced_final_plots(
    tmp_path: Path,
) -> None:
    from annolid.yolo.tensorboard_logging import YOLORunTensorBoardLogger

    logged_scalars: List[tuple[str, float, int]] = []
    logged_images: List[tuple[str, int]] = []
    closed_calls: List[bool] = []

    class _FakeWriter:
        def add_scalar(self, tag: str, value: float, step: int) -> None:
            logged_scalars.append((tag, float(value), int(step)))

        def add_image(
            self, tag: str, img: Any, step: int, dataformats: str = "HWC"
        ) -> None:
            logged_images.append((tag, int(step)))

        def add_text(self, *args: Any, **kwargs: Any) -> None:
            pass

        def flush(self) -> None:
            pass

        def close(self) -> None:
            closed_calls.append(True)

    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    csv_path = run_dir / "results.csv"
    # Second line is intentionally incomplete (missing trailing newline + fewer cols)
    csv_path.write_text(
        "epoch,train/box_loss,metrics/mAP50(B)\n1,0.50,0.80\n2,0.40",
        encoding="utf-8",
    )
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(run_dir / "results.png")

    tb_logger = YOLORunTensorBoardLogger(run_dir=run_dir, writer=_FakeWriter())
    with tb_logger:
        logged_any, last_epoch = tb_logger.poll_and_log_metrics()
        assert logged_any is True
        assert last_epoch == 1
        assert any(
            tag == "ultralytics/train/box_loss" and step == 1
            for tag, _, step in logged_scalars
        )
        # First poll logs results.png; now add confusion_matrix.png within throttle window
        tb_logger.poll_and_log_images(force=True)
        Image.new("RGB", (16, 16), color=(40, 50, 60)).save(
            run_dir / "confusion_matrix.png"
        )
        tb_logger.finalize(ok=True)
    assert any("confusion_matrix" in tag for tag, _ in logged_images)
    assert closed_calls == [True]
    # Closed guard prevents post-close writes
    before = len(logged_scalars)
    tb_logger.poll_and_log_metrics()
    assert len(logged_scalars) == before


# ---------------------------------------------------------------------------
# Phase 2: Inference, Engine Plugins & Realtime Perception
# ---------------------------------------------------------------------------


def test_inference_utils_kwargs_tracker_reset_and_letterbox_mask_unpad() -> None:
    from annolid.yolo.inference_utils import (
        build_ultralytics_infer_kwargs,
        reset_ultralytics_tracker,
        unpad_and_resize_mask,
    )

    # Half disabled on CPU / CoreML
    kw_cpu = build_ultralytics_infer_kwargs(
        conf=0.3,
        iou=0.5,
        device="cpu",
        half=True,
        retina_masks=True,
        agnostic_nms=True,
        classes=[0, 2],
    )
    assert kw_cpu["device"] == "cpu"
    assert "half" not in kw_cpu
    assert kw_cpu["retina_masks"] is True
    assert kw_cpu["agnostic_nms"] is True
    assert kw_cpu["classes"] == [0, 2]

    kw_coreml = build_ultralytics_infer_kwargs(device="0", half=True, is_coreml=True)
    assert "half" not in kw_coreml

    # Tracker reset + callback stripping preserves custom callbacks
    reset_called: List[bool] = []

    class _FakeTracker:
        def reset(self) -> None:
            reset_called.append(True)

    def _tracker_cb(*_a: Any, **_kw: Any) -> None:
        pass

    _tracker_cb.__module__ = "ultralytics.trackers.track"
    _tracker_cb.__name__ = "on_predict_start"

    def _user_cb(*_a: Any, **_kw: Any) -> None:
        pass

    predictor = SimpleNamespace(
        trackers=[_FakeTracker()],
        callbacks={"on_predict_start": [_tracker_cb, _user_cb]},
    )
    model = SimpleNamespace(
        predictor=predictor,
        callbacks={"on_predict_start": [_tracker_cb, _user_cb]},
    )
    reset_ultralytics_tracker(model, clear_callbacks=True)
    assert reset_called == [True]
    assert not hasattr(predictor, "trackers")
    assert model.callbacks["on_predict_start"] == [_user_cb]
    assert predictor.callbacks["on_predict_start"] == [_user_cb]

    # Letterbox mask unpadding: 100x200 image letterboxed into 160x160 has 40px top/bottom pad
    letterboxed = np.zeros((160, 160), dtype=np.float32)
    letterboxed[40:120, :] = 1.0  # Active image region inside letterbox
    unpadded = unpad_and_resize_mask(letterboxed, (100, 200), threshold=0.5)
    assert unpadded.shape == (100, 200)
    assert int(unpadded.sum()) == 100 * 200


def test_inference_processor_obb_classify_and_total_failure_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.yolos import InferenceProcessor

    class _Arr:
        def __init__(self, data: Any) -> None:
            self._arr = np.asarray(data)

        def cpu(self) -> "_Arr":
            return self

        def int(self) -> "_Arr":
            return _Arr(self._arr.astype(int))

        def numpy(self) -> np.ndarray:
            return self._arr

        def item(self) -> Any:
            return self._arr.item()

        def tolist(self) -> Any:
            return self._arr.tolist()

        def __len__(self) -> int:
            return len(self._arr)

        def __getitem__(self, idx: Any) -> Any:
            val = self._arr[idx]
            if isinstance(val, np.ndarray):
                return _Arr(val)
            return val

    # 1. OBB result produces 4-corner polygon + obb_angle metadata
    proc = InferenceProcessor.__new__(InferenceProcessor)
    proc.model_type = "yolo"
    proc.model_name = "yolo11n-obb.pt"
    proc.model = SimpleNamespace(task="obb", names={0: "mouse"})
    proc.persist_json = True
    proc.save_pose_bbox = True
    proc.kpt_conf_threshold = 0.0
    proc.detection_count = 0
    proc.last_run_summary = {}
    proc.keypoint_names = None
    proc.skeleton = None
    proc.class_names = ["mouse"]

    obb_obj = SimpleNamespace(
        xyxyxyxy=_Arr([[[10.0, 20.0], [50.0, 20.0], [50.0, 60.0], [10.0, 60.0]]]),
        cls=_Arr([0.0]),
        conf=_Arr([0.92]),
        id=_Arr([7.0]),
        xywhr=_Arr([[30.0, 40.0, 40.0, 40.0, 0.25]]),
    )
    shapes = proc._extract_obb_results(
        obb_obj,
        names={0: "mouse"},
        resolve_class_name=lambda cid, names: names.get(cid, str(cid)),
    )
    assert len(shapes) == 1
    assert shapes[0].shape_type == "polygon"
    assert len(shapes[0].points) == 4
    assert shapes[0].group_id == 7
    assert shapes[0].label == "mouse"

    # 2. Classification result populates frame flags and other_data
    cls_result = SimpleNamespace(
        names={0: "grooming", 1: "rearing"},
        orig_shape=(100, 100),
        boxes=None,
        masks=None,
        keypoints=None,
        obb=None,
        probs=SimpleNamespace(
            top1=1,
            top1conf=_Arr(0.88),
            top5=[1, 0],
            top5conf=_Arr([0.88, 0.12]),
        ),
    )
    frame_flags, frame_meta = proc._extract_classification_metadata(cls_result)
    assert frame_flags == {"rearing": True}
    assert frame_meta is not None
    assert frame_meta["classification"]["top1_label"] == "rearing"
    assert frame_meta["classification"]["top1_conf"] == pytest.approx(0.88)

    # 3. Unreadable video returns "Error:..." rather than silent "Done#0"
    bad_video = tmp_path / "corrupt.mp4"
    bad_video.write_bytes(b"not a real video")
    proc.device = "cpu"
    proc.conf = 0.25
    proc.iou = None
    proc.imgsz = None
    proc.max_det = None
    proc.half = None
    proc.retina_masks = None
    proc.agnostic_nms = None
    proc.augment = None
    proc.classes = None
    proc.is_coreml_model = False
    proc._annotation_stores = {}
    proc._store_locks = {}
    proc._loaded_keypoint_names_for_model = None
    proc.track_history = {}
    proc.reset_tracker = lambda **kw: None
    res_msg = proc.run_inference(
        source=str(bad_video),
        start_frame=0,
        end_frame=5,
        output_directory=tmp_path / "out",
        enable_tracking=False,
    )
    assert isinstance(res_msg, str) and res_msg.startswith("Error:")


def test_realtime_perception_task_detection_and_letterbox_mask(tmp_path: Path) -> None:
    from annolid.realtime.config import Config
    from annolid.realtime.perception import PerceptionProcess

    # Directory named "pose_study" with a detection weight must NOT infer task="pose"
    det_pt = tmp_path / "pose_study" / "yolo11n.pt"
    det_pt.parent.mkdir(parents=True)
    det_pt.write_bytes(b"stub")
    cfg = Config(model_base_name=str(det_pt))
    proc = PerceptionProcess(cfg)
    try:
        assert proc.config.enable_pose is False

        # Letterbox mask encoding uses unpad_and_resize_mask accurately
        letterboxed = np.zeros((1, 160, 160), dtype=np.float32)
        letterboxed[0, 40:120, :] = 1.0

        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def cpu(self) -> "_FakeTensor":
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

            def __getitem__(self, idx: Any) -> "_FakeTensor":
                return _FakeTensor(self._arr[idx])

        fake_masks = SimpleNamespace(
            data=_FakeTensor(letterboxed),
            orig_shape=(100, 200),
        )
        encoded = proc._encode_mask(fake_masks, 0)
        assert encoded is not None
        assert encoded["size"] == [100, 200]
    finally:
        proc.publisher.close_sync()


# ---------------------------------------------------------------------------
# Phase 3: Dataset Prep, Audit, Split & Agent Security
# ---------------------------------------------------------------------------


def test_dataset_prep_flip_idx_sparse_names_and_readonly_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.yolo.dataset_prep import (
        _ensure_required_class_metadata,
        _infer_yolo_task_from_labels,
        inspect_yolo_dataset,
        validate_flip_idx,
        write_temp_yolo_yaml,
    )

    # flip_idx validation (bijection + involution)
    assert validate_flip_idx([0, 2, 1], 3) == [0, 2, 1]
    assert validate_flip_idx([1, 2, 0], 3) is None  # 3-cycle, not an involution
    assert validate_flip_idx([0, 0], 2) is None
    assert validate_flip_idx([0, 5], 2) is None

    # Sparse dict class IDs preserved
    data_cfg: Dict[str, Any] = {"names": {0: "mouse", 2: "rat"}}
    _ensure_required_class_metadata(
        data_cfg, root_dir=tmp_path, config_path=tmp_path / "data.yaml"
    )
    assert data_cfg["names"] == {0: "mouse", 2: "rat"}
    assert data_cfg["nc"] == 3

    # OBB label detection and box-before-path precedence
    obb_yaml = _make_minimal_yolo_dataset(tmp_path / "obb_ds", task="obb")
    assert inspect_yolo_dataset(obb_yaml).task == "obb"

    det_in_seg_dir = _make_minimal_yolo_dataset(
        tmp_path / "seg_experiment", task="detect"
    )
    det_cfg = yaml.safe_load(det_in_seg_dir.read_text(encoding="utf-8"))
    assert (
        _infer_yolo_task_from_labels(det_cfg, root_dir=det_in_seg_dir.parent)
        == "detect"
    )

    # write_temp_yolo_yaml falls back to system temp dir if source dir is read-only
    real_mkstemp = os.path
    _ = real_mkstemp
    import tempfile as _tf

    orig_mkstemp = _tf.mkstemp
    calls = {"n": 0}

    def _flaky_mkstemp(*args: Any, **kwargs: Any):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("read-only dir")
        return orig_mkstemp(*args, **kwargs)

    monkeypatch.setattr("annolid.yolo.dataset_prep.tempfile.mkstemp", _flaky_mkstemp)
    written = write_temp_yolo_yaml({"train": "a", "val": "b"}, tmp_path / "data.yaml")
    try:
        assert written.is_file()
        assert calls["n"] == 2
    finally:
        written.unlink(missing_ok=True)


def test_coco_security_traversal_and_group_aware_split(tmp_path: Path) -> None:
    from annolid.datasets.coco import _infer_coco_image_group
    from annolid.segmentation.dino_kpseg.dataset_specs import _resolve_coco_image_path

    ds_root = tmp_path / "coco_root"
    (ds_root / "images").mkdir(parents=True)
    outside = tmp_path / "secret.png"
    Image.new("RGB", (8, 8)).save(outside)

    # Traversal file_name must be rejected
    with pytest.raises(ValueError):
        _resolve_coco_image_path(
            "../../secret.png", root=ds_root, image_root=ds_root / "images"
        )

    # Group inference groups frames from same source video together
    assert _infer_coco_image_group("videoA_00001.jpg", 1) == _infer_coco_image_group(
        "videoA_00042.jpg", 2
    )
    assert _infer_coco_image_group("videoA_00001.jpg", 1) != _infer_coco_image_group(
        "videoB_00001.jpg", 3
    )


def test_dataset_audit_split_metadata_and_agent_security(tmp_path: Path) -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool
    from annolid.core.agent.tools.training import AnnolidTrainStartTool
    from annolid.services.dataset_audit import audit_yolo_dataset, infer_source_group
    from annolid.services.dataset_split import split_dataset_by_group

    # Hash suffix stripped in infer_source_group
    assert infer_source_group("trial1_frame_0012__a1b2c3d4.jpg") == infer_source_group(
        "trial1_frame_0099__deadbeef.jpg"
    )

    # Pose audit flags mixed non-pose row and decouples bad_vis from out_of_range
    pose_yaml = _make_minimal_yolo_dataset(tmp_path / "pose_audit", task="pose")
    (tmp_path / "pose_audit" / "labels" / "train" / "vidA_0.txt").write_text(
        "0 0.5 0.5 0.4 0.4\n0 0.5 0.5 0.4 0.4 0.4 0.4 9 0.6 0.6 2\n",
        encoding="utf-8",
    )
    summary, issues = audit_yolo_dataset(pose_yaml)
    assert summary["format"] == "yolo"
    issue_codes = {str(iss.get("code") or "") for iss in issues}
    assert any(
        "pose" in code or "keypoint" in code or "visibility" in code or "label" in code
        for code in issue_codes
    )

    # dataset_split preserves kpt_names / skeleton metadata
    pose_cfg = yaml.safe_load(pose_yaml.read_text(encoding="utf-8"))
    pose_cfg["kpt_names"] = {0: ["nose", "tail"]}
    pose_cfg["skeleton"] = [[0, 1]]
    pose_yaml.write_text(yaml.safe_dump(pose_cfg, sort_keys=False), encoding="utf-8")
    split_out = tmp_path / "pose_split_out"
    split_dataset_by_group(pose_yaml, split_out, val_ratio=0.5, seed=42)
    out_cfg = yaml.safe_load((split_out / "data.yaml").read_text(encoding="utf-8"))
    assert out_cfg.get("kpt_names") == {0: ["nose", "tail"]}
    assert out_cfg.get("skeleton") == [[0, 1]]

    # Agent annolid_run blocks directory --data, --override path escape, and .txt manifest escape
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_img = outside / "leak.jpg"
    Image.new("RGB", (8, 8)).save(outside_img)

    run_tool = AnnolidRunTool(allowed_dir=allowed)
    with pytest.raises((ValueError, PermissionError)):
        run_tool._validate_argv_paths(
            ["train", "yolo", "--data", str(outside)],
            working_dir=allowed,
            allow_mutation=True,
        )
    with pytest.raises((ValueError, PermissionError)):
        run_tool._validate_argv_paths(
            ["train", "yolo", "--override", f"data={outside}"],
            working_dir=allowed,
            allow_mutation=True,
        )

    manifest = allowed / "train.txt"
    manifest.write_text(f"{outside_img}\n", encoding="utf-8")
    in_yaml = allowed / "data.yaml"
    in_yaml.write_text(
        "path: .\ntrain: train.txt\nval: train.txt\nnames: [a]\n",
        encoding="utf-8",
    )
    with pytest.raises((ValueError, PermissionError)):
        run_tool._validate_argv_paths(
            ["train", "yolo", "--data", str(in_yaml)],
            working_dir=allowed,
            allow_mutation=True,
        )

    # AnnolidTrainStartTool maps YOLO CLI flags cleanly
    tool = AnnolidTrainStartTool(allowed_dir=allowed)
    cmd, _resolved_out = tool._build_argv(
        model="yolo",
        task="detection",
        data=str(in_yaml),
        dataset_folder="",
        run_config="",
        weights="yolo11n.pt",
        output_dir=str(allowed / "out"),
        runs_root="",
        run_name="exp42",
        device="cpu",
        video_folder="",
        dataset_dir="",
        checkpoint_dir="",
        tensorboard_log_dir="",
        epochs=5,
        batch=4,
        batch_size=None,
        imgsz=320,
        short_side=None,
        learning_rate=0.002,
        base_lr=None,
        validation_split=None,
        max_iterations=None,
        num_workers=2,
        checkpoint_period=None,
        score_threshold=None,
        overlap_threshold=None,
        feature_backbone="",
        dinov3_model_name="",
        model_arch="",
        unfreeze_dinov3=False,
        plots=False,
        extra_args=(),
    )
    assert "--name" in cmd and "exp42" in cmd
    assert "--workers" in cmd and "2" in cmd
    assert "--lr0" in cmd and "0.002" in cmd


# ---------------------------------------------------------------------------
# Phase 4: Converters & Builders
# ---------------------------------------------------------------------------


def test_labelme2yolo_split_no_data_loss_pose_grouping_and_ndjson(
    tmp_path: Path,
) -> None:
    from annolid.annotation.labelme2yolo import Labelme2YOLO
    from annolid.utils.annotation_store import AnnotationStore

    # 1. split_jsons(val_size=0, test_size=0.2) preserves ALL N items + group_by_source
    src_dir = tmp_path / "lm_src"
    src_dir.mkdir()
    for vid in ("vidA", "vidB", "vidC", "vidD", "vidE"):
        for idx in range(2):
            stem = f"{vid}_{idx:04d}"
            Image.new("RGB", (32, 32)).save(src_dir / f"{stem}.png")
            (src_dir / f"{stem}.json").write_text(
                json.dumps(
                    {
                        "version": "5.0.1",
                        "imagePath": f"{stem}.png",
                        "imageHeight": 32,
                        "imageWidth": 32,
                        "shapes": [
                            {
                                "label": "mouse",
                                "shape_type": "rectangle",
                                "points": [[4, 4], [24, 24]],
                                "group_id": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

    conv = Labelme2YOLO(str(src_dir), output_dir=tmp_path / "yolo_out")
    json_names = sorted(p.name for p in src_dir.glob("*.json"))
    train_items, val_items, test_items = conv.split_jsons(
        [], json_names, val_size=0.0, test_size=0.2, seed=7, group_by_source=True
    )
    assert len(train_items) + len(val_items) + len(test_items) == 10
    assert len(val_items) == 0
    assert len(test_items) > 0
    train_vids = {Path(p).stem.split("_")[0] for p in train_items}
    test_vids = {Path(p).stem.split("_")[0] for p in test_items}
    assert train_vids.isdisjoint(test_vids)

    # 2. Path traversal in yolo_dataset_name is rejected
    with pytest.raises(ValueError):
        Labelme2YOLO(str(src_dir), yolo_dataset_name="../escape")

    # 3. _collect_pose_instances handles polygon-less grouped instance & cross-class group_id
    pose_dir = tmp_path / "pose_lm"
    pose_dir.mkdir()
    schema = {
        "schema_version": 1,
        "animal_class": "mouse",
        "keypoint_names": ["nose", "tail"],
        "skeleton": [["nose", "tail"]],
    }
    schema_path = pose_dir / "pose_schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    Image.new("RGB", (64, 64)).save(pose_dir / "f0.png")
    (pose_dir / "f0.json").write_text(
        json.dumps(
            {
                "imagePath": "f0.png",
                "imageHeight": 64,
                "imageWidth": 64,
                "shapes": [
                    # Polygon-less grouped keypoints (group_id=1)
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[10, 10]],
                        "group_id": 1,
                    },
                    {
                        "label": "tail",
                        "shape_type": "point",
                        "points": [[20, 20]],
                        "group_id": 1,
                        "flags": {"visible": False},
                    },
                    # Box + missing keypoint (v=0) on group_id=2
                    {
                        "label": "mouse",
                        "shape_type": "rectangle",
                        "points": [[35, 35], [55, 55]],
                        "group_id": 2,
                    },
                    {
                        "label": "nose",
                        "shape_type": "point",
                        "points": [[40, 40]],
                        "group_id": 2,
                        "flags": {"visibility": 0},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    pose_out = tmp_path / "pose_yolo_out"
    pose_conv = Labelme2YOLO(
        str(pose_dir),
        pose_schema_path=str(schema_path),
        include_visibility=True,
        output_dir=pose_out,
    )
    pose_conv.convert(val_size=0.0, test_size=0.0)
    lbl_files = list((pose_out / "labels").rglob("*.txt"))
    assert len(lbl_files) == 1
    lines = [
        ln for ln in lbl_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines) == 2

    # 4. Multi-NDJSON stores in sibling subdirectories coexist without frame collision
    multi_root = tmp_path / "multi_ndjson"
    for sub in ("clip_a", "clip_b"):
        sub_dir = multi_root / sub
        sub_dir.mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(sub_dir / "clip_000000000.png")
        store = AnnotationStore(sub_dir / "clip_annotations.ndjson")
        store.put_frame(
            0,
            {
                "imagePath": "clip_000000000.png",
                "imageHeight": 32,
                "imageWidth": 32,
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "rectangle",
                        "points": [[2, 2], [20, 20]],
                    }
                ],
            },
        )
    multi_out = tmp_path / "multi_yolo_out"
    Labelme2YOLO(str(multi_root), recursive=True, output_dir=multi_out).convert(
        val_size=0.0, test_size=0.0
    )
    exported_imgs = list((multi_out / "images").rglob("*.png"))
    assert len(exported_imgs) == 2


def test_coco2yolo_keypoint_visibility_and_label_index_builder(tmp_path: Path) -> None:
    from annolid.annotation.coco2yolo import create_dataset
    from annolid.annotation.keypoint_visibility import (
        keypoint_visibility_from_shape_object,
        visibility_from_labelme_shape,
    )
    from annolid.datasets.builders.label_index_yolo import (
        build_yolo_from_label_index,
    )

    # Keypoint visibility parses "visible" key, string tokens & shape object description
    assert visibility_from_labelme_shape({"flags": {"visible": False}}) == 1
    assert visibility_from_labelme_shape({"flags": {"visibility": "occluded"}}) == 1
    assert visibility_from_labelme_shape({"flags": {"visibility": "missing"}}) == 0
    assert (
        keypoint_visibility_from_shape_object(
            SimpleNamespace(flags={"visible": False}, other_data=None, description="")
        )
        == 1
    )
    assert (
        keypoint_visibility_from_shape_object(
            SimpleNamespace(flags={}, other_data=None, description="1")
        )
        == 1
    )

    # coco2yolo.create_dataset produces portable data.yaml and rejects path traversal in dataset_type
    coco_root = tmp_path / "coco_in"
    (coco_root / "train").mkdir(parents=True)
    Image.new("RGB", (32, 32)).save(coco_root / "train" / "img0.png")
    (coco_root / "train" / "annotations.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img0.png", "width": 32, "height": 32}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [-2, 2, 40, 20],
                        "segmentation": [[0, 0, 35, 0, 35, 30, 0, 30]],
                        "area": 600,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 1, "name": "mouse"}],
            }
        ),
        encoding="utf-8",
    )
    yolo_out = tmp_path / "coco_yolo_out"
    with pytest.raises(ValueError):
        create_dataset(
            json_file=str(coco_root / "train" / "annotations.json"),
            results_dir=str(yolo_out),
            dataset_type="../escape",
        )
    create_dataset(
        json_file=str(coco_root / "train" / "annotations.json"),
        results_dir=str(yolo_out),
        dataset_type="train",
        is_segmentation=True,
    )
    data_cfg = yaml.safe_load((yolo_out / "data.yaml").read_text(encoding="utf-8"))
    assert data_cfg["path"] == "."
    assert data_cfg["train"] == "train/images"
    lbl_text = (yolo_out / "train" / "labels" / "img0.txt").read_text(encoding="utf-8")
    coords = [float(x) for x in lbl_text.strip().split()[1:]]
    assert all(0.0 <= c <= 1.0 for c in coords)

    # Label-index builder resolves relative paths against index_file.parent & ignores zones
    idx_root = tmp_path / "idx_ds"
    (idx_root / "frames").mkdir(parents=True)
    Image.new("RGB", (32, 32)).save(idx_root / "frames" / "f0.png")
    (idx_root / "frames" / "f0.json").write_text(
        json.dumps(
            {
                "imagePath": "f0.png",
                "imageHeight": 32,
                "imageWidth": 32,
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "rectangle",
                        "points": [[4, 4], [20, 20]],
                    },
                    {
                        "label": "zone_arena",
                        "shape_type": "point",
                        "points": [[16, 16]],
                        "flags": {"zone": True},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    index_file = idx_root / "dataset_index.jsonl"
    index_file.write_text(
        json.dumps({"json_path": "frames/f0.json", "image_path": "frames/f0.png"})
        + "\n",
        encoding="utf-8",
    )
    built_out = tmp_path / "built_from_idx"
    res = build_yolo_from_label_index(
        index_file=index_file,
        output_dir=built_out,
        val_size=0.0,
        test_size=0.0,
    )
    assert res["pairs_ok"] == 1
    assert res["task"] == "segmentation"
    assert (Path(str(res["dataset_dir"])) / "data.yaml").is_file()
    assert not (built_out / "logs").exists()


# ---------------------------------------------------------------------------
# Phase 5: GUI Training Manager, Dialogs, Converter, Colab, Inference & Registry
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Residual Risk Regressions (Batches R1, R2, R3)
# ---------------------------------------------------------------------------


def test_residual_r1_runtime_cli_tracker_tensorboard_and_realtime(
    tmp_path: Path,
) -> None:
    import pickle
    import struct

    from annolid.realtime.publisher import _sanitize_json_value
    from annolid.yolo.inference_utils import reset_ultralytics_tracker
    from annolid.yolo.runtime import validate_yolo_weight_source
    from annolid.yolo.tensorboard_logging import YOLORunTensorBoardLogger
    from annolid.yolo.ultralytics_cli import build_yolo_train_command

    # 1. URL scheme variants & YAML activation injection blocked
    for bad_url in ("https:/evil.example/model.pt", "grpc://evil.example/model.pt"):
        with pytest.raises(ValueError):
            validate_yolo_weight_source(bad_url)

    bad_yaml = tmp_path / "evil_model.yaml"
    bad_yaml.write_text(
        "nc: 1\nactivation: __import__('os').system('id')\n", encoding="utf-8"
    )
    with pytest.raises(ValueError):
        validate_yolo_weight_source(bad_yaml)

    # 2. Legacy multi-stream .pt with blocked callable in stream #2 & INST gadget rejected
    class _EvilReduce:
        def __reduce__(self):
            import os

            return (os.system, ("echo pwn",))

    multi_pt = tmp_path / "legacy_multi.pt"
    multi_pt.write_bytes(
        pickle.dumps({"ok": 1}, protocol=2) + pickle.dumps(_EvilReduce(), protocol=2)
    )
    with pytest.raises(ValueError):
        validate_yolo_weight_source(multi_pt)

    inst_pt = tmp_path / "inst_gadget.pt"
    inst_pt.write_bytes(b"(S'id'\nios\nsystem\n.")
    with pytest.raises(ValueError):
        validate_yolo_weight_source(inst_pt)

    # 3. CLI builder strips reserved cfg/mode overrides (case-insensitive), rejects newline injection,
    #    and supports resume without epochs/imgsz
    stripped_cmd = build_yolo_train_command(
        model="yolo11n.pt",
        data="data.yaml",
        overrides={"cfg": "/tmp/evil.yaml", "MODE": "val", "lr0": 0.005},
        yolo_cmd=["yolo"],
    )
    assert not any(tok.lower().startswith(("cfg=", "mode=")) for tok in stripped_cmd)
    assert "lr0=0.005" in stripped_cmd
    with pytest.raises(ValueError):
        build_yolo_train_command(
            model="yolo11n.pt",
            data="data.yaml",
            overrides={"optimizer": "SGD\nmode=val"},
            yolo_cmd=["yolo"],
        )
    resumed_cmd = build_yolo_train_command(
        model="last.pt",
        data="data.yaml",
        epochs=None,
        imgsz=None,
        resume=True,
        yolo_cmd=["yolo"],
    )
    assert "resume=True" in resumed_cmd
    assert not any(tok.startswith("epochs=") for tok in resumed_cmd)
    assert not any(tok.startswith("imgsz=") for tok in resumed_cmd)

    # 4. reset_ultralytics_tracker preserves predictor.trackers when clear_callbacks=False
    # and removes BoT-SORT ReID hook when clear_callbacks=True
    hook_removed: List[bool] = []
    tracker_reset_calls: List[bool] = []

    class _FakeHook:
        def remove(self) -> None:
            hook_removed.append(True)

    class _FakeEncoder:
        _hook = _FakeHook()
        _feats = ["cached"]

    class _FakeTracker:
        encoder = _FakeEncoder()

        def reset(self) -> None:
            tracker_reset_calls.append(True)

    fake_tracker = _FakeTracker()
    fake_predictor = SimpleNamespace(
        trackers=[fake_tracker],
        _hook=_FakeHook(),
        _feats=["pred_cached"],
        callbacks={"on_predict_start": [lambda *_a: None]},
    )
    fake_model = SimpleNamespace(predictor=fake_predictor, callbacks={})

    reset_ultralytics_tracker(fake_model, clear_callbacks=False)
    assert tracker_reset_calls == [True]
    assert hasattr(fake_predictor, "trackers")
    assert hook_removed == []

    reset_ultralytics_tracker(fake_model, clear_callbacks=True)
    assert len(hook_removed) == 2
    assert fake_predictor._feats is None
    assert fake_tracker.encoder._feats is None
    assert not hasattr(fake_predictor, "trackers")

    # 5. TensorBoard logger drops unterminated trailing CSV line during live poll, ingests on finalize()
    run_dir = tmp_path / "tb_run"
    run_dir.mkdir()
    results_csv = run_dir / "results.csv"
    results_csv.write_text(
        "epoch,train/box_loss,metrics/mAP50(B)\n"
        "1,0.50,0.40\n"
        "2,0.45,0.5",  # unterminated line (mid-write)
        encoding="utf-8",
    )
    logged_scalars: List[tuple[str, float, int]] = []

    class _FakeWriter:
        def add_scalar(self, tag: str, val: float, step: int) -> None:
            logged_scalars.append((tag, float(val), int(step)))

        def add_text(self, *_a: Any, **_kw: Any) -> None:
            return None

        def add_image(self, *_a: Any, **_kw: Any) -> None:
            return None

        def flush(self) -> None:
            return None

        def close(self) -> None:
            return None

    tb = YOLORunTensorBoardLogger(run_dir=run_dir)
    tb._writer = _FakeWriter()
    tb._writer_ready = True
    assert tb.poll_and_log_metrics() == (True, 1)
    assert tb._last_epoch_logged == 1
    tb.finalize(ok=True)
    assert tb._last_epoch_logged == 2
    assert any(step == 2 for _, _, step in logged_scalars)

    # 6. DetectionPublisher sanitizes NaN/Inf to strict JSON (no bare NaN tokens)
    sanitized = _sanitize_json_value(
        {"score": float("nan"), "vals": [1.0, float("inf"), -float("inf")]}
    )
    encoded = json.dumps(sanitized, allow_nan=False)
    assert json.loads(encoded) == {"score": None, "vals": [1.0, None, None]}
    del struct


def test_residual_r2_agent_sandbox_and_dataset_converters(
    tmp_path: Path,
) -> None:
    from annolid.annotation.coco2yolo import create_dataset as coco_create_dataset
    from annolid.annotation.labelme2yolo import Labelme2YOLO
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool
    from annolid.core.agent.tools.dataset import AnnolidDatasetPrepareTool
    from annolid.segmentation.dino_kpseg.dataset_specs import _parse_yolo_pose_line
    from annolid.yolo.dataset_prep import infer_flip_idx

    allowed = tmp_path / "workspace"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    # 1. AnnolidRunTool blocks --name traversal, --override cfg=, YAML override injection, and .jsonl escape
    tool = AnnolidRunTool(allowed_dir=allowed)
    with pytest.raises((PermissionError, ValueError)):
        tool._validate_argv_paths(
            [
                "train",
                "yolo",
                "--data",
                str(allowed / "data.yaml"),
                "--name",
                "../../outside",
            ],
            working_dir=allowed,
            allow_mutation=True,
        )
    with pytest.raises((PermissionError, ValueError)):
        tool._validate_argv_paths(
            [
                "train",
                "yolo",
                "--data",
                str(allowed / "data.yaml"),
                "--override",
                f"cfg={outside / 'evil.yaml'}",
            ],
            working_dir=allowed,
            allow_mutation=True,
        )

    evil_run_cfg = allowed / "run_cfg.yaml"
    evil_run_cfg.write_text(
        yaml.safe_dump({"override": [f"project={outside}"]}), encoding="utf-8"
    )
    with pytest.raises((PermissionError, ValueError)):
        tool._validate_argv_paths(
            ["train", "yolo", "--config", str(evil_run_cfg)],
            working_dir=allowed,
            allow_mutation=True,
        )

    escape_jsonl = allowed / "train.jsonl"
    escape_jsonl.write_text(
        json.dumps({"image": str(outside / "secret.jpg")}) + "\n", encoding="utf-8"
    )
    spec_yaml = allowed / "spec.yaml"
    spec_yaml.write_text(yaml.safe_dump({"train": "train.jsonl"}), encoding="utf-8")
    with pytest.raises((PermissionError, ValueError)):
        tool._validate_argv_paths(
            ["train", "dino_kpseg", "--data", str(spec_yaml)],
            working_dir=allowed,
            allow_mutation=True,
        )

    # 2. AnnolidDatasetPrepareTool blocks coco_to_yolo targeting source root
    coco_src = allowed / "coco_src"
    (coco_src / "train").mkdir(parents=True)
    (coco_src / "train" / "annotations.json").write_text(
        json.dumps({"images": [], "annotations": [], "categories": []}),
        encoding="utf-8",
    )
    import asyncio

    ds_tool = AnnolidDatasetPrepareTool(allowed_dir=allowed)
    res_err = json.loads(
        asyncio.run(
            ds_tool.execute(
                dataset_folder=str(coco_src),
                mode="coco_to_yolo",
                output_dir=str(coco_src),
                overwrite=True,
                allow_mutation=True,
            )
        )
    )
    assert res_err["ok"] is False
    assert "source" in res_err["error"].lower()

    # 3. infer_flip_idx preserves identity on non-directional midline names (no "bright"/"bleft"
    #    false matches), returns None on unpaired directional keypoints, and swaps paired L/R
    assert infer_flip_idx(
        {"kpt_shape": [3, 3], "kpt_names": ["nose", "bright", "bleft"]}
    ) == [0, 1, 2]
    assert (
        infer_flip_idx({"kpt_shape": [3, 3], "kpt_names": ["nose", "left_ear", "tail"]})
        is None
    )
    assert infer_flip_idx(
        {
            "kpt_shape": [4, 3],
            "kpt_names": ["nose", "left_ear", "right_ear", "tail"],
        }
    ) == [0, 2, 1, 3]

    # 4. _parse_yolo_pose_line(dims=2) marks (0, 0) as vis=0.0
    parsed_kpts = _parse_yolo_pose_line(
        "0 0.5 0.5 0.4 0.4 0.0 0.0 0.25 0.75".split(),
        kpt_count=2,
        dims=2,
    )
    assert parsed_kpts is not None
    assert float(parsed_kpts[0, 2]) == 0.0
    assert float(parsed_kpts[1, 2]) == 2.0

    # 5. coco2yolo rejects unknown string for is_segmentation
    with pytest.raises(ValueError):
        coco_create_dataset(
            json_file=str(coco_src / "train" / "annotations.json"),
            results_dir=str(tmp_path / "coco_bad_mode"),
            is_segmentation="invalid_mode",  # type: ignore[arg-type]
        )

    # 6. Labelme2YOLO.create_yolo_dataset_dirs clears stale data.yaml
    src_lm = tmp_path / "src_lm_empty"
    src_lm.mkdir()
    stale_ds = tmp_path / "stale_yolo"
    stale_ds.mkdir()
    stale_yaml = stale_ds / "data.yaml"
    stale_yaml.write_text("stale: true\n", encoding="utf-8")
    conv = Labelme2YOLO(json_dir=str(src_lm), output_dir=str(stale_ds))
    conv.create_yolo_dataset_dirs()
    assert not stale_yaml.exists()


def test_residual_r3_gui_registry_wizards_dashboard_and_colab(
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


# ---------------------------------------------------------------------------
# Second-Pass Residual Risk Regressions (Waves 1, 2, 3)
# ---------------------------------------------------------------------------


def test_second_pass_wave1_runtime_cli_inference_and_realtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import tarfile
    import zipfile

    import numpy as np

    from annolid.realtime.publisher import _sanitize_json_value
    from annolid.yolo.catalog import parse_yolo_weight_spec
    from annolid.yolo.inference_utils import reset_ultralytics_tracker
    from annolid.yolo.runtime import (
        export_yolo_weights,
        select_backend,
        validate_yolo_weight_source,
    )
    from annolid.yolo.ultralytics_cli import build_yolo_train_command

    # 1. Polyglot ZIP (prepended junk bytes), duplicate ZIP .pkl, and legacy TAR checkpoints blocked
    inner_zip = io.BytesIO()
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
    polyglot = tmp_path / "polyglot.pt"
    polyglot.write_bytes(b"JUNKPREFIX" + inner_zip.getvalue())
    with pytest.raises(ValueError, match="polyglot|offset 0"):
        validate_yolo_weight_source(str(polyglot))

    dup_zip = tmp_path / "dup_pkl.pt"
    with zipfile.ZipFile(dup_zip, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02}q\x00.")
        zf.writestr("archive/data.pkl", b"\x80\x02c_posixsubprocess\nfork_exec\n.")
    with pytest.raises(ValueError, match="duplicate"):
        validate_yolo_weight_source(str(dup_zip))

    tar_ckpt = tmp_path / "legacy_tar.pt"
    with tarfile.open(tar_ckpt, "w") as tf:
        payload = b"\x80\x02c_posixsubprocess\nfork_exec\n."
        info = tarfile.TarInfo("pickle")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="TAR"):
        validate_yolo_weight_source(str(tar_ckpt))

    # 2. Strict pickle allowlist blocks _posixsubprocess, torch.load, direct REDUCE(DetectionModel), and .pth/.ckpt
    for fname, raw_pkl in (
        ("evil_posix.pth", b"\x80\x02c_posixsubprocess\nfork_exec\n."),
        ("evil_torch_load.ckpt", b"\x80\x02ctorch\nload\n."),
        (
            "evil_reduce_model.pt",
            b"\x80\x02cultralytics.nn.tasks\nDetectionModel\n(X\x08evil.ymlq\x00tR.",
        ),
    ):
        p = tmp_path / fname
        with zipfile.ZipFile(p, "w") as zf:
            zf.writestr("archive/data.pkl", raw_pkl)
        with pytest.raises(ValueError):
            validate_yolo_weight_source(str(p))

    # 3. YAML config validation blocks nested activation, disallowed layers, invalid UTF-8, and quoted URLs
    nested_act = tmp_path / "nested_act.yaml"
    nested_act.write_text("cfg:\n  activation: nn.ReLU()\n", encoding="utf-8")
    with pytest.raises(ValueError, match="activation"):
        validate_yolo_weight_source(str(nested_act))

    bad_layer = tmp_path / "bad_layer.yaml"
    bad_layer.write_text(
        "nc: 1\nbackbone:\n  - [-1, 1, parse_model, [1]]\nhead: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="backbone|layer"):
        validate_yolo_weight_source(str(bad_layer))

    bad_utf8_yaml = tmp_path / "bad_utf8.yaml"
    bad_utf8_yaml.write_bytes(b"\xff\xfeactivation: __import__('os')\n")
    with pytest.raises(ValueError):
        validate_yolo_weight_source(str(bad_utf8_yaml))

    with pytest.raises(ValueError, match="quoted URL|Remote"):
        validate_yolo_weight_source("'https://evil.example/model.pt'")

    # 4. Sibling unified_path scale-stripped YAML is also inspected
    sibling_base = tmp_path / "yolo11.yaml"
    sibling_base.write_text("activation: nn.ReLU()\n", encoding="utf-8")
    scaled_yaml = tmp_path / "yolo11n.yaml"
    scaled_yaml.write_text("nc: 1\nbackbone: []\nhead: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="activation"):
        validate_yolo_weight_source(str(scaled_yaml))

    # 5. CLI device normalization + overrides["pretrained"] URL validation
    cmd = build_yolo_train_command(
        model="yolo11n.pt",
        data="data.yaml",
        epochs=1,
        imgsz=640,
        batch=4,
        device="auto",
        yolo_cmd=["yolo"],
    )
    assert "device=auto" not in cmd
    with pytest.raises(ValueError, match="remote URL"):
        build_yolo_train_command(
            model="yolo11n.pt",
            data="data.yaml",
            overrides={"pretrained": "https://evil.example/weights.pt"},
            yolo_cmd=["yolo"],
        )

    # 6. Direct .engine backend selection requires CUDA; export honors format= and CoreML half=True on CPU
    eng_file = tmp_path / "m.engine"
    eng_file.write_bytes(b"engine")
    with pytest.raises(RuntimeError, match="TensorRT"):
        select_backend(str(eng_file), device="cpu")

    seen_export: dict[str, Any] = {}

    class _FakeExportModel:
        def export(self, **kw: Any) -> str:
            seen_export.update(kw)
            return str(tmp_path / "m.mlpackage")

    local_pt = tmp_path / "local_export.pt"
    local_pt.write_bytes(b"pt")
    monkeypatch.setattr(
        "annolid.yolo.runtime.import_ultralytics_symbol",
        lambda *_a, **_kw: (lambda _p: _FakeExportModel()),
    )
    export_yolo_weights(str(local_pt), format="coreml", device="cpu", half=True)
    assert seen_export["format"] == "coreml"
    assert seen_export["half"] is True

    # 7. Catalog parses yolo12* and yoloe-v8*, tracker reset preserves list vid_path, publisher handles numpy
    assert parse_yolo_weight_spec("yolo12s-cls.pt") is not None
    assert parse_yolo_weight_spec("yoloe-v8s-seg.pt") is not None

    pred = SimpleNamespace(trackers=[object()], vid_path=["a.mp4", "b.mp4"])
    fake_model = SimpleNamespace(predictor=pred, callbacks={})
    reset_ultralytics_tracker(fake_model)
    assert pred.vid_path == [None, None]

    sanitized = _sanitize_json_value(
        {
            "flag": np.bool_(True),
            "count": np.int64(7),
            "score": np.float32(0.75),
            "arr": np.array([1.0, float("nan")]),
        }
    )
    assert sanitized["flag"] is True
    assert sanitized["count"] == 7
    assert sanitized["score"] == pytest.approx(0.75)
    assert sanitized["arr"] == [1.0, None]


def test_second_pass_wave2_sandbox_and_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2
    import numpy as np

    from annolid.annotation.coco2yolo import create_dataset as create_coco_yolo_dataset
    from annolid.annotation.labelme2yolo import Labelme2YOLO
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool
    from annolid.core.agent.tools.dataset import inspect_dataset_folder
    from annolid.datasets.builders.label_index_yolo import build_yolo_from_label_index
    from annolid.segmentation.dino_kpseg.dataset_specs import (
        _parse_yolo_pose_line,
        load_coco_pose_spec,
        materialize_coco_pose_as_yolo,
    )
    from annolid.services.dataset_audit import (
        _is_yolo_yaml_dict,
        audit_coco_dataset,
        detect_training_dataset_format,
    )
    from annolid.services.dataset_split import split_dataset_by_group
    from annolid.utils.annotation_store import AnnotationStore
    from annolid.yolo.dataset_prep import YOLODatasetError, prepare_yolo_dataset

    # 1. Agent sandbox: leading-dash YAML keys, decoy CWD relative escape, --da/--data non-yaml, symlinked labels/
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    secret = outside / "secret.yaml"
    secret.write_text("secret: 1\n", encoding="utf-8")

    run_tool = AnnolidRunTool(allowed_dir=allowed, allowed_read_roots=[allowed])

    # Leading-dash YAML key bypass blocked
    dash_cfg = allowed / "dash_cfg.yaml"
    dash_cfg.write_text(
        f"--project: {outside}\n--override:\n  - data={secret}\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        run_tool._validate_argv_paths(
            ["train", "yolo", "--config", str(dash_cfg)],
            working_dir=allowed,
            allow_mutation=True,
        )

    # Abbreviated --da and non-.yaml --data files still inspected
    non_yaml = allowed / "spec.txt"
    non_yaml.write_text(f"path: {outside}\ntrain: images\n", encoding="utf-8")
    with pytest.raises(PermissionError):
        run_tool._validate_argv_paths(
            ["train", "yolo", "--da", str(non_yaml)],
            working_dir=allowed,
            allow_mutation=True,
        )

    # Symlinked labels/ sibling directory blocked
    ds_sym = allowed / "ds_sym"
    (ds_sym / "images" / "train").mkdir(parents=True)
    (ds_sym / "images" / "train" / "a.jpg").write_bytes(b"img")
    (ds_sym / "labels").mkdir(parents=True)
    (outside / "ext_lbls").mkdir()
    (outside / "ext_lbls" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (ds_sym / "labels" / "train").symlink_to(outside / "ext_lbls")
    sym_yaml = ds_sym / "data.yaml"
    sym_yaml.write_text(
        "path: .\ntrain: images/train\nval: images/train\nnames:\n  0: mouse\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        run_tool._validate_argv_paths(
            ["train", "yolo", "--data", str(sym_yaml)],
            working_dir=allowed,
            allow_mutation=True,
        )

    # DatasetTool blocks LabelMe imagePath symlink escape
    lm_dir = allowed / "lm_escape"
    lm_dir.mkdir()
    ext_img = outside / "secret.png"
    cv2.imwrite(str(ext_img), np.zeros((16, 16, 3), dtype=np.uint8))
    (lm_dir / "f0.json").write_text(
        json.dumps(
            {
                "imagePath": str(ext_img),
                "imageWidth": 16,
                "imageHeight": 16,
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        inspect_dataset_folder(
            lm_dir,
            allowed_read_roots=[allowed],
        )

    # 2. YOLO pose line validation rejects trailing tokens & NaN; COCO pose keeps test_ann & vis=1 for v in (0, 1.5)
    assert (
        _parse_yolo_pose_line(
            "0 0.5 0.5 0.2 0.2 0.5 0.5 2 extra".split(), kpt_count=1, dims=3
        )
        is None
    )
    assert (
        _parse_yolo_pose_line(
            "0 nan 0.5 0.2 0.2 0.5 0.5 2".split(), kpt_count=1, dims=3
        )
        is None
    )

    coco_pose_dir = tmp_path / "coco_pose"
    (coco_pose_dir / "images").mkdir(parents=True)
    cv2.imwrite(
        str(coco_pose_dir / "images" / "im1.png"), np.zeros((32, 32, 3), dtype=np.uint8)
    )
    ann_payload = {
        "images": [{"id": 1, "file_name": "im1.png", "width": 32, "height": 32}],
        "categories": [{"id": 2, "name": "mouse", "keypoints": ["nose"]}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 2,
                "bbox": [4, 4, 16, 16],
                "keypoints": [10, 10, 0.4],
                "num_keypoints": 1,
            }
        ],
    }
    for split_n in ("train.json", "val.json", "test.json"):
        (coco_pose_dir / split_n).write_text(json.dumps(ann_payload), encoding="utf-8")
    spec_yaml = coco_pose_dir / "coco_spec.yaml"
    spec_yaml.write_text(
        "format: coco\npath: .\nimage_root: images\ntrain: train.json\n"
        "val: val.json\ntest: test.json\n",
        encoding="utf-8",
    )
    spec = load_coco_pose_spec(spec_yaml)
    assert spec.test_ann is not None
    mat_out = tmp_path / "coco_pose_yolo"
    mat_yaml = materialize_coco_pose_as_yolo(spec=spec, output_dir=mat_out)
    lbl_files = list((mat_out / "labels" / "train").glob("*.txt"))
    assert len(lbl_files) == 1
    lbl_txt = lbl_files[0].read_text(encoding="utf-8")
    assert lbl_txt.strip().endswith(" 1")
    mat_cfg = yaml.safe_load(mat_yaml.read_text(encoding="utf-8"))
    assert "test" in mat_cfg

    # 3. Labelme2YOLO dual-storage deduplication (video_frame_000001.json vs video_annotations.ndjson) & zero-extent drop
    dual_dir = tmp_path / "dual_lm"
    dual_dir.mkdir()
    img_path = dual_dir / "clip_frame_000001.png"
    cv2.imwrite(str(img_path), np.zeros((32, 32, 3), dtype=np.uint8))
    (dual_dir / "clip_frame_000001.json").write_text(
        json.dumps(
            {
                "imagePath": "clip_frame_000001.png",
                "imageWidth": 32,
                "imageHeight": 32,
                "shapes": [
                    {
                        "label": "mouse",
                        "shape_type": "rectangle",
                        "points": [[4, 4], [20, 20]],
                    },
                    {
                        "label": "oob",
                        "shape_type": "rectangle",
                        "points": [[-50, -50], [-10, -10]],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    store = AnnotationStore(dual_dir / "clip_annotations.ndjson")
    store.append_frame(
        {
            "frame": 1,
            "imagePath": "clip_frame_000001.png",
            "imageWidth": 32,
            "imageHeight": 32,
            "shapes": [
                {
                    "label": "mouse",
                    "shape_type": "rectangle",
                    "points": [[2, 2], [10, 10]],
                }
            ],
        }
    )
    dual_out = tmp_path / "dual_lm_yolo"
    conv = Labelme2YOLO(str(dual_dir), to_seg=False, output_dir=dual_out)
    conv.convert(val_size=0.0, test_size=0.0)
    out_imgs = list((dual_out / "images" / "train").glob("*.png"))
    assert len(out_imgs) == 1
    out_lbl_files = list((dual_out / "labels" / "train").glob("*.txt"))
    assert len(out_lbl_files) == 1
    out_lbls = out_lbl_files[0].read_text(encoding="utf-8").splitlines()
    assert len(out_lbls) == 1  # out-of-bounds zero-extent rectangle dropped

    # 4. dataset_prep rejects invalid kpt_shape, dataset_audit rejects COCO spec YAML & keeps relative file_names
    bad_kpt_yaml = _make_minimal_yolo_dataset(tmp_path / "bad_kpt", task="pose")
    bad_cfg = yaml.safe_load(bad_kpt_yaml.read_text(encoding="utf-8"))
    bad_cfg["kpt_shape"] = [0, 3]
    bad_kpt_yaml.write_text(yaml.safe_dump(bad_cfg), encoding="utf-8")
    with pytest.raises(YOLODatasetError, match="kpt_shape"):
        prepare_yolo_dataset(str(bad_kpt_yaml), expected_task="pose")

    spec_with_names = tmp_path / "coco_with_names.yaml"
    spec_with_names.write_text(
        "format: coco\ntrain_ann: train.json\nnames:\n  0: mouse\n",
        encoding="utf-8",
    )
    assert (
        _is_yolo_yaml_dict(
            {"format": "coco", "train_ann": "train.json", "names": {0: "mouse"}}
        )
        is False
    )
    assert detect_training_dataset_format(spec_with_names)[0] != "yolo"

    coco_rel = tmp_path / "coco_rel"
    (coco_rel / "cam1").mkdir(parents=True)
    (coco_rel / "cam2").mkdir(parents=True)
    cv2.imwrite(
        str(coco_rel / "cam1" / "frame0.png"), np.zeros((16, 16, 3), dtype=np.uint8)
    )
    cv2.imwrite(
        str(coco_rel / "cam2" / "frame0.png"), np.zeros((16, 16, 3), dtype=np.uint8)
    )
    (coco_rel / "annotations.json").write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "cam1/frame0.png",
                        "width": 16,
                        "height": 16,
                    },
                    {
                        "id": 2,
                        "file_name": "cam2/frame0.png",
                        "width": 16,
                        "height": 16,
                    },
                ],
                "categories": [{"id": 1, "name": "mouse"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [2, 2, 6, 6],
                        "area": 36,
                    },
                    {
                        "id": 2,
                        "image_id": 2,
                        "category_id": 1,
                        "bbox": [2, 2, 6, 6],
                        "area": 36,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    _coco_summary, coco_issues = audit_coco_dataset(coco_rel / "annotations.json")
    assert not any(
        "duplicate" in str(issue.get("code") or "").lower() for issue in coco_issues
    )

    # 5. COCO2YOLO multi-split class alignment & dataset_split preserves task + cleans stale valid/
    c2y_root = tmp_path / "c2y"
    (c2y_root / "train").mkdir(parents=True)
    (c2y_root / "valid").mkdir(parents=True)
    cv2.imwrite(
        str(c2y_root / "train" / "a.png"), np.zeros((16, 16, 3), dtype=np.uint8)
    )
    cv2.imwrite(
        str(c2y_root / "valid" / "b.png"), np.zeros((16, 16, 3), dtype=np.uint8)
    )
    (c2y_root / "train" / "annotations.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.png", "width": 16, "height": 16}],
                "categories": [
                    {"id": 1, "name": "cat"},
                    {"id": 2, "name": "dog"},
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 2, "bbox": [2, 2, 6, 6]}
                ],
            }
        ),
        encoding="utf-8",
    )
    (c2y_root / "valid" / "annotations.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "b.png", "width": 16, "height": 16}],
                "categories": [{"id": 9, "name": "dog"}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 9, "bbox": [2, 2, 6, 6]}
                ],
            }
        ),
        encoding="utf-8",
    )
    c2y_out = tmp_path / "c2y_out"
    create_coco_yolo_dataset(
        json_file=str(c2y_root / "train" / "annotations.json"),
        results_dir=str(c2y_out),
        dataset_type="train",
    )
    create_coco_yolo_dataset(
        json_file=str(c2y_root / "valid" / "annotations.json"),
        results_dir=str(c2y_out),
        dataset_type="valid",
    )
    val_lbl = (c2y_out / "valid" / "labels" / "b.txt").read_text(encoding="utf-8")
    assert val_lbl.startswith("1 ")  # aligned to "dog" == index 1
    c2y_yaml = yaml.safe_load((c2y_out / "data.yaml").read_text(encoding="utf-8"))
    assert c2y_yaml.get("val") == "valid/images"

    # label_index_yolo preserves source-group subdirs under staging_dir
    grp_root = tmp_path / "grp_idx"
    for vid in ("vidA", "vidB"):
        (grp_root / vid).mkdir(parents=True)
        cv2.imwrite(
            str(grp_root / vid / "f0.png"), np.zeros((16, 16, 3), dtype=np.uint8)
        )
        (grp_root / vid / "f0.json").write_text(
            json.dumps(
                {
                    "imagePath": "f0.png",
                    "imageWidth": 16,
                    "imageHeight": 16,
                    "shapes": [
                        {
                            "label": "mouse",
                            "shape_type": "rectangle",
                            "points": [[2, 2], [10, 10]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
    grp_idx_file = grp_root / "index.jsonl"
    grp_idx_file.write_text(
        "\n".join(
            json.dumps({"json_path": f"{vid}/f0.json", "image_path": f"{vid}/f0.png"})
            for vid in ("vidA", "vidB")
        )
        + "\n",
        encoding="utf-8",
    )
    grp_res = build_yolo_from_label_index(
        index_file=grp_idx_file,
        output_dir=tmp_path / "grp_out",
        val_size=0.5,
        test_size=0.0,
    )
    assert grp_res["pairs_ok"] == 2

    # split_dataset_by_group preserves task metadata and removes stale images/valid/ dir
    split_src = _make_minimal_yolo_dataset(tmp_path / "split_src", task="segment")
    src_cfg = yaml.safe_load(split_src.read_text(encoding="utf-8"))
    src_cfg["task"] = "segment"
    split_src.write_text(yaml.safe_dump(src_cfg), encoding="utf-8")
    split_out = tmp_path / "split_out"
    (split_out / "images" / "valid").mkdir(parents=True)
    (split_out / "images" / "valid" / "stale.png").write_bytes(b"stale")
    split_dataset_by_group(
        split_src,
        output_dir=split_out,
        val_ratio=0.5,
        test_ratio=0.0,
    )
    assert not (split_out / "images" / "valid").exists()
    out_cfg = yaml.safe_load((split_out / "data.yaml").read_text(encoding="utf-8"))
    assert out_cfg.get("task") == "segment"


def test_second_pass_wave3_gui_wizards_dashboard_and_colab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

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
