"""Regression tests for Mask R-CNN, HRNet pose training/ONNX export, YOLO inference/TB logging, and embedding search cache."""

from __future__ import annotations

import json

import logging


from pathlib import Path


import sys

import types


from dataclasses import dataclass, field

from typing import Any, List, Tuple

import cv2

import numpy as np


import pytest

import torch


def test_maskrcnn_train_ddp_assignment_and_test_only_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eval_calls: List[int] = []
    train_calls: List[int] = []
    # Stub legacy maskrcnn.engine (which pulls in legacy coco_eval.py) to isolate train.py.
    monkeypatch.setitem(
        sys.modules,
        "annolid.segmentation.maskrcnn.engine",
        types.SimpleNamespace(
            train_one_epoch=lambda *_a, **_kw: train_calls.append(1),
            evaluate=lambda *_a, **_kw: eval_calls.append(1),
        ),
    )
    sys.modules.pop("annolid.segmentation.maskrcnn.train", None)
    from annolid.segmentation.maskrcnn import train as mrcnn_train

    ddp_called: List[Any] = []

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

    class _FakeDDP(torch.nn.Module):
        def __init__(self, mod, device_ids=None) -> None:
            super().__init__()
            self.module = mod
            ddp_called.append(device_ids)

    class _TinyDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int):
            return torch.zeros(3, 4, 4), {"idx": idx}

    monkeypatch.setattr(mrcnn_train.utils, "init_distributed_mode", lambda _a: None)
    monkeypatch.setattr(
        mrcnn_train,
        "get_dataset",
        lambda *_a, **_kw: (_TinyDataset(), 2),
    )
    monkeypatch.setattr(
        mrcnn_train.torch.utils.data.distributed,
        "DistributedSampler",
        lambda ds: torch.utils.data.SequentialSampler(ds),
    )
    monkeypatch.setattr(mrcnn_train, "get_maskrcnn_model", lambda _nc: _DummyModel())
    monkeypatch.setattr(
        mrcnn_train.torch.nn.parallel, "DistributedDataParallel", _FakeDDP
    )
    monkeypatch.setattr(
        mrcnn_train, "evaluate", lambda *_a, **_kw: eval_calls.append(1)
    )
    monkeypatch.setattr(
        mrcnn_train, "train_one_epoch", lambda *_a, **_kw: train_calls.append(1)
    )

    args = types.SimpleNamespace(
        data_path=".",
        dataset="coco",
        model="maskrcnn_resnet50_fpn",
        device="cpu",
        batch_size=1,
        epochs=2,
        workers=0,
        lr=0.01,
        momentum=0.9,
        weight_decay=1e-4,
        lr_steps=[1],
        lr_gamma=0.1,
        print_freq=1,
        output_dir="",
        resume="",
        start_epoch=0,
        aspect_ratio_group_factor=-1,
        test_only=True,
        pretrained=False,
        distributed=True,
        gpu=0,
    )
    mrcnn_train.main(args)
    assert ddp_called == [[0]]
    assert len(eval_calls) == 1
    assert len(train_calls) == 0


def test_hrnet_onnx_tmp_cleanup_and_export_error_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose import hrnet
    from annolid.pose.dataset import PoseSample

    # 1. export_topdown_onnx cleans up .onnx.tmp on failure
    ckpt = tmp_path / "best.pt"
    cfg = hrnet.TopDownPoseConfig(
        num_keypoints=2,
        backbone="shufflenet_v2",
        input_size=(64, 64),
        pretrained=False,
        keypoint_names=("nose", "tail"),
    )
    model = hrnet.TopDownPoseNet(cfg)
    torch.save({"config": cfg.to_dict(), "model_state": model.state_dict()}, ckpt)

    out_onnx = tmp_path / "best.onnx"
    tmp_onnx = out_onnx.with_suffix(".onnx.tmp")

    def _boom_export(_m, _args, f_path, **_kw):
        Path(f_path).write_bytes(b"partial-onnx")
        raise RuntimeError("synthetic export error")

    monkeypatch.setattr(torch.onnx, "export", _boom_export)
    with pytest.raises(RuntimeError, match="synthetic export error"):
        hrnet.export_topdown_onnx(ckpt, out_onnx)
    assert not tmp_onnx.exists()
    assert not out_onnx.exists()

    # 2. quantize_topdown_onnx_int8 cleans up .onnx.tmp on failure
    fp32_onnx = tmp_path / "fp32.onnx"
    fp32_onnx.write_bytes(b"fake")
    fp32_onnx.with_suffix(".json").write_text(
        json.dumps({"config": cfg.to_dict()}), encoding="utf-8"
    )
    int8_onnx = tmp_path / "int8.onnx"
    tmp_int8 = int8_onnx.with_suffix(".onnx.tmp")

    class _FakeReader:
        pass

    def _boom_quant(**kw):
        Path(kw["model_output"]).write_bytes(b"partial-int8")
        raise RuntimeError("synthetic quant failure")

    fake_ort_quant = types.SimpleNamespace(
        CalibrationDataReader=_FakeReader,
        QuantFormat=types.SimpleNamespace(QDQ="QDQ"),
        QuantType=types.SimpleNamespace(QUInt8="QUInt8", QInt8="QInt8"),
        quantize_static=_boom_quant,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime.quantization", fake_ort_quant)
    with pytest.raises(RuntimeError, match="synthetic quant failure"):
        hrnet.quantize_topdown_onnx_int8(
            fp32_onnx,
            int8_onnx,
            calibration_crops_rgb=[np.zeros((64, 64, 3), dtype=np.uint8)],
        )
    assert not tmp_int8.exists()

    # 3. train_topdown_pose logs warning when ONNX export fails instead of silent swallow
    img_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    kps = np.array([[[20.0, 20.0, 2.0], [44.0, 44.0, 2.0]]], dtype=np.float32)
    sample = PoseSample(
        image_path=None, frame_index=0, keypoints_xyv=kps, image_rgb=img_rgb
    )
    schema = PoseSchema(keypoints=["nose", "tail"], edges=[("nose", "tail")])
    captured_warnings: List[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_warnings.append(record.getMessage())

    handler = _ListHandler(level=logging.WARNING)
    hrnet.logger.addHandler(handler)
    try:
        res = hrnet.train_topdown_pose(
            [sample],
            [sample],
            tmp_path / "train_out",
            pose_schema=schema,
            config=hrnet.TopDownTrainConfig(
                backbone="shufflenet_v2",
                pretrained=False,
                input_size=(64, 64),
                epochs=1,
                batch_size=1,
                device="cpu",
                export_onnx=True,
                val_interval=1,
            ),
        )
    finally:
        hrnet.logger.removeHandler(handler)
    assert res.onnx_path is None
    assert any("ONNX export failed" in msg for msg in captured_warnings)

    # 4. MPS fp16 autocast logs a warning and falls back to float32 (no crash);
    #    CUDA fp16 constructs torch.amp.GradScaler("cuda").
    import inspect

    src_train = inspect.getsource(hrnet.train_topdown_pose)
    assert 'torch.amp.GradScaler("cuda")' in src_train
    assert "scaler.scale(loss).backward()" in src_train
    assert "scaler.unscale_(optimizer)" in src_train
    assert "scaler.step(optimizer)" in src_train
    assert "scaler.update()" in src_train

    mps_warnings: List[str] = []

    class _MpsHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            mps_warnings.append(record.getMessage())

    mps_handler = _MpsHandler(level=logging.WARNING)
    hrnet.logger.addHandler(mps_handler)
    # Simulate resolve_torch_device returning an MPS-like device while keeping actual tensors on CPU
    # by verifying the warning path when device.type == "mps" on real MPS or monkeypatched check.
    orig_resolve = __import__(
        "annolid.pose.trainer", fromlist=["resolve_torch_device"]
    ).resolve_torch_device
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            hrnet.train_topdown_pose(
                [sample],
                [sample],
                tmp_path / "train_mps",
                pose_schema=schema,
                config=hrnet.TopDownTrainConfig(
                    backbone="shufflenet_v2",
                    pretrained=False,
                    input_size=(64, 64),
                    epochs=1,
                    batch_size=1,
                    device="mps",
                    amp_dtype="float16",
                    export_onnx=False,
                    val_interval=1,
                ),
            )
            assert any("float16" in msg and "MPS" in msg for msg in mps_warnings)
        finally:
            hrnet.logger.removeHandler(mps_handler)
    else:
        hrnet.logger.removeHandler(mps_handler)
    del orig_resolve, caplog


def test_load_video_pose_samples_releases_video_capture_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.pose import dataset as pose_ds

    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"stub")
    ann_dir = tmp_path / "clip"
    ann_dir.mkdir()
    (ann_dir / "clip_000000000.json").write_text(
        json.dumps(
            {
                "shapes": [
                    {"label": "nose", "shape_type": "point", "points": [[10.0, 10.0]]}
                ]
            }
        ),
        encoding="utf-8",
    )
    bad_schema = tmp_path / "broken_schema.json"
    bad_schema.write_text("{not valid json", encoding="utf-8")

    released: List[bool] = []

    class _StubCap:
        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 64.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 48.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 5.0
            return 0.0

        def release(self) -> None:
            released.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", lambda _p: _StubCap())
    with pytest.raises(Exception):
        pose_ds.load_video_pose_samples(vid, ann_dir, pose_schema=bad_schema)
    assert released == [True]


def test_yolo_infer_flip_idx_word_boundary_regexes() -> None:
    from annolid.yolo.dataset_prep import infer_flip_idx

    cfg = {
        "kpt_shape": [14, 3],
        "kpt_names": [
            "nose",
            "frontal_r_ear",
            "frontal_l_ear",
            "left_paw",
            "right_paw",
            "l_hip",
            "r_hip",
            "l-ankle",
            "r-ankle",
            "eye_l",
            "eye_r",
            "wing-l",
            "wing-r",
            "tail_base",
        ],
    }
    flip = infer_flip_idx(cfg)
    assert flip == [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 13]

    # Words with embedded "left"/"l_"/"_l" must NOT be corrupted!
    cfg_edge = {
        "kpt_shape": [3, 3],
        "kpt_names": ["cleft_lip", "ear_lateral", "tail_tip"],
    }
    assert infer_flip_idx(cfg_edge) == [0, 1, 2]


def test_yolo_tb_logger_strips_whitespace_and_logs_all_unseen_epochs(
    tmp_path: Path,
) -> None:
    from annolid.yolo.tensorboard_logging import YOLORunTensorBoardLogger

    @dataclass
    class _StubWriter:
        scalars: List[Tuple[str, float, int]] = field(default_factory=list)
        texts: List[Tuple[str, str, int]] = field(default_factory=list)

        def add_scalar(self, tag: str, val: float, step: int) -> None:
            self.scalars.append((tag, float(val), int(step)))

        def add_text(self, tag: str, text: str, step: int) -> None:
            self.texts.append((tag, str(text), int(step)))

        def flush(self) -> None:
            pass

        def close(self) -> None:
            pass

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    # Ultralytics-style whitespace-padded headers & values with 3 epochs at once.
    (run_dir / "results.csv").write_text(
        "                  epoch,         train/box_loss,       metrics/mAP50(B)\n"
        "                      0,                1.50000,                0.10000\n"
        "                      1,                1.10000,                0.35000\n"
        "                      2,                0.80000,                0.60000\n",
        encoding="utf-8",
    )
    writer = _StubWriter()
    tb = YOLORunTensorBoardLogger(run_dir=run_dir, writer=writer)

    logged, last_ep = tb.poll_and_log_metrics()
    assert logged is True
    assert last_ep == 2

    loss_steps = [
        (step, val)
        for tag, val, step in writer.scalars
        if tag == "ultralytics/train/box_loss"
    ]
    assert loss_steps == [(0, 1.5), (1, 1.1), (2, 0.8)]

    # Second poll with no new epochs logs nothing.
    before = len(writer.scalars)
    logged2, last_ep2 = tb.poll_and_log_metrics()
    assert logged2 is False
    assert last_ep2 == 2
    assert len(writer.scalars) == before


def test_embedding_search_cache_path_invalidates_on_annotation_edits(
    tmp_path: Path,
) -> None:
    from annolid.services.embedding_search import default_video_index_cache_path

    vid = tmp_path / "demo.mp4"
    vid.write_bytes(b"video-bytes")
    ann_dir = tmp_path / "demo"
    ann_dir.mkdir()
    j0 = ann_dir / "demo_000000000.json"
    j0.write_text('{"shapes": []}', encoding="utf-8")

    # overlay_shapes=True: editing JSON invalidates cache path.
    p1 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=True,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    j0.write_text('{"shapes": [{"label": "mouse"}]}', encoding="utf-8")
    p2 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=True,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    assert p1 != p2

    # Adding/updating *_annotations.ndjson also invalidates cache path.
    ndjson_path = ann_dir / "demo_annotations.ndjson"
    ndjson_path.write_text('{"frame": 0, "shapes": []}\n', encoding="utf-8")
    p3 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=True,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    assert p3 != p2

    # overlay_shapes=False: annotation edits do NOT alter cache path.
    p_no1 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=False,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    j0.write_text(
        '{"shapes": [{"label": "mouse2"}, {"label": "mouse3"}]}', encoding="utf-8"
    )
    p_no2 = default_video_index_cache_path(
        video_path=vid,
        backend_key=("embeddinggemma2_onnx", "q4"),
        stride=1,
        max_frames=10,
        clip_frames=1,
        overlay_shapes=False,
        annotation_dir=ann_dir,
        cache_dir=tmp_path / "cache",
    )
    assert p_no1 == p_no2


def test_maskrcnn_coco_eval_and_engine_pytorch2_cpu(tmp_path: Path) -> None:
    """Verify maskrcnn coco_eval & engine import and run on CPU under PyTorch 2.x."""
    from pycocotools.coco import COCO

    from annolid.segmentation.maskrcnn import coco_eval as maskrcnn_coco_eval
    from annolid.segmentation.maskrcnn import engine as maskrcnn_engine

    # 1. CocoEvaluator + loadRes with JSON string path (previously crashed on torch._six)
    coco_gt = COCO()
    coco_gt.dataset = {
        "images": [{"id": 1, "width": 32, "height": 32}],
        "categories": [{"id": 1, "name": "mouse"}],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [4.0, 4.0, 12.0, 12.0],
                "area": 144.0,
                "iscrowd": 0,
                "segmentation": [[4.0, 4.0, 16.0, 4.0, 16.0, 16.0, 4.0, 16.0]],
            }
        ],
    }
    coco_gt.createIndex()

    res_json = tmp_path / "det_results.json"
    res_json.write_text(
        json.dumps(
            [
                {
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [4.0, 4.0, 12.0, 12.0],
                    "score": 0.95,
                }
            ]
        ),
        encoding="utf-8",
    )
    loaded = maskrcnn_coco_eval.loadRes(coco_gt, str(res_json))
    assert len(loaded.dataset["annotations"]) == 1

    # 2. engine.evaluate on CPU skips cuda.synchronize() and restores num_threads on error
    class _FakeDataset:
        def __init__(self) -> None:
            self.coco = coco_gt

        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int):
            del idx
            img = torch.zeros((3, 32, 32), dtype=torch.float32)
            target = {
                "boxes": torch.tensor([[4.0, 4.0, 16.0, 16.0]], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.int64),
                "image_id": torch.tensor([1], dtype=torch.int64),
                "area": torch.tensor([144.0], dtype=torch.float32),
                "iscrowd": torch.tensor([0], dtype=torch.int64),
            }
            return img, target

    class _FakeLoader:
        def __init__(self, ds) -> None:
            self.dataset = ds

        def __len__(self) -> int:
            return 1

        def __iter__(self):
            img, target = self.dataset[0]
            yield ([img], [target])

    class _DummyModel(torch.nn.Module):
        def forward(self, images):
            del images
            return [
                {
                    "boxes": torch.tensor(
                        [[4.0, 4.0, 16.0, 16.0]], dtype=torch.float32
                    ),
                    "labels": torch.tensor([1], dtype=torch.int64),
                    "scores": torch.tensor([0.95], dtype=torch.float32),
                }
            ]

    orig_threads = torch.get_num_threads()
    evaluator = maskrcnn_engine.evaluate(
        _DummyModel(), _FakeLoader(_FakeDataset()), device=torch.device("cpu")
    )
    assert "bbox" in evaluator.coco_eval
    assert torch.get_num_threads() == orig_threads

    # Error path must still restore torch thread count via finally
    class _BoomModel(torch.nn.Module):
        def forward(self, images):
            del images
            raise RuntimeError("synthetic eval error")

    with pytest.raises(RuntimeError, match="synthetic eval error"):
        maskrcnn_engine.evaluate(
            _BoomModel(), _FakeLoader(_FakeDataset()), device=torch.device("cpu")
        )
    assert torch.get_num_threads() == orig_threads


def test_topdown_hrnet_cuda_fp16_executes_grad_scaler_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise CUDA fp16 GradScaler path deterministically even on CPU/macOS hosts."""
    import contextlib

    from annolid.annotation.pose_schema import PoseSchema
    from annolid.pose import hrnet
    from annolid.pose.dataset import PoseSample

    scaler_events: List[str] = []
    autocast_calls: List[Tuple[str, object]] = []

    class _CudaProxyDevice:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    cpu_dev = torch.device("cpu")
    orig_module_to = torch.nn.Module.to
    orig_tensor_to = torch.Tensor.to

    def _patched_module_to(self, *args, **kwargs):
        new_args = tuple(
            cpu_dev if isinstance(a, _CudaProxyDevice) else a for a in args
        )
        if isinstance(kwargs.get("device"), _CudaProxyDevice):
            kwargs = dict(kwargs, device=cpu_dev)
        return orig_module_to(self, *new_args, **kwargs)

    def _patched_tensor_to(self, *args, **kwargs):
        new_args = tuple(
            cpu_dev if isinstance(a, _CudaProxyDevice) else a for a in args
        )
        if isinstance(kwargs.get("device"), _CudaProxyDevice):
            kwargs = dict(kwargs, device=cpu_dev)
        return orig_tensor_to(self, *new_args, **kwargs)

    class _SpyGradScaler:
        def __init__(self, device_type: str = "cuda", *args, **kwargs) -> None:
            del args, kwargs
            scaler_events.append(f"init:{device_type}")

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            scaler_events.append("scale")
            return loss

        def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
            del optimizer
            scaler_events.append("unscale")

        def step(self, optimizer: torch.optim.Optimizer) -> None:
            scaler_events.append("step")
            optimizer.step()

        def update(self) -> None:
            scaler_events.append("update")

    @contextlib.contextmanager
    def _spy_autocast(device_type: str, dtype=None, **kwargs):
        del kwargs
        autocast_calls.append((device_type, dtype))
        yield

    from annolid.pose import trainer as pose_trainer

    monkeypatch.setattr(
        pose_trainer, "resolve_torch_device", lambda _d: _CudaProxyDevice()
    )
    monkeypatch.setattr(torch.nn.Module, "to", _patched_module_to)
    monkeypatch.setattr(torch.Tensor, "to", _patched_tensor_to)
    monkeypatch.setattr(torch.amp, "GradScaler", _SpyGradScaler)
    monkeypatch.setattr(torch, "autocast", _spy_autocast)

    img_rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    kps = np.array([[[20.0, 20.0, 2.0], [44.0, 44.0, 2.0]]], dtype=np.float32)
    sample = PoseSample(
        image_path=None, frame_index=0, keypoints_xyv=kps, image_rgb=img_rgb
    )
    schema = PoseSchema(keypoints=["nose", "tail"], edges=[("nose", "tail")])

    res = hrnet.train_topdown_pose(
        [sample],
        [sample],
        tmp_path / "cuda_fp16_out",
        pose_schema=schema,
        config=hrnet.TopDownTrainConfig(
            backbone="shufflenet_v2",
            pretrained=False,
            input_size=(64, 64),
            epochs=1,
            batch_size=1,
            device="cuda",
            amp_dtype="fp16",
            grad_clip=1.0,
            export_onnx=False,
            val_interval=1,
        ),
    )
    assert res.best_checkpoint.is_file()
    assert autocast_calls and autocast_calls[0] == ("cuda", torch.float16)
    assert scaler_events == ["init:cuda", "scale", "unscale", "step", "update"]
