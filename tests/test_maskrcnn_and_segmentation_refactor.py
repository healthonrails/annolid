"""Comprehensive regression & refactor tests for Mask R-CNN, Keypoint R-CNN, and segmentation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
from PIL import Image


def _write_rgb_image(path: Path, width: int = 64, height: int = 48) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[10:36, 12:46] = (200, 120, 60)
    Image.fromarray(img).save(path)
    return path


def _make_coco_mask_dataset(
    root: Path,
    *,
    include_valid: bool = True,
    categories: List[Dict[str, Any]] | None = None,
    val_categories: List[Dict[str, Any]] | None = None,
    omit_segmentation: bool = False,
    oob_bbox: bool = False,
) -> Path:
    cats = categories or [{"id": 10, "name": "mouse"}]
    val_cats = val_categories or cats

    def _build_split(split_name: str, split_cats: List[Dict[str, Any]]) -> None:
        split_dir = root / split_name
        img_name = "frame_0001.png"
        _write_rgb_image(split_dir / img_name, width=64, height=48)
        bbox = [-10.0, -5.0, 90.0, 80.0] if oob_bbox else [12.0, 10.0, 34.0, 26.0]
        ann: Dict[str, Any] = {
            "id": 1,
            "image_id": 1,
            "category_id": int(split_cats[-1]["id"]),
            "bbox": bbox,
            "area": float(bbox[2] * bbox[3]),
            "iscrowd": 0,
        }
        if not omit_segmentation:
            ann["segmentation"] = [[12.0, 10.0, 46.0, 10.0, 46.0, 36.0, 12.0, 36.0]]
        payload = {
            "images": [
                {
                    "id": 1,
                    "file_name": img_name,
                    "width": 64,
                    "height": 48,
                }
            ],
            "annotations": [ann],
            "categories": split_cats,
        }
        (split_dir / "annotations.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    _build_split("train", cats)
    if include_valid:
        _build_split("valid", val_cats)
    return root


def _make_coco_keypoint_dataset(
    root: Path,
    *,
    include_valid: bool = True,
    categories: List[Dict[str, Any]] | None = None,
    keypoints_override: List[float] | None = None,
) -> Path:
    kp_names = ["nose", "left_ear", "right_ear", "tail_base"]
    cats = categories or [
        {
            "id": 10,
            "name": "mouse",
            "keypoints": kp_names,
            "skeleton": [[1, 2], [1, 3], [1, 4]],
        },
        {
            "id": 20,
            "name": "rat",
            "keypoints": kp_names,
            "skeleton": [[1, 2], [1, 3], [1, 4]],
        },
    ]

    def _build_split(split_name: str) -> None:
        split_dir = root / split_name
        img_name = "kp_0001.png"
        _write_rgb_image(split_dir / img_name, width=64, height=48)
        kps = keypoints_override or [
            20.0,
            15.0,
            2.0,
            16.0,
            20.0,
            2.0,
            24.0,
            20.0,
            2.0,
            40.0,
            30.0,
            2.0,
        ]
        payload = {
            "images": [
                {
                    "id": 1,
                    "file_name": img_name,
                    "width": 64,
                    "height": 48,
                }
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "category_id": int(cats[-1]["id"]),
                    "bbox": [12.0, 10.0, 34.0, 26.0],
                    "area": 34.0 * 26.0,
                    "iscrowd": 0,
                    "num_keypoints": 4,
                    "keypoints": kps,
                }
            ],
            "categories": cats,
        }
        (split_dir / "annotations.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    _build_split("train")
    if include_valid:
        _build_split("valid")
    return root


# ---------------------------------------------------------------------------
# 1. Package lazy exports & model builders
# ---------------------------------------------------------------------------


def test_maskrcnn_package_lazy_exports() -> None:
    import annolid.segmentation.maskrcnn as pkg

    assert "build_maskrcnn_model" in pkg.__all__
    assert "BaseRCNNTBLogger" in dir(pkg)
    assert callable(pkg.normalize_maskrcnn_arch)
    assert pkg.normalize_maskrcnn_arch("v1") == "resnet50_fpn"
    assert pkg.normalize_maskrcnn_arch("resnet50_fpn_v2") == "resnet50_fpn_v2"
    with pytest.raises(AttributeError):
        _ = pkg.nonexistent_export_symbol


def test_model_builders_atomic_save_and_predict_coco_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.maskrcnn import model as mrcnn_model

    with pytest.raises(ValueError, match="num_classes"):
        mrcnn_model.build_maskrcnn_model(num_classes=1, pretrained=False)

    with pytest.raises(ValueError, match="num_classes"):
        mrcnn_model.build_keypoint_rcnn_model(
            num_classes=1, num_keypoints=4, pretrained=False
        )

    with pytest.raises(ValueError, match="num_keypoints"):
        mrcnn_model.build_keypoint_rcnn_model(
            num_classes=2, num_keypoints=0, pretrained=False
        )

    # Stub base torchvision constructors so tests run instantaneously without weight downloads
    class _DummyBoxPred(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_score = torch.nn.Linear(16, 91)

    class _DummyMaskPred(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv5_mask = torch.nn.ConvTranspose2d(16, 16, kernel_size=2)

    class _DummyRoiHeads(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.box_predictor = _DummyBoxPred()
            self.mask_predictor = _DummyMaskPred()

    class _DummyMaskModel(torch.nn.Module):
        def __init__(self, arch: str) -> None:
            super().__init__()
            self.arch = arch
            self.roi_heads = _DummyRoiHeads()

    created_arches: List[tuple[str, bool]] = []

    def _fake_create_base(*, model_arch: str, pretrained: bool) -> torch.nn.Module:
        created_arches.append((model_arch, pretrained))
        return _DummyMaskModel(model_arch)

    monkeypatch.setattr(mrcnn_model, "_create_base_maskrcnn", _fake_create_base)

    built = mrcnn_model.build_maskrcnn_model(
        num_classes=4, model_arch="v1", pretrained=False
    )
    assert built.arch == "resnet50_fpn"
    assert built.roi_heads.box_predictor.cls_score.out_features == 4
    assert built.roi_heads.mask_predictor.mask_fcn_logits.out_channels == 4

    # Atomic checkpoint save leaves no .tmp files and auto-detects model_arch on load
    ckpt_path = tmp_path / "weights" / "model_final.pth"
    saved = mrcnn_model.atomic_torch_save(
        {
            "model": built.state_dict(),
            "model_arch": "resnet50_fpn",
            "num_classes": 4,
            "class_names": ["a", "b", "c"],
        },
        ckpt_path,
    )
    assert saved.is_file()
    assert not list(ckpt_path.parent.glob("*.tmp"))

    loaded = mrcnn_model.build_maskrcnn_model(
        num_classes=4, weights=ckpt_path, pretrained=True
    )
    assert loaded.arch == "resnet50_fpn"
    assert created_arches[-1] == ("resnet50_fpn", False)

    # predict_coco must reuse caller-provided model without rebuilding
    def _fail_rebuild(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("predict_coco must not rebuild model when model= is given")

    monkeypatch.setattr(mrcnn_model, "get_maskrcnn_model", _fail_rebuild)

    class _StubPredictModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.saw_inference_mode = False
            self.eval_called = False

        def eval(self) -> "_StubPredictModel":
            self.eval_called = True
            return super().eval()

        def forward(self, imgs: List[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
            self.saw_inference_mode = torch.is_inference_mode_enabled()
            return [
                {"boxes": torch.zeros((0, 4)), "shape": torch.tensor(imgs[0].shape)}
            ]

    stub_model = _StubPredictModel()
    np_img = np.zeros((16, 20, 3), dtype=np.uint8)
    out = mrcnn_model.predict_coco(np_img, device="cpu", model=stub_model)
    assert stub_model.eval_called is True
    assert stub_model.saw_inference_mode is True
    assert len(out) == 1


# ---------------------------------------------------------------------------
# 2. Shared BaseRCNNTBLogger
# ---------------------------------------------------------------------------


def test_base_rcnn_tb_logger_csv_and_context_manager(tmp_path: Path) -> None:
    from annolid.segmentation.maskrcnn.detectron2_train import MaskRCNNTBLogger

    class _FakeWriter:
        def __init__(self) -> None:
            self.scalars: List[tuple[str, float, int]] = []
            self.texts: List[tuple[str, str, int]] = []
            self.closed = False

        def add_scalar(self, tag: str, val: float, step: int) -> None:
            self.scalars.append((tag, val, step))

        def add_text(self, tag: str, text: str, step: int) -> None:
            self.texts.append((tag, text, step))

        def add_image(self, tag: str, img: Any, step: int) -> None:
            del tag, img, step

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    writer = _FakeWriter()
    with MaskRCNNTBLogger(run_dir=tmp_path / "run", writer=writer) as tb:
        tb.log_hparams({"batch_size": 2, "lr": 0.001})
        tb.log_iter(
            10,
            {
                "loss_classifier": torch.tensor(0.5),
                "loss_mask": torch.tensor(0.25),
                "unexpected_aux_loss": torch.tensor(0.1),
            },
            lr=0.001,
        )
        tb.log_eval({"AP": 0.85, "AP_segm": 0.80}, 10)
        tb.finalize(ok=True)

    assert writer.closed is True
    csv_path = tmp_path / "run" / "training_log.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["iteration"] == "10"
    assert float(rows[0]["train_loss"]) == pytest.approx(0.85)
    assert any(tag == "metrics/AP_segm" for tag, _, _ in writer.scalars)
    assert any(tag == "annolid/status" and txt == "ok" for tag, txt, _ in writer.texts)


# ---------------------------------------------------------------------------
# 3. COCO Dataset bounds clamping, bbox fallback masks & reverse category IDs
# ---------------------------------------------------------------------------


def test_coco_dataset_clamping_bbox_fallback_and_reverse_cat_map(
    tmp_path: Path,
) -> None:
    from annolid.segmentation.maskrcnn.coco_dataset import (
        AnnolidCocoDataset,
        AnnolidCocoKeypointDataset,
        load_reverse_category_id_map,
    )

    ds_root = _make_coco_mask_dataset(
        tmp_path / "mask_ds",
        categories=[{"id": 10, "name": "mouse"}, {"id": 20, "name": "rat"}],
        val_categories=[{"id": 99, "name": "rat"}],
        omit_segmentation=True,
        oob_bbox=True,
    )

    # Positional reverse map for non-contiguous IDs
    rev_train = load_reverse_category_id_map(ds_root / "train" / "annotations.json")
    assert rev_train == {1: 10, 2: 20}

    # Name-aware reverse map resolves cross-split subset / re-IDed validation categories!
    rev_val_named = load_reverse_category_id_map(
        ds_root / "valid" / "annotations.json",
        class_names=["mouse", "rat"],
    )
    assert rev_val_named[2] == 99

    ds = AnnolidCocoDataset(
        root=str(ds_root / "train"),
        annotations_json=str(ds_root / "train" / "annotations.json"),
        transforms=None,
    )
    img, target = ds[0]
    assert img.size == (64, 48)
    box = target["boxes"][0].tolist()
    assert box == [0.0, 0.0, 64.0, 48.0]
    assert target["masks"].shape == (1, 48, 64)
    assert int(target["masks"].sum().item()) == 48 * 64
    assert int(target["labels"][0].item()) == 2  # "rat" -> contiguous 2

    # Keypoint dataset clamps non-finite & OOB keypoints
    kp_root = _make_coco_keypoint_dataset(
        tmp_path / "kp_ds",
        include_valid=False,
        keypoints_override=[
            float("nan"),
            15.0,
            2.0,
            -5.0,
            20.0,
            2.0,
            24.0,
            20.0,
            2.0,
            200.0,
            30.0,
            2.0,
        ],
    )
    kp_ds = AnnolidCocoKeypointDataset(
        root=str(kp_root / "train"),
        annotations_json=str(kp_root / "train" / "annotations.json"),
        transforms=None,
    )
    _kp_img, kp_target = kp_ds[0]
    kps = kp_target["keypoints"][0]
    assert kps.shape == (4, 3)
    assert torch.isfinite(kps).all()
    assert kps[0].tolist() == [0.0, 0.0, 0.0]  # NaN zeroed
    assert kps[1].tolist() == [0.0, 20.0, 2.0]  # x < 0 clamped to 0.0
    assert kps[2].tolist() == [24.0, 20.0, 2.0]  # valid preserved
    assert kps[3].tolist() == [64.0, 30.0, 2.0]  # x > W clamped to W


# ---------------------------------------------------------------------------
# 4. Mask R-CNN Segmentor: no per-iter val preview, finite-loss, bbox+segm AP
# ---------------------------------------------------------------------------


def test_maskrcnn_segmentor_train_eval_segm_and_finite_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.maskrcnn import detectron2_train as d2t

    ds_no_val = _make_coco_mask_dataset(
        tmp_path / "ds_no_val",
        include_valid=False,
        categories=[{"id": 10, "name": "mouse"}],
    )

    class _ToyMaskRCNN(torch.nn.Module):
        def __init__(self, *, nan_loss: bool = False) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))
            self.nan_loss = nan_loss

        def forward(
            self,
            images: List[torch.Tensor],
            targets: List[Dict[str, Any]] | None = None,
        ) -> Any:
            if self.training:
                if self.nan_loss:
                    return {"loss_classifier": self.w * float("nan")}
                return {"loss_classifier": (self.w**2).sum()}
            # Eval mode: emit exact GT box and mask with contiguous label 1
            mask = torch.zeros((1, 1, 48, 64), dtype=torch.float32)
            mask[0, 0, 10:36, 12:46] = 1.0
            return [
                {
                    "boxes": torch.tensor([[12.0, 10.0, 46.0, 36.0]]),
                    "scores": torch.tensor([0.99]),
                    "labels": torch.tensor([1], dtype=torch.int64),
                    "masks": mask,
                }
                for _ in images
            ]

    val_loader_calls = 0
    real_build_val_loader = d2t.build_val_loader

    def _counting_val_loader(*args: Any, **kwargs: Any) -> Any:
        nonlocal val_loader_calls
        val_loader_calls += 1
        return real_build_val_loader(*args, **kwargs)

    monkeypatch.setattr(d2t, "build_val_loader", _counting_val_loader)
    monkeypatch.setattr(d2t, "_build_model", lambda *a, **kw: _ToyMaskRCNN())

    out_dir = tmp_path / "run_no_val"
    seg = d2t.Segmentor(
        dataset_dir=str(ds_no_val),
        out_put_dir=str(out_dir),
        max_iterations=3,
        batch_size=1,
        num_workers=0,
        checkpoint_period=10,
        device="cpu",
        pretrained=False,
    )
    seg.train()
    assert val_loader_calls == 0
    final_ckpt = torch.load(out_dir / "model_final.pth", map_location="cpu")
    assert final_ckpt["class_names"] == ["mouse"]
    assert final_ckpt["num_classes"] == 2
    assert final_ckpt["model_arch"] == "resnet50_fpn_v2"

    # With validation split & non-contiguous category_id=10: evaluates BOTH bbox & segm AP!
    ds_with_val = _make_coco_mask_dataset(
        tmp_path / "ds_with_val",
        include_valid=True,
        categories=[{"id": 10, "name": "mouse"}],
    )
    out_val = tmp_path / "run_with_val"
    seg_val = d2t.Segmentor(
        dataset_dir=str(ds_with_val),
        out_put_dir=str(out_val),
        max_iterations=2,
        batch_size=1,
        num_workers=0,
        checkpoint_period=10,
        device="cpu",
        pretrained=False,
    )
    metrics = seg_val.evaluate_model()
    assert metrics is not None
    assert metrics["AP"] > 0.9
    assert metrics["AP_segm"] > 0.9
    assert (out_val / "coco_segm_results.json").is_file()

    # Non-finite loss raises RuntimeError and finalizes/closes TB logger
    monkeypatch.setattr(
        d2t, "_build_model", lambda *a, **kw: _ToyMaskRCNN(nan_loss=True)
    )
    seg_nan = d2t.Segmentor(
        dataset_dir=str(ds_no_val),
        out_put_dir=str(tmp_path / "run_nan"),
        max_iterations=2,
        batch_size=1,
        num_workers=0,
        device="cpu",
        pretrained=False,
    )
    finalized: List[tuple[bool, str | None]] = []
    closed: List[bool] = []
    monkeypatch.setattr(
        seg_nan.tb_logger,
        "finalize",
        lambda *, ok, error=None: finalized.append((ok, error)),
    )
    monkeypatch.setattr(seg_nan.tb_logger, "close", lambda: closed.append(True))

    with pytest.raises(RuntimeError, match="Non-finite Mask R-CNN loss"):
        seg_nan.train()
    assert finalized and finalized[0][0] is False
    assert closed == [True]


# ---------------------------------------------------------------------------
# 5. Keypoint R-CNN multi-class support & COCO category reverse-mapping
# ---------------------------------------------------------------------------


def test_keypoint_rcnn_multiclass_and_eval_reverse_cat_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.maskrcnn import keypoint_rcnn_train as kpt

    kp_ds = _make_coco_keypoint_dataset(tmp_path / "kp_multiclass", include_valid=True)

    class _ToyKPModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(
            self,
            images: List[torch.Tensor],
            targets: List[Dict[str, Any]] | None = None,
        ) -> Any:
            if self.training:
                return {"loss_keypoint": (self.w**2).sum()}
            kps = torch.tensor(
                [
                    [
                        [20.0, 15.0, 2.0],
                        [16.0, 20.0, 2.0],
                        [24.0, 20.0, 2.0],
                        [40.0, 30.0, 2.0],
                    ]
                ]
            )
            return [
                {
                    "boxes": torch.tensor([[12.0, 10.0, 46.0, 36.0]]),
                    "scores": torch.tensor([0.99]),
                    "labels": torch.tensor([2], dtype=torch.int64),  # "rat" -> cat 20
                    "keypoints": kps,
                }
                for _ in images
            ]

    seen_args: List[tuple[int, int]] = []

    def _fake_build_kp(num_classes: int, num_keypoints: int, **kwargs: Any) -> Any:
        del kwargs
        seen_args.append((num_classes, num_keypoints))
        return _ToyKPModel()

    monkeypatch.setattr(kpt, "_build_keypoint_model", _fake_build_kp)

    out_dir = tmp_path / "kp_run"
    seg = kpt.KeypointSegmentor(
        dataset_dir=str(kp_ds),
        out_put_dir=str(out_dir),
        max_iterations=1,
        batch_size=1,
        num_workers=0,
        checkpoint_period=10,
        device="cpu",
        pretrained=False,
    )
    assert seg.class_names == ["mouse", "rat"]
    assert seg.num_classes == 3  # 2 foreground classes + background
    assert seen_args == [(3, 4)]

    seg.train()
    ckpt = torch.load(out_dir / "model_final.pth", map_location="cpu")
    assert ckpt["class_names"] == ["mouse", "rat"]
    assert ckpt["num_classes"] == 3

    metrics = seg.evaluate_model()
    assert metrics is not None
    assert metrics["AP_kp"] > 0.9


# ---------------------------------------------------------------------------
# 6. Legacy Mask R-CNN utilities, inference.py & transforms
# ---------------------------------------------------------------------------


def test_predict_mask_to_labelme_largest_polygon_and_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.maskrcnn import inference as mrcnn_inf

    img_path = _write_rgb_image(tmp_path / "sample.png", width=64, height=48)
    mask = torch.zeros((1, 1, 48, 64), dtype=torch.float32)
    # Small island (4x4) and larger island (20x20)
    mask[0, 0, 2:6, 2:6] = 0.95
    mask[0, 0, 15:35, 20:40] = 0.95

    monkeypatch.setattr(
        mrcnn_inf,
        "predict_coco",
        lambda *_a, **_kw: [
            {
                "labels": torch.tensor([999], dtype=torch.int64),
                "scores": torch.tensor([0.95]),
                "masks": mask,
            }
        ],
    )

    out_json = tmp_path / "custom_out.json"
    saved = mrcnn_inf.predict_mask_to_labelme(img_path, output_json=out_json)
    assert saved == str(out_json)
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(payload["shapes"]) == 1
    shape = payload["shapes"][0]
    assert shape["label"] == "cls_999"
    xs = [pt[0] for pt in shape["points"]]
    assert min(xs) >= 19.0  # picked the larger 20x20 island, not the 2..6 speck


def test_maskrcnn_engine_coco_utils_eval_transforms_and_utils(
    tmp_path: Path,
) -> None:
    from annolid.segmentation.maskrcnn import (
        coco_eval,
        coco_utils,
        engine,
        train as legacy_train,
        transforms as mrcnn_transforms,
        utils as mrcnn_utils,
    )

    # 1. engine.train_one_epoch raises RuntimeError (not SystemExit) on NaN loss
    class _NanModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(1))

        def forward(self, imgs: Any, targets: Any) -> Dict[str, torch.Tensor]:
            del imgs, targets
            return {"loss_box": self.p * float("nan")}

    nan_model = _NanModel()
    opt = torch.optim.SGD(nan_model.parameters(), lr=0.01)
    one_batch = [
        (
            [torch.zeros((3, 8, 8))],
            [{"boxes": torch.zeros((0, 4)), "image_id": 1}],
        )
    ]
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        engine.train_one_epoch(
            nan_model, opt, one_batch, torch.device("cpu"), epoch=0, print_freq=1
        )

    # 2. ConvertCocoPolysToMask keeps area and iscrowd aligned with keep
    conv = coco_utils.ConvertCocoPolysToMask()
    pil_img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
    target = {
        "image_id": 1,
        "annotations": [
            {
                "bbox": [5, 5, 0, 10],  # degenerate width -> filtered out
                "category_id": 1,
                "area": 1.0,
                "iscrowd": 0,
                "segmentation": [[5, 5, 5, 15, 5, 15]],
            },
            {
                "bbox": [4, 4, 10, 10],  # valid -> kept
                "category_id": 2,
                "area": 100.0,
                "iscrowd": 0,
                "segmentation": [[4, 4, 14, 4, 14, 14, 4, 14]],
            },
        ],
    }
    _, out_t = conv(pil_img, target)
    assert out_t["boxes"].shape == (1, 4)
    assert out_t["area"].shape == (1,)
    assert out_t["iscrowd"].shape == (1,)
    assert float(out_t["area"][0].item()) == 100.0
    assert int(out_t["iscrowd"][0].item()) == 0

    # 3. convert_to_coco_api must NOT mutate target boxes in-place
    orig_boxes = torch.tensor([[2.0, 3.0, 12.0, 15.0]])

    class _MiniDS:
        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, Dict[str, Any]]:
            del idx
            return (
                torch.zeros((3, 20, 20)),
                {
                    "image_id": torch.tensor([1]),
                    "boxes": orig_boxes,
                    "labels": torch.tensor([1]),
                    "area": torch.tensor([120.0]),
                    "iscrowd": torch.tensor([0]),
                },
            )

    coco_api = coco_utils.convert_to_coco_api(_MiniDS())
    assert orig_boxes.tolist() == [[2.0, 3.0, 12.0, 15.0]]

    # 4. coco_eval handles empty results / empty eval_imgs safely
    ev = coco_eval.CocoEvaluator(coco_api, ["bbox"])
    ev.synchronize_between_processes()
    empty_res = coco_eval.loadRes(coco_api, [])
    assert empty_res.dataset["annotations"] == []

    # 5. RandomHorizontalFlip does not mutate input boxes and supports K != 17 keypoints
    flip = mrcnn_transforms.RandomHorizontalFlip(prob=1.0)
    boxes_in = torch.tensor([[4.0, 5.0, 14.0, 15.0]])
    kps_in = torch.tensor([[[6.0, 7.0, 2.0], [10.0, 8.0, 2.0], [12.0, 9.0, 2.0]]])
    t_in = {"boxes": boxes_in, "keypoints": kps_in}
    _, t_out = flip(torch.zeros((3, 20, 20)), t_in)
    assert boxes_in.tolist() == [[4.0, 5.0, 14.0, 15.0]]
    assert t_out["boxes"].tolist() == [[6.0, 5.0, 16.0, 15.0]]
    assert t_out["keypoints"][0, 0, 0].item() == pytest.approx(14.0)

    # Empty boxes don't crash
    _, empty_t = flip(torch.zeros((3, 20, 20)), {"boxes": torch.zeros((0, 4))})
    assert empty_t["boxes"].shape == (0, 4)

    # 6. MetricLogger handles empty iterable and save_on_master writes atomically
    ml = mrcnn_utils.MetricLogger()
    assert list(ml.log_every([], print_freq=1)) == []
    saved_file = tmp_path / "master.pt"
    mrcnn_utils.save_on_master({"ok": True}, str(saved_file))
    assert torch.load(saved_file, map_location="cpu")["ok"] is True

    # 7. Legacy CLI supports --no-pretrained
    args = legacy_train.get_args_parser().parse_args(["--no-pretrained"])
    assert args.pretrained is False


# ---------------------------------------------------------------------------
# 7. inference/predict.py improvements
# ---------------------------------------------------------------------------


def test_inference_predict_checkpoint_class_names_nms_and_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.inference import predict as pred_mod

    ckpt_path = tmp_path / "model_final.pth"
    torch.save(
        {"model": {}, "class_names": ["mouse", "rat"], "model_arch": "resnet50_fpn_v2"},
        ckpt_path,
    )

    class _DummyModel(torch.nn.Module):
        def to(self, *_a: Any, **_kw: Any) -> "_DummyModel":
            return self

        def eval(self) -> "_DummyModel":
            return self

    monkeypatch.setattr(pred_mod, "_build_model", lambda *a, **kw: _DummyModel())

    seg = pred_mod.Segmentor(
        dataset_dir=None,
        model_pth_path=str(ckpt_path),
        device="cpu",
    )
    assert seg.class_names == ["mouse", "rat"]
    assert seg.get_activation_from_layer == seg.get_activation_frome_layer

    # _process_instances handles single-detection NumPy pred_masks after NMS without collapsing axes
    single_inst = pred_mod.SimpleInstances(image_size=(16, 16))
    single_inst.pred_boxes = torch.tensor([[2.0, 2.0, 12.0, 12.0]])
    single_inst.scores = torch.tensor([0.95])
    single_inst.pred_classes = torch.tensor([1], dtype=torch.int64)
    single_inst.pred_masks = np.ones((1, 16, 16), dtype=bool)
    results = seg._process_instances(single_inst, frame_number=0, width=16)
    assert len(results) == 1
    assert results[0]["instance_name"] == "mouse"
    assert isinstance(results[0]["segmentation"], dict)
    assert results[0]["segmentation"]["size"] == [16, 16]

    # on_image_folder discovers sorted .jpg, .jpeg, .png files
    img_dir = tmp_path / "imgs"
    for name in ("b.png", "a.jpg", "c.JPEG", "ignore.txt"):
        p = img_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    visited: List[str] = []
    monkeypatch.setattr(
        seg, "on_image", lambda p, display=False: visited.append(Path(p).name)
    )
    seg.on_image_folder(str(img_dir))
    assert visited == ["a.jpg", "b.png", "c.JPEG"]


# ---------------------------------------------------------------------------
# 8. INSID3 seed_frame preservation, threshold.py, and lazy-torch CRF
# ---------------------------------------------------------------------------


def test_insid3_preserves_seed_frame_annotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation import insid3_video
    from annolid.tracking.annotation_adapter import AnnotationAdapter
    from annolid.tracking.domain import InstanceRegistry
    from annolid.utils.annotation_store import AnnotationStore

    class _FakeVideo:
        def __init__(self, _path: str) -> None:
            self.frames = [
                np.zeros((4, 4, 3), dtype=np.uint8),
                np.full((4, 4, 3), 255, dtype=np.uint8),
            ]

        def total_frames(self) -> int:
            return len(self.frames)

        def get_height(self) -> int:
            return 4

        def get_width(self) -> int:
            return 4

        def load_frame(self, idx: int) -> np.ndarray:
            return self.frames[int(idx)]

        def get_frames_between(self, start: int, end: int):
            return list(self.frames[start:end])

        def release(self) -> None:
            pass

    class _FakeExtractor:
        patch_size = 1

        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg
            self.model = None
            self._feats = torch.tensor(
                [
                    [[1.0, 0.0], [1.0, 0.0]],
                    [[0.0, 1.0], [0.0, 1.0]],
                ],
                dtype=torch.float32,
            )

        def extract(self, _img: Any, **_kw: Any) -> torch.Tensor:
            return self._feats

        def _compute_resized_hw(self, w: int, h: int) -> tuple[int, int]:
            return h, w

    monkeypatch.setattr(
        insid3_video, "_sklearn_agglomerative_labels", lambda _f, _t: None
    )
    monkeypatch.setattr(insid3_video, "CV2Video", _FakeVideo)
    monkeypatch.setattr(insid3_video, "Dinov3FeatureExtractor", _FakeExtractor)

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"stub")
    out_dir = tmp_path / "clip"
    out_dir.mkdir()
    Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(
        out_dir / "clip_000000000.png"
    )

    # Seed frame 0 has an exact manual ground-truth polygon with description="seed"
    gt_poly = [(0.0, 0.0), (2.0, 0.0), (2.0, 3.0), (0.0, 3.0)]
    adapter = AnnotationAdapter(image_height=4, image_width=4, description="seed")
    registry = InstanceRegistry()
    registry.ensure_instance("animal").set_mask(bitmap=None, polygon=gt_poly)
    adapter.write_annotation(frame_number=0, registry=registry, output_dir=out_dir)

    seed_json_path = out_dir / "clip_000000000.json"
    seed_before = json.loads(seed_json_path.read_text(encoding="utf-8"))

    proc = insid3_video.Insid3VideoProcessor(
        video_path=str(video_path),
        results_folder=str(out_dir),
        insid3_short_side=2,
    )
    msg = proc.process_video_frames(start_frame=0, end_frame=1)
    assert msg == "INSID3 video segmentation completed for 2 frames."

    # Ground-truth manual seed frame JSON MUST remain untouched
    seed_after = json.loads(seed_json_path.read_text(encoding="utf-8"))
    assert seed_after == seed_before

    # Seed frame in AnnotationStore MUST keep original manual shapes (not overwritten with INSID3)
    store = AnnotationStore(out_dir / "clip_annotations.ndjson")
    frame_zero = store.get_frame(0)
    assert frame_zero is not None
    assert frame_zero["shapes"] == seed_before["shapes"]
    assert frame_zero["shapes"][0]["description"] != "INSID3"
    frame_one = store.get_frame(1)
    assert frame_one is not None
    assert frame_one["shapes"][0]["description"] == "INSID3"


def test_threshold_inrange_and_opencv_crf_refiner(tmp_path: Path) -> None:
    from annolid.segmentation.crf_refinement import CrfMaskRefiner, CrfRefinementConfig
    from annolid.segmentation.threshold import InRange

    ir = InRange()
    assert ir.max_value_h == 179

    mask_2d = np.zeros((40, 40), dtype=np.uint8)
    mask_2d[10:30, 10:30] = 255
    rgb = np.zeros((40, 40, 3), dtype=np.uint8)

    out_rgb, contours, locs, areas = ir.detect_contours(
        rgb, mask_2d, min_area=50, max_area=1000, draw=True
    )
    assert len(contours) == 1
    assert len(locs) == 1
    assert areas[0] > 300
    assert int(out_rgb[:, :, 1].max()) == 255  # contours drawn in green on 3-ch image

    # 2D mask input stays valid binary mask even with draw=True
    out_2d, _, _, _ = ir.detect_contours(
        mask_2d, mask_2d, min_area=50, max_area=1000, draw=True
    )
    assert out_2d.ndim == 2
    assert set(np.unique(out_2d).tolist()).issubset({0, 255})

    # Empty history entries don't raise IndexError
    ir.location_history = [[]]
    ir.area_history = [[]]
    assert ir.draw_contour_history(rgb.copy()).shape == rgb.shape

    with pytest.raises(FileNotFoundError):
        ir.run(str(tmp_path / "missing_video.mp4"))

    # OpenCV CRF backend runs cleanly on synthetic mask
    refiner = CrfMaskRefiner(CrfRefinementConfig(enabled=True, backend="opencv"))
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[10:30, 10:30] = 240
    refined = refiner.refine(img, mask_2d > 0)
    assert refined.dtype == bool
    assert refined.shape == (40, 40)
    assert bool(refined.any())


def test_cross_class_checkpoint_transfer_unknown_kp_cat_and_lazy_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ast

    from annolid.segmentation.maskrcnn import detectron2_train as d2t
    from annolid.segmentation.maskrcnn import model as mrcnn_model
    from annolid.segmentation.maskrcnn.coco_dataset import AnnolidCocoKeypointDataset

    # 1. Cross-class fine-tuning checkpoint loads matching backbone & skips mismatched head cleanly
    class _DummyBoxPred(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_score = torch.nn.Linear(16, 91)

    class _DummyMaskPred(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv5_mask = torch.nn.ConvTranspose2d(16, 16, kernel_size=2)

    class _DummyRoiHeads(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.box_predictor = _DummyBoxPred()
            self.mask_predictor = _DummyMaskPred()

    class _DummyMaskModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_w = torch.nn.Parameter(torch.zeros(4))
            self.roi_heads = _DummyRoiHeads()

    monkeypatch.setattr(
        mrcnn_model,
        "_create_base_maskrcnn",
        lambda **_kw: _DummyMaskModel(),
    )

    src_model = mrcnn_model.build_maskrcnn_model(num_classes=2, pretrained=False)
    with torch.no_grad():
        src_model.backbone_w.fill_(7.5)
    preloaded_ckpt = {
        "model": src_model.state_dict(),
        "model_arch": "resnet50_fpn_v2",
    }

    # Load 2-class preloaded dict into 5-class target model without RuntimeError
    dst_model = mrcnn_model.build_maskrcnn_model(
        num_classes=5, weights=preloaded_ckpt, pretrained=False
    )
    assert dst_model.roi_heads.box_predictor.cls_score.out_features == 5
    assert torch.allclose(dst_model.backbone_w, torch.full((4,), 7.5))

    # 2. AnnolidCocoKeypointDataset skips annotations with unknown category_id
    kp_dir = tmp_path / "kp_unknown_cat" / "train"
    _write_rgb_image(kp_dir / "f.png", width=64, height=48)
    (kp_dir / "annotations.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "f.png", "width": 64, "height": 48}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 999,  # unknown category
                        "bbox": [10.0, 10.0, 20.0, 20.0],
                        "area": 400.0,
                        "iscrowd": 0,
                        "num_keypoints": 2,
                        "keypoints": [15.0, 15.0, 2.0, 25.0, 25.0, 2.0],
                    }
                ],
                "categories": [
                    {"id": 1, "name": "mouse", "keypoints": ["nose", "tail"]}
                ],
            }
        ),
        encoding="utf-8",
    )
    kp_ds = AnnolidCocoKeypointDataset(
        root=str(kp_dir),
        annotations_json=str(kp_dir / "annotations.json"),
        transforms=None,
    )
    _, kp_tgt = kp_ds[0]
    assert kp_tgt["boxes"].shape == (0, 4)

    # 3. Mask R-CNN Segmentor fails fast with clear error on empty categories
    empty_ds = tmp_path / "empty_cats"
    _write_rgb_image(empty_ds / "train" / "f.png", width=64, height=48)
    (empty_ds / "train" / "annotations.json").write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "f.png", "width": 64, "height": 48}],
                "annotations": [],
                "categories": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="No categories found"):
        d2t.Segmentor(
            dataset_dir=str(empty_ds),
            out_put_dir=str(tmp_path / "empty_out"),
            device="cpu",
            pretrained=False,
        )

    # 4. Lazy import boundaries: crf_refinement (no top-level torch), videomt_onnx (no top-level Shape/Qt)
    crf_tree = ast.parse(
        Path("annolid/segmentation/crf_refinement.py").read_text(encoding="utf-8")
    )
    for node in crf_tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "torch" for alias in node.names)
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch")

    vmt_tree = ast.parse(
        Path("annolid/segmentation/videomt_onnx.py").read_text(encoding="utf-8")
    )
    for node in vmt_tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("annolid.gui")
            assert not node.module.startswith("qtpy")
