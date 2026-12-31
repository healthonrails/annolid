"""Regression tests for shared detection components extracted across detectors.

Covers unified checkpoint discovery, image coercion, tiled inference, summary
formatting, shape-box extraction, unified detector dispatch, and deduplication
across GroundingDINO, CountGD, Florence-2, Mask R-CNN, and Canvas/YOLOE prompts.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import subprocess
import sys
import textwrap
import threading
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from annolid.detector.base import (
    BaseBoxDetector,
    accepts_stop_event,
    image_hw,
    load_image_pil_rgb,
    load_image_rgb_array,
)
from annolid.detector.checkpoints import (
    GROUNDING_DINO_SPECIAL_TOKEN_IDS,
    bundled_bert_tokenizer_path,
    resolve_detector_checkpoint,
)
from annolid.detector.text_prompt import (
    candidates_to_rectangle_shapes,
    collect_detector_candidates,
    extract_box_from_shape,
    extract_boxes_from_shapes,
    normalize_prompt_boxes,
    scored_boxes_to_candidates,
)
from annolid.detector.tiling import (
    compute_tile_windows,
    run_tiled_detections,
    summarize_detections,
)
from annolid.utils.cancellation import InferenceCancelledError
from annolid.utils.prompts import DetectionBoxCandidate


# ---------------------------------------------------------------------------
# 1. Lean import isolation for all shared detector modules
# ---------------------------------------------------------------------------


def test_shared_detector_modules_import_without_optional_extras_or_pil_or_gui() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch",
            "torchvision",
            "onnxruntime",
            "tokenizers",
            "transformers",
            "timm",
            "cv2",
            "PIL",
            "scipy",
            "matplotlib",
            "pandas",
            "qtpy",
            "PySide6",
            "PyQt5",
            "annolid.gui",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED or fullname in BLOCKED or fullname.startswith("annolid.gui."):
                    raise ModuleNotFoundError(f"Blocked: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod_name in (
            "annolid.detector",
            "annolid.detector.base",
            "annolid.detector.checkpoints",
            "annolid.detector.tiling",
            "annolid.detector.text_prompt",
            "annolid.detector.countgd_runtime",
        ):
            importlib.import_module(mod_name)

        import annolid.detector as det
        assert det.resolve_detector_checkpoint is not None
        assert det.run_tiled_detections is not None
        assert det.summarize_detections is not None
        assert det.extract_boxes_from_shapes is not None
        assert det.scored_boxes_to_candidates is not None
        print("SHARED_DETECTOR_LEAN_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "SHARED_DETECTOR_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 2. Unified checkpoint & tokenizer discovery (GroundingDINO + CountGD parity)
# ---------------------------------------------------------------------------


def test_resolve_detector_checkpoint_discovers_model_zoo_and_guards_explicit_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    models_dir = tmp_path / "models"
    cache_dir = tmp_path / "cache"
    local_dir = tmp_path / "detector_local"
    local_dir.mkdir(parents=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("ANNOLID_MODELS_DIR", str(models_dir))
    monkeypatch.setenv("ANNOLID_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr("annolid.utils.model_assets.Path.home", lambda: fake_home)

    # Discovers Model Zoo GroundingDINO ONNX without triggering download
    zoo_onnx = (
        models_dir
        / "groundingdino_swinb_onnx"
        / "groundingdino_swinb_cogcoor_quant.onnx"
    )
    zoo_onnx.parent.mkdir(parents=True)
    zoo_onnx.write_bytes(b"fake-onnx-bytes")

    dl_calls = {"count": 0}
    monkeypatch.setattr(
        "annolid.detector.checkpoints.cancellable_download_file",
        lambda *_a, **_kw: dl_calls.__setitem__("count", dl_calls["count"] + 1) or "",
    )

    resolved = resolve_detector_checkpoint(
        None,
        default_filename="groundingdino_swinb_cogcoor_quant.onnx",
        download_url="https://example.invalid/groundingdino_swinb_cogcoor_quant.onnx",
        cache_subdir="grounding_dino",
        local_dirs=(local_dir,),
        model_zoo_id="groundingdino_swinb_onnx",
        detector_name="GroundingDINO",
    )
    assert resolved == str(zoo_onnx.resolve())
    assert dl_calls["count"] == 0

    # Explicit missing custom path raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="GroundingDINO checkpoint not found"):
        resolve_detector_checkpoint(
            tmp_path / "missing_custom.onnx",
            default_filename="groundingdino_swinb_cogcoor_quant.onnx",
            download_url="https://example.invalid/groundingdino_swinb_cogcoor_quant.onnx",
            cache_subdir="grounding_dino",
            local_dirs=(local_dir,),
            detector_name="GroundingDINO",
        )

    # Pre-set stop_event raises InferenceCancelledError
    stop = threading.Event()
    stop.set()
    with pytest.raises(InferenceCancelledError):
        resolve_detector_checkpoint(
            None,
            default_filename="missing.onnx",
            download_url="https://example.invalid/missing.onnx",
            cache_subdir="grounding_dino",
            local_dirs=(local_dir,),
            stop_event=stop,
        )

    # Shared tokenizer path and special token IDs exist
    assert bundled_bert_tokenizer_path("bert-base-uncased").is_file()
    assert GROUNDING_DINO_SPECIAL_TOKEN_IDS == frozenset({101, 102, 1012, 1029})


# ---------------------------------------------------------------------------
# 3. Unified image loading & dimension extraction across all input types
# ---------------------------------------------------------------------------


def test_load_image_rgb_helpers_support_paths_pil_arrays_and_tensors(
    tmp_path: Path,
) -> None:
    import torch

    img_path = tmp_path / "sample.png"
    pil_src = Image.new("RGB", (24, 16), color=(10, 20, 30))
    pil_src.save(img_path)

    # Path -> RGB array & PIL
    arr_path = load_image_rgb_array(img_path)
    assert arr_path.shape == (16, 24, 3) and arr_path.dtype == np.uint8
    assert tuple(arr_path[0, 0]) == (10, 20, 30)
    assert load_image_pil_rgb(str(img_path)).size == (24, 16)

    # Grayscale 2D, RGBA 4ch, float [0, 1], and CHW PyTorch tensor
    assert load_image_rgb_array(np.zeros((10, 12), dtype=np.uint8)).shape == (10, 12, 3)
    assert load_image_rgb_array(np.zeros((10, 12, 4), dtype=np.uint8)).shape == (
        10,
        12,
        3,
    )
    float_rgb = load_image_rgb_array(np.full((8, 9, 3), 0.5, dtype=np.float32))
    assert float_rgb.dtype == np.uint8 and int(float_rgb[0, 0, 0]) == 128

    chw_tensor = torch.full((3, 14, 18), 1.0, dtype=torch.float32)
    t_arr = load_image_rgb_array(chw_tensor)
    assert t_arr.shape == (14, 18, 3) and int(t_arr[0, 0, 0]) == 255
    assert image_hw(chw_tensor) == (14, 18)
    assert image_hw(pil_src) == (16, 24)
    assert image_hw(arr_path) == (16, 24)


def test_grounding_dino_accepts_file_paths_and_supports_base_tiling_and_summary(
    tmp_path: Path,
) -> None:
    from annolid.detector.grounding_dino import GroundingDINO

    img_path = tmp_path / "arena.png"
    Image.new("RGB", (200, 100), color=(40, 50, 60)).save(img_path)

    gd = GroundingDINO.__new__(GroundingDINO)
    gd.target_size = (32, 32)
    gd.box_threshold = 0.25
    gd.text_threshold = 0.2
    gd._text_cache_max_entries = 4
    gd._text_inputs_cache = OrderedDict()

    # Fake ONNX session returning 1 centered detection at logit +2.0 (sigmoid ~ 0.88)
    logits = np.full((1, 1, 4), -5.0, dtype=np.float32)
    logits[0, 0, 1] = 2.0
    boxes = np.array([[[0.5, 0.5, 0.4, 0.4]]], dtype=np.float32)
    gd.net = SimpleNamespace(
        max_text_len=32,
        tokenizer=SimpleNamespace(
            encode=lambda _t: SimpleNamespace(
                ids=[101, 2001, 1012, 102],
                type_ids=[0, 0, 0, 0],
                attention_mask=[1, 1, 1, 1],
            ),
            decode=lambda ids: "mouse" if 2001 in ids else "",
        ),
        get_onnx_inference=lambda *_a, **_kw: (logits, boxes),
        close=lambda: None,
    )

    cands = gd.predict_detections(img_path, text_prompt="mouse -> subject")
    assert len(cands) == 1
    assert cands[0].label == "subject"
    assert cands[0].bbox == pytest.approx((60.0, 30.0, 140.0, 70.0))

    # Inherited BaseBoxDetector tiled inference & JSON summary work on GroundingDINO too!
    tiled = gd.predict_detections_tiled(
        img_path, text_prompt="mouse -> subject", tile_grid=(2, 2), tile_overlap=0.1
    )
    assert len(tiled) == 4
    summary = gd.summarize_detections(img_path, text_prompt="mouse -> subject")
    assert summary["total_count"] == 1
    assert summary["counts_by_label"] == {"subject": 1}


# ---------------------------------------------------------------------------
# 4. Shared tiling, shape extraction, candidate dispatch & rectangle materialization
# ---------------------------------------------------------------------------


def test_base_box_detector_tiled_dedup_and_summary() -> None:
    class _StubDetector(BaseBoxDetector):
        def predict_detections(
            self,
            image,
            text_prompt=None,
            *,
            box_threshold=None,
            nms_iou_threshold=0.50,
            stop_event=None,
        ):
            _ = (box_threshold, nms_iou_threshold, stop_event)
            h, w = image_hw(image)
            # Emit one box near the right edge of left tile and left edge of right tile
            return [
                DetectionBoxCandidate(
                    bbox=(w * 0.4, h * 0.2, w * 0.6, h * 0.8),
                    label=str(text_prompt or "obj"),
                    score=0.9,
                    source="stub",
                )
            ]

    det = _StubDetector()
    arr = np.zeros((100, 200, 3), dtype=np.uint8)
    tiled = det.predict_detections_tiled(
        arr, "fly", tile_grid=(1, 2), tile_overlap=0.15
    )
    assert len(tiled) == 2
    assert compute_tile_windows(200, 100, (1, 2), overlap=0.15)[0][2] > 100

    # Seam overlap deduplication via run_tiled_detections
    dedup = run_tiled_detections(
        arr,
        lambda tile: [
            DetectionBoxCandidate(bbox=(0.0, 0.0, 20.0, 20.0), label="fly", score=0.7)
        ],
        image_width=200,
        image_height=100,
        tile_grid=(1, 1),
    )
    assert summarize_detections(dedup)["counts_by_label"] == {"fly": 1}


def test_shape_box_extraction_dispatch_and_rectangle_materialization() -> None:
    class _Pt:
        def __init__(self, x: float, y: float) -> None:
            self._x, self._y = x, y

        def x(self) -> float:
            return self._x

        def y(self) -> float:
            return self._y

    good_rect = SimpleNamespace(
        shape_type="rectangle", points=[_Pt(50.5, 40.2), _Pt(10.1, 12.8)]
    )
    tuple_rect = SimpleNamespace(shape_type="rectangle", points=[(5, 6), (25, 36)])
    degenerate = SimpleNamespace(
        shape_type="rectangle", points=[_Pt(10, 10), _Pt(10, 20)]
    )
    nan_rect = SimpleNamespace(
        shape_type="rectangle", points=[_Pt(float("nan"), 1), _Pt(20, 30)]
    )
    polygon = SimpleNamespace(shape_type="polygon", points=[(0, 0), (10, 0), (10, 10)])

    assert extract_box_from_shape(good_rect, as_int=True) == [10, 12, 50, 40]
    assert extract_box_from_shape(degenerate, as_int=True) is None
    assert extract_box_from_shape(nan_rect) is None
    assert extract_boxes_from_shapes(
        [good_rect, tuple_rect, degenerate, nan_rect, polygon],
        as_int=True,
        shape_type="rectangle",
    ) == [[10, 12, 50, 40], [5, 6, 25, 36]]

    # normalize_prompt_boxes matches normalize_exemplar_boxes
    assert normalize_prompt_boxes([[80, 90, 20, 10]], 100, 100) == [
        [20.0, 10.0, 80.0, 90.0]
    ]

    # scored_boxes_to_candidates skips malformed boxes and preserves finite scores
    scored = scored_boxes_to_candidates(
        [([1, 2, 10, 20], 0.85), ([1, 2], 0.9), ([5, 5, 15, 15], float("nan"))],
        label="pellet",
        source="countgd",
    )
    assert len(scored) == 2
    assert scored[0].score == pytest.approx(0.85)
    assert scored[1].score == 0.0

    # collect_detector_candidates handles count_objects & predict_detections overrides
    class _LegacyCounter:
        def count_objects(
            self,
            _img,
            *,
            text_prompt,
            exemplar_image=None,
            exemplar_boxes=None,
            confidence_threshold=0.23,
        ):
            _ = (text_prompt, exemplar_image, exemplar_boxes, confidence_threshold)
            return [[10, 10, 30, 30]]

    legacy_cands = collect_detector_candidates(
        _LegacyCounter(),
        np.zeros((50, 50, 3), dtype=np.uint8),
        "pellet",
        box_threshold=0.3,
        fallback_score=0.55,
        source="countgd_exemplar",
        exemplar_boxes=[[1, 1, 5, 5]],
    )
    assert len(legacy_cands) == 1
    assert legacy_cands[0].score == pytest.approx(0.55)
    assert legacy_cands[0].source == "countgd_exemplar"

    shapes = candidates_to_rectangle_shapes(
        legacy_cands,
        assign_instances=True,
        use_group_id=False,
        description="grounding_sam",
    )
    assert len(shapes) == 1
    assert shapes[0].label == "pellet_0"
    assert shapes[0].description == "grounding_sam"
    assert shapes[0].other_data["detector_score"] == "0.55"
    assert shapes[0].other_data["source"] == "countgd_exemplar"


# ---------------------------------------------------------------------------
# 5. Cross-subsystem deduplication (Florence-2 & Mask R-CNN)
# ---------------------------------------------------------------------------


def test_florence2_and_maskrcnn_reuse_shared_detection_primitives(
    tmp_path: Path,
) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from annolid.core.models.adapters.maskrcnn_torchvision import (
        TorchvisionMaskRCNNAdapter,
    )
    from annolid.core.models.base import ModelRequest
    from annolid.gui.widgets import florence2_widget
    from annolid.vision.florence_2 import Florence2Predictor, _normalize_image_input

    # florence2_widget delegates stop-event introspection to annolid.detector.base
    assert florence2_widget._callable_accepts_stop_event is accepts_stop_event

    # Florence-2 _normalize_image_input handles grayscale/RGBA via load_image_rgb_array
    pil_g, np_g = _normalize_image_input(np.zeros((12, 14), dtype=np.uint8))
    assert pil_g.size == (14, 12) and np_g.shape == (12, 14, 3)

    # Florence2Predictor supports context manager cleanup
    with Florence2Predictor(model_name="dummy/florence") as pred:
        pred._model = object()  # type: ignore[assignment]
        pred._processor = object()  # type: ignore[assignment]
    assert pred._model is None and pred._processor is None

    # TorchvisionMaskRCNNAdapter loads path via shared load_image_rgb_array & honors device='cpu'
    img_path = tmp_path / "maskrcnn_sample.png"
    Image.new("RGB", (20, 15), color=(11, 22, 33)).save(img_path)

    class _DummyModel:
        def to(self, _dev):
            return self

        def eval(self):
            return self

        def __call__(self, _tensors):
            return [{"boxes": [], "labels": [], "scores": []}]

    adapter = TorchvisionMaskRCNNAdapter(
        device="cpu", model_factory=lambda: _DummyModel()
    )
    resp = adapter.predict(ModelRequest(task="detect", image_path=str(img_path)))
    assert str(adapter._device) == "cpu"
    assert resp.output["detections"] == []
    adapter.close()


def test_collect_detector_candidates_skips_unsupported_exemplar_kwargs() -> None:
    class _NoExemplarDetector:
        def predict_detections(
            self,
            image,
            text_prompt=None,
            *,
            box_threshold=None,
            nms_iou_threshold=0.50,
            stop_event=None,
        ):
            _ = (image, text_prompt, box_threshold, nms_iou_threshold, stop_event)
            return [
                DetectionBoxCandidate(
                    bbox=(1.0, 2.0, 10.0, 12.0),
                    label="mouse",
                    score=0.8,
                    source="stub",
                )
            ]

    cands = collect_detector_candidates(
        _NoExemplarDetector(),
        np.zeros((20, 20, 3), dtype=np.uint8),
        "mouse",
        exemplar_boxes=[[1, 2, 5, 6]],
        exemplar_image=np.zeros((20, 20, 3), dtype=np.uint8),
    )
    assert len(cands) == 1
    assert cands[0].label == "mouse"
