"""Regression tests for Annolid's refactored detector stack."""

from __future__ import annotations

from collections import OrderedDict
import queue
import subprocess
import sys
import textwrap
from types import SimpleNamespace
import warnings

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# 1. Lean-install & layer boundary checks (zero onnxruntime/torch/GUI leakage)
# ---------------------------------------------------------------------------


def test_detector_modules_import_without_optional_extras_or_gui() -> None:
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "onnxruntime",
            "torch",
            "torchvision",
            "tokenizers",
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
            "annolid.detector.grounding_dino",
            "annolid.detector.countgd.predict",
            "annolid.utils.bbox",
        ):
            importlib.import_module(mod_name)

        import annolid.detector as det_pkg
        assert det_pkg.BaseBoxDetector.__name__ == "BaseBoxDetector"
        assert det_pkg.GroundingDINO.__name__ == "GroundingDINO"
        assert det_pkg.ObjectCounter.__name__ == "ObjectCounter"
        assert issubclass(det_pkg.GroundingDINO, det_pkg.BaseBoxDetector)
        print("DETECTOR_LEAN_OK")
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
    assert "DETECTOR_LEAN_OK" in proc.stdout


def test_detector_package_lazy_exports_and_deprecated_build_detector() -> None:
    import annolid.detector as det_pkg

    assert "GroundingDINO" in dir(det_pkg)
    assert "BaseBoxDetector" in dir(det_pkg)
    with pytest.raises(NotImplementedError, match="removed"):
        det_pkg.build_detector()
    with pytest.raises(AttributeError):
        _ = det_pkg.NoSuchDetector


# ---------------------------------------------------------------------------
# 2. Shared detector bbox primitives (normalized_xywh_to_xyxy, nms_xyxy)
# ---------------------------------------------------------------------------


def test_normalized_xywh_to_xyxy_and_nms_xyxy() -> None:
    from annolid.utils.bbox import nms_xyxy, normalized_xywh_to_xyxy

    boxes = np.array(
        [
            [0.5, 0.5, 0.4, 0.2],  # centered -> [30, 80, 70, 120] on 200x100
            [0.0, 0.0, 0.5, 0.5],  # extends past top-left -> clipped to [0, 0, 25, 50]
        ],
        dtype=np.float64,
    )
    xyxy = normalized_xywh_to_xyxy(boxes, image_height=200, image_width=100, clip=True)
    np.testing.assert_allclose(xyxy[0], [30.0, 80.0, 70.0, 120.0])
    np.testing.assert_allclose(xyxy[1], [0.0, 0.0, 25.0, 50.0])
    assert normalized_xywh_to_xyxy([], 100, 100).shape == (0, 4)

    # Pure-NumPy nms_xyxy matches standard IoU NMS behavior
    nms_boxes = [
        [0.0, 0.0, 20.0, 20.0],
        [1.0, 1.0, 21.0, 21.0],  # high IoU with box 0 -> suppressed
        [50.0, 50.0, 70.0, 70.0],
    ]
    kept = nms_xyxy(nms_boxes, [0.95, 0.80, 0.60], iou_threshold=0.5)
    assert kept == [0, 2]
    assert nms_xyxy([], [], 0.5) == []
    with pytest.raises(ValueError, match="scores"):
        nms_xyxy(nms_boxes, [0.9], 0.5)


# ---------------------------------------------------------------------------
# 3. GroundingDINO bug fixes: stable sigmoid, grayscale/BGRA, configs,
#    multi-batch mask reset, non-mutating posmap + OOB guard, context manager
# ---------------------------------------------------------------------------


def test_grounding_dino_bug_fixes_and_context_manager() -> None:
    from annolid.detector.grounding_dino import GroundingDINO

    # 1. Numerically stable sigmoid never overflows on extreme negative logits
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sig = GroundingDINO.sigmoid(np.array([-1000.0, -50.0, 0.0, 50.0, 1000.0]))
    assert not caught
    assert np.all(np.isfinite(sig))
    assert sig[0] == pytest.approx(0.0)
    assert sig[2] == pytest.approx(0.5)
    assert sig[-1] == pytest.approx(1.0)

    # 2. _get_configs supports both variants and raises ValueError on unknown type
    cfg_b = GroundingDINO._get_configs("groundingdino_swinb_cogcoor")
    cfg_t = GroundingDINO._get_configs("groundingdino_swint_ogc")
    assert cfg_b["backbone"] == "swin_B_384_22k"
    assert cfg_t["backbone"] == "swin_T_224_1k"
    with pytest.raises(ValueError, match="Unsupported GroundingDINO model_type"):
        GroundingDINO._get_configs("unknown_model_type")

    # 3. _get_phrases_from_posmap does not mutate caller's posmap and guards OOB indices
    posmap = np.array([True, True, False, True, True, True], dtype=bool)
    posmap_orig = posmap.copy()
    tokenized = {"input_ids": np.array([101, 2001, 1012, 102], dtype=np.int64)}
    fake_tok = SimpleNamespace(decode=lambda ids: ",".join(str(i) for i in ids))
    decoded = GroundingDINO._get_phrases_from_posmap(posmap, tokenized, fake_tok)
    np.testing.assert_array_equal(posmap, posmap_orig)
    assert decoded == "2001,102"  # OOB positions 4 and 5 safely skipped

    # 4. Multi-batch attention mask resets previous_col between batch rows
    batch_ids = np.array(
        [
            [101, 10, 11, 1012, 102],
            [101, 20, 1012, 21, 102],
        ],
        dtype=np.int64,
    )
    attn, pos_ids, c2t = (
        GroundingDINO._generate_masks_with_special_tokens_and_transfer_map(
            {"input_ids": batch_ids}, (101, 102, 1012, 1029)
        )
    )
    assert attn.shape == (2, 5, 5)
    # Row 1 token index 1..2 ("20 .") must attend to each other and have position IDs [0, 1]
    assert bool(attn[1, 1, 2]) is True
    assert bool(attn[1, 2, 1]) is True
    np.testing.assert_array_equal(pos_ids[1, 1:3], [0, 1])
    assert len(c2t) == 2 and c2t[1].shape == (1, 5)

    # 5. preprocess handles 2D grayscale & 4-channel BGRA images without broadcast crash
    gd = GroundingDINO.__new__(GroundingDINO)
    gd.target_size = (32, 32)
    gd._text_cache_max_entries = 4
    gd._text_inputs_cache = OrderedDict()
    closed = {"called": False}
    gd.net = SimpleNamespace(
        max_text_len=32,
        tokenizer=SimpleNamespace(
            encode=lambda _t: SimpleNamespace(
                ids=[101, 2001, 1012, 102],
                type_ids=[0, 0, 0, 0],
                attention_mask=[1, 1, 1, 1],
            )
        ),
        close=lambda: closed.__setitem__("called", True),
    )
    with gd:
        blob_gray, _, _ = gd.preprocess(np.zeros((20, 20), dtype=np.uint8), "mouse")
        blob_bgra, _, _ = gd.preprocess(np.zeros((20, 20, 4), dtype=np.uint8), "mouse")
        assert blob_gray.shape == (1, 3, 32, 32)
        assert blob_bgra.shape == (1, 3, 32, 32)
    assert closed["called"] is True
    assert gd.net is None


# ---------------------------------------------------------------------------
# 4. ONNXBaseModel lifecycle, closed-session guard, and validation
# ---------------------------------------------------------------------------


def test_onnx_base_model_context_manager_and_closed_session_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import annolid.inference.onnx_model as onnx_mod

    monkeypatch.setattr(
        onnx_mod.ort, "get_available_providers", lambda: ["CPUExecutionProvider"]
    )
    monkeypatch.setattr(
        onnx_mod.ort,
        "InferenceSession",
        lambda path, *, providers=None, sess_options=None: SimpleNamespace(
            path=path,
            get_inputs=lambda: [SimpleNamespace(name="img", shape=(1, 3, 32, 32))],
            get_outputs=lambda: [SimpleNamespace(name="logits")],
        ),
    )

    with pytest.raises(ValueError, match="model_path"):
        onnx_mod.ONNXBaseModel("")

    with onnx_mod.ONNXBaseModel("dummy.onnx") as model:
        assert model.get_input_name() == "img"
        assert model.get_input_shape() == (1, 3, 32, 32)
        assert model.get_output_names() == ["logits"]

    assert model.ort_session is None
    with pytest.raises(RuntimeError, match="closed"):
        model.get_input_name()
    with pytest.raises(RuntimeError, match="closed"):
        model.get_onnx_inference(np.zeros((1, 3, 32, 32), dtype=np.float32))


# ---------------------------------------------------------------------------
# 5. MaskRCNN Segmentor queue-overlap deadlock fix & MaskRCNNAdapter normalization
# ---------------------------------------------------------------------------


def test_segmentor_queue_overlap_no_deadlock_when_subject_queue_empty() -> None:
    from annolid.inference.predict import Segmentor

    seg = Segmentor.__new__(Segmentor)
    seg.subject_queue = queue.PriorityQueue(3)
    seg.left_object_queue = queue.PriorityQueue(3)
    seg.right_object_queue = queue.PriorityQueue(3)

    # Populating only left/right object queues while subject_queue is empty
    # previously blocked forever on subject_queue.get()!
    seg.left_object_queue.put((0.1, 0, {"segmentation": "dummy"}))
    seg.right_object_queue.put((0.1, 0, {"segmentation": "dummy"}))
    assert seg.subject_overlap_with_left_object() is True
    assert seg.subject_overlap_with_right_object() is True
    assert seg.left_object_queue.qsize() == 1
    assert seg.right_object_queue.qsize() == 1


def test_countgd_wrapper_box_clamping_and_predict_detections_adapter() -> None:
    from PIL import Image
    from annolid.detector.countgd.predict import ObjectCounter

    counter = ObjectCounter.__new__(ObjectCounter)
    img = Image.new("RGB", (100, 80))
    # Out-of-bounds normalized box must clamp cleanly to [0, 100] x [0, 80]
    boxes = counter._convert_boxes_to_xyxy(
        img, np.array([[0.0, 0.0, 0.5, 0.5], [1.0, 1.0, 0.5, 0.5]], dtype=np.float32)
    )
    assert boxes == [[0, 0, 25, 20], [75, 60, 100, 80]]

    # predict_detections wraps count_objects into DetectionBoxCandidate objects
    counter.count_objects = lambda *_a, **_kw: [[10, 10, 50, 50], [11, 11, 51, 51]]
    cands = counter.predict_detections(img, text_prompt="mouse", nms_iou_threshold=0.5)
    assert len(cands) == 1
    assert cands[0].label == "mouse"
    assert cands[0].source == "countgd"
