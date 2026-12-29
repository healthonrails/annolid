"""Regression tests for consolidated shared primitives and cross-repo deduplication."""

from __future__ import annotations

import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest


def test_consolidated_modules_import_cleanly_in_lean_environment() -> None:
    """Shared utils, detector text_prompt, and SAM vis stay lean without ML/GUI extras."""
    code = r"""
import builtins
import importlib
import sys

BLOCKED = {
    "torch",
    "torchvision",
    "onnxruntime",
    "scipy",
    "matplotlib",
    "pandas",
    "qtpy",
    "PySide6",
    "PyQt5",
    "gdown",
    "tokenizers",
    "huggingface_hub",
    "pycocotools",
}
_real_import = builtins.__import__

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if root in BLOCKED:
        raise ModuleNotFoundError(f"Blocked optional dependency: {name}", name=root)
    return _real_import(name, globals, locals, fromlist, level)

builtins.__import__ = _guarded_import
for mod_name in (
    "annolid.utils.devices",
    "annolid.utils.numerics",
    "annolid.utils.onnx_runtime",
    "annolid.utils.cancellation",
    "annolid.utils.misc",
    "annolid.detector",
    "annolid.detector.base",
    "annolid.detector.text_prompt",
    "annolid.detector.countgd.predict",
    "annolid.segmentation.SAM",
    "annolid.segmentation.SAM.vis",
    "annolid.segmentation.SAM.utils",
    "annolid.segmentation.SAM.embeddings",
    "annolid.segmentation.SAM.efficient_sam",
    "annolid.segmentation.SAM.hq_sam",
    "annolid.segmentation.SAM.efficientvit_sam",
    "annolid.segmentation.SAM.sam_hq",
    "annolid.segmentation.SAM.sam_hq.sam_hq",
    "annolid.behavior.config",
):
    sys.modules.pop(mod_name, None)
    importlib.import_module(mod_name)
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean import failed:\n{proc.stderr}"


def _make_fake_torch(
    *, cuda: bool = False, cuda_count: int = 1, mps: bool = False
) -> SimpleNamespace:
    class _FakeDevice:
        def __init__(self, spec: str) -> None:
            self.spec = str(spec)
            if ":" in self.spec:
                self.type, idx = self.spec.split(":", 1)
                self.index = int(idx)
            else:
                self.type = self.spec
                self.index = None

        def __str__(self) -> str:
            return self.spec

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeDevice) and self.spec == other.spec

    return SimpleNamespace(
        device=_FakeDevice,
        cuda=SimpleNamespace(
            is_available=lambda: cuda,
            device_count=lambda: cuda_count if cuda else 0,
            empty_cache=lambda: None,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
        mps=SimpleNamespace(empty_cache=lambda: None),
    )


def test_unified_device_resolution_modes() -> None:
    from annolid.utils.devices import (
        get_device,
        is_mps_available,
        resolve_device_str,
        resolve_torch_device,
    )

    both = _make_fake_torch(cuda=True, cuda_count=2, mps=True)
    mps_only = _make_fake_torch(cuda=False, mps=True)
    cpu_only = _make_fake_torch(cuda=False, mps=False)

    assert is_mps_available(both) is True
    assert is_mps_available(cpu_only) is False

    # Auto selection priority: CUDA > MPS > CPU, with allow_mps and prefer_cuda_index flags
    assert get_device(torch_module=both) == "cuda"
    assert get_device(prefer_cuda_index=True, torch_module=both) == "cuda:0"
    assert get_device(torch_module=mps_only) == "mps"
    assert get_device(allow_mps=False, torch_module=mps_only) == "cpu"
    assert get_device(torch_module=cpu_only) == "cpu"

    # Explicit cpu is always honored strictly even when CUDA and MPS exist
    assert resolve_device_str("cpu", torch_module=both) == "cpu"
    assert resolve_device_str("CPU", torch_module=both) == "cpu"
    assert resolve_torch_device("cpu", torch_module=both).spec == "cpu"

    # Index shorthand ("0", "cuda1")
    assert (
        resolve_device_str("0", allow_index_shorthand=True, torch_module=both)
        == "cuda:0"
    )
    assert (
        resolve_device_str("cuda1", allow_index_shorthand=True, torch_module=both)
        == "cuda:1"
    )
    assert (
        resolve_device_str("0", allow_index_shorthand=True, torch_module=mps_only)
        == "mps"
    )
    assert (
        resolve_device_str("0", allow_index_shorthand=True, torch_module=cpu_only)
        == "cpu"
    )

    # fallback_to_auto vs fallback_to_cpu on unavailable CUDA index
    assert (
        resolve_device_str("cuda:5", fallback_to_auto=True, torch_module=both) == "cuda"
    )
    assert (
        resolve_device_str("cuda:0", fallback_to_auto=True, torch_module=mps_only)
        == "mps"
    )
    assert (
        resolve_device_str("cuda:0", fallback_to_cpu=True, torch_module=mps_only)
        == "cpu"
    )
    assert (
        resolve_device_str("mps", fallback_to_cpu=True, torch_module=cpu_only) == "cpu"
    )

    # torch.device instance input is supported transparently
    dev = both.device("cuda:1")
    assert resolve_torch_device(dev, fallback_to_auto=True, torch_module=both) == dev


def test_resolve_stop_event_precedence() -> None:
    from annolid.utils.cancellation import resolve_stop_event

    explicit = threading.Event()
    worker_pub = SimpleNamespace(stop_event=threading.Event())
    worker_priv = SimpleNamespace(_stop_event=threading.Event())
    empty_owner = SimpleNamespace()

    assert resolve_stop_event(explicit, worker_pub) is explicit
    assert resolve_stop_event(None, empty_owner, worker_pub) is worker_pub.stop_event
    assert resolve_stop_event(None, worker_priv) is worker_priv._stop_event
    assert resolve_stop_event(None, None, empty_owner) is None


def test_numerics_activations_and_imagenet_helpers() -> None:
    from annolid.detector.base import stable_sigmoid as detector_sigmoid
    from annolid.utils.numerics import (
        IMAGENET_MEAN,
        IMAGENET_MEAN_F32,
        IMAGENET_STD,
        IMAGENET_STD_F32,
        normalize_imagenet_chw,
        normalize_imagenet_hwc,
        stable_sigmoid,
        stable_softmax,
    )

    assert detector_sigmoid is stable_sigmoid
    assert IMAGENET_MEAN_F32.flags.writeable is False
    assert IMAGENET_STD_F32.flags.writeable is False
    with pytest.raises(ValueError):
        IMAGENET_MEAN_F32[0] = 0.0

    # Overflow-free sigmoid
    vals = stable_sigmoid([-1000.0, 0.0, 1000.0])
    assert np.all(np.isfinite(vals))
    assert vals[0] == pytest.approx(0.0, abs=1e-12)
    assert vals[1] == pytest.approx(0.5, abs=1e-12)
    assert vals[2] == pytest.approx(1.0, abs=1e-12)

    clipped = stable_sigmoid([-100.0, 100.0], clip_range=(-20.0, 20.0))
    assert clipped[0] == pytest.approx(1.0 / (1.0 + np.exp(20.0)), rel=1e-9)

    # Numerically stable softmax (large shift-invariance + dtype/eps)
    logits = np.array([[1000.0, 1001.0, 1002.0]], dtype=np.float64)
    probs = stable_softmax(logits, axis=-1)
    assert np.all(np.isfinite(probs))
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-12)
    assert probs[0, 2] > probs[0, 1] > probs[0, 0]

    probs_chw = stable_softmax(
        np.zeros((3, 2, 2), dtype=np.float32),
        axis=0,
        clip_shifted=(-40.0, 40.0),
        eps=1e-8,
        dtype=np.float32,
    )
    assert probs_chw.dtype == np.float32
    assert np.allclose(probs_chw, 1.0 / 3.0)

    # ImageNet HWC & CHW normalization
    rgb = np.full((4, 6, 3), 255, dtype=np.uint8)
    hwc = normalize_imagenet_hwc(rgb)
    chw = normalize_imagenet_chw(rgb)
    assert hwc.shape == (4, 6, 3) and hwc.dtype == np.float32 and hwc.flags.c_contiguous
    assert chw.shape == (3, 4, 6) and chw.dtype == np.float32 and chw.flags.c_contiguous
    expected = (1.0 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    assert np.allclose(hwc[0, 0], expected, atol=1e-5)
    assert np.allclose(chw[:, 0, 0], expected, atol=1e-5)


def test_text_prompt_candidate_helpers_and_legacy_adapter() -> None:
    from annolid.detector.text_prompt import (
        bboxes_output_to_candidates,
        boxes_to_candidates,
        collect_detector_candidates,
        normalize_prompt_output_mode,
        resolve_prompt_default_label,
    )
    from annolid.utils.prompts import DetectionBoxCandidate, parse_text_prompt

    assert normalize_prompt_output_mode("bbox") == "rectangle"
    assert normalize_prompt_output_mode("boxes") == "rectangle"
    assert normalize_prompt_output_mode("mask") == "mask"
    assert normalize_prompt_output_mode(None, is_polygon_output=True) == "polygon"
    assert normalize_prompt_output_mode(None, is_polygon_output=False) == "mask"

    parsed = parse_text_prompt("black mouse -> mouse_black, white mouse -> mouse_white")
    assert resolve_prompt_default_label(parsed, "") == "mouse_black"
    assert resolve_prompt_default_label(parse_text_prompt(""), "  ") == "object"

    cgd = boxes_to_candidates(
        [[1, 2, 10, 20]], label="mouse_black", score=0.6, source="countgd"
    )
    assert len(cgd) == 1
    assert cgd[0].bbox == (1.0, 2.0, 10.0, 20.0)
    assert cgd[0].source == "countgd"

    legacy = bboxes_output_to_candidates(
        [([0, 0, 10, 10], "white mouse"), ([5, 5, 20, 20], 0.85)],
        parsed,
        default_label="mouse_black",
    )
    assert legacy[0].label == "mouse_white" and legacy[0].score == 1.0
    assert legacy[1].label == "mouse_black" and legacy[1].score == pytest.approx(0.85)

    # Modern detector path forwards stop_event
    seen: dict[str, object] = {}

    class _ModernDetector:
        def predict_detections(
            self,
            _img,
            _prompt,
            *,
            box_threshold=None,
            nms_iou_threshold=0.5,
            stop_event=None,
        ):
            seen["stop_event"] = stop_event
            seen["box_threshold"] = box_threshold
            seen["nms_iou_threshold"] = nms_iou_threshold
            return [
                DetectionBoxCandidate(
                    bbox=(1.0, 2.0, 15.0, 25.0),
                    label="mouse_black",
                    score=0.9,
                    source="grounding_dino",
                )
            ]

    ev = threading.Event()
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    modern_out = collect_detector_candidates(
        _ModernDetector(),
        img,
        "black mouse -> mouse_black",
        box_threshold=0.4,
        iou_threshold=0.45,
        stop_event=ev,
    )
    assert len(modern_out) == 1 and modern_out[0].label == "mouse_black"
    assert seen["stop_event"] is ev
    assert seen["box_threshold"] == 0.4
    assert seen["nms_iou_threshold"] == 0.45

    # Legacy predict_bboxes detector path (without stop_event parameter)
    class _LegacyDetector:
        def predict_bboxes(self, _img, _prompt):
            return [([2, 3, 12, 13], "white mouse")]

    legacy_out = collect_detector_candidates(
        _LegacyDetector(),
        img,
        "black mouse -> mouse_black, white mouse -> mouse_white",
        stop_event=ev,
    )
    assert len(legacy_out) == 1 and legacy_out[0].label == "mouse_white"


def test_sam_vis_helpers_and_cross_module_delegation() -> None:
    from annolid.segmentation.SAM.vis import (
        get_preprocess_shape,
        show_mask,
        show_points,
    )

    assert get_preprocess_shape(512, 1024, 1024) == (512, 1024)
    assert get_preprocess_shape(600, 800, 1024) == (768, 1024)

    class _FakeAx:
        def __init__(self) -> None:
            self.shown = []
            self.scattered = []

        def imshow(self, img) -> None:
            self.shown.append(img.shape)

        def scatter(self, x, y, **kwargs) -> None:
            self.scattered.append((len(x), len(y), kwargs["color"]))

    ax = _FakeAx()
    show_mask(np.ones((8, 10), dtype=np.float32), ax, random_color=False)
    show_points(
        np.array([[1, 2], [3, 4], [5, 6]]),
        np.array([1, 1, 0]),
        ax,
    )
    assert ax.shown == [(8, 10, 4)]
    assert ax.scattered == [(2, 2, "green"), (1, 1, "red")]

    # Cross-module delegation identities
    import importlib.util
    from pathlib import Path

    from annolid.detector.base import call_with_optional_stop
    from annolid.gui.widgets.canvas_ai_prompts import CanvasAiPromptMixin
    from annolid.motion import utils as motion_utils
    from annolid.utils.cancellation import is_stop_requested

    assert CanvasAiPromptMixin._call_with_optional_stop is call_with_optional_stop
    assert CanvasAiPromptMixin._is_stop_requested is is_stop_requested

    ops_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "tracker"
        / "cowtracker"
        / "cowtracker"
        / "utils"
        / "ops.py"
    )
    spec = importlib.util.spec_from_file_location("_test_cowtracker_ops", ops_path)
    assert spec is not None and spec.loader is not None
    cow_ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cow_ops)

    assert cow_ops.bilinear_sampler is motion_utils.bilinear_sampler
    assert cow_ops.coords_grid is motion_utils.coords_grid
    assert cow_ops.forward_interpolate is motion_utils.forward_interpolate
    assert cow_ops.upflow8 is motion_utils.upflow8


def test_residual_risk_hardening_edge_cases(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from annolid.detector.base import BaseBoxDetector
    from annolid.detector.countgd.predict import ObjectCounter
    from annolid.detector.text_prompt import (
        bboxes_output_to_candidates,
        boxes_to_candidates,
    )
    from annolid.segmentation.SAM.sam_hq.sam_hq import SamHQSegmenter
    from annolid.segmentation.SAM.segment_anything import SegmentAnythingModel
    from annolid.utils.numerics import (
        image_content_signature,
        normalize_imagenet_hwc,
    )
    from annolid.utils.onnx_runtime import require_onnxruntime

    # 1. image_content_signature matches across SAM-HQ and SegmentAnythingModel
    frame = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    non_contig = frame[:, ::-1, :]
    sig = image_content_signature(non_contig)
    assert SamHQSegmenter._compute_image_signature(non_contig) == sig
    assert SegmentAnythingModel._compute_image_key(non_contig) == sig

    # 2. normalize_imagenet_hwc rejects non-3ch images cleanly
    with pytest.raises(ValueError, match="Expected 3-channel RGB image"):
        normalize_imagenet_hwc(np.zeros((8, 8), dtype=np.uint8))

    # 3. Malformed / NaN / short boxes are skipped instead of crashing
    cands = boxes_to_candidates(
        [[1, 2, 3], [0, 0, float("nan"), 10], [1, 2, 10, 20], "bad"],  # type: ignore[list-item]
        label="mouse",
        score=float("nan"),
        source="countgd",
    )
    assert len(cands) == 1
    assert cands[0].bbox == (1.0, 2.0, 10.0, 20.0)
    assert cands[0].score == 0.0

    legacy = bboxes_output_to_candidates(
        [
            ([1, 2], "mouse"),  # too short
            ("not_a_pair",),  # type: ignore[list-item]
            ([1, 2, 10, 20], float("inf")),
        ],
        "mouse",
        default_label="mouse",
    )
    assert len(legacy) == 1
    assert legacy[0].bbox == (1.0, 2.0, 10.0, 20.0)
    assert legacy[0].score == 0.0

    # 4. ObjectCounter inherits BaseBoxDetector
    assert issubclass(ObjectCounter, BaseBoxDetector)

    # 5. SamHQSegmenter strictly honors explicit device='cpu' even when CUDA+GPU exist
    import torch

    moved_devices: list[str] = []

    class _FakeSam:
        def to(self, device=None):
            moved_devices.append(str(device))
            return self

        def eval(self):
            return self

    fake_sa = types.ModuleType("segment_anything")
    fake_sa.sam_model_registry = {"vit_l": lambda checkpoint=None: _FakeSam()}  # type: ignore[attr-defined]
    fake_sa.SamPredictor = lambda sam: SimpleNamespace(
        sam=sam, reset_image=lambda: None
    )  # type: ignore[attr-defined]
    fake_sa.SamAutomaticMaskGenerator = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "segment_anything", fake_sa)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("annolid.segmentation.SAM.sam_hq.sam_hq.has_gpu", lambda: True)

    ckpt = tmp_path / "sam_hq_vit_l.pth"
    ckpt.write_bytes(b"ckpt")

    with SamHQSegmenter(checkpoint_path=str(ckpt), device="cpu") as seg_cpu:
        assert seg_cpu.device == "cpu"
    assert moved_devices[-1] == "cpu"

    with SamHQSegmenter(checkpoint_path=str(ckpt)) as seg_auto:
        assert seg_auto.device == "cuda"
    assert moved_devices[-1] == "cuda"

    # 6. require_onnxruntime raises clear diagnostic when onnxruntime is blocked
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ModuleNotFoundError, match="Demo Feature"):
        require_onnxruntime("Demo Feature")
