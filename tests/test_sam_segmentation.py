"""Regression tests for consolidated Annolid SAM/SAM2/EfficientTAM/SAM3 wrappers."""

from __future__ import annotations

import subprocess
import sys
import threading

import numpy as np
import pytest


def test_sam_wrapper_modules_import_cleanly_in_lean_environment() -> None:
    """Annolid SAM wrapper modules stay importable without ML/GUI/Hydra/SciPy extras."""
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
    "hydra",
    "huggingface_hub",
    "pycocotools",
    "shapely",
    "qtpy",
    "PySide6",
    "PyQt5",
    "gdown",
    "tokenizers",
}
_real_import = builtins.__import__

def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if root in BLOCKED:
        raise ModuleNotFoundError(f"Blocked optional dependency: {name}", name=root)
    return _real_import(name, globals, locals, fromlist, level)

builtins.__import__ = _guarded_import
for mod_name in (
    "annolid.segmentation.SAM",
    "annolid.segmentation.SAM.common",
    "annolid.segmentation.SAM.vis",
    "annolid.segmentation.SAM.sam_v2",
    "annolid.segmentation.SAM.edge_sam_bg",
    "annolid.segmentation.SAM.utils",
    "annolid.segmentation.SAM.embeddings",
    "annolid.segmentation.SAM.efficient_sam",
    "annolid.segmentation.SAM.hq_sam",
    "annolid.segmentation.SAM.efficientvit_sam",
    "annolid.segmentation.SAM.sam_hq",
    "annolid.segmentation.SAM.sam_hq.sam_hq",
    "annolid.segmentation.SAM.sam3",
    "annolid.segmentation.SAM.sam3.aliases",
    "annolid.segmentation.SAM.sam3.prompt_builder",
    "annolid.segmentation.SAM.sam3.recovery",
    "annolid.segmentation.SAM.sam3.session_runtime",
    "annolid.segmentation.SAM.sam3.track_identity",
    "annolid.segmentation.SAM.sam3.video_window_inference",
    "annolid.segmentation.SAM.sam3.window_refresh",
    "annolid.segmentation.SAM.sam3.windowed_runner",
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
    assert proc.returncode == 0, f"Lean SAM import failed:\n{proc.stderr}"


def test_sam_common_helpers_and_gui_manager_delegation() -> None:
    from annolid.gui.features.viewers import _LazySam2Manager, _LazySam3Manager
    from annolid.gui.widgets.sam2_manager import Sam2Manager
    from annolid.gui.widgets.sam3_manager import Sam3Manager
    from annolid.segmentation.SAM.common import (
        SAM_PIXEL_MEAN_F32,
        SAM_PIXEL_STD_F32,
        is_sam2_model,
        is_sam3_model,
        json_safe_strict,
        parse_frame_index_from_path,
    )

    assert SAM_PIXEL_MEAN_F32.flags.writeable is False
    assert SAM_PIXEL_STD_F32.flags.writeable is False

    assert is_sam2_model("SAM2_Hiera_S", "sam2_hiera_small.pt") is True
    assert is_sam2_model("cutie_sam2_hiera", "") is False
    assert is_sam3_model("SAM3", "sam3.pt") is True
    assert is_sam3_model("cutie-sam3-bodyparts", "cutie-sam3.pth") is False

    assert Sam2Manager.is_sam2_model is is_sam2_model
    assert Sam3Manager.is_sam3_model is is_sam3_model
    assert _LazySam2Manager.is_sam2_model("sam2_hiera_l", "") is True
    assert _LazySam2Manager.is_sam2_model("cutie_sam2_hiera", "") is False
    assert _LazySam3Manager.is_sam3_model("sam3", "") is True
    assert _LazySam3Manager.is_sam3_model("cutie-sam3", "") is False

    assert parse_frame_index_from_path("video_000000042.json") == 42
    assert parse_frame_index_from_path("00015.json") == 15
    assert parse_frame_index_from_path("no_digits.json", default=7) == 7

    class _DuckTensor:
        def detach(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [1.0, float("nan"), float("inf")]

    cleaned = json_safe_strict(
        {
            "arr": np.array([1, 2], dtype=np.int32),
            "tensor": _DuckTensor(),
            "nan": float("nan"),
        }
    )
    assert cleaned == {"arr": [1, 2], "tensor": [1.0, None, None], "nan": None}


def test_sam2_and_efficienttam_share_propagation_pipeline(tmp_path) -> None:
    from annolid.segmentation.SAM.sam_v2 import (
        BaseSAMVideoProcessor,
        EfficientTAMVideoProcessor,
        SAM2VideoProcessor,
        _VideoMaskPropagationProcessor,
    )

    assert issubclass(SAM2VideoProcessor, _VideoMaskPropagationProcessor)
    assert issubclass(EfficientTAMVideoProcessor, _VideoMaskPropagationProcessor)
    assert SAM2VideoProcessor._propagate is EfficientTAMVideoProcessor._propagate
    assert (
        SAM2VideoProcessor.add_annotations is EfficientTAMVideoProcessor.add_annotations
    )
    assert SAM2VideoProcessor.run is EfficientTAMVideoProcessor.run

    # BaseSAMVideoProcessor strictly honors explicit device='cpu' and context manager
    frame_dir = tmp_path / "clip"
    frame_dir.mkdir()
    with BaseSAMVideoProcessor(str(frame_dir), {1: "mouse"}, device="cpu") as processor:
        assert processor.device == "cpu"
        processor.predictor = object()
    assert processor.predictor is None

    # Shared add_annotations dispatches points, box, and mask consistently
    recorded: list[tuple[str, int, int]] = []

    class _FakePredictor:
        def add_new_points_or_box(
            self,
            *,
            inference_state,
            frame_idx,
            obj_id,
            points=None,
            labels=None,
            box=None,
        ):
            kind = "box" if box is not None else "points"
            recorded.append((kind, frame_idx, obj_id))

        def add_new_mask(self, *, inference_state, frame_idx, obj_id, mask):
            recorded.append(("mask", frame_idx, obj_id))

    etam = EfficientTAMVideoProcessor.__new__(EfficientTAMVideoProcessor)
    etam.predictor = _FakePredictor()
    etam.add_annotations(
        {},
        0,
        1,
        [
            {"type": "points", "points": [[1, 2]], "labels": [1]},
            {"type": "box", "box": [0, 0, 10, 10]},
            {"type": "mask", "mask": np.ones((4, 4), dtype=np.uint8)},
        ],
    )
    assert recorded == [("points", 0, 1), ("box", 0, 1), ("mask", 0, 1)]


def test_edge_sam_process_video_frames_terminates_and_clamps_bounds() -> None:
    from annolid.segmentation.SAM.edge_sam_bg import VideoProcessor

    proc = VideoProcessor.__new__(VideoProcessor)
    proc.pred_worker = None
    proc.num_frames = 5
    visited: list[int] = []
    proc.process_frame = lambda idx: visited.append(int(idx))

    # Must not crash when pred_worker is None, must not loop infinitely, and must
    # clamp end_frame to num_frames - 1 (no out-of-range frame index 5).
    result = proc.process_video_frames(
        start_frame=0,
        end_frame=None,
        step=2,
        is_cutie=False,
        point_tracking=False,
    )
    assert result is None
    assert visited == [0, 2, 4]


def test_sam3_recovery_shared_reacquire_single_and_batch() -> None:
    from contextlib import contextmanager

    from annolid.segmentation.SAM.sam3.recovery import (
        reacquire_frame_with_visual_and_text,
        reacquire_frames_with_visual_and_text,
    )

    class _FakeRecoveryManager:
        def __init__(self) -> None:
            self.text_prompt = "mouse"
            self.id_to_labels = {1: "mouse_1"}
            self.sliding_window_size = 5
            self._frame_track_ids = {0: {1}}
            self._track_last_seen_frame = {1: 0}
            self._frame_masks = {0: {"1": np.ones((4, 4), dtype=np.uint8)}}
            self._frames_processed = {0}
            self.handled: list[int] = []
            self.sessions_opened = 0

        @contextmanager
        def _session_scope(self, _device, auto_close=True):
            _ = auto_close
            self.sessions_opened += 1
            yield

        def _reset_session_state(self) -> None:
            pass

        def _reset_action_history_if_supported(self) -> None:
            pass

        @staticmethod
        def _label_hints_from_ids(ids, mapping):
            return [mapping[i] for i in sorted(ids)]

        def add_prompt(self, *, frame_idx, **_kwargs):
            return {"outputs": {"frame": frame_idx}}

        def _map_outputs_to_global_ids_at_frame(self, outputs, **_kwargs):
            return outputs

        @staticmethod
        def _output_candidate_mask_count(_outputs) -> int:
            return 1

        def total_frames_estimate(self) -> int:
            return 10

        def _handle_frame_outputs(self, *, frame_idx, **_kwargs) -> None:
            self.handled.append(int(frame_idx))

    mgr1 = _FakeRecoveryManager()
    reacquire_frame_with_visual_and_text(mgr1, 1)
    assert mgr1.sessions_opened == 1
    assert mgr1.handled == [1]

    mgr2 = _FakeRecoveryManager()
    reacquire_frames_with_visual_and_text(mgr2, [1, 2])
    assert mgr2.sessions_opened == 1
    assert mgr2.handled == [1, 2]


def test_segment_anything_resize_matches_shared_preprocess_shape() -> None:
    from annolid.segmentation.SAM.segment_anything import (
        _compute_scale_to_resize_image,
    )
    from annolid.segmentation.SAM.vis import get_preprocess_shape

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    scale, new_h, new_w = _compute_scale_to_resize_image(1024, img)
    assert (new_h, new_w) == get_preprocess_shape(480, 640, 1024)
    assert scale == pytest.approx(1024.0 / 640.0)


def test_sam_v2_stop_event_stops_propagation_cooperatively() -> None:
    from annolid.segmentation.SAM.sam_v2 import SAM2VideoProcessor

    stop_event = threading.Event()
    saved_frames: list[int] = []

    class _FakeMask:
        def __gt__(self, _other):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.ones((1, 4, 4), dtype=bool)

    class _FakePredictor:
        def propagate_in_video(self, _state):
            for idx in range(5):
                if idx == 2:
                    stop_event.set()
                yield idx, [1], [_FakeMask()]

    proc = SAM2VideoProcessor.__new__(SAM2VideoProcessor)
    proc.video_dir = "/tmp"
    proc.frame_shape = (4, 4, 3)
    proc._stop_event = stop_event
    proc._pred_worker = None
    proc._stop_requested = False
    proc.predictor = _FakePredictor()
    proc._save_annotations = lambda fn, md, fs, frame_idx=None: saved_frames.append(
        int(frame_idx)
    )

    proc._propagate({})
    assert saved_frames == [0, 1]


def test_sam2_initialize_predictor_uses_resolved_download_fallback_path(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.segmentation.SAM import sam_v2

    fallback_ckpt = tmp_path / "cache" / "sam2.1_hiera_small.pt"
    fallback_ckpt.parent.mkdir(parents=True)
    fallback_ckpt.write_bytes(b"weights")

    captured: dict[str, object] = {}

    def _fake_builder(model_config, checkpoint_path, device=None):
        captured["model_config"] = model_config
        captured["checkpoint_path"] = checkpoint_path
        captured["device"] = device
        return object()

    monkeypatch.setattr(
        sam_v2, "configure_hydra_config_module", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        sam_v2,
        "cancellable_download_file",
        lambda *_a, **_kw: str(fallback_ckpt),
    )

    proc = sam_v2.SAM2VideoProcessor.__new__(sam_v2.SAM2VideoProcessor)
    proc.model_config = "sam2.1_hiera_s.yaml"
    proc.checkpoint_path = str(tmp_path / "readonly_missing" / "sam2.1_hiera_small.pt")
    proc.device = "cpu"
    proc._stop_event = None
    proc._pred_worker = None
    proc._stop_requested = False
    monkeypatch.setattr(proc, "_load_sam2_builder", lambda: _fake_builder)

    proc._initialize_predictor()

    assert proc.checkpoint_path == str(fallback_ckpt)
    assert captured["checkpoint_path"] == str(fallback_ckpt)


def test_sam2_propagate_accepts_numpy_and_detached_masks() -> None:
    from annolid.segmentation.SAM.sam_v2 import SAM2VideoProcessor

    saved: list[tuple[int, dict[str, np.ndarray]]] = []

    class _DetachableTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr
            self.detached = False

        def __gt__(self, threshold: float):
            return _DetachableTensor(self._arr > threshold)

        def detach(self):
            self.detached = True
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    tensor_mask = _DetachableTensor(np.ones((1, 4, 4), dtype=np.float32))
    numpy_mask = np.ones((1, 4, 4), dtype=np.float32)

    class _FakePredictor:
        def propagate_in_video(self, _state):
            yield 0, [1, 2], [tensor_mask, numpy_mask]

    proc = SAM2VideoProcessor.__new__(SAM2VideoProcessor)
    proc.video_dir = "/tmp"
    proc.frame_shape = (4, 4, 3)
    proc._stop_event = None
    proc._pred_worker = None
    proc._stop_requested = False
    proc.predictor = _FakePredictor()
    proc._save_annotations = lambda _fn, md, _fs, frame_idx=None: saved.append(
        (int(frame_idx), md)
    )

    proc._propagate({})
    assert len(saved) == 1
    assert saved[0][0] == 0
    assert saved[0][1]["1"].shape == (4, 4)
    assert saved[0][1]["2"].shape == (4, 4)


def test_sam3_adapter_process_video_forwards_stop_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.segmentation.SAM.sam3 import adapter as sam3_adapter

    assert sam3_adapter.process_video.allow_force_thread_terminate is False

    seen: dict[str, object] = {}

    class _FakeProcessor:
        def __init__(self, **_kwargs) -> None:
            pass

        def run(self, *, stop_event=None) -> str:
            seen["stop_event"] = stop_event
            return "Stopped by user."

    monkeypatch.setattr(
        sam3_adapter,
        "load_manual_seed_annotations_from_video",
        lambda _p: ([], {}),
    )
    monkeypatch.setattr(sam3_adapter, "SAM3VideoProcessor", _FakeProcessor)

    ev = threading.Event()
    out = sam3_adapter.process_video("dummy.mp4", stop_event=ev)
    assert out == "Stopped by user."
    assert seen["stop_event"] is ev
