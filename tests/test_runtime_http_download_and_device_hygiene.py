"""Tests for hardened HTTP/download helpers and unified PyTorch device/cache hygiene."""

from __future__ import annotations

import builtins
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(payload)
        self.headers = dict(headers or {})

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def close(self) -> None:
        self._buf.close()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()
        return False


def test_mediapipe_model_download_uses_safe_http_and_rejects_unsafe_urls(
    monkeypatch, tmp_path: Path
) -> None:
    import annolid.realtime.mediapipe_engine as mp_mod
    from annolid.realtime.mediapipe_engine import MediaPipeEngine

    fake_module_file = tmp_path / "pkg" / "mediapipe_engine.py"
    fake_module_file.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(mp_mod, "__file__", str(fake_module_file))

    engine = object.__new__(MediaPipeEngine)
    engine.model_identifier = "mediapipe_pose"
    download_dir = tmp_path / "cache"
    download_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        engine,
        "_resolve_writable_models_dir",
        lambda _bundled: download_dir,
    )

    # Rejects plaintext http:// and private/loopback URLs before touching urlopen.
    monkeypatch.setitem(
        MediaPipeEngine.MODEL_URLS,
        "mediapipe_pose",
        "http://example.com/pose_landmarker_heavy.task",
    )
    with pytest.raises(ValueError, match="Unsupported URL scheme"):
        engine._ensure_model_exists()

    monkeypatch.setitem(
        MediaPipeEngine.MODEL_URLS,
        "mediapipe_pose",
        "https://127.0.0.1/pose_landmarker_heavy.task",
    )
    with pytest.raises(ValueError, match="Blocked private or internal"):
        engine._ensure_model_exists()

    # Downloads atomically through safe_urlopen and honors monkeypatched urlopen.
    seen_urls: list[str] = []

    def _fake_urlopen(req, timeout=0):
        seen_urls.append(req.full_url)
        return _FakeHTTPResponse(b"TASK-MODEL-BYTES")

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setitem(
        MediaPipeEngine.MODEL_URLS,
        "mediapipe_pose",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker_heavy.task",
    )
    downloaded = engine._ensure_model_exists()
    assert downloaded == download_dir / "pose_landmarker_heavy.task"
    assert downloaded.read_bytes() == b"TASK-MODEL-BYTES"
    assert seen_urls == [
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker_heavy.task"
    ]
    assert list(download_dir.glob("*.part")) == []


def test_ollama_probe_and_chat_use_safe_http_with_bounded_reads(monkeypatch) -> None:
    from annolid.behavior import segment_labeling
    from annolid.core.models.adapters import llm_chat as llm_chat_mod

    segment_labeling._OLLAMA_MODEL_CAPABILITY_CACHE.clear()

    # Unsupported scheme returns None on capability probe and RuntimeError on native chat.
    assert (
        segment_labeling.ollama_model_supports_vision(
            "llava:latest", host="file:///etc/passwd"
        )
        is None
    )

    adapter = llm_chat_mod.LLMChatAdapter()
    adapter._config = SimpleNamespace(
        base_url="ftp://127.0.0.1:11434/v1", model="llava:latest"
    )
    with pytest.raises(RuntimeError, match="Unsupported Ollama endpoint URL"):
        adapter._create_native_ollama_chat(
            messages=[{"role": "user", "content": "hi"}],
            image_path="",
            temperature=0.0,
            max_tokens=16,
            extra_body={},
        )

    # Localhost Ollama works via safe_urlopen and respects monkeypatched urlopen.
    def _fake_urlopen(req, timeout=0):
        if req.full_url.endswith("/api/show"):
            return _FakeHTTPResponse(
                json.dumps({"capabilities": ["completion", "vision"]}).encode("utf-8")
            )
        return _FakeHTTPResponse(
            json.dumps({"message": {"content": "grooming"}}).encode("utf-8")
        )

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    assert (
        segment_labeling.ollama_model_supports_vision(
            "llava:latest", host="http://127.0.0.1:11434"
        )
        is True
    )
    adapter._config = SimpleNamespace(
        base_url="http://127.0.0.1:11434/v1", model="llava:latest"
    )
    chat_payload = adapter._create_native_ollama_chat(
        messages=[{"role": "user", "content": "classify"}],
        image_path="",
        temperature=0.0,
        max_tokens=32,
        extra_body={},
    )
    assert chat_payload == {"message": {"content": "grooming"}}

    # Oversized responses are rejected cleanly via read_bounded.
    def _oversized_urlopen(req, timeout=0):
        return _FakeHTTPResponse(b"x" * (5 * 1024 * 1024))

    segment_labeling._OLLAMA_MODEL_CAPABILITY_CACHE.clear()
    monkeypatch.setattr(urllib.request, "urlopen", _oversized_urlopen)
    assert (
        segment_labeling.ollama_model_supports_vision(
            "oversized-model", host="http://127.0.0.1:11434"
        )
        is None
    )


def test_sam_predictor_downloads_checkpoint_via_cancellable_download_and_resolves_device(
    qapp, monkeypatch, tmp_path: Path
) -> None:
    import sys
    import types

    from qtpy import QtGui, QtWidgets

    from annolid.gui.widgets.canvas import Canvas

    downloaded_calls: list[tuple[str, str, str]] = []
    loaded_checkpoints: list[str] = []
    moved_devices: list[str] = []

    class _FakeSam:
        def to(self, device: str):
            moved_devices.append(device)
            return self

    class _FakePredictor:
        def __init__(self, sam):
            self.sam = sam
            self.images: list[object] = []

        def set_image(self, image) -> None:
            self.images.append(image)

    fake_sa = types.ModuleType("segment_anything")
    fake_sa.sam_model_registry = {
        "vit_b": lambda checkpoint: (loaded_checkpoints.append(checkpoint), _FakeSam())[
            1
        ]
    }
    fake_sa.SamPredictor = _FakePredictor
    monkeypatch.setitem(sys.modules, "segment_anything", fake_sa)

    fallback_ckpt = tmp_path / "vit_b.pth"
    fallback_ckpt.write_bytes(b"weights")

    def _fake_download(url: str, dest_path, *, cache_subdir: str = "models", **_kw):
        downloaded_calls.append((url, str(dest_path), cache_subdir))
        return str(fallback_ckpt)

    import annolid.utils.cancellation as cancel_mod
    import annolid.utils.devices as devices_mod

    monkeypatch.setattr(cancel_mod, "cancellable_download_file", _fake_download)
    monkeypatch.setattr(devices_mod, "has_gpu", lambda: True)
    monkeypatch.setattr(devices_mod, "resolve_device_str", lambda *_a, **_kw: "cpu")
    monkeypatch.setattr(QtWidgets.QMessageBox, "about", lambda *_a, **_kw: None)

    canvas = Canvas()
    pm = QtGui.QPixmap(32, 32)
    pm.fill(QtGui.QColor("white"))
    canvas.pixmap = pm
    canvas.sam_predictor = None
    canvas.sam_config = {"weights": "vit_b", "device": "cuda", "maxside": 1024}

    real_isfile = os.path.isfile
    monkeypatch.setattr(
        os.path,
        "isfile",
        lambda p: False if str(p).endswith("vit_b.pth") else real_isfile(p),
    )

    canvas.loadSamPredictor()
    assert len(downloaded_calls) == 1
    assert downloaded_calls[0][0].endswith("sam_vit_b_01ec64.pth")
    assert downloaded_calls[0][2] == "sam"
    assert loaded_checkpoints == [str(fallback_ckpt)]
    assert moved_devices == []
    assert isinstance(canvas.sam_predictor, _FakePredictor)


def test_accelerator_cache_cleanup_delegates_to_clear_device_cache(monkeypatch) -> None:
    import annolid.utils.devices as devices_mod
    from annolid.jobs.tracking_worker import TrackingWorker
    from annolid.tracking import cutie_mask_manager as cutie_mod

    calls: list[dict[str, object]] = []

    def _record_clear(torch_module=None, device=None, *, collect_gc: bool = False):
        calls.append(
            {
                "has_torch": torch_module is not None,
                "device": device,
                "collect_gc": collect_gc,
            }
        )

    monkeypatch.setattr(devices_mod, "clear_device_cache", _record_clear)

    fake_torch = SimpleNamespace()
    monkeypatch.setattr(cutie_mod, "_lazy_torch", lambda: fake_torch)
    monkeypatch.setattr(
        cutie_mod,
        "_resolve_cutie_processor_cls",
        lambda: lambda *_a, **_kw: SimpleNamespace(cutie=object(), cfg={}),
    )
    monkeypatch.setattr(
        cutie_mod,
        "_resolve_inference_core_cls",
        lambda: lambda cutie, cfg=None: SimpleNamespace(cutie=cutie, cfg=cfg),
    )
    mgr = object.__new__(cutie_mod.CutieMaskManager)
    mgr._device = "mps"
    mgr._core = object()
    mgr._processor = object()
    mgr.video_path = "demo.mp4"
    mgr.config = SimpleNamespace(
        cutie_device="mps",
        cutie_mem_every=5,
        cutie_max_mem_frames=5,
        cutie_weights_path=None,
    )
    mgr._resolve_results_folder = lambda: "/tmp"
    assert mgr._reinitialize_cpu_core_on_oom(RuntimeError("MPS out of memory")) is True
    assert calls[-1] == {"has_torch": True, "device": None, "collect_gc": False}

    fake_worker = SimpleNamespace(logger=SimpleNamespace(debug=lambda *_a, **_kw: None))
    TrackingWorker._cleanup_general_processor(fake_worker, None, "cuda:0")
    assert calls[-1] == {"has_torch": False, "device": "cuda:0", "collect_gc": True}


def test_tracking_segment_controller_device_resolution_honors_cpu_only_and_torch_absence(
    monkeypatch,
) -> None:
    from annolid.gui.controllers.tracking_segment_controller import (
        TrackingSegmentController,
    )

    cpu_ctrl = TrackingSegmentController(SimpleNamespace(config={"use_cpu_only": True}))
    resolved_cpu = cpu_ctrl.get_tracking_device()
    assert str(resolved_cpu) == "cpu"

    real_import = builtins.__import__

    def _import_without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import_without_torch)
    auto_ctrl = TrackingSegmentController(SimpleNamespace(config={}))
    assert auto_ctrl.get_tracking_device() == "cpu"
