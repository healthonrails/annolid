"""Wave 8D regression tests: 34-file silent-catch triage & lean GUI import guard."""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import logging
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE8D_TARGET_FILES: tuple[Path, ...] = (
    REPO_ROOT / "annolid" / "core" / "agent" / "gui_backend" / "widget_bridge.py",
    REPO_ROOT / "annolid" / "core" / "media" / "video.py",
    REPO_ROOT / "annolid" / "data" / "videos.py",
    REPO_ROOT / "annolid" / "gui" / "controllers" / "tracking_data.py",
    REPO_ROOT / "annolid" / "gui" / "file_dock.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "csv_conversion_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "depth_sam_proxy_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "flags_overlay_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "model_identity_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "playback_draw_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "shared_polygon_edit_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "tooling_dialogs_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "boris_sync_dock.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "bot_explain.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "canvas_ai_prompts.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "dictionary_lookup.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "dino_training_ui_shared.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "keypoint_sequencer.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "sam3_manager.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "sam3d_manager.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "update_dialog.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "zone_panel.py",
    REPO_ROOT / "annolid" / "image_editing" / "backends" / "openai_compat_backend.py",
    REPO_ROOT / "annolid" / "postprocessing" / "social_zone_metrics.py",
    REPO_ROOT / "annolid" / "postprocessing" / "tracking_reports.py",
    REPO_ROOT / "annolid" / "realtime" / "recorder.py",
    REPO_ROOT / "annolid" / "realtime" / "sources.py",
    REPO_ROOT / "annolid" / "segmentation" / "videomt_onnx.py",
    REPO_ROOT / "annolid" / "services" / "fastpose_studio.py",
    REPO_ROOT / "annolid" / "services" / "frame_results.py",
    REPO_ROOT / "annolid" / "services" / "training_interop.py",
    REPO_ROOT / "annolid" / "services" / "training_telemetry.py",
    REPO_ROOT / "annolid" / "utils" / "audio_playback.py",
    REPO_ROOT / "annolid" / "yolo" / "tensorboard_logging.py",
)

WAVE8D_GUI_FILES: tuple[Path, ...] = tuple(
    path
    for path in WAVE8D_TARGET_FILES
    if path.relative_to(REPO_ROOT).parts[:2] == ("annolid", "gui")
)


# ---------------------------------------------------------------------------
# 1. Static AST invariants across all 34 triaged files
# ---------------------------------------------------------------------------


def test_zero_broad_silent_except_pass_across_all_34_wave8d_files() -> None:
    assert len(WAVE8D_TARGET_FILES) == 34
    offenders: list[str] = []
    for path in WAVE8D_TARGET_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            is_broad = (
                node.type is None
                or (
                    isinstance(node.type, ast.Name)
                    and node.type.id in {"Exception", "BaseException"}
                )
                or (
                    isinstance(node.type, ast.Tuple)
                    and any(
                        isinstance(elt, ast.Name)
                        and elt.id in {"Exception", "BaseException"}
                        for elt in node.type.elts
                    )
                )
            )
            is_silent_body = len(node.body) == 1 and (
                isinstance(node.body[0], ast.Pass)
                or (
                    isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and node.body[0].value.value is Ellipsis
                )
            )
            if is_broad and is_silent_body:
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    assert offenders == [], f"Found remaining broad silent except-pass: {offenders}"


def test_zero_forbidden_eager_top_level_imports_across_wave8d_gui_files() -> None:
    assert len(WAVE8D_GUI_FILES) == 19
    forbidden_prefixes = (
        "pandas",
        "matplotlib",
        "annolid.core.agent",
        "torch",
        "torchvision",
        "ultralytics",
        "scipy",
        "sklearn",
        "skimage",
    )
    offenders: list[str] = []
    for path in WAVE8D_GUI_FILES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(forbidden_prefixes):
                        offenders.append(f"{path.relative_to(REPO_ROOT)}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(forbidden_prefixes):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.module}")
    assert offenders == [], f"Found forbidden eager top-level imports: {offenders}"


# ---------------------------------------------------------------------------
# 2. Behavioral verification: narrowed guards fall back cleanly + log DEBUG
# ---------------------------------------------------------------------------


def _fake_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def test_triaged_wave8d_handlers_fallback_and_log_debug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from annolid.core.agent.gui_backend import widget_bridge
    from annolid.core.media import video as core_video
    from annolid.data import videos as data_videos
    from annolid.gui.mixins import model_identity_mixin
    from annolid.gui.mixins.depth_sam_proxy_mixin import DepthSamProxyMixin
    from annolid.gui.mixins.shared_polygon_edit_mixin import SharedPolygonEditMixin
    from annolid.gui.widgets.boris_sync_dock import SecondaryVideoTile
    from annolid.gui.widgets.dino_training_ui_shared import (
        apply_dino_bce_control_state,
        apply_dino_head_control_state,
    )
    from annolid.gui.widgets.sam3_manager import Sam3Manager
    from annolid.image_editing.backends.openai_compat_backend import (
        OpenAICompatImageBackend,
    )
    from annolid.postprocessing import social_zone_metrics
    from annolid.realtime.config import Config
    from annolid.realtime.recorder import DetectionSegmentRecorder
    from annolid.realtime.sources import AsyncRemoteVideoPlayer
    from annolid.services import fastpose_studio, training_telemetry
    from annolid.services.frame_results import BaseVideoFrameProcessor
    from annolid.utils import audio_playback
    from annolid.yolo.tensorboard_logging import YOLORunTensorBoardLogger

    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            # 1) widget_bridge: readonly widget setattr + failing action getter
            class _ReadOnlyWidget:
                __slots__ = ()

                def get_bot_action_result(self, _action_name: str) -> dict[str, Any]:
                    raise RuntimeError("widget disposed")

            ro_widget = _ReadOnlyWidget()
            res = widget_bridge.invoke_widget_json_slot(
                widget=ro_widget,
                invoke_slot=lambda *_a: True,
                slot_name="runAction",
                qargs=(),
            )
            assert res == {"ok": True, "transport_error": False}
            assert (
                widget_bridge.get_widget_action_result(
                    widget=ro_widget, action_name="inspect"
                )
                == {}
            )

            # 2) core/media/video.py & data/videos.py: release teardown fallbacks
            vid = object.__new__(core_video.CV2Video)
            vid.cap = SimpleNamespace(
                isOpened=lambda: True,
                release=lambda: (_ for _ in ()).throw(RuntimeError("cap broken")),
            )
            vid._release_locked()

            tiff = object.__new__(data_videos.TiffStackVideo)
            tiff._pil = SimpleNamespace(
                close=lambda: (_ for _ in ()).throw(OSError("pil close failed"))
            )
            tiff._release_locked()

            pdf = object.__new__(data_videos.PdfPageStackVideo)
            pdf._doc = SimpleNamespace(
                close=lambda: (_ for _ in ()).throw(OSError("doc close failed"))
            )
            pdf._release_locked()

            # 3) GUI mixins: model identity, depth SAM proxy, shared polygon scale
            class _FakeIdentityHost(model_identity_mixin.ModelIdentityMixin):
                settings = SimpleNamespace(value=lambda *_a, **_kw: "")

            monkeypatch.setattr(
                model_identity_mixin,
                "find_latest_checkpoint",
                lambda **_kw: (_ for _ in ()).throw(OSError("runs dir unreadable")),
            )
            assert _FakeIdentityHost()._resolve_dino_kpseg_weight("") is None

            class _FakeDepthHost(DepthSamProxyMixin):
                canvas = SimpleNamespace(
                    selectedShapes=[SimpleNamespace(group_id="bad", label="mouse")]
                )
                sam3_manager = SimpleNamespace(
                    sam3_session=SimpleNamespace(id_to_labels={"bad": "mouse"})
                )

            assert _FakeDepthHost()._default_sam3_obj_id_from_selection() == 1

            class _FakePolyHost(SharedPolygonEditMixin):
                def current_scale(self) -> float:
                    raise RuntimeError("scale unavailable")

            assert _FakePolyHost()._shared_current_scale() == 1.0

            # 4) GUI widgets: dino shared controls, boris tile byte size, sam3 obj id
            class _BrokenControl:
                def setEnabled(self, _enabled: bool) -> None:
                    raise RuntimeError("C++ object deleted")

            apply_dino_head_control_state(
                head_type="relational",
                relational_controls=[_BrokenControl()],
                multitask_controls=[_BrokenControl()],
            )
            apply_dino_bce_control_state(
                bce_type="focal",
                focal_controls=[_BrokenControl()],
            )

            class _BrokenQImage:
                def sizeInBytes(self) -> int:
                    raise RuntimeError("sizeInBytes failed")

                def byteCount(self) -> int:
                    raise RuntimeError("byteCount failed")

                def width(self) -> int:
                    return 10

                def height(self) -> int:
                    return 5

            assert SecondaryVideoTile._qimage_byte_size(_BrokenQImage()) == 200  # type: ignore[arg-type]

            next_id = {"value": 3}
            obj_id = Sam3Manager._stable_obj_id_for_shape(
                SimpleNamespace(group_id="not_int", label="rat"),
                reverse_label_map={"rat": "bad_id"},  # type: ignore[dict-item]
                assigned_by_group={},
                next_id_ref=next_id,
            )
            assert obj_id == 3

            # 5) image_editing: OpenAICompatImageBackend.cancel()
            backend = OpenAICompatImageBackend(model="gpt-image-1")
            backend._active_resp = SimpleNamespace(
                close=lambda: (_ for _ in ()).throw(OSError("socket closed"))
            )
            backend.cancel()
            assert backend._cancel_requested is True

            # 6) postprocessing/social_zone_metrics.py: malformed visibility values
            assert social_zone_metrics._is_point_visible(
                {"kp_visibility": "bad", "flags": {"kp_visibility": "also_bad"}}
            )

            # 7) realtime/recorder.py & sources.py: close fallback + CancelledError preserved
            rec = DetectionSegmentRecorder(
                Config(
                    save_detection_segments=True,
                    detection_segment_output_dir=str(tmp_path / "segs"),
                    detection_segment_min_duration_sec=5.0,
                )
            )
            seg_path = tmp_path / "segs" / "short.mp4"
            seg_path.parent.mkdir(parents=True, exist_ok=True)
            seg_path.write_bytes(b"0")
            rec._writer = SimpleNamespace(
                release=lambda: (_ for _ in ()).throw(RuntimeError("writer broke"))
            )
            rec._segment_path = seg_path
            rec._base_segment_path = seg_path
            rec._segment_start_ts = 100.0
            with monkeypatch.context() as mp:
                mp.setattr(
                    Path,
                    "unlink",
                    lambda self, missing_ok=False: (_ for _ in ()).throw(
                        OSError("file locked")
                    ),
                )
                rec._close_writer(101.0)

            src = object.__new__(AsyncRemoteVideoPlayer)
            src.reader = object()

            class _BrokenWriter:
                def close(self) -> None:
                    pass

                async def wait_closed(self) -> None:
                    raise OSError("connection reset")

            src.writer = _BrokenWriter()
            asyncio.run(src._cleanup_connection())
            assert src.writer is None and src.reader is None

            class _CancellingWriter:
                def close(self) -> None:
                    pass

                async def wait_closed(self) -> None:
                    raise asyncio.CancelledError()

            src.writer = _CancellingWriter()
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(src._cleanup_connection())

            # 8) services: frame_results, training_telemetry, fastpose_studio
            class _DummyVideoProc(BaseVideoFrameProcessor):
                def infer_frame(
                    self, frame_rgb: Any, *, frame_idx: int, total_frames: int
                ):
                    raise NotImplementedError

            proc = object.__new__(_DummyVideoProc)
            proc._stop_event = SimpleNamespace(is_set=lambda: False)
            proc._pred_worker = SimpleNamespace(
                is_stopped=lambda: (_ for _ in ()).throw(RuntimeError("worker gone")),
                report_progress=lambda _p: (_ for _ in ()).throw(
                    RuntimeError("signal disconnected")
                ),
            )
            assert proc.should_stop() is False
            proc._report_progress(proc._pred_worker, 50)

            broken_psutil = _fake_module(
                "psutil",
                cpu_percent=lambda interval=None: (_ for _ in ()).throw(
                    OSError("procfs unavailable")
                ),
                virtual_memory=lambda: (_ for _ in ()).throw(OSError("vm failed")),
            )
            monkeypatch.setitem(sys.modules, "psutil", broken_psutil)
            monkeypatch.setattr(
                shutil,
                "disk_usage",
                lambda _p: (_ for _ in ()).throw(OSError("disk stat failed")),
            )
            sample = training_telemetry.collect_telemetry_sample(
                disk_path=tmp_path, probe_gpu=False
            )
            assert sample.cpu_percent is None
            assert sample.disk_free_gb is None

            broken_torch = _fake_module(
                "torch",
                cuda=SimpleNamespace(
                    is_available=lambda: (_ for _ in ()).throw(
                        RuntimeError("cuda driver error")
                    )
                ),
                backends=SimpleNamespace(
                    mps=SimpleNamespace(is_available=lambda: False)
                ),
            )
            orig_find_spec = importlib.util.find_spec
            monkeypatch.setattr(
                importlib.util,
                "find_spec",
                lambda name, package=None: (
                    object()
                    if name == "torch"
                    else (
                        None
                        if name in {"onnx", "onnxruntime"}
                        else orig_find_spec(name, package)
                    )
                ),
            )
            monkeypatch.setitem(sys.modules, "torch", broken_torch)
            hw = fastpose_studio.detect_fastpose_hardware_summary()
            assert hw.recommended_device == "cpu"

            # 9) utils/audio_playback.py & yolo/tensorboard_logging.py
            class _FakePortAudioError(Exception):
                pass

            fake_sd = _fake_module(
                "sounddevice",
                PortAudioError=_FakePortAudioError,
                stop=lambda: (_ for _ in ()).throw(_FakePortAudioError("pa stop")),
            )
            monkeypatch.setattr(audio_playback, "sd", fake_sd)
            monkeypatch.setattr(
                audio_playback,
                "_ACTIVE_STREAM",
                SimpleNamespace(
                    stop=lambda: (_ for _ in ()).throw(_FakePortAudioError("stop")),
                    close=lambda: (_ for _ in ()).throw(_FakePortAudioError("close")),
                ),
            )
            audio_playback.stop_audio_playback()

            tb_logger = YOLORunTensorBoardLogger(run_dir=tmp_path / "yolo_run")
            tb_logger._writer = SimpleNamespace(
                flush=lambda: (_ for _ in ()).throw(OSError("tb flush")),
                close=lambda: (_ for _ in ()).throw(OSError("tb close")),
            )
            tb_logger.close()

        debug_messages = [
            rec.getMessage() for rec in caplog.records if rec.levelno == logging.DEBUG
        ]
        assert any("_bot_action_result" in msg for msg in debug_messages)
        assert any("CV2Video teardown" in msg for msg in debug_messages)
        assert any("PIL TIFF handle" in msg for msg in debug_messages)
        assert any("DINO kpseg checkpoint" in msg for msg in debug_messages)
        assert any("QImage.sizeInBytes" in msg for msg in debug_messages)
        assert any("OpenAI-compatible HTTP response" in msg for msg in debug_messages)
        assert any("kp_visibility" in msg for msg in debug_messages)
        assert any("realtime network writer" in msg for msg in debug_messages)
        assert any("psutil" in msg for msg in debug_messages)
        assert any("PyTorch accelerator availability" in msg for msg in debug_messages)
        assert any("sounddevice playback" in msg for msg in debug_messages)
        assert any("TensorBoard writer" in msg for msg in debug_messages)
    finally:
        annolid_logger.propagate = prev_propagate
