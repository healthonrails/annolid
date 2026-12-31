"""Behavioral regressions verifying narrowed error handlers fall back cleanly and emit debug logs."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import pytest
import asyncio
import subprocess
import sys
import threading
import types
import numpy as np
import importlib.util
import shutil
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def _fake_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def test_gui_and_tracking_fallback_handlers_log_debug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from qtpy import QtCore

    from annolid.colab import backends as colab_backends
    from annolid.colab.models import ColabRuntimeInfo
    from annolid.gui import shared_vertices, theme
    from annolid.gui.mixins.color_timeline_mixin import ColorTimelineMixin
    from annolid.gui.prediction_adapters import PredictionContext
    from annolid.gui.widgets.canvas_overlays import CanvasOverlayMixin
    from annolid.gui.widgets.render_lifecycle import RenderLifecycleController
    from annolid.services import pdf_parsing

    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            # 1) theme.py: apply_system_theme & refresh_app_styles degrade gracefully.
            def _boom(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("qt app unavailable")

            broken_app = SimpleNamespace(
                style=_boom,
                font=_boom,
                setStyleSheet=_boom,
                setStyle=_boom,
                setFont=_boom,
                topLevelWidgets=_boom,
            )
            theme.apply_system_theme(broken_app)  # type: ignore[arg-type]
            theme.refresh_app_styles(broken_app)  # type: ignore[arg-type]

            # 2) render_lifecycle.py: on_show and _do_render degrade gracefully.
            scheduled: list[Any] = []
            render_host = SimpleNamespace(
                _scene_initialized=True,
                _scene_init_scheduled=False,
                _scene_render_pending=False,
                _scene_reset_camera_pending=True,
                _scene_refresh_requested=False,
                _scene_hidden_retry_count=0,
                isVisible=lambda: True,
                _log_cursor_state=lambda _tag: (_ for _ in ()).throw(
                    RuntimeError("cursor log failed")
                ),
                _reset_scene_camera=lambda: (_ for _ in ()).throw(
                    RuntimeError("camera reset failed")
                ),
                _present_scene=lambda: (_ for _ in ()).throw(
                    RuntimeError("render failed")
                ),
                _set_load_busy=lambda _busy: (_ for _ in ()).throw(
                    RuntimeError("busy state failed")
                ),
            )
            controller = RenderLifecycleController(
                render_host,
                single_shot=lambda _ms, fn: scheduled.append(fn),
                max_retries=2,
                retry_base_ms=10,
            )
            controller.on_show()
            scheduled.clear()
            controller.request_render(reset_camera=True)
            assert len(scheduled) == 1
            scheduled[0]()
            assert render_host._scene_reset_camera_pending is False

            # 3) shared_vertices.py: broken shape methods/attributes fall back cleanly.
            class _ReadOnlyShape:
                points: list[Any] = []

                def _ensure_shared_vertex_ids(self) -> None:
                    raise RuntimeError("ensure failed")

                def set_shared_vertex_id(self, _idx: int, _vid: str) -> None:
                    raise RuntimeError("setter failed")

                @property
                def shared_vertex_ids(self) -> list[str]:
                    return []

                @shared_vertex_ids.setter
                def shared_vertex_ids(self, _val: list[str]) -> None:
                    raise AttributeError("readonly shared_vertex_ids")

            ro_shape = _ReadOnlyShape()
            assert shared_vertices._ensure_shared_ids(ro_shape) == []
            shared_vertices._set_shared_ids(ro_shape, ["v1"])
            shared_vertices._set_point(ro_shape, 5, QtCore.QPointF(1.0, 2.0))
            shared_vertices._set_shared_vertex_id(ro_shape, 0, "v2")

            # 4) pdf_parsing.py: page_count, blocks/words fallback, and text sample.
            class _BadDoc:
                page_count = "not-an-int"

                def __len__(self) -> int:
                    return 2

            assert pdf_parsing._fitz_page_count(_BadDoc()) == 2

            class _BrokenPage:
                def get_text(self, mode: str = "text") -> Any:
                    if mode == "text":
                        return ""
                    raise RuntimeError(f"fitz {mode} broken")

            assert (
                pdf_parsing._extract_fitz_page_text(
                    _BrokenPage(), fallback_blocks_words=True
                )
                == ""
            )

            missing_pdf = tmp_path / "sample_paper.pdf"
            sample = pdf_parsing.extract_pdf_text_sample(missing_pdf)
            assert "sample_paper" in sample

            # 5) colab/backends.py: log callback, error summary, kernel interrupt.
            colab_backends._emit_log(
                lambda _msg: (_ for _ in ()).throw(RuntimeError("log sink failed")),
                "hello",
            )
            assert (
                colab_backends.ColabApiBackend._summarize_error_body(
                    "plain error\nline2"
                )
                == "plain error"
            )
            api_backend = colab_backends.ColabApiBackend(
                auth_manager=SimpleNamespace()  # type: ignore[arg-type]
            )
            monkeypatch.setattr(
                api_backend,
                "_proxy_request_json",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("proxy down")),
            )
            api_backend.interrupt_kernel(
                ColabRuntimeInfo(name="rt1", backend="api"), "kernel-1"
            )

            # 6) prediction_adapters.py: readonly window attribute degrades cleanly.
            class _ReadOnlyWindow:
                @property
                def video_results_folder(self) -> Any:
                    return None

                @video_results_folder.setter
                def video_results_folder(self, _value: Any) -> None:
                    raise AttributeError("readonly window")

            ctx = PredictionContext(
                window=_ReadOnlyWindow(),
                model_config=None,
                model_identifier="yolo",
                model_weight="yolo.pt",
                model_family="yolo",
                video_file=str(tmp_path / "clip.mp4"),
            )
            out_dir = ctx.ensure_results_folder()
            assert out_dir.is_dir()

            # 7) color_timeline_mixin.py: broken settings and catalog fallback cleanly.
            class _ColorHost(ColorTimelineMixin):
                def __init__(self) -> None:
                    self._config: dict[str, Any] = {
                        "label_color_overrides": {"mouse": (255, 0, 0)}
                    }
                    self.settings = SimpleNamespace(
                        setValue=lambda *_a, **_kw: (_ for _ in ()).throw(
                            OSError("readonly settings")
                        ),
                        sync=lambda: None,
                    )
                    self.pinned_flags = None  # triggers AttributeError on .keys()

            color_host = _ColorHost()
            color_host._persist_label_color_overrides()
            assert color_host._timeline_behavior_catalog() == []

            # 8) canvas_overlays.py: paint-path narrow guard stays log-spam-free.
            class _OverlayCanvasStub(CanvasOverlayMixin):
                def __init__(self) -> None:
                    self.pixmap = None
                    self.scale = 1.0

                def width(self) -> int:
                    return 640

                def height(self) -> int:
                    return 480

                def _enclosing_scroll_viewport(self) -> Any:
                    return SimpleNamespace(width=lambda: 320, height=lambda: 240)

                def mapFrom(self, _widget: Any, _pt: Any) -> Any:  # noqa: N802
                    raise RuntimeError("deleted viewport")

            overlay_stub = _OverlayCanvasStub()
            records_before_paint = len(caplog.records)
            painter_stub = SimpleNamespace(
                device=lambda: overlay_stub,
                viewport=lambda: QtCore.QRect(0, 0, 640, 480),
            )
            anchor = overlay_stub._behavior_overlay_anchor_rect(painter_stub)
            assert anchor.width() == pytest.approx(640.0)
            assert anchor.height() == pytest.approx(480.0)
            assert len(caplog.records) == records_before_paint
    finally:
        annolid_logger.propagate = prev_propagate

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed clearing application stylesheet for system theme" in messages
    assert "Failed refreshing top-level application styles" in messages
    assert "Failed logging cursor state in lifecycle.on_show" in messages
    assert "Failed resetting 3D scene camera during render" in messages
    assert "Failed presenting 3D scene during render" in messages
    assert "Failed ensuring shared_vertex_ids on shape" in messages
    assert "Failed assigning shared_vertex_ids on shape" in messages
    assert "Failed setting shared vertex point at index 5" in messages
    assert "Invalid fitz page_count value" in messages
    assert "PyMuPDF blocks fallback failed on page" in messages
    assert "PyMuPDF words fallback failed on page" in messages
    assert "Colab log callback failed" in messages
    assert "Colab API error body is not JSON" in messages
    assert "Best-effort Colab kernel interrupt failed for kernel-1" in messages
    assert "Failed setting window.video_results_folder" in messages
    assert "Failed persisting label color overrides" in messages
    assert "Failed reading pinned_flags keys for timeline catalog" in messages


def test_analytics_and_editor_fallback_handlers_log_debug(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from qtpy import QtCore

    from annolid.annotation.pose_interop import deeplabcut
    from annolid.colab import service as colab_service
    from annolid.core.agent.swarm import SwarmAgent, SwarmManager
    from annolid.core.media import audio as media_audio
    from annolid.gui import frame_similarity_service, tensorboard as tb_mod
    from annolid.gui.widgets.video_slider import VideoSlider
    from annolid.sim2real import service as sim2real_service
    from annolid.utils import annotation_compat, cancellation

    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            # 1) utils/cancellation.py: hook handle remove + ONNX RunOptions.terminate
            class _BrokenHandle:
                def remove(self) -> None:
                    raise RuntimeError("hook already removed")

            class _FakeModule:
                def register_forward_pre_hook(self, _fn: Any) -> Any:
                    return _BrokenHandle()

            stop_ev = threading.Event()
            with cancellation.torch_cancellable_forward(_FakeModule(), stop_ev):
                pass

            class _BrokenRunOptions:
                @property
                def terminate(self) -> bool:
                    return False

                @terminate.setter
                def terminate(self, _value: bool) -> None:
                    raise RuntimeError("terminate rejected")

            fake_ort = _fake_module("onnxruntime", RunOptions=_BrokenRunOptions)
            monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

            obs_stop = cancellation.ObservableStopEvent()

            class _FakeSession:
                def run(
                    self,
                    output_names: Any,
                    input_feed: dict[str, Any],
                    run_options: Any = None,
                ) -> list[int]:
                    del output_names, input_feed, run_options
                    obs_stop.set()
                    return [42]

            with pytest.raises(cancellation.InferenceCancelledError):
                cancellation.onnx_cancellable_run(
                    _FakeSession(), ["out"], {"x": 1}, stop_event=obs_stop
                )

            # 2) utils/annotation_compat.py: optional labelme / imgviz fallback
            monkeypatch.setitem(sys.modules, "labelme", None)
            monkeypatch.setitem(sys.modules, "labelme.ai", None)
            models = annotation_compat.get_ai_models()
            assert len(models) >= 1

            monkeypatch.setitem(sys.modules, "imgviz", None)
            lbl_path = tmp_path / "mask.png"
            annotation_compat.lblsave(str(lbl_path), np.zeros((4, 4), dtype=np.uint8))
            assert lbl_path.is_file()

            # 3) core/agent/swarm.py: visualizer + budget observation fallbacks
            def _broken_clear() -> None:
                raise RuntimeError("visualizer clear failed")

            def _selective_update(
                node_id: str,
                status: str,
                current_task: str,
                **kwargs: Any,
            ) -> None:
                del node_id
                if status == "active" and current_task == "Thinking...":
                    return
                raise RuntimeError(f"visualizer update failed ({status}, {kwargs})")

            fake_vis_mod = _fake_module(
                "annolid.gui.widgets.threejs_viewer_server",
                clear_swarm_state=_broken_clear,
                update_swarm_node=_selective_update,
            )
            fake_budget_mod = _fake_module(
                "annolid.core.agent.swarm_budget",
                record_swarm_budget_observation=lambda *_a, **_kw: (
                    _ for _ in ()
                ).throw(OSError("budget file readonly")),
            )
            monkeypatch.setitem(
                sys.modules,
                "annolid.gui.widgets.threejs_viewer_server",
                fake_vis_mod,
            )
            monkeypatch.setitem(
                sys.modules,
                "annolid.core.agent.swarm_budget",
                fake_budget_mod,
            )

            class _StubLoop:
                async def run(self, _prompt: str, **kwargs: Any) -> Any:
                    cb = kwargs.get("on_progress")
                    if callable(cb):
                        cb("<think>checking</think>working")
                    return SimpleNamespace(content="Done. TASK COMPLETE")

            swarm = SwarmManager()
            swarm.register_agent(
                SwarmAgent(
                    name="planner",
                    role="Planner",
                    system_prompt="Plan",
                    loop_factory=lambda: _StubLoop(),
                )
            )
            swarm_out = asyncio.run(swarm.run_swarm("verify fallback", max_turns=2))
            assert "TASK COMPLETE" in swarm_out

            # 4) core/media/audio.py: ffmpeg probe fallback
            monkeypatch.delenv("FFMPEG_BINARY", raising=False)
            monkeypatch.setattr(media_audio.shutil, "which", lambda _name: None)
            monkeypatch.setitem(
                sys.modules,
                "imageio_ffmpeg",
                _fake_module(
                    "imageio_ffmpeg",
                    get_ffmpeg_exe=lambda: (_ for _ in ()).throw(
                        RuntimeError("imageio_ffmpeg missing binary")
                    ),
                ),
            )
            monkeypatch.setitem(
                sys.modules,
                "imageio",
                _fake_module("imageio"),
            )
            monkeypatch.setitem(
                sys.modules,
                "imageio.plugins",
                _fake_module("imageio.plugins"),
            )
            monkeypatch.setitem(
                sys.modules,
                "imageio.plugins.ffmpeg",
                _fake_module(
                    "imageio.plugins.ffmpeg",
                    get_exe=lambda: (_ for _ in ()).throw(
                        RuntimeError("imageio plugin failed")
                    ),
                ),
            )
            assert media_audio._resolve_ffmpeg_binary() is None

            # 5) gui/tensorboard.py: _terminate_process + start_tensorboard URL fallback
            class _StubbornProc:
                def poll(self) -> None:
                    return None

                def terminate(self) -> None:
                    raise OSError("cannot terminate")

                def wait(self, timeout: float = 0.0) -> int:
                    raise subprocess.TimeoutExpired(cmd="tensorboard", timeout=timeout)

                def kill(self) -> None:
                    raise OSError("cannot kill")

            tb_mod._terminate_process(_StubbornProc(), grace_s=0.1)  # type: ignore[arg-type]

            captured_ports: list[int] = []
            monkeypatch.setattr(
                tb_mod,
                "ensure_tensorboard",
                lambda **kw: (captured_ports.append(kw["preferred_port"]) or None, ""),
            )
            tb_mod.start_tensorboard(
                log_dir=tmp_path,
                tensorboard_url=object(),  # type: ignore[arg-type]
            )
            assert captured_ports == [6006]

            # 6) gui/frame_similarity_service.py: worker + service close fallbacks
            worker = SimpleNamespace(
                _index_cache={},
                _backend=SimpleNamespace(
                    close=lambda: (_ for _ in ()).throw(
                        RuntimeError("backend close error")
                    )
                ),
                _backend_key=("k",),
            )
            frame_similarity_service._FrameSimilarityWorker.close_backend(worker)  # type: ignore[arg-type]
            assert worker._backend is None

            svc = SimpleNamespace(
                _stop_event=SimpleNamespace(
                    set=lambda: (_ for _ in ()).throw(RuntimeError("stop failed"))
                ),
                _request_close_backend=SimpleNamespace(emit=lambda: None),
                _thread=SimpleNamespace(
                    quit=lambda: (_ for _ in ()).throw(RuntimeError("thread deleted")),
                    wait=lambda _ms: True,
                ),
            )
            frame_similarity_service.FrameSimilarityService.close(svc)  # type: ignore[arg-type]

            # 7) colab/service.py & sim2real/service.py callbacks + deeplabcut JSON attr
            def _boom(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("callback sink error")

            colab_service._emit_log(_boom, "msg")
            colab_service._emit_progress(_boom, 50, "half")
            sim2real_service._emit_log(_boom, "msg")
            sim2real_service._emit_progress(_boom, 50, "half")
            assert (
                deeplabcut._decode_pytables_attr("{not valid json") == "{not valid json"
            )

            # 8) gui/widgets/video_slider.py: hot mouse event shims stay log-spam-free
            records_before_hot = len(caplog.records)
            legacy_event = SimpleNamespace(
                position=lambda: (_ for _ in ()).throw(AttributeError("qt5 only")),
                pos=lambda: QtCore.QPoint(12, 34),
                globalPosition=lambda: (_ for _ in ()).throw(
                    AttributeError("qt5 only")
                ),
                globalPos=lambda: QtCore.QPoint(56, 78),
            )
            assert VideoSlider._event_pos(legacy_event) == QtCore.QPoint(12, 34)
            assert VideoSlider._event_global_pos(legacy_event) == QtCore.QPoint(56, 78)
            assert len(caplog.records) == records_before_hot
    finally:
        annolid_logger.propagate = prev_propagate

    messages = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "Failed removing PyTorch cancellation hook handle" in messages
    assert "Failed setting ONNX RunOptions.terminate" in messages
    assert "Optional labelme.ai.MODELS unavailable; using in-tree fallback" in messages
    assert "Optional imgviz label palette unavailable" in messages
    assert "Failed clearing swarm visualizer state" in messages
    assert "Failed initializing swarm visualizer node for planner" in messages
    assert "Failed updating swarm visualizer progress for planner" in messages
    assert "Failed updating swarm visualizer turn result for planner" in messages
    assert "Failed recording swarm budget observation" in messages
    assert "imageio_ffmpeg binary lookup failed" in messages
    assert "imageio ffmpeg plugin binary lookup failed" in messages
    assert "Failed terminating TensorBoard process" in messages
    assert "Timed out or failed waiting for TensorBoard process termination" in messages
    assert "Failed killing TensorBoard process" in messages
    assert "Failed parsing TensorBoard URL port" in messages
    assert "Failed closing frame similarity embedding backend" in messages
    assert "Failed signaling frame similarity worker shutdown" in messages
    assert "Failed stopping frame similarity worker thread" in messages
    assert "Colab service log callback failed" in messages
    assert "Colab service progress callback failed" in messages
    assert "Sim2Real log callback failed" in messages
    assert "Sim2Real progress callback failed" in messages
    assert "PyTables string attribute is not valid JSON" in messages


def test_media_and_service_fallback_handlers_log_debug(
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


def test_project_wizard_pose_toggle_and_colab_debug_logging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))

    from qtpy import QtCore, QtWidgets

    from annolid.colab import monitor as colab_monitor
    from annolid.gui.widgets.project_wizard import PoseSchemaPage

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])

    page = PoseSchemaPage()
    try:
        page.enable_pose_check.setChecked(True)
        assert page.pose_container.isVisibleTo(page) is True
        page.enable_pose_check.setChecked(False)
        assert page.pose_container.isVisibleTo(page) is False

        # Direct slot calls with bool, int, Qt.CheckState, and None all work cleanly.
        page._toggle_pose_ui(True)
        assert page.pose_container.isVisibleTo(page) is True
        page._toggle_pose_ui(0)
        assert page.pose_container.isVisibleTo(page) is False
        page._toggle_pose_ui(QtCore.Qt.Checked)
        assert page.pose_container.isVisibleTo(page) is True
        page.enable_pose_check.setChecked(False)
        page._toggle_pose_ui(None)
        assert page.pose_container.isVisibleTo(page) is False
    finally:
        page.close()
        page.deleteLater()
        app.processEvents()

    # Verify narrowed Wave 9 handlers fall back cleanly and emit DEBUG logs.
    annolid_logger = logging.getLogger("annolid")
    prev_propagate = annolid_logger.propagate
    annolid_logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG, logger="annolid"):
            mon = colab_monitor.ColabLogMonitorParser()
            mon._feed_single_line("ANNOLID_COLAB_RESULT_JSON={broken")
    finally:
        annolid_logger.propagate = prev_propagate

    assert any(
        "Failed parsing ANNOLID_COLAB_RESULT_JSON payload" in rec.getMessage()
        for rec in caplog.records
    )
