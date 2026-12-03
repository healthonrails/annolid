"""Wave 7D regression tests: 31-file silent-catch triage & lean GUI import guard."""

from __future__ import annotations

import ast
import asyncio
import logging
import subprocess
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE7D_TARGET_FILES: tuple[Path, ...] = (
    REPO_ROOT / "annolid" / "core" / "agent" / "channels" / "whatsapp_python_bridge.py",
    REPO_ROOT / "annolid" / "colab" / "auth.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "threejs_viewer.py",
    REPO_ROOT / "annolid" / "core" / "agent" / "swarm.py",
    REPO_ROOT / "annolid" / "annotation" / "pose_interop" / "deeplabcut.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "behavior_interaction_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "tensorboard.py",
    REPO_ROOT / "annolid" / "colab" / "service.py",
    REPO_ROOT / "annolid" / "segmentation" / "maskrcnn" / "keypoint_rcnn_train.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "layer_dock_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "core_interaction_mixin.py",
    REPO_ROOT / "annolid" / "utils" / "cancellation.py",
    REPO_ROOT / "annolid" / "image_editing" / "backends" / "diffusers_backend.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "web_manager.py",
    REPO_ROOT / "annolid" / "annotation" / "pose_interop" / "sleap.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "realtime_manager.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "video_slider.py",
    REPO_ROOT / "annolid" / "sim2real" / "service.py",
    REPO_ROOT / "annolid" / "core" / "agent" / "tools" / "mcp_browser.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "dataset_wizard.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "preferences_dialog.py",
    REPO_ROOT / "annolid" / "core" / "media" / "audio.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "rich_text_renderer.py",
    REPO_ROOT / "annolid" / "core" / "media" / "seek_proxy.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "embedding_search_widget.py",
    REPO_ROOT / "annolid" / "gui" / "services" / "video_service.py",
    REPO_ROOT / "annolid" / "utils" / "annotation_compat.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "agent_analysis_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "label_image_overlay_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "frame_similarity_service.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "lifecycle_mixin.py",
)

WAVE7D_GUI_FILES: tuple[Path, ...] = tuple(
    path
    for path in WAVE7D_TARGET_FILES
    if path.relative_to(REPO_ROOT).parts[:2] == ("annolid", "gui")
)


# ---------------------------------------------------------------------------
# 1. Static AST invariants across all 31 triaged files
# ---------------------------------------------------------------------------


def test_zero_broad_silent_except_pass_across_all_31_wave7d_files() -> None:
    assert len(WAVE7D_TARGET_FILES) == 31
    offenders: list[str] = []
    for path in WAVE7D_TARGET_FILES:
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


def test_zero_forbidden_eager_top_level_imports_across_wave7d_gui_files() -> None:
    assert len(WAVE7D_GUI_FILES) == 17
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
    for path in WAVE7D_GUI_FILES:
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


def test_triaged_wave7d_handlers_fallback_and_log_debug(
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
