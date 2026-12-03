"""Wave 6D regression tests: 25-hotspot silent-catch triage & lean GUI import guard."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

WAVE6D_TARGET_FILES: tuple[Path, ...] = (
    REPO_ROOT / "annolid" / "gui" / "widgets" / "threejs_manager.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "vector_overlay_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "behavior_describe_widget.py",
    REPO_ROOT / "annolid" / "vision" / "florence_2.py",
    REPO_ROOT / "annolid" / "colab" / "backends.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "image_editing_widget.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "workflow_actions_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "florence2_widget.py",
    REPO_ROOT / "annolid" / "gui" / "yolo_training_manager.py",
    REPO_ROOT / "annolid" / "gui" / "theme.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "color_timeline_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "render_lifecycle.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "canvas_overlays.py",
    REPO_ROOT / "annolid" / "gui" / "prediction_adapters.py",
    REPO_ROOT / "annolid" / "gui" / "shared_vertices.py",
    REPO_ROOT / "annolid" / "segmentation" / "maskrcnn" / "detectron2_train.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "web_viewer.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_behavior_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "timeline_panel.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "train_model_dialog.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "video_recording.py",
    REPO_ROOT / "annolid" / "gui" / "widgets" / "ai_chat_actions_mixin.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "viewer_tools_mixin.py",
    REPO_ROOT / "annolid" / "services" / "pdf_parsing.py",
    REPO_ROOT / "annolid" / "gui" / "mixins" / "prediction_progress_mixin.py",
)

WAVE6D_GUI_FILES: tuple[Path, ...] = tuple(
    path
    for path in WAVE6D_TARGET_FILES
    if path.relative_to(REPO_ROOT).parts[:2] == ("annolid", "gui")
)


# ---------------------------------------------------------------------------
# 1. Static AST invariants across all 25 triaged hotspots
# ---------------------------------------------------------------------------


def test_zero_broad_silent_except_pass_across_all_25_wave6d_files() -> None:
    assert len(WAVE6D_TARGET_FILES) == 25
    offenders: list[str] = []
    for path in WAVE6D_TARGET_FILES:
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


def test_zero_forbidden_eager_top_level_imports_across_wave6d_gui_files() -> None:
    assert len(WAVE6D_GUI_FILES) == 21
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
    for path in WAVE6D_GUI_FILES:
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


def test_triaged_wave6d_handlers_fallback_and_log_debug(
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
