"""Focused unit & GUI regression tests for caption services, renderer, widget, and mixins."""

from __future__ import annotations

import base64
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def _ensure_qapp():
    from qtpy import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _isolate_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / ".config"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(
        "annolid.gui.widgets.provider_registry.ProviderRegistry._fetch_ollama_models",
        lambda self: ["qwen3-vl"],
    )


def _write_tiny_png(path: Path) -> Path:
    # 1x1 transparent PNG
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )
    path.write_bytes(png_bytes)
    return path


# ---------------------------------------------------------------------------
# 1. Caption Service Layer (framework-agnostic, multi-provider)
# ---------------------------------------------------------------------------


def test_caption_stats_and_sanitization() -> None:
    from annolid.services.caption_service import (
        compute_caption_stats,
        has_rich_markup,
        sanitize_caption_text,
    )

    raw = "Mouse grooming\r\nEquation: $E=mc^2$\ufffc"
    cleaned = sanitize_caption_text(raw)
    assert "\r" not in cleaned
    assert "\ufffc" not in cleaned
    assert cleaned == "Mouse grooming\nEquation: $E=mc^2$"

    stats = compute_caption_stats(cleaned)
    assert stats.words == 4
    assert stats.lines == 2
    assert stats.has_rich_markup is True
    assert has_rich_markup("Plain frame caption with no markup.") is False


def test_describe_image_ollama_uses_scoped_client_without_mutating_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.services.caption_service import describe_image_with_provider

    img = _write_tiny_png(tmp_path / "frame.png")
    monkeypatch.setenv("OLLAMA_HOST", "http://original-host:11434")

    recorded: dict[str, object] = {}

    class _FakeClient:
        def __init__(self, host: str) -> None:
            recorded["host"] = host

        def chat(self, **kwargs):
            recorded["kwargs"] = kwargs
            return iter(
                [
                    {"message": {"content": "A mouse "}},
                    {"message": {"content": "exploring an arena."}},
                ]
            )

    fake_ollama = SimpleNamespace(Client=_FakeClient)
    chunks: list[str] = []

    result = describe_image_with_provider(
        image_path=str(img),
        provider="ollama",
        model="qwen3-vl",
        settings={"ollama": {"host": "http://custom-host:11434"}},
        on_chunk=chunks.append,
        ollama_module=fake_ollama,
    )

    assert result == "A mouse exploring an arena."
    assert chunks == ["A mouse ", "exploring an arena."]
    assert recorded["host"] == "http://custom-host:11434"
    # Global environment variable must remain untouched!
    assert os.environ["OLLAMA_HOST"] == "http://original-host:11434"


def test_describe_image_supports_openai_compat_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.services.caption_service import describe_image_with_provider

    img = _write_tiny_png(tmp_path / "frame.png")
    captured: dict[str, object] = {}

    class _FakeCompletions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            if kwargs.get("stream"):
                return iter(
                    [
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(content="OpenAI sees ")
                                )
                            ]
                        ),
                        SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    delta=SimpleNamespace(content="a mouse.")
                                )
                            ]
                        ),
                    ]
                )
            raise AssertionError("Expected streaming path")

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            captured["client_kwargs"] = kwargs
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    fake_mod = ModuleType("openai")
    fake_mod.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_mod)

    chunks: list[str] = []
    result = describe_image_with_provider(
        image_path=str(img),
        provider="openai",
        model="gpt-4o-mini",
        settings={
            "openai": {"api_key": "sk-test-123", "base_url": "https://api.example/v1"}
        },
        on_chunk=chunks.append,
    )

    assert result == "OpenAI sees a mouse."
    assert chunks == ["OpenAI sees ", "a mouse."]
    assert captured["client_kwargs"]["base_url"] == "https://api.example/v1"
    user_content = captured["kwargs"]["messages"][0]["content"]
    assert isinstance(user_content, list)
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_improve_caption_text_only_and_cancellation() -> None:
    from annolid.services.caption_service import (
        CaptionCancelledError,
        improve_caption_with_provider,
    )

    class _FakeClient:
        def __init__(self, host: str) -> None:
            self.host = host

        def chat(self, **kwargs):
            assert "images" not in kwargs["messages"][0]
            return {"message": {"content": "Refined clear caption."}}

    improved = improve_caption_with_provider(
        current_caption="rough caption text",
        image_path=None,
        provider="ollama",
        model="llama3.2",
        ollama_module=SimpleNamespace(Client=_FakeClient),
    )
    assert improved == "Refined clear caption."

    cancel = threading.Event()
    cancel.set()
    with pytest.raises(CaptionCancelledError):
        improve_caption_with_provider(
            current_caption="rough caption text",
            image_path=None,
            provider="ollama",
            model="llama3.2",
            cancel_event=cancel,
            ollama_module=SimpleNamespace(Client=_FakeClient),
        )


def test_describe_behavior_frames_multi_image_anthropic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.services.caption_service import describe_behavior_frames_with_provider

    img1 = _write_tiny_png(tmp_path / "f1.png")
    img2 = _write_tiny_png(tmp_path / "f2.png")
    captured: dict[str, object] = {}

    class _FakeStreamCtx:
        text_stream = ["Mouse ", "grooming."]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeMessages:
        def stream(self, **kwargs):
            captured["kwargs"] = kwargs
            return _FakeStreamCtx()

    class _FakeAnthropic:
        def __init__(self, **kwargs) -> None:
            captured["client_kwargs"] = kwargs
            self.messages = _FakeMessages()

    fake_mod = ModuleType("anthropic")
    fake_mod.Anthropic = _FakeAnthropic  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "anthropic", fake_mod)

    text = describe_behavior_frames_with_provider(
        image_items=[str(img1), str(img2)],
        prompt="Describe behavior.",
        provider="anthropic",
        model="claude-sonnet-4-5",
        settings={"anthropic": {"api_key": "sk-ant-test"}},
    )
    assert text == "Mouse grooming."
    content = captured["kwargs"]["messages"][0]["content"]
    image_blocks = [b for b in content if b["type"] == "image"]
    assert len(image_blocks) == 2


def test_generate_image_gemini_deduplicates_text_and_cleans_stale_temp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.services.caption_service import generate_image_with_gemini

    png_bytes = _write_tiny_png(tmp_path / "seed.png").read_bytes()

    class _FakeChunk:
        def __init__(self, text: str, data: bytes) -> None:
            self.text = text
            part = SimpleNamespace(
                text=text,
                inline_data=SimpleNamespace(data=data, mime_type="image/png"),
            )
            self.candidates = [SimpleNamespace(content=SimpleNamespace(parts=[part]))]

    class _FakeClient:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.models = SimpleNamespace(
                generate_content_stream=lambda **kwargs: [
                    _FakeChunk("First step", png_bytes),
                    _FakeChunk("Final image", png_bytes),
                ]
            )

    google_pkg = ModuleType("google")
    genai_mod = ModuleType("google.genai")
    types_mod = ModuleType("google.genai.types")
    genai_mod.Client = _FakeClient  # type: ignore[attr-defined]
    genai_mod.types = types_mod  # type: ignore[attr-defined]
    google_pkg.genai = genai_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", google_pkg)
    monkeypatch.setitem(sys.modules, "google.genai", genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", types_mod)
    monkeypatch.setattr(
        "annolid.services.caption_service.resolve_llm_config",
        lambda **kwargs: SimpleNamespace(api_key="gem-test", params={}),
    )
    monkeypatch.setattr(
        "annolid.services.caption_service.ensure_provider_env",
        lambda cfg: None,
    )

    image_path, summary = generate_image_with_gemini(
        prompt="a mouse",
        model="gemini-2.5-flash-image",
        settings={"gemini": {"api_key": "gem-test"}},
    )
    try:
        assert os.path.exists(image_path)
        # Must not duplicate chunk.text + part.text
        assert summary == "First step\nFinal image"
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


def test_generate_image_openai_handles_sdk_v1_image_object(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.services.caption_service import generate_image_with_openai

    png_b64 = base64.b64encode(
        _write_tiny_png(tmp_path / "seed.png").read_bytes()
    ).decode("ascii")

    class _FakeImageObj:
        def __init__(self) -> None:
            self.b64_json = png_b64
            self.revised_prompt = "A detailed mouse"

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.images = SimpleNamespace(
                generate=lambda **kw: SimpleNamespace(data=[_FakeImageObj()])
            )

    fake_mod = ModuleType("openai")
    fake_mod.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_mod)

    image_path, summary = generate_image_with_openai(
        prompt="a mouse",
        model="gpt-image-1",
        settings={"openai": {"api_key": "sk-test"}},
    )
    try:
        assert os.path.exists(image_path)
        assert summary == "A detailed mouse"
    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


# ---------------------------------------------------------------------------
# 2. RichTextRenderer Caching, Code Protection, and Dark Mode
# ---------------------------------------------------------------------------


def test_rich_text_renderer_protects_code_and_currency_from_latex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.gui.widgets.rich_text_renderer import RichTextRenderer

    renderer = RichTextRenderer()
    rendered_exprs: list[tuple[str, str]] = []

    def _fake_latex(
        latex_string: str,
        *,
        fontsize: int,
        dpi: int,
        inline: bool,
        text_color: str = "#1f2328",
    ):
        rendered_exprs.append((latex_string, text_color))
        return "ZmFrZQ=="

    monkeypatch.setattr(renderer, "_latex_to_image_base64", _fake_latex)

    sample = (
        "Inline code `$HOME and $PATH` stays code.\n\n"
        "Price is $5 and $10 today.\n\n"
        "Formula: $E=mc^2$\n\n"
        "```bash\necho $FOO $BAR\n```"
    )
    html_light = renderer.render(sample, dark_mode=False)
    html_light_cached = renderer.render(sample, dark_mode=False)
    assert html_light == html_light_cached
    # Only $E=mc^2$ should be extracted as math, and only once due to render cache!
    assert rendered_exprs == [("E=mc^2", "#1f2328")]
    assert "$5 and $10" in html_light
    assert "$HOME" in html_light

    # Dark mode uses light text color for LaTeX rendering
    renderer.render("Formula: $E=mc^2$", dark_mode=True)
    assert rendered_exprs[-1] == ("E=mc^2", "#e7e8ea")


# ---------------------------------------------------------------------------
# 3. CaptionWidget State Integrity, Isolation, Error Safety, Voice & Lifecycle
# ---------------------------------------------------------------------------


def test_caption_widget_set_caption_clear_syncs_canvas_without_dirty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    widget = CaptionWidget()
    try:
        emitted_captions: list[str] = []
        dirty_events: list[str] = []
        widget.captionChanged.connect(emitted_captions.append)
        widget.charInserted.connect(lambda c: dirty_events.append(f"+{c}"))
        widget.charDeleted.connect(lambda c: dirty_events.append(f"-{c}"))

        widget.set_caption("Frame 1 mouse sniffing")
        assert widget.get_caption() == "Frame 1 mouse sniffing"
        assert emitted_captions == ["Frame 1 mouse sniffing"]
        assert dirty_events == []

        # Clearing programmatically on frame switch MUST emit "" to sync canvas!
        widget.set_caption("")
        assert widget.get_caption() == ""
        assert emitted_captions == ["Frame 1 mouse sniffing", ""]
        assert dirty_events == []

        # Repeated identical set_caption("") is a fast no-op
        widget.set_caption("")
        assert emitted_captions == ["Frame 1 mouse sniffing", ""]
    finally:
        widget.close()


def test_caption_widget_user_edits_same_length_and_clear_mark_dirty_and_undo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    widget = CaptionWidget()
    try:
        dirty_count = [0]
        emitted_captions: list[str] = []
        widget.charInserted.connect(
            lambda _c: dirty_count.__setitem__(0, dirty_count[0] + 1)
        )
        widget.charDeleted.connect(
            lambda _c: dirty_count.__setitem__(0, dirty_count[0] + 1)
        )
        widget.captionChanged.connect(emitted_captions.append)

        widget.set_caption("cat")
        assert dirty_count[0] == 0

        # Same-length replacement ("cat" -> "dog") MUST still mark dirty!
        widget.text_edit.setPlainText("dog")
        assert dirty_count[0] == 1
        assert emitted_captions[-1] == "dog"

        # clear_caption() MUST mark dirty AND support Ctrl+Z undo!
        widget.clear_caption()
        assert widget.get_caption() == ""
        assert dirty_count[0] == 2
        assert emitted_captions[-1] == ""

        widget.text_edit.undo()
        assert widget.get_caption() == "dog"
    finally:
        widget.close()


def test_caption_widget_chat_isolated_from_caption_and_use_reply_as_caption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    widget = CaptionWidget()
    try:
        emitted_captions: list[str] = []
        dirty_events: list[str] = []
        widget.captionChanged.connect(emitted_captions.append)
        widget.charInserted.connect(dirty_events.append)
        widget.charDeleted.connect(dirty_events.append)

        widget.set_caption("Original frame caption")
        emitted_captions.clear()

        # Chatting must NOT overwrite caption, emit captionChanged, or mark dirty!
        widget.append_to_chat_history("What is the mouse doing?", is_user=True)
        widget.current_ai_span_id = "span-1"
        widget.append_to_chat_history(
            "", is_user=False, message_id="span-1", header_label="AI"
        )
        widget.stream_chat_chunk("The mouse is ")
        widget.stream_chat_chunk("rearing near the wall.")
        widget.update_chat_response("", False)

        assert widget._view_mode == "chat"
        assert widget.get_caption() == "Original frame caption"
        assert emitted_captions == []
        assert dirty_events == []
        assert widget.use_reply_as_caption_button.isEnabled() is True

        # Explicit "Use Reply as Caption" copies reply, marks dirty, and supports Undo!
        widget._use_last_reply_as_caption()
        assert widget._view_mode == "caption"
        assert widget.get_caption() == "The mouse is rearing near the wall."
        assert emitted_captions[-1] == "The mouse is rearing near the wall."
        assert len(dirty_events) == 1

        widget.text_edit.undo()
        assert widget.get_caption() == "Original frame caption"
    finally:
        widget.close()


def test_caption_widget_errors_do_not_overwrite_existing_caption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    widget = CaptionWidget()
    try:
        widget.set_caption("Carefully written caption")
        widget._caption_before_describe = "Carefully written caption"

        widget.update_description_status("Ollama server unreachable", True)
        assert widget.get_caption() == "Carefully written caption"
        assert "Ollama server unreachable" in widget.status_label.text()
        assert widget.status_banner.property("level") == "error"

        widget.update_improve_status("Quota exceeded", True)
        assert widget.get_caption() == "Carefully written caption"
        assert "Quota exceeded" in widget.status_label.text()

        # Successful improve replaces cleanly AND supports Ctrl+Z undo!
        widget.update_improve_status("Polished caption text", False)
        assert widget.get_caption() == "Polished caption text"
        widget.text_edit.undo()
        assert widget.get_caption() == "Carefully written caption"
    finally:
        widget.close()


def test_caption_widget_voice_missing_deps_does_not_crash_and_resets_ui(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    monkeypatch.setitem(sys.modules, "speech_recognition", None)
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setitem(sys.modules, "soundfile", None)

    widget = CaptionWidget()
    try:
        widget.is_recording = True
        widget.record_label.setText("Stop")
        widget.record_voice()
        app.processEvents()

        assert widget.is_recording is False
        assert widget.record_label.text() == "Record"
        assert "Voice recording requires" in widget.status_label.text()
    finally:
        widget.close()


def test_caption_widget_close_cleans_snapshots_and_cancels_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget, DescribeImageTask

    widget = CaptionWidget()
    snap = _write_tiny_png(tmp_path / "snap.png")
    widget._canvas_snapshot_paths.append(str(snap))

    task = DescribeImageTask(image_path=str(snap), widget=widget)
    widget._active_describe_task = task

    widget.close()

    assert not snap.exists()
    assert task.is_cancelled() is True


def test_caption_widget_preview_mode_and_vector_icons(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget
    from annolid.gui.widgets.caption_theme import build_caption_icon

    for icon_name in (
        "microphone",
        "draw-arrow-forward",
        "view-preview",
        "media-playback-start",
        "media-playback-stop",
        "edit-clear",
        "dialog-information",
        "edit-copy",
    ):
        icon = build_caption_icon(icon_name)
        assert not icon.isNull()
        assert not icon.pixmap(16, 16).isNull()

    widget = CaptionWidget()
    try:
        widget.set_caption("**Mouse** exploring")
        widget.set_view_mode("preview")
        assert widget._view_mode == "preview"
        assert (
            "<strong>Mouse</strong>" in widget.preview_browser.toHtml()
            or "Mouse" in widget.preview_browser.toPlainText()
        )
        # Switching to preview never corrupts raw Markdown source!
        assert widget.get_caption() == "**Mouse** exploring"
    finally:
        widget.close()


# ---------------------------------------------------------------------------
# 4. GUI Mixins & BehaviorDescribeWidget Integration
# ---------------------------------------------------------------------------


def test_open_caption_hydrates_video_context_once_and_syncs_existing_caption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from qtpy import QtWidgets
    from annolid.gui.mixins.media_workflow_mixin import MediaWorkflowMixin

    class _FakeCanvas:
        def __init__(self) -> None:
            self.caption = "Existing frame caption"

        def setCaption(self, text) -> None:
            self.caption = str(text or "")

        def getCaption(self) -> str:
            return self.caption

    class _HostWindow(MediaWorkflowMixin, QtWidgets.QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.canvas = _FakeCanvas()
            self.caption_dock = None
            self.caption_widget = None
            self.video_file = str(tmp_path / "demo.mp4")
            self.fps = 30.0
            self.num_frames = 90
            self.video_loader = object()
            self.filename = str(tmp_path / "demo_000000000.png")
            self.frame_number = 0
            self._current_video_defined_segments = []
            self.labelFile = SimpleNamespace(
                get_caption=lambda: "Existing frame caption"
            )

        def _apply_fixed_dock_sizes(self) -> None:
            pass

        def setDirty(self) -> None:
            pass

        def display_generated_image(self, _path: str) -> None:
            pass

    host = _HostWindow()
    try:
        host.openCaption()
        assert host.caption_widget is not None
        assert host.caption_widget.get_caption() == "Existing frame caption"

        # Subsequent _load_data_in_caption_widget works without AttributeError
        video_ctx_calls = []
        orig_set_ctx = host.caption_widget.set_video_context

        def _spy_ctx(*args):
            video_ctx_calls.append(args)
            return orig_set_ctx(*args)

        host.caption_widget.set_video_context = _spy_ctx  # type: ignore[assignment]
        host.openCaption()
        # openCaption must call set_video_context at most once, not twice!
        assert len(video_ctx_calls) == 1

        host._load_data_in_caption_widget(host.video_file)
    finally:
        if host.caption_widget is not None:
            host.caption_widget.close()
        host.close()


def test_behavior_describe_widget_noop_context_and_multi_provider_task(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.behavior_describe_widget import (
        BehaviorDescribeWidget,
        BehaviorNarrativeTask,
    )
    from annolid.gui.widgets.caption import CaptionWidget

    caption = CaptionWidget()
    try:
        widget: BehaviorDescribeWidget = caption.behavior_widget
        assert widget is not None

        video_path = tmp_path / "trial.mp4"
        video_path.write_bytes(b"")
        sidecar_loads = [0]
        orig_load = widget._load_timeline_from_sidecar

        def _spy_load():
            sidecar_loads[0] += 1
            return orig_load()

        monkeypatch.setattr(widget, "_load_timeline_from_sidecar", _spy_load)

        widget.set_video_context(str(video_path), 30.0, 90)
        widget._timeline_loaded_video_path = str(video_path)
        widget.set_video_context(str(video_path), 30.0, 90)
        # Redundant identical set_video_context must be skipped!
        assert sidecar_loads[0] == 1

        # Multi-provider BehaviorNarrativeTask works with non-Ollama provider
        img = _write_tiny_png(tmp_path / "seg.png")
        monkeypatch.setattr(
            "annolid.gui.widgets.behavior_describe_widget.describe_behavior_frames_with_provider",
            lambda **kwargs: f"{kwargs['provider']}: mouse rearing",
        )
        task = BehaviorNarrativeTask(
            image_paths=[str(img)],
            widget=widget,
            prompt="Describe behavior",
            model="gpt-4o-mini",
            provider="openai",
            settings={"openai": {"api_key": "sk-test"}},
        )
        task.run()
        app.processEvents()
        assert caption.get_caption() == "openai: mouse rearing"
    finally:
        caption.close()


def test_caption_widget_chunked_tts_stops_on_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    played_chunks: list[str] = []
    cancel = threading.Event()

    fake_tts_mod = ModuleType("annolid.agents.tts_router")

    def _fake_synth(chunk: str, _settings):
        played_chunks.append(chunk)
        cancel.set()
        return ([0.0, 0.1], 16000)

    fake_tts_mod.synthesize_tts = _fake_synth  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "annolid.agents.tts_router", fake_tts_mod)
    monkeypatch.setattr(
        "annolid.gui.widgets.caption.chunk_text_for_speech",
        lambda _text: ["First sentence.", "Second sentence."],
    )
    monkeypatch.setattr(
        "annolid.gui.widgets.caption.play_audio_buffer",
        lambda *_args, **_kwargs: True,
    )

    widget = CaptionWidget()
    try:
        finished = [False]
        widget.readCaptionFinished.connect(lambda: finished.__setitem__(0, True))
        widget.read_caption(
            "First sentence. Second sentence.",
            tts_settings={},
            cancel_event=cancel,
        )
        assert played_chunks == ["First sentence."]
        assert finished[0] is True
    finally:
        widget.close()


def test_tooling_pdf_selection_and_lifecycle_caption_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.mixins.tooling_dialogs_mixin import ToolingDialogsMixin
    from annolid.gui.widgets.caption import CaptionWidget

    widget = CaptionWidget()
    try:
        canvas_captions: list[str] = []
        dirty_calls = [0]
        widget.captionChanged.connect(canvas_captions.append)
        widget.charInserted.connect(
            lambda _c: dirty_calls.__setitem__(0, dirty_calls[0] + 1)
        )

        class _Host(ToolingDialogsMixin):
            def __init__(self) -> None:
                self.caption_widget = widget

            def openCaption(self) -> None:
                pass

        host = _Host()
        host._apply_pdf_selection_to_caption("  Excerpt from methods section  ")
        assert widget.get_caption() == "Excerpt from methods section"
        assert canvas_captions[-1] == "Excerpt from methods section"
        assert dirty_calls[0] == 1
    finally:
        widget.close()


def test_lean_install_caption_modules_import_without_optional_extras() -> None:
    import subprocess
    import textwrap

    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch", "torchvision", "matplotlib", "scipy", "sklearn",
            "openai", "anthropic", "google", "ollama", "pandas",
            "sounddevice", "soundfile", "speech_recognition", "bleach",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(fullname, name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod in (
            "annolid.services.caption_service",
            "annolid.gui.widgets.rich_text_renderer",
            "annolid.gui.widgets.caption_theme",
            "annolid.gui.widgets.caption_tasks",
            "annolid.gui.widgets.caption",
        ):
            importlib.import_module(mod)
        print("CAPTION_LEAN_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "CAPTION_LEAN_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 5. Residual-Risk Hardening Tests (URLs, Timeouts, Races, Audio Stop, Modes)
# ---------------------------------------------------------------------------


def test_caption_service_rejects_non_http_urls_and_passes_timeouts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.services.caption_service import (
        describe_image_with_provider,
        improve_caption_with_provider,
    )

    img = _write_tiny_png(tmp_path / "img.png")

    # Reject non-http(s) URL schemes for Ollama host
    with pytest.raises(ValueError, match="http:// and https://"):
        describe_image_with_provider(
            image_path=str(img),
            provider="ollama",
            model="qwen3-vl",
            settings={"ollama": {"host": "file:///etc/passwd"}},
            ollama_module=SimpleNamespace(Client=lambda **kw: None),
        )

    # Reject non-positive timeout
    with pytest.raises(ValueError, match="timeout_s must be positive"):
        improve_caption_with_provider(
            current_caption="test",
            provider="ollama",
            model="qwen3-vl",
            timeout_s=0,
            ollama_module=SimpleNamespace(Client=lambda **kw: None),
        )

    # Verify timeout forwarding to Ollama Client
    seen_ollama: dict[str, object] = {}

    class _TimeoutOllamaClient:
        def __init__(self, host: str, timeout: float = 0.0) -> None:
            seen_ollama["host"] = host
            seen_ollama["timeout"] = timeout

        def chat(self, **kwargs):
            return {"message": {"content": "ok"}}

    assert (
        improve_caption_with_provider(
            current_caption="rough caption",
            instruction="concise",
            provider="ollama",
            model="qwen3-vl",
            timeout_s=42.5,
            ollama_module=SimpleNamespace(Client=_TimeoutOllamaClient),
        )
        == "ok"
    )
    assert seen_ollama["timeout"] == pytest.approx(42.5)

    # Reject non-http(s) base_url for OpenAI-compat and verify timeout forwarding
    seen_openai: dict[str, object] = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            seen_openai.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[
                            SimpleNamespace(message=SimpleNamespace(content="Refined"))
                        ]
                    )
                )
            )

    fake_openai = ModuleType("openai")
    fake_openai.OpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    with pytest.raises(ValueError, match="http:// and https://"):
        improve_caption_with_provider(
            current_caption="hello",
            provider="openai",
            model="gpt-4o-mini",
            settings={"openai": {"api_key": "sk-test", "base_url": "ftp://evil.local"}},
        )

    assert (
        improve_caption_with_provider(
            current_caption="hello",
            provider="openai",
            model="gpt-4o-mini",
            timeout_s=33.0,
            settings={
                "openai": {"api_key": "sk-test", "base_url": "https://api.example/v1"}
            },
        )
        == "Refined"
    )
    assert seen_openai["timeout"] == pytest.approx(33.0)


def test_caption_widget_discards_stale_describe_and_improve_on_image_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import (
        CaptionWidget,
        DescribeImageTask,
        ImproveCaptionTask,
    )

    f1 = _write_tiny_png(tmp_path / "frame_01.png")
    f2 = _write_tiny_png(tmp_path / "frame_02.png")

    widget = CaptionWidget()
    try:
        widget.set_image_path(str(f1))
        widget.set_caption("Frame 1 caption")

        # Simulate active describe + improve tasks bound to frame_01
        widget._describe_run_id = 7
        widget._active_describe_run_id = 7
        widget._describe_target_image = str(f1)
        desc_task = DescribeImageTask(str(f1), widget, run_id=7)
        widget._active_describe_task = desc_task

        widget._improve_run_id = 9
        widget._active_improve_run_id = 9
        widget._improve_target_image = str(f1)
        imp_task = ImproveCaptionTask(str(f1), "Frame 1 caption", widget, run_id=9)
        widget._active_improve_task = imp_task

        # Switch to frame_02 while tasks are in flight
        widget.set_image_path(str(f2))
        widget.set_caption("Frame 2 caption")

        assert desc_task.is_cancelled() is True
        assert imp_task.is_cancelled() is True

        # Late queued completions from old runs MUST NOT overwrite Frame 2!
        widget._on_describe_stream_chunk_for_run(7, "Stale chunk")
        widget._on_describe_finished_for_run(7, "Stale Frame 1 description", False)
        widget._on_improve_finished_for_run(9, "Stale Frame 1 improvement", False)
        assert widget.get_caption() == "Frame 2 caption"

        # Stale voice dictation from frame_01 MUST NOT append onto frame_02!
        widget._voice_target_image = str(f1)
        widget._dispatch_voice_recording("dictated on frame 1")
        assert widget.get_caption() == "Frame 2 caption"
    finally:
        widget.close()


def test_caption_widget_streaming_preview_does_not_pollute_canvas_caption(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget, DescribeImageTask

    img = _write_tiny_png(tmp_path / "f.png")
    widget = CaptionWidget()
    try:
        emitted: list[str] = []
        widget.set_caption("Initial caption")
        widget.captionChanged.connect(emitted.append)

        widget._caption_before_describe = "Initial caption"
        widget._active_describe_task = DescribeImageTask(str(img), widget)
        widget.begin_description_stream("Describing…")
        widget.append_description_stream_chunk("Half finished ")
        widget._flush_description_stream()

        # Visual preview shows partial text, but canvas captionChanged MUST NOT be polluted!
        assert widget.text_edit.toPlainText() == "Half finished "
        assert emitted == []

        # Cancelling mid-stream restores initial caption with zero canvas emissions
        widget.on_description_cancelled()
        assert widget.get_caption() == "Initial caption"
        assert emitted == []

        # Finalizing a description emits captionChanged once and supports Ctrl+Z undo
        widget._caption_before_describe = "Initial caption"
        widget._active_describe_task = DescribeImageTask(str(img), widget)
        widget.append_description_stream_chunk("Complete ")
        widget._flush_description_stream()
        widget.update_description_status("Complete final caption.", False)

        assert widget.get_caption() == "Complete final caption."
        assert emitted == ["Complete final caption."]
        widget.text_edit.undo()
        assert widget.get_caption() == "Initial caption"
    finally:
        widget.close()


def test_caption_widget_improve_append_comparison_mode_and_tts_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget, ReadCaptionTask

    stop_calls = [0]
    monkeypatch.setattr(
        "annolid.gui.widgets.caption.stop_audio_playback",
        lambda: stop_calls.__setitem__(0, stop_calls[0] + 1),
    )

    widget = CaptionWidget()
    try:
        widget.set_caption("Original note")
        widget._improve_append_mode = True
        widget.update_improve_status("Refined note", False)
        assert (
            widget.get_caption() == "Original note\n\nImproved Version:\nRefined note"
        )

        # Single Ctrl+Z reverts the entire append cleanly
        widget.text_edit.undo()
        assert widget.get_caption() == "Original note"

        # Clicking Read while already reading calls stop_audio_playback() immediately
        read_task = ReadCaptionTask(widget, "Original note", {})
        widget._active_read_task = read_task
        widget.read_caption_async()
        assert read_task.is_cancelled() is True
        assert stop_calls[0] == 1
    finally:
        widget.close()


def test_caption_widget_voice_concurrency_guard_and_external_signal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    _isolate_home(monkeypatch, tmp_path)
    from annolid.gui.widgets.caption import CaptionWidget

    widget = CaptionWidget()
    try:
        received: list[str] = []
        widget.voiceRecordingFinished.connect(received.append)

        # Concurrency guard blocks starting while still transcribing
        started = [0]
        monkeypatch.setattr(
            widget, "start_recording", lambda: started.__setitem__(0, started[0] + 1)
        )
        widget._is_transcribing = True
        widget.is_recording = False
        widget.toggle_recording()
        assert started[0] == 0

        # Dispatching transcription delivers once to external listeners & appends caption
        widget._is_transcribing = False
        widget.set_caption("Existing.")
        widget._dispatch_voice_recording("Added by voice.")
        assert received == ["Added by voice."]
        assert widget.get_caption() == "Existing. Added by voice."
    finally:
        widget.close()


def test_behavior_timeline_task_mid_run_cancel_and_deleted_widget_safety(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ensure_qapp()
    from qtpy import QtCore
    from annolid.gui.widgets.behavior_describe_widget import BehaviorTimelineTask

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"")

    class _FakeVideo:
        def __init__(self, _path: str) -> None:
            self.released = False

        def load_frame(self, _idx: int):
            import numpy as np

            return np.zeros((8, 8, 3), dtype=np.uint8)

        def release(self) -> None:
            self.released = True

    monkeypatch.setattr(
        "annolid.gui.widgets.behavior_describe_widget.CV2Video",
        _FakeVideo,
    )

    # Simulate a deleted Qt widget raising RuntimeError on invokeMethod
    def _raise_deleted(*_args, **_kwargs):
        raise RuntimeError("Internal C++ object already deleted.")

    monkeypatch.setattr(QtCore.QMetaObject, "invokeMethod", _raise_deleted)
    monkeypatch.setattr(
        "annolid.gui.widgets.behavior_describe_widget.describe_behavior_frames_with_provider",
        lambda **kwargs: "00:00:00: walking",
    )

    task = BehaviorTimelineTask(
        video_path=str(video_path),
        fps=10.0,
        total_frames=50,
        start_time=QtCore.QTime(0, 0, 0),
        end_time=QtCore.QTime(0, 0, 2),
        step_seconds=1,
        batch_size=1,
        widget=SimpleNamespace(),  # type: ignore[arg-type]
        base_prompt="Describe",
        model="gpt-4o-mini",
        provider="openai",
        settings={"openai": {"api_key": "sk-test"}},
    )
    # Must exit gracefully without raising RuntimeError!
    task.run()
    assert task.cancel_event.is_set() is True
