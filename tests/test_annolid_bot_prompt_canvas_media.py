"""Regression tests for prompt/memory deduplication, empty-canvas ignore, and generated media display/canvas loading."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from annolid.core.agent.context import AgentContextBuilder
from annolid.core.agent.gui_backend.commands import prompt_may_need_tools
from annolid.core.agent.gui_backend.media_artifacts import (
    extract_generated_media_from_tool_runs,
    select_primary_media_for_canvas,
)
from annolid.core.agent.gui_backend.prompt_builder import (
    PromptBuildInputs,
    build_compact_system_prompt,
)
from annolid.core.agent.gui_backend.session_io import (
    OutboundChatEvent,
    decode_outbound_chat_event,
    encode_outbound_chat_event,
)
from annolid.core.agent.gui_backend.widget_bridge import build_gui_context_payload
from annolid.core.agent.session_store import (
    AgentToolRun,
    resolve_system_prompt_content,
)


def test_system_prompt_deduplicates_workspace_memory_and_guides_empty_canvas_and_media(
    tmp_path: Path,
) -> None:
    (tmp_path / "AGENTS.md").write_text("UNIQUE_WORKSPACE_RULE_ABC", encoding="utf-8")
    (tmp_path / "SOUL.md").write_text("UNIQUE_SOUL_PERSONA_DEF", encoding="utf-8")
    (tmp_path / "TOOLS.md").write_text("UNIQUE_TOOLS_GUIDE_GHI", encoding="utf-8")
    mem_dir = tmp_path / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    (mem_dir / "MEMORY.md").write_text(
        "- UNIQUE_LONG_TERM_FACT_XYZ\n", encoding="utf-8"
    )
    skill_dir = tmp_path / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: Demo skill\n---\nInstructions\n", encoding="utf-8"
    )

    gui_prompt = build_compact_system_prompt(
        inputs=PromptBuildInputs(
            workspace=tmp_path,
            prompt="Generate an image of a lab mouse",
            enable_web_tools=False,
            enable_ollama_fallback=False,
            allowed_read_roots=[str(tmp_path)],
            available_tool_names=["gui_generate_image", "gui_open_image"],
            include_workspace_docs=True,
        ),
        read_text_limited=lambda p, lim: p.read_text(encoding="utf-8")[:lim]
        if p.exists()
        else "",
        list_skill_names=lambda d: sorted(p.name for p in d.iterdir() if p.is_dir()),
        should_attach_live_web_context=lambda _p: False,
        should_attach_live_pdf_context=lambda _p: False,
        should_attach_tracking_stats_context=lambda _p: False,
        build_live_web_context_prompt_block=lambda **_kw: "",
        build_live_pdf_context_prompt_block=lambda **_kw: "",
    )

    ctx = AgentContextBuilder(tmp_path)
    merged = resolve_system_prompt_content(
        context_builder=ctx,
        system_prompt=gui_prompt,
        user_message_text="Generate an image of a lab mouse",
        skill_names=None,
        channel="gui",
        chat_id="annolid_bot",
    )

    # AGENTS.md and MEMORY.md must NOT be duplicated across GUI prompt + AgentContextBuilder,
    # while supplementary workspace files (SOUL.md, TOOLS.md) remain preserved!
    assert merged.count("UNIQUE_WORKSPACE_RULE_ABC") == 1
    assert merged.count("UNIQUE_LONG_TERM_FACT_XYZ") == 1
    assert "UNIQUE_SOUL_PERSONA_DEF" in merged
    assert "UNIQUE_TOOLS_GUIDE_GHI" in merged
    assert "# Annolid Agent" not in merged
    assert "Empty canvas:" in merged
    assert "gui_generate_image" in merged
    assert "gui_open_image" in merged

    # Media generation prompts must enable tools in prompt_may_need_tools.
    assert prompt_may_need_tools("generate an image of a mouse in an arena") is True
    assert prompt_may_need_tools("create a concept explainer video") is True
    assert prompt_may_need_tools("draw a diagram and load it to canvas") is True


def test_empty_canvas_ignored_on_auto_snapshot_and_gui_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui, QtWidgets

    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.gui.widgets.caption_chat_mixin import CaptionChatMixin
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    class _FakeCanvas:
        def __init__(self, pixmap: QtGui.QPixmap) -> None:
            self.pixmap = pixmap
            self.shapes: List[Any] = []
            self.grab_calls = 0

        def grab(self) -> QtGui.QPixmap:
            self.grab_calls += 1
            return self.pixmap

    empty_canvas = _FakeCanvas(QtGui.QPixmap())
    fake_host = SimpleNamespace(canvas=empty_canvas)

    widget = AIChatWidget()
    widget.canvas_widget = empty_canvas
    widget.host_window_widget = fake_host
    try:
        # 1. gui_context reports canvas_empty=True when pixmap is null.
        ctx_empty = build_gui_context_payload(
            session_id="s1",
            provider="openai",
            model="gpt-4o",
            prompt="draw a cat",
            image_path="",
            widget=widget,
            web_state_getter=lambda: None,
            pdf_state_getter=lambda: None,
        )
        assert ctx_empty["canvas_empty"] is True
        assert ctx_empty["has_canvas_media"] is False

        # 2. Empty canvas is completely ignored by _prepare_chat_image and clears stale image_path!
        widget.attach_canvas_checkbox.setChecked(True)
        widget.image_path = str(tmp_path / "stale_old_snapshot.png")
        prepared = widget._prepare_chat_image(chat_mode="default")
        assert prepared is None
        assert widget.image_path == ""
        assert empty_canvas.grab_calls == 0

        # 3. CaptionChatMixin also ignores an empty canvas.
        class _FakeCaptionWidget(CaptionChatMixin):
            def __init__(self, canvas: Any, host: Any) -> None:
                self.canvas_widget = canvas
                self.host_window_widget = host

        cap_stub = _FakeCaptionWidget(empty_canvas, fake_host)
        assert cap_stub._has_canvas_content() is False
        assert cap_stub._snapshot_canvas_to_tempfile() is None
        assert empty_canvas.grab_calls == 0

        # 4. Once a real non-null pixmap is loaded on the canvas, snapshot & gui_context work!
        loaded_pix = QtGui.QPixmap(24, 18)
        loaded_pix.fill(QtGui.QColor("steelblue"))
        empty_canvas.pixmap = loaded_pix
        ctx_loaded = build_gui_context_payload(
            session_id="s1",
            provider="openai",
            model="gpt-4o",
            prompt="describe this",
            image_path="",
            widget=widget,
            web_state_getter=lambda: None,
            pdf_state_getter=lambda: None,
        )
        assert ctx_loaded["canvas_empty"] is False
        assert ctx_loaded["has_canvas_media"] is True

        snap = widget._prepare_chat_image(chat_mode="default")
        assert snap is not None and Path(snap).is_file()
        assert empty_canvas.grab_calls == 1
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_gui_generate_image_and_open_image_tools_save_and_load_to_canvas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui, QtWidgets

    from annolid.core.agent.tools.function_gui_registry import (
        register_annolid_gui_tools,
    )
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    del app

    # Create a real temporary PNG to simulate provider image generation output.
    def _fake_generate_gemini(**kwargs: Any) -> tuple[str, str]:
        tmp_img = tmp_path / "provider_tmp.png"
        qimg = QtGui.QImage(32, 24, QtGui.QImage.Format_RGB888)
        qimg.fill(QtGui.QColor("forestgreen"))
        assert qimg.save(str(tmp_img), "PNG")
        return str(tmp_img), f"Generated for: {kwargs.get('prompt')}"

    monkeypatch.setattr(
        "annolid.services.caption_service.generate_image_with_gemini",
        _fake_generate_gemini,
    )

    slot_calls: List[tuple[str, tuple[Any, ...]]] = []
    task = StreamingChatTask.__new__(StreamingChatTask)
    task.widget = object()
    task.workspace = tmp_path
    task.provider = "gemini"
    task.settings = {"gemini": {"api_key": "dummy-key"}}
    task._cancel_event = None
    task._canvas_loaded_media_paths = set()
    task._emit_progress = lambda _msg: None
    task._resolve_effective_allowed_read_roots = lambda: [str(tmp_path)]

    def _fake_invoke_slot(slot_name: str, *qargs: Any) -> bool:
        slot_calls.append((slot_name, qargs))
        return True

    task._invoke_widget_slot = _fake_invoke_slot  # type: ignore[method-assign]

    # Register GUI tools and invoke gui_generate_image + gui_open_image through the registry!
    registry = FunctionToolRegistry()
    register_annolid_gui_tools(
        registry,
        open_image_callback=task._tool_gui_open_image,
        generate_image_callback=task._tool_gui_generate_image,
    )
    assert registry.has("gui_open_image")
    assert registry.has("gui_generate_image")

    gen_raw = asyncio.run(
        registry.execute(
            "gui_generate_image",
            {"prompt": "Two mice in an open field", "provider": "gemini"},
        )
    )
    gen_res = json.loads(gen_raw)
    assert gen_res["ok"] is True
    assert gen_res["provider"] == "gemini"
    assert gen_res["loaded_to_canvas"] is True
    saved_path = Path(gen_res["image_path"])
    assert saved_path.is_file()
    assert "generated_media" in saved_path.parts
    assert slot_calls and slot_calls[0][0] == "bot_open_image"

    # gui_open_image loads an authorized workspace image and rejects unauthorized paths.
    slot_calls.clear()
    open_ok = json.loads(
        asyncio.run(registry.execute("gui_open_image", {"path": str(saved_path)}))
    )
    assert open_ok["ok"] is True
    assert open_ok["loaded_to_canvas"] is True
    assert slot_calls and slot_calls[0][0] == "bot_open_image"

    outside_img = tmp_path.parent / "unauthorized_secret_image.png"
    open_denied = json.loads(
        asyncio.run(registry.execute("gui_open_image", {"path": str(outside_img)}))
    )
    assert open_denied["ok"] is False


def test_generated_media_extraction_inline_bubble_preview_auto_load_and_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui, QtWidgets

    from annolid.gui.widgets import ai_chat_widget as ai_chat_widget_mod
    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.services.chat_session import (
        AgentSessionManager,
        PersistentSessionStore,
    )
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    gen_dir = tmp_path / "workspace" / "generated_media"
    gen_dir.mkdir(parents=True, exist_ok=True)
    img_path = gen_dir / "diagram.png"
    qimg = QtGui.QImage(64, 48, QtGui.QImage.Format_RGB888)
    qimg.fill(QtGui.QColor("coral"))
    assert qimg.save(str(img_path), "PNG")

    vid_path = gen_dir / "explainer.mp4"
    vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    # 1. Media artifact extractor captures generated image + video, skips read-only video_info.
    ignored_vid = tmp_path / "workspace" / "input_only.mp4"
    ignored_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    tool_runs = [
        AgentToolRun(
            call_id="c0",
            name="video_info",
            arguments={},
            result=json.dumps({"ok": True, "video_path": str(ignored_vid)}),
        ),
        AgentToolRun(
            call_id="c1",
            name="gui_generate_image",
            arguments={},
            result=json.dumps({"ok": True, "image_path": str(img_path)}),
        ),
        AgentToolRun(
            call_id="c2",
            name="annolid_explainer_video",
            arguments={"action": "render"},
            result=json.dumps({"ok": True, "video_path": str(vid_path)}),
        ),
    ]
    extracted = extract_generated_media_from_tool_runs(
        tool_runs, workspace=tmp_path / "workspace"
    )
    paths = [row["path"] for row in extracted]
    assert str(img_path.resolve()) in paths
    assert str(vid_path.resolve()) in paths
    assert str(ignored_vid.resolve()) not in paths

    # file:// markdown links in assistant replies also resolve cleanly inside generated_media.
    extracted_from_link = extract_generated_media_from_tool_runs(
        [],
        final_text=f"Saved video to [explainer.mp4](file://{vid_path.resolve()})",
        workspace=tmp_path / "workspace",
    )
    assert [row["path"] for row in extracted_from_link] == [str(vid_path.resolve())]

    primary = select_primary_media_for_canvas(extracted)
    assert primary is not None
    assert primary["kind"] == "video"
    assert primary["path"] == str(vid_path.resolve())

    # 2. OutboundChatEvent kind="media" round-trips cleanly.
    encoded = encode_outbound_chat_event(
        OutboundChatEvent(
            direction="outbound",
            kind="media",
            text=json.dumps({"items": extracted}),
            turn_id="t-media",
            event_id="m-1",
        )
    )
    decoded = decode_outbound_chat_event(encoded)
    assert decoded is not None and decoded.kind == "media"

    # 3. Full AIChatWidget inline media card display, Load-to-Canvas button, auto-load, & reload.
    store = PersistentSessionStore(
        AgentSessionManager(sessions_dir=tmp_path / "sessions")
    )
    monkeypatch.setattr(ai_chat_widget_mod, "get_chat_session_store", lambda: store)
    monkeypatch.setattr(
        ai_chat_widget_mod, "get_agent_workspace_path", lambda: tmp_path / "workspace"
    )

    loaded_images: List[str] = []
    loaded_videos: List[str] = []
    fake_host = SimpleNamespace(
        canvas=SimpleNamespace(pixmap=QtGui.QPixmap(), shapes=[]),
        loadFile=lambda p: loaded_images.append(p) or True,
        openVideo=lambda **kw: loaded_videos.append(str(kw.get("video_path") or "")),
        _set_active_view=lambda _view: None,
    )
    widget = AIChatWidget()
    widget.canvas_widget = fake_host.canvas
    widget.host_window_widget = fake_host
    try:
        widget.show()
        widget._prepare_streaming_turn_ui("Generate image and explainer video")
        widget._chat_task_active = True
        widget._active_turn_id = "t-media"

        # Simulate StreamingChatTask._surface_generated_media auto-loading primary video + emitting cards.
        store.append_history(
            widget.session_id,
            [
                {"role": "user", "content": "Generate image and explainer video"},
                {"role": "assistant", "content": "Generated image and video."},
            ],
            max_messages=24,
        )
        task = StreamingChatTask.__new__(StreamingChatTask)
        task.widget = widget
        task.workspace = tmp_path / "workspace"
        task.session_id = widget.session_id
        task.session_store = store
        task.max_history_messages = 24
        task.turn_id = "t-media"
        task._cancel_event = SimpleNamespace(is_set=lambda: False)
        task._captured_media_items = []
        task._canvas_loaded_media_paths = set()
        task._resolve_effective_allowed_read_roots = lambda: [
            str(tmp_path / "workspace")
        ]

        def _invoke_direct(slot_name: str, qarg: Any) -> bool:
            # Direct call for test determinism.
            fn = getattr(widget, slot_name)
            val = qarg if isinstance(qarg, str) else str(vid_path.resolve())
            fn(val)
            return True

        task._invoke_widget_slot = _invoke_direct  # type: ignore[method-assign]
        emitted_events: List[Dict[str, Any]] = []
        monkeypatch.setattr(
            "annolid.gui.widgets.ai_chat_backend.emit_chat_media",
            lambda *, widget, items, turn_id="": (
                emitted_events.extend(items),
                widget.consume_outbound_chat_event(
                    encode_outbound_chat_event(
                        OutboundChatEvent(
                            direction="outbound",
                            kind="media",
                            text=json.dumps({"items": items}),
                            turn_id=turn_id,
                            event_id="m-auto",
                        )
                    )
                ),
            ),
        )
        surfaced = task._surface_generated_media(
            tool_runs=tool_runs, final_text="Generated image and video."
        )
        assert len(surfaced) == 2
        assert loaded_videos == [str(vid_path.resolve())]

        bubble = widget._current_response_bubble
        assert bubble is not None
        app.processEvents()
        assert bubble.media_container.isVisible()
        assert len(bubble.media_items()) == 2

        # Clicking "Load to Canvas" on the image card loads the image onto the host canvas.
        load_buttons = bubble.media_container.findChildren(
            QtWidgets.QPushButton, "bubbleMediaLoadButton"
        )
        assert len(load_buttons) == 2
        load_buttons[0].click()
        app.processEvents()
        assert loaded_images == [str(img_path.resolve())]

        # Reloading persisted session restores the inline media cards!
        widget._chat_task_active = False
        widget.is_streaming_chat = False
        widget._load_session_history_into_bubbles(widget.session_id)
        app.processEvents()
        bubbles = widget._iter_chat_bubbles()
        assert len(bubbles) == 2
        restored_bubble = bubbles[1]
        assert restored_bubble.media_container.isVisible()
        assert len(restored_bubble.media_items()) == 2
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_media_extraction_excludes_temp_snapshots_input_images_and_stale_exec_files(
    tmp_path: Path,
) -> None:
    import os
    import tempfile
    import time

    ws = tmp_path / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    turn_start = time.time()

    # 1. Pre-existing workspace file (older than turn_start) listed via exec must NOT be extracted.
    old_vid = ws / "existing_archive.mp4"
    old_vid.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    old_ts = turn_start - 120.0
    os.utime(old_vid, (old_ts, old_ts))

    # 2. Newly written workspace plot during this turn MUST be extracted.
    fresh_plot = ws / "fresh_plot.png"
    fresh_plot.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    # 3. Current turn's input image (excluded) and internal temp canvas snapshot MUST be skipped.
    input_img = ws / "turn_input.png"
    input_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    tmp_snap_dir = Path(tempfile.gettempdir())
    temp_snap = tmp_snap_dir / f"annolid_canvas_test_{os.getpid()}.png"
    temp_snap.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    try:
        runs = [
            AgentToolRun(
                call_id="c1",
                name="exec",
                arguments={"command": "python plot.py"},
                result=(
                    f"Listed {old_vid}\n"
                    f"Read input {input_img}\n"
                    f"Snapshot {temp_snap}\n"
                    f"Wrote {fresh_plot}\n"
                ),
            )
        ]
        extracted = extract_generated_media_from_tool_runs(
            runs,
            final_text=f"Done! Created {fresh_plot} from {input_img} and {temp_snap}.",
            workspace=ws,
            exclude_paths=[str(input_img)],
            turn_started_at=turn_start,
        )
        paths = [row["path"] for row in extracted]
        assert paths == [str(fresh_plot.resolve())]
    finally:
        temp_snap.unlink(missing_ok=True)


def test_generate_chat_image_handles_extension_alignment_collisions_and_provider_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import chat_media_gen as media_gen

    # 1. When no cloud API keys and no local DreamLite2 deps exist, return a clear diagnostic.
    monkeypatch.setattr(media_gen, "has_provider_api_key", lambda *_a, **_kw: False)
    monkeypatch.setattr(media_gen, "_module_available", lambda _mod: False)
    missing = media_gen.generate_chat_image(
        prompt="a mouse diagram",
        provider="auto",
        settings={},
        workspace=tmp_path,
    )
    assert missing["ok"] is False
    assert missing["available_providers"] == []
    assert "No image generation backend" in missing["error"]

    # 2. When both keys exist but only OpenAI SDK is installed, provider="auto" chooses OpenAI.
    monkeypatch.setattr(
        media_gen,
        "has_provider_api_key",
        lambda _cfg, prov, **_kw: prov in {"gemini", "openai"},
    )
    monkeypatch.setattr(
        media_gen,
        "_module_available",
        lambda mod: mod == "openai",
    )

    created_temps: List[Path] = []

    def _fake_openai(**kwargs: Any) -> tuple[str, str]:
        idx = len(created_temps)
        src = tmp_path / f"raw_out_{idx}.jpg"
        src.write_bytes(b"\xff\xd8\xff\xe0fakejpg")
        created_temps.append(src)
        return str(src), f"openai-{idx}"

    monkeypatch.setattr(
        "annolid.services.caption_service.generate_image_with_openai",
        _fake_openai,
    )

    res1 = media_gen.generate_chat_image(
        prompt="two mice",
        provider="auto",
        active_provider="gemini",
        settings={"gemini": {"api_key": "k1"}, "openai": {"api_key": "k2"}},
        workspace=tmp_path,
    )
    res2 = media_gen.generate_chat_image(
        prompt="two mice",
        provider="auto",
        active_provider="gemini",
        settings={"gemini": {"api_key": "k1"}, "openai": {"api_key": "k2"}},
        workspace=tmp_path,
    )
    assert res1["ok"] is True and res2["ok"] is True
    assert res1["provider"] == "openai" and res2["provider"] == "openai"
    p1 = Path(res1["image_path"])
    p2 = Path(res2["image_path"])
    assert p1.is_file() and p2.is_file()
    assert p1 != p2
    assert p1.suffix == ".jpg" and p2.suffix == ".jpg"
    # Temp source files must be cleaned up after atomic persist.
    assert all(not src.exists() for src in created_temps)


def test_video_poster_sibling_dark_frame_skip_async_ffmpeg_and_safe_open_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from qtpy import QtGui, QtWidgets

    from annolid.gui.widgets.ai_chat_bubble import _ChatBubble
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    # 1. Sibling poster image is picked up instantly without OpenCV.
    vid_with_sibling = tmp_path / "demo_clip.mp4"
    vid_with_sibling.write_bytes(b"\x00" * 128)
    sibling_poster = tmp_path / "demo_clip_poster.png"
    qimg = QtGui.QImage(40, 30, QtGui.QImage.Format_RGB888)
    qimg.fill(QtGui.QColor("teal"))
    assert qimg.save(str(sibling_poster), "PNG")
    pix_sibling = _ChatBubble._load_video_poster_pixmap(str(vid_with_sibling))
    assert pix_sibling is not None and not pix_sibling.isNull()

    # 2. Near-black frame 0 seeks forward to a visible poster frame in OpenCV.
    vid_dark_intro = tmp_path / "dark_intro.mp4"
    vid_dark_intro.write_bytes(b"\x00" * 128)
    black_frame = np.zeros((24, 32, 3), dtype=np.uint8)
    bright_frame = np.full((24, 32, 3), 200, dtype=np.uint8)

    class _FakeCap:
        def __init__(self) -> None:
            self.pos = 0
            self.seeks: List[int] = []
            self.released = False

        def read(self) -> tuple[bool, Any]:
            return (True, black_frame if self.pos == 0 else bright_frame)

        def get(self, prop: int) -> float:
            return 100.0 if prop == 7 else 0.0

        def set(self, prop: int, val: float) -> bool:
            if prop == 1:
                self.pos = int(val)
                self.seeks.append(self.pos)
            return True

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeCap()
    monkeypatch.setattr(
        "annolid.utils.video_probe.open_video_capture",
        lambda _p: fake_cap,
    )
    pix_bright = _ChatBubble._load_video_poster_pixmap(str(vid_dark_intro))
    assert pix_bright is not None and not pix_bright.isNull()
    assert fake_cap.seeks == [15]
    assert fake_cap.released is True
    assert pix_bright.toImage().pixelColor(10, 10).red() > 150

    # 2b. Async ffmpeg fallback upgrades badge to thumbnail when OpenCV fails.
    vid_codec_fallback = tmp_path / "av1_clip.mp4"
    vid_codec_fallback.write_bytes(b"\x00" * 128)
    png_bytes = sibling_poster.read_bytes()
    monkeypatch.setattr("annolid.utils.video_probe.open_video_capture", lambda _p: None)
    monkeypatch.setattr(
        "shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
    )
    monkeypatch.setattr(
        "subprocess.run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=png_bytes),
    )
    assert (
        _ChatBubble._extract_video_poster_png_with_ffmpeg(str(vid_codec_fallback))
        == png_bytes
    )

    # 3. Bubble dedupes canonical paths & AIChatWidget guards external open / missing load.
    bubble = _ChatBubble(sender="Annolid Bot", is_user=False, text="Generated")
    widget = AIChatWidget()
    try:
        bubble.set_media_items(
            [
                {"path": str(sibling_poster), "kind": "image"},
                {
                    "path": str(sibling_poster.parent / "." / sibling_poster.name),
                    "kind": "image",
                },
            ]
        )
        assert len(bubble.media_items()) == 1

        opened_urls: List[str] = []
        monkeypatch.setattr(
            QtGui.QDesktopServices,
            "openUrl",
            lambda url: opened_urls.append(str(url.toString())) or True,
        )
        # Non-media script file must NOT be opened externally.
        bad_script = tmp_path / "malicious.sh"
        bad_script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
        widget._on_bubble_media_open_external(str(bad_script))
        assert opened_urls == []

        # Valid media image opens cleanly.
        widget._on_bubble_media_open_external(str(sibling_poster))
        assert len(opened_urls) == 1

        # Clicking load on a deleted media file sets clear status and never crashes.
        widget._on_bubble_media_load_requested(
            str(tmp_path / "deleted_video.mp4"), "video"
        )
        assert "no longer exists" in widget.status_label.text().lower()
    finally:
        bubble.deleteLater()
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_antigravity_cli_stream_json_live_thinking_resume_and_brain_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from annolid.core.agent.providers import (
        antigravity_cli_provider as agy_mod,
    )
    from annolid.utils.llm_settings import LLMConfig

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(agy_mod, "_ANNOLID_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        agy_mod,
        "_ANTIGRAVITY_CLI_SESSION_FILE",
        tmp_path / ".annolid" / "antigravity_cli_sessions.json",
    )

    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_agy.chmod(0o755)

    brain_dir = tmp_path / ".gemini" / "antigravity-cli" / "brain" / "conv-live-1"
    brain_dir.mkdir(parents=True, exist_ok=True)
    brain_img = brain_dir / "mouse_diagram.png"
    brain_img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    seen_cmds: List[List[str]] = []

    class _FakePopen:
        def __init__(self, cmd: List[str], **_kwargs: Any) -> None:
            seen_cmds.append(list(cmd))
            self.args = list(cmd)
            self.pid = 88888
            self.returncode = 0
            self.stdin = io.StringIO()
            self.stderr = io.StringIO("")
            ndjson_lines = [
                json.dumps(
                    {
                        "event": "init",
                        "conversation_id": "conv-live-1",
                        "init": {"model": "gemini-4-neon-xhigh"},
                    }
                ),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "conversation_id": "conv-live-1",
                            "step_type": "thinking",
                            "state": "ACTIVE",
                            "text_delta": "Designing mouse figure...",
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "conversation_id": "conv-live-1",
                            "step_type": "generate_image",
                            "tool_name": "generate_image",
                            "state": "ACTIVE",
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "step_update",
                        "step_update": {
                            "conversation_id": "conv-live-1",
                            "step_type": "agent_response",
                            "state": "ACTIVE",
                            "text_delta": "Image ready!",
                        },
                    }
                ),
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "conversation_id": "conv-live-1",
                            "status": "SUCCESS",
                            "response": "Image ready!",
                            "usage": {
                                "input_tokens": 50,
                                "output_tokens": 12,
                                "thinking_tokens": 20,
                            },
                        },
                    }
                ),
            ]
            self.stdout = io.StringIO("\n".join(ndjson_lines) + "\n")

        def wait(self, timeout: Any = None) -> int:
            del timeout
            return self.returncode

        def poll(self) -> int:
            return self.returncode

    monkeypatch.setattr(agy_mod.subprocess, "Popen", _FakePopen)

    cfg = LLMConfig(
        provider="antigravity_cli",
        model="gemini-4-neon-xhigh",
        params={
            "cli_path": str(fake_agy),
            "workdir": str(tmp_path),
            "session_id": "gui:annolid_bot:test-agy",
        },
    )
    provider = agy_mod.AntigravityCLIProvider(
        resolved=agy_mod.resolve_antigravity_cli(cfg)
    )

    tokens: List[str] = []
    progress: List[str] = []
    artifacts: List[str] = []

    resp1 = asyncio.run(
        provider.chat(
            messages=[
                {"role": "user", "content": "Generate an image of a lab mouse"},
            ],
            timeout_seconds=300.0,
            on_token=tokens.append,
            on_progress=progress.append,
            on_artifact=artifacts.append,
        )
    )

    assert resp1.finish_reason == "stop"
    assert resp1.content == "Image ready!"
    assert resp1.reasoning_content == "Designing mouse figure..."
    assert "<think>Designing mouse figure...</think>" in tokens
    assert "Image ready!" in tokens
    assert any("generate image" in p.lower() for p in progress)
    assert str(brain_img.resolve()) in artifacts
    assert "--output-format" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--output-format") + 1] == "stream-json"
    assert "--conversation" not in seen_cmds[0]
    # Print timeout leaves clean headroom under proc_timeout and bumps media prompts to 420s.
    assert seen_cmds[0][seen_cmds[0].index("--print-timeout") + 1] == "410s"

    # Follow-up turn in the same session resumes --conversation conv-live-1.
    resp2 = asyncio.run(
        provider.chat(
            messages=[
                {"role": "user", "content": "Generate an image of a lab mouse"},
                {"role": "assistant", "content": "Image ready!"},
                {"role": "user", "content": "Make it brighter"},
            ],
            timeout_seconds=300.0,
            on_token=lambda _tok: None,
        )
    )
    assert resp2.finish_reason == "stop"
    assert "--conversation" in seen_cmds[1]
    assert seen_cmds[1][seen_cmds[1].index("--conversation") + 1] == "conv-live-1"


def test_antigravity_cli_timeout_step_down_and_direct_cli_canvas_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qtpy import QtGui, QtWidgets

    from annolid.core.agent.gui_backend.provider_fallback import run_provider_fallback
    from annolid.core.agent.providers.antigravity_cli_provider import (
        step_down_antigravity_model,
    )
    from annolid.gui.widgets import (
        ai_chat_backend as backend_mod,
        ai_chat_widget as ai_chat_widget_mod,
    )
    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget
    from annolid.services.chat_session import (
        AgentSessionManager,
        PersistentSessionStore,
    )
    from annolid.utils import llm_settings as llm_mod

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(llm_mod, "_SETTINGS_DIR", tmp_path / ".annolid")
    monkeypatch.setattr(
        llm_mod, "_SETTINGS_FILE", tmp_path / ".annolid" / "llm_settings.json"
    )
    monkeypatch.setattr(llm_mod, "_GLOBAL_DOTENV_FILE", tmp_path / ".annolid" / ".env")

    # 1. Effort step-down helper reduces xhigh -> high -> medium cleanly.
    assert step_down_antigravity_model("gemini-4-neon-xhigh") == "gemini-4-neon-high"
    assert step_down_antigravity_model("gemini-4-neon-high") == "gemini-4-neon-medium"
    assert (
        step_down_antigravity_model("gemini-4-carbon-high") == "gemini-4-carbon-medium"
    )

    # 2. Timeout fallback steps down Antigravity CLI model on bounded retry.
    retry_calls: List[tuple[str, float, int, str]] = []
    progress_msgs: List[str] = []
    run_provider_fallback(
        original_error=TimeoutError("Antigravity CLI request timed out after 300s."),
        settings={
            "provider_definitions": {"antigravity_cli": {"kind": "antigravity_cli"}}
        },
        provider="antigravity_cli",
        model="gemini-4-neon-xhigh",
        session_id="s-timeout",
        fallback_timeout_retry_seconds=lambda: 300.0,
        fallback_retry_timeout_seconds=lambda: 60.0,
        run_ollama=lambda: None,
        run_openai=lambda prov,
        timeout_s,
        max_tokens,
        model_override="": retry_calls.append(
            (prov, timeout_s, max_tokens, model_override)
        ),
        run_gemini=lambda: None,
        emit_progress=progress_msgs.append,
        emit_final=lambda *_a: None,
        format_dependency_error=lambda s: s,
        logger=SimpleNamespace(
            info=lambda *_a, **_kw: None,
            warning=lambda *_a, **_kw: None,
            exception=lambda *_a, **_kw: None,
        ),
    )
    assert retry_calls == [("antigravity_cli", 300.0, 512, "gemini-4-neon-high")]
    assert any("gemini-4-neon-high" in msg for msg in progress_msgs)

    # 3. Direct CLI _run_openai surfaces generated antigravity-cli brain image AND displays on canvas!
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    brain_dir = tmp_path / ".gemini" / "antigravity-cli" / "brain" / "conv-canvas"
    brain_dir.mkdir(parents=True, exist_ok=True)
    gen_img = brain_dir / "rendered_mouse.png"
    qimg = QtGui.QImage(48, 36, QtGui.QImage.Format_RGB888)
    qimg.fill(QtGui.QColor("royalblue"))
    assert qimg.save(str(gen_img), "PNG")

    store = PersistentSessionStore(
        AgentSessionManager(sessions_dir=tmp_path / "sessions")
    )
    monkeypatch.setattr(ai_chat_widget_mod, "get_chat_session_store", lambda: store)
    monkeypatch.setattr(
        ai_chat_widget_mod, "get_agent_workspace_path", lambda: tmp_path / "workspace"
    )

    displayed_on_canvas: List[str] = []
    canvas_painted: List[bool] = []
    views_switched: List[str] = []
    fake_host = SimpleNamespace(
        canvas=SimpleNamespace(pixmap=QtGui.QPixmap(), shapes=[]),
        loadFile=lambda _p: None,
        display_generated_image=lambda p: displayed_on_canvas.append(p),
        _set_active_view=lambda v: views_switched.append(v),
        paintCanvas=lambda: canvas_painted.append(True),
    )

    widget = AIChatWidget()
    widget.canvas_widget = fake_host.canvas
    widget.host_window_widget = fake_host
    try:
        widget.show()
        widget._prepare_streaming_turn_ui("Generate an image of a mouse")
        widget._chat_task_active = True
        widget._active_turn_id = "turn-agy-img"

        def _fake_run_chat_openai(**kwargs: Any) -> tuple[str, str]:
            emit_art = kwargs.get("emit_artifact")
            if callable(emit_art):
                emit_art(str(gen_img))
            return str(kwargs["prompt"]), "Done! Generated the mouse illustration."

        monkeypatch.setattr(backend_mod, "run_chat_openai", _fake_run_chat_openai)
        monkeypatch.setattr(
            backend_mod,
            "emit_chat_media",
            lambda *, widget, items, turn_id="": widget.consume_outbound_chat_event(
                encode_outbound_chat_event(
                    OutboundChatEvent(
                        direction="outbound",
                        kind="media",
                        text=json.dumps({"items": items}),
                        turn_id=turn_id,
                        event_id="m-agy",
                    )
                )
            ),
        )
        monkeypatch.setattr(
            backend_mod,
            "emit_chat_final",
            lambda *, widget, message, is_error, **_kw: widget.update_chat_response(
                message, bool(is_error)
            ),
        )

        task = StreamingChatTask(
            prompt="Generate an image of a mouse",
            widget=widget,
            model="gemini-4-neon-xhigh",
            provider="antigravity_cli",
            settings={
                "provider_definitions": {"antigravity_cli": {"kind": "antigravity_cli"}}
            },
            session_id=widget.session_id,
            session_store=store,
        )
        task.workspace = tmp_path / "workspace"
        task.turn_id = "turn-agy-img"
        task._invoke_widget_slot = (  # type: ignore[method-assign]
            lambda slot_name, _qarg: (
                getattr(widget, slot_name)(str(gen_img.resolve())) or True
            )
        )

        task._run_openai(provider_name="antigravity_cli", timeout_s=300.0)
        app.processEvents()

        # Generated image displayed on canvas via display_generated_image + canvas view active!
        assert displayed_on_canvas == [str(gen_img.resolve())]
        assert "canvas" in views_switched
        assert canvas_painted == [True]

        # Inline preview card shown in chat bubble AND persisted in session history!
        bubbles = widget._iter_chat_bubbles()
        assistant_bubble = bubbles[-1]
        assert assistant_bubble.media_container.isVisible()
        assert [m["path"] for m in assistant_bubble.media_items()] == [
            str(gen_img.resolve())
        ]
        history = store.get_history(widget.session_id)
        assistant_rows = [row for row in history if row.get("role") == "assistant"]
        assert assistant_rows and assistant_rows[-1].get("media")
    finally:
        widget.shutdown()
        widget.deleteLater()
        app.processEvents()


def test_antigravity_cli_transcript_tailing_and_partial_timeout_image_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    from annolid.core.agent.providers import antigravity_cli_provider as agy_mod
    from annolid.services.chat_media_gen import resolve_authorized_image_path

    monkeypatch.setenv("HOME", str(tmp_path))
    fake_agy = tmp_path / "agy"
    fake_agy.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_agy.chmod(0o755)

    conv_id = "conv-timeout-recover"
    brain_dir = tmp_path / ".gemini" / "antigravity-cli" / "brain" / conv_id
    logs_dir = brain_dir / ".system_generated" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    saved_jpg = brain_dir / "happy_new_year_2027_robots.jpg"
    saved_jpg.write_bytes(b"\xff\xd8\xff\xe0realjpegpayload")

    # Verify resolve_authorized_image_path authorizes ~/.gemini/antigravity-cli/brain images.
    auth_path, auth_err = resolve_authorized_image_path(
        str(saved_jpg), workspace=tmp_path / "workspace"
    )
    assert auth_err == ""
    assert auth_path == saved_jpg.resolve()

    # Write a real-style transcript.jsonl containing planner thinking and subagent call.
    transcript = logs_dir / "transcript.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "thinking": "Robots should hold 2, 0, 2, and 7 for New Year 2027.",
                "tool_calls": [
                    {
                        "name": "invoke_subagent",
                        "args": {"TypeName": '"image-generator"'},
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _TimeoutAfterV1Popen:
        def __init__(self, cmd: List[str], **_kwargs: Any) -> None:
            self.args = list(cmd)
            self.pid = 77777
            self.returncode = 1
            self.stdin = io.StringIO()
            self.stderr = io.StringIO(
                "E0101 generate_image.go:175 error generating image: context canceled\n"
            )
            self.stdout = io.StringIO(
                "\n".join(
                    [
                        json.dumps({"event": "init", "conversation_id": conv_id}),
                        json.dumps(
                            {
                                "event": "result",
                                "result": {
                                    "conversation_id": conv_id,
                                    "status": "TIMEOUT",
                                    "error": "print timeout exceeded",
                                },
                            }
                        ),
                    ]
                )
                + "\n"
            )

        def wait(self, timeout: Any = None) -> int:
            del timeout
            return self.returncode

        def poll(self) -> int:
            return self.returncode

    monkeypatch.setattr(agy_mod.subprocess, "Popen", _TimeoutAfterV1Popen)

    streamed_thoughts: List[str] = []
    streamed_progress: List[str] = []
    streamed_artifacts: List[str] = []

    res = agy_mod.run_antigravity_cli_prompt(
        prompt="generate a happy new year image with four cute robots",
        model="gemini-4-neon-xhigh",
        cli_path=str(fake_agy),
        workdir=str(tmp_path),
        timeout_seconds=300.0,
        on_thinking=streamed_thoughts.append,
        on_progress=streamed_progress.append,
        on_artifact=streamed_artifacts.append,
    )

    assert res["recovered_on_timeout"] is True
    assert str(saved_jpg.resolve()) in res["artifact_paths"]
    assert str(saved_jpg.resolve()) in res["text"]
    assert str(saved_jpg.resolve()) in streamed_artifacts
    assert any("2, 0, 2, and 7" in t for t in streamed_thoughts)
    assert any("generating image" in p.lower() for p in streamed_progress)
