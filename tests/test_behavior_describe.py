"""Comprehensive regression tests for agent describe-behavior features, optimizations, and UI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from annolid.behavior import prompting as behavior_prompting
from annolid.behavior.describe_timeline import (
    call_describe_with_resilience,
    describe_video_behavior_headless,
    infer_behavior_label_from_description,
    parse_batch_descriptions,
    parse_timestamped_descriptions,
    sample_uniform_frame_indices,
)
from annolid.behavior.segment_labeling import (
    BehaviorLabelRateLimitError,
    extract_prediction_from_model_text,
    run_behavior_segment_vlm_worker,
)
from annolid.core.agent.gui_backend.commands import parse_direct_gui_command
from annolid.core.agent.gui_backend.router import execute_direct_gui_command
from annolid.core.agent.gui_backend.tool_handlers_video_workflow import (
    describe_video_behavior_tool,
)
from annolid.core.agent.tools import (
    FunctionToolRegistry,
    GuiDescribeVideoBehaviorTool,
    register_annolid_gui_tools,
)
from annolid.core.media.video import CV2Video, build_segment_frame_grid


def _write_test_video(path: Path, *, num_frames: int = 30, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (64, 48),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[..., 0] = (idx * 7) % 255
            frame[..., 1] = (idx * 11) % 255
            writer.write(frame)
    finally:
        writer.release()
    return path


def _ensure_qapp():
    qtpy = pytest.importorskip("qtpy")
    from qtpy import QtWidgets

    del qtpy
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def test_timeline_batch_prompt_respects_subject_term_not_hardcoded_mouse() -> None:
    prompt = behavior_prompting.build_behavior_timeline_batch_prompt(
        ["00:00:00", "00:00:01"],
        subject_term="fly",
    )
    assert "observable fly behavior" in prompt
    assert "observable mouse behavior" not in prompt
    assert "- 00:00:00" in prompt
    assert "- 00:00:01" in prompt


def test_narrative_prompt_accepts_structured_context_fields() -> None:
    prompt = behavior_prompting.build_behavior_narrative_prompt(
        segment_label="00:00:00-00:00:05",
        subject_term="zebrafish",
        video_description="Top-down tank recording.",
        instance_count=3,
        experiment_context="Shoaling assay.",
        behavior_definitions="Darting: sudden high-speed burst.",
        focus_points="Inter-fish spacing and turning.",
    )
    assert "zebrafish" in prompt
    assert "Video context: Top-down tank recording." in prompt
    assert "Track 3 instance(s)" in prompt
    assert "Experiment context: Shoaling assay." in prompt
    assert "Darting: sudden high-speed burst." in prompt
    assert "Focus specifically on: Inter-fish spacing and turning." in prompt


def test_parse_timestamped_descriptions_handles_common_vlm_formats() -> None:
    raw = "\n".join(
        [
            "00:00:00: animal stands still",
            "- 0:00:01: starts walking forward",
            "2. **00:00:02**: grooms forelegs",
            "[00:00:03] rears along wall",
            "00:00:04 - turns right quickly",
            "* `00:00:05`: rests near corner",
        ]
    )
    parsed = parse_timestamped_descriptions(raw)
    assert parsed == {
        "00:00:00": "animal stands still",
        "00:00:01": "starts walking forward",
        "00:00:02": "grooms forelegs",
        "00:00:03": "rears along wall",
        "00:00:04": "turns right quickly",
        "00:00:05": "rests near corner",
    }


def test_sample_uniform_frame_indices_respects_single_sample_and_endpoints() -> None:
    assert sample_uniform_frame_indices(10, 50, 1) == [10]
    assert sample_uniform_frame_indices(10, 50, 2) == [10, 50]
    assert sample_uniform_frame_indices(0, 4, 10) == [0, 1, 2, 3, 4]
    assert sample_uniform_frame_indices(50, 10, 3) == [10, 30, 50]


def test_infer_behavior_label_prefers_longer_specific_candidate() -> None:
    candidates = ["groom", "front groom", "walk"]
    assert (
        infer_behavior_label_from_description(
            "The fly performs front groom with forelegs.", candidates
        )
        == "front groom"
    )


def test_extract_prediction_from_model_text_handles_multiple_json_objects() -> None:
    raw = (
        'Thinking notes: {"draft": "maybe walk"} -> looking closer at the grid:\n'
        '{"label": "front groom", "confidence": 0.92, "description": "Forelegs rub head."}'
    )
    parsed = extract_prediction_from_model_text(raw, ["walk", "front groom"])
    assert parsed["label"] == "front groom"
    assert parsed["confidence"] == pytest.approx(0.92)
    assert parsed["description"] == "Forelegs rub head."


def test_build_segment_frame_grid_reuses_shared_cv2_video(tmp_path: Path) -> None:
    video_path = _write_test_video(tmp_path / "fly.avi", num_frames=20, fps=10.0)
    shared = CV2Video(video_path)
    release_calls = []
    orig_release = shared.release

    def _tracked_release():
        release_calls.append(True)
        orig_release()

    shared.release = _tracked_release  # type: ignore[method-assign]
    try:
        grid1 = build_segment_frame_grid(
            video_path,
            start_frame=0,
            end_frame=9,
            sample_count=3,
            video=shared,
        )
        grid2 = build_segment_frame_grid(
            video_path,
            start_frame=10,
            end_frame=19,
            sample_count=3,
            video=shared,
        )
        assert grid1.frame_indices == [0, 4, 9]
        assert grid2.frame_indices == [10, 14, 19]
        assert release_calls == []
    finally:
        orig_release()


def test_segment_vlm_worker_reuses_single_video_handle_across_segments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _write_test_video(tmp_path / "mouse.avi", num_frames=20, fps=10.0)
    open_count = [0]

    class _CountingVideo(CV2Video):
        def __init__(self, path):
            open_count[0] += 1
            super().__init__(path)

    class _FakeAdapter:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def predict(self, request):
            return SimpleNamespace(
                text='{"label":"walking","confidence":0.9,"description":"Mouse walks."}',
                output={},
            )

    import annolid.behavior.segment_labeling as seg_mod
    import annolid.core.models.adapters.llm_chat as llm_chat

    monkeypatch.setattr(seg_mod, "CV2Video", _CountingVideo)
    monkeypatch.setattr(llm_chat, "LLMChatAdapter", _FakeAdapter)

    res = run_behavior_segment_vlm_worker(
        video_path=str(video_path),
        intervals=[
            {"start_frame": 0, "end_frame": 9, "subject": None},
            {"start_frame": 10, "end_frame": 19, "subject": None},
        ],
        labels=["walking", "grooming"],
        sample_frames_per_segment=3,
        llm_profile="",
        llm_provider="ollama",
        llm_model="qwen3-vl",
        fps=10.0,
        prediction_parser=extract_prediction_from_model_text,
    )
    assert len(res["predictions"]) == 2
    assert open_count[0] == 1


def test_describe_video_behavior_headless_summary_and_timeline(tmp_path: Path) -> None:
    video_path = _write_test_video(tmp_path / "fly_trial.avi", num_frames=30, fps=10.0)
    seen_prompts: list[str] = []

    def _fake_provider(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        if "Timestamps (in order):" in kwargs["prompt"]:
            return (
                "- 00:00:00: fly stands still\n"
                "- 00:00:01: fly walks forward\n"
                "- 00:00:02: fly grooms forelegs\n"
            )
        return "The fly stands briefly, then walks across the chamber."

    summary_res = describe_video_behavior_headless(
        video_path=video_path,
        mode="summary",
        sample_count=3,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=_fake_provider,
    )
    assert summary_res["ok"] is True
    assert summary_res["mode"] == "summary"
    assert summary_res["subject_term"] == "fly"
    assert summary_res["sampled_frames"] == [0, 14, 29]
    assert "walks across the chamber" in summary_res["description"]

    timeline_res = describe_video_behavior_headless(
        video_path=video_path,
        mode="timeline",
        step_seconds=1,
        batch_size=10,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=_fake_provider,
    )
    assert timeline_res["ok"] is True
    assert timeline_res["mode"] == "timeline"
    assert timeline_res["described_points"] == 3
    assert Path(timeline_res["sidecar_json"]).exists()
    assert Path(timeline_res["timestamps_csv"]).exists()
    assert Path(timeline_res["behavior_log_json"]).exists()
    assert "observable fly behavior" in seen_prompts[-1]

    # Resume should reuse all 3 cached points without calling provider again!
    calls_before = len(seen_prompts)
    resumed = describe_video_behavior_headless(
        video_path=video_path,
        mode="timeline",
        step_seconds=1,
        overwrite_existing=False,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=_fake_provider,
    )
    assert resumed["ok"] is True
    assert resumed["skipped_points"] == 3
    assert len(seen_prompts) == calls_before

    # Overwrite should regenerate via provider!
    overwritten = describe_video_behavior_headless(
        video_path=video_path,
        mode="timeline",
        step_seconds=1,
        overwrite_existing=True,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=_fake_provider,
    )
    assert overwritten["ok"] is True
    assert overwritten["skipped_points"] == 0
    assert len(seen_prompts) == calls_before + 1


def test_parse_direct_gui_command_routes_describe_video_behavior() -> None:
    cmd_summary = parse_direct_gui_command(
        "Describe fly behavior in /tmp/assay.mp4 from 00:00:05 to 00:00:15 sample 6 frames"
    )
    assert cmd_summary["name"] == "describe_video_behavior"
    assert cmd_summary["args"]["path"] == "/tmp/assay.mp4"
    assert cmd_summary["args"]["mode"] == "summary"
    assert cmd_summary["args"]["start_sec"] == 5.0
    assert cmd_summary["args"]["end_sec"] == 15.0
    assert cmd_summary["args"]["sample_count"] == 6
    assert cmd_summary["args"]["subject_term"] == "fly"

    cmd_timeline = parse_direct_gui_command(
        "Describe behavior timeline in /tmp/mouse.mp4 every 2s overwrite"
    )
    assert cmd_timeline["name"] == "describe_video_behavior"
    assert cmd_timeline["args"]["mode"] == "timeline"
    assert cmd_timeline["args"]["step_seconds"] == 2
    assert cmd_timeline["args"]["overwrite_existing"] is True

    cmd_current = parse_direct_gui_command("Describe behavior in current video")
    assert cmd_current["name"] == "describe_video_behavior"
    assert cmd_current["args"]["path"] == ""

    # Image description and label behavior commands remain unaffected!
    cmd_img = parse_direct_gui_command("Describe /tmp/frame_001.png")
    assert cmd_img["name"] == "describe_image"
    cmd_label = parse_direct_gui_command(
        "Label behavior in /tmp/mouse.mp4 with labels walking, grooming every 1s"
    )
    assert cmd_label["name"] == "label_behavior_segments"


def test_describe_video_behavior_tool_router_and_registry(tmp_path: Path) -> None:
    video_path = _write_test_video(tmp_path / "clip.avi", num_frames=10, fps=10.0)
    applied: list[str] = []

    payload = describe_video_behavior_tool(
        path=str(video_path),
        mode="summary",
        resolve_video_path=lambda p: Path(p),
        invoke_apply_description=lambda raw: (applied.append(raw) or True),
        headless_runner=lambda **kw: {
            "ok": True,
            "mode": kw["mode"],
            "video_path": kw["video_path"],
            "description": "Mouse walks steadily.",
            "end_frame": 9,
        },
    )
    assert payload["ok"] is True
    assert payload["synced_to_gui"] is True
    assert len(applied) == 1
    assert json.loads(applied[0])["description"] == "Mouse walks steadily."

    registry = FunctionToolRegistry()
    register_annolid_gui_tools(
        registry,
        describe_video_behavior_callback=lambda **_kw: {"ok": True},
    )
    assert registry.has("gui_describe_video_behavior")
    assert isinstance(
        registry.get("gui_describe_video_behavior"), GuiDescribeVideoBehaviorTool
    )

    # Router formatting for summary and timeline responses
    dummy = lambda *a, **kw: {}  # noqa: E731
    msg = asyncio.run(
        execute_direct_gui_command(
            {"name": "describe_video_behavior", "args": {"path": str(video_path)}},
            open_video=dummy,
            describe_image=dummy,
            open_url=dummy,
            open_in_browser=dummy,
            open_threejs=dummy,
            open_threejs_example=dummy,
            open_pdf=dummy,
            pdf_summarize=dummy,
            set_frame=dummy,
            track_next_frames=dummy,
            segment_track_video=dummy,
            describe_video_behavior=lambda **_kw: {
                "ok": True,
                "mode": "summary",
                "description": "Mouse rears near wall.",
            },
            label_behavior_segments=dummy,
            process_video_behaviors=dummy,
            score_aggression_bouts=dummy,
            sam3_agent_video_track=dummy,
            correct_tracking_ndjson=dummy,
            behavior_catalog=dummy,
            start_realtime_stream=dummy,
            stop_realtime_stream=dummy,
            get_realtime_status=dummy,
            list_realtime_models=dummy,
            list_realtime_logs=dummy,
            git_status=dummy,
            git_diff=dummy,
            git_log=dummy,
            github_pr_status=dummy,
            github_pr_checks=dummy,
            list_logs=dummy,
            open_log_folder=dummy,
            remove_log_folder=dummy,
            list_log_files=dummy,
            read_log_file=dummy,
            search_logs=dummy,
            check_stream_source=dummy,
            list_pdfs=dummy,
            clawhub_search_skills=dummy,
            clawhub_install_skill=dummy,
            set_chat_model=dummy,
            rename_file=dummy,
            list_citations=dummy,
            verify_citations=dummy,
            add_citation_raw=dummy,
            save_citation=dummy,
            generate_annolid_tutorial=dummy,
            automation_schedule=dummy,
            cron=dummy,
            list_dir=dummy,
            read_file=dummy,
            exec_command=dummy,
            annolid_run=dummy,
            exec_start=dummy,
            exec_process=dummy,
        )
    )
    assert msg == "Mouse rears near wall."


def test_behavior_describe_merge_assigns_per_point_non_overlapping_intervals(
    tmp_path: Path,
) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets
    from annolid.gui.widgets.behavior_describe_widget import BehaviorDescribeWidget

    class _DummyCaption(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.text_edit = QtWidgets.QPlainTextEdit(self)
            self._allow_empty_caption = False
            self.statuses: list[tuple[str, str]] = []

        def create_button(self, **_kw) -> QtWidgets.QPushButton:
            return QtWidgets.QPushButton(self)

        def set_caption(self, text: str) -> None:
            self.text_edit.setPlainText(str(text or ""))

        def show_status(self, msg: str, *, level: str = "info", **_kw) -> None:
            self.statuses.append((msg, level))

        def clear_status(self) -> None:
            self.statuses.append(("", "clear"))

    class _Ctrl:
        def __init__(self) -> None:
            self.intervals: list[tuple[str, int, int]] = []
            self.behavior_names = {"walking", "grooming", "rearing"}

        def create_interval(
            self, *, behavior: str, start_frame: int, end_frame: int, **_kw
        ) -> None:
            self.intervals.append((behavior, start_frame, end_frame))

        def add_generic_mark(self, *_a, **_kw) -> None:
            pass

    caption = _DummyCaption()
    ctrl = _Ctrl()
    caption.host_window_widget = SimpleNamespace(behavior_controller=ctrl)  # type: ignore[attr-defined]
    widget = BehaviorDescribeWidget(caption)

    video_path = tmp_path / "mouse.mp4"
    video_path.write_bytes(b"")
    widget.set_video_context(str(video_path), fps=30.0, num_frames=90)

    # Multi-point batch with single payload next_frame (90): each point must get its OWN end_frame!
    payload = {
        "video_path": str(video_path),
        "step_seconds": 1,
        "prompt": "Describe",
        "end_frame": 89,
        "total_points": 3,
        "skipped_points": 0,
        "next_frame": 90,
        "final": True,
        "points": [
            {"frame": 0, "timestamp": "00:00:00", "description": "mouse walking"},
            {"frame": 30, "timestamp": "00:00:01", "description": "mouse grooming"},
            {"frame": 60, "timestamp": "00:00:02", "description": "mouse rearing"},
        ],
    }
    widget.merge_timeline_result(json.dumps(payload))
    assert ctrl.intervals == [
        ("walking", 0, 29),
        ("grooming", 30, 59),
        ("rearing", 60, 89),
    ]

    # finish_behavior_run must preserve the completion status banner instead of clearing it!
    widget.finish_behavior_run()
    assert caption.statuses[-1][1] == "info"
    assert "Behavior timeline complete" in caption.statuses[-1][0]


def test_behavior_timeline_task_resume_progress_not_double_counted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _ensure_qapp()
    from qtpy import QtCore, QtWidgets
    from annolid.gui.widgets.behavior_describe_widget import (
        BehaviorDescribeWidget,
        BehaviorTimelineTask,
    )

    video_path = _write_test_video(tmp_path / "mouse.avi", num_frames=40, fps=10.0)
    # Pre-seed 2 existing points in sidecar (00:00:00 and 00:00:01)
    sidecar = video_path.with_suffix(video_path.suffix + ".behavior_timeline.json")
    sidecar.write_text(
        json.dumps(
            {
                "version": 1,
                "video_path": str(video_path),
                "fps": 10.0,
                "num_frames": 40,
                "end_frame": 39,
                "points": [
                    {"frame": 0, "timestamp": "00:00:00", "description": "walking"},
                    {"frame": 10, "timestamp": "00:00:01", "description": "walking"},
                ],
            }
        ),
        encoding="utf-8",
    )

    progress_events: list[dict] = []

    class _DummyCaption(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.text_edit = QtWidgets.QPlainTextEdit(self)
            self._allow_empty_caption = False

        def create_button(self, **_kw) -> QtWidgets.QPushButton:
            return QtWidgets.QPushButton(self)

        def set_caption(self, text: str) -> None:
            self.text_edit.setPlainText(str(text or ""))

    widget = BehaviorDescribeWidget(_DummyCaption())
    widget.set_video_context(str(video_path), fps=10.0, num_frames=40)

    orig_update = widget.update_timeline_gui_progress

    def _spy_progress(raw: str) -> None:
        progress_events.append(json.loads(raw))
        orig_update(raw)

    widget.update_timeline_gui_progress = _spy_progress  # type: ignore[method-assign]

    monkeypatch.setattr(
        "annolid.gui.widgets.behavior_describe_widget.describe_behavior_frames_with_provider",
        lambda **_kw: "00:00:02: grooming\n00:00:03: rearing",
    )

    task = BehaviorTimelineTask(
        video_path=str(video_path),
        fps=10.0,
        total_frames=40,
        start_time=QtCore.QTime(0, 0, 0),
        end_time=QtCore.QTime(0, 0, 3),
        step_seconds=1,
        batch_size=12,
        widget=widget,
        base_prompt="Describe",
        model="gpt-4o-mini",
        provider="openai",
        settings={},
        subject_term="fly",
    )
    task.run()
    app.processEvents()

    assert [e["processed_points"] for e in progress_events] == [3, 4]
    assert progress_events[0]["next_frame"] == 30
    assert progress_events[1]["next_frame"] is None


def test_behavior_segment_dialog_initial_context_and_frame_updates() -> None:
    _ensure_qapp()
    from qtpy import QtCore
    from annolid.gui.widgets.behavior_describe_widget import BehaviorSegmentDialog

    dialog = BehaviorSegmentDialog(
        parent=None,
        start_time=QtCore.QTime(0, 0, 0),
        end_time=QtCore.QTime(0, 0, 5),
        notes="trial 1",
        video_description="Two flies in chamber.",
        instance_count=2,
        subject_term="fly",
        prompt_text="",
        video_fps=10.0,
        total_frames=100,
        current_frame=20,
        existing_timeline_count=4,
        provider_name="nvidia",
        model_name="moonshotai/kimi-k2.5",
    )
    try:
        # Initial prompt includes saved context & subject term right on open!
        assert "Two flies in chamber." in dialog.prompt_text()
        assert "fly" in dialog.prompt_text()
        # Text-only model shows warning!
        assert "Warning" in dialog.model_info_label.text()

        # Frame changes update timeline estimate!
        dialog.run_mode_combo.setCurrentIndex(1)
        assert "4 cached point(s)" in dialog._timeline_estimate_label.text()
        dialog.overwrite_timeline_check.setChecked(True)
        assert "cached point(s)" not in dialog._timeline_estimate_label.text()
        dialog.end_frame_spin.setValue(90)
        assert "~10 timestamped lines" in dialog._timeline_estimate_label.text()
    finally:
        dialog.deleteLater()


def test_behavior_slash_dialog_describe_mode_and_context_fields(tmp_path: Path) -> None:
    _ensure_qapp()
    from annolid.gui.widgets.behavior_slash_dialog import BehaviorSlashDialog

    video_path = tmp_path / "fly.mp4"
    video_path.write_bytes(b"fake")
    dialog = BehaviorSlashDialog(
        None,
        video_path=str(video_path),
        labels=[],
        providers=["nvidia"],
        provider_models={"nvidia": ["moonshotai/kimi-k2.5"]},
        selected_provider="nvidia",
        selected_model="moonshotai/kimi-k2.5",
        task_mode="describe_timeline",
        instance_count=2,
        experiment_context="Courtship assay",
    )
    try:
        values = dialog.values()
        assert values["task_mode"] == "describe_timeline"
        assert values["instance_count"] == 2
        assert values["experiment_context"] == "Courtship assay"
        assert dialog.vision_warning_label.isHidden() is False
    finally:
        dialog.deleteLater()


def test_ai_chat_behavior_cancel_flushes_partial_progress(tmp_path: Path) -> None:
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget

    video_path = tmp_path / "mouse.mp4"
    video_path.write_bytes(b"")
    exported: list[str] = []

    class _FakeController:
        def export_rows(self, timestamp_fallback=None):
            del timestamp_fallback
            exported.append("csv")
            return [(0.0, 0.0, "Agent", "walking", "state start")]

    host = SimpleNamespace(
        video_file=str(video_path),
        fps=30.0,
        behavior_controller=_FakeController(),
    )
    results: list[tuple[str, dict]] = []
    widget = AIChatWidget.__new__(AIChatWidget)
    widget.status_label = SimpleNamespace(setText=lambda _t: None)
    widget._set_bot_action_result = lambda action, res: results.append((action, res))
    widget._behavior_label_run_context = {
        "host": host,
        "behavior_controller": host.behavior_controller,
        "mode": "uniform",
        "labels": ["walking"],
        "segment_frames": 30,
        "segment_seconds": 1.0,
        "sample_frames_per_segment": 4,
        "evaluated_segments": 5,
        "processed_segments": 1,
        "skipped_segments": 0,
        "predictions": [
            {
                "start_frame": 0,
                "end_frame": 29,
                "subject": "Agent",
                "label": "walking",
                "confidence": 0.9,
                "description": "Mouse walks.",
            }
        ],
        "skipped_predictions": [],
    }

    AIChatWidget._on_behavior_label_finished(widget, {"cancelled": True})
    assert exported == ["csv"]
    assert (tmp_path / "mouse_timestamps.csv").exists()
    assert (tmp_path / "mouse_behavior_segment_labels.json").exists()
    assert results[-1][1]["cancelled"] is True
    assert results[-1][1]["labeled_segments"] == 1


def test_parse_batch_descriptions_single_frame_prose_fallback_vs_multi_frame() -> None:
    # Single-frame batch without HH:MM:SS prefix still recovers prose description.
    single = parse_batch_descriptions(
        "The mouse rears upright against the arena wall.",
        ["00:00:05"],
    )
    assert single == {"00:00:05": "The mouse rears upright against the arena wall."}

    # Multi-frame batch does NOT misattribute un-timestamped prose to a single frame.
    multi = parse_batch_descriptions(
        "The mouse rears upright against the arena wall.",
        ["00:00:05", "00:00:06"],
    )
    assert multi == {}


def test_call_describe_with_resilience_retries_429_and_respects_cancel() -> None:
    from annolid.services.caption_service import CaptionCancelledError

    sleeps: list[float] = []
    attempts = [0]

    def _flaky_429(**_kw):
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("HTTP 429 Too Many Requests")
        return "00:00:00: mouse grooms"

    text, last_ts, backoffs = call_describe_with_resilience(
        describe_fn=_flaky_429,
        image_items=["img"],
        prompt="Describe",
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        request_interval_seconds=0.0,
        max_rate_limit_retries=1,
        sleep_fn=lambda _ev, secs: (sleeps.append(secs) or False),
    )
    assert text == "00:00:00: mouse grooms"
    assert last_ts > 0.0
    assert backoffs == 1
    assert len(sleeps) == 1 and sleeps[0] > 0.0

    # Exhausting retries raises BehaviorLabelRateLimitError cleanly.
    with pytest.raises(BehaviorLabelRateLimitError):
        call_describe_with_resilience(
            describe_fn=lambda **_kw: (_ for _ in ()).throw(
                RuntimeError("429 rate limit exceeded")
            ),
            image_items=["img"],
            prompt="Describe",
            provider="openai",
            model="gpt-4o-mini",
            settings={},
            request_interval_seconds=0.0,
            max_rate_limit_retries=1,
            sleep_fn=lambda _ev, _secs: False,
        )

    # Cancelling during backoff immediately raises CaptionCancelledError.
    with pytest.raises(CaptionCancelledError):
        call_describe_with_resilience(
            describe_fn=lambda **_kw: (_ for _ in ()).throw(
                RuntimeError("429 rate limit exceeded")
            ),
            image_items=["img"],
            prompt="Describe",
            provider="openai",
            model="gpt-4o-mini",
            settings={},
            request_interval_seconds=0.0,
            max_rate_limit_retries=1,
            sleep_fn=lambda _ev, _secs: True,
        )


def test_headless_timeline_saves_incrementally_on_rate_limit_and_resumes(
    tmp_path: Path,
) -> None:
    video_path = _write_test_video(tmp_path / "mouse_rl.avi", num_frames=40, fps=10.0)
    progress_events: list[dict] = []
    call_count = [0]

    def _rate_limited_on_second_batch(**kwargs):
        call_count[0] += 1
        if call_count[0] == 1:
            return "00:00:00: mouse walks\n00:00:01: mouse stops"
        raise RuntimeError("HTTP 429 Too Many Requests")

    res = describe_video_behavior_headless(
        video_path=video_path,
        mode="timeline",
        step_seconds=1,
        batch_size=2,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=_rate_limited_on_second_batch,
        on_progress=progress_events.append,
        sleep_fn=lambda _ev, _secs: False,
        max_rate_limit_retries=1,
    )
    assert res["ok"] is True
    assert res["rate_limited"] is True
    assert res["partial"] is True
    assert res["described_points"] == 2
    assert res["rate_limit_backoffs"] == 2
    assert "Paused after provider rate limit" in res["warning"]
    assert Path(res["sidecar_json"]).exists()
    assert Path(res["timestamps_csv"]).exists()
    assert Path(res["behavior_log_json"]).exists()
    assert any(evt.get("stage") == "batch_complete" for evt in progress_events)

    # Re-running resumes seamlessly from the 2 saved points!
    resumed_calls: list[int] = []

    def _finish_remaining(**kwargs):
        resumed_calls.append(len(kwargs["image_items"]))
        return "00:00:02: mouse grooms\n00:00:03: mouse rears"

    resumed = describe_video_behavior_headless(
        video_path=video_path,
        mode="timeline",
        step_seconds=1,
        batch_size=2,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=_finish_remaining,
    )
    assert resumed["ok"] is True
    assert resumed.get("rate_limited") is not True
    assert resumed["skipped_points"] == 2
    assert resumed["described_points"] == 4
    assert resumed_calls == [2]


def test_headless_timeline_mid_run_cancel_and_corrupted_frame_tolerance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    video_path = _write_test_video(
        tmp_path / "mouse_cancel.avi", num_frames=40, fps=10.0
    )
    cancel_event = threading.Event()
    batch_calls = [0]

    def _cancel_after_first_batch(**_kw):
        batch_calls[0] += 1
        cancel_event.set()
        return "00:00:00: mouse explores\n00:00:01: mouse sniffs"

    cancelled = describe_video_behavior_headless(
        video_path=video_path,
        mode="timeline",
        step_seconds=1,
        batch_size=2,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        cancel_event=cancel_event,
        provider_fn=_cancel_after_first_batch,
    )
    assert cancelled["ok"] is False
    assert cancelled["cancelled"] is True
    assert cancelled["partial"] is True
    assert cancelled["described_points"] == 2
    assert Path(cancelled["sidecar_json"]).exists()

    # Corrupt frame tolerance in summary mode: one bad frame does not abort the run.
    orig_load_frame = CV2Video.load_frame

    def _fail_first_frame(self, idx: int):
        if int(idx) == 0:
            raise RuntimeError("corrupt keyframe")
        return orig_load_frame(self, idx)

    monkeypatch.setattr(CV2Video, "load_frame", _fail_first_frame)
    summary_progress: list[dict] = []
    summary = describe_video_behavior_headless(
        video_path=video_path,
        mode="summary",
        sample_count=3,
        provider="openai",
        model="gpt-4o-mini",
        settings={},
        provider_fn=lambda **_kw: "Mouse moves across arena.",
        on_progress=summary_progress.append,
    )
    assert summary["ok"] is True
    assert 0 not in summary["sampled_frames"]
    assert len(summary["sampled_frames"]) == 2
    assert [e["stage"] for e in summary_progress] == [
        "decoding_frames",
        "model_request",
        "complete",
    ]


def test_behavior_describe_widget_ignores_stale_run_id_signals(tmp_path: Path) -> None:
    _ensure_qapp()
    from qtpy import QtWidgets
    from annolid.gui.widgets.behavior_describe_widget import BehaviorDescribeWidget

    class _DummyCaption(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.text_edit = QtWidgets.QPlainTextEdit(self)
            self._allow_empty_caption = False
            self.statuses: list[tuple[str, str]] = []

        def create_button(self, **_kw) -> QtWidgets.QPushButton:
            return QtWidgets.QPushButton(self)

        def set_caption(self, text: str, **_kw) -> None:
            self.text_edit.setPlainText(str(text or ""))

        def show_status(self, msg: str, *, level: str = "info", **_kw) -> None:
            self.statuses.append((msg, level))

        def clear_status(self) -> None:
            self.statuses.append(("", "clear"))

    caption = _DummyCaption()
    widget = BehaviorDescribeWidget(caption)
    try:
        video_path = tmp_path / "trial.mp4"
        video_path.write_bytes(b"")
        widget.set_video_context(str(video_path), fps=10.0, num_frames=30)

        # Simulate Run #2 now active while Run #1 emits stale signals.
        widget._active_run_id = 2
        widget._active_task = object()
        widget._button.setEnabled(False)
        widget.begin_behavior_stream("Run 2 active")

        widget.append_behavior_stream_chunk_for_run(1, "STALE CHUNK")
        widget.set_status_label_for_run(1, "STALE LABEL")
        widget.on_behavior_cancelled_for_run(1)
        widget.update_behavior_status_for_run(1, "STALE ERROR", True)
        widget.finish_behavior_run_for_run(1)

        assert widget._active_task is not None
        assert widget._button.isEnabled() is False
        assert "STALE" not in caption.text_edit.toPlainText()
        assert widget._label.text() != "STALE LABEL"

        # Matching Run #2 signals take effect normally!
        widget.append_behavior_stream_chunk_for_run(2, "Fresh description")
        assert caption.text_edit.toPlainText() == "Fresh description"
        widget.update_behavior_status_for_run(2, "Fresh final description", False)
        assert widget._active_task is None
        assert widget._button.isEnabled() is True
        assert caption.text_edit.toPlainText() == "Fresh final description"
    finally:
        caption.deleteLater()


def test_behavior_timeline_task_rate_limit_pause_and_single_frame_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _ensure_qapp()
    from qtpy import QtCore, QtWidgets
    from annolid.gui.widgets.behavior_describe_widget import (
        BehaviorDescribeWidget,
        BehaviorTimelineTask,
    )

    video_path = _write_test_video(tmp_path / "mouse_task.avi", num_frames=30, fps=10.0)

    class _DummyCaption(QtWidgets.QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.text_edit = QtWidgets.QPlainTextEdit(self)
            self._allow_empty_caption = False
            self.statuses: list[tuple[str, str]] = []

        def create_button(self, **_kw) -> QtWidgets.QPushButton:
            return QtWidgets.QPushButton(self)

        def set_caption(self, text: str, **_kw) -> None:
            self.text_edit.setPlainText(str(text or ""))

        def show_status(self, msg: str, *, level: str = "info", **_kw) -> None:
            self.statuses.append((msg, level))

        def clear_status(self) -> None:
            self.statuses.append(("", "clear"))

    caption = _DummyCaption()
    widget = BehaviorDescribeWidget(caption)
    try:
        widget.set_video_context(str(video_path), fps=10.0, num_frames=30)
        widget._active_run_id = 1
        widget._active_task = object()
        widget._button.setEnabled(False)

        calls = [0]

        def _prose_then_429(**_kw):
            calls[0] += 1
            if calls[0] == 1:
                # Single-frame batch returning prose without timestamp prefix
                return "Mouse walks along edge."
            raise RuntimeError("HTTP 429 rate limit exceeded")

        monkeypatch.setattr(
            "annolid.gui.widgets.behavior_describe_widget.describe_behavior_frames_with_provider",
            _prose_then_429,
        )

        task = BehaviorTimelineTask(
            video_path=str(video_path),
            fps=10.0,
            total_frames=30,
            start_time=QtCore.QTime(0, 0, 0),
            end_time=QtCore.QTime(0, 0, 2),
            step_seconds=1,
            batch_size=1,
            widget=widget,
            base_prompt="Describe",
            model="gpt-4o-mini",
            provider="openai",
            settings={},
            run_id=1,
            sleep_fn=lambda _ev, _secs: False,
            max_rate_limit_retries=1,
        )
        task.run()
        app.processEvents()

        assert widget._active_task is None
        assert widget._button.isEnabled() is True
        assert "00:00:00" in widget._timeline_points_by_timestamp
        assert (
            widget._timeline_points_by_timestamp["00:00:00"]["description"]
            == "Mouse walks along edge."
        )
        assert any(
            "Paused after provider rate limit" in msg and level == "error"
            for msg, level in caption.statuses
        )
    finally:
        caption.deleteLater()


def test_ai_chat_behavior_describe_live_progress_and_partial_cancel() -> None:
    from annolid.gui.widgets.ai_chat_widget import AIChatWidget

    status_messages: list[str] = []
    progress_updates: list[dict] = []
    applied_payloads: list[dict] = []
    action_results: list[tuple[str, dict]] = []

    widget = AIChatWidget.__new__(AIChatWidget)
    widget.status_label = SimpleNamespace(setText=status_messages.append)
    widget._set_behavior_progress_ui = lambda **kw: progress_updates.append(kw)
    widget._set_bot_action_result = lambda action, res: action_results.append(
        (action, res)
    )
    widget.bot_apply_behavior_description_json = lambda raw: applied_payloads.append(
        json.loads(raw)
    )

    AIChatWidget._on_behavior_describe_progress(widget, 45)
    assert progress_updates[-1] == {"visible": True, "percent": 45}

    AIChatWidget._on_behavior_describe_preview(
        widget,
        {
            "stage": "batch_complete",
            "percent": 50,
            "processed_points": 2,
            "total_points": 4,
            "latest_point": {"timestamp": "00:00:01", "description": "walking"},
        },
    )
    assert progress_updates[-1]["text"] == "Timeline 2/4 (00:00:01)"
    assert "Described 2/4 timeline point(s) (50%)." in status_messages[-1]

    AIChatWidget._on_behavior_describe_finished(
        widget,
        {
            "ok": False,
            "cancelled": True,
            "partial": True,
            "mode": "timeline",
            "points": [{"frame": 0, "timestamp": "00:00:00", "description": "walking"}],
        },
    )
    assert progress_updates[-1] == {"visible": False}
    assert len(applied_payloads) == 1
    assert applied_payloads[0]["final"] is False
    assert "saved 1 point(s)" in status_messages[-1]


def test_themes_and_dialogs_render_cleanly_in_light_and_dark_palettes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _ensure_qapp()
    from qtpy import QtCore, QtGui, QtWidgets
    from annolid.gui.widgets.ai_chat_theme import build_chat_widget_stylesheet
    from annolid.gui.widgets.behavior_segment_dialog import BehaviorSegmentDialog
    from annolid.gui.widgets.behavior_slash_dialog import BehaviorSlashDialog

    # 1. Chat theme stylesheet styles both QPushButton#stopButton and behavior progress UI.
    for is_dark in (False, True):
        qss = build_chat_widget_stylesheet(is_dark)
        assert "QPushButton#stopButton" in qss
        assert "QFrame#behaviorProgressBarFrame" in qss
        assert "QProgressBar#behaviorProgressBar" in qss
        assert "QProgressBar#behaviorProgressBar::chunk" in qss

    # 2. Simulate a smaller 1280x720 display to verify dialog height clamping.
    class _SmallScreen:
        def availableGeometry(self) -> QtCore.QRect:
            return QtCore.QRect(0, 0, 1280, 720)

    monkeypatch.setattr(
        QtWidgets.QWidget, "screen", lambda _self: _SmallScreen(), raising=False
    )

    dark_palette = QtGui.QPalette()
    dark_palette.setColor(QtGui.QPalette.Window, QtGui.QColor("#111317"))
    light_palette = QtGui.QPalette()
    light_palette.setColor(QtGui.QPalette.Window, QtGui.QColor("#ffffff"))

    seg_dialog = BehaviorSegmentDialog(
        parent=None,
        start_time=QtCore.QTime(0, 0, 0),
        end_time=QtCore.QTime(0, 0, 5),
        notes="assay",
        prompt_text="",
        video_fps=10.0,
        total_frames=50,
        provider_name="nvidia",
        model_name="moonshotai/kimi-k2.5",
    )
    slash_video = tmp_path / "assay.mp4"
    slash_video.write_bytes(b"fake")
    slash_dialog = BehaviorSlashDialog(
        None,
        video_path=str(slash_video),
        labels=["walk"],
        providers=["nvidia"],
        provider_models={"nvidia": ["moonshotai/kimi-k2.5"]},
        selected_provider="nvidia",
        selected_model="moonshotai/kimi-k2.5",
        task_mode="describe_timeline",
    )
    try:
        # Clamped to <= 720 - 80 = 640px height on a 720p display.
        assert seg_dialog.height() <= 640
        assert slash_dialog.height() <= 640

        # Dynamic palette switching updates contrast colors on both dialogs!
        for dlg, warn_lbl, subtle_lbl in (
            (
                seg_dialog,
                seg_dialog.model_info_label,
                seg_dialog._timeline_estimate_label,
            ),
            (
                slash_dialog,
                slash_dialog.vision_warning_label,
                slash_dialog.helper_label,
            ),
        ):
            dlg.setPalette(dark_palette)
            dlg._apply_palette_styles()
            assert "#fbbf24" in warn_lbl.styleSheet()
            assert "#94a3b8" in subtle_lbl.styleSheet()

            dlg.setPalette(light_palette)
            dlg._apply_palette_styles()
            assert "#b45309" in warn_lbl.styleSheet()
            assert "#475569" in subtle_lbl.styleSheet()

            dlg.show()
            app.processEvents()
            pixmap = dlg.grab()
            assert not pixmap.isNull()
            assert pixmap.width() >= 480
            assert pixmap.height() >= 400
            dlg.hide()

        # 3. Verify real AIChatWidget behavior progress bar renders cleanly when toggled.
        from annolid.gui.widgets.ai_chat_widget import AIChatWidget
        from annolid.gui.widgets.provider_registry import ProviderRegistry
        from annolid.services import chat_session as chat_session_mod
        from annolid.utils import llm_settings as llm_settings_mod

        fake_home = tmp_path / "home"
        fake_home.mkdir(parents=True, exist_ok=True)
        fake_settings_dir = fake_home / ".annolid"
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("ANNOLID_WORKSPACE", str(tmp_path / "workspace"))
        monkeypatch.setattr(llm_settings_mod, "_SETTINGS_DIR", fake_settings_dir)
        monkeypatch.setattr(
            llm_settings_mod, "_SETTINGS_FILE", fake_settings_dir / "llm_settings.json"
        )
        monkeypatch.setattr(
            llm_settings_mod, "_GLOBAL_DOTENV_FILE", fake_settings_dir / ".env"
        )
        monkeypatch.setattr(chat_session_mod, "_SESSION_STORE", None)
        monkeypatch.setattr(ProviderRegistry, "_fetch_ollama_models", lambda _self: [])
        monkeypatch.setattr(AIChatWidget, "_refresh_header_chips", lambda _s: None)
        monkeypatch.setattr(
            AIChatWidget, "_load_quick_actions_from_settings", lambda _s: None
        )
        chat = AIChatWidget()
        try:
            chat.resize(460, 620)
            chat.show()
            app.processEvents()
            assert chat.behavior_progress_widget.isVisible() is False
            assert chat.behavior_progress_bar.objectName() == "behaviorProgressBar"
            assert chat.behavior_stop_button.objectName() == "stopButton"

            chat._set_behavior_progress_ui(
                visible=True, percent=55, text="Timeline 2/4 (00:00:01)"
            )
            app.processEvents()
            assert chat.behavior_progress_widget.isVisible() is True
            assert chat.behavior_progress_bar.value() == 55
            assert chat.behavior_progress_widget.height() > 0
            assert chat.behavior_stop_button.width() > 0
            chat_pixmap = chat.grab()
            assert not chat_pixmap.isNull()
            assert chat_pixmap.width() >= 400
            assert chat_pixmap.height() >= 400

            chat._set_behavior_progress_ui(visible=False)
            app.processEvents()
            assert chat.behavior_progress_widget.isVisible() is False
            chat.hide()
        finally:
            chat.close()
            chat.deleteLater()
    finally:
        seg_dialog.deleteLater()
        slash_dialog.deleteLater()
