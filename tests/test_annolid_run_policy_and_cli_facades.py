"""Tests for extracted ``annolid_run`` policy, CLI facade parity, and YOLO/Canvas mixins."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ANNOLID_DISABLE_BOT_AUTOSTART", "1")


def test_annolid_run_policy_classifies_mutating_and_readonly_commands() -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool
    from annolid.core.agent.tools.annolid_run_policy import (
        AnnolidRunPolicyMixin,
        extract_positional_args,
        has_help_flag,
        is_mutating_argv,
    )
    from annolid.core.agent.tools.annolid_run_sandbox import AnnolidRunSandboxMixin

    assert issubclass(AnnolidRunTool, AnnolidRunPolicyMixin)
    assert issubclass(AnnolidRunTool, AnnolidRunSandboxMixin)

    # Pure help invocations are read-only; help combined with extra flags is NOT.
    assert has_help_flag(["--help"]) is True
    assert has_help_flag(["train", "yolo", "--help-model"]) is True
    assert has_help_flag(["--out-dir", "/tmp/out", "--help"]) is False
    assert is_mutating_argv(["--help"]) is False
    assert is_mutating_argv(["predict", "--out-dir", "/tmp/out", "--help"]) is True

    # Read-only allowlist vs mutating flags / fail-closed unknown subcommands.
    assert is_mutating_argv(["agent-status"]) is False
    assert is_mutating_argv(["dinov3-models", "--list"]) is False
    assert is_mutating_argv(["dinov3-models"]) is True
    assert is_mutating_argv(["gap-report", "clip.csv", "--no-write-reports"]) is False
    assert is_mutating_argv(["gap-report", "clip.csv"]) is True
    assert is_mutating_argv(["unknown-future-subcommand"]) is True
    assert extract_positional_args(["--workspace", "/tmp/ws", "agent", "status"]) == [
        "agent",
        "status",
    ]


def test_behavior_ops_facade_reexports_all_submodules_identically() -> None:
    from annolid.engine.cli_commands import (
        behavior_ethogram_ops,
        behavior_ops,
        classic_and_vlm_ops,
        pose_ops,
        tracking_analytics_ops,
    )

    assert behavior_ops.__all__ == sorted(behavior_ops.__all__)
    for submod in (
        behavior_ethogram_ops,
        tracking_analytics_ops,
        pose_ops,
        classic_and_vlm_ops,
    ):
        assert submod.__all__ == sorted(submod.__all__)
        for name in submod.__all__:
            assert name in behavior_ops.__all__, (
                f"behavior_ops.__all__ missing {name!r} from {submod.__name__}"
            )
            assert getattr(behavior_ops, name) is getattr(submod, name)


def test_parsers_tracking_pose_facade_registers_all_subcommand_groups() -> None:
    from annolid.engine.cli_commands import (
        parsers_body_parts,
        parsers_pose,
        parsers_tracking,
        parsers_tracking_pose,
    )

    for submod in (
        parsers_tracking,
        parsers_body_parts,
        parsers_pose,
        parsers_tracking_pose,
    ):
        assert submod.__all__ == sorted(submod.__all__)

    parser = argparse.ArgumentParser(prog="annolid-run")
    sub = parser.add_subparsers(dest="command")
    registered: list[str] = []

    def _resolve(name: str):
        registered.append(name)
        return lambda _args: 0

    parsers_tracking_pose.register_tracking_pose_subparsers(
        sub, resolve_handler=_resolve
    )
    choices = set(sub.choices.keys())
    # Spot-check subcommands from each extracted parser module:
    assert {"kinematics", "zone-analysis", "track-qc", "track-bgsub"} <= choices
    assert {
        "segment-body-parts",
        "register-mouse-parts",
        "vlm-keypoint-draft",
    } <= choices
    assert {"eval-pose", "filter-pose", "benchmark-pose", "triangulate-3d"} <= choices
    assert registered


def test_yolos_mixins_and_cv2_bounds_and_video_sink(tmp_path: Path) -> None:
    from annolid.segmentation.yolo_result_extractors import YoloResultExtractionMixin
    from annolid.segmentation.yolo_video_runner import (
        YoloVideoRunnerMixin,
        _AnnotatedVideoSink,
        _resolve_cv2_video_bounds,
    )
    from annolid.segmentation.yolos import InferenceProcessor

    assert issubclass(InferenceProcessor, YoloVideoRunnerMixin)
    assert issubclass(InferenceProcessor, YoloResultExtractionMixin)

    fake_cv2 = SimpleNamespace(
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FRAME_COUNT=7,
        CAP_PROP_FPS=5,
        CAP_PROP_FOURCC=6,
    )
    fake_cap = SimpleNamespace(
        get=lambda prop: {3: 320, 4: 240, 7: 100, 5: 25.0, 6: 0}[prop]
    )
    total_frames, start, end, step, total_steps, out_fps = _resolve_cv2_video_bounds(
        fake_cap,
        "clip.mp4",
        start_frame=10,
        end_frame=49,
        step=2,
        cv2_module=fake_cv2,
    )
    assert (total_frames, start, end, step, total_steps) == (100, 10, 49, 2, 20)
    assert out_fps == 12.5

    # _AnnotatedVideoSink cleans up temp files cleanly if VideoWriter fails to open.
    class _FailingWriter:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    sink_cv2 = SimpleNamespace(
        VideoWriter_fourcc=lambda *_c: 0,
        VideoWriter=lambda *_a, **_kw: _FailingWriter(),
    )
    finalized: list[tuple[bool, bool]] = []
    owner = SimpleNamespace(
        _render_annotated_frame=lambda frame, _res: frame,
        _finalize_annotated_video=lambda _w,
        _tmp,
        _out,
        *,
        completed_cleanly,
        stopped: finalized.append((completed_cleanly, stopped)),
    )
    out_mp4 = tmp_path / "annotated.mp4"
    sink = _AnnotatedVideoSink(owner, out_mp4, out_fps=15.0, cv2_module=sink_cv2)
    sink.write(np.zeros((16, 16, 3), dtype=np.uint8), None)
    assert sink.writer is None
    assert sink.tmp_video_path is None
    assert list(tmp_path.glob(".*")) == []
    sink.finalize(completed_cleanly=True, stopped=False)
    assert finalized == [(True, False)]


def test_canvas_ai_prompt_mixins_preserve_live_anchored_worker_registry() -> None:
    from annolid.gui.widgets import (
        canvas as canvas_mod,
        canvas_ai_async_jobs,
        canvas_ai_prompts,
        canvas_sam_and_similarity,
    )

    assert issubclass(
        canvas_ai_prompts.CanvasAiPromptMixin,
        canvas_ai_async_jobs.CanvasAiAsyncJobMixin,
    )
    assert issubclass(
        canvas_ai_prompts.CanvasAiPromptMixin,
        canvas_sam_and_similarity.CanvasSamAndSimilarityMixin,
    )
    assert issubclass(canvas_mod.Canvas, canvas_ai_prompts.CanvasAiPromptMixin)
    assert canvas_mod._ANCHORED_QT_WORKERS is canvas_ai_prompts._ANCHORED_QT_WORKERS
    assert (
        canvas_ai_prompts._ANCHORED_QT_WORKERS
        is canvas_ai_async_jobs._ANCHORED_QT_WORKERS
    )
    assert (
        canvas_mod.TextPromptComputationResult
        is canvas_ai_async_jobs.TextPromptComputationResult
    )
