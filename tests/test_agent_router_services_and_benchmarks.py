"""Tests for agent command routing, swarm callbacks, decomposed services, markdown parsers, CLI registrars, and benchmark figure helpers."""

from __future__ import annotations
import asyncio
import json
from pathlib import Path
import subprocess
import pytest
from annolid.core.agent.gui_backend import router as gui_router
from annolid.core.agent.tools import common as tool_common
from annolid.core.agent.tools import function_video
from annolid.gui import flybody_support


def test_function_video_uses_canonical_common_path_guards(tmp_path: Path) -> None:
    assert function_video._resolve_read_path is tool_common._resolve_read_path
    assert function_video._resolve_write_path is tool_common._resolve_write_path
    assert (
        function_video._normalize_allowed_read_roots
        is tool_common._normalize_allowed_read_roots
    )

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"")
    allowed = tmp_path / "workspace"
    allowed.mkdir()
    with pytest.raises(PermissionError, match="outside allowed read roots"):
        function_video._resolve_read_path(str(outside), allowed_dir=allowed)


def test_probe_flybody_runtime_handles_timeout_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_python = tmp_path / "python"
    fake_python.write_text("", encoding="utf-8")
    flybody_support._PROBE_CACHE.clear()

    seen_timeout: list[float | None] = []

    def _timeout_run(cmd, **kwargs):
        seen_timeout.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1.0))

    monkeypatch.setattr(flybody_support.subprocess, "run", _timeout_run)

    result = flybody_support.probe_flybody_runtime(fake_python, timeout=2.5)
    assert seen_timeout == [2.5]
    assert result["ready"] is False
    assert result["returncode"] == -1
    assert "timed out" in str(result.get("stderr", "")).lower()


def test_swarm_progress_callback_binds_agent_name_per_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.core.agent.swarm import SwarmAgent, SwarmManager
    from annolid.gui.widgets import threejs_viewer_server as srv

    recorded_callbacks: list = []
    visualizer_events: list[tuple[str, str]] = []

    def _fake_update_node(node_id: str, status: str, task: str, **kwargs):
        _ = (status, kwargs)
        visualizer_events.append((node_id, task))

    class _FakeLoop:
        async def run(self, prompt, *, on_progress=None, **kwargs):
            _ = (prompt, kwargs)
            if on_progress is not None:
                recorded_callbacks.append(on_progress)

            class _Res:
                content = "step done"

            return _Res()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(srv, "update_swarm_node", _fake_update_node)
    manager = SwarmManager()
    manager.register_agent(
        SwarmAgent(
            name="Planner",
            role="planner",
            system_prompt="plan",
            loop_factory=lambda: _FakeLoop(),
        )
    )
    manager.register_agent(
        SwarmAgent(
            name="Reviewer",
            role="reviewer",
            system_prompt="review",
            loop_factory=lambda: _FakeLoop(),
        )
    )

    asyncio.run(manager.run_swarm("Check progress binding", max_turns=1))
    assert len(recorded_callbacks) == 2

    # Invoke the first agent's callback AFTER the loop has already moved to Reviewer.
    visualizer_events.clear()
    recorded_callbacks[0]("late progress tick")
    assert visualizer_events
    assert visualizer_events[0][0] == "planner"


def test_router_dispatch_registry_handles_empty_and_unknown_commands() -> None:
    noop = lambda *a, **kw: {"ok": True}  # noqa: E731
    kwargs = {
        k: noop
        for k in (
            "open_video",
            "describe_image",
            "open_url",
            "open_in_browser",
            "open_threejs",
            "open_threejs_example",
            "open_pdf",
            "pdf_summarize",
            "set_frame",
            "track_next_frames",
            "segment_track_video",
            "label_behavior_segments",
            "process_video_behaviors",
            "score_aggression_bouts",
            "sam3_agent_video_track",
            "correct_tracking_ndjson",
            "behavior_catalog",
            "start_realtime_stream",
            "stop_realtime_stream",
            "get_realtime_status",
            "list_realtime_models",
            "list_realtime_logs",
            "git_status",
            "git_diff",
            "git_log",
            "github_pr_status",
            "github_pr_checks",
            "list_logs",
            "open_log_folder",
            "remove_log_folder",
            "list_log_files",
            "read_log_file",
            "search_logs",
            "check_stream_source",
            "list_pdfs",
            "clawhub_search_skills",
            "clawhub_install_skill",
            "set_chat_model",
            "rename_file",
            "list_citations",
            "verify_citations",
            "add_citation_raw",
            "save_citation",
            "generate_annolid_tutorial",
            "automation_schedule",
            "cron",
            "list_dir",
            "read_file",
            "exec_command",
            "annolid_run",
            "exec_start",
            "exec_process",
        )
    }
    assert len(gui_router._COMMAND_DISPATCH) == 75
    assert {
        "doctor_slash",
        "compact_slash",
        "diff_slash",
        "materialize_slash",
        "merge_slash",
        "snapshot_slash",
        "split_slash",
        "remember_slash",
        "memory_slash",
        "think_slash",
        "approve_slash",
        "routine_slash",
        "swarm_slash",
    }.issubset(gui_router._COMMAND_DISPATCH)
    assert asyncio.run(gui_router.execute_direct_gui_command({}, **kwargs)) == {
        "message": "",
        "payload": {},
    }
    assert (
        asyncio.run(
            gui_router.execute_direct_gui_command(
                {"name": "nonexistent_cmd", "args": {}}, **kwargs
            )
        )
        == ""
    )


def test_open_or_start_file_passes_explicit_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.utils import files as files_mod

    target = tmp_path / "sample.txt"
    target.write_text("hi", encoding="utf-8")
    recorded: list[tuple[tuple, dict]] = []

    def _fake_run(cmd, **kwargs):
        recorded.append((tuple(cmd), dict(kwargs)))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(files_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(files_mod.subprocess, "run", _fake_run)

    files_mod.open_or_start_file(target, timeout=7.5)
    assert len(recorded) == 1
    cmd, kwargs = recorded[0]
    assert cmd[0] == "open"
    assert cmd[1] == str(target.resolve())
    assert kwargs["timeout"] == 7.5
    assert kwargs["check"] is False


def test_behavior_labeling_service_helpers(tmp_path: Path) -> None:
    from annolid.services.behavior_labeling import (
        build_behavior_label_action_payload,
        build_uniform_intervals,
        filter_resumed_intervals,
        is_placeholder_behavior_label,
        normalize_committed_behavior_prediction,
        save_behavior_segment_labeling_log,
        save_behavior_timestamps_csv,
        select_label_by_motion_affinity,
    )

    assert is_placeholder_behavior_label("behavior_1") is True
    assert is_placeholder_behavior_label("grooming") is False

    intervals = build_uniform_intervals(total_frames=65, segment_frames=30)
    assert intervals == [
        {"start_frame": 0, "end_frame": 29, "subject": None, "seed_behavior": None},
        {"start_frame": 30, "end_frame": 59, "subject": None, "seed_behavior": None},
        {"start_frame": 60, "end_frame": 64, "subject": None, "seed_behavior": None},
    ]

    remaining, resumed_preds, resumed_skipped = filter_resumed_intervals(
        intervals,
        resumed_predictions=[
            {"start_frame": 0, "end_frame": 29, "label": "walking", "subject": "Agent"}
        ],
        resumed_skipped_predictions=[
            {
                "start_frame": 30,
                "end_frame": 59,
                "label": "no_behavior",
                "subject": "Agent",
            }
        ],
        default_subject="Agent",
    )
    assert remaining == [
        {"start_frame": 60, "end_frame": 64, "subject": None, "seed_behavior": None}
    ]
    assert len(resumed_preds) == 1
    assert len(resumed_skipped) == 1

    assert (
        select_label_by_motion_affinity(
            labels=["resting", "running"], motion_score=12.0
        )
        == "running"
    )
    assert (
        select_label_by_motion_affinity(labels=["resting", "running"], motion_score=0.5)
        == "resting"
    )

    norm = normalize_committed_behavior_prediction(
        {
            "start_frame": 10,
            "end_frame": 25,
            "label": "grooming",
            "confidence": 0.92,
            "description": "Mouse grooms face.",
        },
        resolved_subject="resident",
    )
    assert norm["subject"] == "resident"
    assert norm["classification"] == "grooming"

    class _FakeBehaviorController:
        def export_rows(self, *, timestamp_fallback):
            _ = timestamp_fallback
            return [[0.333, 0.333, "resident", "grooming", "start"]]

    video = tmp_path / "trial.mp4"
    csv_res = save_behavior_timestamps_csv(
        str(video),
        _FakeBehaviorController(),
        timestamp_estimator=lambda frame: float(frame) / 30.0,
    )
    assert csv_res["ok"] is True
    assert Path(csv_res["path"]).is_file()

    log_res = save_behavior_segment_labeling_log(
        str(video),
        mode="uniform",
        labels_used=["grooming"],
        segment_frames=30,
        segment_seconds=1.0,
        sample_frames_per_segment=4,
        evaluated_segments=3,
        skipped_segments=0,
        predictions=[norm],
        skipped_predictions=[],
    )
    assert log_res["ok"] is True
    assert Path(log_res["path"]).is_file()

    payload = build_behavior_label_action_payload(
        {
            "mode": "uniform",
            "evaluated_segments": 3,
            "predictions": [norm],
            "skipped_segments": 1,
            "resumed_segments": 1,
            "segment_frames": 30,
            "segment_seconds": 1.0,
            "sample_frames_per_segment": 4,
            "labels": ["grooming"],
        },
        queued=False,
        in_progress=False,
        timestamp_result=csv_res,
        behavior_log_result=log_res,
    )
    assert payload["ok"] is True
    assert payload["labeled_segments"] == 1
    assert payload["remaining_segments"] == 2


def test_body_parts_pipeline_pure_helpers() -> None:
    from annolid.segmentation.body_parts_pipeline import (
        plan_bidirectional_sweeps,
        preserve_and_merge_existing_shapes,
        strip_atlas_keypoints_from_payload,
    )

    payload = {
        "shapes": [
            {
                "label": "mouse",
                "shape_type": "polygon",
                "points": [[0, 0], [5, 0], [5, 5]],
            },
            {
                "label": "nose",
                "shape_type": "point",
                "points": [[2, 2]],
                "description": "Mouse3DAtlasKeypoint",
            },
        ]
    }
    stripped = strip_atlas_keypoints_from_payload(payload)
    assert [s["label"] for s in stripped["shapes"]] == ["mouse"]
    # Original payload must remain unmutated
    assert len(payload["shapes"]) == 2

    sweeps = plan_bidirectional_sweeps(
        [0, 1, 2, 3, 4], seed_snapshots={2: {}}, polarity_anchor_frame=None
    )
    assert sweeps == [(2, [2, 3, 4]), (2, [1, 0])]

    kept = preserve_and_merge_existing_shapes(
        payload["shapes"],
        has_png=False,
        emit_estimated_keypoints=True,
        s_parts={},
        p_gids={},
        split_sources_set=set(),
        rec_parents_list=[],
        resolved_polys={},
        resolved_gids={},
    )
    assert [s["label"] for s in kept] == ["mouse"]


def test_new_helper_modules_have_sorted_all_and_lean_imports() -> None:
    import ast

    from annolid.segmentation import body_parts_pipeline
    from annolid.services import behavior_labeling, frame_selection_scoring

    for mod in (behavior_labeling, frame_selection_scoring, body_parts_pipeline):
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
        assert all_names is not None and all_names == sorted(all_names)
        assert list(mod.__all__) == all_names
        for sym in all_names:
            assert hasattr(mod, sym)


def test_direct_command_router_typed_contract_and_legacy_compat() -> None:
    import asyncio

    from annolid.core.agent.gui_backend import (
        DirectCommandHandlers,
        DirectCommandResult,
        dispatch_direct_gui_command,
        execute_direct_gui_command,
    )
    from annolid.services import chat_widget_bridge

    assert chat_widget_bridge.DirectCommandHandlers is DirectCommandHandlers
    assert chat_widget_bridge.DirectCommandResult is DirectCommandResult

    # Result normalization covers DirectCommandResult, dict, and plain string returns.
    res_obj = DirectCommandResult(message="done", payload={"frame": 42})
    assert DirectCommandResult.from_raw(res_obj) is res_obj
    assert res_obj.to_dict() == {"message": "done", "payload": {"frame": 42}}
    assert DirectCommandResult.from_raw({"message": "ok", "payload": {"a": 1}}) == (
        DirectCommandResult(message="ok", payload={"a": 1})
    )
    assert DirectCommandResult.from_raw("plain text") == DirectCommandResult(
        message="plain text", payload={}
    )

    seen: list[int] = []

    def _set_frame(frame: int) -> dict[str, object]:
        seen.append(int(frame))
        return {"ok": True, "frame_index": int(frame)}

    handlers = DirectCommandHandlers(set_frame=_set_frame)
    assert handlers["set_frame"] is not None
    assert "open_video" in handlers.as_mapping()

    dispatched = asyncio.run(
        dispatch_direct_gui_command(
            {"name": "set_frame", "args": {"frame_index": 12}},
            handlers,
        )
    )
    assert isinstance(dispatched, DirectCommandResult)
    assert seen == [12]
    assert "12" in dispatched.message

    bridge_dispatched = asyncio.run(
        chat_widget_bridge.dispatch_chat_direct_gui_command(
            prompt="go to frame 19",
            parse_direct_gui_command=lambda _p: {
                "name": "set_frame",
                "args": {"frame_index": 19},
            },
            handlers=handlers,
        )
    )
    assert isinstance(bridge_dispatched, DirectCommandResult)
    assert seen == [12, 19]
    assert "19" in bridge_dispatched.message

    # Legacy execute_direct_gui_command merges additive handlers with kwargs override.
    override_seen: list[int] = []

    def _override_set_frame(frame: int) -> dict[str, object]:
        override_seen.append(int(frame))
        return {"ok": True, "frame_index": int(frame)}

    raw_reply = asyncio.run(
        execute_direct_gui_command(
            {"name": "set_frame", "args": {"frame_index": 7}},
            handlers=handlers,
            set_frame=_override_set_frame,
        )
    )
    assert override_seen == [7]
    assert "7" in str(raw_reply)


def test_services_chat_subpackage_and_large_image_deprecation() -> None:
    import ast

    import annolid.large_image as large_image_shim
    from annolid.services import (
        chat as chat_pkg,
        chat_arxiv,
        chat_bus,
        chat_citations,
        chat_controls,
        chat_filesystem,
        chat_realtime,
        chat_shape_files,
        chat_shapes,
        chat_tracking_correction,
    )
    from annolid.services.chat import tools as chat_tools

    # tools.__all__ must be a sorted literal list matching exported symbols.
    tools_path = Path(chat_tools.__file__)
    tree = ast.parse(tools_path.read_text(encoding="utf-8"), filename=str(tools_path))
    literal_all = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    literal_all = [elt.value for elt in node.value.elts]
    assert literal_all is not None and literal_all == sorted(literal_all)
    assert list(chat_tools.__all__) == literal_all

    # Legacy thin shims preserve exact object identity with annolid.services.chat.tools.
    assert chat_filesystem.rename_file_tool is chat_tools.rename_file_tool
    assert chat_shapes.list_shapes_tool is chat_tools.list_shapes_tool
    assert (
        chat_shape_files.list_shapes_in_annotation_tool
        is chat_tools.list_shapes_in_annotation_tool
    )
    assert chat_arxiv.arxiv_search_tool is chat_tools.arxiv_search_tool
    assert chat_bus.MessageBus is chat_tools.MessageBus
    assert (
        chat_tracking_correction.correct_chat_tracking_ndjson_tool
        is chat_tools.correct_chat_tracking_ndjson_tool
    )
    assert (
        chat_controls.select_annotation_model_tool
        is chat_tools.select_annotation_model_tool
    )
    assert chat_citations.list_citations_tool is chat_tools.list_citations_tool
    assert (
        chat_realtime.start_realtime_stream_tool
        is chat_tools.start_realtime_stream_tool
    )

    # Lazy package namespace exposes both consolidated tools and sibling facades,
    # caching resolved submodules in module globals.
    assert chat_pkg.tools is chat_tools
    assert chat_pkg.filesystem is chat_filesystem
    assert chat_pkg.__dict__["tools"] is chat_tools
    assert chat_pkg.__dict__["filesystem"] is chat_filesystem

    # Top-level annolid.services exposes typed direct-command exports lazily.
    import annolid.services as services_pkg
    from annolid.services import chat_widget_bridge

    assert (
        services_pkg.DirectCommandHandlers is chat_widget_bridge.DirectCommandHandlers
    )
    assert services_pkg.DirectCommandResult is chat_widget_bridge.DirectCommandResult
    assert (
        services_pkg.dispatch_chat_direct_gui_command
        is chat_widget_bridge.dispatch_chat_direct_gui_command
    )

    # Deprecated large_image shim documents deprecation while preserving exports.
    assert "Deprecated" in (large_image_shim.__doc__ or "")
    assert hasattr(large_image_shim, "LargeImageDocument")


def test_utils_files_cluster_folders_default_and_dataset_wizard_theme_base() -> None:
    import inspect

    from annolid.gui.widgets.dataset_wizard import (
        SelectFormatPage,
        _TonedLabelsWizardPage,
    )
    from annolid.utils.files import create_cluster_folders

    sig = inspect.signature(create_cluster_folders)
    assert sig.parameters["dest_dir"].default == "/data/video_embeddings"
    assert issubclass(SelectFormatPage, _TonedLabelsWizardPage)
    assert "changeEvent" not in SelectFormatPage.__dict__


def test_direct_command_handlers_mapping_protocol_and_extended_keys() -> None:
    import asyncio
    from collections.abc import Mapping

    from annolid.core.agent.gui_backend import (
        DirectCommandHandlers,
        execute_direct_gui_command as router_execute,
    )
    from annolid.core.agent.gui_backend.direct_commands import (
        execute_direct_gui_command as flow_execute,
    )

    seen: list[int] = []
    handlers = DirectCommandHandlers(
        set_frame=lambda frame: (
            seen.append(int(frame)) or {"ok": True, "frame_index": int(frame)}
        ),
        custom_extension=lambda: {"ok": True},
    )
    assert isinstance(handlers, Mapping)
    assert "set_frame" in handlers
    assert "custom_extension" in handlers
    assert len(handlers) >= 63
    assert dict(handlers)["set_frame"] is handlers["set_frame"]
    assert {**handlers}["custom_extension"] is handlers["custom_extension"]

    # Default router dispatch via direct_commands handles extended keys cleanly
    # without failing on unexpected keyword argument splatting.
    result = asyncio.run(
        flow_execute(
            prompt="go to frame 23",
            parse_direct_gui_command=lambda _p: {
                "name": "set_frame",
                "args": {"frame_index": 23},
            },
            route_direct_gui_command=router_execute,
            handlers=handlers,
        )
    )
    assert seen == [23]
    assert "23" in result["message"]


def test_extracted_service_module_splits_sorted_all_and_parity() -> None:
    import argparse
    import ast
    import importlib

    from annolid.core.agent.gui_backend import commands
    from annolid.engine.cli_commands import arg_helpers
    from annolid.utils import file_downloads, files, frame_files

    module_names = [
        "annolid.engine.cli_commands.arg_helpers",
        "annolid.utils.files",
        "annolid.utils.frame_files",
        "annolid.utils.file_downloads",
        "annolid.core.agent.gui_backend.commands_extractors",
        "annolid.core.agent.gui_backend.commands_system_parsers",
        "annolid.gui.widgets.ai_chat_behavior_helpers",
        "annolid.gui.controllers.depth_sam_proxy_controller",
        "annolid.gui.controllers.csv_conversion_controller",
        "annolid.gui.controllers.behavior_time_budget_controller",
    ]
    for mod_name in module_names:
        mod = importlib.import_module(mod_name)
        mod_path = Path(mod.__file__)
        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        all_names = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        all_names = [elt.value for elt in node.value.elts]
        assert all_names is not None and all_names == sorted(all_names), mod_name
        assert list(mod.__all__) == all_names
        for sym in all_names:
            assert hasattr(mod, sym), f"{mod_name} missing {sym}"

    # Facade identity parity for annolid.utils.files re-exports
    assert files.find_most_recent_file is frame_files.find_most_recent_file
    assert (
        files.find_manual_labeled_json_files
        is frame_files.find_manual_labeled_json_files
    )
    assert files.clone_git_repository is file_downloads.clone_git_repository
    assert files.download_file is file_downloads.download_file

    # arg_helpers smoke test
    parser = argparse.ArgumentParser()
    arg_helpers.add_json_argument(parser)
    arg_helpers.add_fps_argument(parser, default=25.0)
    arg_helpers.add_frame_range_arguments(parser)
    arg_helpers.add_spatial_calibration_arguments(parser, include_timestamps=True)
    ns = parser.parse_args(
        ["--json", "--fps", "30", "--start-frame", "1", "--end-frame", "50"]
    )
    assert ns.json is True
    assert ns.fps == 30.0
    assert ns.start_frame == 1
    assert ns.end_frame == 50

    # commands.py routes both local media/citation and system parsers seamlessly
    assert commands.parse_direct_gui_command("go to frame 42") == {
        "name": "set_frame",
        "args": {"frame_index": 42},
    }
    assert commands.parse_direct_gui_command("git status") == {
        "name": "git_status",
        "args": {"short": True},
    }

    # Verify dino_kpseg/train_phases.py has a sorted literal __all__ via AST
    # (without eagerly importing torch).
    phases_path = (
        Path(__file__).resolve().parents[1]
        / "annolid"
        / "segmentation"
        / "dino_kpseg"
        / "train_phases.py"
    )
    phases_tree = ast.parse(
        phases_path.read_text(encoding="utf-8"), filename=str(phases_path)
    )
    phases_all = None
    for node in phases_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    phases_all = [elt.value for elt in node.value.elts]
    assert phases_all is not None and phases_all == sorted(phases_all)


def test_decomposed_services_and_cli_registrars() -> None:
    import argparse
    import ast

    from annolid.engine.cli_commands.parsers_agent_runtime import (
        register_agent_runtime_subparsers,
    )
    from annolid.engine.cli_commands.parsers_data_io import register_data_io_subparsers
    from annolid.services import fastpose_studio, fastpose_studio_reports
    from annolid.services.unified_reporting_html import _compose_html_report

    # 1. fastpose_studio_reports has sorted literal __all__, lean imports, and
    #    exact identity parity with fastpose_studio re-exports.
    rep_path = Path(fastpose_studio_reports.__file__)
    rep_tree = ast.parse(rep_path.read_text(encoding="utf-8"), filename=str(rep_path))
    literal_all = None
    forbidden_ml = ("torch", "pandas", "matplotlib", "scipy", "onnxruntime")
    for node in rep_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    literal_all = [elt.value for elt in node.value.elts]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_ml)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_ml)
    assert literal_all is not None and literal_all == sorted(literal_all)
    assert list(fastpose_studio_reports.__all__) == literal_all
    for symbol in literal_all:
        assert getattr(fastpose_studio, symbol) is getattr(
            fastpose_studio_reports, symbol
        )

    # 2. Decomposed unified HTML report renders all 9 sections and escapes HTML.
    html_doc = _compose_html_report(
        {
            "title": "Demo <Report>",
            "overall_status": "PASS",
            "status_reasons": ["All checks ok"],
            "source": {
                "input_path": "/tmp/demo",
                "total_frames": 100,
                "fps": 30.0,
                "px_per_cm": 10.0,
            },
            "provenance": {"annolid_version": "test"},
            "arrive_provenance": {
                "checklist": [{"item": "Species", "value": "Mus musculus"}],
                "methods_paragraph": "Tracked with <Annolid>.",
            },
            "sections": {
                "track_qc": {
                    "instances": [
                        {
                            "instance": "mouse_1",
                            "observed_frames": 100,
                            "missing_frames": 0,
                            "coverage_ratio": 1.0,
                            "duplicate_frames": 0,
                            "median_speed_px_per_frame": 1.5,
                            "max_speed_px_per_frame": 4.0,
                        }
                    ],
                    "error_count": 0,
                    "warning_count": 0,
                    "review_queue": [],
                },
                "kinematics": {
                    "instances": [
                        {
                            "instance": "mouse_1",
                            "total_distance_px": 125.0,
                            "total_distance_cm": 12.5,
                            "mean_speed_px_s": 10.0,
                            "mean_speed_cm_s": 1.0,
                        }
                    ],
                },
                "zone_analysis": {
                    "zone_labels": ["center"],
                    "summary_rows": [
                        {
                            "instance": "mouse_1",
                            "frame_count": 100,
                            "pct_time_in_zone__center": 30.0,
                            "entries__center": 2,
                            "time_in_zone_seconds__center": 3.0,
                        }
                    ],
                },
                "body_part_ethogram": {
                    "summary": {"nose_coverage_pct": 95.0},
                },
                "behavior_time_budget": {
                    "rows": [
                        {
                            "subject": "mouse_1",
                            "behavior": "sniff",
                            "occurrences": 2,
                            "total_duration": 4.0,
                            "mean_duration": 2.0,
                            "percent_of_session": 40.0,
                        }
                    ]
                },
                "behavior_qc": {"error_count": 0, "warning_count": 0, "issues": []},
                "tracking_stats": {
                    "rows": [
                        {
                            "video_id": "demo_vid",
                            "manual_frames": 5,
                            "manual_segments": 1,
                        }
                    ]
                },
                "social_hierarchy": {
                    "individuals": [
                        {
                            "rank": 1,
                            "subject": "mouse_1",
                            "elo_rating": 1050.0,
                            "norm_davids_score": 0.8,
                            "wins": 3,
                            "losses": 1,
                        }
                    ]
                },
                "usv_coupling": {
                    "rows": [
                        {
                            "behavior": "sniff",
                            "call_count": 3,
                            "call_rate_hz": 0.75,
                            "enrichment_ratio": 1.4,
                            "mean_peak_freq_khz": 62.5,
                        }
                    ]
                },
            },
        }
    )
    assert "Demo &lt;Report&gt;" in html_doc
    assert "Tracked with &lt;Annolid&gt;." in html_doc
    for expected_heading in (
        "1. Track Quality Control",
        "2. Calibrated Kinematics",
        "3. Spatial Zone",
        "4. Body-Part Ethogram Summary",
        "5. Behavior Time Budget",
        "6. Tracking Telemetry Overview",
        "Social Hierarchy",
        "USV–Behavior Coupling",
        "ARRIVE 2.0 Methods",
    ):
        assert expected_heading in html_doc

    # 3. Decomposed CLI subparser registrars register all expected commands.
    data_parser = argparse.ArgumentParser()
    data_sub = data_parser.add_subparsers(dest="command")
    register_data_io_subparsers(data_sub, resolve_handler=lambda name: lambda _a: name)
    expected_data_cmds = {
        "collect-labels",
        "index-to-yolo",
        "import-deeplabcut-training-data",
        "import-pose",
        "export-pose",
        "extract-frames",
        "extract-outliers",
        "dino-kpseg-embeddings",
        "dino-kpseg-audit",
        "dino-kpseg-split",
        "dino-kpseg-precompute",
    }
    assert expected_data_cmds.issubset(set(data_sub.choices.keys()))

    agent_parser = argparse.ArgumentParser()
    agent_sub = agent_parser.add_subparsers(dest="command")
    register_agent_runtime_subparsers(
        agent_sub, resolve_handler=lambda name: lambda _a: name
    )
    expected_agent_cmds = {
        "agent",
        "agent-behavior",
        "agent-onboard",
        "agent-status",
        "agent-capabilities",
        "agent-skill-pool",
        "agent-meta-learning-status",
        "agent-security-check",
        "agent-secrets-audit",
        "agent-box-auth-url",
        "agent-update",
        "agent-eval",
        "agent-cron-list",
        "agent-cron-run",
    }
    assert expected_agent_cmds.issubset(set(agent_sub.choices.keys()))


def test_ruff_guardrails_enforced_in_pyproject_toml() -> None:
    import tomllib

    pyproject = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
            encoding="utf-8"
        )
    )
    lint_cfg = pyproject["tool"]["ruff"]["lint"]
    selected = set(lint_cfg["select"])
    for rule in ("B002", "B012", "B025", "PIE794", "RUF019", "RUF024", "RUF033"):
        assert rule in selected

    test_ignores = set(lint_cfg["per-file-ignores"].get("tests/**", []))
    assert {"ASYNC110", "B023", "PLW1510"}.isdisjoint(test_ignores)


def test_safe_urlopen_bypasses_env_proxy_by_default_for_loopback_hosts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.utils import safe_http

    seen_trust_env: list[tuple[str, bool]] = []

    class _FakeOpener:
        def __init__(self, trust_env: bool) -> None:
            self._trust_env = trust_env

        def open(self, req, timeout=None):  # noqa: ARG002
            seen_trust_env.append((req.full_url, self._trust_env))
            return "ok"

    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setattr(
        safe_http,
        "_build_safe_opener",
        lambda **kwargs: _FakeOpener(bool(kwargs["trust_env"])),
    )

    for loopback_url in (
        "http://127.0.0.1:6006/data/plugins_listing",
        "http://localhost:6006/data/plugins_listing",
        "http://[::1]:6006/data/plugins_listing",
    ):
        assert (
            safe_http.safe_urlopen(
                loopback_url,
                allow_private=True,
                allow_redirects=False,
            )
            == "ok"
        )

    assert (
        safe_http.safe_urlopen(
            "http://10.0.0.5:8080/status",
            allow_private=True,
            allow_redirects=False,
        )
        == "ok"
    )
    assert (
        safe_http.safe_urlopen(
            "http://127.0.0.1:6006/explicit",
            allow_private=True,
            allow_redirects=False,
            trust_env=True,
        )
        == "ok"
    )

    assert seen_trust_env == [
        ("http://127.0.0.1:6006/data/plugins_listing", False),
        ("http://localhost:6006/data/plugins_listing", False),
        ("http://[::1]:6006/data/plugins_listing", False),
        ("http://10.0.0.5:8080/status", True),
        ("http://127.0.0.1:6006/explicit", True),
    ]


def test_unified_markdown_behavior_parsers_and_benchmark_decomposition(
    tmp_path: Path,
) -> None:
    import argparse
    import ast
    import inspect

    from annolid.engine.cli_commands.parsers_behavior import (
        register_behavior_subparsers,
    )
    from annolid.segmentation import body_part_benchmark, body_part_benchmark_plots
    from annolid.services import unified_reporting, unified_reporting_markdown

    # 1. unified_reporting_markdown has sorted literal __all__, lean imports, and
    #    exact identity parity with unified_reporting re-exports.
    md_path = Path(unified_reporting_markdown.__file__)
    md_tree = ast.parse(md_path.read_text(encoding="utf-8"), filename=str(md_path))
    literal_all = None
    forbidden_ml = ("torch", "pandas", "matplotlib", "scipy", "onnxruntime")
    for node in md_tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__all__":
                    literal_all = [elt.value for elt in node.value.elts]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_ml)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_ml)
    assert literal_all is not None and literal_all == sorted(literal_all)
    assert list(unified_reporting_markdown.__all__) == literal_all
    for symbol in literal_all:
        assert getattr(unified_reporting, symbol) is getattr(
            unified_reporting_markdown, symbol
        )

    payload = {
        "title": "Wave 2 Markdown Smoke",
        "overall_status": "PASS",
        "status_reasons": ["Clean"],
        "source": {
            "input_path": "/tmp/demo",
            "total_frames": 60,
            "fps": 30.0,
            "px_per_cm": 12.0,
        },
        "provenance": {"annolid_version": "test", "generated_at_utc": "2026-01-01"},
        "sections": {
            "track_qc": {
                "instances": [{"instance": "mouse_1", "coverage_ratio": 1.0}],
                "error_count": 0,
                "warning_count": 0,
            },
            "kinematics": {
                "instances": [{"instance": "mouse_1", "total_distance_cm": 5.0}]
            },
            "zone_analysis": {
                "zone_labels": ["center"],
                "summary_rows": [
                    {"instance": "mouse_1", "pct_time_in_zone__center": 50.0}
                ],
            },
            "body_part_ethogram": {"summary": {"nose": 0.9}},
            "behavior_time_budget": {
                "rows": [{"subject": "mouse_1", "behavior": "sniff", "occurrences": 3}]
            },
            "tracking_stats": {"videos_count": 1, "manual_frames": 2},
            "social_hierarchy": {
                "individuals": [{"rank": 1, "subject": "mouse_1", "elo_rating": 1000}]
            },
            "usv_coupling": {"rows": [{"behavior": "sniff", "call_count": 2}]},
        },
        "notes": ["Example note"],
    }
    payload["arrive_provenance"] = unified_reporting.build_arrive_provenance_card(
        payload
    )
    md_text = unified_reporting._compose_markdown_report(payload)
    for heading in (
        "# Wave 2 Markdown Smoke",
        "## 1. Track Quality Control",
        "## 2. Calibrated Kinematics",
        "## 3. Spatial Zone",
        "## 4. Body-Part Ethogram Summary",
        "## 5. Behavior Time Budget",
        "## 6. Tracking Telemetry Summary",
        "## Social Hierarchy & Dominance",
        "## USV–Behavior Coupling",
        "## ARRIVE 2.0 Methods & Reproducibility Card",
        "## Notes",
    ):
        assert heading in md_text

    # 2. Decomposed parsers_behavior still registers all behavior analytics commands.
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    register_behavior_subparsers(sub, resolve_handler=lambda name: lambda _a: name)
    for cmd in (
        "time-budget",
        "behavior-qc",
        "behavior-irr",
        "behavior-cohort",
        "behavior-search",
    ):
        assert cmd in sub.choices
        assert callable(sub.choices[cmd].get_default("_handler"))

    # 3. Decomposed benchmark & plot orchestrators stay concise and render Fig 0 cleanly.
    bench_lines = len(
        inspect.getsourcelines(body_part_benchmark.run_body_part_paper_benchmark)[0]
    )
    plot_lines = len(
        inspect.getsourcelines(body_part_benchmark_plots.generate_publication_figures)[
            0
        ]
    )
    assert bench_lines < 220, f"run_body_part_paper_benchmark grew to {bench_lines} LOC"
    assert plot_lines < 120, f"generate_publication_figures grew to {plot_lines} LOC"
    assert (
        body_part_benchmark_plots._short_pareto_label({"method_id": "ants_syn_plus"})
        == "ANTs SyN+ (0-shot)"
    )
    figs = body_part_benchmark_plots.generate_publication_figures({}, tmp_path)
    assert Path(figs["fig0_png"]).is_file()
    assert Path(figs["fig0_pdf"]).is_file()


def test_benchmark_figure_guards_and_service_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import cv2
    import numpy as np
    from qtpy import QtWidgets

    from annolid.gui.controllers.prediction_run_controller import (
        PredictionRunController,
    )
    from annolid.gui.controllers.vector_overlay_dock_controller import (
        VectorOverlayDockController,
    )
    from annolid.segmentation import body_part_benchmark, body_part_benchmark_plots
    from annolid.segmentation.body_part_benchmark_metrics import (
        BodyPartEvalSample,
        InstanceEvalRecord,
        MethodBenchmarkSummary,
    )

    # 1. PredictionRunController.predict_is_ready(Exception) guards missing
    #    _finalize_prediction_progress and always resets stop flags via finally.
    warnings_seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda _parent, title, body: warnings_seen.append((str(title), str(body))),
    )
    err_host = SimpleNamespace(
        _prediction_stop_requested=True,
        _skip_tracking_csv_overwrite_for_keypoint_round=True,
    )
    PredictionRunController(err_host).predict_is_ready(RuntimeError("worker boom"))
    assert err_host._prediction_stop_requested is False
    assert err_host._skip_tracking_csv_overwrite_for_keypoint_round is False
    assert warnings_seen and "worker boom" in warnings_seen[0][1]

    def _boom_warning(_parent, _title, _body):
        raise ValueError("dialog boom")

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _boom_warning)
    err_host_2 = SimpleNamespace(
        _prediction_stop_requested=True,
        _skip_tracking_csv_overwrite_for_keypoint_round=True,
    )
    with pytest.raises(ValueError, match="dialog boom"):
        PredictionRunController(err_host_2).predict_is_ready(
            RuntimeError("worker boom")
        )
    assert err_host_2._prediction_stop_requested is False
    assert err_host_2._skip_tracking_csv_overwrite_for_keypoint_round is False

    # 2. VectorOverlayDockController partial-host status & large-image refresh guards.
    overlay_host = SimpleNamespace(
        otherData={
            "svg_overlays": [
                {
                    "id": "ov-1",
                    "transform": {
                        "tx": 0.0,
                        "ty": 0.0,
                        "sx": 1.0,
                        "sy": 1.0,
                        "rotation_deg": 0.0,
                        "opacity": 0.5,
                        "visible": True,
                        "z_order": 0,
                    },
                    "metadata": {},
                }
            ]
        },
        _iter_overlay_shapes=lambda _oid: [],
    )
    assert (
        VectorOverlayDockController(overlay_host).set_all_overlays_visible(False) == 1
    )
    assert overlay_host.otherData["svg_overlays"][0]["transform"]["visible"] is False

    status_messages: list[str] = []
    dock_host = SimpleNamespace(
        statusBar=lambda: SimpleNamespace(
            showMessage=lambda msg, _ms=0: status_messages.append(str(msg))
        ),
        alignVectorOverlayFromLandmarks=lambda _oid: 3,
        pairSelectedVectorOverlayLandmarks=lambda _oid: "pair-1",
        removeVectorOverlayLandmarkPair=lambda _oid, _pid: True,
        clearVectorOverlayLandmarkPairs=lambda _oid: 2,
    )
    dock_ctrl = VectorOverlayDockController(dock_host)
    dock_ctrl.align_from_dock("ov-1")
    dock_ctrl.pair_from_dock("ov-1")
    dock_ctrl.remove_pair_from_dock("ov-1", "pair-1")
    dock_ctrl.clear_pairs_from_dock("ov-1")
    assert len(status_messages) == 4

    # 3. Plot guards: empty qualitative panels and sparse Fig 6 selective coverage keys.
    empty_q_figs = body_part_benchmark_plots.generate_publication_figures(
        {},
        tmp_path / "empty_qual",
        qualitative_rows=[{"label": "Empty", "panels": {}}],
    )
    assert "fig5_png" not in empty_q_figs

    import matplotlib.axes

    plotted_xs: list[list[float]] = []
    orig_plot = matplotlib.axes.Axes.plot

    def _spy_plot(self_ax, *args, **kwargs):
        if len(args) >= 2 and isinstance(args[0], list):
            plotted_xs.append(list(args[0]))
        return orig_plot(self_ax, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", _spy_plot)
    sparse_figs = body_part_benchmark_plots.generate_publication_figures(
        {
            "main_comparison": [
                {
                    "method_id": "atlas_hybrid_zs",
                    "display_name": "Hybrid",
                    "family": "hybrid",
                    "sem5_miou": 0.75,
                    "sem5_miou_ci": [0.70, 0.80],
                    "per_part_miou": {"head": 0.75},
                    "ms_per_instance": 5.0,
                    "failure_detection_auroc": 0.85,
                    "selective_miou_curve": {"100%": 0.75, "80%": 0.84},
                    "temporal_part_stability": 0.92,
                }
            ]
        },
        tmp_path / "sparse_fig6",
    )
    monkeypatch.setattr(matplotlib.axes.Axes, "plot", orig_plot)
    assert Path(sparse_figs["fig6_png"]).is_file()
    assert [100, 80] in plotted_xs

    # 4. End-to-end run_body_part_paper_benchmark(..., render_figures=True) exercising
    #    real _build_exp5_qualitative_rows and all 7 publication figures (fig0..fig6).
    mask_u8 = np.zeros((64, 64), dtype=np.uint8)
    cv2.ellipse(mask_u8, (32, 32), (18, 8), 0.0, 0.0, 360.0, 255, -1)
    inst_mask = mask_u8 > 0
    gt_sem = np.zeros((64, 64), dtype=np.uint8)
    gt_sem[inst_mask] = 4
    gt_sem[inst_mask & (np.arange(64)[None, :] > 40)] = 1
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    rgb[inst_mask] = (60, 60, 60)
    qual_sample = BodyPartEvalSample(
        scenario="arena_explore",
        frame_id=0,
        instance_id="m0",
        camera_view="top",
        rgb=rgb,
        inst_mask=inst_mask,
        gt_semantic=gt_sem,
    )

    def _make_rich_summary(
        method_id: str, family: str, miou: float
    ) -> MethodBenchmarkSummary:
        rec = InstanceEvalRecord(
            scenario="arena_explore",
            frame_id=0,
            instance_id="m0",
            sem5_miou=miou,
            coarse3_miou=min(1.0, miou + 0.05),
            davis_j=miou,
            davis_f=miou,
            davis_jf=miou,
            pixel_acc=miou,
            per_part_iou={"head": miou, "torso": miou},
            polarity_checked=True,
            polarity_correct=True,
            containment_violation_px=0,
            overlap_violation_px=0,
            folded_pixel_ratio=0.0,
            pose_mae_norm=0.05,
            pose_pck_020=1.0,
            pose_chirality_ok=True,
            runtime_ms=5.0,
            uncertainty_score=0.12,
        )
        return MethodBenchmarkSummary(
            method_id=method_id,
            display_name=method_id,
            family=family,
            num_labeled_instances=0 if family != "supervised" else 2,
            num_parameters=1000,
            model_size_kb=25.0,
            train_seconds=0.1,
            backend="torch",
            n_instances=1,
            sem5_miou=miou,
            sem5_miou_ci=(miou - 0.02, miou + 0.02),
            coarse3_miou=min(1.0, miou + 0.05),
            coarse3_miou_ci=(miou, min(1.0, miou + 0.08)),
            davis_j=miou,
            davis_f=miou,
            davis_jf=miou,
            davis_jf_ci=(miou - 0.02, miou + 0.02),
            pixel_acc=miou,
            per_part_miou={"head": miou, "torso": miou},
            per_scenario_sem5={"arena_explore": miou, "ir_night_explore": miou * 0.9},
            per_scenario_coarse3={"arena_explore": min(1.0, miou + 0.05)},
            polarity_accuracy=1.0,
            polarity_checked=1,
            containment_violation_px=0,
            overlap_violation_px=0,
            mean_folded_ratio=0.0,
            pose_mae_norm=0.05,
            pose_p50_norm=0.05,
            pose_pck_020=1.0,
            pose_chirality_acc=1.0,
            ms_per_instance=5.0,
            fps=200.0,
            mean_uncertainty=0.12,
            failure_detection_auroc=0.82,
            selective_miou_curve={"100%": miou, "90%": miou + 0.02, "80%": miou + 0.04},
            temporal_part_stability=0.94,
            temporal_head_jitter_norm=0.03,
            instance_records=[rec],
        )

    def _sample_pred(sample: BodyPartEvalSample):
        return (sample.gt_semantic.copy(), 0.0, 0.1)

    def _noop_reset() -> None:
        return None

    monkeypatch.setattr(
        body_part_benchmark,
        "generate_synthetic_benchmark_samples",
        lambda num_per_scenario=4, seed=42: [qual_sample],
    )
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp1_zero_shot_and_ablations",
        lambda eval_samples, *, log_fn: {
            "res_unsup": _make_rich_summary("unsupervised_pca", "zero_shot_reg", 0.45),
            "res_rigid": _make_rich_summary("ants_rigid_only", "ablation", 0.50),
            "res_syn_v1": _make_rich_summary("ants_syn_v1", "ablation", 0.55),
            "res_syn_bridge": _make_rich_summary("ants_syn_bridge", "ablation", 0.60),
            "res_syn_rgb": _make_rich_summary("ants_syn_rgb", "ablation", 0.65),
            "res_syn_plus": _make_rich_summary("ants_syn_plus", "zero_shot_reg", 0.72),
            "pred_syn_plus": _sample_pred,
            "rst_syn_plus": _noop_reset,
            "res_seeded": _make_rich_summary("seeded_1frame", "seeded", 0.70),
        },
    )
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp2_morphnet_and_hybrid_ablations",
        lambda eval_samples, train_pool, **kwargs: {
            "ckpt_zs": kwargs["ckpt_dir"] / "morph_zs.pt",
            "onnx_parity": 1.0e-6,
            "res_morph_ort": _make_rich_summary(
                "morphnet_v3_zs_onnx", "zero_shot_net", 0.74
            ),
            "res_morph_zs": _make_rich_summary("morphnet_v3_zs", "zero_shot_net", 0.74),
            "p_mzs": _sample_pred,
            "r_mzs": _noop_reset,
            "res_morph_v2_abl": _make_rich_summary(
                "morphnet_v2_no_diffeo_cov", "ablation", 0.62
            ),
            "res_morph_svf": _make_rich_summary("morphnet_svf_only", "ablation", 0.66),
            "res_morph_dir": _make_rich_summary(
                "morphnet_direct_only", "ablation", 0.61
            ),
            "res_morph_distill": _make_rich_summary(
                "morphnet_v3_distilled", "zero_shot_net", 0.77
            ),
            "res_hybrid_linear": _make_rich_summary(
                "atlas_hybrid_linear_zs", "ablation", 0.76
            ),
            "res_hybrid_logop": _make_rich_summary(
                "atlas_hybrid_logop_zs", "ablation", 0.78
            ),
            "res_hybrid_zs": _make_rich_summary("atlas_hybrid_zs", "hybrid", 0.81),
            "p_hyb": _sample_pred,
        },
    )
    res_ft_full = _make_rich_summary("morphnet_v3_ft_n2", "hybrid", 0.84)
    res_unet_aug = _make_rich_summary("sup_unet_large_aug_n2", "supervised", 0.70)
    monkeypatch.setattr(
        body_part_benchmark,
        "_run_exp3_label_efficiency_scaling",
        lambda eval_samples, train_pool, indomain_val_pool, **kwargs: (
            [{**res_ft_full.to_dict(), "series": "MorphNet-v3"}],
            {"morph_ft_full": res_ft_full, "unet_lg_aug_full": res_unet_aug},
            {"morph_ft_full": _sample_pred, "unet_lg_aug_full": _sample_pred},
            [res_ft_full.to_dict()],
        ),
    )

    fig_bench_out = tmp_path / "bench_with_figures"
    fig_report = body_part_benchmark.run_body_part_paper_benchmark(
        output_dir=fig_bench_out,
        device="cpu",
        seed=7,
        quick=True,
        budgets=(2,),
        render_figures=True,
        verbose=False,
    )
    for fig_idx in range(7):
        assert Path(fig_report["figures"][f"fig{fig_idx}_png"]).is_file()
        assert Path(fig_report["figures"][f"fig{fig_idx}_pdf"]).is_file()
    persisted = json.loads(
        (fig_bench_out / "benchmark_results.json").read_text(encoding="utf-8")
    )
    assert set(persisted["figures"].keys()) == set(fig_report["figures"].keys())
