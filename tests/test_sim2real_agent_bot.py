from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np
import pytest

from annolid.core.agent.config.schema import ToolsConfig
from annolid.core.agent.gui_backend.commands import (
    parse_direct_gui_command,
    prompt_may_need_tools,
)
from annolid.core.agent.skills import AgentSkillsLoader
from annolid.core.agent.tool_selector import (
    compile_tool_index,
    select_relevant_tool_definitions,
)
from annolid.core.agent.tools import (
    FunctionToolRegistry,
    GoogleColabTool,
    GuiOpenSim2RealStudioTool,
    Sim2RealJobManager,
    Sim2RealTool,
    register_annolid_gui_tools,
    resolve_allowed_tools,
)
from annolid.core.agent.tools.annolid_run import AnnolidRunTool
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_gui_threejs import GuiOpenThreeJsExampleTool
from annolid.core.agent.tools.filesystem import ReadFileTool
from annolid.sim2real.models import Sim2RealIterationRecord


def _write_synthetic_video(path: Path, *, frames: int = 12) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 160, 120
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        15.0,
        (w, h),
    )
    assert writer.isOpened()
    try:
        for idx in range(frames):
            img = np.full((h, w, 3), 215, dtype=np.uint8)
            cx = 35 + idx * 7
            cy = 55 + (idx % 3) * 6
            cv2.ellipse(img, (cx, cy), (16, 9), 0, 0, 360, (35, 35, 35), -1)
            writer.write(img)
    finally:
        writer.release()
    return path


class _DummyTool(FunctionTool):
    def __init__(self, tool_name: str, desc: str) -> None:
        self._name = tool_name
        self._desc = desc

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._desc

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"query": {"type": "string"}}}

    async def execute(self, **kwargs: Any) -> str:
        return json.dumps(kwargs)


def test_sim2real_tool_run_pipeline_body_parts_and_pose_with_video_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    rec_dir = ws / "recordings"
    _write_synthetic_video(rec_dir / "trial_01.mp4", frames=12)
    _write_synthetic_video(rec_dir / "trial_02.mp4", frames=12)

    tool = Sim2RealTool(allowed_dir=ws, job_manager=Sim2RealJobManager())

    # 1. One-shot body-parts dataset generation with video_dir & auto project_dir
    raw = asyncio.run(
        tool.execute(
            action="run_pipeline",
            video_dir=str(rec_dir),
            goal="body_parts",
            species="mouse",
            train=False,
            allow_fallback=True,
            samples_per_video=6,
            frames_per_scenario=4,
            scenarios=["open_field_explore"],
            width=160,
            height=120,
        )
    )
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["stage"] == "dataset_generated"
    assert payload["video_source"] == "video_dir"
    assert len(payload["example_videos"]) == 2
    assert Path(payload["project_dir"]).is_relative_to(ws.resolve())
    assert payload["sim_config"]["task"] == "yolo_seg"
    assert payload["sim_config"]["export_level"] == "semantic_parts"
    assert payload["used_fallback_renderer"] is True
    assert Path(payload["dataset"]["data_yaml_path"]).is_file()
    assert Path(payload["profile"]["sampled_frames_manifest_path"]).is_file()

    # 2. One-shot pose estimation pipeline with mocked training loop
    from annolid.sim2real.service import Sim2RealWorkflowService

    captured: dict[str, Any] = {}

    def _fake_run_loop(self, **kwargs: Any):
        captured.update(kwargs)
        state = self.load_state()
        weights_file = self.project_dir / "best.pt"
        weights_file.write_bytes(b"pt")
        state.best_iteration = 1
        state.best_score = 0.87
        state.best_weights_path = str(weights_file)
        state.report_paths = {"markdown": str(self.project_dir / "report.md")}
        self.save_state(state)
        return [
            Sim2RealIterationRecord(
                iteration=1,
                status="completed",
                best_weights_path=str(weights_file),
                dataset={"renderer": "threejs_mouse_3d"},
            )
        ]

    monkeypatch.setattr(Sim2RealWorkflowService, "run_loop", _fake_run_loop)

    raw_pose = asyncio.run(
        tool.execute(
            action="run_pipeline",
            project_dir=str(ws / "pose_proj"),
            example_videos=[str(rec_dir / "trial_01.mp4")],
            goal="pose",
            pose_schema="calms7",
            model="yolo",
            train=True,
            train_backend="local",
            iterations=1,
            epochs=5,
            samples_per_video=6,
            frames_per_scenario=4,
        )
    )
    pose_payload = json.loads(raw_pose)
    assert pose_payload["ok"] is True
    assert pose_payload["stage"] == "trained_and_evaluated"
    assert captured["sim_config"].task == "yolo_pose"
    assert captured["sim_config"].pose_schema == "calms7"
    assert captured["train_backend"] == "local"
    assert captured["epochs"] == 5
    assert pose_payload["best_score"] == pytest.approx(0.87)
    assert pose_payload["used_fallback_renderer"] is False


def test_sim2real_tool_uses_default_gui_video_provider_when_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    vid = _write_synthetic_video(ws / "active_clip.mp4", frames=10)

    tool = Sim2RealTool(
        allowed_dir=ws,
        default_videos_provider=lambda: [str(vid)],
        job_manager=Sim2RealJobManager(),
    )
    raw = asyncio.run(
        tool.execute(
            action="sample",
            goal="pose",
            samples_per_video=4,
        )
    )
    payload = json.loads(raw)
    assert payload["ok"] is True
    assert payload["video_source"] == "active_gui_video"
    assert payload["example_videos"] == [str(vid.resolve())]
    assert payload["sim_config"]["task"] == "yolo_pose"


def test_sim2real_tool_background_job_lifecycle_and_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    proj = ws / "bg_proj"
    proj.mkdir(parents=True)
    gate = threading.Event()
    started = threading.Event()
    cancel_seen = threading.Event()

    from annolid.sim2real.service import Sim2RealWorkflowService

    def _blocking_run_loop(self, **kwargs: Any):
        log_cb = kwargs.get("log_callback")
        prog_cb = kwargs.get("progress_callback")
        cancel_ev = kwargs.get("cancel_event")
        if callable(log_cb):
            log_cb("Starting mock training epoch 1")
        if callable(prog_cb):
            prog_cb(42, "Training iteration 1")
        started.set()
        while not gate.is_set():
            if cancel_ev is not None and cancel_ev.is_set():
                cancel_seen.set()
                raise InterruptedError("Cancelled by user")
            time.sleep(0.01)
        return [Sim2RealIterationRecord(iteration=1, status="completed")]

    monkeypatch.setattr(Sim2RealWorkflowService, "run_loop", _blocking_run_loop)

    mgr = Sim2RealJobManager()
    tool = Sim2RealTool(allowed_dir=ws, job_manager=mgr)

    # 1. Background job completes cleanly
    start_res = json.loads(
        asyncio.run(
            tool.execute(
                action="iterate",
                project_dir=str(proj),
                background=True,
                train_backend="local",
                iterations=1,
            )
        )
    )
    assert start_res["ok"] is True
    assert start_res["background"] is True
    job_id = start_res["job_id"]
    assert started.wait(timeout=3.0)

    status_mid = json.loads(
        asyncio.run(tool.execute(action="job_status", job_id=job_id))
    )
    assert status_mid["ok"] is True
    assert status_mid["job"]["status"] == "running"
    assert status_mid["job"]["progress_pct"] == 42
    assert "Starting mock training epoch 1" in status_mid["job"]["recent_logs"]

    proj_status = json.loads(
        asyncio.run(tool.execute(action="status", project_dir=str(proj)))
    )
    assert proj_status["latest_background_job"]["job_id"] == job_id

    list_res = json.loads(asyncio.run(tool.execute(action="list_jobs")))
    assert list_res["count"] == 1

    gate.set()
    deadline = time.time() + 3.0
    final_status = {}
    while time.time() < deadline:
        final_status = json.loads(
            asyncio.run(tool.execute(action="job_status", job_id=job_id))
        )
        if final_status["job"]["status"] != "running":
            break
        time.sleep(0.02)
    assert final_status["job"]["status"] == "completed"

    # 2. Background job cancellation
    gate.clear()
    started.clear()
    cancel_seen.clear()
    start_res2 = json.loads(
        asyncio.run(
            tool.execute(
                action="iterate",
                project_dir=str(proj),
                background=True,
                train_backend="local",
                iterations=1,
            )
        )
    )
    job_id2 = start_res2["job_id"]
    assert started.wait(timeout=3.0)
    cancel_res = json.loads(
        asyncio.run(tool.execute(action="cancel_job", job_id=job_id2))
    )
    assert cancel_res["ok"] is True
    assert cancel_seen.wait(timeout=3.0)
    deadline = time.time() + 3.0
    cancelled_snap = {}
    while time.time() < deadline:
        cancelled_snap = json.loads(
            asyncio.run(tool.execute(action="job_status", job_id=job_id2))
        )
        if cancelled_snap["job"]["status"] != "running":
            break
        time.sleep(0.02)
    assert cancelled_snap["job"]["status"] == "cancelled"


def test_sim2real_tool_enforces_sandbox_on_all_paths_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_video = _write_synthetic_video(outside / "secret.mp4", frames=6)
    outside_gt = outside / "gt"
    outside_gt.mkdir()
    outside_weights = outside / "model.pt"
    outside_weights.write_bytes(b"pt")

    vids_in_ws = ws / "videos"
    vids_in_ws.mkdir()
    symlink_video = vids_in_ws / "escape.mp4"
    symlink_video.symlink_to(outside_video)

    tool = Sim2RealTool(allowed_dir=ws, job_manager=Sim2RealJobManager())

    # Project dir outside workspace
    res_proj = asyncio.run(
        tool.execute(action="status", project_dir=str(outside / "proj"))
    )
    assert res_proj.startswith("Error:")

    # Symlink escape inside video_dir
    res_symlink = asyncio.run(tool.execute(action="sample", video_dir=str(vids_in_ws)))
    assert res_symlink.startswith("Error:")

    # real_labeled_dir / output_dir outside workspace
    res_real = asyncio.run(
        tool.execute(
            action="generate",
            project_dir=str(ws / "p1"),
            real_labeled_dir=str(outside_gt),
        )
    )
    assert res_real.startswith("Error:")

    res_out = asyncio.run(
        tool.execute(
            action="generate",
            project_dir=str(ws / "p1"),
            output_dir=str(outside / "out"),
        )
    )
    assert res_out.startswith("Error:")

    # ground_truth_labelme_dir outside workspace (also checked in background mode!)
    res_gt = asyncio.run(
        tool.execute(
            action="iterate",
            project_dir=str(ws / "p1"),
            ground_truth_labelme_dir=str(outside_gt),
            background=True,
        )
    )
    assert res_gt.startswith("Error:")

    # weights outside workspace
    res_w = asyncio.run(
        tool.execute(
            action="evaluate",
            project_dir=str(ws / "p1"),
            weights=str(outside_weights),
        )
    )
    assert res_w.startswith("Error:")


def test_annolid_run_sim2real_pose_schema_preset_and_mutation_gating(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    vid = _write_synthetic_video(ws / "mouse.mp4", frames=6)

    tool = AnnolidRunTool(allowed_dir=ws)
    argv = [
        "sim2real",
        "sample",
        "--video",
        str(vid),
        "--project",
        str(ws / "proj"),
        "--pose-schema",
        "mouse13",
    ]
    assert tool._is_mutating(argv) is True

    # Built-in sim2real pose preset must pass path validation.
    tool._validate_argv_paths(argv, working_dir=ws, allow_mutation=True)

    # Path outside workspace passed to --pose-schema must still be rejected.
    bad_argv = [
        "sim2real",
        "sample",
        "--video",
        str(vid),
        "--project",
        str(ws / "proj"),
        "--pose-schema",
        str(outside / "schema.json"),
    ]
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(bad_argv, working_dir=ws, allow_mutation=True)


def test_tool_selector_prioritizes_sim2real_over_mcp_browser_for_3d_mouse_prompts() -> (
    None
):
    registry = FunctionToolRegistry()
    registry.register(Sim2RealTool())
    registry.register(GuiOpenSim2RealStudioTool())
    registry.register(GoogleColabTool())
    registry.register(GuiOpenThreeJsExampleTool())
    registry.register(ReadFileTool())
    for bname, bdesc in (
        ("mcp_browser", "Operate web browser page, open URL, click, and inspect DOM."),
        ("mcp_browser_navigate", "Open or navigate to a web URL in the browser."),
        ("mcp_browser_snapshot", "Snapshot accessibility tree of web browser page."),
        ("mcp_browser_click", "Click a button or link in the web browser."),
        ("mcp_browser_type", "Type text into a web browser input field."),
        ("mcp_browser_scroll", "Scroll the web browser page."),
    ):
        registry.register(_DummyTool(bname, bdesc))

    defs = registry.get_definitions()
    index = compile_tool_index(defs)

    prompts = [
        "sample some of my videos then use 3d mouse simulation to generate datasets matching my video recordings, then train body parts or pose estimation models",
        "use 3d mouse simulator to create synthetic body part segmentation dataset and train on colab",
        "train a mouse pose estimation model from my video recordings",
    ]
    for prompt in prompts:
        selected = select_relevant_tool_definitions(
            all_tool_definitions=defs,
            tool_index=index,
            default_tool_definitions=defs[:6],
            user_message_text=prompt,
            messages=[],
            browser_first_for_web=True,
            max_selected_tools=6,
        )
        names = [item["function"]["name"] for item in selected]
        assert names[0] == "sim2real_workflow", (
            f"Expected sim2real_workflow ranked #1 for {prompt!r}, got {names}"
        )
        assert "mcp_browser" not in names[:2]

    # Genuine web browsing prompts still prioritize MCP browser tools.
    web_selected = select_relevant_tool_definitions(
        all_tool_definitions=defs,
        tool_index=index,
        default_tool_definitions=defs[:6],
        user_message_text="open https://docs.python.org in browser and click login",
        messages=[],
        browser_first_for_web=True,
        max_selected_tools=6,
    )
    web_names = [item["function"]["name"] for item in web_selected]
    assert web_names[0].startswith("mcp_browser")


def test_skill_retrieval_policy_and_direct_commands_for_sim2real(
    tmp_path: Path,
) -> None:
    loader = AgentSkillsLoader(tmp_path)
    for query in (
        "sample user videos and use 3d mouse simulation to generate datasets and train body parts or pose estimation models",
        "generate synthetic mouse body part segmentation dataset from my recordings",
        "train mouse13 pose estimation with 3d mouse simulation",
    ):
        names = [
            row["name"] for row in loader.suggest_skills_for_task_scored(query, top_k=3)
        ]
        assert "sim2real" in names, (
            f"Expected 'sim2real' in top-3 for {query!r}, got {names}"
        )

    # Policy groups include sim2real_workflow and gui_open_sim2real_studio
    cfg_train = ToolsConfig(profile="minimal", allow=["group:training"])
    res_train = resolve_allowed_tools(
        all_tool_names=["gui_context", "sim2real_workflow", "google_colab", "exec"],
        tools_cfg=cfg_train,
        provider="openai",
        model="gpt-5",
    )
    assert "sim2real_workflow" in res_train.allowed_tools
    assert "google_colab" in res_train.allowed_tools

    cfg_ui = ToolsConfig(profile="minimal", allow=["group:ui"])
    res_ui = resolve_allowed_tools(
        all_tool_names=["gui_context", "gui_open_sim2real_studio", "exec"],
        tools_cfg=cfg_ui,
        provider="openai",
        model="gpt-5",
    )
    assert "gui_open_sim2real_studio" in res_ui.allowed_tools

    # prompt_may_need_tools catches sim2real/body-part/pose prompts
    assert prompt_may_need_tools("train a body part segmentation model") is True
    assert prompt_may_need_tools("generate synthetic mouse pose dataset") is True

    # Direct GUI command routing
    assert parse_direct_gui_command("/sim2real") == {
        "name": "open_sim2real_studio",
        "args": {},
    }
    assert parse_direct_gui_command(
        "/sim2real project=/tmp/my_proj video=/tmp/a.mp4,/tmp/b.mp4"
    ) == {
        "name": "open_sim2real_studio",
        "args": {
            "project_dir": "/tmp/my_proj",
            "example_videos": ["/tmp/a.mp4", "/tmp/b.mp4"],
        },
    }
    assert parse_direct_gui_command("open sim-to-real studio") == {
        "name": "open_sim2real_studio",
        "args": {},
    }
    # Must NOT falsely match open_threejs!
    assert (
        parse_direct_gui_command("show 3d mouse simulation dataset training workflow")
        == {}
    )


def test_gui_open_sim2real_studio_tool_and_dialog_project_switching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    calls: list[dict[str, Any]] = []
    registry = FunctionToolRegistry()
    register_annolid_gui_tools(
        registry,
        open_sim2real_studio_callback=lambda **kw: (
            calls.append(kw) or {"ok": True, **kw}
        ),
    )
    assert registry.has("gui_open_sim2real_studio")
    res = json.loads(
        asyncio.run(
            registry.execute(
                "gui_open_sim2real_studio",
                {"project_dir": str(tmp_path / "p1")},
            )
        )
    )
    assert res["ok"] is True
    assert calls[0]["project_dir"] == str(tmp_path / "p1")

    # Test StreamingChatTask._tool_gui_open_sim2real_studio sandbox enforcement
    from annolid.gui.widgets.ai_chat_backend import StreamingChatTask

    ws = tmp_path / "workspace"
    ws.mkdir()
    task = StreamingChatTask("open sim2real", widget=None)
    task._get_workspace = lambda: ws  # type: ignore[method-assign]
    task._allowed_read_roots = [str(ws)]
    queued: list[tuple[str, tuple[Any, ...]]] = []
    task._invoke_widget_slot = lambda slot, *args: (queued.append((slot, args)) or True)  # type: ignore[method-assign]

    ok_res = task._tool_gui_open_sim2real_studio(project_dir=str(ws / "proj_a"))
    assert ok_res["ok"] is True
    assert ok_res["queued"] is True
    assert queued[-1][0] == "bot_open_sim2real_studio"

    bad_res = task._tool_gui_open_sim2real_studio(project_dir=str(tmp_path / "outside"))
    assert bad_res["ok"] is False

    # Test Sim2RealStudioDialog.load_project switches project & adds videos
    from qtpy import QtWidgets
    from annolid.gui.widgets.sim2real_dialog import Sim2RealStudioDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None
    vid = _write_synthetic_video(ws / "clip.mp4", frames=6)
    dlg = Sim2RealStudioDialog(project_dir=ws / "proj_a")
    try:
        dlg.load_project(ws / "proj_b", initial_video_paths=[str(vid)])
        assert Path(dlg.project_dir_edit.text()).resolve() == (ws / "proj_b").resolve()
        assert str(vid.resolve()) in dlg._example_video_paths()
    finally:
        dlg.close()
        dlg.deleteLater()


def test_sim2real_job_workspace_isolation_concurrency_and_disk_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    proj_a = ws_a / "proj_a"
    proj_a.mkdir(parents=True)
    ws_b.mkdir(parents=True)

    gate = threading.Event()
    started = threading.Event()

    from annolid.sim2real.service import Sim2RealWorkflowService

    def _controlled_run_loop(self, **kwargs: Any):
        prog_cb = kwargs.get("progress_callback")
        if callable(prog_cb):
            prog_cb(55, "Mock round 1")
        started.set()
        gate.wait(timeout=3.0)
        return [
            Sim2RealIterationRecord(
                iteration=1,
                status="completed",
                dataset={"renderer": "threejs_mouse_3d"},
            )
        ]

    monkeypatch.setattr(Sim2RealWorkflowService, "run_loop", _controlled_run_loop)

    shared_mgr = Sim2RealJobManager()
    tool_a = Sim2RealTool(allowed_dir=ws_a, job_manager=shared_mgr)
    tool_b = Sim2RealTool(allowed_dir=ws_b, job_manager=shared_mgr)

    start_a = json.loads(
        asyncio.run(
            tool_a.execute(
                action="iterate",
                project_dir=str(proj_a),
                background=True,
                train_backend="local",
                iterations=1,
            )
        )
    )
    assert start_a["ok"] is True
    job_a = start_a["job_id"]
    assert started.wait(timeout=3.0)

    # Concurrent second background job on same project_dir must be refused cleanly.
    dup_res = asyncio.run(
        tool_a.execute(
            action="iterate",
            project_dir=str(proj_a),
            background=True,
            train_backend="local",
            iterations=1,
        )
    )
    assert dup_res.startswith("Error:")
    assert job_a in dup_res

    # Workspace B cannot see, inspect, or cancel Workspace A's job.
    list_b = json.loads(asyncio.run(tool_b.execute(action="list_jobs")))
    assert list_b["count"] == 0
    status_b = asyncio.run(tool_b.execute(action="job_status", job_id=job_a))
    assert status_b.startswith("Error:")
    cancel_b = asyncio.run(tool_b.execute(action="cancel_job", job_id=job_a))
    assert cancel_b.startswith("Error:")

    # Finish job A and verify disk persistence across a fresh manager (simulating restart).
    gate.set()
    snap = None
    deadline = time.time() + 3.0
    while time.time() < deadline:
        snap = json.loads(
            asyncio.run(tool_a.execute(action="job_status", job_id=job_a))
        )
        if snap["job"]["status"] == "completed":
            break
        time.sleep(0.02)
    assert snap is not None and snap["job"]["status"] == "completed"

    persisted_file = proj_a / "sim2real_jobs" / f"{job_a}.json"
    assert persisted_file.is_file()

    fresh_tool_a = Sim2RealTool(allowed_dir=ws_a, job_manager=Sim2RealJobManager())
    recovered = json.loads(
        asyncio.run(
            fresh_tool_a.execute(
                action="job_status",
                project_dir=str(proj_a),
                job_id=job_a,
            )
        )
    )
    assert recovered["ok"] is True
    assert recovered["job"]["status"] == "completed"
    assert recovered["job"]["persisted_only"] is True

    # A persisted "running" record from a dead PID must be surfaced as "interrupted".
    stale_id = "s2r_stale12345"
    (proj_a / "sim2real_jobs" / f"{stale_id}.json").write_text(
        json.dumps(
            {
                "job_id": stale_id,
                "action": "iterate",
                "project_dir": str(proj_a.resolve()),
                "pid": 99999999,
                "status": "running",
                "progress_pct": 30,
                "stage": "Training",
                "created_at": time.time() - 60.0,
                "recent_logs": [],
            }
        ),
        encoding="utf-8",
    )
    stale_status = json.loads(
        asyncio.run(
            fresh_tool_a.execute(
                action="job_status",
                project_dir=str(proj_a),
                job_id=stale_id,
            )
        )
    )
    assert stale_status["job"]["status"] == "interrupted"


def test_sim2real_preflight_handles_permission_errors_and_reports_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    vid = _write_synthetic_video(ws / "open_clip.mp4", frames=6)

    import importlib.util as importlib_util

    real_find_spec = importlib_util.find_spec

    def _flaky_find_spec(name: str, package: str | None = None):
        if name == "flybody":
            raise PermissionError("sandboxed editable install")
        if name == "playwright":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib_util, "find_spec", _flaky_find_spec)

    tool = Sim2RealTool(
        allowed_dir=ws,
        default_videos_provider=lambda: [str(vid)],
        job_manager=Sim2RealJobManager(),
    )
    res = json.loads(asyncio.run(tool.execute(action="preflight")))
    assert res["ok"] is True
    assert res["renderers"]["fly_3d_ready"] is False
    assert res["renderers"]["mouse_3d_ready"] is False
    assert res["active_gui_videos"] == [str(vid.resolve())]
    assert any("playwright install chromium" in r for r in res["recommendations"])


def test_end_to_end_agent_loop_sim2real_workflow_with_browser_tools_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    rec_dir = ws / "recordings"
    _write_synthetic_video(rec_dir / "mouse_clip.mp4", frames=10)

    from annolid.core.agent.context import AgentContextBuilder
    from annolid.core.agent.loop import AgentLoop
    from annolid.core.agent.tools import register_nanobot_style_tools
    from annolid.core.agent.workspace_bootstrap import bootstrap_workspace

    bootstrap_workspace(ws)
    user_prompt = (
        "Sample my mouse videos in recordings/, use 3d mouse simulation to generate "
        "matching datasets for body parts, and run in the background."
    )
    ctx_prompt = AgentContextBuilder(ws).build_system_prompt(task_hint=user_prompt)
    assert "### Skill: sim2real" in ctx_prompt
    assert "Fallback provenance" in ctx_prompt

    registry = FunctionToolRegistry()
    asyncio.run(register_nanobot_style_tools(registry, allowed_dir=ws))
    opened_studio: list[dict[str, Any]] = []
    register_annolid_gui_tools(
        registry,
        open_sim2real_studio_callback=lambda **kw: (
            opened_studio.append(kw) or {"ok": True, **kw}
        ),
    )
    for bname, bdesc in (
        ("mcp_browser", "Operate web browser page, open URL, click, and inspect DOM."),
        ("mcp_browser_navigate", "Open or navigate to a web URL in the browser."),
        ("mcp_browser_snapshot", "Snapshot accessibility tree of web browser page."),
        ("mcp_browser_click", "Click a button or link in the web browser."),
        ("mcp_browser_type", "Type text into a web browser input field."),
        ("mcp_browser_scroll", "Scroll the web browser page."),
    ):
        registry.register(_DummyTool(bname, bdesc))

    # Replace registered Sim2RealTool with an isolated job manager for test determinism.
    registry.unregister("sim2real_workflow")
    registry.register(Sim2RealTool(allowed_dir=ws, job_manager=Sim2RealJobManager()))

    turn_state: dict[str, Any] = {"n": 0, "job_id": "", "project_dir": ""}

    async def _scripted_llm(messages, tools, model, on_token=None):
        del model, on_token
        turn_state["n"] += 1
        tool_names = [t["function"]["name"] for t in tools]
        if turn_state["n"] == 1:
            assert tool_names[0] == "sim2real_workflow", (
                f"Expected sim2real_workflow ranked #1 in AgentLoop, got {tool_names}"
            )
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "sim2real_workflow",
                        "arguments": {
                            "action": "run_pipeline",
                            "video_dir": str(rec_dir),
                            "goal": "body_parts",
                            "species": "mouse",
                            "train": False,
                            "allow_fallback": True,
                            "samples_per_video": 6,
                            "frames_per_scenario": 4,
                            "scenarios": ["open_field_explore"],
                            "width": 160,
                            "height": 128,
                            "background": True,
                        },
                    }
                ],
            }
        if turn_state["n"] == 2:
            last_tool_msg = next(
                m for m in reversed(messages) if m.get("role") == "tool"
            )
            started_payload = json.loads(str(last_tool_msg["content"]))
            assert started_payload["ok"] is True
            assert started_payload["background"] is True
            turn_state["job_id"] = started_payload["job_id"]
            turn_state["project_dir"] = started_payload["project_dir"]
            # Wait briefly for the fast fallback dataset generation job to complete.
            proj_job_file = (
                Path(turn_state["project_dir"])
                / "sim2real_jobs"
                / f"{turn_state['job_id']}.json"
            )
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if proj_job_file.is_file():
                    rec = json.loads(proj_job_file.read_text(encoding="utf-8"))
                    if rec.get("status") != "running":
                        break
                await asyncio.sleep(0.05)
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "name": "sim2real_workflow",
                        "arguments": {
                            "action": "job_status",
                            "job_id": turn_state["job_id"],
                        },
                    },
                    {
                        "id": "call_3",
                        "name": "gui_open_sim2real_studio",
                        "arguments": {"project_dir": turn_state["project_dir"]},
                    },
                ],
            }
        return {"content": "Sim-to-Real body-parts dataset ready and opened in Studio."}

    loop = AgentLoop(
        tools=registry,
        llm_callable=_scripted_llm,
        model="scripted-test",
        workspace=str(ws),
        browser_first_for_web=True,
    )
    result = asyncio.run(loop.run(user_prompt))
    assert "Sim-to-Real body-parts dataset ready" in result.content
    assert [tr.name for tr in result.tool_runs] == [
        "sim2real_workflow",
        "sim2real_workflow",
        "gui_open_sim2real_studio",
    ]
    job_payload = json.loads(result.tool_runs[1].result)
    assert job_payload["ok"] is True
    assert job_payload["job"]["status"] == "completed"
    assert Path(job_payload["job"]["result"]["dataset"]["data_yaml_path"]).is_file()
    assert (
        opened_studio and opened_studio[0]["project_dir"] == turn_state["project_dir"]
    )


def test_sim2real_job_id_selector_and_tool_timeout_boost() -> None:
    from annolid.services.chat_provider_runtime import (
        chat_agent_loop_tool_timeout_seconds,
    )

    registry = FunctionToolRegistry()
    registry.register(Sim2RealTool())
    registry.register(ReadFileTool())
    registry.register(_DummyTool("mcp_browser", "Operate web browser."))
    defs = registry.get_definitions()
    index = compile_tool_index(defs)

    selected = select_relevant_tool_definitions(
        all_tool_definitions=defs,
        tool_index=index,
        default_tool_definitions=defs,
        user_message_text="check status of s2r_deadbeef12",
        messages=[],
        browser_first_for_web=True,
        max_selected_tools=6,
    )
    assert selected[0]["function"]["name"] == "sim2real_workflow"

    boosted = chat_agent_loop_tool_timeout_seconds(
        settings={},
        provider="ollama",
        prompt="sample my videos and use 3d mouse simulation to train pose estimation",
    )
    assert boosted >= 900.0


def test_sim2real_job_terminal_status_is_persisted_before_visible(
    tmp_path: Path, monkeypatch
) -> None:
    """Observing status='completed' from get() must guarantee disk state is already completed."""
    from annolid.core.agent.tools import sim2real as sim2real_tool_mod

    proj = tmp_path / "proj"
    proj.mkdir(parents=True)
    orig_write = sim2real_tool_mod.atomic_write_json

    def _slow_write(path: Path, payload: dict[str, Any], *args: Any, **kwargs: Any):
        if payload.get("status") == "completed":
            time.sleep(0.08)
        return orig_write(path, payload, *args, **kwargs)

    monkeypatch.setattr(sim2real_tool_mod, "atomic_write_json", _slow_write)

    mgr = Sim2RealJobManager()
    started = mgr.start(
        action="iterate",
        project_dir=str(proj),
        runner=lambda _log, _prog, _cancel: {"ok": True},
    )
    job_id = started["job_id"]

    deadline = time.time() + 3.0
    snap = None
    while time.time() < deadline:
        snap = mgr.get(job_id)
        if snap is not None and snap["status"] == "completed":
            break
        time.sleep(0.005)

    assert snap is not None and snap["status"] == "completed"
    # Immediately after observing 'completed', a fresh manager reading disk MUST see 'completed'.
    recovered = Sim2RealJobManager().get(job_id, project_dir=str(proj))
    assert recovered is not None
    assert recovered["status"] == "completed"


def test_sim2real_tool_hardening_job_id_traversal_state_paths_and_zero_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.sim2real import (
        Sim2RealProjectState,
        Sim2RealWorkflowService,
        VideoEnvironmentProfile,
    )

    monkeypatch.setenv("HOME", str(tmp_path))
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_img = outside / "secret.png"
    secret_img.write_bytes(b"png")

    proj = ws / "proj"
    svc = Sim2RealWorkflowService(proj)
    state = svc.load_state()
    state.profile = VideoEnvironmentProfile(
        example_videos=[],
        species="mouse",
        reference_background_path=str(secret_img),
    ).to_dict()
    svc.save_state(state)

    mgr = Sim2RealJobManager()
    tool = Sim2RealTool(allowed_dir=ws, job_manager=mgr)

    # 1. Path traversal job_id must be rejected cleanly without disk access
    bad_status = asyncio.run(
        tool.execute(action="job_status", job_id="../../escape", project_dir=str(proj))
    )
    assert bad_status.startswith("Error:")
    bad_cancel = json.loads(
        asyncio.run(
            tool.execute(action="cancel_job", job_id="../evil", project_dir=str(proj))
        )
    )
    assert bad_cancel["ok"] is False

    # 2. Persisted state containing outside reference_background_path must be blocked
    #    both on synchronous report and background iterate pre-validation
    rep_res = asyncio.run(tool.execute(action="report", project_dir=str(proj)))
    assert rep_res.startswith("Error:")
    bg_res = asyncio.run(
        tool.execute(action="iterate", project_dir=str(proj), background=True)
    )
    assert bg_res.startswith("Error:")

    # 3. _prune_locked must keep 'cancelling' jobs active
    with mgr._lock:
        mgr._jobs["s2r_cancel_keep"] = {
            "job_id": "s2r_cancel_keep",
            "status": "cancelling",
            "updated_at": "2020-01-01T00:00:00+00:00",
        }
        for i in range(60):
            mgr._jobs[f"s2r_done_{i:02d}"] = {
                "job_id": f"s2r_done_{i:02d}",
                "status": "completed",
                "updated_at": f"2024-01-01T00:{i:02d}:00+00:00",
            }
        mgr._prune_locked()
        assert "s2r_cancel_keep" in mgr._jobs

    # 4. Zero numeric conf / target_score must not be swallowed by falsy `or`
    captured: dict[str, Any] = {}

    def _capture_loop(self_svc, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(Sim2RealWorkflowService, "run_loop", _capture_loop)
    clean_proj = ws / "clean_proj"
    Sim2RealWorkflowService(clean_proj).save_state(Sim2RealProjectState())
    res_zero = json.loads(
        asyncio.run(
            tool.execute(
                action="iterate",
                project_dir=str(clean_proj),
                conf=0.0,
                target_score=0.0,
                train_backend="local",
            )
        )
    )
    assert "iterations" in res_zero
    assert captured["conf"] == 0.0
    assert captured["target_score"] == 0.0
