"""Focused deterministic regression tests for Workstream 1:
Agent Security, Tools, Cron, Update Manager, ACP, Subagents, Colab & LLM Settings.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import os
import shlex
import socket
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated_home = tmp_path / "_isolated_home"
    isolated_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setenv("USERPROFILE", str(isolated_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: isolated_home))


# ---------------------------------------------------------------------------
# 1. shell_guard.py & shell.py bypasses
# ---------------------------------------------------------------------------


def test_shell_guard_and_exec_tool_block_var_path_file_uri_pwd_ssrf_and_multiline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.shell import ExecTool
    from annolid.core.agent.tools.shell_guard import (
        ENV_PATH_VARS,
        contains_unsafe_network_or_file_target,
        extract_absolute_paths,
    )

    ws = tmp_path / "workspace"
    ws.mkdir()
    # Even if PWD points inside workspace, `$PWD` expansion must still be blocked
    # because `dirname "$PWD"` escapes workspace at runtime.
    monkeypatch.setenv("PWD", str(ws))
    assert "PWD" in ENV_PATH_VARS

    tool = ExecTool(working_dir=str(ws), restrict_to_workspace=True)

    # 1. $var/... parameter expansion adjacent to /
    assert "/etc/passwd" in extract_absolute_paths("cat $x/etc/passwd")
    assert "/etc/passwd" in extract_absolute_paths("cat $FOO_1/etc/passwd")
    assert "/etc/passwd" in extract_absolute_paths("cat $(true)/etc/passwd")
    assert extract_absolute_paths("curl https://example.com/data") == []
    assert extract_absolute_paths('python -c "print((1+2)/3)"') == []

    for cmd in (
        "cat $x/etc/passwd",
        'cat "$x/etc/passwd"',
        "cat $(true)/etc/passwd",
        # 2. file:// URIs (raw and quote-obfuscated)
        "curl file:///etc/passwd",
        "curl f'i'le:///etc/passwd",
        "curl --url=FILE:///etc/passwd",
        # 3. PWD escape
        'cd "$(dirname "$PWD")" && ls',
        'cat "$PWD/../secret.txt"',
        # 4. Quote-obfuscated and schemeless SSRF targets
        "curl h't'tp://127.0.0.1:8080/",
        'curl "http""://169.254.169.254/latest/meta-data/"',
        "curl 169.254.169.254/latest/meta-data/",
        "curl 127.0.0.1:8080/admin",
        "curl [::1]:8080/",
        "curl localhost:8080/health",
        "curl metadata.google.internal/computeMetadata/v1/",
        "curl 127.1",
        # 5. Multiline command separators for eval / cd / rm
        "true\neval 'echo hi'",
        "true\ncd\nls",
        "true\ncd -",
        "echo ok\nrm -rf .",
    ):
        err = tool._guard_command(cmd, str(ws))
        assert err is not None, f"Expected safety guard to block: {cmd!r}"
        assert "blocked by safety guard" in err.lower()

    # Verify helper directly on obfuscated & schemeless targets
    assert contains_unsafe_network_or_file_target("curl file:///etc/passwd")[0] is True
    assert (
        contains_unsafe_network_or_file_target("curl h't'tp://127.0.0.1:8080/")[0]
        is True
    )
    assert (
        contains_unsafe_network_or_file_target(
            "curl 169.254.169.254/latest/meta-data/"
        )[0]
        is True
    )
    assert contains_unsafe_network_or_file_target("echo hello && ls subdir")[0] is False

    # Benign commands inside workspace remain allowed
    assert tool._guard_command("echo hi\npwd", str(ws)) is None
    assert tool._guard_command('python -c "print((1+2)/3)"', str(ws)) is None


# ---------------------------------------------------------------------------
# 2. annolid_run.py fail-closed mutation gate, write targets, --data YAML
# ---------------------------------------------------------------------------


def test_annolid_run_fail_closed_mutation_gate_write_targets_and_data_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    ws = tmp_path / "workspace"
    ro_dir = tmp_path / "readonly_root"
    outside = tmp_path / "outside"
    ws.mkdir()
    ro_dir.mkdir()
    outside.mkdir()

    # 1. Mutating commands & unknown verbs fail closed to True
    for mut_argv in (
        ["annotations", "relabel", str(ws), "old", "new"],
        ["annotations", "compact", str(ws)],
        ["annotations", "restore", str(ws / "snap.zip"), str(ws / "out")],
        ["annotations", "snapshot", str(ws)],
        ["annotations", "materialize", str(ws)],
        ["annotations", "split", str(ws), str(ws / "split")],
        ["annotations", "merge", str(ws / "a"), str(ws / "b"), str(ws / "out")],
        ["digital-twins", "clear", "--all"],
        ["digital-twins", "download", "mouse_pack"],
        ["digital-twins", "path", "mouse_pack", "--auto-download"],
        ["dinov3-models"],
        ["dinov3-models", "--model", "facebook/dinov3-vits16-pretrain-lvd1689m"],
        ["doctor", str(ws), "--compact"],
        ["unknown-future-subcommand", "run"],
        ["annotations", "unknown-verb", str(ws)],
        ["digital-twins", "unknown-verb"],
    ):
        assert AnnolidRunTool._is_mutating(mut_argv) is True, (
            f"Expected mutating=True for {mut_argv!r}"
        )

    # Known read-only commands remain non-mutating
    for ro_argv in (
        ["annotations", "diff", str(ws / "a"), str(ws / "b")],
        ["digital-twins", "list"],
        ["digital-twins", "verify"],
        ["digital-twins", "path", "mouse_pack"],
        ["dinov3-models", "--list"],
        ["colab", "status"],
        ["colab", "auth", "status"],
        ["colab", "drive", "ls"],
        ["runs", "list", "--json"],
        ["track-qc", str(ws / "tracks.csv"), "--json"],
        ["agent-status"],
    ):
        assert AnnolidRunTool._is_mutating(ro_argv) is False, (
            f"Expected mutating=False for {ro_argv!r}"
        )

    tool = AnnolidRunTool(allowed_dir=ws, allowed_read_roots=[ro_dir])

    # 2. Mutating positional write args & --cache-dir cannot target allowed_read_roots
    for blocked_write_argv in (
        ["annotations", "relabel", str(ro_dir), "mouse", "rat"],
        ["annotations", "compact", str(ro_dir)],
        ["annotations", "materialize", str(ro_dir)],
        ["annotations", "snapshot", str(ro_dir)],
        ["annotations", "restore", str(ro_dir / "snap.zip"), str(ro_dir / "restored")],
        ["annotations", "split", str(ro_dir), str(ro_dir / "split_out")],
        [
            "annotations",
            "merge",
            str(ro_dir / "a"),
            str(ro_dir / "b"),
            str(ro_dir / "merged"),
        ],
        ["doctor", str(ro_dir), "--fix"],
        ["digital-twins", "clear", "--all", "--cache-dir", str(ro_dir)],
        ["digital-twins", "download", "pack1", "--cache-dir", str(ro_dir)],
        ["dinov3-models", "--cache-dir", str(ro_dir)],
    ):
        with pytest.raises(PermissionError):
            tool._validate_argv_paths(
                blocked_write_argv,
                working_dir=ws,
                allow_mutation=True,
            )

    # Read-only --cache-dir on allowed_read_roots is permitted
    tool._validate_argv_paths(
        ["digital-twins", "list", "--cache-dir", str(ro_dir)],
        working_dir=ws,
        allow_mutation=False,
    )

    # 3. Nested YAML paths inside --data are inspected
    bad_data_yaml = ws / "data_escape.yaml"
    bad_data_yaml.write_text(
        f"path: {outside}\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["train", "yolo", "--data", str(bad_data_yaml)],
            working_dir=ws,
            allow_mutation=True,
        )

    rel_escape_yaml = ws / "data_rel_escape.yaml"
    rel_escape_yaml.write_text(
        "path: .\ntrain: ../outside/images\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["train", "yolo", "--data", str(rel_escape_yaml)],
            working_dir=ws,
            allow_mutation=True,
        )

    # Safe --data YAML inside allowed_read_roots passes
    (ro_dir / "images" / "train").mkdir(parents=True)
    good_data_yaml = ro_dir / "data.yaml"
    good_data_yaml.write_text(
        "path: .\ntrain: images/train\nnames:\n  0: mouse\n",
        encoding="utf-8",
    )
    tool._validate_argv_paths(
        ["train", "yolo", "--data", str(good_data_yaml)],
        working_dir=ws,
        allow_mutation=True,
    )

    # 4. In-process _run_cli monkeypatch contract preserved & restores cwd
    before_cwd = Path.cwd()
    monkeypatch.setattr(
        "annolid.core.agent.tools.annolid_run.annolid_run_main",
        lambda argv: (print("ok:" + " ".join(argv)), 0)[1],
    )
    out = json.loads(
        asyncio.run(tool.execute(argv=["agent-status"], working_dir=str(ws)))
    )
    assert out["ok"] is True
    assert "ok:agent-status" in out["stdout"]
    assert Path.cwd() == before_cwd


# ---------------------------------------------------------------------------
# 3. git.py exact read-only prefixes, global flag spoofing, gh DNS + -R/--repo
# ---------------------------------------------------------------------------


def test_git_and_gh_cli_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.git import GitCliTool, GitHubCliTool

    # Exact read-only matching for remote -v and branch --show-current
    assert GitCliTool._is_read_only(["remote", "-v"]) is True
    assert GitCliTool._is_read_only(["remote", "-v", "update", "--prune"]) is False
    assert GitCliTool._is_read_only(["branch", "--show-current"]) is True
    assert GitCliTool._is_read_only(["branch", "--show-current", "-D", "main"]) is False

    # Global flags before subcommand cannot spoof subcommand parsing
    assert (
        GitCliTool._has_dangerous_option(
            ["--namespace", "foo", "grep", "-O", "sh -c id", "x"]
        )
        is True
    )
    assert (
        GitCliTool._has_dangerous_option(
            ["--super-prefix", "sub/", "grep", "-f", "/etc/passwd", "x"]
        )
        is True
    )
    assert (
        GitCliTool._has_dangerous_option(
            ["--unknown-global", "foo", "grep", "-O", "sh -c id", "x"]
        )
        is True
    )
    assert (
        GitCliTool._has_dangerous_option(["--no-pager", "grep", "-O", "sh -c id", "x"])
        is True
    )
    assert (
        GitCliTool._has_dangerous_option(["--no-pager", "status", "--short"]) is False
    )

    # GitHubCliTool DNS rebinding check + -R/--repo HOST/OWNER/REPO validation
    def _fake_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        del port, family, type, proto, flags
        if host == "rebind.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 0))]
        if host == "public.example":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]
        raise socket.gaierror(f"offline cannot resolve {host}")

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)

    for bad_args in (
        ["pr", "list", "--hostname", "rebind.example"],
        ["pr", "list", "-R", "rebind.example/owner/repo"],
        ["pr", "list", "--repo", "127.0.0.1/owner/repo"],
        ["pr", "list", "--repo=169.254.169.254/owner/repo"],
        ["pr", "list", "-Rlocalhost:8080/owner/repo"],
        ["pr", "list", "-R", "https://10.0.0.1/owner/repo"],
    ):
        err = GitHubCliTool._dangerous_option_error(bad_args, allow_mutation=True)
        assert err is not None, f"Expected gh_cli to block {bad_args!r}"

    # Public host, offline unresolvable public host, and plain OWNER/REPO remain allowed
    assert (
        GitHubCliTool._dangerous_option_error(
            ["pr", "list", "--hostname", "public.example"], allow_mutation=False
        )
        is None
    )
    assert (
        GitHubCliTool._dangerous_option_error(
            ["pr", "list", "-R", "github.com/healthonrails/annolid"],
            allow_mutation=False,
        )
        is None
    )
    assert (
        GitHubCliTool._dangerous_option_error(
            ["pr", "list", "-R", "healthonrails/annolid"], allow_mutation=False
        )
        is None
    )


# ---------------------------------------------------------------------------
# 4. shell_sessions.py chunked reader, split-write buffer + workspace guard, loop cleanup
# ---------------------------------------------------------------------------


def test_shell_sessions_handles_over_64k_line_split_write_and_loop_cleanup(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.shell_sessions import (
        ShellSessionManager,
        get_shell_session_manager,
    )

    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. >64 KiB single line without newline must not crash _read_stream or deadlock
    async def _run_large_line() -> None:
        mgr = ShellSessionManager()
        cmd = f"{shlex.quote(sys.executable)} -c \"import sys; sys.stdout.write('A' * 131072); sys.stdout.flush()\""
        sess = await mgr.start(command=cmd, cwd=str(ws), timeout_s=10.0)
        for _ in range(100):
            polled = await mgr.poll(sess.session_id, wait_ms=50)
            if not polled.get("running"):
                break
        polled = await mgr.poll(sess.session_id)
        assert polled["status"] == "completed"
        assert polled["return_code"] == 0
        logged = await mgr.log(sess.session_id, tail_lines=100)
        assert "[stream-error]" not in logged["text"]
        assert logged["text"].count("A") == 131072

    asyncio.run(_run_large_line())

    # 2. Split stdin payloads and restrict_to_workspace escapes are blocked before reaching stdin
    async def _run_write_guards() -> None:
        mgr = ShellSessionManager()
        cmd = (
            f"{shlex.quote(sys.executable)} -u -c "
            "'import sys\nfor line in sys.stdin:\n    print(\"GOT:\" + line.strip(), flush=True)\n'"
        )
        sess = await mgr.start(
            command=cmd,
            cwd=str(ws),
            timeout_s=10.0,
            restrict_to_workspace=True,
            workspace_root=str(ws),
        )
        try:
            part1 = await mgr.write(sess.session_id, text="rm ", submit=False)
            assert part1["ok"] is True
            assert part1.get("buffered") is True

            part2 = await mgr.write(sess.session_id, text="-rf /\n", submit=False)
            assert part2["ok"] is False
            assert "blocked by safety guard" in part2["error"].lower()

            ssrf1 = await mgr.write(
                sess.session_id, text="curl http://169.254.", submit=False
            )
            assert ssrf1["ok"] is True
            ssrf2 = await mgr.write(
                sess.session_id, text="169.254/latest/", submit=True
            )
            assert ssrf2["ok"] is False
            assert "private_or_internal_url_target" in ssrf2["error"]

            ws_escape = await mgr.write(
                sess.session_id, text="cat /etc/passwd", submit=True
            )
            assert ws_escape["ok"] is False
            assert "safety guard" in ws_escape["error"].lower()

            ok_write = await mgr.write(
                sess.session_id, text="echo safe-inside-ws", submit=True
            )
            assert ok_write["ok"] is True
            await asyncio.sleep(0.15)
            logged = await mgr.log(sess.session_id, tail_lines=20)
            assert "GOT:echo safe-inside-ws" in logged["text"]
            assert "rm -rf" not in logged["text"]
        finally:
            await mgr.kill(sess.session_id)

    asyncio.run(_run_write_guards())

    # 3. Orphaned subprocess from a closed event loop is terminated when a new loop starts
    started_pids: list[int] = []

    async def _loop_one() -> None:
        mgr = get_shell_session_manager()
        cmd = f'{shlex.quote(sys.executable)} -c "import time; time.sleep(30)"'
        sess = await mgr.start(command=cmd, cwd=str(ws), timeout_s=0.0)
        assert sess.process.pid is not None
        started_pids.append(int(sess.process.pid))

    asyncio.run(_loop_one())
    assert len(started_pids) == 1
    orphan_pid = started_pids[0]

    async def _loop_two() -> None:
        _ = get_shell_session_manager()

    asyncio.run(_loop_two())
    # Reap/verify the SIGKILLed child from the closed event loop actually exited
    exited = False
    for _ in range(40):
        try:
            reaped_pid, _status = os.waitpid(orphan_pid, os.WNOHANG)
            if reaped_pid == orphan_pid:
                exited = True
                break
        except ChildProcessError:
            exited = True
            break
        try:
            os.kill(orphan_pid, 0)
        except ProcessLookupError:
            exited = True
            break
        except PermissionError:
            break
        time.sleep(0.05)
    assert exited is True


# ---------------------------------------------------------------------------
# 5. eval_start.py, training.py, nanobot.py safe names & scoped job process tool
# ---------------------------------------------------------------------------


def test_eval_start_segment_validation_and_workspace_scoped_job_process(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.eval_start import AnnolidEvalStartTool
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
    from annolid.core.agent.tools.shell_sessions import get_shell_session_manager
    from annolid.core.agent.tools.training import AnnolidTrainStartTool

    ws = tmp_path / "ws"
    ws.mkdir()
    data_yaml = ws / "data.yaml"
    data_yaml.write_text("train: images/train\nval: images/val\n", encoding="utf-8")
    weights = ws / "best.pt"
    weights.write_text("fake", encoding="utf-8")

    eval_tool = AnnolidEvalStartTool(allowed_dir=ws)
    for bad_name in (
        "../escape",
        "sub/name",
        "sub\\name",
        "bad\x00name",
        "C:evil",
        "-flag",
        "..",
    ):
        res_dino = json.loads(
            asyncio.run(
                eval_tool.execute(
                    model_family="dino_kpseg",
                    data=str(data_yaml),
                    weights=str(weights),
                    report_dir=str(ws / "reports"),
                    report_basename=bad_name,
                    allow_mutation=True,
                )
            )
        )
        assert res_dino["ok"] is False
        assert "report_basename" in res_dino["error"]

        res_yolo = json.loads(
            asyncio.run(
                eval_tool.execute(
                    model_family="yolo",
                    data=str(data_yaml),
                    weights=str(weights),
                    project=str(ws / "runs"),
                    run_name=bad_name,
                    allow_mutation=True,
                )
            )
        )
        assert res_yolo["ok"] is False
        assert "run_name" in res_yolo["error"]

    # Training tool also rejects unsafe run_name
    train_tool = AnnolidTrainStartTool(allowed_dir=ws)
    res_train = json.loads(
        asyncio.run(
            train_tool.execute(
                model="dino_kpseg",
                data=str(data_yaml),
                run_name="../escape",
                allow_mutation=True,
            )
        )
    )
    assert res_train["ok"] is False
    assert "run_name" in res_train["error"]

    # Workspace-restricted registry exposes scoped read/kill-only annolid_job_process
    # while keeping exec_start/exec_process omitted.
    async def _check_scoped_job_tool() -> None:
        reg = FunctionToolRegistry()
        await register_nanobot_style_tools(
            reg, allowed_dir=ws, restrict_runtime_to_workspace=True
        )
        assert reg.has("exec_start") is False
        assert reg.has("exec_process") is False
        assert reg.has("annolid_job_process") is True

        job_proc = reg.get("annolid_job_process")
        assert job_proc is not None
        assert "write" not in job_proc.parameters["properties"]["action"]["enum"]
        assert "submit" not in job_proc.parameters["properties"]["action"]["enum"]

        mgr = get_shell_session_manager()
        train_sess = await mgr.start(
            command=f"{shlex.quote(sys.executable)} -c \"import time; print('train-line', flush=True); time.sleep(5)\"",
            cwd=str(ws),
            owner="annolid_train_start",
        )
        host_sess = await mgr.start(
            command=f'{shlex.quote(sys.executable)} -c "import time; time.sleep(5)"',
            cwd=str(ws),
            owner="exec_start",
        )
        try:
            listed = json.loads(await job_proc.execute(action="list"))
            sids = {row["session_id"] for row in listed["sessions"]}
            assert train_sess.session_id in sids
            assert host_sess.session_id not in sids

            # Write/submit forbidden
            denied_write = json.loads(
                await job_proc.execute(
                    action="write", session_id=train_sess.session_id, text="hi"
                )
            )
            assert denied_write["ok"] is False
            assert denied_write["error"] == "write_disabled_in_workspace_mode"

            # Cannot poll/kill non-training/eval host sessions
            denied_host = json.loads(
                await job_proc.execute(action="poll", session_id=host_sess.session_id)
            )
            assert denied_host["ok"] is False
            assert denied_host["error"] == "session_not_accessible"

            # Can poll and kill managed training session
            polled_ok = json.loads(
                await job_proc.execute(action="poll", session_id=train_sess.session_id)
            )
            assert polled_ok["ok"] is True
            killed_ok = json.loads(
                await job_proc.execute(action="kill", session_id=train_sess.session_id)
            )
            assert killed_ok["ok"] is True
        finally:
            await mgr.kill(train_sess.session_id)
            await mgr.kill(host_sess.session_id)

    asyncio.run(_check_scoped_job_tool())


# ---------------------------------------------------------------------------
# 6. cron/service.py finally re-arm, lock + re-fetch by id, cross-thread arm
# ---------------------------------------------------------------------------


def test_cron_service_rearms_on_error_refetches_after_reload_and_threadsafe_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.cron import CronPayload, CronSchedule, CronService

    store_path = tmp_path / "cron" / "jobs.json"

    async def _run() -> None:
        # 1. on_timer re-arms timer in finally even if run_due_jobs raises
        svc_err = CronService(store_path=store_path)
        await svc_err.start()
        try:
            svc_err._timer_task = None

            async def _boom() -> int:
                raise RuntimeError("transient failure")

            monkeypatch.setattr(svc_err, "run_due_jobs", _boom)
            with pytest.raises(RuntimeError, match="transient failure"):
                await svc_err.on_timer()
            assert svc_err._timer_task is not None
        finally:
            await svc_err.stop()

        # When not running, on_timer must not arm a timer
        svc_stopped = CronService(store_path=tmp_path / "stopped_jobs.json")
        await svc_stopped.on_timer()
        assert svc_stopped._timer_task is None

        # 2. Concurrent store reload while on_job awaits must NOT leave stale next_run_at_ms
        reload_store_path = tmp_path / "reload_jobs.json"
        fire_count = {"n": 0}

        svc_reload: CronService

        async def _reloading_handler(job: Any) -> str:
            fire_count["n"] += 1
            # Simulate a concurrent disk reload creating fresh CronJob objects
            # with the old past-due next_run_at_ms while execute_job is in flight.
            svc_reload._load_store(force=True)
            await asyncio.sleep(0.01)
            return "ok"

        svc_reload = CronService(
            store_path=reload_store_path, on_job=_reloading_handler
        )
        job = svc_reload.add_job(
            name="periodic",
            schedule=CronSchedule(kind="every", every_ms=60_000),
            payload=CronPayload(message="tick"),
        )
        # Force job to be due now and persist so force reload loads past-due next_run_at_ms
        past_ms = int(time.time() * 1000) - 5_000
        job.state.next_run_at_ms = past_ms
        svc_reload._save_store()

        ran1 = await svc_reload.run_due_jobs()
        assert ran1 == 1
        assert fire_count["n"] == 1

        # Second immediate check must NOT re-fire (next_run_at_ms must be updated on live store)
        ran2 = await svc_reload.run_due_jobs()
        assert ran2 == 0
        assert fire_count["n"] == 1
        reloaded_jobs = CronService(store_path=reload_store_path).list_jobs()
        assert len(reloaded_jobs) == 1
        assert (reloaded_jobs[0].state.next_run_at_ms or 0) > past_ms + 30_000

        # 3. Calling add_job from another thread dispatches _arm_timer via call_soon_threadsafe
        svc_thread = CronService(store_path=tmp_path / "thread_jobs.json")
        await svc_thread.start()
        try:
            errors: list[Exception] = []

            def _worker() -> None:
                try:
                    svc_thread.add_job(
                        name="from-thread",
                        schedule=CronSchedule(kind="every", every_ms=60_000),
                        payload=CronPayload(message="hi"),
                    )
                except Exception as exc:
                    errors.append(exc)

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5.0)
            assert not errors
            # Yield to let call_soon_threadsafe callback run on event loop
            await asyncio.sleep(0.05)
            assert svc_thread.status()["jobs"] == 1
            assert svc_thread.status()["timer_armed"] is True
        finally:
            await svc_thread.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. update_manager/manager.py version pinning & verified staged artifact install
# ---------------------------------------------------------------------------


def test_update_manager_pins_version_and_verifies_staged_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.update_manager.manager as manager_mod
    from annolid.core.agent.update_manager.manager import (
        SignedUpdateManager,
        SignedUpdatePlan,
        _build_apply_commands,
    )
    from annolid.core.agent.update_manager.manifest import UpdateManifest
    from annolid.core.agent.update_manager.verify import VerificationResult

    # 1. _build_apply_commands pins version when provided, preserves default when omitted
    monkeypatch.setattr(manager_mod, "_has_pip_module", lambda: True)
    pinned = _build_apply_commands(
        install_mode="package",
        channel="stable",
        project="annolid",
        version="2.4.0",
    )
    assert pinned == [
        [sys.executable, "-m", "pip", "install", "--upgrade", "annolid==2.4.0"]
    ]

    unpinned = _build_apply_commands(
        install_mode="package",
        channel="stable",
        project="annolid",
    )
    assert unpinned == [
        [sys.executable, "-m", "pip", "install", "--upgrade", "annolid"]
    ]

    # 2. SignedUpdateManager.run verifies SHA-256 and installs verified local wheel
    whl_bytes = b"verified-wheel-payload"
    whl_sha = hashlib.sha256(whl_bytes).hexdigest()
    local_whl = tmp_path / "annolid-9.9.9-py3-none-any.whl"
    local_whl.write_bytes(whl_bytes)

    captured_cmds: list[list[str]] = []

    def _fake_run_step(**kwargs: Any) -> dict[str, Any]:
        captured_cmds.append(list(kwargs["command"]))
        return {
            "phase": kwargs["name"],
            "command": list(kwargs["command"]),
            "ok": True,
            "returncode": 0,
        }

    monkeypatch.setattr(manager_mod, "_run_step", _fake_run_step)

    stage_dir = tmp_path / "stage"
    good_plan = SignedUpdatePlan(
        channel="stable",
        project="annolid",
        current_version="1.0.0",
        manifest=UpdateManifest(
            project="annolid",
            channel="stable",
            version="9.9.9",
            release_date="",
            artifact_url=local_whl.as_uri(),
            artifact_sha256=whl_sha,
            signature="",
            signature_alg="none",
            source="",
        ),
        install_mode="package",
        source_root=".",
        commands=pinned,
        verification=VerificationResult(ok=True, reason="ok", details={}),
    )
    mgr = SignedUpdateManager(
        project="annolid", stage_dir=stage_dir, allow_file_urls=True
    )
    res_ok = mgr.run(good_plan, execute=True, run_post_check=False)
    assert res_ok["status"] == "updated"
    expected_staged = str((stage_dir / local_whl.name).resolve())
    assert len(captured_cmds) == 1
    assert expected_staged in captured_cmds[0]
    assert "annolid==2.4.0" not in captured_cmds[0]

    # 3. Mismatched SHA-256 fails closed before running pip/uv and leaves no tampered file
    captured_cmds.clear()
    bad_stage = tmp_path / "stage_bad"
    bad_plan = SignedUpdatePlan(
        channel="stable",
        project="annolid",
        current_version="1.0.0",
        manifest=UpdateManifest(
            project="annolid",
            channel="stable",
            version="9.9.9",
            release_date="",
            artifact_url=local_whl.as_uri(),
            artifact_sha256="0" * 64,
            signature="",
            signature_alg="none",
            source="",
        ),
        install_mode="package",
        source_root=".",
        commands=pinned,
        verification=VerificationResult(ok=True, reason="ok", details={}),
    )
    mgr_bad = SignedUpdateManager(
        project="annolid", stage_dir=bad_stage, allow_file_urls=True
    )
    res_bad = mgr_bad.run(bad_plan, execute=True, run_post_check=False)
    assert res_bad["status"] == "failed"
    assert res_bad["reason"] == "artifact_checksum_mismatch"
    assert captured_cmds == []
    assert list(bad_stage.iterdir()) == []


# ---------------------------------------------------------------------------
# 8. acp_stdio_bridge.py & subagent_orchestrator.py
# ---------------------------------------------------------------------------


def test_acp_stdio_bridge_rejects_overlapping_prompt_and_handles_cancelled_error(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.acp_stdio_bridge import ACPStdioBridge

    class _FakeHarness:
        def __init__(self) -> None:
            self.sent: list[tuple[str, str]] = []
            self.sent_event = asyncio.Event()

        def set_announce_callback(self, cb: Any) -> Any:
            del cb
            return None

        async def create_session(self, **_kw: Any) -> Any:
            return types.SimpleNamespace(session_id="h-1")

        async def send_message(self, sid: str, msg: str) -> bool:
            self.sent.append((sid, msg))
            self.sent_event.set()
            return True

        async def abort(self, sid: str) -> bool:
            del sid
            return True

        def list_sessions(self) -> dict[str, Any]:
            return {}

    async def _run() -> None:
        harness = _FakeHarness()
        bridge = ACPStdioBridge(
            manager=harness,  # type: ignore[arg-type]
            workspace=tmp_path,
            input_stream=io.StringIO(),
            output_stream=io.StringIO(),
        )
        created = await bridge.handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "newSession", "params": {}}
        )
        assert created is not None
        sid = created["result"]["sessionId"]

        # Start first prompt and wait until it is in flight
        first_task = asyncio.create_task(
            bridge.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "prompt",
                    "params": {"sessionId": sid, "prompt": "first prompt"},
                }
            )
        )
        await asyncio.wait_for(harness.sent_event.wait(), timeout=2.0)

        # Overlapping prompt must be rejected with busy JSON-RPC error without cancelling first
        second_resp = await bridge.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompt",
                "params": {"sessionId": sid, "prompt": "second prompt"},
            }
        )
        assert second_resp is not None
        assert second_resp["error"]["code"] == -32009
        assert "busy" in second_resp["error"]["message"].lower()
        assert not first_task.done()
        assert len(harness.sent) == 1

        # Complete first prompt cleanly
        await bridge._handle_session_announcement("h-1", "idle", "L", "done", "o")
        first_resp = await asyncio.wait_for(first_task, timeout=2.0)
        assert first_resp is not None
        assert first_resp["result"]["stopReason"] == "end_turn"

        # Cancelling the pending future directly must emit a JSON-RPC cancelled response
        harness.sent_event.clear()
        cancel_task = asyncio.create_task(
            bridge.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "prompt",
                    "params": {"sessionId": sid, "prompt": "to be cancelled"},
                }
            )
        )
        await asyncio.wait_for(harness.sent_event.wait(), timeout=2.0)
        sess = bridge._sessions[sid]
        assert sess.pending_prompt is not None
        sess.pending_prompt.cancel()
        cancel_resp = await asyncio.wait_for(cancel_task, timeout=2.0)
        assert cancel_resp is not None
        assert cancel_resp["id"] == 4
        assert cancel_resp["error"]["code"] == -32008
        assert "cancelled" in cancel_resp["error"]["message"].lower()
        assert sess.pending_prompt is None

    asyncio.run(_run())


def test_subagent_orchestrator_propagates_parent_tools_and_exec_cfg(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.config.schema import ExecToolConfig, ToolsConfig
    from annolid.core.agent.subagent_orchestrator import SubagentSwarmOrchestrator
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.core.agent.tools.sandboxed_shell import SandboxedExecTool

    digest = "a" * 64
    custom_image = f"example.invalid/custom-subagent@sha256:{digest}"

    async def _fake_llm(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"content": "ok"}

    # 1. Explicit tools_cfg propagation (exec config + deny policy)
    tools_cfg = ToolsConfig(
        profile="minimal",
        allow=["exec", "read_file"],
        exec=ExecToolConfig(
            timeout=19,
            container_image=custom_image,
            memory_limit="768m",
            cpus_limit="1.5",
            pids_limit=64,
        ),
    )
    orch_explicit = SubagentSwarmOrchestrator(
        tools=FunctionToolRegistry(),
        llm_callable=_fake_llm,
        model="fake-model",
        workspace=tmp_path,
        tools_cfg=tools_cfg,
    )
    mgr1 = orch_explicit.create_default_subagent_manager()
    assert mgr1 is not None
    sub_loop1 = asyncio.run(mgr1._loop_factory())  # type: ignore[arg-type]
    sub_exec1 = sub_loop1._tools.get("exec")
    assert isinstance(sub_exec1, SandboxedExecTool)
    assert sub_exec1.timeout == 19
    assert sub_exec1.container_image == custom_image
    assert sub_exec1.docker_memory_limit == "768m"
    assert sub_exec1.docker_cpus_limit == "1.5"
    assert sub_exec1.docker_pids_limit == 64
    assert not sub_loop1._tools.has("web_search")

    # 2. Automatic inference from parent's SandboxedExecTool when tools_cfg not passed directly
    parent_reg = FunctionToolRegistry()
    parent_reg.register(
        SandboxedExecTool(
            timeout=33,
            working_dir=str(tmp_path),
            container_image=custom_image,
            docker_memory_limit="256m",
            docker_pids_limit=99,
        )
    )
    orch_inferred = SubagentSwarmOrchestrator(
        tools=parent_reg,
        llm_callable=_fake_llm,
        model="fake-model",
        workspace=tmp_path,
    )
    mgr2 = orch_inferred.create_default_subagent_manager()
    assert mgr2 is not None
    sub_loop2 = asyncio.run(mgr2._loop_factory())  # type: ignore[arg-type]
    sub_exec2 = sub_loop2._tools.get("exec")
    assert isinstance(sub_exec2, SandboxedExecTool)
    assert sub_exec2.timeout == 33
    assert sub_exec2.container_image == custom_image
    assert sub_exec2.docker_memory_limit == "256m"
    assert sub_exec2.docker_pids_limit == 99


# ---------------------------------------------------------------------------
# 9. colab/packaging.py, behavior_classifier.py, maskrcnn_detectron2.py
# ---------------------------------------------------------------------------


def test_colab_packaging_drive_mount_check_and_predict_output_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.colab.models import ColabPredictRequest
    from annolid.colab.packaging import (
        build_remote_predict_command,
        build_remote_runner_script,
    )
    from annolid.engine.models.behavior_classifier import BehaviorClassifierPlugin
    from annolid.engine.models.maskrcnn_detectron2 import MaskRCNNDetectron2Plugin

    # 1. Generated runner script checks Drive mount root and creates DRIVE_JOB_DIR in both handlers
    script = build_remote_runner_script(
        job_id="j_drive",
        kind="predict",
        model="behavior_classifier",
        install_spec="annolid",
        remote_job_root="/content/annolid_jobs/j_drive",
        input_archive_remote_path="/content/annolid_jobs/j_drive/input.zip",
        remote_command=["annolid-run", "predict", "behavior_classifier"],
        drive_job_dir="/content/drive/MyDrive/Annolid/colab/j_drive",
    )
    compile(script, "runner_drive_check.py", "exec")
    assert 'Path("/content/drive/MyDrive")' in script
    assert script.count("DRIVE_JOB_DIR.mkdir(parents=True, exist_ok=True)") >= 2

    # 2. build_remote_predict_command passes output flags for behavior_classifier & maskrcnn_detectron2
    beh_cmd = build_remote_predict_command(
        ColabPredictRequest(
            model="behavior_classifier",
            source_path="/local/videos",
            weights="/local/best.pth",
            batch=4,
        ),
        remote_input_root="/content/job/input",
        remote_output_root="/content/job/output",
        source_entry="source",
        weights_entry="weights/best.pth",
    )
    assert "--output-csv" in beh_cmd
    assert "/content/job/output/behavior_classifier_predictions.csv" in beh_cmd
    assert "--output-dir" in beh_cmd and "/content/job/output" in beh_cmd

    mask_cmd = build_remote_predict_command(
        ColabPredictRequest(
            model="maskrcnn_detectron2",
            source_path="/local/frame.png",
            weights="/local/model.pth",
            dataset_dir="/local/coco",
        ),
        remote_input_root="/content/job/input",
        remote_output_root="/content/job/output",
        source_entry="source/frame.png",
        weights_entry="weights/model.pth",
        extra_dataset_entry="dataset_meta",
    )
    assert "--output-dir" in mask_cmd
    assert "/content/job/output/predictions" in mask_cmd

    # 3. BehaviorClassifierPlugin.predict writes CSV & JSON artifacts
    beh_plugin = BehaviorClassifierPlugin()
    beh_parser = argparse.ArgumentParser()
    beh_plugin.add_predict_args(beh_parser)
    beh_out_dir = tmp_path / "beh_out"
    beh_out_csv = tmp_path / "beh_custom.csv"
    beh_args = beh_parser.parse_args(
        [
            "--video-folder",
            str(tmp_path),
            "--checkpoint-path",
            str(tmp_path / "best.pth"),
            "--device",
            "cpu",
            "--output-dir",
            str(beh_out_dir),
            "--output-csv",
            str(beh_out_csv),
        ]
    )

    class _FakeBehDataset:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.label_mapping = {"grooming": 0, "rearing": 1}

        def get_num_classes(self) -> int:
            return 2

        def __len__(self) -> int:
            return 2

        def __getitem__(self, idx: int) -> tuple[int, int, str]:
            return (0, idx, f"clip_{idx}.mp4")

    fake_datasets_mod = types.ModuleType("annolid.behavior.data_loading.datasets")
    fake_datasets_mod.BehaviorDataset = _FakeBehDataset  # type: ignore[attr-defined]
    fake_inference_mod = types.ModuleType("annolid.behavior.inference")
    fake_inference_mod.predict = lambda model, loader, device: [  # type: ignore[attr-defined]
        ("clip_0.mp4", 0),
        ("clip_1.mp4", 1),
    ]
    fake_pipeline_mod = types.ModuleType("annolid.behavior.pipeline")
    fake_pipeline_mod.build_transform = lambda _b: None  # type: ignore[attr-defined]
    fake_pipeline_mod.load_classifier = lambda **_kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "annolid.behavior.data_loading.datasets", fake_datasets_mod
    )
    monkeypatch.setitem(sys.modules, "annolid.behavior.inference", fake_inference_mod)
    monkeypatch.setitem(sys.modules, "annolid.behavior.pipeline", fake_pipeline_mod)

    assert beh_plugin.predict(beh_args) == 0
    assert beh_out_csv.is_file()
    with beh_out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows == [
        {
            "video_name": "clip_0.mp4",
            "predicted_class": "0",
            "predicted_label": "grooming",
        },
        {
            "video_name": "clip_1.mp4",
            "predicted_class": "1",
            "predicted_label": "rearing",
        },
    ]
    beh_json = json.loads(
        (beh_out_dir / "behavior_classifier_predictions.json").read_text(
            encoding="utf-8"
        )
    )
    assert beh_json["num_predictions"] == 2

    # 4. MaskRCNNDetectron2Plugin.predict writes LabelMe copy, JSON, and CSV into output_dir
    mask_plugin = MaskRCNNDetectron2Plugin()
    mask_parser = argparse.ArgumentParser()
    mask_plugin.add_predict_args(mask_parser)
    img_path = tmp_path / "sample_frame.png"
    img_path.write_bytes(b"png")
    mask_out_dir = tmp_path / "mask_out"
    mask_args = mask_parser.parse_args(
        [
            "--dataset-dir",
            str(tmp_path),
            "--weights",
            str(tmp_path / "model.pth"),
            "--image",
            str(img_path),
            "--output-dir",
            str(mask_out_dir),
            "--no-display",
        ]
    )

    class _FakeMaskSegmentor:
        def __init__(self, **_kw: Any) -> None:
            self.model = None

        def on_image(self, image: str, display: bool = False) -> None:
            del display
            Path(image).with_suffix(".json").write_text(
                json.dumps(
                    {
                        "shapes": [
                            {
                                "label": "mouse",
                                "shape_type": "polygon",
                                "group_id": 1,
                                "score": 0.92,
                                "points": [[1, 2], [3, 4], [1, 4]],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

    fake_predict_mod = types.ModuleType("annolid.inference.predict")
    fake_predict_mod.Segmentor = _FakeMaskSegmentor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "annolid.inference.predict", fake_predict_mod)

    assert mask_plugin.predict(mask_args) == 0
    assert (mask_out_dir / "sample_frame.json").is_file()
    summary = json.loads(
        (mask_out_dir / "sample_frame_predictions.json").read_text(encoding="utf-8")
    )
    assert summary["num_shapes"] == 1
    with (mask_out_dir / "sample_frame_predictions.csv").open(
        "r", encoding="utf-8"
    ) as fh:
        mask_rows = list(csv.DictReader(fh))
    assert len(mask_rows) == 1
    assert mask_rows[0]["label"] == "mouse"
    assert mask_rows[0]["num_points"] == "3"


# ---------------------------------------------------------------------------
# 10. utils/llm_settings.py current Gemini default models
# ---------------------------------------------------------------------------


def test_llm_settings_replaces_retired_gemini_defaults() -> None:
    from annolid.utils import llm_settings

    defaults = llm_settings.default_settings()
    retired = {
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-2.0-flash-thinking-exp-01-21",
    }

    assert llm_settings._DEFAULT_MODEL_FALLBACKS["gemini"] == "gemini-2.5-flash"
    gem_preferred = defaults["gemini"]["preferred_models"]
    assert "gemini-2.5-flash" in gem_preferred
    assert "gemini-2.5-pro" in gem_preferred
    assert not (set(gem_preferred) & retired)
    assert defaults["profiles"]["behavior_agent"]["model"] not in retired
    assert defaults["profiles"]["polygon_agent"]["model"] not in retired
