"""Focused deterministic regression tests for Workstream C (agent runtime, security, sandbox, Colab)."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import socket
import stat
import sys
import threading
import time
import types
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    isolated_home = tmp_path / "_isolated_home"
    isolated_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(isolated_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: isolated_home))


# ---------------------------------------------------------------------------
# Item 1: tts_settings.settings_file_path + annolid_run glued/abbreviated flags
# ---------------------------------------------------------------------------


def test_tts_settings_file_path_dynamic_home_and_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.utils import tts_settings

    home_dir = tmp_path / "fake_home"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_dir))

    expected = home_dir / ".annolid" / "tts_settings.json"
    assert tts_settings.settings_file_path() == expected

    tts_settings.save_tts_settings({"engine": "pocket", "voice": "alba"})
    assert expected.is_file()
    loaded = tts_settings.load_tts_settings()
    assert loaded["engine"] == "pocket"

    custom_file = tmp_path / "override" / "custom_tts.json"
    monkeypatch.setattr(tts_settings, "_SETTINGS_FILE", custom_file)
    assert tts_settings.settings_file_path() == custom_file


def test_annolid_run_blocks_glued_short_flags_and_long_abbreviations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    home_dir = tmp_path / "home_outside"
    home_dir.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home_dir))

    tool = AnnolidRunTool(allowed_dir=ws)

    # Glued short flags must be caught as mutating and path-checked.
    assert tool._is_mutating(["runs", "list", f"-o{outside / 'leak.json'}"]) is True
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["runs", "list", f"-o{outside / 'leak.json'}"],
            working_dir=ws,
            allow_mutation=True,
        )
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["glitter2-export", f"-v{outside / 'secret.mp4'}"],
            working_dir=ws,
            allow_mutation=True,
        )

    # Argparse long-option prefix abbreviations must be caught.
    assert tool._is_mutating(["runs", "list", "--out-di", str(outside)]) is True
    assert tool._is_mutating(["model-zoo", "folder", "--cre"]) is True
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["runs", "list", "--out-di", str(outside)],
            working_dir=ws,
            allow_mutation=True,
        )
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["runs", "list", f"--out-di={outside}"],
            working_dir=ws,
            allow_mutation=True,
        )

    # Safe exact flags that happen to be prefixes of mutating/path flags remain allowed.
    assert tool._is_mutating(["runs", "list", "--json"]) is False
    assert tool._is_mutating(["model-zoo", "info", "--model", "yolov8n"]) is False
    tool._validate_argv_paths(
        ["runs", "list", "--json"],
        working_dir=ws,
        allow_mutation=False,
    )

    # `voice set` must resolve settings_file_path() without ImportError and enforce write root.
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(
            ["voice", "set", "--engine", "kokoro"],
            working_dir=ws,
            allow_mutation=True,
        )


# ---------------------------------------------------------------------------
# Item 2: google_auth blank path handling & ADC lock serialization
# ---------------------------------------------------------------------------


def test_google_auth_rejects_blank_paths_and_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.google_auth import GoogleOAuthHelper

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    cwd_dir.chmod(0o755)
    monkeypatch.chdir(cwd_dir)

    ok, reason = GoogleOAuthHelper.preflight(
        credentials_file="",
        token_file="",
        allow_interactive_auth=True,
    )
    assert ok is False
    assert "missing" in reason.lower()

    # Directory paths must not satisfy is_file() checks or get chmod'd to 0o600.
    ok_dir, _ = GoogleOAuthHelper.preflight(
        credentials_file=str(cwd_dir),
        token_file=str(cwd_dir),
        allow_interactive_auth=True,
    )
    assert ok_dir is False

    GoogleOAuthHelper.ensure_private_file(cwd_dir)
    assert stat.S_IMODE(cwd_dir.stat().st_mode) == 0o755

    with pytest.raises(ValueError, match="must not be blank"):
        GoogleOAuthHelper.get_credentials(
            credentials_file="",
            token_file="",
            scopes=list(GoogleOAuthHelper.COLAB_SCOPES),
            allow_interactive_auth=False,
        )
    assert stat.S_IMODE(cwd_dir.stat().st_mode) == 0o755


def test_google_auth_get_adc_credentials_serializes_concurrent_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.core.agent.tools.google_auth import GoogleOAuthHelper

    active = 0
    max_concurrent = 0
    state_lock = threading.Lock()

    class _FakeCreds:
        valid = True

        def refresh(self, _req: Any) -> None:
            return None

    fake_cloud_sdk = types.ModuleType("google.auth._cloud_sdk")
    fake_cloud_sdk.get_project_id = lambda: "real-project"  # type: ignore[attr-defined]

    def _fake_default(scopes=None, quota_project_id=None):
        nonlocal active, max_concurrent
        del scopes, quota_project_id
        with state_lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
        try:
            assert fake_cloud_sdk.get_project_id() is None
            time.sleep(0.05)
            return _FakeCreds(), None
        finally:
            with state_lock:
                active -= 1

    fake_google = types.ModuleType("google")
    fake_auth = types.ModuleType("google.auth")
    fake_google.auth = fake_auth  # type: ignore[attr-defined]
    fake_auth.default = _fake_default  # type: ignore[attr-defined]
    fake_auth._cloud_sdk = fake_cloud_sdk  # type: ignore[attr-defined]
    fake_transport = types.ModuleType("google.auth.transport")
    fake_requests = types.ModuleType("google.auth.transport.requests")
    fake_requests.Request = object  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.auth", fake_auth)
    monkeypatch.setitem(sys.modules, "google.auth._cloud_sdk", fake_cloud_sdk)
    monkeypatch.setitem(sys.modules, "google.auth.transport", fake_transport)
    monkeypatch.setitem(sys.modules, "google.auth.transport.requests", fake_requests)

    errors: list[Exception] = []

    def _worker() -> None:
        try:
            GoogleOAuthHelper.get_adc_credentials()
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert max_concurrent == 1
    assert fake_cloud_sdk.get_project_id() == "real-project"


# ---------------------------------------------------------------------------
# Item 3: shell.py & shell_sessions.py guards and env stripping
# ---------------------------------------------------------------------------


def test_shell_and_sessions_block_redirection_obfuscation_and_strip_signing_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.shell import ExecTool
    from annolid.core.agent.tools.shell_sessions import ShellSessionManager

    ws = tmp_path / "ws"
    ws.mkdir()
    tool = ExecTool(working_dir=str(ws), restrict_to_workspace=True)

    assert tool._guard_command("cat</etc/passwd", str(ws)) is not None
    assert tool._guard_command("cat<~/.ssh/id_rsa", str(ws)) is not None
    assert tool._guard_command("r''m -rf .", str(ws)) is not None
    assert tool._guard_command(r"r\m -rf .", str(ws)) is not None

    monkeypatch.setenv("ANNOLID_UPDATE_SIGNING_KEY", "super-secret-update-key")
    monkeypatch.setenv("CUSTOM_SIGNING_KEY", "another-secret")
    sanitized = tool._build_sanitized_env(ws)
    assert "ANNOLID_UPDATE_SIGNING_KEY" not in sanitized
    assert "CUSTOM_SIGNING_KEY" not in sanitized

    mgr = ShellSessionManager()
    assert mgr._guard_command("r''m -rf .") == "dangerous_command"
    assert mgr._guard_command(r"r\m -rf .") == "dangerous_command"

    async def _check_write() -> None:
        sess = await mgr.start(
            command=f"{sys.executable} -c 'import sys; sys.stdin.read()'",
            cwd=str(ws),
            timeout_s=5.0,
        )
        try:
            res_q = await mgr.write(sess.session_id, text="r''m -rf .", submit=True)
            res_b = await mgr.write(sess.session_id, text=r"r\m -rf .", submit=True)
            assert res_q["ok"] is False
            assert res_b["ok"] is False
        finally:
            await mgr.kill(sess.session_id)

    asyncio.run(_check_write())


# ---------------------------------------------------------------------------
# Item 4: google_drive split read/write roots + symlink scan guard
# ---------------------------------------------------------------------------


def test_google_drive_splits_read_write_roots_and_blocks_symlink_scan(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.google_drive import GoogleDriveTool

    ws = tmp_path / "ws"
    ro_dir = tmp_path / "readonly_data"
    secret_dir = tmp_path / "outside_secret"
    ws.mkdir()
    ro_dir.mkdir()
    secret_dir.mkdir()

    ro_video = ro_dir / "session_01.mp4"
    ro_video.write_bytes(b"video-data")
    outside_video = secret_dir / "private.mp4"
    outside_video.write_bytes(b"secret-video")
    symlink_video = ro_dir / "escaped.mp4"
    symlink_video.symlink_to(outside_video)

    tool = GoogleDriveTool(allowed_dir=ws, allowed_read_roots=[ro_dir])

    # Read from read-only root is allowed; write to read-only root is denied.
    assert (
        tool._resolve_local_path(str(ro_video), for_write=False) == ro_video.resolve()
    )
    with pytest.raises(PermissionError, match="outside allowed roots"):
        tool._resolve_local_path(str(ro_dir / "overwrite.mp4"), for_write=True)
    assert (
        tool._resolve_local_path(str(ws / "downloaded.mp4"), for_write=True)
        == (ws / "downloaded.mp4").resolve()
    )

    # Video batch scan must skip symlinks escaping allowed read roots.
    scanned = tool._scan_video_files(
        ro_dir,
        realtime_only=False,
        modified_within_hours=24,
        max_files=10,
    )
    assert scanned == [ro_video.resolve()]


# ---------------------------------------------------------------------------
# Item 5: git.py symbolic-ref, blame --contents/--ignore-revs-file, gh -t
# ---------------------------------------------------------------------------


def test_git_and_gh_cli_security_restrictions() -> None:
    from annolid.core.agent.tools.git import GitCliTool, GitHubCliTool

    assert GitCliTool._is_read_only(["symbolic-ref", "HEAD"]) is True
    assert GitCliTool._is_read_only(["symbolic-ref", "--short", "HEAD"]) is True
    assert (
        GitCliTool._is_read_only(["symbolic-ref", "HEAD", "refs/heads/main"]) is False
    )
    assert GitCliTool._is_read_only(["symbolic-ref", "-d", "HEAD"]) is False
    assert GitCliTool._is_read_only(["symbolic-ref", "--delete", "HEAD"]) is False

    assert (
        GitCliTool._has_dangerous_option(
            ["blame", "--contents", "/etc/passwd", "README.md"]
        )
        is True
    )
    assert (
        GitCliTool._has_dangerous_option(
            ["blame", "--contents=/etc/passwd", "README.md"]
        )
        is True
    )
    assert (
        GitCliTool._has_dangerous_option(
            ["blame", "--ignore-revs-file", "/etc/passwd", "README.md"]
        )
        is True
    )

    assert (
        GitHubCliTool._dangerous_option_error(
            ["auth", "status", "--show-token"], allow_mutation=False
        )
        is not None
    )
    assert (
        GitHubCliTool._dangerous_option_error(
            ["auth", "status", "-t"], allow_mutation=True
        )
        is not None
    )
    assert (
        GitHubCliTool._dangerous_option_error(
            ["auth", "status", "-ht"], allow_mutation=False
        )
        is not None
    )
    assert (
        GitHubCliTool._dangerous_option_error(["auth", "status"], allow_mutation=False)
        is None
    )


# ---------------------------------------------------------------------------
# Item 6: update_manager safe_urlopen, file:// policy, staged artifact install
# ---------------------------------------------------------------------------


def test_update_manager_rejects_unsafe_remote_urls_and_installs_staged_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.update_manager.manifest as manifest_mod
    from annolid.core.agent.update_manager.manager import SignedUpdatePlan
    from annolid.core.agent.update_manager.manifest import (
        UpdateManifest,
        fetch_channel_manifest,
    )
    from annolid.core.agent.update_manager.service import UpdateManagerService
    from annolid.core.agent.update_manager.verify import VerificationResult

    # Remote PyPI manifest carrying a file:// artifact URL must be rejected.
    bad_pypi = {
        "releases": {
            "9.9.9": [
                {
                    "filename": "annolid-9.9.9-py3-none-any.whl",
                    "url": "file:///etc/passwd",
                    "yanked": False,
                    "digests": {"sha256": "abc"},
                }
            ]
        }
    }

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *_a: Any) -> bool:
            return False

        def read(self, _n: int = -1) -> bytes:
            return json.dumps(bad_pypi).encode("utf-8")

    monkeypatch.setattr(manifest_mod, "urlopen", lambda _req, timeout=4.0: _FakeResp())
    with pytest.raises(RuntimeError, match="unsafe artifact URL"):
        fetch_channel_manifest(project="annolid", channel="stable")

    # Service rejects file:// from real remote manifests and private HTTPS SSRF targets.
    local_whl = tmp_path / "annolid-9.9.9-py3-none-any.whl"
    local_whl.write_bytes(b"wheel-bytes")
    sha = hashlib.sha256(b"wheel-bytes").hexdigest()

    def _make_plan(url: str, source: str) -> SignedUpdatePlan:
        return SignedUpdatePlan(
            channel="stable",
            project="annolid",
            current_version="1.0.0",
            manifest=UpdateManifest(
                project="annolid",
                channel="stable",
                version="9.9.9",
                release_date="",
                artifact_url=url,
                artifact_sha256=sha,
                signature="",
                signature_alg="none",
                source=source,
            ),
            install_mode="package",
            source_root=".",
            commands=[[sys.executable, "-m", "pip", "install", "--upgrade", "annolid"]],
            verification=VerificationResult(ok=True, reason="ok", details={}),
        )

    captured_plans: list[SignedUpdatePlan] = []

    class _RecordingManager:
        def __init__(self, plan: SignedUpdatePlan) -> None:
            self._plan = plan

        def stage(self, **_kw: Any) -> SignedUpdatePlan:
            return self._plan

        def run(self, plan: SignedUpdatePlan, **_kw: Any) -> dict[str, Any]:
            captured_plans.append(plan)
            return {"status": "updated", "pipeline": []}

    remote_file_plan = _make_plan(
        local_whl.as_uri(), "https://pypi.org/pypi/annolid/json"
    )
    svc = UpdateManagerService(
        project="annolid",
        manager=_RecordingManager(remote_file_plan),  # type: ignore[arg-type]
        stage_dir=tmp_path / "stage",
    )
    blocked_file = svc.download_and_verify_artifact(remote_file_plan, execute=True)
    assert blocked_file["ok"] is False
    assert "file://" in blocked_file["error"]

    ssrf_plan = _make_plan(
        "https://169.254.169.254/latest/meta-data",
        "https://pypi.org/pypi/annolid/json",
    )
    blocked_ssrf = svc.download_and_verify_artifact(ssrf_plan, execute=True)
    assert blocked_ssrf["ok"] is False

    # When executing package mode with an explicitly allowed local artifact,
    # run_transaction installs the verified staged artifact path directly.
    local_plan = _make_plan(local_whl.as_uri(), "")
    svc_local = UpdateManagerService(
        project="annolid",
        manager=_RecordingManager(local_plan),  # type: ignore[arg-type]
        stage_dir=tmp_path / "stage_ok",
        allow_file_urls=True,
    )
    tx = svc_local.run_transaction(execute=True)
    assert tx["status"] == "updated"
    assert len(captured_plans) == 1
    staged_expected = str((tmp_path / "stage_ok" / local_whl.name).resolve())
    assert any(staged_expected in cmd for cmd in captured_plans[0].commands)
    assert all("annolid" != cmd[-1] for cmd in captured_plans[0].commands)


# ---------------------------------------------------------------------------
# Item 7: antigravity_cli_provider input_image, sandbox, path filter, effort
# ---------------------------------------------------------------------------


def test_antigravity_cli_provider_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.providers.antigravity_cli_provider as agy_mod

    assert agy_mod.normalize_antigravity_model_and_effort("", "max") == (
        "gemini-4-neon-max",
        "",
    )

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    valid_png = img_dir / "frame.png"
    valid_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    secret_dir = tmp_path / "ssh"
    secret_dir.mkdir()
    secret_key = secret_dir / "id_rsa"
    secret_key.write_text("PRIVATE KEY", encoding="utf-8")

    extracted = agy_mod._extract_images_from_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_path": str(valid_png)},
                    {"type": "input_image", "image_path": str(secret_key)},
                ],
            }
        ],
        temp_dir=tmp_path / "tmp_extract",
    )
    assert extracted == [str(valid_png.resolve())]

    # run_antigravity_cli_prompt forwards --sandbox and rejects non-image paths for --add-dir.
    captured_cmds: list[list[str]] = []

    def _fake_subproc_run(cmd: list[str], **_kwargs: Any) -> Any:
        captured_cmds.append(list(cmd))

        class _Done:
            returncode = 0
            stdout = json.dumps({"status": "SUCCESS", "response": "ok"})
            stderr = ""

        return _Done()

    monkeypatch.setattr(
        agy_mod, "resolve_antigravity_cli_executable", lambda _p: "/usr/bin/agy"
    )
    monkeypatch.setattr(agy_mod.subprocess, "run", _fake_subproc_run)

    res = agy_mod.run_antigravity_cli_prompt(
        prompt="inspect",
        workdir=str(tmp_path),
        sandbox="read-only",
        image_paths=[str(valid_png), str(secret_key)],
    )
    assert res["text"] == "ok"
    assert "--sandbox" in captured_cmds[0]
    assert str(img_dir.resolve()) in captured_cmds[0]
    assert str(secret_dir.resolve()) not in captured_cmds[0]

    # Configured reasoning_effort survives chat(model=...) override and sandbox is forwarded.
    fake_cfg = types.SimpleNamespace(
        model="gemini-4-neon",
        params={
            "reasoning_effort": "xhigh",
            "sandbox": "read-only",
            "workdir": str(tmp_path),
        },
    )
    resolved = agy_mod.resolve_antigravity_cli(fake_cfg)
    assert resolved.model == "gemini-4-neon-xhigh"
    assert resolved.configured_reasoning_effort == "xhigh"

    seen_kwargs: dict[str, Any] = {}

    def _fake_runner(**kwargs: Any) -> dict[str, Any]:
        seen_kwargs.update(kwargs)
        return {"text": "done", "usage": {}}

    provider = agy_mod.AntigravityCLIProvider(resolved=resolved, runner=_fake_runner)
    resp = asyncio.run(
        provider.chat(
            messages=[{"role": "user", "content": "hi"}],
            model="custom-model",
        )
    )
    assert resp.content == "done"
    assert seen_kwargs["reasoning_effort"] == "xhigh"
    assert seen_kwargs["sandbox"] == "read-only"


# ---------------------------------------------------------------------------
# Item 8: loop.py, unified_provider.py, subagent.py, ContextVar routing
# ---------------------------------------------------------------------------


def test_agent_loop_approval_consolidation_mcp_subagent_and_contextvar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.loop import AgentLoop
    from annolid.core.agent.providers.unified_provider import UnifiedLLMProvider
    from annolid.core.agent.subagent import SubagentManager
    from annolid.core.agent.tools import FunctionToolRegistry
    from annolid.core.agent.tools.messaging import MessageTool
    import annolid.core.agent.tools.mcp as mcp_mod

    # 1. Anthropic converter guarantees non-empty user message for system-only inputs.
    provider = UnifiedLLMProvider(
        api_key="test",
        api_base="https://api.anthropic.com",
        default_model="claude-3-5-sonnet",
    )
    sys_prompt, merged = provider._convert_messages_for_anthropic(
        [{"role": "system", "content": "Only system instructions"}]
    )
    assert "Only system instructions" in sys_prompt
    assert merged and merged[0]["role"] == "user"

    # 2. _request_memory_consolidation passes 4th on_token=None arg AND a user message.
    seen_consolidation: dict[str, Any] = {}

    async def _strict_4_arg_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Any,
    ) -> dict[str, Any]:
        seen_consolidation["messages"] = list(messages)
        seen_consolidation["on_token"] = on_token
        seen_consolidation["model"] = model
        del tools
        return {
            "content": '{"history_entry":"[2026-01-01 00:00] note","memory_update":"ok"}'
        }

    approval_cb = lambda _n, _a: True  # noqa: E731
    loop = AgentLoop(
        tools=FunctionToolRegistry(),
        llm_callable=_strict_4_arg_llm,
        model="fake-model",
        workspace=str(tmp_path),
        tool_approval_callback=approval_cb,
    )

    cons_res = asyncio.run(
        loop._request_memory_consolidation(
            transcript="user: hello\nassistant: world",
            current_memory="old",
        )
    )
    assert cons_res["memory_update"] == "ok"
    assert seen_consolidation["on_token"] is None
    assert any(m.get("role") == "user" for m in seen_consolidation["messages"])

    # 3. _create_default_subagent_manager forwards tool_approval_callback.
    sub_mgr = loop._create_default_subagent_manager()
    assert sub_mgr is not None
    sub_loop = asyncio.run(sub_mgr._loop_factory())  # type: ignore[arg-type]
    assert sub_loop._tool_approval_callback is approval_cb

    # 4. _connect_mcp cleans up on CancelledError and _disconnect_mcp unregisters MCP tools.
    async def _check_mcp_cleanup() -> None:
        reg = FunctionToolRegistry()

        class _DummyMcpTool:
            name = "mcp_dummy"
            description = "dummy"
            parameters = {"type": "object", "properties": {}}

            async def execute(self, **_kw: Any) -> str:
                return "ok"

        mcp_loop = AgentLoop(
            tools=reg,
            llm_callable=_strict_4_arg_llm,
            model="fake-model",
            workspace=str(tmp_path),
            mcp_servers={"srv": {"command": "echo"}},
        )

        async def _cancel_connect(_servers: Any, tools: Any, _stack: Any) -> None:
            tools.register(_DummyMcpTool())
            raise asyncio.CancelledError()

        monkeypatch.setattr(mcp_mod, "connect_mcp_servers", _cancel_connect)
        with pytest.raises(asyncio.CancelledError):
            await mcp_loop._connect_mcp()
        assert mcp_loop._mcp_stack is None
        assert not reg.has("mcp_dummy")

        async def _ok_connect(_servers: Any, tools: Any, _stack: Any) -> None:
            tools.register(_DummyMcpTool())

        monkeypatch.setattr(mcp_mod, "connect_mcp_servers", _ok_connect)
        await mcp_loop._connect_mcp()
        assert reg.has("mcp_dummy")
        await mcp_loop._disconnect_mcp()
        assert not reg.has("mcp_dummy")

    asyncio.run(_check_mcp_cleanup())

    # 5. SubagentManager._run_subagent closes subagent loop in finally.
    closed_flag = {"closed": False}

    class _FakeSubLoop:
        async def run(self, *_a: Any, **_kw: Any) -> Any:
            raise RuntimeError("boom")

        async def close(self) -> None:
            closed_flag["closed"] = True

    sm = SubagentManager(loop_factory=lambda: _FakeSubLoop())  # type: ignore[arg-type]
    out = asyncio.run(sm.run_inline("do task"))
    assert "boom" in out
    assert closed_flag["closed"] is True

    # 6. Concurrent AgentLoop turns isolate MessageTool routing via ContextVar.
    delivered: list[tuple[str, str, str]] = []
    shared_registry = FunctionToolRegistry()
    shared_registry.register(
        MessageTool(
            send_callback=lambda ch, cid, content: delivered.append((ch, cid, content))
        )
    )
    barrier = asyncio.Event()
    started_count = 0

    async def _concurrent_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Any = None,
    ) -> dict[str, Any]:
        nonlocal started_count
        del tools, model, on_token
        has_tool_reply = any(m.get("role") == "tool" for m in messages)
        if has_tool_reply:
            return {"content": "sent"}
        started_count += 1
        if started_count == 2:
            barrier.set()
        await barrier.wait()
        user_txt = str(messages[-1].get("content") or "")
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{user_txt}",
                    "name": "message",
                    "arguments": {"content": f"reply-{user_txt}"},
                }
            ],
        }

    shared_loop = AgentLoop(
        tools=shared_registry,
        llm_callable=_concurrent_llm,
        model="fake",
        workspace=str(tmp_path),
    )

    async def _run_pair() -> None:
        await asyncio.gather(
            shared_loop.run("A", session_id="sA", channel="slack", chat_id="chat-A"),
            shared_loop.run("B", session_id="sB", channel="telegram", chat_id="chat-B"),
        )

    asyncio.run(_run_pair())
    assert ("slack", "chat-A", "reply-A") in delivered
    assert ("telegram", "chat-B", "reply-B") in delivered


# ---------------------------------------------------------------------------
# Item 9: cron/service.py task separation + past-due unrun "at" preservation
# ---------------------------------------------------------------------------


def test_cron_service_does_not_cancel_running_job_and_preserves_past_due_at(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.cron import CronPayload, CronSchedule, CronService

    store_path = tmp_path / "cron" / "jobs.json"

    async def _run() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        slow_completed = asyncio.Event()
        completed: list[str] = []

        async def _on_job(job: Any) -> str:
            if job.name == "slow-job":
                started.set()
                await release.wait()
            completed.append(job.name)
            if job.name == "slow-job":
                slow_completed.set()
            return "ok"

        svc = CronService(store_path=store_path, on_job=_on_job)
        await svc.start()
        try:
            now_ms = int(time.time() * 1000)
            svc.add_job(
                name="slow-job",
                schedule=CronSchedule(kind="at", at_ms=now_ms + 80),
                payload=CronPayload(message="slow"),
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)

            # Mutating the schedule while slow-job is running must NOT cancel slow-job.
            other = svc.add_job(
                name="other-job",
                schedule=CronSchedule(kind="every", every_ms=60_000),
                payload=CronPayload(message="other"),
            )
            svc.enable_job(other.id, enabled=False)
            svc.remove_job(other.id)

            release.set()
            await asyncio.wait_for(slow_completed.wait(), timeout=2.0)
            assert "slow-job" in completed

            # External edit with a past-due unrun `at` job must preserve next_run_at_ms.
            past_ms = int(time.time() * 1000) - 5_000
            disk_payload = {
                "version": 1,
                "jobs": [
                    {
                        "id": "past-at-1",
                        "name": "past-at-job",
                        "enabled": True,
                        "schedule": {"kind": "at", "atMs": past_ms},
                        "payload": {"kind": "agent_turn", "message": "catchup"},
                        "state": {
                            "nextRunAtMs": past_ms,
                            "lastRunAtMs": None,
                            "lastStatus": None,
                            "lastError": None,
                        },
                        "createdAtMs": past_ms - 1000,
                        "updatedAtMs": past_ms - 1000,
                        "deleteAfterRun": False,
                    }
                ],
            }
            store_path.write_text(json.dumps(disk_payload), encoding="utf-8")
            os.utime(store_path, (time.time() + 10, time.time() + 10))
            assert svc._refresh_from_disk_if_modified() is True
            jobs = svc.list_jobs()
            assert len(jobs) == 1
            assert jobs[0].state.next_run_at_ms == past_ms
            ran = await svc.run_due_jobs()
            assert ran == 1
            assert "past-at-job" in completed
        finally:
            await svc.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Item 10: acp_stdio_bridge concurrent request dispatch + cancel cleanup
# ---------------------------------------------------------------------------


def test_acp_stdio_bridge_cancels_in_flight_prompt_and_ignores_late_announcement(
    tmp_path: Path,
) -> None:
    import queue
    from annolid.core.agent.acp_stdio_bridge import ACPStdioBridge

    class _FakeHarness:
        def __init__(self) -> None:
            self.callback: Any = None
            self.aborted: list[str] = []
            self.sent_event = threading.Event()

        def set_announce_callback(self, cb: Any) -> Any:
            prev = self.callback
            self.callback = cb
            return prev

        async def create_session(self, **_kw: Any) -> Any:
            return types.SimpleNamespace(session_id="harness-1")

        async def send_message(self, _sid: str, _msg: str) -> bool:
            self.sent_event.set()
            return True

        async def abort(self, sid: str) -> bool:
            self.aborted.append(sid)
            return True

        def list_sessions(self) -> dict[str, Any]:
            return {}

    class _QueueReader:
        def __init__(self, q: "queue.Queue[str]") -> None:
            self._q = q

        def readline(self) -> str:
            return self._q.get()

    class _NotifyingStringIO(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.on_write: Any = None

        def write(self, s: str) -> int:
            written = super().write(s)
            if self.on_write is not None:
                self.on_write()
            return written

    in_q: "queue.Queue[str]" = queue.Queue()
    out_buf = _NotifyingStringIO()
    harness = _FakeHarness()
    bridge = ACPStdioBridge(
        manager=harness,  # type: ignore[arg-type]
        workspace=tmp_path,
        input_stream=_QueueReader(in_q),  # type: ignore[arg-type]
        output_stream=out_buf,
    )

    async def _run() -> None:
        session_created = asyncio.Event()
        out_buf.on_write = lambda: session_created.set() if bridge._sessions else None
        in_q.put(
            json.dumps(
                {"jsonrpc": "2.0", "id": 1, "method": "newSession", "params": {}}
            )
            + "\n"
        )
        serve_task = asyncio.create_task(bridge.serve())

        await asyncio.wait_for(session_created.wait(), timeout=2.0)
        assert bridge._sessions
        session_id = next(iter(bridge._sessions))

        # Start blocking prompt, wait until delivered, then send cancel and shutdown.
        in_q.put(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "prompt",
                    "params": {"sessionId": session_id, "prompt": "long task"},
                }
            )
            + "\n"
        )
        await asyncio.to_thread(harness.sent_event.wait, 2.0)
        assert harness.sent_event.is_set()

        in_q.put(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "cancel",
                    "params": {"sessionId": session_id},
                }
            )
            + "\n"
        )
        in_q.put(
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "shutdown", "params": {}})
            + "\n"
        )
        rc = await asyncio.wait_for(serve_task, timeout=3.0)
        assert rc == 0

        # State cleared in finally and late announcement does not raise InvalidStateError.
        sess = bridge._sessions[session_id]
        assert sess.pending_prompt is None
        assert sess.active_request_id is None
        await bridge._handle_session_announcement("harness-1", "idle", "L", "late", "o")

    asyncio.run(_run())
    rows = [
        json.loads(line) for line in out_buf.getvalue().splitlines() if line.strip()
    ]
    by_id = {row["id"]: row for row in rows if "id" in row}
    assert by_id[2]["result"]["stopReason"] == "cancelled"
    assert by_id[3]["result"] == {}
    assert by_id[4]["result"]["shutdown"] is True
    assert harness.aborted == ["harness-1"]


# ---------------------------------------------------------------------------
# Item 11: zulip, whatsapp, email channel/tools, box tool/utils
# ---------------------------------------------------------------------------


def test_zulip_whatsapp_email_and_box_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.bus import MessageBus
    from annolid.core.agent.channels.email import EmailChannel
    from annolid.core.agent.channels.whatsapp import WhatsAppChannel
    from annolid.core.agent.channels.zulip import ZulipChannel
    from annolid.core.agent.config.schema import EmailChannelConfig
    from annolid.core.agent.tools.box import BoxTool
    from annolid.core.agent.tools.email import ListEmailsTool
    from annolid.utils.box import BoxApiError, download_file as utils_box_download

    # 1. Zulip sets _anchor_initialized when loading valid last_message_id checkpoint.
    cursor_path = tmp_path / "zulip_cursor.json"
    cursor_path.write_text(json.dumps({"last_message_id": 42}), encoding="utf-8")
    zulip_ch = ZulipChannel(
        {"server_url": "https://zulip.example", "user": "u@e", "api_key": "k"},
        MessageBus(),
    )
    zulip_ch._cursor_state_path = str(cursor_path)
    zulip_ch._cursor_state_loaded = False
    zulip_ch._anchor_initialized = False
    zulip_ch._load_cursor_state()
    assert zulip_ch._last_message_id == 42
    assert zulip_ch._anchor_initialized is True

    # 2. WhatsApp blocks raw display-name fallback strings ("me", "self", "you") and unverified bridge DMs.
    wa_ch = WhatsAppChannel(
        {"bridge_url": "ws://127.0.0.1:3001", "allow_from": ["15551234567"]},
        MessageBus(),
    )
    for spoof in ("me", "self", "you", "Message yourself"):
        assert wa_ch.is_allowed(spoof) is False

    async def _check_wa() -> None:
        assert (
            await wa_ch.ingest(sender_id="me", chat_id="me", content="spoofed") is False
        )
        assert (
            await wa_ch.ingest(
                sender_id="Message yourself",
                chat_id="attacker@s.whatsapp.net",
                content="spoofed",
            )
            is False
        )
        # Inbound bridge event with display name "Message yourself" without is_self_chat=True is rejected.
        await wa_ch._handle_bridge_message(
            json.dumps(
                {
                    "type": "message",
                    "id": "m-spoof",
                    "sender": "Message yourself",
                    "chat_id": "Message yourself",
                    "content": "hi",
                    "direction": "in",
                    "isGroup": False,
                }
            )
        )
        with pytest.raises(asyncio.TimeoutError):
            await wa_ch.bus.consume_inbound(timeout_s=0.05)

        # Explicit verified self-chat succeeds.
        assert (
            await wa_ch.ingest(
                sender_id="15550000000",
                chat_id="15550000000",
                content="self note",
                metadata={"is_group": False, "is_self_chat": True},
            )
            is True
        )

    asyncio.run(_check_wa())

    # 3. EmailChannel uses _cfg (supports EmailChannelConfig), checks is_allowed before \Seen, closes IMAP.
    seen_calls: list[Any] = []
    closed_events: list[str] = []

    class _FakeImap:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def login(self, _u: str, _p: str) -> tuple[str, list[bytes]]:
            return "OK", []

        def select(self, _box: str) -> tuple[str, list[bytes]]:
            return "OK", []

        def search(self, _cs: Any, _crit: str) -> tuple[str, list[bytes]]:
            return "OK", [b"1 2"]

        def fetch(self, num: bytes, _spec: str) -> tuple[str, list[Any]]:
            if num == b"1":
                raw = b"From: stranger@evil.test\r\nSubject: Hi\r\n\r\nNope"
                return "OK", [(b"1", raw)]
            return "OK", [b"non-tuple-entry"]

        def store(self, num: bytes, op: str, flags: str) -> tuple[str, list[bytes]]:
            seen_calls.append((num, op, flags))
            return "OK", []

        def close(self) -> None:
            closed_events.append("close")

        def logout(self) -> None:
            closed_events.append("logout")

    monkeypatch.setattr("imaplib.IMAP4_SSL", _FakeImap)
    email_cfg = EmailChannelConfig(
        enabled=True,
        imap_host="imap.example.test",
        imap_port=993,
        smtp_host="smtp.example.test",
        smtp_port=587,
        user="bot@example.test",
        password="secret",
        allow_from=["trusted@example.test"],
    )
    email_ch = EmailChannel(email_cfg, MessageBus())
    asyncio.run(email_ch._poll_imap())
    assert seen_calls == []
    assert closed_events == ["close", "logout"]

    # ListEmailsTool guards non-tuple msg_data[0] and closes IMAP in finally.
    closed_events.clear()
    list_tool = ListEmailsTool(
        imap_host="imap.example.test", user="bot@example.test", password="secret"
    )
    list_out = asyncio.run(list_tool.execute(count=5, unread_only=True))
    assert "stranger@evil.test" in list_out
    assert closed_events == ["close", "logout"]

    # 4. BoxTool offloads ensure_access_token via to_thread, atomic download, and list conflicts.
    ws = tmp_path / "box_ws"
    ws.mkdir()
    src_file = ws / "report.txt"
    src_file.write_text("hello box", encoding="utf-8")

    box_tool = BoxTool(access_token="tok", allowed_dir=ws)
    token_threads: list[int] = []
    main_tid = threading.get_ident()

    def _track_token() -> str:
        token_threads.append(threading.get_ident())
        return "tok"

    monkeypatch.setattr(box_tool._client, "ensure_access_token", _track_token)
    monkeypatch.setattr(
        box_tool._client, "download_file_content", lambda file_id: b"binary-payload"
    )
    dl_json = json.loads(
        asyncio.run(
            box_tool.execute(
                "download_file",
                file_id="123",
                destination_path=str(ws / "out.bin"),
            )
        )
    )
    assert dl_json["ok"] is True
    assert (ws / "out.bin").read_bytes() == b"binary-payload"
    assert token_threads and token_threads[0] != main_tid

    def _raise_list_conflict(**_kw: Any) -> dict[str, Any]:
        raise BoxApiError(
            status=409,
            message="conflict",
            payload={"context_info": {"conflicts": [{"id": "file-99"}]}},
        )

    uploaded_versions: list[str] = []
    monkeypatch.setattr(box_tool._client, "upload_file_content", _raise_list_conflict)
    monkeypatch.setattr(
        box_tool._client,
        "upload_file_version",
        lambda file_id, source_path: (
            uploaded_versions.append(file_id) or {"entries": [{"id": file_id}]}
        ),
    )
    up_json = json.loads(
        asyncio.run(
            box_tool.execute(
                "upload_file",
                folder_id="0",
                file_path=str(src_file),
                overwrite=True,
            )
        )
    )
    assert up_json["ok"] is True
    assert uploaded_versions == ["file-99"]

    util_out = utils_box_download(box_tool._client, "123", ws / "util_out.bin")
    assert util_out.read_bytes() == b"binary-payload"


# ---------------------------------------------------------------------------
# Item 12: codex ws py3.10, security_network, live_web, tool_call_utils,
#          swarm, external_agents, background_chat
# ---------------------------------------------------------------------------


def test_runtime_provider_network_swarm_and_external_agent_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import annolid.core.agent.external_agents as ext_mod
    import annolid.core.agent.gui_backend.live_web as live_web_mod
    import annolid.core.agent.providers.background_chat as bg_mod
    import annolid.core.agent.providers.openai_codex_provider as codex_mod
    import annolid.core.agent.security_network as net_mod
    import annolid.core.agent.swarm as swarm_mod
    import annolid.core.agent.tool_call_utils as tc_mod

    # 1. openai_codex_provider does not rely on Python 3.11+ asyncio.timeout.
    codex_src = Path(codex_mod.__file__).read_text(encoding="utf-8")
    assert "asyncio.timeout(" not in codex_src

    # 2. security_network: default=None ContextVar, bytes host, gaierror on family mismatch.
    assert net_mod._PINNED_HOST_IPS.get() is None
    with net_mod.pin_public_url_dns("https://example.com/path", ("93.184.216.34",)):
        infos = socket.getaddrinfo(b"example.com", 443, socket.AF_INET)
        assert infos and infos[0][4][0] == "93.184.216.34"
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("example.com", 443, socket.AF_INET6)

    # 3. live_web._clean_location splits case-insensitively.
    assert live_web_mod._clean_location("Ithaca TODAY please") == "Ithaca"
    assert live_web_mod._clean_location("Boston FORECAST") == "Boston"

    # 4. tool_call_utils caps left|right total length to <= 64 chars.
    combined_id = tc_mod.sanitize_tool_call_id("a" * 60 + "|" + "b" * 60)
    assert "|" in combined_id
    assert len(combined_id) <= 64

    # 5. swarm: strip <think> before TASK COMPLETE, newest 6 turns, clear stale error.
    assert (
        swarm_mod.SwarmManager._is_task_complete_signal(
            "<think>Maybe say TASK COMPLETE later</think> Still analyzing."
        )
        is False
    )
    assert (
        swarm_mod.SwarmManager._is_task_complete_signal(
            "<think>Done</think> Final summary. TASK COMPLETE"
        )
        is True
    )
    entries = [
        {"agent": "a1", "role": "worker", "kind": "error", "content": "transient fail"},
        {"agent": "a1", "role": "worker", "kind": "turn", "content": "turn 2 ok"},
        {"agent": "a2", "role": "worker", "kind": "turn", "content": "turn 3"},
        {"agent": "a3", "role": "worker", "kind": "turn", "content": "turn 4"},
        {"agent": "a4", "role": "worker", "kind": "turn", "content": "turn 5"},
        {"agent": "a5", "role": "worker", "kind": "turn", "content": "turn 6"},
        {"agent": "a6", "role": "worker", "kind": "turn", "content": "turn 7 newest"},
    ]
    summary = swarm_mod.SwarmManager._summarize_context_entries(entries)
    assert "turn 7 newest" in summary
    assert "transient fail" not in summary
    assert "latest_error=" not in summary

    # 6. external_agents: bad port caught, single-pass template sub, cmd_fresh preserved.
    monkeypatch.setenv("ANTIGRAVITY_LS_ADDRESS", "http://127.0.0.1:99999")
    monkeypatch.setenv("ANTIGRAVITY_CSRF_TOKEN", "csrf")
    assert ext_mod._parse_loopback_antigravity_server() == ("", "")

    cmd, _stdin = ext_mod._build_cli_command(
        agent="custom",
        executable="/bin/echo",
        prompt="Show literal {workspace} marker",
        model="m",
        workdir="/real/ws",
        sandbox="read-only",
        timeout_seconds=30.0,
        remote_session_id="",
        override={"args_template": ["--prompt", "{prompt}", "--dir", "{workspace}"]},
    )
    assert cmd == [
        "/bin/echo",
        "--prompt",
        "Show literal {workspace} marker",
        "--dir",
        "/real/ws",
    ]

    # Cosmetic-flag retry after expired-session fresh retry must keep fresh cmd (no --resume).
    seen_cmds: list[list[str]] = []

    def _fake_run_argv(argv: list[str], **_kw: Any) -> Any:
        seen_cmds.append(list(argv))
        if len(seen_cmds) == 1:
            return types.SimpleNamespace(
                returncode=1, stdout="", stderr="session expired"
            )
        if len(seen_cmds) == 2:
            return types.SimpleNamespace(
                returncode=2, stdout="", stderr="unknown option: --output-format"
            )
        return types.SimpleNamespace(returncode=0, stdout="recovered", stderr="")

    monkeypatch.setattr(ext_mod, "_load_external_session_id", lambda **_kw: "old-sid")
    monkeypatch.setattr(ext_mod, "_delete_external_session_id", lambda **_kw: None)
    monkeypatch.setattr(ext_mod, "_save_external_session_id", lambda **_kw: None)
    monkeypatch.setattr(ext_mod, "_run_subprocess_argv", _fake_run_argv)
    monkeypatch.setattr(
        ext_mod, "_resolve_executable", lambda *_a, **_kw: "/bin/claude"
    )

    _prompt_out, reply_text = ext_mod.run_external_agent_turn(
        provider_name="claude_code",
        prompt="hello",
        workdir=str(tmp_path),
        session_id="s1",
    )
    assert reply_text == "recovered"
    assert len(seen_cmds) == 3
    assert "--resume" in seen_cmds[0]
    assert "--resume" not in seen_cmds[1]
    assert "--resume" not in seen_cmds[2]

    # 7. background_chat.recover_with_plain_ollama_reply does not block on timeout.
    import logging

    gate = threading.Event()
    fake_ollama = types.ModuleType("ollama")

    def _hang_chat(**_kw: Any) -> Any:
        gate.wait(timeout=10.0)
        return iter([])

    fake_ollama.chat = _hang_chat  # type: ignore[attr-defined]
    t0 = time.monotonic()
    reply = bg_mod.recover_with_plain_ollama_reply(
        prompt="hi",
        image_path="",
        model="llama3",
        settings={},
        logger=logging.getLogger("test.bg_chat"),
        import_module=lambda _name: fake_ollama,
        first_timeout_s=0.1,  # clamped internally to 2.0s; still must not wait 10.0s
    )
    elapsed = time.monotonic() - t0
    gate.set()
    assert reply == ""
    assert elapsed < 4.5


# ---------------------------------------------------------------------------
# Item 13: infrastructure/sandbox/execution.py bounded streaming
# ---------------------------------------------------------------------------


def test_sandbox_execution_bounds_streaming_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import annolid.infrastructure.sandbox.execution as exec_mod

    ok = exec_mod.execute_generated_analysis(
        "def run(inputs):\n    return {'sum': inputs['a'] + inputs['b']}\n",
        {"a": 2, "b": 3},
        timeout_s=5.0,
    )
    assert ok == {"sum": 5}

    monkeypatch.setattr(exec_mod, "_MAX_SANDBOX_STDOUT_BYTES", 1024)
    with pytest.raises(exec_mod.SandboxExecutionError, match="exceeded size limit"):
        exec_mod.execute_generated_analysis(
            "def run(inputs):\n    return {'blob': 'x' * 5000}\n",
            {},
            timeout_s=5.0,
        )


# ---------------------------------------------------------------------------
# Item 14: colab monitor, backends, auth, packaging
# ---------------------------------------------------------------------------


def test_colab_monitor_backends_auth_and_packaging_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.colab.auth import ColabAuthManager, ColabAuthRequiredError
    from annolid.colab.backends import ColabApiBackend, ColabCliBackend
    from annolid.colab.models import ColabRuntimeInfo
    from annolid.colab.monitor import ColabLogMonitorParser
    from annolid.colab.packaging import package_training_dataset

    # 1. Monitor distinguishes 5-column YOLO detect rows from 6+-column seg rows.
    parser = ColabLogMonitorParser()
    parser.feed_line(
        "      1/10      1.20G      1.11      2.22      3.33        12        640"
    )
    pt_det = parser.state.latest_metrics
    assert pt_det is not None
    assert pt_det.box_loss == pytest.approx(1.11)
    assert pt_det.seg_loss is None
    assert pt_det.cls_loss == pytest.approx(2.22)
    assert pt_det.dfl_loss == pytest.approx(3.33)

    parser_seg = ColabLogMonitorParser()
    parser_seg.feed_line(
        "      1/10      1.20G      1.11      4.44      2.22      3.33        12        640"
    )
    pt_seg = parser_seg.state.latest_metrics
    assert pt_seg is not None
    assert pt_seg.seg_loss == pytest.approx(4.44)
    assert pt_seg.cls_loss == pytest.approx(2.22)
    assert pt_seg.dfl_loss == pytest.approx(3.33)

    # 2. ColabApiBackend validates proxy_url before WS connect, re-raises auth errors, enforces WS idle timeout.
    auth = ColabAuthManager(prefs_file=tmp_path / "colab_prefs.json")
    backend = ColabApiBackend(auth)

    bad_rt = ColabRuntimeInfo(
        name="rt-1",
        backend="api",
        proxy_url="http://169.254.169.254",
        proxy_token="tok",
    )
    fake_ws_mod = types.ModuleType("websockets")
    fake_ws_mod.connect = lambda *_a, **_kw: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)
    with pytest.raises(ValueError):
        asyncio.run(
            backend._execute_on_kernel_ws(runtime=bad_rt, kernel_id="k1", code="1+1")
        )

    # Silent WS triggers idle timeout.
    class _SilentWS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a: Any) -> bool:
            return False

        async def send(self, _data: str) -> None:
            return None

        async def recv(self) -> str:
            await asyncio.sleep(5.0)
            return "{}"

    fake_ws_mod.connect = lambda *_a, **_kw: _SilentWS()  # type: ignore[attr-defined]
    good_rt = ColabRuntimeInfo(
        name="rt-ok",
        backend="api",
        proxy_url="https://proxy.colab.test",
        proxy_token="tok",
    )
    with pytest.raises(TimeoutError, match="silent"):
        asyncio.run(
            backend._execute_on_kernel_ws(
                runtime=good_rt,
                kernel_id="k1",
                code="1+1",
                idle_timeout_seconds=1.0,
            )
        )

    # _ensure_remote_directory must re-raise ColabAuthRequiredError instead of swallowing it.
    monkeypatch.setattr(
        backend,
        "_request_json",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            ColabAuthRequiredError("token expired", backend="api")
        ),
    )
    with pytest.raises(ColabAuthRequiredError):
        backend._ensure_remote_directory(good_rt, "annolid_jobs/job1")

    # ColabCliBackend.exec_script cleans up and closes stdout on cancel.
    cli_backend = ColabCliBackend(auth)
    monkeypatch.setattr(auth, "find_colab_cli", lambda: "/usr/bin/colab")
    script = tmp_path / "job.py"
    script.write_text("print('hi')\n", encoding="utf-8")
    cancel_ev = threading.Event()
    cancel_ev.set()

    proc_state = {"terminated": False, "waited": False, "closed": False}

    class _FakeStream:
        def __iter__(self):
            yield "line 1\n"

        def close(self) -> None:
            proc_state["closed"] = True

    class _FakePopen:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.stdout = _FakeStream()
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def terminate(self) -> None:
            proc_state["terminated"] = True

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            proc_state["waited"] = True
            self._rc = -15
            return -15

    monkeypatch.setattr("annolid.colab.backends.subprocess.Popen", _FakePopen)
    with pytest.raises(InterruptedError):
        cli_backend.exec_script(
            session_name="gpu-1", script_path=script, cancel_event=cancel_ev
        )
    assert proc_state == {"terminated": True, "waited": True, "closed": True}

    # 3. ColabAuthManager writes 0o600 prefs atomically and uses resolve_colab_cli_auth_mode() in login.
    auth._save_auth_prefs({"colab_cli_auth_mode": "adc"})
    assert stat.S_IMODE(auth._prefs_file.stat().st_mode) == 0o600
    assert auth.resolve_colab_cli_auth_mode() == "adc"

    captured_login_cmd: list[list[str]] = []

    class _LoginPopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            captured_login_cmd.append(list(cmd))
            self.stdout = iter(["ok\n"])

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    monkeypatch.setattr(auth, "find_colab_cli", lambda: "/usr/bin/colab")
    monkeypatch.setattr("annolid.colab.auth.subprocess.Popen", _LoginPopen)
    monkeypatch.setattr(auth, "get_auth_status", lambda: {"ready": True})
    auth.login(method="colab-cli", open_browser=False)
    assert captured_login_cmd and "--auth=adc" in captured_login_cmd[0]

    # 4. Packaging: .txt manifest basename collisions disambiguated + generic YAML honors `path`.
    ds = tmp_path / "yolo_txt_ds"
    for cam in ("cam1", "cam2"):
        (ds / cam).mkdir(parents=True)
        (ds / cam / "frame_001.jpg").write_bytes(f"img-{cam}".encode())
        (ds / cam / "frame_001.txt").write_text(
            f"0 0.5 0.5 0.1 0.1 # {cam}\n", encoding="utf-8"
        )
    train_list = ds / "train.txt"
    train_list.write_text("cam1/frame_001.jpg\ncam2/frame_001.jpg\n", encoding="utf-8")
    data_yaml = ds / "data.yaml"
    data_yaml.write_text(
        "train: train.txt\nval: train.txt\nnames:\n  0: mouse\n",
        encoding="utf-8",
    )
    bundle = package_training_dataset(
        data_yaml, model="yolo", staging_dir=tmp_path / "out_yolo"
    )
    with zipfile.ZipFile(bundle.archive_path, "r") as zf:
        names = zf.namelist()
        train_imgs = [n for n in names if n.startswith("images/train/")]
        train_lbls = [n for n in names if n.startswith("labels/train/")]
        assert len(train_imgs) == 2
        assert len(set(train_imgs)) == 2
        assert len(train_lbls) == 2
        assert {Path(n).stem for n in train_imgs} == {Path(n).stem for n in train_lbls}

    gen_root = tmp_path / "generic_root"
    (gen_root / "splits" / "train").mkdir(parents=True)
    (gen_root / "splits" / "train" / "img1.png").write_bytes(b"png")
    spec_dir = tmp_path / "spec_dir"
    spec_dir.mkdir()
    spec_yaml = spec_dir / "dataset_spec.yaml"
    spec_yaml.write_text(
        f"path: {gen_root}\ntrain_images: splits/train\n",
        encoding="utf-8",
    )
    gen_bundle = package_training_dataset(
        spec_yaml, model="dino_kpseg", staging_dir=tmp_path / "out_gen"
    )
    with zipfile.ZipFile(gen_bundle.archive_path, "r") as zf:
        assert "data/train_images/img1.png" in zf.namelist()


# ---------------------------------------------------------------------------
# Item 15: assay_agent word boundaries
# ---------------------------------------------------------------------------


def test_assay_agent_word_boundary_matching() -> None:
    from annolid.agents.assay_agent import AssayInferenceAgent

    agent = AssayInferenceAgent()
    for false_positive in (
        "/tmp/normal_mouse_walk.mp4",
        "/tmp/north_arena.mp4",
        "/tmp/donor_recording.mp4",
        "/tmp/minor_movement.mp4",
    ):
        res = agent.infer(false_positive)
        assert res.assay_type == "unknown", (
            f"Unexpected match for {false_positive}: {res}"
        )

    assert agent.infer("/tmp/mouse_nor.mp4").assay_type == "novel_object_recognition"
    assert (
        agent.infer("/tmp/vid.mp4", context={"prompt": "NOR trial"}).assay_type
        == "novel_object_recognition"
    )
