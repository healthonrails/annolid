"""Focused regression tests for Docker runtime probing, sandboxed exec, and config wiring."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from annolid.core.agent.config import (
    AgentConfig,
    ExecToolConfig,
    load_config,
    save_config,
)
from annolid.core.agent.security_audit import run_agent_security_audit
from annolid.core.agent.security_policy import (
    DEFAULT_SANDBOX_CONTAINER_IMAGE,
    is_digest_pinned_container_image,
)
from annolid.core.agent.subagent import build_subagent_tools_registry
from annolid.core.agent.tools.function_registry import FunctionToolRegistry
from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
from annolid.core.agent.tools.sandboxed_shell import SandboxedExecTool
from annolid.infrastructure.docker_runtime import (
    DockerRuntimeStatus,
    DockerSandboxPolicy,
    SANDBOX_CONTAINER_LABEL_KEY,
    SANDBOX_CONTAINER_NAME_PREFIX,
    async_probe_docker_runtime,
    probe_docker_runtime,
    validate_docker_bind_mount_path,
    validate_docker_cpus_limit,
    validate_docker_memory_limit,
    validate_docker_pids_limit,
    validate_docker_tmpfs_size,
)
from annolid.services.chat_devtools import chat_exec_command

_VALID_DIGEST = "a" * 64


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))


# ---------------------------------------------------------------------------
# 1. OCI digest-pinned image and policy validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "image",
    [
        DEFAULT_SANDBOX_CONTAINER_IMAGE,
        f"ubuntu@sha256:{_VALID_DIGEST}",
        f"ubuntu:24.04@sha256:{_VALID_DIGEST}",
        f"example.invalid/annolid-sandbox@sha256:{_VALID_DIGEST}",
        f"ghcr.io/healthonrails/annolid:1.7.2@sha256:{_VALID_DIGEST}",
        f"localhost:5000/lab/annolid_runner:v2.1@sha256:{_VALID_DIGEST}",
    ],
)
def test_digest_pinned_image_accepts_valid_oci_references(image: str) -> None:
    assert is_digest_pinned_container_image(image) is True


@pytest.mark.parametrize(
    "image",
    [
        "",
        "   ",
        "ubuntu:24.04",
        f"@sha256:{_VALID_DIGEST}",
        f"-ubuntu@sha256:{_VALID_DIGEST}",
        f"--privileged ubuntu@sha256:{_VALID_DIGEST}",
        f"ubuntu:24.04@sha256:{'A' * 64}",
        f"ubuntu:24.04@sha256:{'a' * 63}",
        f"ubuntu:24.04@sha256:{'a' * 65}",
        f"Ubuntu:24.04@sha256:{_VALID_DIGEST}",
        f"ubuntu:24.04@sha256:{_VALID_DIGEST}\n--privileged",
    ],
)
def test_digest_pinned_image_rejects_unpinned_or_malformed_references(
    image: str,
) -> None:
    assert is_digest_pinned_container_image(image) is False


def test_docker_policy_validators_reject_injection_and_invalid_values() -> None:
    assert validate_docker_memory_limit("512m") == "512m"
    assert validate_docker_memory_limit("2G") == "2G"
    assert validate_docker_memory_limit("") == ""
    for bad_mem in ("0m", "-1m", "512m --privileged", "abc"):
        with pytest.raises(ValueError):
            validate_docker_memory_limit(bad_mem)

    assert validate_docker_cpus_limit("1.5") == "1.5"
    assert validate_docker_cpus_limit("") == ""
    for bad_cpu in ("0", "-1.0", "1.0 --privileged", "nan"):
        with pytest.raises(ValueError):
            validate_docker_cpus_limit(bad_cpu)

    assert validate_docker_pids_limit(256) == 256
    assert validate_docker_pids_limit(0) == 0
    for bad_pids in (-1, True, False, "abc"):
        with pytest.raises(ValueError):
            validate_docker_pids_limit(bad_pids)

    assert validate_docker_tmpfs_size("128m") == "128m"
    for bad_tmpfs in ("", "0", "-64m", "128m,exec"):
        with pytest.raises(ValueError):
            validate_docker_tmpfs_size(bad_tmpfs)

    assert validate_docker_bind_mount_path(Path("/tmp/workspace")) == "/tmp/workspace"
    assert (
        validate_docker_bind_mount_path(Path(r"C:\annolid\workspace"))
        == r"C:\annolid\workspace"
    )
    with pytest.raises(ValueError, match="':'"):
        validate_docker_bind_mount_path(Path("/tmp/ws:rw"))
    with pytest.raises(ValueError, match="control characters"):
        validate_docker_bind_mount_path(Path("/tmp/ws\ninjected"))


# ---------------------------------------------------------------------------
# 2. Docker CLI & daemon reachability probing
# ---------------------------------------------------------------------------


def test_probe_docker_runtime_reports_missing_cli_unreachable_daemon_and_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.shutil.which",
        lambda _name: None,
    )
    missing = probe_docker_runtime()
    assert missing.available is False
    assert missing.cli_path is None
    assert "not found" in missing.reason

    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.shutil.which",
        lambda _name: "/usr/bin/docker",
    )
    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            returncode=1,
            stdout="",
            stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock.\n",
        ),
    )
    down = probe_docker_runtime()
    assert down.available is False
    assert down.cli_path == "/usr/bin/docker"
    assert down.daemon_reachable is False
    assert "Cannot connect to the Docker daemon" in down.reason

    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            returncode=0,
            stdout="27.3.1\n",
            stderr="",
        ),
    )
    ready = probe_docker_runtime()
    assert ready.available is True
    assert ready.daemon_reachable is True
    assert ready.server_version == "27.3.1"
    assert ready.reason == "ok"


def test_async_probe_docker_runtime_handles_timeout_and_daemon_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.shutil.which",
        lambda _name: "/usr/bin/docker",
    )

    killed: list[bool] = []

    class _HangingProc:
        returncode = None

        async def communicate(self):
            await asyncio.sleep(5)
            return b"", b""

        def kill(self) -> None:
            killed.append(True)
            self.returncode = -9

        async def wait(self) -> int:
            return -9

    async def _fake_exec(*args, **kwargs):
        del args, kwargs
        return _HangingProc()

    monkeypatch.setattr(
        "annolid.infrastructure.docker_runtime.asyncio.create_subprocess_exec",
        _fake_exec,
    )
    status = asyncio.run(async_probe_docker_runtime(timeout_s=0.05))
    assert status.available is False
    assert "timed out" in status.reason
    assert killed == [True]


# ---------------------------------------------------------------------------
# 3. SandboxedExecTool runtime lifecycle, cleanup, and bounded capture
# ---------------------------------------------------------------------------


def test_sandboxed_exec_tool_cleans_up_named_container_on_timeout_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = SandboxedExecTool(timeout=1, working_dir=str(tmp_path))

    async def _docker_ready(*, timeout_s: float = 5.0) -> DockerRuntimeStatus:
        del timeout_s
        return DockerRuntimeStatus(
            available=True,
            cli_path="/usr/bin/docker",
            daemon_reachable=True,
            server_version="27.3.1",
            reason="ok",
        )

    removed_containers: list[str] = []

    async def _fake_remove(name: str, *, timeout_s: float = 5.0) -> bool:
        del timeout_s
        removed_containers.append(name)
        return True

    observed_cmds: list[list[str]] = []
    observed_stdin: list[object] = []

    class _SlowDockerProc:
        def __init__(self) -> None:
            self.stdout = None
            self.stderr = None
            self.returncode = None
            self.killed = False

        async def communicate(self):
            await asyncio.sleep(5)
            return b"", b""

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            return -9

    async def _fake_create_subprocess_exec(*cmd, **kwargs):
        observed_cmds.append(list(cmd))
        observed_stdin.append(kwargs.get("stdin"))
        return _SlowDockerProc()

    monkeypatch.setattr(
        "annolid.core.agent.tools.sandboxed_shell.async_probe_docker_runtime",
        _docker_ready,
    )
    monkeypatch.setattr(
        "annolid.core.agent.tools.sandboxed_shell.async_remove_container",
        _fake_remove,
    )
    monkeypatch.setattr(
        "annolid.core.agent.tools.sandboxed_shell.asyncio.create_subprocess_exec",
        _fake_create_subprocess_exec,
    )

    tool.timeout = 0.05  # type: ignore[assignment]
    result = asyncio.run(tool.execute("sleep 10"))
    assert "timed out" in result.lower()
    assert observed_stdin == [asyncio.subprocess.DEVNULL]
    assert "--init" in observed_cmds[0]
    assert f"{SANDBOX_CONTAINER_LABEL_KEY}=true" in observed_cmds[0]
    name_idx = observed_cmds[0].index("--name") + 1
    container_name = observed_cmds[0][name_idx]
    assert container_name.startswith(SANDBOX_CONTAINER_NAME_PREFIX)
    assert removed_containers == [container_name]

    # Verify cancellation also triggers container removal.
    removed_containers.clear()

    async def _run_and_cancel() -> None:
        task = asyncio.create_task(tool.execute("sleep 10"))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    tool.timeout = 5
    asyncio.run(_run_and_cancel())
    assert len(removed_containers) == 1
    assert removed_containers[0].startswith(SANDBOX_CONTAINER_NAME_PREFIX)


def test_sandboxed_exec_tool_reprobes_after_docker_starts_and_rejects_missing_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_dir = tmp_path / "does_not_exist"
    tool_missing = SandboxedExecTool(
        working_dir=str(tmp_path), restrict_to_workspace=True
    )
    missing_err = asyncio.run(
        tool_missing.execute("echo hi", working_dir=str(missing_dir))
    )
    assert "Working directory does not exist" in missing_err

    # First probe reports daemon down, second probe reports daemon running.
    probes = iter(
        [
            DockerRuntimeStatus(
                available=False,
                cli_path="/usr/bin/docker",
                daemon_reachable=False,
                reason="docker daemon unavailable: stopped",
            ),
            DockerRuntimeStatus(
                available=True,
                cli_path="/usr/bin/docker",
                daemon_reachable=True,
                server_version="27.3.1",
                reason="ok",
            ),
        ]
    )

    async def _probe(*, timeout_s: float = 5.0) -> DockerRuntimeStatus:
        del timeout_s
        return next(probes)

    class _OkProc:
        stdout = None
        stderr = None
        returncode = 0

        async def communicate(self):
            return b"recovered-ok\n", b""

    async def _fake_exec(*cmd, **kwargs):
        del cmd, kwargs
        return _OkProc()

    monkeypatch.setattr(
        "annolid.core.agent.tools.sandboxed_shell.async_probe_docker_runtime",
        _probe,
    )
    monkeypatch.setattr(
        "annolid.core.agent.tools.sandboxed_shell.asyncio.create_subprocess_exec",
        _fake_exec,
    )

    tool = SandboxedExecTool(working_dir=str(tmp_path))
    first = asyncio.run(tool.execute("echo hi"))
    assert "Sandbox unavailable" in first
    assert "docker daemon unavailable: stopped" in first

    second = asyncio.run(tool.execute("echo hi"))
    assert "recovered-ok" in second


def test_sandboxed_exec_tool_rejects_invalid_resource_limits_cleanly(
    tmp_path: Path,
) -> None:
    tool = SandboxedExecTool(
        working_dir=str(tmp_path),
        docker_memory_limit="512m --privileged",
    )
    res = asyncio.run(tool.execute("echo hi"))
    assert "Invalid Docker sandbox configuration" in res


def test_exec_tool_bounded_stream_capture_prevents_unbounded_buffering() -> None:
    async def _run() -> tuple[bytes, int]:
        reader = asyncio.StreamReader()
        reader.feed_data(b"x" * 1024)
        reader.feed_eof()
        return await SandboxedExecTool._read_stream_bounded(  # noqa: SLF001
            reader, max_bytes=100
        )

    captured, overflow = asyncio.run(_run())
    assert len(captured) == 100
    assert overflow == 924


# ---------------------------------------------------------------------------
# 4. ExecToolConfig defaults, roundtrip, security audit, and caller wiring
# ---------------------------------------------------------------------------


def test_exec_tool_config_defaults_roundtrip_and_aliases(tmp_path: Path) -> None:
    assert ExecToolConfig().timeout == 60
    assert ExecToolConfig.from_dict({}).timeout == 60

    cfg_path = tmp_path / "config.json"
    cfg = AgentConfig()
    cfg.tools.exec.timeout = 45
    cfg.tools.exec.memory_limit = "1g"
    cfg.tools.exec.cpus_limit = "2.0"
    cfg.tools.exec.pids_limit = 512
    cfg.tools.exec.tmpfs_size = "256m"
    cfg.tools.exec.network_none = False
    cfg.tools.exec.host_mount_read_only = False
    cfg.tools.exec.allow_host_fallback = True
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.tools.exec.timeout == 45
    assert loaded.tools.exec.memory_limit == "1g"
    assert loaded.tools.exec.cpus_limit == "2.0"
    assert loaded.tools.exec.pids_limit == 512
    assert loaded.tools.exec.tmpfs_size == "256m"
    assert loaded.tools.exec.network_none is False
    assert loaded.tools.exec.host_mount_read_only is False
    assert loaded.tools.exec.allow_host_fallback is True

    # Legacy docker* alias keys also parse cleanly.
    aliased = ExecToolConfig.from_dict(
        {
            "timeout": 30,
            "dockerNetworkNone": False,
            "dockerMemoryLimit": "256m",
            "dockerCpusLimit": "0.5",
            "dockerPidsLimit": 128,
        }
    )
    assert aliased.timeout == 30
    assert aliased.network_none is False
    assert aliased.memory_limit == "256m"
    assert aliased.cpus_limit == "0.5"
    assert aliased.pids_limit == 128


def test_security_audit_flags_weakened_docker_sandbox_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "agent_data"
    data_dir.mkdir(mode=0o700)
    cfg_path = data_dir / "config.json"
    monkeypatch.setattr(
        "annolid.core.agent.config.secrets.get_secret_store_path",
        lambda: data_dir / "agent_secrets.json",
    )
    monkeypatch.setattr(
        "annolid.core.agent.security_audit.get_secret_store_path",
        lambda: data_dir / "agent_secrets.json",
    )

    # Default hardened config triggers zero Docker sandbox findings even when `exec` is allowed.
    baseline_cfg = AgentConfig()
    baseline_cfg.tools.profile = "minimal"
    baseline_cfg.tools.allow = ["exec"]
    save_config(baseline_cfg, cfg_path)
    baseline = run_agent_security_audit(config_path=cfg_path)
    baseline_ids = {item["check_id"] for item in baseline["findings"]}
    assert "exec" in baseline["resolved_tool_policy"]["allowed_tools"]
    assert "sandbox-image-unpinned" not in baseline_ids
    assert "sandbox-host-fallback-enabled" not in baseline_ids
    assert "sandbox-hardening-weakened" not in baseline_ids

    # Weakened config flags host fallback, flag-injected image, and weakened isolation.
    weak_payload = {
        "tools": {
            "profile": "minimal",
            "allow": ["exec"],
            "exec": {
                "containerImage": f"--privileged ubuntu@sha256:{_VALID_DIGEST}",
                "allowHostFallback": True,
                "dropAllCaps": False,
                "networkNone": False,
                "pidsLimit": 0,
            },
        }
    }
    cfg_path.write_text(json.dumps(weak_payload), encoding="utf-8")
    cfg_path.chmod(0o600)
    weak_report = run_agent_security_audit(config_path=cfg_path)
    findings = {item["check_id"]: item for item in weak_report["findings"]}
    assert findings["sandbox-image-unpinned"]["severity"] == "high"
    assert findings["sandbox-host-fallback-enabled"]["severity"] == "high"
    assert findings["sandbox-hardening-weakened"]["severity"] == "high"
    assert "drop_all_caps=false" in findings["sandbox-hardening-weakened"]["details"]
    assert "network_none=false" in findings["sandbox-hardening-weakened"]["details"]
    assert "pids_limit=0" in findings["sandbox-hardening-weakened"]["details"]


def test_sandbox_config_propagates_to_registry_subagents_and_chat_devtools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    custom_image = f"example.invalid/custom-sbx@sha256:{_VALID_DIGEST}"
    cfg = AgentConfig()
    cfg.tools.profile = "minimal"
    cfg.tools.allow = ["exec"]
    cfg.tools.exec = ExecToolConfig(
        timeout=25,
        container_image=custom_image,
        memory_limit="1g",
        cpus_limit="2.0",
        pids_limit=128,
        tmpfs_size="64m",
    )

    # 1. register_nanobot_style_tools with exec_cfg + explicit override
    reg = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            reg,
            allowed_dir=tmp_path,
            exec_cfg=cfg.tools.exec,
        )
    )
    exec_tool = reg.get("exec")
    assert isinstance(exec_tool, SandboxedExecTool)
    assert exec_tool.timeout == 25
    assert exec_tool.container_image == custom_image
    assert exec_tool.docker_memory_limit == "1g"
    assert exec_tool.docker_cpus_limit == "2.0"
    assert exec_tool.docker_pids_limit == 128
    assert exec_tool.docker_tmpfs_size == "64m"

    # 2. build_subagent_tools_registry honors tools_cfg.exec
    sub_reg = asyncio.run(
        build_subagent_tools_registry(
            workspace=tmp_path,
            tools_cfg=cfg.tools,
        )
    )
    sub_exec = sub_reg.get("exec")
    assert isinstance(sub_exec, SandboxedExecTool)
    assert sub_exec.timeout == 25
    assert sub_exec.container_image == custom_image
    assert sub_exec.docker_memory_limit == "1g"

    # 3. chat_exec_command uses SandboxedExecTool (fails closed when Docker unavailable)
    monkeypatch.setattr(
        "annolid.services.chat_devtools.get_agent_workspace_path",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        "annolid.infrastructure.agent_config.load_agent_config",
        lambda *_args, **_kwargs: cfg,
    )

    async def _docker_down(*, timeout_s: float = 5.0) -> DockerRuntimeStatus:
        del timeout_s
        return DockerRuntimeStatus(
            available=False,
            cli_path=None,
            daemon_reachable=False,
            reason="docker CLI not found in PATH",
        )

    monkeypatch.setattr(
        "annolid.core.agent.tools.sandboxed_shell.async_probe_docker_runtime",
        _docker_down,
    )
    chat_res = asyncio.run(chat_exec_command("echo should-not-run-on-host"))
    assert chat_res["ok"] is False
    assert "Sandbox unavailable" in chat_res["error"]


def test_docker_sandbox_policy_builds_expected_flags(tmp_path: Path) -> None:
    policy = DockerSandboxPolicy(
        memory_limit="768m",
        cpus_limit="1.5",
        pids_limit=128,
        tmpfs_size="64m",
    )
    cmd = policy.build_run_command(
        command="pwd",
        cwd_path=tmp_path.resolve(),
        container_name="annolid-sbx-abc123def456",
        labels={SANDBOX_CONTAINER_LABEL_KEY: "true"},
    )
    assert cmd[:4] == ["docker", "run", "--rm", "--init"]
    assert "--name" in cmd and "annolid-sbx-abc123def456" in cmd
    assert "--label" in cmd and f"{SANDBOX_CONTAINER_LABEL_KEY}=true" in cmd
    assert "--memory" in cmd and "768m" in cmd
    assert "--cpus" in cmd and "1.5" in cmd
    assert "--pids-limit" in cmd and "128" in cmd
    assert "/tmp:rw,noexec,nosuid,nodev,size=64m" in cmd
    assert cmd[-3:] == ["bash", "-c", "pwd"]
    assert SimpleNamespace(image=cmd[-4]).image == DEFAULT_SANDBOX_CONTAINER_IMAGE
