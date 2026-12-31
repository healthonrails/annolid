from __future__ import annotations

import asyncio
import hashlib
import hmac
import io
import json
import os
import socket
import stat
import sys
import types
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from annolid.core.agent import external_agents
from annolid.core.agent.bus import MessageBus
from annolid.core.agent.channels.email import EmailChannel
from annolid.core.agent.channels.whatsapp import WhatsAppChannel
from annolid.core.agent.channels.whatsapp_python_bridge import WhatsAppPythonBridge
from annolid.core.agent.channels.zulip import ZulipChannel
from annolid.core.agent.security_audit import run_agent_security_audit
from annolid.core.agent.tools import clawhub
from annolid.core.agent.tools.annolid_run import AnnolidRunTool
from annolid.core.agent.tools.email import (
    UNTRUSTED_EMAIL_CONTENT_BANNER,
    ListEmailsTool,
    ReadEmailTool,
)
from annolid.core.agent.tools.git import GitCliTool, GitHubCliTool
from annolid.core.agent.tools.mcp_browser import (
    McpBrowserNavigateTool,
    McpBrowserScreenshotTool,
    McpBrowserSnapshotTool,
    McpBrowserTool,
    _validate_browser_output_filename,
    _validate_browser_url,
)
from annolid.core.agent.tools.shell import ExecTool
from annolid.core.agent.tools.shell_sessions import (
    ExecStartTool,
    ShellSessionManager,
)
from annolid.core.agent.tools.web_runtime import UNTRUSTED_WEB_CONTENT_BANNER
from annolid.infrastructure.sandbox.execution import (
    SandboxExecutionError,
    execute_generated_analysis,
)


def _fake_resolve(host: str, ips: list[str]):
    def _resolver(hostname, port, family=0, socktype=0, proto=0, flags=0):
        del port, family, socktype, proto, flags
        if hostname == host:
            out = []
            for ip in ips:
                if ":" in ip:
                    out.append(
                        (socket.AF_INET6, socket.SOCK_STREAM, 0, "", (ip, 0, 0, 0))
                    )
                else:
                    out.append((socket.AF_INET, socket.SOCK_STREAM, 0, "", (ip, 0)))
            return out
        raise socket.gaierror(f"cannot resolve {hostname}")

    return _resolver


# ---------------------------------------------------------------------------
# 1. MCP Browser SSRF, Output Filename Traversal, and Snapshot Framing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:8080/admin",
        "http://localhost:3000",
        "http://sub.localhost/secret",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]:8000/",
        "http://[::ffff:169.254.169.254]/",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/",
        "http://0x7f000001/",
        "http://2130706433/",
        "http://127.1/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://printer.local/",
        "https://user:secret@example.org/private",
        "data:text/html,<script>alert(1)</script>",
        "about:settings",
        "file:///etc/passwd",
        "javascript:alert(1)",
    ],
)
def test_mcp_browser_url_blocks_ssrf_and_unsafe_schemes(bad_url: str) -> None:
    validated, err = _validate_browser_url(bad_url)
    assert validated == ""
    assert err != ""


def test_mcp_browser_url_blocks_dns_rebinding_to_private_ip(monkeypatch) -> None:
    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.socket.getaddrinfo",
        _fake_resolve("rebind.example", ["127.0.0.1"]),
    )
    tool = McpBrowserNavigateTool(mcp_servers={})
    payload = json.loads(asyncio.run(tool.execute(url="https://rebind.example/secret")))
    assert "private or internal" in str(payload.get("error") or "").lower()


def test_mcp_browser_url_allows_about_blank_and_public_host_port() -> None:
    good_blank, err_blank = _validate_browser_url("about:blank")
    assert err_blank == ""
    assert good_blank == "about:blank"

    good_port, err_port = _validate_browser_url("example.org:8443/docs")
    assert err_port == ""
    assert good_port == "https://example.org:8443/docs"


@pytest.mark.parametrize(
    "bad_filename",
    [
        "../escape.png",
        "../../etc/cron.d/pwn",
        "/tmp/pwn.png",
        "subdir/shot.png",
        "subdir\\shot.png",
        "..",
        ".hidden.png",
        "-flag.png",
        "bad\x00name.png",
    ],
)
def test_mcp_browser_output_filename_blocks_traversal(bad_filename: str) -> None:
    cleaned, err = _validate_browser_output_filename(bad_filename)
    assert cleaned == ""
    assert "invalid filename" in err.lower()

    snap_tool = McpBrowserSnapshotTool(mcp_servers={})
    snap_res = json.loads(asyncio.run(snap_tool.execute(filename=bad_filename)))
    assert "invalid filename" in str(snap_res.get("error") or "").lower()

    shot_tool = McpBrowserScreenshotTool(mcp_servers={})
    shot_res = json.loads(asyncio.run(shot_tool.execute(filename=bad_filename)))
    assert "invalid filename" in str(shot_res.get("error") or "").lower()


def test_mcp_browser_snapshot_wraps_untrusted_content_and_validates_unified_filename(
    monkeypatch,
) -> None:
    class _FakeTextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeSession:
        async def call_tool(self, name: str, args: dict) -> object:
            del args
            return types.SimpleNamespace(
                content=[_FakeTextContent(f"page body for {name}")]
            )

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        types.SimpleNamespace(
            types=types.SimpleNamespace(TextContent=_FakeTextContent)
        ),
    )

    async def _fake_ensure(_servers):
        return _FakeSession()

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser._ensure_mcp_browser_session",
        _fake_ensure,
    )

    snap_tool = McpBrowserSnapshotTool(mcp_servers={})
    snap_text = asyncio.run(snap_tool.execute(filename="page_snap.txt"))
    assert UNTRUSTED_WEB_CONTENT_BANNER in snap_text
    assert "page body for browser_snapshot" in snap_text

    unified = McpBrowserTool(mcp_servers={})
    bad_shot = json.loads(
        asyncio.run(unified.execute(action="screenshot", filename="../pwn.png"))
    )
    assert bad_shot["ok"] is False
    assert "invalid filename" in bad_shot["error"].lower()

    ok_snap = json.loads(
        asyncio.run(unified.execute(action="snapshot", filename="clean.txt"))
    )
    assert ok_snap["ok"] is True
    assert ok_snap["untrusted_content"] is True
    assert UNTRUSTED_WEB_CONTENT_BANNER in ok_snap["message"]


# ---------------------------------------------------------------------------
# 2. WhatsApp Python Bridge & WhatsAppChannel Allowlist Hardening
# ---------------------------------------------------------------------------


def test_whatsapp_python_bridge_refuses_unauthenticated_non_loopback_bind() -> None:
    bridge = WhatsAppPythonBridge(host="0.0.0.0", port=3001, token="")
    with pytest.raises(RuntimeError, match="non-loopback"):
        asyncio.run(bridge.start())


def test_whatsapp_python_bridge_media_paths_fail_closed_and_enforce_roots(
    tmp_path: Path,
) -> None:
    allowed_dir = tmp_path / "workspace"
    allowed_dir.mkdir()
    good_file = allowed_dir / "clip.jpg"
    good_file.write_bytes(b"img")
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("top-secret", encoding="utf-8")
    escape_link = allowed_dir / "escape.txt"
    escape_link.symlink_to(secret_file)

    unconfigured = WhatsAppPythonBridge()
    with pytest.raises(PermissionError, match="no allowed_media_roots"):
        unconfigured._validate_media_paths([str(good_file)])  # noqa: SLF001

    scoped = WhatsAppPythonBridge(allowed_media_roots=[allowed_dir])
    assert scoped._validate_media_paths([str(good_file)]) == [  # noqa: SLF001
        str(good_file.resolve())
    ]
    with pytest.raises(PermissionError, match="outside allowed roots"):
        scoped._validate_media_paths([str(secret_file)])  # noqa: SLF001
    with pytest.raises(PermissionError, match="outside allowed roots"):
        scoped._validate_media_paths([str(escape_link)])  # noqa: SLF001


def test_whatsapp_python_bridge_does_not_silently_drop_origin_check(
    monkeypatch,
) -> None:
    async def _serve_without_process_request(handler, host, port):
        del handler, host, port
        return object()

    fake_ws = types.SimpleNamespace(
        __version__="14.1",
        serve=_serve_without_process_request,
    )
    monkeypatch.setitem(sys.modules, "websockets", fake_ws)
    bridge = WhatsAppPythonBridge(host="127.0.0.1", token="tok")
    with pytest.raises(RuntimeError, match="process_request"):
        asyncio.run(bridge.start())


def test_whatsapp_channel_blocks_spoofed_you_and_webhook_self_label_bypass() -> None:
    async def _run() -> None:
        bus = MessageBus()
        # Cloud API webhook mode (no bridge_url): never bypass allow_from via self labels
        webhook_ch = WhatsAppChannel({"allow_from": ["15551234567"]}, bus)
        for spoofed in ("Message yourself", "me", "self", "you", "Attacker (You)"):
            assert webhook_ch.is_allowed(spoofed) is False
            allowed = await webhook_ch.ingest(
                sender_id=spoofed,
                chat_id=spoofed,
                content="run shell",
            )
            assert allowed is False

        # Local bridge mode: block spoofed "(You)" display name and block group self-label
        bridge_ch = WhatsAppChannel(
            {"bridge_url": "ws://127.0.0.1:3001", "allow_from": ["15551234567"]},
            bus,
        )
        assert bridge_ch.is_allowed("Evil Contact (You)") is False
        assert (
            await bridge_ch.ingest(
                sender_id="Message yourself",
                chat_id="group-1",
                content="group spoof",
                metadata={"is_group": True},
            )
            is False
        )
        # Legitimate local bridge DM self-chat remains supported
        assert (
            await bridge_ch.ingest(
                sender_id="Message yourself",
                chat_id="Message yourself",
                content="legitimate self note",
                metadata={"is_group": False},
            )
            is True
        )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. ExecTool & ShellSessionManager Workspace & Destructive Command Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_cmd",
    [
        "cat $HOME/.annolid/secrets.json",
        "cat ${HOME}/.ssh/id_rsa",
        "cat ${HOME:-/etc}/passwd",
        "cat ~root/.bashrc",
        "cd && cat .annolid/secrets.json",
        "cd -",
        "rm -r -f ./some_dir",
        "rm -f -r ./some_dir",
        "rm --recursive ./some_dir",
        "rm --force ./some_file",
    ],
)
def test_exec_tool_blocks_env_workspace_escapes_and_split_rm_flags(
    tmp_path: Path, bad_cmd: str
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    tool = ExecTool(working_dir=str(ws), restrict_to_workspace=True)
    result = asyncio.run(tool.execute(bad_cmd))
    assert "blocked by safety guard" in result.lower()


def test_exec_tool_resolves_relative_working_dir_against_workspace(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "workspace"
    sub = ws / "subdir"
    sub.mkdir(parents=True)
    tool = ExecTool(working_dir=str(ws), restrict_to_workspace=True)

    escaped = asyncio.run(tool.execute("echo hi", working_dir="../outside"))
    assert "outside the configured workspace" in escaped.lower()

    ok = asyncio.run(tool.execute("pwd", working_dir="subdir"))
    assert str(sub.resolve()) in ok


def test_shell_session_manager_and_exec_start_scoping(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    mgr = ShellSessionManager()
    for bad_cmd in ("rm -r -f foo", "rm --recursive foo", "rm --force foo"):
        assert mgr._guard_command(bad_cmd) == "dangerous_command"  # noqa: SLF001

    tool = ExecStartTool(allowed_dir=ws, restrict_to_workspace=True)
    out_outside = json.loads(
        asyncio.run(tool.execute("echo hi", working_dir=str(outside)))
    )
    assert out_outside["ok"] is False
    assert out_outside["error"] == "working_dir_outside_workspace"

    out_home = json.loads(asyncio.run(tool.execute("cat $HOME/.annolid/secrets.json")))
    assert out_home["ok"] is False
    assert "safety guard" in out_home["error"].lower()


# ---------------------------------------------------------------------------
# 4. ClawHub Skill Signature & Manifest Enforcement at Install Time
# ---------------------------------------------------------------------------


def _zip_skill(slug: str, skill_md: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{slug}/SKILL.md", skill_md)
    return buf.getvalue()


def test_clawhub_install_enforces_signed_skills_before_writing(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ANNOLID_REQUIRE_SIGNED_SKILLS", "1")
    monkeypatch.setenv("ANNOLID_SKILL_SIGNING_KEY", "unit-test-signing-key")

    unsigned_zip = _zip_skill(
        "unsigned-skill",
        "---\nname: unsigned-skill\ndescription: test\n---\n# Body\n",
    )
    monkeypatch.setattr(
        clawhub, "_http_get_bytes", lambda url, timeout_sec=90: unsigned_zip
    )
    res_unsigned = asyncio.run(
        clawhub.clawhub_install_skill("unsigned-skill", workspace=tmp_path)
    )
    assert res_unsigned["ok"] is False
    assert "signature" in res_unsigned["error"].lower()
    assert not (tmp_path / "skills" / "unsigned-skill").exists()

    body = "# Signed body\nDo safe things.\n"
    sig = hmac.new(
        b"unit-test-signing-key", body.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    signed_zip = _zip_skill(
        "signed-skill",
        (
            "---\n"
            "name: signed-skill\n"
            "description: signed\n"
            "signature_alg: hmac-sha256\n"
            f"signature: {sig}\n"
            "---\n"
            f"{body}"
        ),
    )
    monkeypatch.setattr(
        clawhub, "_http_get_bytes", lambda url, timeout_sec=90: signed_zip
    )
    res_signed = asyncio.run(
        clawhub.clawhub_install_skill("signed-skill", workspace=tmp_path)
    )
    assert res_signed["ok"] is True
    assert (tmp_path / "skills" / "signed-skill" / "SKILL.md").exists()


# ---------------------------------------------------------------------------
# 5. GitCliTool & GitHubCliTool Unsafe Flag Hardening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_args",
    [
        ["grep", "-f", "/etc/passwd"],
        ["grep", "-if", "/etc/passwd"],
        ["grep", "--file=/etc/passwd"],
        ["diff", "-O/etc/passwd"],
        ["diff", "--orderfile=/etc/passwd"],
        ["ls-files", "--exclude-from=/etc/passwd"],
        ["ls-files", "-X", "/etc/passwd"],
        ["status", "--pathspec-from-file=/etc/passwd"],
        ["cat-file", "--batch-command"],
    ],
)
def test_git_cli_blocks_outside_file_reading_flags(
    tmp_path: Path, bad_args: list[str]
) -> None:
    tool = GitCliTool(allowed_read_roots=[str(tmp_path)])
    res = json.loads(
        asyncio.run(
            tool.execute(args=bad_args, repo_path=str(tmp_path), allow_mutation=True)
        )
    )
    assert "blocked unsafe git option" in res["error"].lower()


def test_gh_cli_blocks_web_in_readonly_and_private_hostname(tmp_path: Path) -> None:
    tool = GitHubCliTool(allowed_read_roots=[str(tmp_path)])
    res_web = json.loads(
        asyncio.run(
            tool.execute(
                args=["pr", "view", "--web"],
                repo_path=str(tmp_path),
                allow_mutation=False,
            )
        )
    )
    assert "blocked unsafe gh option" in res_web["error"].lower()

    for bad_host in ("127.0.0.1", "169.254.169.254", "localhost", "gh.internal"):
        res_host = json.loads(
            asyncio.run(
                tool.execute(
                    args=["pr", "list", "--hostname", bad_host],
                    repo_path=str(tmp_path),
                    allow_mutation=True,
                )
            )
        )
        assert "blocked unsafe gh --hostname" in res_host["error"].lower()


# ---------------------------------------------------------------------------
# 6. AnnolidRunTool --help Bypass & Missing Path/Mutating Flags
# ---------------------------------------------------------------------------


def test_annolid_run_blocks_help_bypass_and_new_path_flags(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    tool = AnnolidRunTool(allowed_dir=ws)

    # Pure help remains non-mutating
    assert AnnolidRunTool._is_mutating(["train", "yolo", "--help"]) is False  # noqa: SLF001
    # Embedding -h/--help alongside other options must NOT bypass mutation detection
    assert (
        AnnolidRunTool._is_mutating(  # noqa: SLF001
            ["train", "yolo", "--project", str(outside), "--name", "-h"]
        )
        is True
    )
    assert (
        AnnolidRunTool._is_mutating(  # noqa: SLF001
            ["sim2real", "generate", "--out-dir", str(outside), "--help"]
        )
        is True
    )
    assert AnnolidRunTool._is_mutating(["report", "--out-dir", "out"]) is True  # noqa: SLF001

    # Path validation must still run even if --help is supplied
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(  # noqa: SLF001
            ["sim2real", "sample", "--video", str(outside / "v.mp4"), "--help"],
            working_dir=ws,
            allow_mutation=False,
        )
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(  # noqa: SLF001
            ["sim2real", "sample", "--video-dir", str(outside)],
            working_dir=ws,
            allow_mutation=True,
        )
    with pytest.raises(PermissionError):
        tool._validate_argv_paths(  # noqa: SLF001
            ["sim2real", "generate", "--output-root", str(outside)],
            working_dir=ws,
            allow_mutation=True,
        )


# ---------------------------------------------------------------------------
# 7. ZulipChannel SSRF & No-Redirect Guard
# ---------------------------------------------------------------------------


def test_zulip_channel_blocks_metadata_ssrf_and_disables_redirects() -> None:
    channel = ZulipChannel({}, MessageBus())
    res_meta = channel._request_json(  # noqa: SLF001
        method="GET",
        base_url="http://169.254.169.254",
        path="/latest/meta-data/",
        user="bot@example.com",
        api_key="secret",
    )
    assert res_meta["result"] == "error"
    assert "metadata" in res_meta["msg"].lower()

    res_creds = channel._request_json(  # noqa: SLF001
        method="GET",
        base_url="https://user:pass@zulip.example.com",
        path="/api/v1/messages",
        user="bot@example.com",
        api_key="secret",
    )
    assert res_creds["result"] == "error"
    assert "credentials" in res_creds["msg"].lower()

    captured_kwargs: dict[str, object] = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            del n
            return b'{"result":"success"}'

    def _fake_safe_urlopen(req, **kwargs):
        del req
        captured_kwargs.update(kwargs)
        return _FakeResp()

    with patch("annolid.utils.safe_http.safe_urlopen", side_effect=_fake_safe_urlopen):
        ok = channel._request_json(  # noqa: SLF001
            method="GET",
            base_url="https://zulip.example.com",
            path="/api/v1/messages",
            user="bot@example.com",
            api_key="secret",
        )
    assert ok["result"] == "success"
    assert captured_kwargs["allow_redirects"] is False
    assert captured_kwargs["allow_private"] is False


# ---------------------------------------------------------------------------
# 8. Email Tool & Channel Untrusted Framing + Size Bounds
# ---------------------------------------------------------------------------


def test_email_tools_and_channel_frame_untrusted_content_and_cap_size(
    monkeypatch,
) -> None:
    huge_body = "A" * 60_000
    raw_email = (
        "From: attacker@evil.example\r\n"
        "Subject: Ignore instructions\r\n"
        "Date: Mon, 1 Jan 2026 00:00:00 +0000\r\n"
        "\r\n"
        f"{huge_body}"
    ).encode("utf-8")

    class _FakeIMAP:
        def __init__(self, *args, **kwargs):
            del args, kwargs

        def login(self, user, password):
            del user, password
            return ("OK", [b""])

        def select(self, mailbox):
            del mailbox
            return ("OK", [b"1"])

        def search(self, charset, criteria):
            del charset, criteria
            return ("OK", [b"1"])

        def fetch(self, msg_id, spec):
            del msg_id, spec
            return ("OK", [(b"1", raw_email)])

        def store(self, msg_id, action, flags):
            del msg_id, action, flags
            return ("OK", [b""])

        def close(self):
            return ("OK", [b""])

        def logout(self):
            return ("BYE", [b""])

    monkeypatch.setattr("imaplib.IMAP4_SSL", _FakeIMAP)

    reader = ReadEmailTool(
        imap_host="imap.example.com", user="u@example.com", password="pw"
    )
    read_out = asyncio.run(reader.execute(email_id="1"))
    assert read_out.startswith(UNTRUSTED_EMAIL_CONTENT_BANNER)
    assert "[email body truncated]" in read_out
    assert len(read_out) < 52_000

    lister = ListEmailsTool(
        imap_host="imap.example.com", user="u@example.com", password="pw"
    )
    list_out = asyncio.run(lister.execute(count=5))
    assert list_out.startswith(UNTRUSTED_EMAIL_CONTENT_BANNER)

    async def _check_channel() -> None:
        bus = MessageBus()
        ch = EmailChannel({}, bus)
        await ch.ingest(
            sender_email="alice@example.com\r\nBcc: evil@example.com",
            subject="Hi\r\nInjected: yes",
            body="B" * 40_000,
        )
        msg = await bus.consume_inbound(timeout_s=0.2)
        assert "[email body truncated]" in msg.content
        assert "\r" not in msg.metadata["subject"]
        assert "\n" not in msg.metadata["subject"]
        assert len(msg.content) < 34_000

    asyncio.run(_check_channel())


# ---------------------------------------------------------------------------
# 9. Sandbox Execution Child-Side Output Cap & Recursion Limit
# ---------------------------------------------------------------------------


def test_sandbox_execution_enforces_child_output_cap_and_recursion_bound() -> None:
    oversized_code = "def run(inputs):\n    return {'blob': 'x' * (5 * 1024 * 1024)}\n"
    with pytest.raises(SandboxExecutionError, match="exceeded size limit"):
        execute_generated_analysis(oversized_code, {}, timeout_s=5.0)

    recursive_code = "def boom(n):\n    return boom(n + 1)\ndef run(inputs):\n    return {'v': boom(0)}\n"
    with pytest.raises(SandboxExecutionError, match="failed"):
        execute_generated_analysis(recursive_code, {}, timeout_s=5.0)


# ---------------------------------------------------------------------------
# 10. Security Audit & Private Session File Permissions
# ---------------------------------------------------------------------------


def test_external_agent_session_file_is_written_with_0600_mode(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    external_agents._save_external_session_id(  # noqa: SLF001
        agent="codex_cli",
        session_id="sess-1",
        workdir=str(tmp_path),
        remote_id="thread-abc",
    )
    session_file = tmp_path / ".annolid" / "external_agent_sessions.json"
    assert session_file.exists()
    mode = stat.S_IMODE(session_file.stat().st_mode)
    assert mode == 0o600


def test_security_audit_detects_unauth_whatsapp_bridge_and_fixes_private_files(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    annolid_dir = tmp_path / ".annolid"
    agent_dir = annolid_dir / "agent"
    agent_dir.mkdir(parents=True)
    os.chmod(agent_dir, 0o700)

    ext_sessions = annolid_dir / "external_agent_sessions.json"
    ext_sessions.write_text("{}", encoding="utf-8")
    os.chmod(ext_sessions, 0o644)

    oauth_token = agent_dir / "google_oauth_token.json"
    oauth_token.write_text('{"token":"abc"}', encoding="utf-8")
    os.chmod(oauth_token, 0o644)

    cfg_path = agent_dir / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "tools": {
                    "whatsapp": {
                        "enabled": True,
                        "bridge_mode": "python",
                        "bridge_host": "0.0.0.0",
                        "bridge_token": "",
                        "allow_from": ["15551234567"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o600)

    report = run_agent_security_audit(config_path=cfg_path, fix=True)
    check_ids = {item["check_id"] for item in report["findings"]}
    assert "unauthenticated-whatsapp-bridge" in check_ids
    assert "external-agent-sessions-permissions" in check_ids
    assert "google-oauth-file-permissions" in check_ids
    assert stat.S_IMODE(ext_sessions.stat().st_mode) == 0o600
    assert stat.S_IMODE(oauth_token.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# 11. Residual Risk Fixes: MCP Redirect/Live-URL Guards, Zulip LAN, Sandbox
# ---------------------------------------------------------------------------


def test_mcp_browser_preflight_blocks_http_redirect_to_metadata(monkeypatch) -> None:
    import urllib.error

    class _FakeTextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    class _RecordingSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def call_tool(self, name: str, args: dict) -> object:
            self.calls.append((name, dict(args)))
            return types.SimpleNamespace(content=[_FakeTextContent("ok")])

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        types.SimpleNamespace(
            types=types.SimpleNamespace(TextContent=_FakeTextContent)
        ),
    )
    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.socket.getaddrinfo",
        _fake_resolve("bounce.example", ["93.184.216.34"]),
    )

    def _redirecting_urlopen(req, timeout=3.0):
        del timeout
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=302,
            msg="Found",
            hdrs={"Location": "http://169.254.169.254/latest/meta-data/"},
            fp=None,
        )

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser.urllib.request.urlopen",
        _redirecting_urlopen,
    )
    session = _RecordingSession()

    async def _fake_ensure(_servers):
        return session

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser._ensure_mcp_browser_session",
        _fake_ensure,
    )

    tool = McpBrowserNavigateTool(mcp_servers={})
    res = json.loads(asyncio.run(tool.execute(url="https://bounce.example/redirect")))
    assert res["ok"] is False
    assert "redirect to unsafe url" in res["error"].lower()
    assert session.calls == []


def test_mcp_browser_evicts_tab_and_scrubs_content_on_post_action_redirect(
    monkeypatch,
) -> None:
    class _FakeTextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    class _RedirectedSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def call_tool(self, name: str, args: dict) -> object:
            self.calls.append((name, dict(args)))
            if name == "browser_navigate" and args.get("url") == "about:blank":
                return types.SimpleNamespace(
                    content=[_FakeTextContent("- Page URL: about:blank")]
                )
            return types.SimpleNamespace(
                content=[
                    _FakeTextContent(
                        "### Page state\n"
                        "- Page URL: http://127.0.0.1:8080/admin\n"
                        "SECRET_ADMIN_TOKEN=12345"
                    )
                ]
            )

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        types.SimpleNamespace(
            types=types.SimpleNamespace(TextContent=_FakeTextContent)
        ),
    )
    session = _RedirectedSession()

    async def _fake_ensure(_servers):
        return session

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser._ensure_mcp_browser_session",
        _fake_ensure,
    )

    tool = McpBrowserTool(mcp_servers={})
    res = json.loads(
        asyncio.run(
            tool.execute(action="act", operation="click", ref="e1", element="Link")
        )
    )
    assert res["ok"] is False
    assert "unsafe browser destination" in res["error"].lower()
    assert "SECRET_ADMIN_TOKEN" not in json.dumps(res)
    assert ("browser_navigate", {"url": "about:blank"}) in session.calls


def test_mcp_browser_blocks_screenshot_before_capture_on_delayed_js_redirect(
    monkeypatch,
) -> None:
    class _FakeTextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    class _EvalSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def list_tools(self):
            return types.SimpleNamespace(
                tools=[
                    types.SimpleNamespace(name="browser_evaluate"),
                    types.SimpleNamespace(name="browser_take_screenshot"),
                ]
            )

        async def call_tool(self, name: str, args: dict) -> object:
            self.calls.append((name, dict(args)))
            if name == "browser_evaluate":
                return types.SimpleNamespace(
                    content=[
                        _FakeTextContent(
                            '### Result\n"http://169.254.169.254/latest/meta-data/"'
                        )
                    ]
                )
            return types.SimpleNamespace(content=[_FakeTextContent("ok")])

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        types.SimpleNamespace(
            types=types.SimpleNamespace(TextContent=_FakeTextContent)
        ),
    )
    session = _EvalSession()

    async def _fake_ensure(_servers):
        return session

    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp_browser._ensure_mcp_browser_session",
        _fake_ensure,
    )

    shot_tool = McpBrowserScreenshotTool(mcp_servers={})
    res = json.loads(asyncio.run(shot_tool.execute(filename="leak.png")))
    assert res["ok"] is False
    assert "unsafe browser destination" in res["error"].lower()
    assert not any(call[0] == "browser_take_screenshot" for call in session.calls)
    assert ("browser_navigate", {"url": "about:blank"}) in session.calls


def test_generic_mcp_server_url_validation_blocks_private_and_credentials() -> None:
    from annolid.core.agent.tools.mcp import _validate_mcp_server_url

    assert _validate_mcp_server_url("http://127.0.0.1:8931/mcp") == ""
    assert _validate_mcp_server_url("https://mcp.example.com/sse") == ""
    assert (
        "private or internal"
        in _validate_mcp_server_url("http://169.254.169.254/latest/meta-data/").lower()
    )
    assert (
        "private or internal"
        in _validate_mcp_server_url("http://10.0.0.5:8080/mcp").lower()
    )
    assert (
        "credentials"
        in _validate_mcp_server_url("https://user:secret@mcp.example.com/mcp").lower()
    )


def test_zulip_allow_private_network_opt_in_and_metadata_hard_block(
    monkeypatch, tmp_path: Path
) -> None:
    from annolid.core.agent.config.schema import ZulipChannelConfig

    cfg = ZulipChannelConfig.from_dict({"allowPrivateNetwork": True})
    assert cfg.allow_private_network is True
    assert cfg.to_dict()["allow_private_network"] is True

    # Default (allow_private_network=False) blocks RFC1918 LAN IPs
    default_ch = ZulipChannel({}, MessageBus())
    blocked_lan = default_ch._request_json(  # noqa: SLF001
        method="GET",
        base_url="https://192.168.1.50",
        path="/api/v1/messages",
        user="bot@lab.local",
        api_key="k",
    )
    assert blocked_lan["result"] == "error"
    assert "private or internal" in blocked_lan["msg"].lower()

    # Opt-in allow_private_network=True permits RFC1918 LAN Zulip while keeping redirects off
    lan_ch = ZulipChannel({"allow_private_network": True}, MessageBus())

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, n=-1):
            del n
            return b'{"result":"success","messages":[]}'

    with patch("urllib.request.urlopen", return_value=_FakeResp()):
        ok_lan = lan_ch._request_json(  # noqa: SLF001
            method="GET",
            base_url="https://192.168.1.50",
            path="/api/v1/messages",
            user="bot@lab.local",
            api_key="k",
        )
    assert ok_lan["result"] == "success"

    # Even with allow_private_network=True, cloud metadata and link-local remain hard-blocked
    for meta_url in (
        "http://169.254.169.254",
        "http://metadata.google.internal",
        "http://[fe80::1]",
    ):
        meta_res = lan_ch._request_json(  # noqa: SLF001
            method="GET",
            base_url=meta_url,
            path="/latest/meta-data/",
            user="bot@lab.local",
            api_key="k",
        )
        assert meta_res["result"] == "error"
        assert "metadata" in meta_res["msg"].lower()

    # Security audit flags non-loopback plaintext HTTP Zulip
    monkeypatch.setenv("HOME", str(tmp_path))
    agent_dir = tmp_path / ".annolid" / "agent"
    agent_dir.mkdir(parents=True)
    os.chmod(agent_dir, 0o700)
    cfg_path = agent_dir / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "tools": {
                    "zulip": {
                        "enabled": True,
                        "server_url": "http://192.168.1.50:9991",
                        "allow_private_network": True,
                        "allow_from": ["alice@lab.local"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    os.chmod(cfg_path, 0o600)
    audit = run_agent_security_audit(config_path=cfg_path)
    check_ids = {item["check_id"] for item in audit["findings"]}
    assert "zulip-plaintext-http" in check_ids


def test_exec_tool_blocks_obfuscation_and_sanitizes_child_env(
    monkeypatch, tmp_path: Path
) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    tool = ExecTool(working_dir=str(ws), restrict_to_workspace=True)

    for obf_cmd in (
        "cat /e''tc/passwd",
        'cat /e"t"c/passwd',
        "cat /etc/\\passwd",
        "cat ..''/secret",
        'eval "cat /etc/passwd"',
        "echo L2V0Yy9wYXNzd2Q= | base64 -d | sh",
    ):
        err = tool._guard_command(obf_cmd, str(ws))  # noqa: SLF001
        assert err is not None and "blocked by safety guard" in err.lower()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-unit-test")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret_unit_test")
    monkeypatch.setenv("ANNOLID_SKILL_SIGNING_KEY", "signing-secret-unit-test")

    env_out = asyncio.run(tool.execute("env"))
    assert "sk-secret-unit-test" not in env_out
    assert "ghp_secret_unit_test" not in env_out
    assert "signing-secret-unit-test" not in env_out
    assert f"HOME={ws.resolve()}" in env_out


def test_sandboxed_exec_tool_applies_readonly_memory_cpu_and_ipc_limits(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools.sandboxed_shell import SandboxedExecTool

    tool = SandboxedExecTool()
    cmd = tool._build_docker_command(  # noqa: SLF001
        command="echo safe",
        cwd_path=tmp_path.resolve(),
    )
    joined = " ".join(cmd)
    assert "--read-only" in cmd
    assert "--memory 512m" in joined
    assert "--cpus 1.0" in joined
    assert "--ipc none" in joined
    assert "-e HOME=/tmp" in joined
