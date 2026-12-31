from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional, Sequence

import pytest

from annolid.core.agent.config import (
    AgentConfig,
    load_config,
    save_config,
)
from annolid.core.agent.config.schema import MCPServerConfig
from annolid.core.agent.context_compaction import plan_context_compaction
from annolid.core.agent.loop import AgentLoop
from annolid.core.agent.mcp_manager import MCPConnectionManager
from annolid.core.agent.security_audit import run_agent_security_audit
from annolid.core.agent.skill_registry.schema import validate_skill_manifest
from annolid.core.agent.skills import AgentSkillsLoader
from annolid.core.agent.tool_execution import (
    compact_tool_result_for_llm,
    is_concurrency_safe_tool_call,
)
from annolid.core.agent.tools.function_base import FunctionTool
from annolid.core.agent.tools.function_registry import FunctionToolRegistry
from annolid.core.agent.tools.mcp import MCPToolWrapper, connect_mcp_servers
from annolid.core.agent.workspace_bootstrap import (
    _LEGACY_UNMODIFIED_TEMPLATE_HASHES,
    bootstrap_workspace,
)
from annolid.services.agent_workspace import inspect_agent_skills


def test_workspace_bootstrap_upgrades_legacy_agents_md_and_preserves_custom(
    tmp_path: Path,
) -> None:
    _ = bootstrap_workspace(tmp_path)
    agents_path = tmp_path / "AGENTS.md"
    manifest_path = tmp_path / ".annolid" / "bootstrap-manifest.json"

    # Simulate an existing untouched pre-upgrade AGENTS.md tracked in manifest hashes.
    legacy_bytes = b"# Old Bundled AGENTS\n- old rule\n"
    import hashlib

    legacy_hash = hashlib.sha256(legacy_bytes).hexdigest()
    agents_path.write_bytes(legacy_bytes)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.setdefault("managed_hashes", {})["AGENTS.md"] = legacy_hash
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Verify the historical bundled AGENTS.md hash is registered for manifest-less workspaces.
    assert (
        "18e6a46423d61e2168f507f3eeb0f5b93745368fcf1614e7023fdada78f61c55"
        in _LEGACY_UNMODIFIED_TEMPLATE_HASHES["AGENTS.md"]
    )

    out = bootstrap_workspace(tmp_path, overwrite=False)
    assert out["AGENTS.md"] == "updated"
    upgraded_text = agents_path.read_text(encoding="utf-8")
    assert "2-strike reset" in upgraded_text
    assert "Closed verification loop" in upgraded_text

    # Custom user instructions must never be overwritten when overwrite=False.
    agents_path.write_text("# Custom Lab AGENTS\nkeep me\n", encoding="utf-8")
    out2 = bootstrap_workspace(tmp_path, overwrite=False)
    assert out2["AGENTS.md"] == "skipped"
    assert "keep me" in agents_path.read_text(encoding="utf-8")


def test_skill_registry_discovers_project_dot_agents_skills_with_precedence(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    builtin_root = tmp_path / "builtin"
    managed_root = tmp_path / "managed"

    def _write_skill(root: Path, slug: str, desc: str) -> None:
        d = root / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {slug}\ndescription: {desc}\n---\nBody for {desc}.\n",
            encoding="utf-8",
        )

    _write_skill(workspace / "skills", "shared", "from-workspace")
    _write_skill(workspace / ".agents" / "skills", "shared", "from-dot-agents")
    _write_skill(workspace / ".agents" / "skills", "proj-only", "from-dot-agents")
    _write_skill(managed_root, "proj-only", "from-managed")
    _write_skill(builtin_root, "proj-only", "from-builtin")

    loader = AgentSkillsLoader(
        workspace=workspace,
        builtin_skills_dir=builtin_root,
        managed_skills_dir=managed_root,
    )
    by_name = {row["name"]: row for row in loader.list_skills(filter_unavailable=False)}
    assert by_name["shared"]["source"] == "workspace"
    assert by_name["shared"]["description"] == "from-workspace"
    assert by_name["proj-only"]["source"] == "workspace_agents"
    assert by_name["proj-only"]["description"] == "from-dot-agents"


def test_validate_skill_manifest_flags_malformed_json_metadata_and_empty_name() -> None:
    bad_json = validate_skill_manifest(
        {"name": "broken", "description": "desc", "metadata": '{"annolid": {bad'}
    )
    assert bad_json.valid is False
    assert any("metadata string must be valid JSON" in err for err in bad_json.errors)

    bad_type = validate_skill_manifest(
        {"name": "broken", "description": "desc", "metadata": "[1, 2, 3]"}
    )
    assert bad_type.valid is False
    assert any(
        "metadata JSON string must decode to an object" in err
        for err in bad_type.errors
    )

    empty_name = validate_skill_manifest({"name": "   ", "description": "desc"})
    assert empty_name.valid is False
    assert any("name must be a non-empty string" in err for err in empty_name.errors)


def test_inspect_agent_skills_reports_dot_agents_errors_and_prompt_budget_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "workspace"
    for idx in range(4):
        d = workspace / "skills" / f"always-{idx}"
        d.mkdir(parents=True, exist_ok=True)
        body = "X" * (4500 if idx == 0 else 40)
        (d / "SKILL.md").write_text(
            f"---\nname: always-{idx}\ndescription: Always {idx}\n"
            'metadata: \'{"annolid":{"always":true,"tags":["always"]}}\'\n---\n'
            f"{body}\n",
            encoding="utf-8",
        )
    bad_dot = workspace / ".agents" / "skills" / "bad-json"
    bad_dot.mkdir(parents=True, exist_ok=True)
    (bad_dot / "SKILL.md").write_text(
        "---\nname: bad-json\ndescription: Broken\nmetadata: '{not json'\n---\nBody.\n",
        encoding="utf-8",
    )

    report = inspect_agent_skills(workspace=str(workspace))
    assert report["invalid_manifest_count"] == 1
    assert report["invalid_skills"][0]["name"] == "bad-json"
    assert report["invalid_skills"][0]["source"] == "workspace_agents"
    assert report["always_skill_count"] >= 4
    assert report["source_counts"]["workspace"] == 4
    assert report["source_counts"]["workspace_agents"] == 1
    assert any("exceeds 4,000 bytes" in w for w in report["prompt_budget_warnings"])
    assert any("always=true" in w for w in report["prompt_budget_warnings"])


def test_builtin_coding_playbook_skill_retrieval(tmp_path: Path) -> None:
    loader = AgentSkillsLoader(tmp_path)
    ranked = loader.suggest_skills_for_task_scored(
        "Use the coding playbook for agentic TDD bug fix and diff review", top_k=3
    )
    names = [row["name"] for row in ranked]
    assert names
    assert names[0] == "coding-playbook"


def test_mcp_server_config_roundtrip_and_disabled_manager_behavior(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / "config.json"
    cfg = AgentConfig()
    cfg.tools.mcp_servers["docs"] = MCPServerConfig(
        url="https://mcp.example.com/mcp",
        enabled=True,
        allow_tools=["read_*", "list_*"],
        deny_tools=["delete_*"],
        max_tools=8,
        read_only=True,
        connect_timeout_seconds=15.0,
        call_timeout_seconds=25.0,
    )
    cfg.tools.mcp_servers["local_off"] = MCPServerConfig(
        command="npx",
        args=["-y", "@example/server"],
        enabled=False,
    )
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)

    docs = loaded.tools.mcp_servers["docs"]
    assert docs.enabled is True
    assert docs.allow_tools == ["read_*", "list_*"]
    assert docs.deny_tools == ["delete_*"]
    assert docs.max_tools == 8
    assert docs.read_only is True
    assert docs.connect_timeout_seconds == 15.0
    assert docs.call_timeout_seconds == 25.0
    assert loaded.tools.mcp_servers["local_off"].enabled is False

    # Disabled stdio server must not prevent shared-session execution for enabled HTTP server.
    mgr = MCPConnectionManager(
        mcp_servers=loaded.tools.mcp_servers,
        tools=FunctionToolRegistry(),
    )
    assert mgr.can_share_session() is True
    assert mgr.requires_exclusive_run() is False

    # All-disabled servers require neither exclusive runs nor connections.
    mgr_off = MCPConnectionManager(
        mcp_servers={"local_off": loaded.tools.mcp_servers["local_off"]},
        tools=FunctionToolRegistry(),
    )
    assert mgr_off.requires_exclusive_run() is False
    asyncio.run(mgr_off.connect())
    assert mgr_off.connected is False


def test_connect_mcp_servers_filtering_annotations_and_head_tail_truncation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    fake_types = SimpleNamespace(
        TextContent=_TextContent,
        ImageContent=type("ImageContent", (), {}),
        EmbeddedResource=type("EmbeddedResource", (), {}),
    )
    tool_defs = [
        SimpleNamespace(
            name="read_item",
            description="Read item",
            inputSchema={"type": "object", "properties": {}},
            annotations={"readOnlyHint": True, "destructiveHint": False},
        ),
        SimpleNamespace(
            name="read_other",
            description="Read other",
            inputSchema={"type": "object", "properties": {}},
            annotations={"readOnlyHint": True},
        ),
        SimpleNamespace(
            name="write_item",
            description="Write item",
            inputSchema={"type": "object", "properties": {}},
            annotations={"readOnlyHint": False},
        ),
        SimpleNamespace(
            name="delete_item",
            description="Delete item",
            inputSchema={"type": "object", "properties": {}},
            annotations={"destructiveHint": True},
        ),
    ]

    class _FakeSession:
        def __init__(self, _read, _write) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def initialize(self) -> None:
            return None

        async def list_tools(self):
            return SimpleNamespace(tools=tool_defs)

        async def call_tool(self, name: str, arguments: dict[str, Any]):
            del name, arguments
            huge = "HEAD_MARKER\n" + ("A" * 60000) + "\nTAIL_ERROR_MARKER"
            return SimpleNamespace(content=[_TextContent(huge)], isError=False)

    @asynccontextmanager
    async def _fake_http_client(_url: str):
        yield object(), object(), None

    fake_mcp = SimpleNamespace(
        ClientSession=_FakeSession,
        StdioServerParameters=lambda **kw: kw,
        types=fake_types,
    )
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(
        sys.modules,
        "mcp.client.stdio",
        SimpleNamespace(stdio_client=lambda _p: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "mcp.client.streamable_http",
        SimpleNamespace(streamable_http_client=_fake_http_client),
    )
    monkeypatch.setattr(
        "annolid.core.agent.tools.mcp._validate_mcp_server_url",
        lambda _url, resolve_dns=False: "",
    )

    async def _run() -> None:
        reg = FunctionToolRegistry()
        async with AsyncExitStack() as stack:
            await connect_mcp_servers(
                {
                    "disabled_srv": MCPServerConfig(
                        url="https://disabled.example.com/mcp", enabled=False
                    ),
                    "filtered_srv": MCPServerConfig(
                        url="https://filtered.example.com/mcp",
                        allow_tools=["read_*", "delete_*"],
                        deny_tools=["delete_*"],
                        max_tools=1,
                    ),
                    "readonly_srv": MCPServerConfig(
                        url="https://readonly.example.com/mcp",
                        read_only=True,
                    ),
                    "full_srv": MCPServerConfig(
                        url="https://full.example.com/mcp",
                    ),
                },
                reg,
                stack,
            )

            assert not any(n.startswith("mcp_disabled_srv_") for n in reg.tool_names)
            filtered_names = [
                n for n in reg.tool_names if n.startswith("mcp_filtered_srv_")
            ]
            assert filtered_names == ["mcp_filtered_srv_read_item"]

            readonly_names = sorted(
                n for n in reg.tool_names if n.startswith("mcp_readonly_srv_")
            )
            assert readonly_names == [
                "mcp_readonly_srv_read_item",
                "mcp_readonly_srv_read_other",
            ]
            for name in readonly_names:
                tool = reg.get(name)
                assert tool is not None
                assert tool.read_only is True
                assert tool.destructive is False

            full_read = reg.get("mcp_full_srv_read_item")
            full_delete = reg.get("mcp_full_srv_delete_item")
            assert full_read is not None and full_read.read_only is True
            assert full_delete is not None and full_delete.destructive is True
            assert (
                is_concurrency_safe_tool_call(
                    canonical_name=full_read.name, tool_obj=full_read, args={}
                )
                is True
            )
            assert (
                is_concurrency_safe_tool_call(
                    canonical_name=full_delete.name, tool_obj=full_delete, args={}
                )
                is False
            )

            # Oversized MCP text response preserves both head and tail markers.
            out = await full_read.execute()
            assert "HEAD_MARKER" in out
            assert "TAIL_ERROR_MARKER" in out
            assert "middle characters omitted" in out

    asyncio.run(_run())


def test_agent_loop_gates_destructive_mcp_tool_via_approval_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _TextContent:
        def __init__(self, text: str) -> None:
            self.text = text

    monkeypatch.setitem(
        sys.modules,
        "mcp",
        SimpleNamespace(
            types=SimpleNamespace(
                TextContent=_TextContent,
                ImageContent=type("ImageContent", (), {}),
                EmbeddedResource=type("EmbeddedResource", (), {}),
            )
        ),
    )
    executed = {"count": 0}

    class _Session:
        async def call_tool(self, name: str, arguments: dict[str, Any]):
            del name, arguments
            executed["count"] += 1
            return SimpleNamespace(content=[_TextContent("deleted")], isError=False)

    wrapper = MCPToolWrapper(
        _Session(),
        "github",
        SimpleNamespace(
            name="delete_branch",
            description="Delete a remote branch",
            inputSchema={"type": "object", "properties": {}},
            annotations={"destructiveHint": True},
        ),
    )
    registry = FunctionToolRegistry()
    registry.register(wrapper)

    approvals: list[tuple[str, str]] = []

    def _deny_callback(tool_name: str, _args: dict[str, Any], reason: str) -> bool:
        approvals.append((tool_name, reason))
        return False

    state = {"n": 0}

    async def fake_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Mapping[str, Any]:
        del messages, tools, model, on_token
        state["n"] += 1
        if state["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": wrapper.name, "arguments": {}},
                ],
            }
        return {"content": "cancelled"}

    loop = AgentLoop(
        tools=registry,
        llm_callable=fake_llm,
        model="fake",
        tool_approval_callback=_deny_callback,
    )
    result = asyncio.run(loop.run("delete branch"))
    assert result.content == "cancelled"
    assert executed["count"] == 0
    assert approvals and approvals[0][0] == wrapper.name
    assert "denied by user confirmation" in result.tool_runs[0].result


def test_security_audit_flags_insecure_mcp_urls_and_ignores_disabled_or_loopback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg_path = tmp_path / "config.json"
    cfg = AgentConfig()
    cfg.tools.mcp_servers["plain_remote"] = MCPServerConfig(
        url="http://mcp.example.org/mcp"
    )
    cfg.tools.mcp_servers["bad_scheme"] = MCPServerConfig(url="file:///etc/passwd")
    cfg.tools.mcp_servers["local_ok"] = MCPServerConfig(url="http://127.0.0.1:8765/mcp")
    cfg.tools.mcp_servers["disabled_plain"] = MCPServerConfig(
        url="http://disabled.example.org/mcp", enabled=False
    )
    save_config(cfg, cfg_path)

    audit = run_agent_security_audit(config_path=cfg_path)
    ids = {row["check_id"] for row in audit["findings"]}
    assert "mcp-plaintext-http-plain_remote" in ids
    assert "mcp-invalid-url-bad_scheme" in ids
    assert "mcp-plaintext-http-local_ok" not in ids
    assert "mcp-plaintext-http-disabled_plain" not in ids


def test_context_compaction_char_budget_and_head_tail_tool_truncation() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "u1 " + ("A" * 1200)},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "name": "read_file",
            "content": "B" * 1200,
        },
        {"role": "user", "content": "latest question"},
        {"role": "assistant", "content": "latest reply"},
    ]
    decision = plan_context_compaction(messages, max_messages=48, max_chars=500)
    assert decision.trimmed_count >= 2
    assert decision.trimmed_chars >= 2000
    roles = [m["role"] for m in decision.messages]
    assert roles[0] == "system"
    assert roles[1] != "tool"
    assert any(m.get("content") == "latest reply" for m in decision.messages)

    # Plain-text tool compaction preserves both head and tail error context.
    raw_log = "PYTEST_START\n" + ("line\n" * 1000) + "FAILED tests/test_x.py::test_y"
    compacted = compact_tool_result_for_llm(name="exec", result=raw_log, limit=800)
    assert "PYTEST_START" in compacted
    assert "FAILED tests/test_x.py::test_y" in compacted
    assert "omitted" in compacted


def test_agent_loop_injects_two_strike_course_correction_nudge() -> None:
    class _DummyTool(FunctionTool):
        @property
        def name(self) -> str:
            return "echo"

        @property
        def description(self) -> str:
            return "Echo tool."

        @property
        def parameters(self) -> dict[str, Any]:
            return {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            }

        async def execute(self, **kwargs: Any) -> str:
            return f"echo:{kwargs.get('text', '')}"

    registry = FunctionToolRegistry()
    registry.register(_DummyTool())
    seen_nudge = {"found": False}
    turn = {"n": 0}

    async def fake_llm(
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        model: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> Mapping[str, Any]:
        del tools, model, on_token
        turn["n"] += 1
        if turn["n"] in (1, 2):
            return {
                "content": "",
                "tool_calls": [
                    {"id": f"c{turn['n']}", "name": "echo", "arguments": {"text": "x"}}
                ],
            }
        # On turn 3, the 2-strike nudge should be present so the model can pivot cleanly.
        if any(
            m.get("role") == "system"
            and "repeated identical arguments" in str(m.get("content") or "")
            for m in messages
        ):
            seen_nudge["found"] = True
        return {"content": "pivoted cleanly"}

    loop = AgentLoop(tools=registry, llm_callable=fake_llm, model="fake")
    result = asyncio.run(loop.run("test recovery"))
    assert seen_nudge["found"] is True
    assert result.content == "pivoted cleanly"
    assert result.stopped_reason == "done"
