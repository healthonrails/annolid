"""Agent pipeline, workspace, security, secrets, eval, and cron CLI subparsers."""

from __future__ import annotations

from typing import Any, Callable, Optional

__all__ = [
    "register_agent_runtime_subparsers",
]


def _default_resolve_handler() -> Callable[[str], Callable[..., Any]]:
    from annolid.engine.cli_commands.parser_builders import _make_handler_resolver

    return _make_handler_resolver()


def _register_agent_core_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    agent_p = sub.add_parser(
        "agent",
        help="Run the unified agent pipeline and write per-video results.",
    )
    agent_p.add_argument("--video", required=True, help="Input video path.")
    agent_p.add_argument(
        "--schema",
        default=None,
        help="Optional behavior spec path (project.annolid.json/yaml).",
    )
    agent_p.add_argument(
        "--results-dir",
        default=None,
        help="Output directory for results (default: <video_stem>/).",
    )
    agent_p.add_argument(
        "--ndjson-name",
        default="agent.ndjson",
        help="NDJSON file name under the results dir (default: agent.ndjson).",
    )
    agent_p.add_argument("--max-frames", type=int, default=None)
    agent_p.add_argument("--stride", type=int, default=1)
    agent_p.add_argument("--include-llm-summary", action="store_true")
    agent_p.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable artifact cache reuse for agent runs.",
    )
    agent_p.add_argument(
        "--llm-summary-prompt",
        default="Summarize the behaviors defined in this behavior spec.",
    )
    agent_p.add_argument(
        "--vision-adapter",
        choices=("none", "maskrcnn", "dino_kpseg"),
        default="none",
        help="Optional vision adapter (default: none).",
    )
    agent_p.add_argument(
        "--vision-weights",
        default=None,
        help="Weights path for dino_kpseg vision adapter.",
    )
    agent_p.add_argument(
        "--vision-pretrained",
        action="store_true",
        help="Use pretrained weights for the vision adapter.",
    )
    agent_p.add_argument(
        "--vision-score-threshold",
        type=float,
        default=0.5,
        help="Score threshold for vision detections.",
    )
    agent_p.add_argument(
        "--vision-device",
        default=None,
        help="Override device for vision adapter (e.g., cpu, cuda).",
    )
    agent_p.add_argument(
        "--llm-adapter",
        choices=("none", "llm_chat"),
        default="none",
        help="Optional LLM adapter (default: none).",
    )
    agent_p.add_argument("--llm-profile", default=None)
    agent_p.add_argument("--llm-provider", default=None)
    agent_p.add_argument("--llm-model", default=None)
    agent_p.add_argument("--llm-persist", action="store_true")
    agent_p.add_argument(
        "--progress-interval",
        type=float,
        default=2.0,
        help="Progress print interval in seconds.",
    )
    agent_p.add_argument("--no-progress", action="store_true")
    agent_p.set_defaults(_handler=resolve("_cmd_agent"))

    agent_behavior_p = sub.add_parser(
        "agent-behavior",
        help="Run typed behavior-agent orchestration and write immutable artifacts.",
    )
    agent_behavior_p.add_argument("--video", required=True, help="Input video path.")
    agent_behavior_p.add_argument(
        "--results-dir",
        default=None,
        help="Root output directory (default: <video_stem>/).",
    )
    agent_behavior_p.add_argument(
        "--artifacts-ndjson",
        default=None,
        help="Optional TrackArtifact NDJSON input for replayable perception.",
    )
    agent_behavior_p.add_argument("--run-id", default=None)
    agent_behavior_p.add_argument("--episode-id", default=None)
    agent_behavior_p.add_argument(
        "--model-policy",
        default="annolid_behavior_agent_v1",
    )
    agent_behavior_p.add_argument(
        "--context-prompt",
        default="",
        help="Optional task prompt context for assay inference.",
    )
    agent_behavior_p.add_argument(
        "--assay",
        default="",
        help="Optional assay hint context for task inference.",
    )
    agent_behavior_p.add_argument(
        "--default-assay",
        default="unknown",
        help="Fallback assay type when keyword inference does not match.",
    )
    agent_behavior_p.add_argument(
        "--bout-frame-gap",
        type=int,
        default=20,
        help="Frame-gap threshold used to group aggression sub-events into bouts.",
    )
    agent_behavior_p.add_argument("--no-memory", action="store_true")
    agent_behavior_p.add_argument("--no-analysis", action="store_true")
    agent_behavior_p.add_argument("--fail-on-validation-error", action="store_true")
    agent_behavior_p.set_defaults(_handler=resolve("_cmd_agent_behavior"))

    onboard_p = sub.add_parser(
        "agent-onboard",
        help="Initialize an Annolid agent workspace with bootstrap templates.",
    )
    onboard_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    onboard_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing bootstrap files (legacy alias for --update).",
    )
    onboard_p.add_argument(
        "--update",
        action="store_true",
        help="Update existing bootstrap files to current template versions.",
    )
    onboard_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview onboarding/update actions without writing files.",
    )
    onboard_p.add_argument(
        "--no-backup",
        action="store_true",
        help="When updating, skip backup copies before overwriting files.",
    )
    onboard_p.add_argument(
        "--backup-dir",
        default=None,
        help="Optional backup directory for overwritten files during --update.",
    )
    onboard_p.add_argument(
        "--prune-bootstrap",
        action="store_true",
        help="Remove stale bootstrap-managed files not present in current templates.",
    )
    onboard_p.set_defaults(_handler=resolve("_cmd_agent_onboard"))

    status_p = sub.add_parser(
        "agent-status",
        help="Show Annolid agent workspace/cron status.",
    )
    status_p.set_defaults(_handler=resolve("_cmd_agent_status"))

    capabilities_p = sub.add_parser(
        "agent-capabilities",
        help="Show combined agent tool and skill capability summary.",
    )
    capabilities_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path used for both skill and tool discovery.",
    )
    capabilities_p.add_argument(
        "--provider",
        default=None,
        help="Provider override for tool policy resolution.",
    )
    capabilities_p.add_argument(
        "--model",
        default=None,
        help="Model override for tool policy resolution.",
    )
    capabilities_p.add_argument(
        "--task-hint",
        default=None,
        help="Optional task text used to score likely skills.",
    )
    capabilities_p.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum suggested skills returned for the task hint.",
    )
    capabilities_p.add_argument(
        "--config",
        default=None,
        help="Optional path to agent config JSON.",
    )
    capabilities_p.set_defaults(_handler=resolve("_cmd_agent_capabilities"))


def _register_agent_meta_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    skill_pool_p = sub.add_parser(
        "agent-skill-pool",
        help="Show effective skill pool summary and optional task-based suggestions.",
    )
    skill_pool_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path for skill discovery (default: ~/.annolid/workspace).",
    )
    skill_pool_p.add_argument(
        "--task-hint",
        default=None,
        help="Optional task text used to score and suggest relevant skills.",
    )
    skill_pool_p.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Maximum suggested skills returned when --task-hint is provided.",
    )
    skill_pool_p.set_defaults(_handler=resolve("_cmd_agent_skill_pool"))

    tool_pool_p = sub.add_parser(
        "agent-tool-pool",
        help="Show effective registered/allowed/denied agent tools for current policy.",
    )
    tool_pool_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path for tool initialization (default: ~/.annolid/workspace).",
    )
    tool_pool_p.add_argument(
        "--provider",
        default=None,
        help="Provider override for policy resolution.",
    )
    tool_pool_p.add_argument(
        "--model",
        default=None,
        help="Model override for policy resolution.",
    )
    tool_pool_p.add_argument(
        "--config",
        default=None,
        help="Optional path to agent config JSON.",
    )
    tool_pool_p.set_defaults(_handler=resolve("_cmd_agent_tool_pool"))

    snapshots_p = sub.add_parser(
        "agent-turn-snapshots",
        help="Show recent lightweight runtime turn snapshots for a session.",
    )
    snapshots_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    snapshots_p.add_argument(
        "--session-id",
        default="default",
        help="Session identifier used by the agent runtime.",
    )
    snapshots_p.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of recent snapshots to return (default: 20).",
    )
    snapshots_p.set_defaults(_handler=resolve("_cmd_agent_turn_snapshots"))

    meta_status_p = sub.add_parser(
        "agent-meta-learning-status",
        help="Show meta-learning events, failure patterns, and evolved skills.",
    )
    meta_status_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    meta_status_p.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of recent rows/items to include.",
    )
    meta_status_p.add_argument(
        "--brief",
        action="store_true",
        help="Show concise summary output without event and file details.",
    )
    meta_status_p.set_defaults(_handler=resolve("_cmd_agent_meta_learning_status"))

    meta_history_p = sub.add_parser(
        "agent-meta-learning-history",
        help="Show detailed meta-learning evolution history.",
    )
    meta_history_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    meta_history_p.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum number of recent evolution events to include.",
    )
    meta_history_p.add_argument(
        "--full",
        action="store_true",
        help="Include larger skill content excerpts in history output.",
    )
    meta_history_p.set_defaults(_handler=resolve("_cmd_agent_meta_learning_history"))

    meta_maintenance_status_p = sub.add_parser(
        "agent-meta-learning-maintenance-status",
        help="Show idle-window maintenance scheduler status.",
    )
    meta_maintenance_status_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    meta_maintenance_status_p.set_defaults(
        _handler=resolve("_cmd_agent_meta_learning_maintenance_status")
    )

    meta_maintenance_next_window_p = sub.add_parser(
        "agent-meta-learning-maintenance-next-window",
        help="Estimate when the next maintenance/evolution window will open.",
    )
    meta_maintenance_next_window_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    meta_maintenance_next_window_p.set_defaults(
        _handler=resolve("_cmd_agent_meta_learning_maintenance_next_window")
    )

    meta_maintenance_p = sub.add_parser(
        "agent-meta-learning-maintenance-run",
        help="Run idle-window meta-learning maintenance/evolution jobs.",
    )
    meta_maintenance_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    meta_maintenance_p.add_argument(
        "--force",
        action="store_true",
        help="Run maintenance regardless of current idle-window state.",
    )
    meta_maintenance_p.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Maximum pending jobs to process in this run.",
    )
    meta_maintenance_p.set_defaults(
        _handler=resolve("_cmd_agent_meta_learning_maintenance_run")
    )

    skills_import_p = sub.add_parser(
        "agent-skills-import",
        help="Import and adapt external skill packs into workspace skills.",
    )
    skills_import_p.add_argument(
        "--workspace",
        default=None,
        help="Workspace path (default: ~/.annolid/workspace).",
    )
    skills_import_p.add_argument(
        "--source-dir",
        required=True,
        help="Directory containing */SKILL.md skills (e.g. MetaClaw memory_data/skills).",
    )
    skills_import_p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing workspace skills with same name.",
    )
    skills_import_p.set_defaults(_handler=resolve("_cmd_agent_skills_import"))


def _register_agent_security_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    security_check_p = sub.add_parser(
        "agent-security-check",
        help="Check agent key/config security posture (permissions + secret persistence).",
    )
    security_check_p.set_defaults(_handler=resolve("_cmd_agent_security_check"))

    security_audit_p = sub.add_parser(
        "agent-security-audit",
        help="Audit agent security posture and optionally fix local permission issues.",
    )
    security_audit_p.add_argument("--config", default=None)
    security_audit_p.add_argument(
        "--fix",
        action="store_true",
        help="Apply safe permission fixes for local agent state files.",
    )
    security_audit_p.set_defaults(_handler=resolve("_cmd_agent_security_audit"))

    secrets_audit_p = sub.add_parser(
        "agent-secrets-audit",
        help="Audit agent config plaintext secrets and secret references.",
    )
    secrets_audit_p.add_argument("--config", default=None)
    secrets_audit_p.set_defaults(_handler=resolve("_cmd_agent_secrets_audit"))

    secrets_set_p = sub.add_parser(
        "agent-secrets-set",
        help="Attach a secret reference to an agent config path.",
    )
    secrets_set_p.add_argument("--config", default=None)
    secrets_set_p.add_argument("--path", required=True)
    secrets_set_p.add_argument("--env", default=None)
    secrets_set_p.add_argument("--local", default=None)
    secrets_set_p.add_argument(
        "--value",
        default="",
        help="Secret value to store when using --local.",
    )
    secrets_set_p.set_defaults(_handler=resolve("_cmd_agent_secrets_set"))

    secrets_remove_p = sub.add_parser(
        "agent-secrets-remove",
        help="Remove a secret reference from an agent config path.",
    )
    secrets_remove_p.add_argument("--config", default=None)
    secrets_remove_p.add_argument("--path", required=True)
    secrets_remove_p.add_argument("--delete-local-value", action="store_true")
    secrets_remove_p.set_defaults(_handler=resolve("_cmd_agent_secrets_remove"))

    secrets_migrate_p = sub.add_parser(
        "agent-secrets-migrate",
        help="Migrate plaintext agent config secrets into the local secret store.",
    )
    secrets_migrate_p.add_argument("--config", default=None)
    secrets_migrate_p.add_argument(
        "--apply",
        action="store_true",
        help="Write local secret refs and scrub plaintext values.",
    )
    secrets_migrate_p.set_defaults(_handler=resolve("_cmd_agent_secrets_migrate"))

    config_migrate_p = sub.add_parser(
        "agent-config-migrate",
        help=(
            "Migrate legacy Google integration settings "
            "to the current googleAuth/googleDrive structure."
        ),
    )
    config_migrate_p.add_argument("--config", default=None)
    config_migrate_p.add_argument(
        "--apply",
        action="store_true",
        help="Write migrated config to disk.",
    )
    config_migrate_p.set_defaults(_handler=resolve("_cmd_agent_config_migrate"))


def _register_agent_box_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    box_auth_url_p = sub.add_parser(
        "agent-box-auth-url",
        help="Build a Box OAuth authorization URL for first-run consent.",
    )
    box_auth_url_p.add_argument("--config", default=None)
    box_auth_url_p.add_argument("--client-id", default=None)
    box_auth_url_p.add_argument(
        "--authorize-base-url",
        default=None,
        help=(
            "Box org host for auth, for example "
            "https://my_org_xxx.account.box.com or https://ent.box.com."
        ),
    )
    box_auth_url_p.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the generated Box auth URL in your default browser.",
    )
    box_auth_url_p.add_argument(
        "--redirect-uri",
        default=None,
        help="OAuth redirect URI configured in your Box app.",
    )
    box_auth_url_p.add_argument("--state", default=None)
    box_auth_url_p.set_defaults(_handler=resolve("_cmd_agent_box_auth_url"))

    box_auth_exchange_p = sub.add_parser(
        "agent-box-auth-exchange",
        help="Exchange a Box OAuth authorization code for access and refresh tokens.",
    )
    box_auth_exchange_p.add_argument("--config", default=None)
    box_auth_exchange_p.add_argument("--client-id", default=None)
    box_auth_exchange_p.add_argument("--client-secret", default=None)
    box_auth_exchange_p.add_argument(
        "--authorize-base-url",
        default=None,
        help="Persist the Box org auth host alongside the exchanged tokens.",
    )
    box_auth_exchange_p.add_argument(
        "--redirect-uri",
        default=None,
        help="OAuth redirect URI used when requesting the authorization code.",
    )
    box_auth_exchange_p.add_argument("--code", required=True)
    box_auth_exchange_p.add_argument("--token-url", default=None)
    box_auth_exchange_p.add_argument(
        "--persist",
        action="store_true",
        help="Persist received tokens to tools.box.* in agent config.",
    )
    box_auth_exchange_p.add_argument(
        "--disable-box",
        dest="enable_box",
        action="store_false",
        help="Do not enable tools.box when persisting.",
    )
    box_auth_exchange_p.set_defaults(
        enable_box=True, _handler=resolve("_cmd_agent_box_auth_exchange")
    )

    box_refresh_p = sub.add_parser(
        "agent-box-token-refresh",
        help="Refresh Box access token using OAuth refresh_token grant.",
    )
    box_refresh_p.add_argument("--config", default=None)
    box_refresh_p.add_argument("--client-id", default=None)
    box_refresh_p.add_argument("--client-secret", default=None)
    box_refresh_p.add_argument("--refresh-token", default=None)
    box_refresh_p.add_argument("--token-url", default=None)
    box_refresh_p.add_argument(
        "--persist",
        action="store_true",
        help="Persist refreshed access/refresh tokens to tools.box.* in agent config.",
    )
    box_refresh_p.set_defaults(_handler=resolve("_cmd_agent_box_token_refresh"))


def _register_agent_ops_cron_subparsers(
    sub: Any,
    resolve: Callable[[str], Callable[..., Any]],
) -> None:
    update_p = sub.add_parser(
        "agent-update",
        help="Check for agent updates and optionally apply them.",
    )
    update_p.add_argument(
        "--channel",
        choices=("stable", "beta", "dev"),
        default="stable",
        help="Update channel policy (default: stable).",
    )
    update_p.add_argument(
        "--timeout-s",
        type=float,
        default=4.0,
        help="PyPI metadata request timeout in seconds (default: 4.0).",
    )
    update_p.add_argument(
        "--apply",
        action="store_true",
        help="Prepare an update run (dry-run unless --execute is also set).",
    )
    update_p.add_argument(
        "--execute",
        action="store_true",
        help="Execute update commands (only used with --apply).",
    )
    update_p.add_argument(
        "--skip-doctor",
        action="store_true",
        help="Skip post-update validation commands.",
    )
    update_p.add_argument(
        "--require-signature",
        action="store_true",
        help="Require a valid signed update manifest before staging/apply.",
    )
    update_p.set_defaults(_handler=resolve("_cmd_agent_update"))

    eval_p = sub.add_parser(
        "agent-eval",
        help="Replay traces, score outcomes, compare baseline vs candidate.",
    )
    eval_p.add_argument("--traces", required=True, help="Eval traces (.json/.jsonl).")
    eval_p.add_argument(
        "--candidate-responses",
        required=True,
        help="Candidate responses (.json/.jsonl).",
    )
    eval_p.add_argument(
        "--baseline-responses",
        default=None,
        help="Optional baseline responses (.json/.jsonl).",
    )
    eval_p.add_argument("--out", required=True, help="Output report JSON path.")
    eval_p.add_argument(
        "--max-regressions",
        type=int,
        default=0,
        help="Fail if regressions exceed this threshold (default: 0).",
    )
    eval_p.set_defaults(_handler=resolve("_cmd_agent_eval"))

    cron_list_p = sub.add_parser(
        "agent-cron-list", help="List scheduled Annolid agent cron jobs."
    )
    cron_list_p.add_argument(
        "--all", action="store_true", help="Include disabled jobs."
    )
    cron_list_p.set_defaults(_handler=resolve("_cmd_agent_cron_list"))

    cron_add_p = sub.add_parser(
        "agent-cron-add", help="Add a scheduled Annolid agent cron job."
    )
    cron_add_p.add_argument("--name", required=True, help="Job name.")
    cron_add_p.add_argument("--message", required=True, help="Message payload.")
    cron_add_p.add_argument(
        "--every", type=int, default=None, help="Run every N seconds."
    )
    cron_add_p.add_argument(
        "--cron",
        dest="cron_expr",
        default=None,
        help="Cron expression, e.g. '0 9 * * *'.",
    )
    cron_add_p.add_argument(
        "--tz",
        default=None,
        help="IANA timezone for --cron, e.g. America/New_York.",
    )
    cron_add_p.add_argument(
        "--at",
        default=None,
        help="Run once at ISO datetime, e.g. 2026-02-11T10:00:00.",
    )
    cron_add_p.add_argument(
        "--deliver",
        action="store_true",
        help="Mark response as deliverable to channel recipient.",
    )
    cron_add_p.add_argument("--channel", default=None, help="Channel name.")
    cron_add_p.add_argument("--to", default=None, help="Recipient ID.")
    cron_add_p.set_defaults(_handler=resolve("_cmd_agent_cron_add"))

    cron_rm_p = sub.add_parser(
        "agent-cron-remove", help="Remove an Annolid agent cron job by ID."
    )
    cron_rm_p.add_argument("job_id", help="Job ID.")
    cron_rm_p.set_defaults(_handler=resolve("_cmd_agent_cron_remove"))

    cron_enable_p = sub.add_parser(
        "agent-cron-enable",
        help="Enable or disable an Annolid agent cron job.",
    )
    cron_enable_p.add_argument("job_id", help="Job ID.")
    cron_enable_p.add_argument(
        "--disable", action="store_true", help="Disable instead of enable."
    )
    cron_enable_p.set_defaults(_handler=resolve("_cmd_agent_cron_enable"))

    cron_run_p = sub.add_parser(
        "agent-cron-run", help="Manually run an Annolid agent cron job."
    )
    cron_run_p.add_argument("job_id", help="Job ID.")
    cron_run_p.add_argument(
        "--force", action="store_true", help="Run even if currently disabled."
    )
    cron_run_p.set_defaults(_handler=resolve("_cmd_agent_cron_run"))


def register_agent_runtime_subparsers(
    sub: Any,
    resolve_handler: Optional[Callable[[str], Callable[..., Any]]] = None,
) -> None:
    """Register agent pipeline, workspace, capabilities, security, secrets, Box OAuth, eval, and cron subparsers."""
    resolve = resolve_handler or _default_resolve_handler()
    _register_agent_core_subparsers(sub, resolve)
    _register_agent_meta_subparsers(sub, resolve)
    _register_agent_security_subparsers(sub, resolve)
    _register_agent_box_subparsers(sub, resolve)
    _register_agent_ops_cron_subparsers(sub, resolve)
