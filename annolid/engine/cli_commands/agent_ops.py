"""Agent operator dispatchers and agent/skills/memory/eval/cron/security/update CLI handlers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from annolid.engine.cli_commands.runtime_ops import dispatch_runtime_operator_command

__all__ = [
    "_cmd_agent",
    "_cmd_agent_acp_bridge",
    "_cmd_agent_behavior",
    "_cmd_agent_box_auth_exchange",
    "_cmd_agent_box_auth_url",
    "_cmd_agent_box_token_refresh",
    "_cmd_agent_capabilities",
    "_cmd_agent_config_migrate",
    "_cmd_agent_cron_add",
    "_cmd_agent_cron_enable",
    "_cmd_agent_cron_list",
    "_cmd_agent_cron_remove",
    "_cmd_agent_cron_run",
    "_cmd_agent_eval",
    "_cmd_agent_eval_build_regression",
    "_cmd_agent_eval_gate",
    "_cmd_agent_feedback_add",
    "_cmd_agent_memory_flush",
    "_cmd_agent_memory_inspect",
    "_cmd_agent_meta_learning_history",
    "_cmd_agent_meta_learning_maintenance_next_window",
    "_cmd_agent_meta_learning_maintenance_run",
    "_cmd_agent_meta_learning_maintenance_status",
    "_cmd_agent_meta_learning_status",
    "_cmd_agent_onboard",
    "_cmd_agent_secrets_audit",
    "_cmd_agent_secrets_migrate",
    "_cmd_agent_secrets_remove",
    "_cmd_agent_secrets_set",
    "_cmd_agent_security_audit",
    "_cmd_agent_security_check",
    "_cmd_agent_skill_pool",
    "_cmd_agent_skills_import",
    "_cmd_agent_skills_inspect",
    "_cmd_agent_skills_refresh",
    "_cmd_agent_skills_shadow",
    "_cmd_agent_status",
    "_cmd_agent_tool_pool",
    "_cmd_agent_turn_snapshots",
    "_cmd_agent_update",
    "_cmd_agent_validate_tools",
    "_cmd_update_check",
    "_cmd_update_rollback",
    "_cmd_update_run",
    "_cmd_validate_agent_output",
    "_dispatch_agent_operator_command",
    "_dispatch_operator_commands",
    "_find_agent_config_plaintext_secret_paths",
    "_find_persisted_secret_keys",
    "_is_private_dir_mode",
    "_is_private_file_mode",
    "_mode_octal",
]


def _resolve_cli_callable(
    cli_module: Any,
    name: str,
    fallback: Callable[..., Any],
) -> Callable[..., Any]:
    target = (
        cli_module if cli_module is not None else sys.modules.get("annolid.engine.cli")
    )
    if target is not None:
        candidate = getattr(target, name, None)
        if callable(candidate):
            return candidate
    return fallback


def _cmd_validate_agent_output(args: argparse.Namespace) -> int:
    """Validate Annolid agent NDJSON output against the canonical JSON Schema."""
    from annolid.core.output.validate import (
        AgentOutputValidationError,
        validate_agent_record,
    )

    ndjson_path = Path(args.ndjson).expanduser().resolve()
    if not ndjson_path.exists():
        print(f"[annolid-run] NDJSON file not found: {ndjson_path}", file=sys.stderr)
        return 2

    max_errors = int(args.max_errors)
    if max_errors < 1:
        max_errors = 1

    total = 0
    errors = 0
    with ndjson_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            total += 1
            try:
                record = json.loads(raw)
                if not isinstance(record, dict):
                    raise AgentOutputValidationError("Record must be a JSON object.")
                validate_agent_record(record)
            except (json.JSONDecodeError, AgentOutputValidationError) as exc:
                errors += 1
                print(
                    f"[annolid-run] Invalid record at {ndjson_path}:{lineno}: {exc}",
                    file=sys.stderr,
                )
                if errors >= max_errors:
                    return 1

    summary = {"ndjson": str(ndjson_path), "records": total, "errors": errors}
    print(json.dumps(summary, indent=2))
    return 0 if errors == 0 else 1


def _cmd_agent_validate_tools(
    _: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_tooling import validate_agent_tools as runner

    summary, exit_code = runner()
    print(json.dumps(summary, indent=2))
    return exit_code


def _cmd_agent(args: argparse.Namespace) -> int:
    import time

    from annolid.services.agent import AgentPipelineRequest, run_agent_pipeline

    last_print = 0.0

    def _progress(frame_idx: int, written: int, total: int | None) -> None:
        nonlocal last_print
        if args.no_progress:
            return
        now = time.monotonic()
        if now - last_print < float(args.progress_interval):
            return
        last_print = now
        if total and total > 0:
            pct = int(round((written / max(total, 1)) * 100))
            print(
                f"[annolid-run] agent progress: frame={frame_idx} records={written} ({pct}%)",
                file=sys.stderr,
            )
        else:
            print(
                f"[annolid-run] agent progress: frame={frame_idx} records={written}",
                file=sys.stderr,
            )

    result = run_agent_pipeline(
        AgentPipelineRequest(
            video_path=str(args.video),
            behavior_spec_path=(str(args.schema) if args.schema else None),
            results_dir=(str(args.results_dir) if args.results_dir else None),
            out_ndjson_name=str(args.ndjson_name),
            max_frames=args.max_frames,
            stride=int(args.stride),
            include_llm_summary=bool(args.include_llm_summary),
            llm_summary_prompt=str(args.llm_summary_prompt),
            vision_adapter=str(args.vision_adapter or "none"),
            vision_pretrained=bool(args.vision_pretrained),
            vision_score_threshold=float(args.vision_score_threshold),
            vision_device=(str(args.vision_device) if args.vision_device else None),
            vision_weights=(str(args.vision_weights) if args.vision_weights else None),
            llm_adapter=str(args.llm_adapter or "none"),
            llm_profile=(str(args.llm_profile) if args.llm_profile else None),
            llm_provider=(str(args.llm_provider) if args.llm_provider else None),
            llm_model=(str(args.llm_model) if args.llm_model else None),
            llm_persist=bool(args.llm_persist),
            reuse_cache=not bool(args.no_cache),
        ),
        progress_callback=_progress,
    )

    summary = {
        "results_dir": str(result.results_dir),
        "ndjson_path": str(result.ndjson_path),
        "store_path": str(result.store_path),
        "records_written": result.records_written,
        "total_frames": result.total_frames,
        "stopped": result.stopped,
        "cached": result.cached,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_agent_behavior(args: argparse.Namespace) -> int:
    from annolid.services.behavior_agent.runtime import (
        run_default_behavior_agent_pipeline,
    )

    video_path = Path(args.video).expanduser().resolve()
    result = run_default_behavior_agent_pipeline(
        video_path=video_path,
        results_dir=(str(args.results_dir) if args.results_dir else None),
        artifacts_ndjson=(
            str(args.artifacts_ndjson) if args.artifacts_ndjson else None
        ),
        run_id=(str(args.run_id) if args.run_id else None),
        episode_id=(str(args.episode_id) if args.episode_id else None),
        context_prompt=str(args.context_prompt or ""),
        assay=str(args.assay or ""),
        default_assay=str(args.default_assay),
        model_policy=str(args.model_policy),
        bout_frame_gap=int(args.bout_frame_gap),
        use_memory=not bool(args.no_memory),
        use_analysis=not bool(args.no_analysis),
    )
    summary = {
        "run_id": result.run_id,
        "manifest_path": str(result.manifest_path),
        "episode_id": result.episode.episode_id,
        "video_path": result.episode.video_path,
        "task_plan_assay": result.task_plan_assay,
        "artifact_count": result.artifact_count,
        "segment_count": result.segment_count,
        "validation_errors": list(result.validation_errors),
        "bout_counts": [row.to_dict() for row in result.bout_counts],
    }
    print(json.dumps(summary, indent=2))
    if bool(args.fail_on_validation_error) and result.validation_errors:
        return 1
    return 0


def _cmd_agent_onboard(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import onboard_agent_workspace as runner

    overwrite = bool(
        getattr(args, "overwrite", False) or getattr(args, "update", False)
    )
    summary = runner(
        workspace=getattr(args, "workspace", None),
        overwrite=overwrite,
        dry_run=bool(getattr(args, "dry_run", False)),
        backup=not bool(getattr(args, "no_backup", False)),
        backup_dir=getattr(args, "backup_dir", None),
        prune_bootstrap=bool(getattr(args, "prune_bootstrap", False)),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_agent_status(
    _: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import get_agent_status as runner

    summary = runner()
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_agent_tool_pool(args: argparse.Namespace) -> int:
    from annolid.services.agent_tooling import describe_agent_tool_pool

    summary = describe_agent_tool_pool(
        workspace=getattr(args, "workspace", None),
        provider=getattr(args, "provider", None),
        model=getattr(args, "model", None),
        config_path=getattr(args, "config", None),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_agent_skill_pool(args: argparse.Namespace) -> int:
    from annolid.services.agent_tooling import describe_agent_skill_pool

    summary = describe_agent_skill_pool(
        workspace=getattr(args, "workspace", None),
        task_hint=getattr(args, "task_hint", None),
        top_k=max(1, int(getattr(args, "top_k", 5) or 5)),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_agent_capabilities(args: argparse.Namespace) -> int:
    from annolid.services.agent_tooling import describe_agent_capabilities

    summary = describe_agent_capabilities(
        workspace=getattr(args, "workspace", None),
        provider=getattr(args, "provider", None),
        model=getattr(args, "model", None),
        task_hint=getattr(args, "task_hint", None),
        top_k=max(1, int(getattr(args, "top_k", 5) or 5)),
        config_path=getattr(args, "config", None),
    )
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_agent_turn_snapshots(args: argparse.Namespace) -> int:
    from annolid.core.agent.session_manager import AgentSessionManager
    from annolid.core.agent.utils import get_agent_workspace_path

    workspace = get_agent_workspace_path(getattr(args, "workspace", None))
    manager = AgentSessionManager(workspace=workspace)
    session_id = str(getattr(args, "session_id", "") or "default")
    rows = manager.read_snapshots(
        session_id,
        limit=max(1, int(getattr(args, "limit", 20) or 20)),
    )
    payload = {
        "workspace": str(workspace),
        "session_id": session_id,
        "count": len(rows),
        "snapshots": rows,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _mode_octal(path: Path) -> Optional[str]:
    try:
        return oct(path.stat().st_mode & 0o777)
    except OSError:
        return None


def _is_private_dir_mode(path: Path) -> bool:
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        return False
    return (mode & 0o077) == 0


def _is_private_file_mode(path: Path) -> bool:
    try:
        mode = path.stat().st_mode & 0o777
    except OSError:
        return False
    # Owner read/write only.
    return mode == 0o600


def _find_persisted_secret_keys(data: object, prefix: str = "") -> list[str]:
    secret_names = {
        "api_key",
        "apikey",
        "access_token",
        "client_secret",
        "refresh_token",
        "token",
        "secret",
        "password",
    }
    if isinstance(data, dict):
        hits: list[str] = []
        for key, value in data.items():
            key_text = str(key or "").strip().lower()
            path = f"{prefix}.{key}" if prefix else str(key)
            if key_text in secret_names:
                hits.append(path)
            hits.extend(_find_persisted_secret_keys(value, path))
        return hits
    if isinstance(data, list):
        hits: list[str] = []
        for idx, item in enumerate(data):
            item_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            hits.extend(_find_persisted_secret_keys(item, item_prefix))
        return hits
    return []


def _find_agent_config_plaintext_secret_paths(
    data: object, prefix: str = ""
) -> list[str]:
    secret_names = {
        "access_token",
        "accesstoken",
        "api_key",
        "apikey",
        "client_secret",
        "clientsecret",
        "bridge_token",
        "bridgetoken",
        "password",
        "refresh_token",
        "refreshtoken",
        "secret",
        "token",
        "verify_token",
        "verifytoken",
    }
    if isinstance(data, dict):
        hits: list[str] = []
        for key, value in data.items():
            key_text = str(key or "").strip().lower()
            path = f"{prefix}.{key}" if prefix else str(key)
            if path == "secrets" or path.startswith("secrets."):
                continue
            if key_text in secret_names and str(value or "").strip():
                hits.append(path)
            hits.extend(_find_agent_config_plaintext_secret_paths(value, path))
        return hits
    if isinstance(data, list):
        hits: list[str] = []
        for idx, item in enumerate(data):
            item_prefix = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            hits.extend(_find_agent_config_plaintext_secret_paths(item, item_prefix))
        return hits
    return []


def _cmd_agent_security_check(
    _: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_admin import run_agent_security_check as runner

    payload = runner()
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("status") == "ok" else 1


def _cmd_agent_security_audit(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_admin import run_agent_security_audit as runner

    payload = runner(
        config_path=getattr(args, "config", None),
        fix=bool(getattr(args, "fix", False)),
    )
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("status") == "ok" else 1


def _cmd_agent_secrets_audit(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_admin import audit_agent_secrets as runner

    payload = runner(config_path=getattr(args, "config", None))
    print(json.dumps(payload, indent=2))
    return 0 if payload.get("status") == "ok" else 1


def _cmd_agent_secrets_set(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_admin import set_agent_secret as runner

    payload = runner(
        path=str(args.path or ""),
        env=getattr(args, "env", None),
        local=getattr(args, "local", None),
        value=getattr(args, "value", None),
        config_path=getattr(args, "config", None),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_secrets_remove(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_admin import remove_agent_secret as runner

    payload = runner(
        path=str(args.path or ""),
        config_path=getattr(args, "config", None),
        delete_local_value=bool(args.delete_local_value),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_secrets_migrate(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_admin import migrate_agent_secrets as runner

    payload, exit_code = runner(
        config_path=getattr(args, "config", None),
        apply=bool(args.apply),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_config_migrate(args: argparse.Namespace) -> int:
    from annolid.services.agent_admin import migrate_agent_config_integrations

    payload, exit_code = migrate_agent_config_integrations(
        config_path=getattr(args, "config", None),
        apply=bool(getattr(args, "apply", False)),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_box_auth_url(args: argparse.Namespace) -> int:
    import webbrowser

    from annolid.services.agent_box import get_box_oauth_authorize_url

    payload = get_box_oauth_authorize_url(
        config_path=getattr(args, "config", None),
        client_id=getattr(args, "client_id", None),
        redirect_uri=getattr(args, "redirect_uri", None),
        state=getattr(args, "state", None),
        authorize_base_url=getattr(args, "authorize_base_url", None),
    )
    if bool(getattr(args, "open_browser", False)):
        authorize_url = str(payload.get("authorize_url") or "").strip()
        opened = False
        if authorize_url:
            try:
                opened = bool(webbrowser.open_new_tab(authorize_url))
            except Exception:
                opened = False
        payload["opened_in_browser"] = opened
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_box_auth_exchange(args: argparse.Namespace) -> int:
    from annolid.services.agent_box import exchange_box_oauth_code

    payload, exit_code = exchange_box_oauth_code(
        code=str(getattr(args, "code", "") or ""),
        redirect_uri=getattr(args, "redirect_uri", None),
        config_path=getattr(args, "config", None),
        client_id=getattr(args, "client_id", None),
        client_secret=getattr(args, "client_secret", None),
        token_url=getattr(args, "token_url", None),
        authorize_base_url=getattr(args, "authorize_base_url", None),
        persist=bool(getattr(args, "persist", False)),
        enable_box=bool(getattr(args, "enable_box", True)),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_box_token_refresh(args: argparse.Namespace) -> int:
    from annolid.services.agent_box import refresh_box_oauth_token

    payload, exit_code = refresh_box_oauth_token(
        config_path=getattr(args, "config", None),
        client_id=getattr(args, "client_id", None),
        client_secret=getattr(args, "client_secret", None),
        refresh_token=getattr(args, "refresh_token", None),
        token_url=getattr(args, "token_url", None),
        persist=bool(getattr(args, "persist", False)),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_update(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_update import run_legacy_agent_update as runner

    payload, exit_code = runner(
        channel=str(args.channel or "stable"),
        timeout_s=float(args.timeout_s),
        apply=bool(args.apply),
        execute=bool(args.execute),
        skip_doctor=bool(args.skip_doctor),
        require_signature=bool(args.require_signature),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_eval(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_eval import run_agent_eval as runner

    payload, exit_code = runner(
        traces=args.traces,
        candidate_responses=args.candidate_responses,
        baseline_responses=args.baseline_responses,
        out=args.out,
        max_regressions=int(args.max_regressions),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_eval_build_regression(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_eval import build_agent_regression_eval as runner

    payload = runner(
        workspace=getattr(args, "workspace", None),
        out=args.out,
        min_abs_rating=int(args.min_abs_rating),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_eval_gate(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_eval import evaluate_agent_eval_gate as runner

    payload, exit_code = runner(
        report=args.report,
        changed_files=args.changed_files,
        max_regressions=int(args.max_regressions),
        min_pass_rate=float(args.min_pass_rate),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_skills_refresh(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_workspace import refresh_agent_skills as runner

    payload = runner(workspace=getattr(args, "workspace", None))
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_skills_inspect(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_workspace import inspect_agent_skills as runner

    payload = runner(workspace=getattr(args, "workspace", None))
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_skills_shadow(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_workspace import shadow_agent_skills as runner

    payload = runner(
        workspace=getattr(args, "workspace", None),
        candidate_pack=args.candidate_pack,
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_skills_import(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import import_agent_skills_pack

    payload = import_agent_skills_pack(
        workspace=getattr(args, "workspace", None),
        source_dir=str(getattr(args, "source_dir")),
        overwrite=bool(getattr(args, "overwrite", False)),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_feedback_add(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_workspace import add_agent_feedback as runner

    payload = runner(
        workspace=getattr(args, "workspace", None),
        session_id=str(getattr(args, "session_id", "") or "default"),
        rating=int(args.rating),
        comment=str(getattr(args, "comment", "") or ""),
        trace_id=str(getattr(args, "trace_id", "") or ""),
        expected_substring=str(getattr(args, "expected_substring", "") or ""),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_memory_flush(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_workspace import flush_agent_memory as runner

    payload = runner(
        workspace=getattr(args, "workspace", None),
        session_id=getattr(args, "session_id", None),
        note=getattr(args, "note", None),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_memory_inspect(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_workspace import inspect_agent_memory as runner

    payload = runner(workspace=getattr(args, "workspace", None))
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_meta_learning_status(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import inspect_agent_meta_learning

    payload = inspect_agent_meta_learning(
        workspace=getattr(args, "workspace", None),
        limit=int(getattr(args, "limit", 20)),
        brief=bool(getattr(args, "brief", False)),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_meta_learning_history(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import inspect_agent_meta_learning_history

    payload = inspect_agent_meta_learning_history(
        workspace=getattr(args, "workspace", None),
        limit=int(getattr(args, "limit", 20)),
        full=bool(getattr(args, "full", False)),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_meta_learning_maintenance_run(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import run_agent_meta_learning_maintenance

    payload = run_agent_meta_learning_maintenance(
        workspace=getattr(args, "workspace", None),
        force=bool(getattr(args, "force", False)),
        max_jobs=getattr(args, "max_jobs", None),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_meta_learning_maintenance_status(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import (
        inspect_agent_meta_learning_maintenance_status,
    )

    payload = inspect_agent_meta_learning_maintenance_status(
        workspace=getattr(args, "workspace", None),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_meta_learning_maintenance_next_window(args: argparse.Namespace) -> int:
    from annolid.services.agent_workspace import inspect_agent_meta_learning_next_window

    payload = inspect_agent_meta_learning_next_window(
        workspace=getattr(args, "workspace", None),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_acp_bridge(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_bridge import run_agent_acp_bridge as runner

    return runner(workspace=getattr(args, "workspace", None))


def _cmd_update_check(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_update import check_for_agent_update as runner

    payload = runner(
        project=str(args.project or "annolid"),
        channel=str(args.channel or "stable"),
        timeout_s=float(args.timeout_s),
        require_signature=bool(args.require_signature),
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_update_run(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_update import run_agent_update as runner

    payload, exit_code = runner(
        project=str(args.project or "annolid"),
        channel=str(args.channel or "stable"),
        timeout_s=float(args.timeout_s),
        require_signature=bool(args.require_signature),
        execute=bool(args.execute),
        skip_post_check=bool(args.skip_post_check),
        canary_metrics=args.canary_metrics,
        canary_min_samples=int(args.canary_min_samples),
        canary_max_failure_rate=float(args.canary_max_failure_rate),
        canary_max_regressions=int(args.canary_max_regressions),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_update_rollback(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_update import rollback_agent_update as runner

    payload, exit_code = runner(
        install_mode=str(args.install_mode or "package"),
        project=str(args.project or "annolid"),
        previous_version=str(args.previous_version or ""),
        execute=bool(args.execute),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_cron_list(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import list_agent_cron_jobs as runner

    rows = runner(include_all=bool(args.all))
    print(json.dumps(rows, indent=2))
    return 0


def _cmd_agent_cron_add(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import add_agent_cron_job as runner

    payload = runner(
        name=str(args.name),
        message=str(args.message),
        deliver=bool(args.deliver),
        channel=(str(args.channel) if args.channel else None),
        to=(str(args.to) if args.to else None),
        every=args.every,
        cron_expr=args.cron_expr,
        at=args.at,
        tz=args.tz,
    )
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_agent_cron_remove(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import remove_agent_cron_job as runner

    payload, exit_code = runner(job_id=str(args.job_id))
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_cron_enable(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import set_agent_cron_job_enabled as runner

    payload, exit_code = runner(
        job_id=str(args.job_id),
        enabled=not bool(args.disable),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _cmd_agent_cron_run(
    args: argparse.Namespace,
    *,
    runner: Optional[Callable[..., Any]] = None,
) -> int:
    if runner is None:
        from annolid.services.agent_cron import run_agent_cron_job as runner

    payload, exit_code = runner(
        job_id=str(args.job_id),
        force=bool(args.force),
    )
    print(json.dumps(payload, indent=2))
    return exit_code


def _dispatch_agent_operator_command(
    argv: list[str],
    *,
    cli_module: Any = None,
) -> Optional[int]:
    """Dispatch nested ``annolid-run agent <group> <action> ...`` operator commands."""
    if not argv:
        return None
    group = str(argv[0] or "").strip()
    rest = argv[1:]

    def _resolve(name: str, fallback: Callable[..., Any]) -> Callable[..., Any]:
        return _resolve_cli_callable(cli_module, name, fallback)

    def _run_action_group(
        *,
        prog: str,
        description: str,
        build_actions: Callable[[Any, dict[str, argparse.ArgumentParser]], None],
        group_argv: list[str],
    ) -> int:
        parser = argparse.ArgumentParser(prog=prog, description=description)
        sub = parser.add_subparsers(dest="action")
        action_parsers: dict[str, argparse.ArgumentParser] = {}
        build_actions(sub, action_parsers)
        if not group_argv or group_argv[0] in {"-h", "--help"}:
            parser.print_help()
            return 0
        action_name = group_argv[0]
        leaf_parser = action_parsers.get(action_name)
        if leaf_parser is not None and group_argv[1:] in (["-h"], ["--help"]):
            leaf_parser.print_help()
            return 0
        args = parser.parse_args(group_argv)
        handler = getattr(args, "_handler", None)
        if not callable(handler):
            parser.print_help()
            return 2
        return int(handler(args))

    if group == "skills":

        def _build_skills(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            refresh_p = sub.add_parser(
                "refresh", help="Refresh workspace agent skills index."
            )
            refresh_p.add_argument("--workspace", default=None)
            refresh_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_skills_refresh", _cmd_agent_skills_refresh
                )
            )
            parsers["refresh"] = refresh_p

            inspect_p = sub.add_parser(
                "inspect", help="Inspect workspace agent skills and manifests."
            )
            inspect_p.add_argument("--workspace", default=None)
            inspect_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_skills_inspect", _cmd_agent_skills_inspect
                )
            )
            parsers["inspect"] = inspect_p

            shadow_p = sub.add_parser(
                "shadow", help="Compare a candidate skill pack against active skills."
            )
            shadow_p.add_argument("--workspace", default=None)
            shadow_p.add_argument("--candidate-pack", required=True)
            shadow_p.set_defaults(
                _handler=_resolve("_cmd_agent_skills_shadow", _cmd_agent_skills_shadow)
            )
            parsers["shadow"] = shadow_p

            import_p = sub.add_parser(
                "import", help="Import external skill directories into the workspace."
            )
            import_p.add_argument("--workspace", default=None)
            import_p.add_argument("--source-dir", required=True)
            import_p.add_argument("--overwrite", action="store_true")
            import_p.set_defaults(
                _handler=_resolve("_cmd_agent_skills_import", _cmd_agent_skills_import)
            )
            parsers["import"] = import_p

        return _run_action_group(
            prog="annolid-run agent skills",
            description="Inspect, refresh, shadow-test, or import agent skills.",
            build_actions=_build_skills,
            group_argv=rest,
        )

    if group == "memory":

        def _build_memory(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            flush_p = sub.add_parser("flush", help="Flush a checkpoint into memory.")
            flush_p.add_argument("--workspace", default=None)
            flush_p.add_argument("--session-id", default=None)
            flush_p.add_argument("--note", default=None)
            flush_p.set_defaults(
                _handler=_resolve("_cmd_agent_memory_flush", _cmd_agent_memory_flush)
            )
            parsers["flush"] = flush_p

            inspect_p = sub.add_parser("inspect", help="Inspect agent memory files.")
            inspect_p.add_argument("--workspace", default=None)
            inspect_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_memory_inspect", _cmd_agent_memory_inspect
                )
            )
            parsers["inspect"] = inspect_p

        return _run_action_group(
            prog="annolid-run agent memory",
            description="Flush or inspect Annolid agent memory.",
            build_actions=_build_memory,
            group_argv=rest,
        )

    if group == "meta-learning":
        if rest and rest[0] == "maintenance":

            def _build_maintenance(
                sub: Any, parsers: dict[str, argparse.ArgumentParser]
            ) -> None:
                m_status = sub.add_parser(
                    "status", help="Show meta-learning maintenance status."
                )
                m_status.add_argument("--workspace", default=None)
                m_status.set_defaults(
                    _handler=_resolve(
                        "_cmd_agent_meta_learning_maintenance_status",
                        _cmd_agent_meta_learning_maintenance_status,
                    )
                )
                parsers["status"] = m_status

                m_next = sub.add_parser(
                    "next-window", help="Show the next maintenance window ETA."
                )
                m_next.add_argument("--workspace", default=None)
                m_next.set_defaults(
                    _handler=_resolve(
                        "_cmd_agent_meta_learning_maintenance_next_window",
                        _cmd_agent_meta_learning_maintenance_next_window,
                    )
                )
                parsers["next-window"] = m_next

                m_run = sub.add_parser(
                    "run", help="Run pending meta-learning maintenance jobs."
                )
                m_run.add_argument("--workspace", default=None)
                m_run.add_argument("--force", action="store_true")
                m_run.add_argument("--max-jobs", type=int, default=None)
                m_run.set_defaults(
                    _handler=_resolve(
                        "_cmd_agent_meta_learning_maintenance_run",
                        _cmd_agent_meta_learning_maintenance_run,
                    )
                )
                parsers["run"] = m_run

            return _run_action_group(
                prog="annolid-run agent meta-learning maintenance",
                description="Inspect or run agent meta-learning maintenance jobs.",
                build_actions=_build_maintenance,
                group_argv=rest[1:],
            )

        def _build_meta_learning(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            status_p = sub.add_parser("status", help="Show meta-learning status.")
            status_p.add_argument("--workspace", default=None)
            status_p.add_argument("--limit", type=int, default=20)
            status_p.add_argument(
                "--brief",
                action="store_true",
                help="Show concise summary output without event and file details.",
            )
            status_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_meta_learning_status", _cmd_agent_meta_learning_status
                )
            )
            parsers["status"] = status_p

            history_p = sub.add_parser(
                "history", help="Show meta-learning evolution history."
            )
            history_p.add_argument("--workspace", default=None)
            history_p.add_argument("--limit", type=int, default=20)
            history_p.add_argument("--full", action="store_true")
            history_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_meta_learning_history", _cmd_agent_meta_learning_history
                )
            )
            parsers["history"] = history_p

            sub.add_parser(
                "maintenance",
                help="Manage meta-learning maintenance (status, next-window, run).",
            )

        return _run_action_group(
            prog="annolid-run agent meta-learning",
            description="Inspect agent meta-learning status, history, and maintenance.",
            build_actions=_build_meta_learning,
            group_argv=rest,
        )

    if group == "acp":

        def _build_acp(sub: Any, parsers: dict[str, argparse.ArgumentParser]) -> None:
            bridge_p = sub.add_parser("bridge", help="Run the agent ACP bridge.")
            bridge_p.add_argument("--workspace", default=None)
            bridge_p.set_defaults(
                _handler=_resolve("_cmd_agent_acp_bridge", _cmd_agent_acp_bridge)
            )
            parsers["bridge"] = bridge_p

        return _run_action_group(
            prog="annolid-run agent acp",
            description="Agent Client Protocol (ACP) operator commands.",
            build_actions=_build_acp,
            group_argv=rest,
        )

    if group == "eval":

        def _build_eval(sub: Any, parsers: dict[str, argparse.ArgumentParser]) -> None:
            run_p = sub.add_parser("run", help="Run trace-based agent evaluation.")
            run_p.add_argument("--traces", required=True)
            run_p.add_argument("--candidate-responses", required=True)
            run_p.add_argument("--baseline-responses", default=None)
            run_p.add_argument("--out", required=True)
            run_p.add_argument("--max-regressions", type=int, default=0)
            run_p.set_defaults(_handler=_resolve("_cmd_agent_eval", _cmd_agent_eval))
            parsers["run"] = run_p

            build_p = sub.add_parser(
                "build-regression",
                help="Build a regression dataset from recorded feedback and traces.",
            )
            build_p.add_argument("--workspace", default=None)
            build_p.add_argument("--out", required=True)
            build_p.add_argument("--min-abs-rating", type=int, default=1)
            build_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_eval_build_regression",
                    _cmd_agent_eval_build_regression,
                )
            )
            parsers["build-regression"] = build_p

            gate_p = sub.add_parser(
                "gate", help="Check an evaluation report against regression gates."
            )
            gate_p.add_argument("--report", default=None)
            gate_p.add_argument("--changed-files", default=None)
            gate_p.add_argument("--max-regressions", type=int, default=0)
            gate_p.add_argument("--min-pass-rate", type=float, default=0.0)
            gate_p.set_defaults(
                _handler=_resolve("_cmd_agent_eval_gate", _cmd_agent_eval_gate)
            )
            parsers["gate"] = gate_p

        return _run_action_group(
            prog="annolid-run agent eval",
            description="Run agent evaluations, build regression datasets, or check gates.",
            build_actions=_build_eval,
            group_argv=rest,
        )

    if group == "feedback":

        def _build_feedback(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            add_p = sub.add_parser("add", help="Record operator feedback for a trace.")
            add_p.add_argument("--workspace", default=None)
            add_p.add_argument("--session-id", default="default")
            add_p.add_argument("--trace-id", default=None)
            add_p.add_argument("--rating", type=int, choices=(-1, 0, 1), required=True)
            add_p.add_argument("--comment", default="")
            add_p.add_argument("--expected-substring", default="")
            add_p.set_defaults(
                _handler=_resolve("_cmd_agent_feedback_add", _cmd_agent_feedback_add)
            )
            parsers["add"] = add_p

        return _run_action_group(
            prog="annolid-run agent feedback",
            description="Record agent feedback entries.",
            build_actions=_build_feedback,
            group_argv=rest,
        )

    if group == "secrets":

        def _build_secrets(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            audit_p = sub.add_parser(
                "audit", help="Audit agent config for plaintext secrets."
            )
            audit_p.add_argument("--config", default=None)
            audit_p.set_defaults(
                _handler=_resolve("_cmd_agent_secrets_audit", _cmd_agent_secrets_audit)
            )
            parsers["audit"] = audit_p

            set_p = sub.add_parser("set", help="Set a secret reference or local value.")
            set_p.add_argument("--config", default=None)
            set_p.add_argument("--path", required=True)
            set_p.add_argument("--env", default=None)
            set_p.add_argument("--local", default=None)
            set_p.add_argument("--value", default="")
            set_p.set_defaults(
                _handler=_resolve("_cmd_agent_secrets_set", _cmd_agent_secrets_set)
            )
            parsers["set"] = set_p

            remove_p = sub.add_parser("remove", help="Remove a secret reference.")
            remove_p.add_argument("--config", default=None)
            remove_p.add_argument("--path", required=True)
            remove_p.add_argument("--delete-local-value", action="store_true")
            remove_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_secrets_remove", _cmd_agent_secrets_remove
                )
            )
            parsers["remove"] = remove_p

            migrate_p = sub.add_parser(
                "migrate", help="Migrate plaintext secrets into local secret refs."
            )
            migrate_p.add_argument("--config", default=None)
            migrate_p.add_argument("--apply", action="store_true")
            migrate_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_secrets_migrate", _cmd_agent_secrets_migrate
                )
            )
            parsers["migrate"] = migrate_p

        return _run_action_group(
            prog="annolid-run agent secrets",
            description="Audit, set, remove, or migrate Annolid agent secrets.",
            build_actions=_build_secrets,
            group_argv=rest,
        )

    if group == "config":

        def _build_config(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            migrate_p = sub.add_parser(
                "migrate", help="Migrate legacy Annolid agent configuration."
            )
            migrate_p.add_argument("--config", default=None)
            migrate_p.add_argument("--apply", action="store_true")
            migrate_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_config_migrate", _cmd_agent_config_migrate
                )
            )
            parsers["migrate"] = migrate_p

        return _run_action_group(
            prog="annolid-run agent config",
            description="Manage and migrate Annolid agent configuration.",
            build_actions=_build_config,
            group_argv=rest,
        )

    if group == "security":

        def _build_security(
            sub: Any, parsers: dict[str, argparse.ArgumentParser]
        ) -> None:
            audit_p = sub.add_parser(
                "audit", help="Run a security audit on Annolid agent configuration."
            )
            audit_p.add_argument("--config", default=None)
            audit_p.add_argument("--fix", action="store_true")
            audit_p.set_defaults(
                _handler=_resolve(
                    "_cmd_agent_security_audit", _cmd_agent_security_audit
                )
            )
            parsers["audit"] = audit_p

        return _run_action_group(
            prog="annolid-run agent security",
            description="Audit Annolid agent security settings and permissions.",
            build_actions=_build_security,
            group_argv=rest,
        )

    return None


def _dispatch_operator_commands(
    argv: list[str],
    *,
    cli_module: Any = None,
) -> Optional[int]:
    if not argv:
        return None

    runtime_rc = dispatch_runtime_operator_command(argv, cli_module=cli_module)
    if runtime_rc is not None:
        return int(runtime_rc)

    # annolid-run agent <skills|memory|meta-learning|acp|eval|feedback|secrets|config|security> ...
    if len(argv) >= 2 and argv[0] == "agent":
        agent_dispatch = _resolve_cli_callable(
            cli_module,
            "_dispatch_agent_operator_command",
            _dispatch_agent_operator_command,
        )
        agent_rc = agent_dispatch(argv[1:])
        if agent_rc is not None:
            return int(agent_rc)

    # annolid-run update check|run|rollback
    if argv[0] == "update":
        action = argv[1] if len(argv) >= 2 else "--help"
        if action in {"-h", "--help"}:
            p = argparse.ArgumentParser(
                prog="annolid-run update",
                description="Check, run, or roll back Annolid updates.",
            )
            p.add_argument(
                "action",
                choices=("check", "run", "rollback"),
                help="Update action to perform.",
            )
            p.print_help()
            return 0
        if action == "check":
            p = argparse.ArgumentParser(prog="annolid-run update check")
            p.add_argument("--project", default="annolid")
            p.add_argument(
                "--channel", choices=("stable", "beta", "dev"), default="stable"
            )
            p.add_argument("--timeout-s", type=float, default=4.0)
            p.add_argument("--require-signature", action="store_true")
            args = p.parse_args(argv[2:])
            handler = _resolve_cli_callable(
                cli_module, "_cmd_update_check", _cmd_update_check
            )
            return int(handler(args))
        if action == "run":
            p = argparse.ArgumentParser(prog="annolid-run update run")
            p.add_argument("--project", default="annolid")
            p.add_argument(
                "--channel", choices=("stable", "beta", "dev"), default="stable"
            )
            p.add_argument("--timeout-s", type=float, default=4.0)
            p.add_argument("--require-signature", action="store_true")
            p.add_argument("--execute", action="store_true")
            p.add_argument("--skip-post-check", action="store_true")
            p.add_argument("--canary-metrics", default=None)
            p.add_argument("--canary-min-samples", type=int, default=20)
            p.add_argument("--canary-max-failure-rate", type=float, default=0.05)
            p.add_argument("--canary-max-regressions", type=int, default=0)
            args = p.parse_args(argv[2:])
            handler = _resolve_cli_callable(
                cli_module, "_cmd_update_run", _cmd_update_run
            )
            return int(handler(args))
        if action == "rollback":
            p = argparse.ArgumentParser(prog="annolid-run update rollback")
            p.add_argument("--project", default="annolid")
            p.add_argument(
                "--install-mode", choices=("package", "source"), default="package"
            )
            p.add_argument("--previous-version", required=True)
            p.add_argument("--execute", action="store_true")
            args = p.parse_args(argv[2:])
            handler = _resolve_cli_callable(
                cli_module, "_cmd_update_rollback", _cmd_update_rollback
            )
            return int(handler(args))
        raise SystemExit(f"Unknown update action: {action}")

    return None
