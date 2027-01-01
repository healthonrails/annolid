"""Workspace, citations, skills, dialogs, automation, and slash-analytics router handlers."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict

RunCallable = Callable[..., Awaitable[Any]]
HandlerMap = Dict[str, Callable[..., Any] | None]
CommandHandler = Callable[
    [Dict[str, Any], HandlerMap, RunCallable], Awaitable[str | Dict[str, Any]]
]


async def _handle_clawhub_search_skills(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["clawhub_search_skills"],
        query=str(args.get("query") or ""),
        limit=int(args.get("limit") or 5),
    )
    if payload.get("ok"):
        output = str(payload.get("stdout") or "").strip()
        if output:
            return output
        results = payload.get("results")
        if isinstance(results, list) and results:
            query_text = str(payload.get("query") or "").strip()
            lines = [
                (
                    f"ClawHub skills for '{query_text}':"
                    if query_text
                    else "ClawHub skills:"
                )
            ]
            for item in results:
                if not isinstance(item, dict):
                    continue
                slug = str(item.get("slug") or "").strip()
                name_text = str(item.get("name") or "").strip()
                desc = str(item.get("description") or "").strip()
                label = slug or name_text or "unknown-skill"
                title = (
                    f"{label} - {name_text}"
                    if slug and name_text and slug != name_text
                    else label
                )
                lines.append(f"- {title}")
                if desc:
                    lines.append(f"  {desc}")
            if len(lines) > 1:
                return "\n".join(lines)
            return "ClawHub search completed but returned no parsable items."
        count = payload.get("count")
        if isinstance(count, int) and count == 0:
            query_text = str(payload.get("query") or "").strip()
            if query_text:
                return f"No ClawHub skills found for '{query_text}'."
            return "No ClawHub skills found."
        return "ClawHub search completed."
    return str(payload.get("error") or "Failed to search ClawHub skills.")


async def _handle_clawhub_install_skill(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["clawhub_install_skill"],
        slug=str(args.get("slug") or ""),
    )
    if payload.get("ok"):
        slug = str(payload.get("slug") or "").strip()
        if slug:
            return (
                f"Installed skill '{slug}' from ClawHub. "
                "Start a new Annolid Bot session to load it."
            )
        return "Installed ClawHub skill. Start a new session to load it."
    return str(payload.get("error") or "Failed to install ClawHub skill.")


async def _handle_set_chat_model(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["set_chat_model"],
        str(args.get("provider") or ""),
        str(args.get("model") or ""),
    )
    if payload.get("ok"):
        return (
            f"Updated chat model to {payload.get('provider')}/{payload.get('model')}."
        )
    return str(payload.get("error") or "Failed to update chat model.")


async def _handle_rename_file(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["rename_file"],
        source_path=str(args.get("source_path") or ""),
        new_name=str(args.get("new_name") or ""),
        new_path=str(args.get("new_path") or ""),
        use_active_file=bool(args.get("use_active_file", False)),
        overwrite=bool(args.get("overwrite", False)),
    )
    if payload.get("ok"):
        old_path = str(payload.get("old_path") or "").strip()
        new_path = str(payload.get("new_path") or "").strip()
        if old_path and new_path:
            return f"Renamed file: {old_path} -> {new_path}"
        if new_path:
            return f"Renamed file to: {new_path}"
        return "Renamed file."
    return str(payload.get("error") or "Failed to rename file.")


async def _handle_save_citation(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["save_citation"],
        key=str(args.get("key") or ""),
        bib_file=str(args.get("bib_file") or ""),
        source=str(args.get("source") or "auto"),
        validate_before_save=bool(args.get("validate_before_save", True)),
        strict_validation=bool(args.get("strict_validation", False)),
        verify_after_save=bool(args.get("verify_after_save", False)),
    )
    if payload.get("ok"):
        key = str(payload.get("key") or "").strip()
        bib_path = str(payload.get("bib_file") or "").strip()
        source_used = str(payload.get("source") or "auto").strip()
        action = "Created" if bool(payload.get("created")) else "Updated"
        validation = dict(payload.get("validation") or {})
        hint = ""
        if bool(validation.get("checked")):
            provider = str(validation.get("provider") or "").strip()
            verified = bool(validation.get("verified"))
            score = float(validation.get("score") or 0.0)
            state = "verified" if verified else "unverified"
            label = f"{provider} {state}" if provider else state
            hint = f" Validation: {label} ({score:.2f})."
        verification = dict(payload.get("verification") or {})
        if verification:
            report_path = str(payload.get("verification_report") or "").strip()
            verify_status = str(verification.get("status") or "skipped").strip()
            verify_score = float(verification.get("integrity_score") or 0.0)
            hint += f" Verification: {verify_status} integrity={verify_score:.2f}."
            if report_path:
                hint += f" Report: {report_path}."
        if key and bib_path:
            return (
                f"{action} citation '{key}' in {bib_path} "
                f"(source: {source_used}).{hint}"
            )
        if key:
            return f"{action} citation '{key}'.{hint}"
        return f"Saved citation.{hint}"
    return str(payload.get("error") or "Failed to save citation.")


async def _handle_list_citations(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["list_citations"],
        bib_file=str(args.get("bib_file") or ""),
        query=str(args.get("query") or ""),
    )
    if payload.get("ok"):
        items = list(payload.get("entries") or [])
        if not items:
            return "No citations found."
        count = int(payload.get("count") or len(items))
        lines = [f"Found {count} citation(s):"]
        shown = [entry for entry in items[:20] if isinstance(entry, dict)]
        for entry in shown:
            key = str(entry.get("key") or "").strip()
            title = str(entry.get("title") or "").strip()
            year = str(entry.get("year") or "").strip()
            label = key or "(no-key)"
            detail = f"{title} ({year})" if title and year else (title or year)
            lines.append(f"- {label}: {detail}".rstrip(": "))
        if count > len(shown):
            lines.append("... (showing top results)")
        return "\n".join(lines)
    return str(payload.get("error") or "Failed to list citations.")


async def _handle_verify_citations(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["verify_citations"],
        bib_file=str(args.get("bib_file") or ""),
        limit=int(args.get("limit") or 200),
    )
    if payload.get("ok"):
        total = int(payload.get("total") or 0)
        counts = dict(payload.get("counts") or {})
        integrity = float(payload.get("integrity_score") or 0.0)
        report = str(payload.get("report_path") or "").strip()
        verified = int(counts.get("verified") or 0)
        suspicious = int(counts.get("suspicious") or 0)
        hallucinated = int(counts.get("hallucinated") or 0)
        skipped = int(counts.get("skipped") or 0)
        summary = (
            f"Verified {total} citation(s): "
            f"verified={verified}, suspicious={suspicious}, "
            f"hallucinated={hallucinated}, skipped={skipped}. "
            f"Integrity={integrity:.2f}."
        )
        if report:
            return f"{summary} Report: {report}."
        return summary
    return str(payload.get("error") or "Failed to verify citations.")


async def _handle_add_citation_raw(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["add_citation_raw"],
        bibtex=str(args.get("bibtex") or ""),
        bib_file=str(args.get("bib_file") or ""),
    )
    if payload.get("ok"):
        key = str(payload.get("key") or "").strip()
        keys = [
            str(k).strip() for k in list(payload.get("keys") or []) if str(k).strip()
        ]
        bib_path = str(payload.get("bib_file") or "").strip()
        created_count = int(payload.get("created_count") or 0)
        updated_count = int(payload.get("updated_count") or 0)
        action = "Created" if bool(payload.get("created")) else "Updated"
        if keys and len(keys) > 1:
            if bib_path:
                return (
                    f"Saved {len(keys)} citations in {bib_path} from provided BibTeX "
                    f"({created_count} created, {updated_count} updated)."
                )
            return (
                f"Saved {len(keys)} citations from provided BibTeX "
                f"({created_count} created, {updated_count} updated)."
            )
        if key and bib_path:
            return f"{action} citation '{key}' in {bib_path} from provided BibTeX."
        if key:
            return f"{action} citation '{key}' from provided BibTeX."
        return "Saved citation from provided BibTeX."
    return str(payload.get("error") or "Failed to add citation from BibTeX.")


async def _handle_generate_annolid_tutorial(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["generate_annolid_tutorial"],
        topic=str(args.get("topic") or ""),
        level=str(args.get("level") or "intermediate"),
        save_to_file=bool(args.get("save_to_file", False)),
        include_code_refs=bool(args.get("include_code_refs", True)),
        open_in_web_viewer=bool(args.get("open_in_web_viewer", True)),
    )
    if payload.get("ok"):
        tutorial_text = str(payload.get("tutorial") or "").strip()
        output_path = str(payload.get("output_path") or "").strip()
        generated_with_model = bool(payload.get("generated_with_model", False))
        model_error = str(payload.get("model_error") or "").strip()
        if output_path:
            note = ""
            if bool(payload.get("opened_in_web_viewer")):
                note = " Opened in web viewer."
            else:
                open_error = str(payload.get("open_viewer_error") or "").strip()
                if open_error:
                    note = f" Could not open in web viewer: {open_error}"
            if not generated_with_model and model_error:
                note += f" Tutorial fallback used: {model_error}"
            return (
                f"Tutorial created and saved: {output_path}.{note}\n\n{tutorial_text}"
            )
        if not generated_with_model and model_error:
            return f"{tutorial_text}\n\n(Fallback used: {model_error})".strip()
        return tutorial_text or "Generated Annolid tutorial."
    return str(payload.get("error") or "Failed to generate Annolid tutorial.")


async def _handle_automation_schedule(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["automation_schedule"],
        action=str(args.get("action") or ""),
        task_id=str(args.get("task_id") or ""),
        name=str(args.get("name") or ""),
        task_type=str(args.get("task_type") or ""),
        every_seconds=float(args.get("every_seconds") or 0),
        camera_source=str(args.get("camera_source") or ""),
        email_to=str(args.get("email_to") or ""),
        notes=str(args.get("notes") or ""),
        run_immediately=bool(args.get("run_immediately", True)),
        max_runs=(
            int(args.get("max_runs"))
            if args.get("max_runs") not in (None, "")
            else None
        ),
    )
    if payload.get("ok"):
        result = str(payload.get("result") or "").strip()
        return result or "Automation command completed."
    return str(payload.get("error") or "Failed to execute automation command.")


async def _handle_cron(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["cron"],
        action=str(args.get("action") or ""),
        job_id=str(args.get("job_id") or ""),
    )
    if payload.get("ok"):
        result = str(payload.get("result") or "").strip()
        return result or "Cron command completed."
    return str(payload.get("error") or "Failed to execute cron command.")


async def _handle_dream_memory(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    dream_memory = handlers.get("dream_memory")
    if dream_memory is None:
        return "Dream memory commands are unavailable."
    payload = await run(
        dream_memory,
        action=str(args.get("action") or "run"),
        run_id=str(args.get("run_id") or ""),
    )
    if payload.get("ok"):
        result = str(payload.get("result") or "").strip()
        return result or "Dream command completed."
    return str(payload.get("error") or "Failed to execute Dream command.")


async def _handle_open_track_dialog(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    open_track_dialog = handlers.get("open_track_dialog")
    payload = await run(open_track_dialog) if open_track_dialog else {}
    if isinstance(payload, dict):
        if payload.get("ok") and payload.get("command"):
            return (
                "Prepared guided /track command. Review the prompt, then press Enter."
            )
        if payload.get("cancelled"):
            return "Track setup canceled."
        return str(payload.get("error") or "Failed to open guided track form.")
    if payload:
        return "Prepared guided /track command. Review the prompt, then press Enter."
    return "Track setup canceled."


async def _handle_open_behavior_dialog(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    open_behavior_dialog = handlers.get("open_behavior_dialog")
    payload = await run(open_behavior_dialog) if open_behavior_dialog else {}
    if isinstance(payload, dict):
        if payload.get("ok"):
            return "Started guided behavior labeling."
        if payload.get("cancelled"):
            return "Behavior setup canceled."
        return str(payload.get("error") or "Failed to open behavior labeling form.")
    if payload:
        return f"Behavior labeling form result: {payload}."
    return "Failed to open behavior labeling form."


async def _handle_open_sim2real_studio(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    open_sim2real_studio = handlers.get("open_sim2real_studio")
    if open_sim2real_studio is None:
        return "Sim-to-Real Studio is unavailable."
    payload = await run(
        open_sim2real_studio,
        project_dir=str(args.get("project_dir") or ""),
        example_videos=list(args.get("example_videos") or []),
    )
    if isinstance(payload, dict):
        if payload.get("ok"):
            proj = str(payload.get("project_dir") or "").strip()
            if proj:
                return f"Opened Sim-to-Real Studio for project: {proj}"
            return "Opened Sim-to-Real Studio."
        return str(payload.get("error") or "Failed to open Sim-to-Real Studio.")
    return "Opened Sim-to-Real Studio."


async def _handle_open_agent_capabilities(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    _ = args
    open_agent_capabilities = handlers.get("open_agent_capabilities")
    payload = await run(open_agent_capabilities) if open_agent_capabilities else {}
    if isinstance(payload, dict):
        if payload.get("ok") and payload.get("opened"):
            return "Opened agent capabilities."
        return str(payload.get("error") or "Failed to open agent capabilities.")
    return "Opened agent capabilities."


async def _handle_stats_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    stats_slash = handlers.get("stats_slash")
    if stats_slash is None:
        return "Direct `/stats` command is unavailable in this runtime."
    payload = await run(
        stats_slash,
        path=str(args.get("path") or ""),
        fps=args.get("fps"),
        px_per_cm=args.get("px_per_cm"),
        calibration=str(args.get("calibration") or ""),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Stats computed.")
    return str(payload.get("error") or "Failed to compute stats.")


async def _handle_qc_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    qc_slash = handlers.get("qc_slash")
    if qc_slash is None:
        return "Direct `/qc` command is unavailable in this runtime."
    payload = await run(
        qc_slash,
        path=str(args.get("path") or ""),
        fps=args.get("fps"),
        schema_path=str(args.get("schema_path") or ""),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Quality check completed.")
    return str(payload.get("error") or "Failed to run quality check.")


async def _handle_report_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    report_slash = handlers.get("report_slash")
    if report_slash is None:
        return "Direct `/report` command is unavailable in this runtime."
    payload = await run(
        report_slash,
        path=str(args.get("path") or ""),
        output_dir=str(args.get("output_dir") or ""),
        events_csv=str(args.get("events_csv") or ""),
        zone_file=str(args.get("zone_file") or ""),
        calibration=str(args.get("calibration") or ""),
        fps=args.get("fps"),
        px_per_cm=args.get("px_per_cm"),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Unified report generated.")
    return str(payload.get("error") or "Failed to generate unified report.")


async def _handle_doctor_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    doctor_slash = handlers.get("doctor_slash")
    if doctor_slash is None:
        return "Direct `/doctor` command is unavailable in this runtime."
    payload = await run(
        doctor_slash,
        path=str(args.get("path") or ""),
        fix=bool(args.get("fix", False)),
        compact=bool(args.get("compact", False)),
        dry_run=bool(args.get("dry_run", False)),
        training_ready=bool(args.get("training_ready", False)),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Project doctor completed.")
    return str(payload.get("error") or "Failed to run project doctor.")


async def _handle_compact_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    compact_slash = handlers.get("compact_slash")
    if compact_slash is None:
        return "Direct `/compact` command is unavailable in this runtime."
    payload = await run(
        compact_slash,
        path=str(args.get("path") or ""),
        dry_run=bool(args.get("dry_run", True)),
        salvage_corrupt=bool(args.get("salvage_corrupt", False)),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Annotation compaction completed.")
    return str(payload.get("error") or "Failed to compact annotation stores.")


async def _handle_diff_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    diff_slash = handlers.get("diff_slash")
    if diff_slash is None:
        return "Direct `/diff` command is unavailable in this runtime."
    payload = await run(
        diff_slash,
        run_a=str(args.get("run_a") or ""),
        run_b=str(args.get("run_b") or ""),
        iou_threshold=float(args.get("iou_threshold", 0.5)),
        top_k=int(args.get("top_k", 25)),
        labels=str(args.get("labels") or ""),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Annotation run diff completed.")
    return str(payload.get("error") or "Failed to diff annotation runs.")


async def _handle_materialize_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    materialize_slash = handlers.get("materialize_slash")
    if materialize_slash is None:
        return "Direct `/materialize` command is unavailable in this runtime."
    payload = await run(
        materialize_slash,
        source=str(args.get("source") or ""),
        direction=str(args.get("direction") or "to-json"),
        output=str(args.get("output") or ""),
        overwrite=bool(args.get("overwrite", False)),
        dry_run=bool(args.get("dry_run", True)),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Annotation sync completed.")
    return str(payload.get("error") or "Failed to sync annotation store.")


async def _handle_merge_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    merge_slash = handlers.get("merge_slash")
    if merge_slash is None:
        return "Direct `/merge` command is unavailable in this runtime."
    payload = await run(
        merge_slash,
        run_a=str(args.get("run_a") or ""),
        run_b=str(args.get("run_b") or ""),
        output=str(args.get("output") or ""),
        strategy=str(args.get("strategy") or "prefer-a"),
        output_format=str(args.get("output_format") or "auto"),
        labels=str(args.get("labels") or ""),
        dry_run=bool(args.get("dry_run", True)),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Annotation merge completed.")
    return str(payload.get("error") or "Failed to merge annotation runs.")


async def _handle_snapshot_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    snapshot_slash = handlers.get("snapshot_slash")
    if snapshot_slash is None:
        return "Direct `/snapshot` command is unavailable in this runtime."
    payload = await run(
        snapshot_slash,
        action=str(args.get("action") or "create"),
        source=str(args.get("source") or ""),
        output=str(args.get("output") or ""),
        recursive=bool(args.get("recursive", True)),
        overwrite=bool(args.get("overwrite", False)),
        dry_run=bool(args.get("dry_run", True)),
    )
    if payload.get("ok"):
        return str(payload.get("summary_text") or "Annotation snapshot completed.")
    return str(payload.get("error") or "Failed to run annotation snapshot command.")


async def _handle_split_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    split_slash = handlers.get("split_slash")
    if split_slash is None:
        return "Direct `/split` command is unavailable in this runtime."
    payload = await run(
        split_slash,
        source=str(args.get("source") or ""),
        output=str(args.get("output") or ""),
        val_ratio=float(args.get("val_ratio", 0.2)),
        test_ratio=float(args.get("test_ratio", 0.0)),
        seed=int(args.get("seed", 42)),
        link_mode=str(args.get("link_mode") or "copy"),
        group_regex=str(args.get("group_regex") or ""),
        dry_run=bool(args.get("dry_run", True)),
    )
    if payload.get("ok"):
        return str(
            payload.get("summary_text") or "Group-aware dataset split completed."
        )
    return str(payload.get("error") or "Failed to split dataset by source group.")


async def _handle_remember_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    fn = handlers.get("remember_slash")
    if fn is None:
        return "Direct `/remember` command is unavailable in this runtime."
    payload = await run(fn, note=str(args.get("note") or ""))
    if payload.get("ok"):
        return str(payload.get("result") or "Memory saved.")
    return str(payload.get("error") or "Failed to save memory.")


async def _handle_memory_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    fn = handlers.get("memory_slash")
    if fn is None:
        return "Direct `/memory` command is unavailable in this runtime."
    payload = await run(
        fn,
        action=str(args.get("action") or "show"),
        query=str(args.get("query") or ""),
        target=str(args.get("target") or ""),
    )
    if payload.get("ok"):
        return str(payload.get("result") or "")
    return str(payload.get("error") or "Failed to inspect memory.")


async def _handle_think_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    fn = handlers.get("think_slash")
    if fn is None:
        return "Direct `/think` command is unavailable in this runtime."
    payload = await run(fn, level=str(args.get("level") or ""))
    if payload.get("ok"):
        return str(payload.get("result") or "Updated reasoning effort.")
    return str(payload.get("error") or "Failed to update reasoning effort.")


async def _handle_swarm_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    fn = handlers.get("swarm_slash")
    if fn is None:
        return "Direct `/swarm` command is unavailable in this runtime."
    payload = await run(
        fn,
        action=str(args.get("action") or "status"),
        task=str(args.get("task") or ""),
        mode=str(args.get("mode") or "chief_of_staff"),
        max_turns=int(args.get("max_turns") or 8),
        agents=args.get("agents"),
        swarm_id=str(args.get("swarm_id") or ""),
    )
    if payload.get("ok"):
        return str(payload.get("result") or "Swarm command completed.")
    return str(payload.get("error") or "Failed to execute `/swarm` command.")


async def _handle_routine_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    fn = handlers.get("routine_slash")
    if fn is None:
        return "Direct `/routine` command is unavailable in this runtime."
    payload = await run(
        fn,
        action=str(args.get("action") or "list"),
        name=str(args.get("name") or ""),
        params=dict(args.get("params") or {}),
    )
    if payload.get("ok"):
        return str(payload.get("result") or "Routine command completed.")
    return str(payload.get("error") or "Failed to execute `/routine` command.")


async def _handle_approve_slash(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    fn = handlers.get("approve_slash")
    if fn is None:
        return "Direct `/approve` command is unavailable in this runtime."
    payload = await run(
        fn,
        action=str(args.get("action") or "status"),
        value=str(args.get("value") or ""),
    )
    if payload.get("ok"):
        return str(payload.get("result") or "Approval policy updated.")
    return str(payload.get("error") or "Failed to update approval policy.")


WORKSPACE_CITATIONS_HANDLERS: Dict[str, CommandHandler] = {
    "clawhub_search_skills": _handle_clawhub_search_skills,
    "clawhub_install_skill": _handle_clawhub_install_skill,
    "set_chat_model": _handle_set_chat_model,
    "rename_file": _handle_rename_file,
    "save_citation": _handle_save_citation,
    "list_citations": _handle_list_citations,
    "verify_citations": _handle_verify_citations,
    "add_citation_raw": _handle_add_citation_raw,
    "generate_annolid_tutorial": _handle_generate_annolid_tutorial,
    "automation_schedule": _handle_automation_schedule,
    "cron": _handle_cron,
    "dream_memory": _handle_dream_memory,
    "remember_slash": _handle_remember_slash,
    "memory_slash": _handle_memory_slash,
    "think_slash": _handle_think_slash,
    "swarm_slash": _handle_swarm_slash,
    "routine_slash": _handle_routine_slash,
    "approve_slash": _handle_approve_slash,
    "open_track_dialog": _handle_open_track_dialog,
    "open_behavior_dialog": _handle_open_behavior_dialog,
    "open_sim2real_studio": _handle_open_sim2real_studio,
    "open_agent_capabilities": _handle_open_agent_capabilities,
    "stats_slash": _handle_stats_slash,
    "qc_slash": _handle_qc_slash,
    "report_slash": _handle_report_slash,
    "doctor_slash": _handle_doctor_slash,
    "compact_slash": _handle_compact_slash,
    "diff_slash": _handle_diff_slash,
    "materialize_slash": _handle_materialize_slash,
    "merge_slash": _handle_merge_slash,
    "snapshot_slash": _handle_snapshot_slash,
    "split_slash": _handle_split_slash,
}
