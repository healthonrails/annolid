import asyncio
from pathlib import Path
from typing import Any, Callable, Dict

from annolid.core.agent.gui_backend.tool_handlers_realtime import (
    _redact_camera_source_for_bot_display,
)


def _safe_source_for_display(source: str) -> str:
    return _redact_camera_source_for_bot_display(source)


async def execute_direct_gui_command(
    command: Dict[str, Any],
    *,
    open_video: Callable[[str], Any],
    describe_image: Callable[..., Any],
    open_url: Callable[[str], Any],
    open_in_browser: Callable[[str], Any],
    open_threejs: Callable[[str], Any],
    open_threejs_example: Callable[[str], Any],
    open_pdf: Callable[[str], Any],
    pdf_summarize: Callable[..., Any],
    set_frame: Callable[[int], Any],
    track_next_frames: Callable[[int], Any],
    segment_track_video: Callable[..., Any],
    describe_video_behavior: Callable[..., Any] | None = None,
    label_behavior_segments: Callable[..., Any],
    process_video_behaviors: Callable[..., Any],
    score_aggression_bouts: Callable[..., Any],
    sam3_agent_video_track: Callable[..., Any],
    correct_tracking_ndjson: Callable[..., Any],
    behavior_catalog: Callable[..., Any],
    start_realtime_stream: Callable[..., Any],
    stop_realtime_stream: Callable[[], Any],
    get_realtime_status: Callable[[], Any],
    list_realtime_models: Callable[[], Any],
    list_realtime_logs: Callable[[], Any],
    git_status: Callable[..., Any],
    git_diff: Callable[..., Any],
    git_log: Callable[..., Any],
    github_pr_status: Callable[..., Any],
    github_pr_checks: Callable[..., Any],
    list_logs: Callable[[], Any],
    open_log_folder: Callable[[str], Any],
    remove_log_folder: Callable[[str], Any],
    list_log_files: Callable[..., Any],
    read_log_file: Callable[..., Any],
    search_logs: Callable[..., Any],
    check_stream_source: Callable[..., Any],
    list_pdfs: Callable[..., Any],
    clawhub_search_skills: Callable[..., Any],
    clawhub_install_skill: Callable[..., Any],
    set_chat_model: Callable[[str, str], Any],
    rename_file: Callable[..., Any],
    list_citations: Callable[..., Any],
    verify_citations: Callable[..., Any],
    add_citation_raw: Callable[..., Any],
    save_citation: Callable[..., Any],
    generate_annolid_tutorial: Callable[..., Any],
    automation_schedule: Callable[..., Any],
    cron: Callable[..., Any],
    open_track_dialog: Callable[[], Any] | None = None,
    open_behavior_dialog: Callable[[], Any] | None = None,
    open_sim2real_studio: Callable[..., Any] | None = None,
    open_agent_capabilities: Callable[[], Any] | None = None,
    list_dir: Callable[..., Any],
    read_file: Callable[..., Any],
    exec_command: Callable[..., Any],
    annolid_run: Callable[..., Any],
    exec_start: Callable[..., Any],
    exec_process: Callable[..., Any],
    self_update: Callable[..., Any] | None = None,
    dream_memory: Callable[..., Any] | None = None,
    stats_slash: Callable[..., Any] | None = None,
    qc_slash: Callable[..., Any] | None = None,
    report_slash: Callable[..., Any] | None = None,
) -> Dict[str, Any]:
    if not command:
        return {"message": "", "payload": {}}
    name = str(command.get("name") or "")
    args = dict(command.get("args") or {})
    payload: Dict[str, Any] = {}

    async def _run(func: Callable, *a, **kw):
        res = func(*a, **kw)
        if asyncio.iscoroutine(res):
            return await res
        return res

    if name == "open_video":
        payload = await _run(open_video, str(args.get("path") or ""))
        if payload.get("ok"):
            return f"Opened video in Annolid: {payload.get('path')}"
        return str(payload.get("error") or "Failed to open video.")

    if name == "describe_image":
        payload = await _run(
            describe_image,
            str(args.get("path") or ""),
            str(args.get("prompt") or ""),
        )
        if payload.get("ok"):
            description = str(payload.get("description") or "").strip()
            image_path = str(payload.get("image_path") or "").strip()
            if image_path:
                return f"Image description for {image_path}:\n{description}".strip()
            return description or "Image described."
        return str(payload.get("error") or "Failed to describe image.")

    if name == "open_url":
        payload = await _run(open_url, str(args.get("url") or ""))
        if payload.get("ok"):
            resolved = str(payload.get("url") or "").strip()
            if resolved:
                return f"Opened URL in Annolid: {resolved}"
            return "Opened URL in Annolid."
        return str(payload.get("error") or "Failed to open URL.")

    if name == "open_in_browser":
        payload = await _run(open_in_browser, str(args.get("url") or ""))
        if payload.get("ok"):
            resolved = str(payload.get("url") or "").strip()
            if resolved:
                return f"Opened URL in browser: {resolved}"
            return "Opened URL in browser."
        return str(payload.get("error") or "Failed to open URL in browser.")

    if name == "open_threejs":
        payload = await _run(open_threejs, str(args.get("path_or_url") or ""))
        if payload.get("ok"):
            target = str(payload.get("target") or "").strip()
            if target:
                return f"Opened Three.js view: {target}"
            return "Opened Three.js view."
        return str(payload.get("error") or "Failed to open Three.js view.")

    if name == "open_threejs_example":
        payload = await _run(open_threejs_example, str(args.get("example_id") or ""))
        if payload.get("ok"):
            example_id = str(payload.get("example_id") or "").strip()
            if example_id:
                return f"Opened Three.js example: {example_id}"
            return "Opened Three.js example."
        return str(payload.get("error") or "Failed to open Three.js example.")

    if name == "open_pdf":
        payload = await _run(open_pdf, str(args.get("path") or ""))
        if payload.get("ok"):
            resolved = str(payload.get("path") or "").strip()
            if resolved:
                return f"Opened PDF in Annolid: {resolved}"
            return "Opened a PDF in Annolid."
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            lines = [
                "Multiple PDFs are available. Reply with the file name or full path to open one:",
            ]
            lines.extend(f"- {item}" for item in choices)
            return "\n".join(lines)
        return str(payload.get("error") or "Failed to open PDF.")

    if name == "pdf_summarize":
        payload = await _run(
            pdf_summarize,
            path=str(args.get("path") or ""),
            max_pages=int(args.get("max_pages") or 80),
            max_extract_chars=int(args.get("max_extract_chars") or 350000),
        )
        if payload.get("ok"):
            summary = str(payload.get("summary") or payload.get("text") or "").strip()
            if summary:
                return summary
            return "Summarized the active PDF."
        return str(payload.get("error") or "Failed to summarize PDF.")

    if name == "set_frame":
        payload = await _run(set_frame, int(args.get("frame_index") or 0))
        if payload.get("ok"):
            return f"Moved to frame {payload.get('frame_index')}."
        return str(payload.get("error") or "Failed to set frame.")

    if name == "track_next_frames":
        payload = await _run(track_next_frames, int(args.get("to_frame") or 0))
        if payload.get("ok"):
            return f"Started tracking to frame {payload.get('to_frame')}."
        return str(payload.get("error") or "Failed to start tracking.")

    if name == "segment_track_video":
        payload = await _run(
            segment_track_video,
            path=str(args.get("path") or ""),
            text_prompt=str(args.get("text_prompt") or ""),
            mode=str(args.get("mode") or "track"),
            use_countgd=bool(args.get("use_countgd", False)),
            model_name=str(args.get("model_name") or ""),
            to_frame=(
                int(args.get("to_frame"))
                if args.get("to_frame") not in (None, "")
                else None
            ),
        )
        if payload.get("ok"):
            action = str(payload.get("mode") or "track")
            basename = str(payload.get("basename") or "")
            prompt = str(payload.get("text_prompt") or "")
            return (
                f"Started {action} workflow for '{prompt}' in {basename}. "
                "Opened video, segmented, and saved annotations."
            )
        return str(payload.get("error") or "Failed to start workflow.")

    if name == "sam3_agent_video_track":
        payload = await _run(
            sam3_agent_video_track,
            video_path=str(args.get("video_path") or args.get("path") or ""),
            agent_prompt=str(args.get("agent_prompt") or args.get("text_prompt") or ""),
        )
        if payload.get("ok"):
            basename = str(payload.get("video_path") or args.get("video_path") or "")
            prompt = str(payload.get("agent_prompt") or args.get("text_prompt") or "")
            return (
                f"Started SAM3 agent tracking for '{prompt}' in "
                f"{Path(basename).name if basename else 'the selected video'}."
            )
        return str(payload.get("error") or "Failed to start SAM3 tracking.")

    if name == "correct_tracking_ndjson":
        payload = await _run(
            correct_tracking_ndjson,
            ndjson_path=str(args.get("ndjson_path") or args.get("path") or ""),
            source_ndjson_path=str(args.get("source_ndjson_path") or ""),
            output_ndjson_path=str(args.get("output_ndjson_path") or ""),
            video_path=str(args.get("video_path") or ""),
            agent_prompt=str(args.get("agent_prompt") or args.get("text_prompt") or ""),
            run_sam3_agent=bool(args.get("run_sam3_agent", False)),
            window_size=int(args.get("window_size") or 5),
            stride=(
                int(args.get("stride"))
                if args.get("stride") not in (None, "")
                else None
            ),
            replace_only_empty_shapes=bool(args.get("replace_only_empty_shapes", True)),
            allow_append_new_frames=bool(args.get("allow_append_new_frames", False)),
            replace_all_shapes=bool(args.get("replace_all_shapes", False)),
            temporal_repair=bool(args.get("temporal_repair", False)),
            start_frame=int(args.get("start_frame") or 0),
            expected_instance_count=(
                int(args.get("expected_instance_count"))
                if args.get("expected_instance_count") not in (None, "")
                else None
            ),
            max_gap_frames=int(args.get("max_gap_frames") or 5),
            max_match_distance=float(args.get("max_match_distance") or 80.0),
        )
        if payload.get("ok"):
            output_path = str(payload.get("output_ndjson_path") or "").strip()
            replaced = int(payload.get("replaced_frames") or 0)
            missing = int(payload.get("missing_shapes_filled") or 0)
            switches = int(payload.get("id_switches_corrected") or 0)
            parts = [
                (
                    f"Corrected tracking NDJSON: {output_path}."
                    if output_path
                    else "Corrected tracking NDJSON."
                ),
                f"Replaced frames: {replaced}.",
            ]
            if missing:
                parts.append(f"Filled missing shapes: {missing}.")
            if switches:
                parts.append(f"Corrected ID switches: {switches}.")
            return " ".join(parts)
        return str(payload.get("error") or "Failed to correct tracking NDJSON.")

    if name == "describe_video_behavior":
        if describe_video_behavior is None:
            return "Video behavior description is unavailable."
        payload = await _run(
            describe_video_behavior,
            path=str(args.get("path") or ""),
            mode=str(args.get("mode") or "summary"),
            start_sec=(
                float(args.get("start_sec"))
                if args.get("start_sec") not in (None, "")
                else None
            ),
            end_sec=(
                float(args.get("end_sec"))
                if args.get("end_sec") not in (None, "")
                else None
            ),
            start_frame=(
                int(args.get("start_frame"))
                if args.get("start_frame") not in (None, "")
                else None
            ),
            end_frame=(
                int(args.get("end_frame"))
                if args.get("end_frame") not in (None, "")
                else None
            ),
            sample_count=int(args.get("sample_count") or 5),
            step_seconds=int(args.get("step_seconds") or 1),
            batch_size=int(args.get("batch_size") or 12),
            subject_term=str(args.get("subject_term") or ""),
            video_description=str(args.get("video_description") or ""),
            instance_count=(
                int(args.get("instance_count"))
                if args.get("instance_count") not in (None, "")
                else None
            ),
            experiment_context=str(args.get("experiment_context") or ""),
            behavior_definitions=str(args.get("behavior_definitions") or ""),
            focus_points=str(args.get("focus_points") or ""),
            prompt=str(args.get("prompt") or ""),
            overwrite_existing=bool(args.get("overwrite_existing", False)),
            sync_to_gui=bool(args.get("sync_to_gui", True)),
        )
        if payload.get("ok"):
            mode_val = str(payload.get("mode") or "summary")
            desc_text = str(payload.get("description") or "").strip()
            if mode_val == "timeline":
                parts = [
                    f"Described {int(payload.get('described_points') or 0)} timeline point(s) "
                    f"(every {int(payload.get('step_seconds') or 1)}s)."
                ]
                csv_path = str(payload.get("timestamps_csv") or "").strip()
                if csv_path:
                    parts.append(f"Timestamps saved to {csv_path}.")
                log_path = str(payload.get("behavior_log_json") or "").strip()
                if log_path:
                    parts.append(f"Segment log saved to {log_path}.")
                if desc_text:
                    preview_lines = desc_text.splitlines()[:8]
                    parts.append("\n" + "\n".join(preview_lines))
                    if len(desc_text.splitlines()) > 8:
                        parts.append(
                            f"... ({len(desc_text.splitlines()) - 8} more lines)"
                        )
                return " ".join(parts).strip()
            return desc_text or "Behavior description complete."
        return str(payload.get("error") or "Failed to describe video behavior.")

    if name == "label_behavior_segments":
        payload = await _run(
            label_behavior_segments,
            path=str(args.get("path") or ""),
            behavior_labels=args.get("behavior_labels"),
            use_defined_behavior_list=bool(args.get("use_defined_behavior_list", True)),
            segment_mode=str(args.get("segment_mode") or "timeline"),
            segment_frames=int(args.get("segment_frames") or 60),
            segment_seconds=(
                float(args.get("segment_seconds"))
                if args.get("segment_seconds") not in (None, "")
                else None
            ),
            sample_frames_per_segment=int(
                args.get("sample_frames_per_segment")
                or args.get("frames_per_grid")
                or 4
            ),
            max_segments=int(args.get("max_segments") or 0),
            subject=str(args.get("subject") or "Agent"),
            subject_term=str(args.get("subject_term") or ""),
            overwrite_existing=bool(args.get("overwrite_existing", False)),
            llm_profile=str(args.get("llm_profile") or ""),
            llm_provider=str(args.get("llm_provider") or ""),
            llm_model=str(args.get("llm_model") or ""),
            video_description=str(args.get("video_description") or ""),
            instance_count=(
                int(args.get("instance_count"))
                if args.get("instance_count") not in (None, "")
                else None
            ),
            experiment_context=str(args.get("experiment_context") or ""),
            behavior_definitions=str(args.get("behavior_definitions") or ""),
            focus_points=str(args.get("focus_points") or ""),
        )
        if payload.get("ok"):
            summary = (
                f"Labeled {payload.get('labeled_segments')} behavior segment(s) "
                f"using {payload.get('mode')} mode."
            )
            csv_path = str(payload.get("timestamps_csv") or "").strip()
            if csv_path:
                summary += f" Timestamps saved to {csv_path}."
            log_path = str(payload.get("behavior_log_json") or "").strip()
            if log_path:
                summary += f" Segment log saved to {log_path}."
            return summary
        return str(payload.get("error") or "Failed to label behavior segments.")

    if name == "process_video_behaviors":
        payload = await _run(
            process_video_behaviors,
            path=str(args.get("path") or ""),
            text_prompt=str(args.get("text_prompt") or "animal"),
            mode=str(args.get("mode") or "track"),
            use_countgd=bool(args.get("use_countgd", False)),
            model_name=str(args.get("model_name") or ""),
            to_frame=(
                int(args.get("to_frame"))
                if args.get("to_frame") not in (None, "")
                else None
            ),
            behavior_labels=args.get("behavior_labels"),
            use_defined_behavior_list=bool(args.get("use_defined_behavior_list", True)),
            segment_mode=str(args.get("segment_mode") or "timeline"),
            segment_frames=int(args.get("segment_frames") or 60),
            segment_seconds=(
                float(args.get("segment_seconds"))
                if args.get("segment_seconds") not in (None, "")
                else None
            ),
            sample_frames_per_segment=int(
                args.get("sample_frames_per_segment")
                or args.get("frames_per_grid")
                or 4
            ),
            max_segments=int(args.get("max_segments") or 0),
            subject=str(args.get("subject") or "Agent"),
            subject_term=str(args.get("subject_term") or ""),
            overwrite_existing=bool(args.get("overwrite_existing", False)),
            llm_profile=str(args.get("llm_profile") or ""),
            llm_provider=str(args.get("llm_provider") or ""),
            llm_model=str(args.get("llm_model") or ""),
            video_description=str(args.get("video_description") or ""),
            instance_count=(
                int(args.get("instance_count"))
                if args.get("instance_count") not in (None, "")
                else None
            ),
            experiment_context=str(args.get("experiment_context") or ""),
            behavior_definitions=str(args.get("behavior_definitions") or ""),
            focus_points=str(args.get("focus_points") or ""),
            run_tracking=bool(args.get("run_tracking", True)),
            run_behavior_labeling=bool(args.get("run_behavior_labeling", True)),
        )
        if payload.get("ok"):
            path = str(payload.get("basename") or payload.get("path") or "").strip()
            label = Path(path).name if path else "selected video"
            return f"Processed video behaviors for {label}."
        return str(payload.get("error") or "Failed to process video behaviors.")

    if name == "score_aggression_bouts":
        payload = await _run(
            score_aggression_bouts,
            path=str(args.get("path") or ""),
            artifacts_ndjson=str(args.get("artifacts_ndjson") or ""),
            run_id=str(args.get("run_id") or ""),
            episode_id=str(args.get("episode_id") or ""),
            results_dir=str(args.get("results_dir") or ""),
            context_prompt=str(args.get("context_prompt") or ""),
            assay=str(args.get("assay") or ""),
            default_assay=str(args.get("default_assay") or "aggression"),
            model_policy=str(args.get("model_policy") or "annolid_behavior_agent_v1"),
            bout_frame_gap=int(args.get("bout_frame_gap") or 20),
            no_memory=bool(args.get("no_memory", False)),
            no_analysis=bool(args.get("no_analysis", False)),
            fail_on_validation_error=bool(args.get("fail_on_validation_error", False)),
        )
        if payload.get("ok"):
            return (
                "Scored aggression bouts and wrote typed analysis artifacts. "
                f"Bouts: {len(payload.get('bout_counts') or [])}. "
                f"Manifest: {payload.get('manifest_path')}"
            )
        return str(payload.get("error") or "Failed to score aggression bouts.")

    if name == "behavior_catalog":
        payload = await _run(
            behavior_catalog,
            action=str(args.get("action") or "list"),
            code=str(args.get("code") or ""),
            name=str(args.get("name") or ""),
            description=str(args.get("description") or ""),
            category_id=str(args.get("category_id") or ""),
            modifier_ids=args.get("modifier_ids"),
            key_binding=str(args.get("key_binding") or ""),
            is_state=args.get("is_state"),
            exclusive_with=args.get("exclusive_with"),
            save=bool(args.get("save", True)),
        )
        if payload.get("ok"):
            action = str(payload.get("action") or args.get("action") or "list")
            if action == "list":
                return f"Behavior catalog contains {payload.get('count', 0)} item(s)."
            if action == "save":
                saved_path = str(payload.get("path") or "").strip()
                if saved_path:
                    return f"Saved behavior catalog to {saved_path}."
                return "Saved behavior catalog."
            message = str(payload.get("message") or "").strip()
            if message:
                return message
            return f"Behavior catalog {action} completed."
        return str(payload.get("error") or "Failed to manage behavior catalog.")

    if name == "start_realtime_stream":
        start_kwargs: Dict[str, Any] = {
            "camera_source": str(args.get("camera_source") or ""),
            "model_name": str(args.get("model_name") or ""),
            "target_behaviors": args.get("target_behaviors"),
            "confidence_threshold": args.get("confidence_threshold"),
            "viewer_type": str(args.get("viewer_type") or ""),
            "rtsp_transport": str(args.get("rtsp_transport") or ""),
            "classify_eye_blinks": bool(args.get("classify_eye_blinks", False)),
            "blink_ear_threshold": args.get("blink_ear_threshold"),
            "blink_min_consecutive_frames": args.get("blink_min_consecutive_frames"),
        }
        if "save_detection_segments" in args:
            start_kwargs["save_detection_segments"] = bool(
                args.get("save_detection_segments", False)
            )
        if args.get("detection_segment_targets") is not None:
            start_kwargs["detection_segment_targets"] = args.get(
                "detection_segment_targets"
            )
        payload = await _run(start_realtime_stream, **start_kwargs)
        if payload.get("ok"):
            model_name = str(payload.get("model_name") or "")
            return (
                f"Started realtime stream with model {model_name}."
                if model_name
                else "Started realtime stream."
            )
        return str(payload.get("error") or "Failed to start realtime stream.")

    if name == "stop_realtime_stream":
        payload = await _run(stop_realtime_stream)
        if payload.get("ok"):
            return "Stopped realtime stream."
        return str(payload.get("error") or "Failed to stop realtime stream.")

    if name == "get_realtime_status":
        payload = await _run(get_realtime_status)
        if payload.get("ok"):
            running = bool(payload.get("running", False))
            model_name = str(payload.get("model_name") or "").strip()
            camera_source = _safe_source_for_display(
                str(payload.get("camera_source") or "").strip()
            )
            viewer_type = str(payload.get("viewer_type") or "").strip()
            state = "running" if running else "stopped"
            parts = [f"Realtime status: {state}."]
            if model_name:
                parts.append(f"Model: {model_name}.")
            if camera_source:
                parts.append(f"Source: {camera_source}.")
            if viewer_type:
                parts.append(f"Viewer: {viewer_type}.")
            return " ".join(parts)
        return str(payload.get("error") or "Failed to get realtime status.")

    if name == "list_realtime_models":
        payload = await _run(list_realtime_models)
        if payload.get("ok"):
            models = payload.get("models", [])
            if not isinstance(models, list) or not models:
                return "No realtime models found."
            lines = [f"Available realtime models ({len(models)}):"]
            for item in models:
                if not isinstance(item, dict):
                    continue
                display_name = str(item.get("display_name") or "").strip()
                weight = str(item.get("weight_file") or "").strip()
                if display_name and weight:
                    lines.append(f"- {display_name} ({weight})")
                elif display_name:
                    lines.append(f"- {display_name}")
                elif weight:
                    lines.append(f"- {weight}")
            return "\n".join(lines)
        return str(payload.get("error") or "Failed to list realtime models.")

    if name == "list_realtime_logs":
        payload = await _run(list_realtime_logs)
        if payload.get("ok"):
            detections = str(payload.get("detections_log_path") or "").strip()
            bot_events = str(payload.get("bot_event_log_path") or "").strip()
            if not detections and not bot_events:
                return "No realtime log files are currently available."
            lines = ["Realtime log files:"]
            if detections:
                lines.append(f"- detections: {detections}")
            if bot_events:
                lines.append(f"- bot-events: {bot_events}")
            return "\n".join(lines)
        return str(payload.get("error") or "Failed to list realtime logs.")

    if name == "git_status":
        payload = await _run(
            git_status,
            repo_path=str(args.get("repo_path") or "."),
            short=bool(args.get("short", True)),
        )
        if payload.get("ok"):
            return (
                str(payload.get("result") or "").strip()
                or "Git status returned no output."
            )
        return str(payload.get("error") or "Failed to get git status.")

    if name == "git_diff":
        payload = await _run(
            git_diff,
            repo_path=str(args.get("repo_path") or "."),
            cached=bool(args.get("cached", False)),
            target=(
                str(args.get("target")).strip()
                if args.get("target") not in (None, "")
                else None
            ),
            name_only=bool(args.get("name_only", False)),
        )
        if payload.get("ok"):
            return (
                str(payload.get("result") or "").strip()
                or "Git diff returned no output."
            )
        return str(payload.get("error") or "Failed to get git diff.")

    if name == "git_log":
        payload = await _run(
            git_log,
            repo_path=str(args.get("repo_path") or "."),
            max_count=int(args.get("max_count") or 20),
            oneline=bool(args.get("oneline", True)),
        )
        if payload.get("ok"):
            return (
                str(payload.get("result") or "").strip()
                or "Git log returned no output."
            )
        return str(payload.get("error") or "Failed to get git log.")

    if name == "github_pr_status":
        payload = await _run(
            github_pr_status,
            repo_path=str(args.get("repo_path") or "."),
        )
        if payload.get("ok"):
            return (
                str(payload.get("result") or "").strip()
                or "GitHub PR status returned no output."
            )
        return str(payload.get("error") or "Failed to get GitHub PR status.")

    if name == "github_pr_checks":
        payload = await _run(
            github_pr_checks,
            repo_path=str(args.get("repo_path") or "."),
        )
        if payload.get("ok"):
            return (
                str(payload.get("result") or "").strip()
                or "GitHub PR checks returned no output."
            )
        return str(payload.get("error") or "Failed to get GitHub PR checks.")

    if name == "list_logs":
        payload = await _run(list_logs)
        if payload.get("ok"):
            rows = payload.get("logs", [])
            if not isinstance(rows, list) or not rows:
                return "No Annolid log targets found."
            lines = ["Annolid log targets:"]
            for item in rows:
                if not isinstance(item, dict):
                    continue
                target = str(item.get("target") or "").strip()
                path = str(item.get("path") or "").strip()
                exists = bool(item.get("exists", False))
                suffix = "" if exists else " (missing)"
                if target and path:
                    lines.append(f"- {target}: {path}{suffix}")
            return "\n".join(lines)
        return str(payload.get("error") or "Failed to list Annolid logs.")

    if name == "open_log_folder":
        payload = await _run(open_log_folder, str(args.get("target") or ""))
        if payload.get("ok"):
            target = str(payload.get("target") or "").strip()
            path = str(payload.get("path") or "").strip()
            if target and path:
                return f"Opened log folder '{target}': {path}"
            if path:
                return f"Opened log folder: {path}"
            return "Opened log folder."
        return str(payload.get("error") or "Failed to open log folder.")

    if name == "remove_log_folder":
        payload = await _run(remove_log_folder, str(args.get("target") or ""))
        if payload.get("ok"):
            target = str(payload.get("target") or "").strip()
            removed = bool(payload.get("removed"))
            if target:
                return (
                    f"Removed log folder '{target}'."
                    if removed
                    else f"Log folder '{target}' was already absent."
                )
            return (
                "Removed log folder." if removed else "Log folder was already absent."
            )
        return str(payload.get("error") or "Failed to remove log folder.")

    if name == "list_log_files":
        payload = await _run(
            list_log_files,
            target=str(args.get("target") or "logs"),
            pattern=str(args.get("pattern") or "*"),
            limit=int(args.get("limit") or 200),
            recursive=bool(args.get("recursive", True)),
            sort_by=str(args.get("sort_by") or "name"),
            descending=bool(args.get("descending", False)),
        )
        if payload.get("ok"):
            files = payload.get("files", [])
            count = int(payload.get("count") or len(files or []))
            target = str(payload.get("target") or "").strip()
            return f"Found {count} log file(s)" + (
                f" in '{target}'." if target else "."
            )
        return str(payload.get("error") or "Failed to list log files.")

    if name == "read_log_file":
        payload = await _run(
            read_log_file,
            path=str(args.get("path") or ""),
            max_chars=int(args.get("max_chars") or 12000),
            tail_lines=int(args.get("tail_lines") or 200),
        )
        if payload.get("ok"):
            content = str(payload.get("content") or "").strip()
            if content:
                return content
            path = str(payload.get("path") or "").strip()
            return f"Log file is empty: {path}" if path else "Log file is empty."
        return str(payload.get("error") or "Failed to read log file.")

    if name == "search_logs":
        payload = await _run(
            search_logs,
            query=str(args.get("query") or ""),
            target=str(args.get("target") or "logs"),
            pattern=str(args.get("pattern") or "*"),
            case_sensitive=bool(args.get("case_sensitive", False)),
            use_regex=bool(args.get("use_regex", False)),
            max_matches=int(args.get("max_matches") or 100),
            max_files=int(args.get("max_files") or 50),
        )
        if payload.get("ok"):
            match_count = int(payload.get("match_count") or 0)
            target = str(payload.get("target") or "").strip()
            return f"Found {match_count} matching line(s)" + (
                f" in '{target}' logs." if target else "."
            )
        return str(payload.get("error") or "Failed to search logs.")

    if name == "check_stream_source":
        payload = await _run(
            check_stream_source,
            camera_source=str(args.get("camera_source") or ""),
            rtsp_transport=str(args.get("rtsp_transport") or "auto"),
            timeout_sec=float(args.get("timeout_sec") or 3.0),
            probe_frames=int(args.get("probe_frames") or 3),
            save_snapshot=bool(args.get("save_snapshot", False)),
            email_to=str(args.get("email_to") or ""),
            email_subject=str(args.get("email_subject") or ""),
            email_content=str(args.get("email_content") or ""),
        )
        if payload.get("ok"):
            source = str(payload.get("camera_source") or "").strip()
            source = _safe_source_for_display(source)
            size = ""
            width = int(payload.get("frame_width") or 0)
            height = int(payload.get("frame_height") or 0)
            if width > 0 and height > 0:
                size = f" {width}x{height}"
            message = f"Stream probe succeeded for {source or 'source'}.{size}".strip()
            snapshot_path = str(payload.get("snapshot_path") or "").strip()
            if snapshot_path:
                message += f" Snapshot saved: {snapshot_path}"
            if payload.get("snapshot_opened_on_canvas"):
                message += " Snapshot opened on canvas."
            if str(payload.get("email_to") or "").strip():
                if payload.get("email_sent"):
                    message += " Email sent successfully."
                else:
                    email_result = str(payload.get("email_result") or "").strip()
                    if email_result:
                        message += f" Email send failed: {email_result}"
                    else:
                        message += " Email send failed."
            return {"message": message, "payload": payload}
        return {
            "message": str(payload.get("error") or "Stream probe failed."),
            "payload": payload,
        }

    if name == "list_pdfs":
        payload = await _run(list_pdfs, query=args.get("query"))
        if payload.get("ok"):
            files = payload.get("files", [])
            if not files:
                return "No local PDF files found."
            lines = [f"Found {payload.get('count')} PDF(s):"]
            lines.extend(f"- {f}" for f in files)
            if payload.get("truncated"):
                lines.append("... (showing top results)")
            return "\n".join(lines)
        return str(payload.get("error") or "Failed to list PDF files.")

    if name == "clawhub_search_skills":
        payload = await _run(
            clawhub_search_skills,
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

    if name == "clawhub_install_skill":
        payload = await _run(
            clawhub_install_skill,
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

    if name == "set_chat_model":
        payload = await _run(
            set_chat_model,
            str(args.get("provider") or ""),
            str(args.get("model") or ""),
        )
        if payload.get("ok"):
            return (
                f"Updated chat model to {payload.get('provider')}/"
                f"{payload.get('model')}."
            )
        return str(payload.get("error") or "Failed to update chat model.")

    if name == "rename_file":
        payload = await _run(
            rename_file,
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

    if name == "save_citation":
        payload = await _run(
            save_citation,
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

    if name == "list_citations":
        payload = await _run(
            list_citations,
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

    if name == "verify_citations":
        payload = await _run(
            verify_citations,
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

    if name == "add_citation_raw":
        payload = await _run(
            add_citation_raw,
            bibtex=str(args.get("bibtex") or ""),
            bib_file=str(args.get("bib_file") or ""),
        )
        if payload.get("ok"):
            key = str(payload.get("key") or "").strip()
            keys = [
                str(k).strip()
                for k in list(payload.get("keys") or [])
                if str(k).strip()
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

    if name == "generate_annolid_tutorial":
        payload = await _run(
            generate_annolid_tutorial,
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
                    f"Tutorial created and saved: {output_path}.{note}\n\n"
                    f"{tutorial_text}"
                )
            if not generated_with_model and model_error:
                return f"{tutorial_text}\n\n(Fallback used: {model_error})".strip()
            return tutorial_text or "Generated Annolid tutorial."
        return str(payload.get("error") or "Failed to generate Annolid tutorial.")

    if name == "automation_schedule":
        payload = await _run(
            automation_schedule,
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

    if name == "cron":
        payload = await _run(
            cron,
            action=str(args.get("action") or ""),
            job_id=str(args.get("job_id") or ""),
        )
        if payload.get("ok"):
            result = str(payload.get("result") or "").strip()
            return result or "Cron command completed."
        return str(payload.get("error") or "Failed to execute cron command.")

    if name == "dream_memory":
        if dream_memory is None:
            return "Dream memory commands are unavailable."
        payload = await _run(
            dream_memory,
            action=str(args.get("action") or "run"),
            run_id=str(args.get("run_id") or ""),
        )
        if payload.get("ok"):
            result = str(payload.get("result") or "").strip()
            return result or "Dream command completed."
        return str(payload.get("error") or "Failed to execute Dream command.")

    if name == "open_track_dialog":
        payload = await _run(open_track_dialog) if open_track_dialog else {}
        if isinstance(payload, dict):
            if payload.get("ok") and payload.get("command"):
                return "Prepared guided /track command. Review the prompt, then press Enter."
            if payload.get("cancelled"):
                return "Track setup canceled."
            return str(payload.get("error") or "Failed to open guided track form.")
        if payload:
            return (
                "Prepared guided /track command. Review the prompt, then press Enter."
            )
        return "Track setup canceled."

    if name == "open_behavior_dialog":
        payload = await _run(open_behavior_dialog) if open_behavior_dialog else {}
        if isinstance(payload, dict):
            if payload.get("ok"):
                return "Started guided behavior labeling."
            if payload.get("cancelled"):
                return "Behavior setup canceled."
            return str(payload.get("error") or "Failed to open behavior labeling form.")
        if payload:
            return f"Behavior labeling form result: {payload}."
        return "Failed to open behavior labeling form."

    if name == "open_sim2real_studio":
        if open_sim2real_studio is None:
            return "Sim-to-Real Studio is unavailable."
        payload = await _run(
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

    if name == "open_agent_capabilities":
        payload = await _run(open_agent_capabilities) if open_agent_capabilities else {}
        if isinstance(payload, dict):
            if payload.get("ok") and payload.get("opened"):
                return "Opened agent capabilities."
            return str(payload.get("error") or "Failed to open agent capabilities.")
        return "Opened agent capabilities."

    if name == "list_dir":
        payload = await _run(list_dir, str(args.get("path") or ""))
        if payload.get("ok"):
            res = str(payload.get("result") or "").strip()
            return f"Directory contents:\n{res}" if res else "Directory is empty."
        return str(payload.get("error") or "Failed to list directory.")

    if name == "read_file":
        payload = await _run(read_file, str(args.get("path") or ""))
        if payload.get("ok"):
            res = str(payload.get("result") or "").strip()
            # Truncating directly in the router (though the tool might already do it)
            if len(res) > 2000:
                res = res[:2000] + "\n...[truncated]"
            return f"File contents:\n{res}" if res else "File is empty."
        return str(payload.get("error") or "Failed to read file.")

    if name == "exec_command":
        payload = await _run(exec_command, str(args.get("command") or ""))
        if payload.get("ok"):
            res = str(payload.get("result") or "").strip()
            return (
                f"Command output:\n{res}" if res else "Command executed with no output."
            )
        return str(payload.get("error") or "Failed to execute command.")

    if name == "annolid_run":
        payload = await _run(
            annolid_run,
            command=str(args.get("command") or ""),
            working_dir=str(args.get("working_dir") or ""),
            allow_mutation=bool(args.get("allow_mutation", False)),
        )
        if payload.get("ok"):
            stdout_text = str(payload.get("stdout") or "").strip()
            stderr_text = str(payload.get("stderr") or "").strip()
            if stdout_text:
                return f"annolid-run output:\n{stdout_text}"
            if stderr_text:
                return f"annolid-run stderr:\n{stderr_text}"
            return "annolid-run completed."
        error_text = str(payload.get("error") or "Failed to run annolid-run command.")
        if "allow_mutation=true" in error_text:
            return (
                f"{error_text}\n\n"
                "For direct chat commands, review the exact `annolid-run` arguments first. "
                "Then run the typed `annolid_run` tool with `allow_mutation=true` only when needed."
            )
        return error_text

    if name == "self_update":
        if self_update is None:
            return "Direct self-update command is not available in this runtime."
        payload = await _run(
            self_update,
            channel=str(args.get("channel") or "stable"),
            timeout_s=float(args.get("timeout_s") or 4.0),
            require_signature=bool(args.get("require_signature", False)),
            execute=bool(args.get("execute", False)),
            run_post_check=bool(args.get("run_post_check", True)),
            operator_consent=str(args.get("operator_consent") or ""),
        )
        if payload.get("ok"):
            status = str(payload.get("status") or "").strip().lower()
            channel = str(payload.get("channel") or args.get("channel") or "stable")
            install_mode = str(payload.get("install_mode") or "").strip()
            update_available = payload.get("update_available")
            target_version = str(payload.get("target_version") or "").strip()
            if bool(args.get("execute", False)):
                suffix = ""
                if install_mode:
                    suffix += f" Install mode: {install_mode}."
                if bool(payload.get("restart_required", False)):
                    suffix += " Restart Annolid to finish applying the update."
                return f"Annolid update completed ({status or 'updated'}) on channel {channel}.{suffix}".strip()
            detail_bits = []
            if update_available is not None:
                detail_bits.append(f"update_available={bool(update_available)}")
            if target_version:
                detail_bits.append(f"target={target_version}")
            detail = f" ({', '.join(detail_bits)})" if detail_bits else ""
            return f"Checked Annolid updates on channel {channel}{detail}."
        reason = str(payload.get("reason") or payload.get("error") or "").strip()
        required_phrase = str(payload.get("required_phrase") or "").strip()
        if required_phrase:
            return (
                "Update is blocked until operator consent is provided. "
                f"Required phrase: {required_phrase}"
            )
        return reason or "Annolid self-update failed."

    if name == "exec_start":
        payload = await _run(
            exec_start,
            command=str(args.get("command") or ""),
            working_dir=str(args.get("working_dir") or ""),
            background=bool(args.get("background", True)),
            timeout_s=float(args.get("timeout_s") or 0.0),
            pty=bool(args.get("pty", False)),
        )
        if not payload.get("ok"):
            return str(payload.get("error") or "Failed to start shell session.")
        sid = str(payload.get("session_id") or "").strip()
        if bool(args.get("background", True)):
            if sid:
                return f"Started shell session: {sid}"
            return "Started shell session."
        out = str(payload.get("output") or "").strip()
        return f"Command output:\n{out}" if out else "Command completed."

    if name == "exec_process":
        payload = await _run(
            exec_process,
            action=str(args.get("action") or ""),
            session_id=str(args.get("session_id") or ""),
            wait_ms=int(args.get("wait_ms") or 0),
            tail_lines=int(args.get("tail_lines") or 200),
            text=str(args.get("text") or ""),
            submit=bool(args.get("submit", False)),
        )
        if not payload.get("ok"):
            return str(payload.get("error") or "Failed to manage shell session.")
        action = str(args.get("action") or "").strip().lower()
        if action == "list":
            sessions = payload.get("sessions") or []
            if not sessions:
                return "No shell sessions found."
            lines = ["Shell sessions:"]
            for row in sessions[:20]:
                lines.append(f"- {row.get('session_id')} [{row.get('status')}]")
            return "\n".join(lines)
        if action == "poll":
            return (
                f"Session {payload.get('session_id')}: "
                f"{payload.get('status')} (return_code={payload.get('return_code')})"
            )
        if action == "log":
            text_out = str(payload.get("text") or "").strip()
            sid = str(payload.get("session_id") or "").strip()
            return (
                f"Session log ({sid}):\n{text_out}"
                if text_out
                else f"Session log ({sid}) is empty."
            )
        if action in {"write", "submit"}:
            return (
                f"Sent input to session {payload.get('session_id')}"
                if payload.get("ok")
                else "Failed to write to session."
            )
        if action == "kill":
            return f"Killed session {payload.get('session_id')}"
        return "Shell session command completed."

    if name == "stats_slash":
        if stats_slash is None:
            return "Direct `/stats` command is unavailable in this runtime."
        payload = await _run(
            stats_slash,
            path=str(args.get("path") or ""),
            fps=args.get("fps"),
            px_per_cm=args.get("px_per_cm"),
            calibration=str(args.get("calibration") or ""),
        )
        if payload.get("ok"):
            return str(payload.get("summary_text") or "Stats computed.")
        return str(payload.get("error") or "Failed to compute stats.")

    if name == "qc_slash":
        if qc_slash is None:
            return "Direct `/qc` command is unavailable in this runtime."
        payload = await _run(
            qc_slash,
            path=str(args.get("path") or ""),
            fps=args.get("fps"),
            schema_path=str(args.get("schema_path") or ""),
        )
        if payload.get("ok"):
            return str(payload.get("summary_text") or "Quality check completed.")
        return str(payload.get("error") or "Failed to run quality check.")

    if name == "report_slash":
        if report_slash is None:
            return "Direct `/report` command is unavailable in this runtime."
        payload = await _run(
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

    return ""
