"""Media, viewer, tracking, and behavior command handlers for the direct GUI router."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Awaitable, Callable, Dict

RunCallable = Callable[..., Awaitable[Any]]
HandlerMap = Dict[str, Callable[..., Any] | None]
CommandHandler = Callable[
    [Dict[str, Any], HandlerMap, RunCallable], Awaitable[str | Dict[str, Any]]
]


async def _handle_open_video(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["open_video"], str(args.get("path") or ""))
    if payload.get("ok"):
        return f"Opened video in Annolid: {payload.get('path')}"
    return str(payload.get("error") or "Failed to open video.")


async def _handle_describe_image(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["describe_image"],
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


async def _handle_open_url(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["open_url"], str(args.get("url") or ""))
    if payload.get("ok"):
        resolved = str(payload.get("url") or "").strip()
        if resolved:
            return f"Opened URL in Annolid: {resolved}"
        return "Opened URL in Annolid."
    return str(payload.get("error") or "Failed to open URL.")


async def _handle_open_in_browser(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["open_in_browser"], str(args.get("url") or ""))
    if payload.get("ok"):
        resolved = str(payload.get("url") or "").strip()
        if resolved:
            return f"Opened URL in browser: {resolved}"
        return "Opened URL in browser."
    return str(payload.get("error") or "Failed to open URL in browser.")


async def _handle_open_threejs(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["open_threejs"], str(args.get("path_or_url") or ""))
    if payload.get("ok"):
        target = str(payload.get("target") or "").strip()
        if target:
            return f"Opened Three.js view: {target}"
        return "Opened Three.js view."
    return str(payload.get("error") or "Failed to open Three.js view.")


async def _handle_open_threejs_example(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["open_threejs_example"], str(args.get("example_id") or "")
    )
    if payload.get("ok"):
        example_id = str(payload.get("example_id") or "").strip()
        if example_id:
            return f"Opened Three.js example: {example_id}"
        return "Opened Three.js example."
    return str(payload.get("error") or "Failed to open Three.js example.")


async def _handle_open_pdf(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["open_pdf"], str(args.get("path") or ""))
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


async def _handle_pdf_summarize(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["pdf_summarize"],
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


async def _handle_list_pdfs(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["list_pdfs"], query=args.get("query"))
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


async def _handle_set_frame(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["set_frame"], int(args.get("frame_index") or 0))
    if payload.get("ok"):
        return f"Moved to frame {payload.get('frame_index')}."
    return str(payload.get("error") or "Failed to set frame.")


async def _handle_track_next_frames(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(handlers["track_next_frames"], int(args.get("to_frame") or 0))
    if payload.get("ok"):
        return f"Started tracking to frame {payload.get('to_frame')}."
    return str(payload.get("error") or "Failed to start tracking.")


async def _handle_segment_track_video(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["segment_track_video"],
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


async def _handle_sam3_agent_video_track(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["sam3_agent_video_track"],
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


async def _handle_correct_tracking_ndjson(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["correct_tracking_ndjson"],
        ndjson_path=str(args.get("ndjson_path") or args.get("path") or ""),
        source_ndjson_path=str(args.get("source_ndjson_path") or ""),
        output_ndjson_path=str(args.get("output_ndjson_path") or ""),
        video_path=str(args.get("video_path") or ""),
        agent_prompt=str(args.get("agent_prompt") or args.get("text_prompt") or ""),
        run_sam3_agent=bool(args.get("run_sam3_agent", False)),
        window_size=int(args.get("window_size") or 5),
        stride=(
            int(args.get("stride")) if args.get("stride") not in (None, "") else None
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


async def _handle_describe_video_behavior(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    describe_video_behavior = handlers.get("describe_video_behavior")
    if describe_video_behavior is None:
        return "Video behavior description is unavailable."
    payload = await run(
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
                    parts.append(f"... ({len(desc_text.splitlines()) - 8} more lines)")
            return " ".join(parts).strip()
        return desc_text or "Behavior description complete."
    return str(payload.get("error") or "Failed to describe video behavior.")


async def _handle_label_behavior_segments(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["label_behavior_segments"],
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
            args.get("sample_frames_per_segment") or args.get("frames_per_grid") or 4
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


async def _handle_process_video_behaviors(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["process_video_behaviors"],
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
            args.get("sample_frames_per_segment") or args.get("frames_per_grid") or 4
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


async def _handle_score_aggression_bouts(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["score_aggression_bouts"],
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


async def _handle_behavior_catalog(
    args: Dict[str, Any], handlers: HandlerMap, run: RunCallable
) -> str:
    payload = await run(
        handlers["behavior_catalog"],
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


MEDIA_BEHAVIOR_HANDLERS: Dict[str, CommandHandler] = {
    "open_video": _handle_open_video,
    "describe_image": _handle_describe_image,
    "open_url": _handle_open_url,
    "open_in_browser": _handle_open_in_browser,
    "open_threejs": _handle_open_threejs,
    "open_threejs_example": _handle_open_threejs_example,
    "open_pdf": _handle_open_pdf,
    "pdf_summarize": _handle_pdf_summarize,
    "list_pdfs": _handle_list_pdfs,
    "set_frame": _handle_set_frame,
    "track_next_frames": _handle_track_next_frames,
    "segment_track_video": _handle_segment_track_video,
    "sam3_agent_video_track": _handle_sam3_agent_video_track,
    "correct_tracking_ndjson": _handle_correct_tracking_ndjson,
    "describe_video_behavior": _handle_describe_video_behavior,
    "label_behavior_segments": _handle_label_behavior_segments,
    "process_video_behaviors": _handle_process_video_behaviors,
    "score_aggression_bouts": _handle_score_aggression_bouts,
    "behavior_catalog": _handle_behavior_catalog,
}
