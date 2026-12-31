"""Headless CLI for Annolid's 3Blue1Brown / Andrew Ng Concept Explainer Studio.

Invoked via ``annolid-run explainer-video <subcommand> ...``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from annolid.domain.explainer_video import (
    SUPPORTED_EXPLAINER_PALETTES,
    SUPPORTED_RIBBON_STYLES,
    TEMPLATE_DESCRIPTIONS,
    build_explainer_preset,
    collect_explainer_latex_expressions,
    generate_explainer_script,
    list_explainer_presets,
    load_explainer_storyboard,
    save_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.services.explainer_storyboard import (
    render_explainer_storyboard,
    synthesize_storyboard_narration,
)
from annolid.utils.atomic_io import atomic_write_text


def _add_voice_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile", default=None, help="Saved Annolid voice profile name."
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "pocket", "kokoro", "neutts", "gtts"),
        default=None,
        help="Override TTS engine (default: active Annolid PDF Speech setting).",
    )
    parser.add_argument("--voice", default=None, help="Override built-in voice ID.")
    parser.add_argument(
        "--prompt", default=None, help="Override reference prompt WAV path."
    )
    parser.add_argument(
        "--speed", type=float, default=None, help="Override speech speed."
    )
    parser.add_argument("--lang", default=None, help="Override language code.")
    parser.add_argument(
        "--no-chimes", action="store_true", help="Disable transition chimes."
    )


def _cmd_templates(args: argparse.Namespace) -> int:
    payload = {
        "templates": [
            {"name": k, "description": v} for k, v in TEMPLATE_DESCRIPTIONS.items()
        ],
        "palettes": list(SUPPORTED_EXPLAINER_PALETTES),
        "presets": list_explainer_presets(),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("3Blue1Brown / Andrew Ng Explainer Scene Templates:")
    for row in payload["templates"]:
        print(f"  - {row['name']:22s}: {row['description']}")
    print("\nPalettes:")
    print("  " + ", ".join(payload["palettes"]))
    print("\nBuilt-in Presets:")
    for p in payload["presets"]:
        print(f"  - {p['id']:18s}: {p['title']}")
    return 0


def _cmd_scaffold(args: argparse.Namespace) -> int:
    out_path = Path(args.out).expanduser().resolve()
    spec = build_explainer_preset(
        preset=args.preset,
        topic=args.topic,
        palette=args.palette,
    )
    written = save_explainer_storyboard(spec, out_path)
    script_path: Path | None = None
    if args.write_script:
        script_path = out_path.parent / "build_video.py"
        atomic_write_text(
            script_path,
            generate_explainer_script(written.name, title=spec.title),
        )
    payload = {
        "ok": True,
        "spec_path": str(written),
        "script_path": str(script_path) if script_path else None,
        "title": spec.title,
        "palette": spec.palette,
        "scenes_count": len(spec.scenes),
        "scene_ids": [s.id for s in spec.scenes],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Wrote explainer storyboard ({len(spec.scenes)} scenes) -> {written}")
        if script_path:
            print(f"Wrote runnable driver script -> {script_path}")
        print(
            f"  Next: annolid-run explainer-video preview --spec {written} --out-dir {written.parent} --per-beat"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()
    spec = load_explainer_storyboard(spec_path)
    audit = validate_explainer_storyboard(spec)
    latex_issues: list[dict[str, str]] = []
    if bool(getattr(args, "check_latex", False)):
        from annolid.services.explainer_latex import check_latex_expression

        for loc, tex in collect_explainer_latex_expressions(spec):
            chk = check_latex_expression(tex)
            if not chk["ok"]:
                latex_issues.append(
                    {"location": loc, "tex": tex, "error": str(chk["error"])}
                )
    tts_audit = None
    if bool(getattr(args, "check_tts", False)):
        from annolid.services.tts_pronunciation import audit_narration_pronunciation

        items = [
            {
                "id": f"{sc.id}/{b.id}",
                "caption": b.caption,
                "tts": b.tts,
            }
            for sc in spec.scenes
            for b in sc.beats
        ]
        tts_audit = audit_narration_pronunciation(
            items,
            lang=getattr(args, "lang", None),
            extra_pronunciations=spec.extra_pronunciations or None,
        )

    all_ok = audit.ok and not latex_issues
    payload = {
        "spec_path": str(spec_path),
        "title": spec.title,
        **audit.to_dict(),
        "ok": all_ok,
    }
    if bool(getattr(args, "check_latex", False)):
        payload["latex_issues"] = latex_issues
    if tts_audit is not None:
        payload["tts_audit"] = tts_audit
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        status = "OK" if all_ok else "FAILED"
        print(
            f"Explainer Storyboard {status}: {spec.title} "
            f"({audit.stats['scenes']} scenes, {audit.stats['beats']} beats, "
            f"~{audit.stats['estimated_duration_s']}s)"
        )
        for err in audit.errors:
            print(f"  [ERROR] {err}")
        for issue in latex_issues:
            print(f"  [LATEX ERROR] {issue['location']}: {issue['error']}")
        for warn in audit.warnings:
            print(f"  [PEDAGOGY TIP] {warn}")
        if tts_audit is not None:
            print(
                f"TTS Audit: document_lang={tts_audit['document_lang']} "
                f"(conf={tts_audit['document_lang_confidence']:.2f}), "
                f"warnings={tts_audit['warning_count']}"
            )
            for item in tts_audit["items"]:
                if item["spoken"] != item["caption"] or item["warnings"]:
                    print(f"  [{item['id']}]")
                    print(f"    caption: {item['caption']}")
                    if item["spoken"] != item["caption"]:
                        print(f"    spoken : {item['spoken']}")
                    for warn in item["warnings"]:
                        print(f"    [TTS TIP] {warn}")
    return 0 if all_ok else 1


def _parse_scenes_arg(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    parts = [s.strip() for s in str(raw).split(",") if s.strip()]
    return parts or None


def _cmd_preview(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()
    result = render_explainer_storyboard(
        spec_path,
        args.out_dir,
        qa_only=True,
        qa_per_beat=bool(args.per_beat),
        qa_scenes=_parse_scenes_arg(getattr(args, "scenes", None)),
        ribbon_style=getattr(args, "ribbon_style", None),
        ambient_motion=(
            False if bool(getattr(args, "no_ambient_motion", False)) else None
        ),
        reuse_voiceover=bool(args.reuse_voiceover),
        silent=True,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"QA PREVIEW READY: {len(result.qa_stills)} scene stills, "
            f"{len(result.beat_qa_stills)} beat stills, "
            f"{len(result.contact_sheets)} contact sheets -> {result.output_dir / 'qa_stills'}"
        )
        print(f"  Thumbnail : {result.thumbnail_path}")
    return 0


def _cmd_narrate(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()

    def _cb(i: int, n: int, msg: str) -> None:
        if not args.json:
            print(f"[{i}/{n}] {msg}", flush=True)

    res = synthesize_storyboard_narration(
        spec_path,
        args.out_dir,
        reuse_existing=bool(args.reuse_voiceover),
        incremental_cache=not bool(args.no_cache),
        silent=bool(args.silent),
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        prompt_path=args.prompt,
        speed=args.speed,
        lang=args.lang,
        add_chimes=not bool(args.no_chimes),
        progress_callback=_cb,
    )
    payload = {
        "ok": True,
        "timeline_path": str(res.timeline_path),
        "master_audio_path": str(res.master_audio_path),
        "captions_path": str(res.captions_path),
        "total_duration_s": round(res.total_duration_s, 2),
        "voice_description": res.voice_description,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Narration ready ({res.total_duration_s:.1f}s) [{res.voice_description}] -> {res.voiceover_dir}"
        )
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()

    def _cb(msg: str) -> None:
        if not args.json:
            print(msg, flush=True)

    result = render_explainer_storyboard(
        spec_path,
        args.out_dir,
        qa_only=bool(args.qa_only),
        qa_per_beat=bool(args.per_beat),
        qa_scenes=_parse_scenes_arg(getattr(args, "scenes", None)),
        reuse_voiceover=bool(args.reuse_voiceover),
        incremental_cache=not bool(args.no_cache),
        silent=bool(args.silent),
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        prompt_path=args.prompt,
        speed=args.speed,
        lang=args.lang,
        add_chimes=not bool(args.no_chimes),
        ribbon_style=getattr(args, "ribbon_style", None),
        ambient_motion=(
            False if bool(getattr(args, "no_ambient_motion", False)) else None
        ),
        show_beat_rail=bool(getattr(args, "show_beat_rail", False)),
        include_intro=False if bool(getattr(args, "no_intro", False)) else None,
        include_outro=False if bool(getattr(args, "no_outro", False)) else None,
        bookend_music=(
            False if bool(getattr(args, "no_bookend_music", False)) else None
        ),
        background_music=getattr(args, "background_music", None),
        video_encoder=str(getattr(args, "encoder", "libx264") or "libx264"),
        fps=args.fps,
        crf=args.crf,
        preset=args.preset,
        verify=not bool(args.no_verify),
        deep_verify=bool(args.deep_verify),
        overwrite=not bool(args.no_overwrite),
        progress_callback=_cb,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        if result.video_path:
            print(
                f"EXPLAINER VIDEO READY: {result.video_path} ({result.duration_s:.1f}s)"
            )
        else:
            print(f"EXPLAINER QA READY: {result.output_dir / 'qa_stills'}")
        print(f"  Thumbnail : {result.thumbnail_path}")
        print(f"  Captions  : {result.captions_path}")
        print(f"  YouTube   : {result.youtube_description_path}")
        print(f"  X Post    : {result.x_post_path}")
        if result.receipt_path:
            print(f"  Receipt   : {result.receipt_path}")
    if result.verification is not None and not result.verification.ok:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run explainer-video",
        description=(
            "Create 3Blue1Brown / Andrew Ng style beat-synchronized concept explainer "
            "videos with equation anatomy, historical timelines, and live ValueTracker dynamics."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_tmpl = sub.add_parser(
        "templates", help="List built-in 3B1B scene templates, palettes, and presets."
    )
    p_tmpl.add_argument("--json", action="store_true", help="Output JSON.")
    p_tmpl.set_defaults(_fn=_cmd_templates)

    p_scaf = sub.add_parser(
        "scaffold",
        help="Generate a starter explainer storyboard (and optional Python driver).",
    )
    p_scaf.add_argument(
        "--out", required=True, help="Output storyboard path (.json or .yaml)."
    )
    p_scaf.add_argument(
        "--preset",
        choices=(
            "softmax_3b1b",
            "linear_transform",
            "gradient_descent",
            "concept_starter",
        ),
        default="softmax_3b1b",
        help="Built-in pedagogical preset.",
    )
    p_scaf.add_argument("--topic", default=None, help="Custom topic title override.")
    p_scaf.add_argument(
        "--palette",
        choices=SUPPORTED_EXPLAINER_PALETTES,
        default="3b1b_classic",
        help="Board color palette.",
    )
    p_scaf.add_argument(
        "--write-script",
        action="store_true",
        help="Also write a runnable build_video.py driver next to the storyboard.",
    )
    p_scaf.add_argument("--json", action="store_true", help="Output JSON.")
    p_scaf.set_defaults(_fn=_cmd_scaffold)

    p_val = sub.add_parser(
        "validate",
        help="Validate storyboard schema, math syntax, and 1-concept-per-step pedagogy.",
    )
    p_val.add_argument(
        "--spec", required=True, help="Path to explainer storyboard JSON/YAML."
    )
    p_val.add_argument(
        "--check-latex",
        action="store_true",
        help="Verify every LaTeX expression parses cleanly in STIX mathtext without fallback.",
    )
    p_val.add_argument(
        "--check-tts",
        action="store_true",
        help="Audit caption vs normalized TTS spoken text, document language, and pronunciation hazards.",
    )
    p_val.add_argument(
        "--lang",
        default=None,
        help="Optional language code override for --check-tts audit (e.g. en-us, zh, fr).",
    )
    p_val.add_argument("--json", action="store_true", help="Output JSON.")
    p_val.set_defaults(_fn=_cmd_validate)

    p_prev = sub.add_parser(
        "preview",
        help="Fast 1-second silent visual QA stills & per-beat contact sheets.",
    )
    p_prev.add_argument(
        "--spec", required=True, help="Path to explainer storyboard JSON/YAML."
    )
    p_prev.add_argument("--out-dir", required=True, help="Output directory.")
    p_prev.add_argument(
        "--per-beat",
        action="store_true",
        help="Also capture per-beat QA stills and scene contact sheets.",
    )
    p_prev.add_argument(
        "--scenes",
        default=None,
        help="Comma-separated scene IDs or 1-based indices to preview (fast subset QA).",
    )
    p_prev.add_argument(
        "--ribbon-style",
        choices=SUPPORTED_RIBBON_STYLES,
        default=None,
        help="Override top navigation style ('auto', 'tabs', 'chapters', 'acts', 'minimal').",
    )
    p_prev.add_argument(
        "--no-ambient-motion",
        action="store_true",
        help="Disable subtle ambient studio lighting drift.",
    )
    p_prev.add_argument(
        "--reuse-voiceover", action="store_true", help="Reuse existing timeline."
    )
    p_prev.add_argument("--json", action="store_true", help="Output JSON.")
    p_prev.set_defaults(_fn=_cmd_preview)

    p_nar = sub.add_parser(
        "narrate",
        help="Synthesize beat-level narration (with incremental per-beat cache).",
    )
    p_nar.add_argument(
        "--spec", required=True, help="Path to explainer storyboard JSON/YAML."
    )
    p_nar.add_argument("--out-dir", required=True, help="Output directory.")
    p_nar.add_argument(
        "--reuse-voiceover", action="store_true", help="Reuse cached timeline/beats."
    )
    p_nar.add_argument(
        "--no-cache", action="store_true", help="Force re-synthesis of all beats."
    )
    p_nar.add_argument(
        "--silent", action="store_true", help="Generate deterministic silent track."
    )
    _add_voice_args(p_nar)
    p_nar.add_argument("--json", action="store_true", help="Output JSON.")
    p_nar.set_defaults(_fn=_cmd_narrate)

    p_ren = sub.add_parser(
        "render",
        help="Render verified 1080p MP4, captions, QA stills, and YouTube/X drafts.",
    )
    p_ren.add_argument(
        "--spec", required=True, help="Path to explainer storyboard JSON/YAML."
    )
    p_ren.add_argument("--out-dir", required=True, help="Output directory.")
    p_ren.add_argument(
        "--qa-only", action="store_true", help="Generate QA stills only (no MP4)."
    )
    p_ren.add_argument(
        "--per-beat", action="store_true", help="Generate per-beat contact sheets."
    )
    p_ren.add_argument(
        "--scenes",
        default=None,
        help="Comma-separated scene IDs or 1-based indices to filter QA still rendering.",
    )
    p_ren.add_argument(
        "--ribbon-style",
        choices=SUPPORTED_RIBBON_STYLES,
        default=None,
        help="Override top navigation style ('auto', 'tabs', 'chapters', 'acts', 'minimal').",
    )
    p_ren.add_argument(
        "--background-music",
        default=None,
        help="Optional ducked soundtrack ('documentary', 'sizzle', or path to WAV).",
    )
    p_ren.add_argument(
        "--no-ambient-motion",
        action="store_true",
        help="Disable subtle ambient studio lighting drift.",
    )
    p_ren.add_argument(
        "--show-beat-rail",
        action="store_true",
        help="Draw an optional bottom beat-progress rail (off by default).",
    )
    p_ren.add_argument(
        "--no-intro",
        action="store_true",
        help="Omit the shared animated opening title segment.",
    )
    p_ren.add_argument(
        "--no-outro",
        action="store_true",
        help="Omit the shared closing takeaways / end-screen segment.",
    )
    p_ren.add_argument(
        "--no-bookend-music",
        action="store_true",
        help="Disable background music bumpers on shared intro/outro segments.",
    )
    p_ren.add_argument(
        "--encoder",
        choices=("libx264", "videotoolbox", "auto"),
        default="libx264",
        help="H.264 encoder backend (default: libx264).",
    )
    p_ren.add_argument(
        "--reuse-voiceover", action="store_true", help="Reuse cached timeline/beats."
    )
    p_ren.add_argument(
        "--no-cache", action="store_true", help="Force fresh TTS for every beat."
    )
    p_ren.add_argument(
        "--silent", action="store_true", help="Render with deterministic silent track."
    )
    p_ren.add_argument("--fps", type=int, default=None, help="Override video FPS.")
    p_ren.add_argument(
        "--crf", type=int, default=None, help="Override H.264 CRF quality."
    )
    p_ren.add_argument("--preset", default="medium", help="FFmpeg x264 preset.")
    p_ren.add_argument(
        "--no-verify", action="store_true", help="Skip ffprobe/loudness verification."
    )
    p_ren.add_argument(
        "--deep-verify",
        action="store_true",
        help="Run deep FFmpeg quality gates (EBU R128, black/freeze/silence, A/V drift).",
    )
    p_ren.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail closed if the destination MP4 already exists.",
    )
    _add_voice_args(p_ren)
    p_ren.add_argument("--json", action="store_true", help="Output JSON.")
    p_ren.set_defaults(_fn=_cmd_render)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    fn = getattr(args, "_fn", None)
    if not callable(fn):
        parser.print_help()
        return 2
    try:
        return int(fn(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
