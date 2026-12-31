"""Headless CLI for Annolid's shared Tutorial Video Studio.

Invoked via ``annolid-run tutorial-video <subcommand> ...``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from annolid.domain.tutorial_video import (
    build_starter_tutorial_spec,
    load_tutorial_spec,
    save_tutorial_spec,
    scaffold_tutorial_spec_from_markdown,
    validate_tutorial_spec,
)
from annolid.services.tutorial_video_service import (
    generate_publish_assets,
    list_tutorial_layouts,
    list_tutorial_themes,
    render_tutorial_video,
    synthesize_tutorial_voiceover,
    verify_tutorial_video,
)


def _add_voice_override_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile",
        default=None,
        help="Saved voice profile name from ~/.annolid/voice_profiles.json.",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "pocket", "kokoro", "neutts", "gtts"),
        default=None,
        help="Override TTS engine (default: active Annolid PDF Speech setting).",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Override built-in voice ID (e.g. Pocket 'marius' or Kokoro 'af_sarah').",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Override reference voice prompt path (Pocket WAV or NeuTTS WAV/MTV/PT).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=None,
        help="Override narration speed multiplier (0.5 - 2.0).",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Override language code (e.g. en-us, ja, zh).",
    )
    parser.add_argument(
        "--no-chimes",
        action="store_true",
        help="Disable subtle transition chimes between scenes.",
    )


def _cmd_layouts(args: argparse.Namespace) -> int:
    payload = {
        "layouts": list_tutorial_layouts(),
        "themes": list_tutorial_themes(),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    print("Built-in Tutorial Scene Layouts:")
    for row in payload["layouts"]:
        print(f"  - {row['name']:22s}: {row['description']}")
    print("\nBuilt-in Studio Themes:")
    for theme in payload["themes"]:
        print(
            f"  - {theme['name']:15s} (accent={theme['accent']}, secondary={theme['highlight_secondary']})"
        )
    return 0


def _cmd_scaffold(args: argparse.Namespace) -> int:
    out_path = Path(args.out).expanduser().resolve()
    if args.from_doc:
        spec = scaffold_tutorial_spec_from_markdown(
            args.from_doc,
            title=args.title,
            brand=args.brand,
            output_filename=args.output_filename,
            max_scenes=int(args.max_scenes),
            asset_relative_to=out_path.parent,
        )
    else:
        spec = build_starter_tutorial_spec(
            title=args.title or "Annolid Step-by-Step Walkthrough",
            brand=args.brand,
            output_filename=args.output_filename,
        )

    if args.theme:
        spec.theme = str(args.theme)
    if args.fps:
        spec.fps = int(args.fps)

    written = save_tutorial_spec(spec, out_path)
    payload = {
        "ok": True,
        "spec_path": str(written),
        "title": spec.title,
        "scenes_count": len(spec.scenes),
        "scene_ids": [s.id for s in spec.scenes],
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Wrote tutorial storyboard ({len(spec.scenes)} scenes) -> {written}")
        print(f"  Scenes: {', '.join(payload['scene_ids'])}")
        print(
            f"  Next  : annolid-run tutorial-video render --spec {written} --out-dir output/videos/{written.stem}"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()
    spec = load_tutorial_spec(spec_path)
    errors = validate_tutorial_spec(
        spec,
        base_dir=spec_path.parent,
        check_assets=not bool(args.no_check_assets),
    )
    tts_audit = None
    if bool(getattr(args, "check_tts", False)):
        from annolid.services.tts_pronunciation import audit_narration_pronunciation

        items = [
            {
                "id": sc.id,
                "caption": sc.narration or sc.subtitle or sc.title,
                "tts": sc.tts,
            }
            for sc in spec.scenes
        ]
        tts_audit = audit_narration_pronunciation(
            items,
            lang=getattr(args, "lang", None) or spec.voice.lang,
            extra_pronunciations=spec.voice.extra_pronunciations or None,
            normalize=bool(spec.voice.normalize_pronunciations),
        )

    payload = {
        "ok": len(errors) == 0,
        "spec_path": str(spec_path),
        "title": spec.title,
        "scenes_count": len(spec.scenes),
        "errors": errors,
    }
    if tts_audit is not None:
        payload["tts_audit"] = tts_audit

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif errors:
        print(f"Storyboard validation FAILED ({len(errors)} error(s)):")
        for err in errors:
            print(f"  - {err}")
    else:
        print(
            f"Storyboard OK: {spec.title} ({len(spec.scenes)} scenes, "
            f"{spec.width}x{spec.height} @ {spec.fps} FPS, theme={spec.theme})"
        )
        if tts_audit is not None:
            print(
                f"TTS Audit: document_lang={tts_audit['document_lang']} "
                f"(conf={tts_audit['document_lang_confidence']:.2f}), "
                f"warnings={tts_audit['warning_count']}"
            )
            for item in tts_audit["items"]:
                print(
                    f"  [{item['id']}] ({item['words']}w, lang={item['detected_lang']})"
                )
                print(f"    caption: {item['caption']}")
                if item["spoken"] != item["caption"]:
                    print(f"    spoken : {item['spoken']}")
                for warn in item["warnings"]:
                    print(f"    [TTS TIP] {warn}")
    return 0 if not errors else 1


def _cmd_narrate(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()
    spec = load_tutorial_spec(spec_path)

    def _cb(step: int, total: int, msg: str) -> None:
        if not args.json:
            print(f"[{step}/{total}] {msg}", flush=True)

    vo = synthesize_tutorial_voiceover(
        spec,
        args.out_dir,
        base_dir=spec_path.parent,
        reuse_existing=bool(args.reuse_voiceover),
        silent=bool(args.silent),
        silent_scene_duration_s=args.silent_duration,
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        prompt_path=args.prompt,
        speed=args.speed,
        lang=args.lang,
        add_chimes=False if args.no_chimes else None,
        progress_callback=_cb,
    )
    payload = {
        "ok": True,
        "voiceover_dir": str(vo.voiceover_dir),
        "manifest_path": str(vo.manifest_path),
        "master_audio_path": str(vo.master_audio_path),
        "srt_path": str(vo.srt_path) if vo.srt_path else None,
        "total_duration_s": round(vo.total_duration_s, 2),
        "voice_description": vo.voice_description,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Voiceover ready ({vo.total_duration_s:.1f}s) [{vo.voice_description}] -> {vo.voiceover_dir}"
        )
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()

    def _cb(stage: str, step: int, total: int, msg: str) -> None:
        if not args.json:
            print(f"[{stage} {step}/{total}] {msg}", flush=True)

    result = render_tutorial_video(
        spec_path,
        args.out_dir,
        reuse_voiceover=bool(args.reuse_voiceover),
        silent=bool(args.silent),
        silent_scene_duration_s=args.silent_duration,
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        prompt_path=args.prompt,
        speed=args.speed,
        lang=args.lang,
        add_chimes=False if args.no_chimes else None,
        verify=not bool(args.skip_verify),
        deep_verify=bool(args.deep_verify),
        overwrite=not bool(args.no_overwrite),
        write_publish_copy=not bool(args.no_publish),
        progress_callback=_cb,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"VIDEO READY: {result.video_path} "
            f"({result.size_bytes / (1024.0 * 1024.0):.2f} MB, {result.duration_s:.1f}s)"
        )
        print(f"  Thumbnail : {result.thumbnail_path}")
        if result.captions_path:
            print(f"  Captions  : {result.captions_path}")
        print(
            f"  QA Stills : {len(result.qa_stills)} saved in {result.output_dir / 'qa_stills'}"
        )
        if result.youtube_description_path:
            print(f"  YouTube   : {result.youtube_description_path}")
        if result.x_post_path:
            print(f"  X Post    : {result.x_post_path}")
        if result.receipt_path:
            print(f"  Receipt   : {result.receipt_path}")
        if result.verification:
            v = result.verification
            status = "PASS" if v.ok else f"FAIL ({'; '.join(v.errors)})"
            vol = (
                f", mean={v.mean_volume_db:.1f} dB, max={v.max_volume_db:.1f} dB"
                if v.mean_volume_db is not None and v.max_volume_db is not None
                else ""
            )
            print(
                f"  Verify    : {status} ({v.video_codec} {v.width}x{v.height} @ {v.fps:.1f} fps, "
                f"{v.audio_codec} {v.sample_rate} Hz{vol})"
            )
    if result.verification is not None and not result.verification.ok:
        return 1
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_tutorial_video(
        args.video,
        quality_profile=args.quality_profile,
        deep_checks=bool(args.deep) or bool(args.quality_profile),
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        status = "PASS" if report.ok else "FAIL"
        score_str = (
            f" [score {report.quality_score}/100, profile={report.quality_profile}]"
            if report.quality_score is not None
            else ""
        )
        print(f"Verification {status}{score_str}: {report.video_path}")
        print(
            f"  Video   : {report.video_codec} {report.width}x{report.height} "
            f"({report.pix_fmt}) @ {report.fps:.2f} FPS"
        )
        print(
            f"  Audio   : {report.audio_codec} {report.sample_rate} Hz, "
            f"{report.channels} ch"
        )
        print(
            f"  File    : {report.duration_s:.2f}s, "
            f"{report.size_bytes / (1024.0 * 1024.0):.2f} MB"
        )
        if report.integrated_lufs is not None:
            print(
                f"  EBU R128: I={report.integrated_lufs:.1f} LUFS, "
                f"LRA={report.loudness_range_lu} LU, TP={report.true_peak_dbtp} dBTP"
            )
        if report.mean_volume_db is not None or report.max_volume_db is not None:
            print(
                f"  Loudness: mean={report.mean_volume_db} dB, max={report.max_volume_db} dB "
                f"(clipping_warning={report.clipping_warning})"
            )
        for gate in report.gates:
            print(
                f"  Gate [{gate['status'].upper():4s}] {gate['name']}: {gate['detail']}"
            )
        for warn in report.warnings:
            print(f"  Warning : {warn}")
        for err in report.errors:
            print(f"  Error   : {err}")
    return 0 if report.ok else 1


def _cmd_publish(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).expanduser().resolve()
    spec = load_tutorial_spec(spec_path)
    out_root = Path(args.out_dir).expanduser().resolve()

    manifest_path = (
        Path(args.manifest).expanduser().resolve()
        if args.manifest
        else (out_root / "voiceover" / "voiceover_manifest.json")
    )
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        timings = [
            (float(c["start_s"]), float(c["end_s"]))
            for c in manifest.get("clips") or []
        ]
        voice_desc = str(manifest.get("description") or "")
    else:
        cursor = 0.0
        timings = []
        for sc in spec.scenes:
            dur = float(sc.duration_s) if sc.duration_s else 8.0
            timings.append((cursor, cursor + dur))
            cursor += dur
        voice_desc = ""

    pub = generate_publish_assets(
        spec,
        timings,
        out_root,
        voice_description=voice_desc,
        spec_filename=spec_path.name,
    )
    payload = {
        "ok": True,
        "youtube_description_path": str(pub.youtube_description_path),
        "x_post_path": str(pub.x_post_path),
        "readme_path": str(pub.readme_path),
        "chapters": pub.chapters,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"Wrote YouTube copy : {pub.youtube_description_path}")
        print(f"Wrote X post copy  : {pub.x_post_path}")
        print(f"Wrote README       : {pub.readme_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run tutorial-video",
        description=(
            "Create narrated 1080p step-by-step tutorial videos from declarative JSON/YAML "
            "storyboards or Markdown docs using Annolid's shared Voice Service."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_layouts = sub.add_parser(
        "layouts",
        help="List built-in studio scene layouts and color themes.",
    )
    p_layouts.add_argument("--json", action="store_true", help="Output JSON.")
    p_layouts.set_defaults(_fn=_cmd_layouts)

    p_scaffold = sub.add_parser(
        "scaffold",
        help="Generate a starter storyboard or scaffold one from a Markdown tutorial.",
    )
    p_scaffold.add_argument(
        "--out",
        required=True,
        help="Output storyboard path (.json or .yaml).",
    )
    p_scaffold.add_argument(
        "--from-doc",
        default=None,
        help="Optional Markdown tutorial path to parse into scenes, images, and code blocks.",
    )
    p_scaffold.add_argument("--title", default=None, help="Tutorial title override.")
    p_scaffold.add_argument(
        "--brand", default="Annolid Tutorial", help="Header brand watermark."
    )
    p_scaffold.add_argument(
        "--output-filename",
        default=None,
        help="Target MP4 filename (default: derived from title).",
    )
    p_scaffold.add_argument(
        "--theme",
        choices=("annolid_teal", "slate_indigo", "dark_studio"),
        default=None,
        help="Studio color theme.",
    )
    p_scaffold.add_argument("--fps", type=int, default=None, help="Video FPS.")
    p_scaffold.add_argument(
        "--max-scenes",
        type=int,
        default=8,
        help="Maximum scenes to extract when scaffolding from Markdown.",
    )
    p_scaffold.add_argument("--json", action="store_true", help="Output JSON.")
    p_scaffold.set_defaults(_fn=_cmd_scaffold)

    p_val = sub.add_parser(
        "validate",
        help="Validate storyboard schema, spotlight coordinates, and referenced media files.",
    )
    p_val.add_argument("--spec", required=True, help="Path to storyboard JSON/YAML.")
    p_val.add_argument(
        "--no-check-assets",
        action="store_true",
        help="Validate schema only without checking whether media files exist on disk.",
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

    p_nar = sub.add_parser(
        "narrate",
        help="Synthesize per-scene narration WAVs, master_audio.wav, and captions.srt only.",
    )
    p_nar.add_argument("--spec", required=True, help="Path to storyboard JSON/YAML.")
    p_nar.add_argument("--out-dir", required=True, help="Tutorial output directory.")
    p_nar.add_argument(
        "--reuse-voiceover",
        action="store_true",
        help="Reuse existing voiceover/voiceover_manifest.json if present.",
    )
    p_nar.add_argument(
        "--silent",
        action="store_true",
        help="Generate deterministic silent stereo WAV + SRT without TTS.",
    )
    p_nar.add_argument(
        "--silent-duration",
        type=float,
        default=None,
        help="Fixed per-scene duration in seconds when --silent is enabled.",
    )
    _add_voice_override_args(p_nar)
    p_nar.add_argument("--json", action="store_true", help="Output JSON.")
    p_nar.set_defaults(_fn=_cmd_narrate)

    p_ren = sub.add_parser(
        "render",
        help="Run the full tutorial video workflow: voiceover + 1080p MP4 + thumbnail + QA stills + verify + publish copy.",
    )
    p_ren.add_argument("--spec", required=True, help="Path to storyboard JSON/YAML.")
    p_ren.add_argument("--out-dir", required=True, help="Output bundle directory.")
    p_ren.add_argument(
        "--reuse-voiceover",
        action="store_true",
        help="Skip TTS and reuse existing voiceover/voiceover_manifest.json (fast re-render after layout tweaks).",
    )
    p_ren.add_argument(
        "--silent",
        action="store_true",
        help="Render with deterministic silent stereo audio (fast layout dry-run without TTS).",
    )
    p_ren.add_argument(
        "--silent-duration",
        type=float,
        default=None,
        help="Fixed per-scene duration in seconds when --silent is enabled.",
    )
    p_ren.add_argument(
        "--skip-verify",
        "--no-verify",
        dest="skip_verify",
        action="store_true",
        help="Skip ffprobe and audio loudness verification after rendering.",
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
    p_ren.add_argument(
        "--no-publish",
        action="store_true",
        help="Skip generating youtube_description.txt, x_post.txt, and README.txt.",
    )
    _add_voice_override_args(p_ren)
    p_ren.add_argument("--json", action="store_true", help="Output JSON.")
    p_ren.set_defaults(_fn=_cmd_render)

    p_ver = sub.add_parser(
        "verify",
        help="Inspect rendered MP4 streams with ffprobe and measure audio loudness / quality gates.",
    )
    p_ver.add_argument("--video", required=True, help="Path to rendered .mp4 video.")
    p_ver.add_argument(
        "--deep",
        action="store_true",
        help="Run deep quality gates (EBU R128, blackdetect, freezedetect, silencedetect, A/V drift).",
    )
    p_ver.add_argument(
        "--quality-profile",
        default=None,
        help="Optional quality profile (youtube_standard, dark_lecture, shorts_social, cinema, silent_preview).",
    )
    p_ver.add_argument("--json", action="store_true", help="Output JSON.")
    p_ver.set_defaults(_fn=_cmd_verify)

    p_pub = sub.add_parser(
        "publish",
        help="Generate YouTube description/chapters, X post options, and README from storyboard + manifest.",
    )
    p_pub.add_argument("--spec", required=True, help="Path to storyboard JSON/YAML.")
    p_pub.add_argument("--out-dir", required=True, help="Output directory.")
    p_pub.add_argument(
        "--manifest",
        default=None,
        help="Optional explicit path to voiceover_manifest.json.",
    )
    p_pub.add_argument("--json", action="store_true", help="Output JSON.")
    p_pub.set_defaults(_fn=_cmd_publish)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    fn = getattr(args, "_fn", None)
    if callable(fn):
        return int(fn(args))
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
