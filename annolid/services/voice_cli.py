"""Headless CLI for Annolid's shared Voice, TTS, Narration, and Profile Sharing features.

Invoked via ``annolid-run voice <subcommand> ...``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from annolid.services.voice_service import (
    DEFAULT_TEST_SAMPLE_TEXT,
    download_neutts_voice_pack,
    export_speech_audio,
    list_neutts_voices,
    load_narration_script,
    narrate_scenes,
    resolve_voice_settings,
    speak_text,
    voice_status_summary,
)
from annolid.utils.tts_settings import (
    apply_voice_profile,
    delete_voice_profile,
    describe_tts_settings,
    export_voice_profile_bundle,
    import_voice_profile_bundle,
    list_voice_profiles,
    save_voice_profile,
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
        help="Override built-in voice ID (e.g. Pocket 'alba'/'marius', Kokoro 'af_sarah', or NeuTTS 'arthur'/'emily').",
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
        help="Override playback speed multiplier (0.5 - 2.0).",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Override language code (e.g. en-us, ja, zh).",
    )


def _cmd_status(args: argparse.Namespace) -> int:
    summary = voice_status_summary()
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print(f"Active Voice : {summary['active_summary']}")
    settings = summary["settings"]
    print(f"Engine       : {settings.get('engine')}")
    if settings.get("pocket_prompt_path"):
        print(f"Pocket Prompt: {settings.get('pocket_prompt_path')}")
    if settings.get("neutts_ref_audio_path"):
        print(f"NeuTTS Ref   : {settings.get('neutts_ref_audio_path')}")

    warnings = summary.get("warnings") or []
    for warn in warnings:
        print(f"Warning      : {warn}")

    print("\nBackends:")
    for key, info in (summary.get("engines") or {}).items():
        status_txt = (
            "ready"
            if info.get("available")
            else f"missing ({info.get('install_hint')})"
        )
        print(f"  - {key:10s}: {status_txt}")

    profiles = summary.get("profiles") or {}
    if profiles:
        print(f"\nSaved Voice Profiles ({len(profiles)}):")
        for name, meta in profiles.items():
            desc = f" — {meta['description']}" if meta.get("description") else ""
            print(f"  - {name}: {meta['summary']}{desc}")
    else:
        print(
            "\nSaved Voice Profiles: (none yet — save with `annolid-run voice profile save <name>`)"
        )
    return 0


def _cmd_speak(args: argparse.Namespace) -> int:
    text = str(args.text or "").strip()
    if args.file:
        text = Path(args.file).expanduser().read_text(encoding="utf-8").strip()
    if not text:
        if args.test:
            text = DEFAULT_TEST_SAMPLE_TEXT
        else:
            raise SystemExit("Provide text, --file <path>, or --test.")

    common_kwargs = {
        "profile": args.profile,
        "engine": args.engine,
        "voice": args.voice,
        "prompt_path": args.prompt,
        "speed": args.speed,
        "lang": args.lang,
    }

    if args.out:
        res = export_speech_audio(text, args.out, **common_kwargs)
        if args.play:
            from annolid.utils.audio_playback import play_audio_buffer

            play_audio_buffer(res.samples, res.sample_rate, blocking=True)
    else:
        res = speak_text(text, blocking=True, **common_kwargs)

    payload = {
        "ok": True,
        "duration_s": round(res.duration_s, 3),
        "sample_rate": res.sample_rate,
        "chunks": res.chunks_count,
        "voice_summary": describe_tts_settings(res.settings_used),
        "output_path": str(res.output_path) if res.output_path else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        where = f" -> {res.output_path}" if res.output_path else " (played aloud)"
        print(
            f"Synthesized {res.duration_s:.2f}s @ {res.sample_rate} Hz "
            f"[{payload['voice_summary']}]{where}"
        )
    return 0


def _cmd_narrate(args: argparse.Namespace) -> int:
    scenes = load_narration_script(args.script)
    if not scenes:
        raise SystemExit(f"No narration scenes found in: {args.script}")

    def _on_progress(step: int, total: int, message: str) -> None:
        if not args.json:
            print(f"[{step}/{total}] {message}", flush=True)

    result = narrate_scenes(
        scenes,
        args.out_dir,
        profile=args.profile,
        engine=args.engine,
        voice=args.voice,
        prompt_path=args.prompt,
        speed=args.speed,
        lang=args.lang,
        sentence_pause_s=float(args.sentence_pause),
        write_master_wav=not bool(args.no_master),
        write_srt=not bool(args.no_srt),
        add_chimes=bool(args.chimes),
        progress_callback=_on_progress,
    )

    payload = {
        "ok": True,
        "output_dir": str(result.output_dir),
        "clips_count": len(result.clips),
        "total_duration_s": result.total_duration_s,
        "voice_summary": describe_tts_settings(result.settings_used),
        "manifest_path": str(result.manifest_path),
        "master_audio_path": str(result.master_audio_path)
        if result.master_audio_path
        else None,
        "srt_path": str(result.srt_path) if result.srt_path else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(
            f"Generated {len(result.clips)} narration clips ({result.total_duration_s:.2f}s) "
            f"in {result.output_dir}"
        )
        print(f"  Manifest: {result.manifest_path}")
        if result.master_audio_path:
            print(f"  Master  : {result.master_audio_path}")
        if result.srt_path:
            print(f"  SRT     : {result.srt_path}")
    return 0


def _cmd_profile_list(args: argparse.Namespace) -> int:
    profiles = list_voice_profiles()
    if args.json:
        print(json.dumps(profiles, indent=2, ensure_ascii=False))
        return 0
    if not profiles:
        print("No saved voice profiles found.")
        return 0
    for name, entry in profiles.items():
        summary = describe_tts_settings(entry["settings"])
        desc = f" — {entry['description']}" if entry.get("description") else ""
        print(f"{name}: {summary}{desc}")
    return 0


def _cmd_profile_save(args: argparse.Namespace) -> int:
    resolved = resolve_voice_settings(
        profile=args.from_profile,
        engine=args.engine,
        voice=args.voice,
        prompt_path=args.prompt,
        speed=args.speed,
        lang=args.lang,
        fallback_on_missing_prompt=False,
    )
    saved = save_voice_profile(
        args.name,
        resolved,
        description=str(args.description or "").strip(),
    )
    if args.activate:
        apply_voice_profile(saved["name"])
    print(
        f"Saved voice profile '{saved['name']}': {describe_tts_settings(saved['settings'])}"
    )
    return 0


def _cmd_profile_use(args: argparse.Namespace) -> int:
    active = apply_voice_profile(args.name)
    print(f"Activated voice profile '{args.name}': {describe_tts_settings(active)}")
    return 0


def _cmd_profile_delete(args: argparse.Namespace) -> int:
    removed = delete_voice_profile(args.name)
    if not removed:
        raise SystemExit(f"Voice profile not found: {args.name}")
    print(f"Deleted voice profile '{args.name}'.")
    return 0


def _cmd_profile_export(args: argparse.Namespace) -> int:
    out_path = export_voice_profile_bundle(
        args.name,
        args.output,
        include_prompt_audio=not bool(args.no_audio),
    )
    print(f"Exported shareable voice bundle -> {out_path}")
    return 0


def _cmd_profile_import(args: argparse.Namespace) -> int:
    imported = import_voice_profile_bundle(
        args.bundle,
        profile_name=args.name,
        activate=bool(args.activate),
    )
    status = " and activated" if args.activate else ""
    print(
        f"Imported{status} voice profile '{imported['name']}': "
        f"{describe_tts_settings(imported['settings'])}"
    )
    return 0


def _cmd_neutts_voices(args: argparse.Namespace) -> int:
    voices = list_neutts_voices(model=args.model, language=str(args.lang or ""))
    if args.json:
        print(
            json.dumps(
                {"model": args.model or "default", "voices": voices},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    if not voices:
        print("No matching NeuTTS voices found.")
        return 0
    for item in voices:
        status = "ready" if item.get("downloaded") else "downloadable"
        accent = f", {item['accent']}" if item.get("accent") else ""
        print(
            f"  - {item['id']:10s} | {item['language_name']:10s} | "
            f"{item.get('gender', '') or '-':6s}{accent} [{status}]"
        )
    return 0


def _cmd_download_voice(args: argparse.Namespace) -> int:
    def _progress(msg: str) -> None:
        if not args.json:
            print(msg, flush=True)

    result = download_neutts_voice_pack(
        str(args.voice or ""),
        model=args.model,
        language=str(args.lang or ""),
        auto_install=not bool(args.no_auto_install),
        activate=bool(args.activate),
        progress_callback=_progress,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result.get("message", "NeuTTS voice ready."))
        if result.get("ref_audio_path"):
            print(f"  Ref audio: {result['ref_audio_path']}")
        if result.get("activated"):
            print("  Activated as Annolid's default voice.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run voice",
        description=(
            "Unified Annolid voice synthesis, multi-scene narration, and shareable "
            "voice profiles (Pocket/Kyutai, Kokoro, NeuTTS, gTTS)."
        ),
    )
    sub = parser.add_subparsers(dest="voice_cmd", required=True)

    p_status = sub.add_parser(
        "status",
        help="Show active Annolid voice settings, backends, and saved profiles.",
    )
    p_status.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_status.set_defaults(_handler=_cmd_status)

    p_nv = sub.add_parser(
        "neutts-voices",
        help="List built-in and downloadable NeuTTS voices across supported languages.",
    )
    p_nv.add_argument(
        "--model",
        default=None,
        help="NeuTTS model ID (e.g. neutts-mini, neutts-2e, neuphonic/neutts-air-q4-gguf).",
    )
    p_nv.add_argument(
        "--lang",
        default="",
        help="Filter by language code (en, fr, de, es, it, pt, ja, ko, zh).",
    )
    p_nv.add_argument("--json", action="store_true", help="Emit JSON list.")
    p_nv.set_defaults(_handler=_cmd_neutts_voices)

    p_dl = sub.add_parser(
        "download-voice",
        help="Auto-install neutts if missing and download/prepare a NeuTTS model & voice.",
    )
    p_dl.add_argument(
        "voice",
        nargs="?",
        default="",
        help="Optional voice ID (e.g. arthur, nora, camille, haruka, wei, emily, dave).",
    )
    p_dl.add_argument(
        "--model",
        default=None,
        help="NeuTTS model ID (default: active setting or neutts-mini).",
    )
    p_dl.add_argument(
        "--lang",
        default="",
        help="Target language code (en, fr, de, es, it, pt, ja, ko, zh).",
    )
    p_dl.add_argument(
        "--no-auto-install",
        action="store_true",
        help="Fail instead of auto-installing the neutts Python package if missing.",
    )
    p_dl.add_argument(
        "--activate",
        action="store_true",
        help="Activate NeuTTS with the downloaded voice as Annolid's default engine.",
    )
    p_dl.add_argument("--json", action="store_true", help="Emit JSON status.")
    p_dl.set_defaults(_handler=_cmd_download_voice)

    p_speak = sub.add_parser(
        "speak", help="Synthesize text to an audio file (.wav/.mp3/.m4a) or play aloud."
    )
    p_speak.add_argument("text", nargs="?", default="", help="Text to speak.")
    p_speak.add_argument(
        "--file", default=None, help="Read text from a UTF-8 text/Markdown file."
    )
    p_speak.add_argument(
        "--test", action="store_true", help="Use a short built-in test sentence."
    )
    p_speak.add_argument(
        "--out",
        default=None,
        help="Write audio file (.wav native; .mp3/.m4a/.flac/.ogg via ffmpeg).",
    )
    p_speak.add_argument(
        "--play",
        action="store_true",
        help="Play synthesized speech aloud (default when --out is omitted).",
    )
    _add_voice_override_args(p_speak)
    p_speak.add_argument("--json", action="store_true", help="Emit JSON result.")
    p_speak.set_defaults(_handler=_cmd_speak)

    p_narrate = sub.add_parser(
        "narrate",
        help="Batch-synthesize multi-scene voiceovers (.wav + master_audio.wav + captions.srt) from JSON/Markdown/text.",
    )
    p_narrate.add_argument(
        "--script",
        required=True,
        help="Path to .json (list/scenes), .md (## Scene sections), or .txt (paragraphs).",
    )
    p_narrate.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for per-scene WAVs, manifest JSON, master WAV, and SRT.",
    )
    p_narrate.add_argument(
        "--sentence-pause",
        type=float,
        default=0.22,
        help="Pause in seconds inserted between sentences inside a scene (default: 0.22).",
    )
    p_narrate.add_argument(
        "--no-master", action="store_true", help="Skip stereo master_audio.wav."
    )
    p_narrate.add_argument(
        "--no-srt", action="store_true", help="Skip captions.srt generation."
    )
    p_narrate.add_argument(
        "--chimes",
        action="store_true",
        help="Add subtle transition chimes between scenes in master_audio.wav.",
    )
    _add_voice_override_args(p_narrate)
    p_narrate.add_argument("--json", action="store_true", help="Emit JSON result.")
    p_narrate.set_defaults(_handler=_cmd_narrate)

    p_prof = sub.add_parser(
        "profile",
        help="Manage and share portable voice profiles (save, use, export .zip/.json, import).",
    )
    prof_sub = p_prof.add_subparsers(dest="profile_cmd", required=True)

    pl = prof_sub.add_parser("list", help="List saved voice profiles.")
    pl.add_argument("--json", action="store_true", help="Emit JSON.")
    pl.set_defaults(_handler=_cmd_profile_list)

    ps = prof_sub.add_parser(
        "save", help="Save current (or overridden) settings as a named profile."
    )
    ps.add_argument("name", help="Profile name (e.g. lab-narrator).")
    ps.add_argument("--description", default="", help="Optional short description.")
    ps.add_argument(
        "--from-profile", default=None, help="Base settings on an existing profile."
    )
    ps.add_argument(
        "--engine",
        choices=("auto", "pocket", "kokoro", "neutts", "gtts"),
        default=None,
    )
    ps.add_argument("--voice", default=None)
    ps.add_argument("--prompt", default=None)
    ps.add_argument("--speed", type=float, default=None)
    ps.add_argument("--lang", default=None)
    ps.add_argument(
        "--activate", action="store_true", help="Also set this profile as active."
    )
    ps.set_defaults(_handler=_cmd_profile_save)

    pu = prof_sub.add_parser(
        "use", help="Activate a saved voice profile as Annolid's default voice."
    )
    pu.add_argument("name", help="Profile name.")
    pu.set_defaults(_handler=_cmd_profile_use)

    pd = prof_sub.add_parser("delete", help="Delete a saved voice profile.")
    pd.add_argument("name", help="Profile name.")
    pd.set_defaults(_handler=_cmd_profile_delete)

    pe = prof_sub.add_parser(
        "export",
        help="Export a shareable .zip bundle (with prompt WAV included) or portable .json.",
    )
    pe.add_argument("name", help="Saved profile name to export.")
    pe.add_argument("output", help="Destination path (.zip recommended, or .json).")
    pe.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not bundle local prompt WAV audio files inside a .zip export.",
    )
    pe.set_defaults(_handler=_cmd_profile_export)

    pi = prof_sub.add_parser(
        "import",
        help="Import a shared .zip or .json voice profile bundle into Annolid.",
    )
    pi.add_argument("bundle", help="Path to shared .zip or .json voice bundle.")
    pi.add_argument("--name", default=None, help="Optional local name override.")
    pi.add_argument(
        "--activate", action="store_true", help="Immediately activate after import."
    )
    pi.set_defaults(_handler=_cmd_profile_import)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    handler = getattr(args, "_handler", None)
    if not callable(handler):
        parser.print_help()
        return 0
    return int(handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
