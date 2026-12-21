"""Headless CLI for Annolid's Guardrailed Video Post-Production & Repurposing Studio.

Invoked via ``annolid-run video-studio <subcommand> ...``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from annolid.domain.video_production import (
    PLATFORM_PRESETS,
    QUALITY_PROFILES,
    SUPPORTED_CAPTION_STYLES,
    SUPPORTED_FRAMING_MODES,
    list_platform_presets,
    list_quality_profiles,
)
from annolid.services.video_postprocess import (
    burn_captions,
    merge_videos,
    repurpose_chapters,
    repurpose_video,
    trim_silence,
)
from annolid.services.video_quality import (
    approve_video_receipt,
    run_video_quality_gates,
    verify_video_receipt,
)


def _cmd_presets(args: argparse.Namespace) -> int:
    payload = {
        "ok": True,
        "platforms": list_platform_presets(),
        "quality_profiles": list_quality_profiles(),
        "framing_modes": list(SUPPORTED_FRAMING_MODES),
        "caption_styles": list(SUPPORTED_CAPTION_STYLES),
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    print("Platform Delivery Presets:")
    for p in payload["platforms"]:
        max_d = f", max={p['max_duration_s']:.0f}s" if p["max_duration_s"] else ""
        print(
            f"  - {p['name']:18s} {p['width']}x{p['height']} ({p['aspect']}{max_d}, "
            f"{p['target_lufs']:.0f} LUFS) — {p['description']}"
        )
    print("\nQuality Gate Profiles:")
    for q in payload["quality_profiles"]:
        print(
            f"  - {q['name']:18s} target={q['target_lufs']:.0f} LUFS — {q['description']}"
        )
    print("\nFraming Modes :", ", ".join(payload["framing_modes"]))
    print("Caption Styles:", ", ".join(payload["caption_styles"]))
    return 0


def _cmd_qc(args: argparse.Namespace) -> int:
    report = run_video_quality_gates(args.video, profile=args.quality_profile)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        status = "PASS" if report.ok else "FAIL"
        print(
            f"Quality Gates {status} [{report.quality_score}/100, profile={report.profile}]: "
            f"{report.video_path}"
        )
        print(
            f"  Stream  : {report.video_codec} {report.width}x{report.height} "
            f"({report.pix_fmt}) @ {report.fps:.2f} fps, {report.duration_s:.2f}s"
        )
        if report.audio_codec:
            print(
                f"  Audio   : {report.audio_codec} {report.sample_rate} Hz, "
                f"{report.channels} ch, I={report.integrated_lufs} LUFS, "
                f"LRA={report.loudness_range_lu} LU, TP={report.true_peak_dbtp} dBTP"
            )
        for gate in report.gates:
            print(f"  [{gate.status.upper():7s}] {gate.name:18s}: {gate.detail}")
        for warn in report.warnings:
            print(f"  [WARN   ] {warn}")
        for rec in report.recommendations:
            print(f"  [TIP    ] {rec}")
        for err in report.errors:
            print(f"  [ERROR  ] {err}")
    if not report.ok:
        return 1
    if args.strict and report.warnings:
        return 1
    return 0


def _cmd_repurpose(args: argparse.Namespace) -> int:
    res = repurpose_video(
        args.video,
        args.out,
        platform=args.platform,
        framing=args.framing,
        start_s=float(args.start_s or 0.0),
        end_s=float(args.end_s) if args.end_s is not None else None,
        enforce_max_duration=not bool(args.no_duration_cap),
        captions_srt_path=args.captions,
        burn_captions=bool(args.burn_captions),
        caption_style=args.caption_style,
        title_banner=str(args.title_banner or ""),
        fps=int(args.fps) if args.fps is not None else None,
        crf=int(args.crf),
        encode_preset=str(args.preset),
        save_safe_area_preview=not bool(args.no_preview),
        overwrite=bool(args.overwrite),
        verify=not bool(args.no_verify),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"REPURPOSED ({res['platform']}, {res['width']}x{res['height']}, "
            f"{res['duration_s']:.1f}s): {res['output_path']}"
        )
        if res.get("safe_area_preview_path"):
            print(f"  Safe-Area QA : {res['safe_area_preview_path']}")
        print(f"  Receipt      : {res['receipt_path']}")
        for note in res.get("guardrail_notes") or ():
            print(f"  Guardrail    : {note}")
    return 0 if res.get("ok", True) else 1


def _cmd_repurpose_chapters(args: argparse.Namespace) -> int:
    scene_ids = [s.strip() for s in (args.scenes or "").split(",") if s.strip()]
    res = repurpose_chapters(
        args.bundle_dir,
        output_dir=args.out_dir,
        video_path=args.video,
        platform=args.platform,
        framing=args.framing,
        scene_ids=scene_ids,
        max_clips=int(args.max_clips),
        burn_captions=not bool(args.no_burn_captions),
        caption_style=args.caption_style,
        include_title_banner=not bool(args.no_title_banner),
        overwrite=bool(args.overwrite),
        verify=not bool(args.no_verify),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"REPURPOSED {res['clips_count']} CHAPTER(S) ({res['platform']}) -> {res['output_dir']}"
        )
        print(f"  Manifest : {res['manifest_path']}")
        for clip in res.get("clips") or ():
            print(
                f"  - {clip['scene_id']}: {clip['output_path']} ({clip['duration_s']:.1f}s)"
            )
    return 0 if res.get("ok", True) else 1


def _cmd_burn_captions(args: argparse.Namespace) -> int:
    res = burn_captions(
        args.video,
        args.captions,
        args.out,
        platform=args.platform,
        style=args.caption_style,
        renderer=args.renderer,
        crf=int(args.crf),
        encode_preset=str(args.preset),
        overwrite=bool(args.overwrite),
        verify=not bool(args.no_verify),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"BURNED {res['cues_count']} CAPTION(S) [{res['renderer']}]: {res['output_path']}"
        )
        print(f"  ASS Sidecar : {res['captions_ass_path']}")
        print(f"  Receipt     : {res['receipt_path']}")
    return 0 if res.get("ok", True) else 1


def _cmd_trim_silence(args: argparse.Namespace) -> int:
    res = trim_silence(
        args.video,
        args.out,
        noise_db=float(args.noise_db),
        min_silence_s=float(args.min_silence_s),
        pad_s=float(args.pad_s),
        dry_run=bool(args.dry_run),
        crf=int(args.crf),
        encode_preset=str(args.preset),
        overwrite=bool(args.overwrite),
        verify=not bool(args.no_verify),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        if res.get("dry_run"):
            print(
                f"SILENCE SCAN (dry-run): {len(res['silences'])} span(s), "
                f"est. removable={res['estimated_removed_s']:.2f}s "
                f"({res['duration_s']:.2f}s -> {res['estimated_output_duration_s']:.2f}s)"
            )
        else:
            print(
                f"TRIMMED SILENCE: {res['output_path']} "
                f"({res['source_duration_s']:.2f}s -> {res['output_duration_s']:.2f}s, "
                f"removed {res['removed_s']:.2f}s)"
            )
            print(f"  Receipt : {res['receipt_path']}")
    return 0 if res.get("ok", True) else 1


def _cmd_merge(args: argparse.Namespace) -> int:
    res = merge_videos(
        args.inputs,
        args.out,
        width=int(args.width) if args.width is not None else None,
        height=int(args.height) if args.height is not None else None,
        fps=float(args.fps) if args.fps is not None else None,
        transition=args.transition,
        transition_s=float(args.transition_s),
        crf=int(args.crf),
        encode_preset=str(args.preset),
        overwrite=bool(args.overwrite),
        verify=not bool(args.no_verify),
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"MERGED {res['clips_merged']} CLIP(S) ({res['width']}x{res['height']} "
            f"@ {res['fps']} fps, transition={res['transition']}): {res['output_path']}"
        )
        print(f"  Receipt : {res['receipt_path']}")
        for note in res.get("guardrail_notes") or ():
            print(f"  Guardrail: {note}")
    return 0 if res.get("ok", True) else 1


def _cmd_receipt_verify(args: argparse.Namespace) -> int:
    res = verify_video_receipt(args.receipt, check_inputs=bool(args.check_inputs))
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = "OK" if res["ok"] else "MISMATCH"
        review = res.get("human_review") or {}
        print(
            f"Receipt {status} (id={res.get('receipt_id', '')}, "
            f"outputs_verified={res.get('verified_outputs_count', 0)}, "
            f"human_review={review.get('status', 'pending')}, "
            f"ready_to_publish={res.get('ready_to_publish', False)}): {res['receipt_path']}"
        )
        for mismatch in res.get("mismatches") or ():
            print(
                f"  [MISMATCH] {mismatch['group']}/{mismatch['role']} "
                f"({mismatch['path']}): {mismatch['reason']}"
            )
    return 0 if res.get("ok", False) else 1


def _cmd_receipt_approve(args: argparse.Namespace) -> int:
    res = approve_video_receipt(
        args.receipt,
        reviewer=args.reviewer,
        notes=args.notes,
        status=args.status,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        hr = res["human_review"]
        print(
            f"Receipt updated: status={hr['status']}, reviewer={hr['reviewed_by']} "
            f"-> {res['receipt_path']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annolid-run video-studio",
        description=(
            "Guardrailed local video post-production, FFmpeg quality gates, "
            "verifiable video receipts, multi-platform repurposing, safe-area captions, "
            "silence trimming, and clip merging."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_pre = sub.add_parser(
        "presets",
        help="List platform delivery presets, safe areas, quality profiles, and caption styles.",
    )
    p_pre.add_argument("--json", action="store_true", help="Output JSON.")
    p_pre.set_defaults(_fn=_cmd_presets)

    p_qc = sub.add_parser(
        "qc",
        help="Run deep FFmpeg quality gates (EBU R128 loudness, black/freeze/silence, A/V drift).",
    )
    p_qc.add_argument("--video", required=True, help="Path to video file.")
    p_qc.add_argument(
        "--quality-profile",
        choices=sorted(QUALITY_PROFILES),
        default="youtube_standard",
        help="Quality gate profile.",
    )
    p_qc.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any quality warnings are raised.",
    )
    p_qc.add_argument("--json", action="store_true", help="Output JSON.")
    p_qc.set_defaults(_fn=_cmd_qc)

    p_rep = sub.add_parser(
        "repurpose",
        help="Repurpose a video or time slice for Shorts, TikTok, Reels, Square, or 1080p.",
    )
    p_rep.add_argument("--video", required=True, help="Source video path.")
    p_rep.add_argument("--out", required=True, help="Destination MP4 path.")
    p_rep.add_argument(
        "--platform",
        choices=sorted(PLATFORM_PRESETS),
        default="youtube_shorts",
        help="Target delivery platform preset.",
    )
    p_rep.add_argument(
        "--framing",
        choices=SUPPORTED_FRAMING_MODES,
        default=None,
        help="Reframing strategy (default: platform preset default).",
    )
    p_rep.add_argument(
        "--start-s", type=float, default=0.0, help="Start time in seconds."
    )
    p_rep.add_argument("--end-s", type=float, default=None, help="End time in seconds.")
    p_rep.add_argument(
        "--no-duration-cap",
        action="store_true",
        help="Do not clamp clip length to platform max duration.",
    )
    p_rep.add_argument(
        "--captions", default=None, help="Optional source .srt captions path."
    )
    p_rep.add_argument(
        "--burn-captions",
        action="store_true",
        help="Burn timed captions directly into the platform safe area.",
    )
    p_rep.add_argument(
        "--caption-style",
        choices=SUPPORTED_CAPTION_STYLES,
        default="pill",
        help="Caption visual style.",
    )
    p_rep.add_argument(
        "--title-banner",
        default="",
        help="Optional compact top title pill inside platform safe area.",
    )
    p_rep.add_argument("--fps", type=int, default=None, help="Override output FPS.")
    p_rep.add_argument("--crf", type=int, default=19, help="H.264 CRF.")
    p_rep.add_argument("--preset", default="medium", help="x264 encoder preset.")
    p_rep.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip writing safe_area_preview.jpg.",
    )
    p_rep.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing destination MP4.",
    )
    p_rep.add_argument(
        "--no-verify", action="store_true", help="Skip post-render quality gates."
    )
    p_rep.add_argument("--json", action="store_true", help="Output JSON.")
    p_rep.set_defaults(_fn=_cmd_repurpose)

    p_ch = sub.add_parser(
        "repurpose-chapters",
        help="Slice and repurpose chapters from a tutorial or explainer output directory.",
    )
    p_ch.add_argument(
        "--bundle-dir",
        required=True,
        help="Rendered tutorial/explainer output directory containing voiceover/timeline.json or voiceover_manifest.json.",
    )
    p_ch.add_argument("--out-dir", default=None, help="Optional destination folder.")
    p_ch.add_argument(
        "--video", default=None, help="Optional explicit source MP4 path."
    )
    p_ch.add_argument(
        "--platform",
        choices=sorted(PLATFORM_PRESETS),
        default="youtube_shorts",
        help="Target platform preset.",
    )
    p_ch.add_argument(
        "--framing",
        choices=SUPPORTED_FRAMING_MODES,
        default=None,
        help="Reframing strategy.",
    )
    p_ch.add_argument(
        "--scenes",
        default="",
        help="Comma-separated scene/chapter IDs to repurpose (default: first --max-clips).",
    )
    p_ch.add_argument(
        "--max-clips",
        type=int,
        default=3,
        help="Maximum chapters to repurpose when --scenes is omitted.",
    )
    p_ch.add_argument(
        "--no-burn-captions",
        action="store_true",
        help="Do not burn captions onto chapter clips.",
    )
    p_ch.add_argument(
        "--caption-style",
        choices=SUPPORTED_CAPTION_STYLES,
        default="pill",
        help="Caption visual style.",
    )
    p_ch.add_argument(
        "--no-title-banner",
        action="store_true",
        help="Disable top chapter title pill.",
    )
    p_ch.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing chapter clips.",
    )
    p_ch.add_argument(
        "--no-verify", action="store_true", help="Skip post-render quality gates."
    )
    p_ch.add_argument("--json", action="store_true", help="Output JSON.")
    p_ch.set_defaults(_fn=_cmd_repurpose_chapters)

    p_burn = sub.add_parser(
        "burn-captions",
        help="Burn SRT captions onto a video inside platform safe-area bounds.",
    )
    p_burn.add_argument("--video", required=True, help="Source video path.")
    p_burn.add_argument("--captions", required=True, help="Source .srt path.")
    p_burn.add_argument("--out", required=True, help="Destination MP4 path.")
    p_burn.add_argument(
        "--platform",
        choices=sorted(PLATFORM_PRESETS),
        default="youtube_1080p",
        help="Platform safe-area preset.",
    )
    p_burn.add_argument(
        "--caption-style",
        choices=SUPPORTED_CAPTION_STYLES,
        default="pill",
        help="Caption style.",
    )
    p_burn.add_argument(
        "--renderer",
        choices=("auto", "qt", "ffmpeg"),
        default="auto",
        help="Caption renderer ('auto' prefers libass when compiled into FFmpeg, else Qt).",
    )
    p_burn.add_argument("--crf", type=int, default=18, help="H.264 CRF.")
    p_burn.add_argument("--preset", default="medium", help="x264 preset.")
    p_burn.add_argument(
        "--overwrite", action="store_true", help="Allow overwriting existing output."
    )
    p_burn.add_argument(
        "--no-verify", action="store_true", help="Skip post-render quality gates."
    )
    p_burn.add_argument("--json", action="store_true", help="Output JSON.")
    p_burn.set_defaults(_fn=_cmd_burn_captions)

    p_sil = sub.add_parser(
        "trim-silence",
        help="Detect and optionally remove long dead-air silence spans from a video.",
    )
    p_sil.add_argument("--video", required=True, help="Source video path.")
    p_sil.add_argument(
        "--out",
        default=None,
        help="Destination MP4 path (optional with --dry-run).",
    )
    p_sil.add_argument(
        "--noise-db",
        type=float,
        default=-40.0,
        help="Silence noise floor in dB (default: -40).",
    )
    p_sil.add_argument(
        "--min-silence-s",
        type=float,
        default=1.2,
        help="Minimum silence duration to trim in seconds (default: 1.2).",
    )
    p_sil.add_argument(
        "--pad-s",
        type=float,
        default=0.18,
        help="Speech breathing-room padding kept around cuts in seconds.",
    )
    p_sil.add_argument(
        "--dry-run",
        action="store_true",
        help="Report silence spans and time saved without encoding.",
    )
    p_sil.add_argument("--crf", type=int, default=18, help="H.264 CRF.")
    p_sil.add_argument("--preset", default="medium", help="x264 preset.")
    p_sil.add_argument(
        "--overwrite", action="store_true", help="Allow overwriting existing output."
    )
    p_sil.add_argument(
        "--no-verify", action="store_true", help="Skip post-render quality gates."
    )
    p_sil.add_argument("--json", action="store_true", help="Output JSON.")
    p_sil.set_defaults(_fn=_cmd_trim_silence)

    p_mrg = sub.add_parser(
        "merge",
        help="Preflight-validate, normalize, and merge 2+ video clips into one MP4.",
    )
    p_mrg.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Two or more input video file paths in playback order.",
    )
    p_mrg.add_argument("--out", required=True, help="Destination MP4 path.")
    p_mrg.add_argument("--width", type=int, default=None, help="Target even width.")
    p_mrg.add_argument("--height", type=int, default=None, help="Target even height.")
    p_mrg.add_argument("--fps", type=float, default=None, help="Target output FPS.")
    p_mrg.add_argument(
        "--transition",
        choices=("none", "fade"),
        default="none",
        help="Clip transition mode.",
    )
    p_mrg.add_argument(
        "--transition-s",
        type=float,
        default=0.4,
        help="Crossfade duration in seconds when --transition fade.",
    )
    p_mrg.add_argument("--crf", type=int, default=18, help="H.264 CRF.")
    p_mrg.add_argument("--preset", default="medium", help="x264 preset.")
    p_mrg.add_argument(
        "--overwrite", action="store_true", help="Allow overwriting existing output."
    )
    p_mrg.add_argument(
        "--no-verify", action="store_true", help="Skip post-render quality gates."
    )
    p_mrg.add_argument("--json", action="store_true", help="Output JSON.")
    p_mrg.set_defaults(_fn=_cmd_merge)

    p_rv = sub.add_parser(
        "receipt-verify",
        help="Verify SHA-256 output digests and human-review status of a video_receipt.json.",
    )
    p_rv.add_argument("--receipt", required=True, help="Path to video_receipt.json.")
    p_rv.add_argument(
        "--check-inputs",
        action="store_true",
        help="Also verify input SHA-256 digests.",
    )
    p_rv.add_argument("--json", action="store_true", help="Output JSON.")
    p_rv.set_defaults(_fn=_cmd_receipt_verify)

    p_ra = sub.add_parser(
        "receipt-approve",
        help="Record a human review decision in video_receipt.json.",
    )
    p_ra.add_argument("--receipt", required=True, help="Path to video_receipt.json.")
    p_ra.add_argument("--reviewer", required=True, help="Reviewer name or handle.")
    p_ra.add_argument("--notes", default="", help="Optional review notes.")
    p_ra.add_argument(
        "--status",
        choices=("approved", "rejected", "pending"),
        default="approved",
        help="Human review status.",
    )
    p_ra.add_argument("--json", action="store_true", help="Output JSON.")
    p_ra.set_defaults(_fn=_cmd_receipt_approve)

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
