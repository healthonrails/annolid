"""Comprehensive tests for Annolid's KinoCut-inspired guardrailed video studio.

Covers:
1. Domain presets, safe areas, quality profiles, SRT slicing & ASS subtitle export
2. Fail-closed preflight guardrails (overwrite protection, odd dimensions, bounds, mismatches)
3. Real FFmpeg deep quality gates (EBU R128 loudness, black/freeze/silence, A/V drift)
4. Verifiable SHA-256 ``video_receipt.json`` provenance, tamper detection & human review
5. Multi-format repurposing (letterbox_blur, center_crop, motion_track), safe-area
   previews, Qt zero-libass caption burn-in, chapter repurposing, silence trimming,
   and preflight-normalized multi-clip merging
6. Native receipt + overwrite integration in Tutorial, Explainer, and Cinema kits
7. Headless CLI (``annolid-run video-studio``), sandboxed Bot tool
   (``annolid_video_studio``), ``annolid_run`` security guards, policy, and
   lean-install import safety
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

from annolid.domain.tutorial_video import build_starter_tutorial_spec
from annolid.domain.video_production import (
    QUALITY_PROFILES,
    get_platform_preset,
    get_quality_profile,
    parse_srt_text,
    render_srt_text,
    slice_srt_cues,
)
from annolid.engine.cli import main as annolid_run_main
from annolid.services.video_postprocess import (
    burn_captions,
    detect_silence_intervals,
    export_ass_subtitles,
    merge_videos,
    repurpose_chapters,
    repurpose_video,
    trim_silence,
)
from annolid.services.video_quality import (
    approve_video_receipt,
    build_video_receipt,
    preflight_check_video_operation,
    run_video_quality_gates,
    verify_video_receipt,
    write_video_receipt,
)

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _make_synthetic_mp4(
    out_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 15,
    duration_s: float = 2.0,
    with_audio: bool = True,
    audio_expr: str | None = None,
    video_source: str = "testsrc2",
) -> Path:
    """Create a tiny deterministic synthetic MP4 via FFmpeg in <0.3s."""
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"{video_source}=size={width}x{height}:rate={fps}:duration={duration_s}",
    ]
    if with_audio:
        a_src = (
            audio_expr
            if audio_expr is not None
            else f"sine=frequency=440:sample_rate=48000:duration={duration_s}"
        )
        cmd.extend(["-f", "lavfi", "-i", a_src])
        cmd.extend(
            [
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-shortest",
                str(out_path),
            ]
        )
    else:
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(out_path),
            ]
        )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    assert proc.returncode == 0, f"ffmpeg failed: {proc.stderr}"
    return out_path


# ---------------------------------------------------------------------------
# 1. Domain presets, safe areas, SRT slicing & ASS export
# ---------------------------------------------------------------------------


def test_platform_presets_safe_areas_and_srt_ass(tmp_path: Path) -> None:
    shorts = get_platform_preset("youtube_shorts")
    assert (shorts.width, shorts.height) == (1080, 1920)
    assert shorts.aspect_label == "9:16"
    assert shorts.max_duration_s == 60.0
    sx, sy, sw, sh = shorts.safe_area.to_pixel_box(shorts.width, shorts.height)
    assert sx > 0 and sy > 0 and sw < shorts.width and sh < shorts.height

    assert "dark_lecture" in QUALITY_PROFILES
    assert get_quality_profile("dark_lecture").black_pix_threshold < 0.05
    with pytest.raises(ValueError):
        get_platform_preset("nonexistent_platform")

    raw_srt = (
        "1\n00:00:00,200 --> 00:00:01,800\nWelcome to Annolid Studio\n\n"
        "2\n00:00:02,000 --> 00:00:04,500\nSoftmax turns logits into probabilities.\n"
    )
    cues = parse_srt_text(raw_srt)
    assert len(cues) == 2
    assert cues[0].start_s == pytest.approx(0.2)
    assert cues[1].text == "Softmax turns logits into probabilities."

    sliced = slice_srt_cues(cues, start_s=1.0, end_s=3.5)
    assert len(sliced) == 2
    assert sliced[0].start_s == pytest.approx(0.0)
    assert sliced[0].end_s == pytest.approx(0.8)
    assert sliced[1].start_s == pytest.approx(1.0)
    assert sliced[1].end_s == pytest.approx(2.5)
    assert "00:00:01,000 --> 00:00:02,500" in render_srt_text(sliced)

    ass_path = export_ass_subtitles(
        sliced,
        tmp_path / "captions.ass",
        platform="youtube_shorts",
        style="karaoke",
    )
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "PlayResX: 1080" in ass_text
    assert "PlayResY: 1920" in ass_text
    assert r"{\kf" in ass_text


# ---------------------------------------------------------------------------
# 2. Preflight guardrails (fail-closed)
# ---------------------------------------------------------------------------


def test_preflight_guardrails_block_unsafe_parameters(tmp_path: Path) -> None:
    inp = tmp_path / "in.mp4"
    inp.write_bytes(b"fake-video-bytes")
    existing_out = tmp_path / "out.mp4"
    existing_out.write_bytes(b"existing-video")

    # Fail closed on existing output when overwrite=False
    pf_exists = preflight_check_video_operation(
        "repurpose",
        inputs=[inp],
        output_path=existing_out,
        overwrite=False,
        require_ffmpeg=False,
    )
    assert not pf_exists.ok
    assert any(e.code == "OUTPUT_EXISTS" for e in pf_exists.errors)

    # Allow when overwrite=True
    pf_ok = preflight_check_video_operation(
        "repurpose",
        inputs=[inp],
        output_path=existing_out,
        overwrite=True,
        width=1080,
        height=1920,
        fps=30,
        crf=18,
        target_lufs=-14.0,
        require_ffmpeg=False,
    )
    assert pf_ok.ok

    # Reject in-place clobber, odd dims, invalid CRF/LUFS/range
    pf_bad = preflight_check_video_operation(
        "repurpose",
        inputs=[inp],
        output_path=inp,
        overwrite=True,
        width=1081,
        height=1920,
        fps=0,
        crf=99,
        target_lufs=-2.0,
        start_s=5.0,
        end_s=2.0,
        require_ffmpeg=False,
    )
    codes = {e.code for e in pf_bad.errors}
    assert {
        "OUTPUT_MATCHES_INPUT",
        "ODD_DIMENSIONS",
        "INVALID_FPS",
        "INVALID_CRF",
        "INVALID_TARGET_LUFS",
        "INVALID_TIME_RANGE",
    }.issubset(codes)


# ---------------------------------------------------------------------------
# 3. Real FFmpeg Deep Quality Gates & Video Receipts
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_deep_quality_gates_ebur128_black_and_silence(tmp_path: Path) -> None:
    # A. Clean video with audible tone
    clean_mp4 = _make_synthetic_mp4(tmp_path / "clean.mp4", duration_s=2.0)
    clean_rep = run_video_quality_gates(clean_mp4, profile="youtube_standard")
    assert clean_rep.ok
    assert clean_rep.video_codec == "h264"
    assert clean_rep.integrated_lufs is not None
    assert clean_rep.true_peak_dbtp is not None
    assert clean_rep.av_drift_s is not None and clean_rep.av_drift_s < 0.5
    assert clean_rep.quality_score >= 70
    assert any(g.name == "loudness_ebur128" for g in clean_rep.gates)

    # B. Video with a real 1.6s black block in the middle
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    black_mid = tmp_path / "black_mid.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=15:duration=1.2",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=320x180:rate=15:duration=1.6",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=15:duration=1.2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4.0",
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "3:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(black_mid),
        ],
        check=True,
        timeout=60,
    )
    black_rep = run_video_quality_gates(black_mid, profile="youtube_standard")
    assert black_rep.ok
    assert len(black_rep.black_segments) >= 1
    assert any(g.name == "black_frames" and g.status == "warn" for g in black_rep.gates)

    # C. Video with silent audio under silent_preview skips loudness/silence warnings
    silent_mp4 = _make_synthetic_mp4(
        tmp_path / "silent_preview.mp4",
        duration_s=2.0,
        audio_expr="anullsrc=r=48000:cl=stereo:d=2.0",
    )
    silent_rep = run_video_quality_gates(silent_mp4, profile="silent_preview")
    assert silent_rep.ok
    assert any(
        g.name == "loudness_ebur128" and g.status == "skipped" for g in silent_rep.gates
    )


def test_video_receipt_sha256_verification_tamper_and_approval(tmp_path: Path) -> None:
    src = tmp_path / "source.mp4"
    out = tmp_path / "final.mp4"
    src.write_bytes(b"source-content-v1")
    out.write_bytes(b"rendered-output-v1")

    receipt = build_video_receipt(
        workflow="test_workflow",
        intent="Verify receipt provenance",
        base_dir=tmp_path,
        inputs=[("source", src)],
        outputs=[("rendered_video", out)],
        operations=[{"op": "render"}],
    )
    rpath = write_video_receipt(receipt, tmp_path / "video_receipt.json")

    verified = verify_video_receipt(rpath, check_inputs=True)
    assert verified["ok"] is True
    assert verified["verified_outputs_count"] == 1
    assert verified["human_review"]["status"] == "pending"
    assert verified["ready_to_publish"] is False

    # Approve receipt -> ready_to_publish flips True
    approved = approve_video_receipt(
        rpath, reviewer="alice", notes="Checked QA stills & audio"
    )
    assert approved["human_review"]["status"] == "approved"
    assert approved["human_review"]["reviewed_by"] == "alice"
    verified2 = verify_video_receipt(rpath)
    assert verified2["ok"] is True
    assert verified2["ready_to_publish"] is True

    # Tamper with output bytes -> SHA-256 mismatch caught immediately
    out.write_bytes(b"tampered-output-bytes")
    tampered = verify_video_receipt(rpath)
    assert tampered["ok"] is False
    assert tampered["ready_to_publish"] is False
    assert tampered["mismatches"][0]["reason"] == "sha256_mismatch"


# ---------------------------------------------------------------------------
# 4. Repurpose, Captions, Chapters, Silence Trim & Multi-Clip Merge
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_repurpose_video_letterbox_motion_track_and_captions(tmp_path: Path) -> None:
    src = _make_synthetic_mp4(
        tmp_path / "lecture.mp4", width=320, height=180, fps=12, duration_s=2.0
    )
    srt = tmp_path / "captions.srt"
    srt.write_text(
        "1\n00:00:00,100 --> 00:00:01,900\nSoftmax turns raw scores into probabilities.\n",
        encoding="utf-8",
    )

    out_short = tmp_path / "short_9x16.mp4"
    res = repurpose_video(
        src,
        out_short,
        platform="youtube_shorts",
        framing="letterbox_blur",
        captions_srt_path=srt,
        burn_captions=True,
        caption_style="karaoke",
        title_banner="Softmax Intuition",
        fps=12,
        encode_preset="ultrafast",
        overwrite=False,
        verify=True,
    )
    assert res["ok"] is True
    assert out_short.is_file()
    assert res["width"] == 1080 and res["height"] == 1920
    assert Path(res["safe_area_preview_path"]).is_file()
    assert Path(res["captions_ass_path"]).is_file()
    assert Path(res["receipt_path"]).is_file()
    rec_check = verify_video_receipt(res["receipt_path"])
    assert rec_check["ok"] is True
    assert rec_check["human_review"]["status"] == "pending"

    # Fail-closed when overwrite=False on existing output
    with pytest.raises(ValueError, match="OUTPUT_EXISTS"):
        repurpose_video(src, out_short, platform="youtube_shorts", overwrite=False)

    # Motion-track framing to 1:1 X square
    out_sq = tmp_path / "square_motion.mp4"
    res_sq = repurpose_video(
        src,
        out_sq,
        platform="x_square",
        framing="motion_track",
        fps=12,
        encode_preset="ultrafast",
        save_safe_area_preview=False,
        overwrite=False,
        verify=True,
    )
    assert res_sq["ok"] is True
    assert out_sq.is_file()
    assert res_sq["width"] == 1080 and res_sq["height"] == 1080

    # Standalone Qt burn_captions
    out_burn = tmp_path / "burned.mp4"
    burn_res = burn_captions(
        src,
        srt,
        out_burn,
        platform="youtube_1080p",
        style="pill",
        renderer="qt",
        encode_preset="ultrafast",
        overwrite=False,
        verify=True,
    )
    assert burn_res["ok"] is True
    assert burn_res["renderer"] == "qt_painter"
    assert out_burn.is_file()
    assert verify_video_receipt(burn_res["receipt_path"])["ok"] is True


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_repurpose_chapters_from_explainer_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "my_explainer"
    vo_dir = bundle / "voiceover"
    vo_dir.mkdir(parents=True)
    _make_synthetic_mp4(
        bundle / "demo.mp4", width=320, height=180, fps=12, duration_s=3.0
    )
    (bundle / "captions.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,400\nHook chapter caption.\n\n"
        "2\n00:00:01,500 --> 00:00:02,900\nDerivation chapter caption.\n",
        encoding="utf-8",
    )
    (vo_dir / "timeline.json").write_text(
        json.dumps(
            {
                "total_duration_s": 3.0,
                "scenes": [
                    {
                        "id": "01_hook",
                        "chapter_title": "The Hook",
                        "start_s": 0.0,
                        "end_s": 1.4,
                    },
                    {
                        "id": "02_math",
                        "chapter_title": "The Equation",
                        "start_s": 1.5,
                        "end_s": 2.9,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    res = repurpose_chapters(
        bundle,
        platform="tiktok",
        scene_ids=["02_math"],
        burn_captions=True,
        overwrite=False,
        verify=True,
    )
    assert res["ok"] is True
    assert res["clips_count"] == 1
    assert res["clips"][0]["scene_id"] == "02_math"
    assert Path(res["clips"][0]["output_path"]).is_file()
    assert Path(res["manifest_path"]).is_file()


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_trim_silence_dry_run_and_actual_cut(tmp_path: Path) -> None:
    # Build a 4.5s clip: 1.0s tone + 2.5s dead silence + 1.0s tone
    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    with_gap = tmp_path / "with_gap.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=256x144:rate=12:duration=4.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=48000:cl=stereo:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=520:sample_rate=48000:duration=1.0",
            "-filter_complex",
            "[1:a]aformat=channel_layouts=stereo[a1];[3:a]aformat=channel_layouts=stereo[a3];"
            "[a1][2:a][a3]concat=n=3:v=0:a=1[aout]",
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(with_gap),
        ],
        check=True,
        timeout=60,
    )

    scan = detect_silence_intervals(with_gap, noise_db=-40.0, min_silence_s=1.0)
    assert scan["silence_count"] >= 1
    assert scan["total_silence_s"] >= 2.0

    dry = trim_silence(with_gap, dry_run=True, min_silence_s=1.0, pad_s=0.15)
    assert dry["dry_run"] is True
    assert dry["estimated_removed_s"] >= 1.8

    out_trimmed = tmp_path / "trimmed.mp4"
    res = trim_silence(
        with_gap,
        out_trimmed,
        min_silence_s=1.0,
        pad_s=0.15,
        encode_preset="ultrafast",
        overwrite=False,
        verify=True,
    )
    assert res["ok"] is True
    assert out_trimmed.is_file()
    assert res["output_duration_s"] < 3.0
    assert verify_video_receipt(res["receipt_path"])["ok"] is True


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_merge_videos_normalizes_mismatched_streams_and_crossfades(
    tmp_path: Path,
) -> None:
    clip1 = _make_synthetic_mp4(
        tmp_path / "clip1.mp4",
        width=320,
        height=180,
        fps=15,
        duration_s=1.6,
        with_audio=True,
    )
    clip2 = _make_synthetic_mp4(
        tmp_path / "clip2.mp4",
        width=240,
        height=180,
        fps=12,
        duration_s=1.6,
        with_audio=False,
    )

    merged_path = tmp_path / "merged_fade.mp4"
    res = merge_videos(
        [clip1, clip2],
        merged_path,
        transition="fade",
        transition_s=0.4,
        encode_preset="ultrafast",
        overwrite=False,
        verify=True,
    )
    assert res["ok"] is True
    assert merged_path.is_file()
    assert res["clips_merged"] == 2
    assert res["has_audio"] is True
    assert res["transition"] == "fade"
    # Mismatch warnings recorded in preflight guardrails
    assert any("resolution" in n.lower() for n in res["guardrail_notes"])
    assert any("audio" in n.lower() for n in res["guardrail_notes"])
    assert verify_video_receipt(res["receipt_path"])["ok"] is True


# ---------------------------------------------------------------------------
# 5. Native Studio Integrations (Tutorial, Explainer, Cinema)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_studios_emit_verifiable_receipts_and_respect_no_overwrite(
    tmp_path: Path,
) -> None:
    from annolid.services.cinema_video_kit import encode_cinema_video_two_pass
    from annolid.services.explainer_video_kit import (
        BeatSpec,
        ExplainerSceneSpec,
        render_explainer_video,
    )
    from annolid.services.tutorial_video_service import (
        _write_silent_wav,
        render_tutorial_video,
    )

    # A. Tutorial Video Studio receipt + overwrite=False guard
    spec = build_starter_tutorial_spec("Receipt Smoke")
    spec.width = 640
    spec.height = 360
    spec.fps = 10
    spec.scenes = spec.scenes[:1]
    tut_dir = tmp_path / "tutorial_out"
    tut_res = render_tutorial_video(
        spec,
        tut_dir,
        silent=True,
        silent_scene_duration_s=1.0,
        deep_verify=True,
    )
    assert tut_res.receipt_path is not None and tut_res.receipt_path.is_file()
    assert (
        tut_res.verification is not None
        and tut_res.verification.quality_score is not None
    )
    assert verify_video_receipt(tut_res.receipt_path)["ok"] is True
    with pytest.raises(FileExistsError):
        render_tutorial_video(
            spec,
            tut_dir,
            silent=True,
            silent_scene_duration_s=1.0,
            overwrite=False,
        )

    # B. Explainer Video Kit receipt + overwrite=False guard
    exp_dir = tmp_path / "explainer_out"
    scenes = [
        ExplainerSceneSpec(
            id="s1",
            chapter_title="Intro",
            short_tab="Intro",
            beats=(BeatSpec("b1", "Short test beat."),),
            lead_in_s=0.1,
            tail_pad_s=0.1,
        )
    ]

    def _draw_s1(p, t, beats):
        del p, t, beats

    exp_res = render_explainer_video(
        scenes,
        {"s1": _draw_s1},
        exp_dir,
        title="Explainer Receipt Test",
        output_filename="exp_test.mp4",
        silent=True,
        fps=10,
        preset="ultrafast",
        deep_verify=True,
    )
    assert exp_res.receipt_path is not None and exp_res.receipt_path.is_file()
    assert verify_video_receipt(exp_res.receipt_path)["ok"] is True
    with pytest.raises(FileExistsError):
        render_explainer_video(
            scenes,
            {"s1": _draw_s1},
            exp_dir,
            title="Explainer Receipt Test",
            output_filename="exp_test.mp4",
            silent=True,
            fps=10,
            preset="ultrafast",
            overwrite=False,
        )

    # C. Cinema Video Kit receipt + overwrite=False guard
    cin_dir = tmp_path / "cinema_out"
    wav_path = cin_dir / "audio.wav"
    _write_silent_wav(wav_path, 1.0)
    cin_mp4 = cin_dir / "reel.mp4"
    cin_res = encode_cinema_video_two_pass(
        lambda p, fi, t: None,
        out_mp4=cin_mp4,
        audio_wav=wav_path,
        duration_s=0.8,
        fps=10,
        width=320,
        height=180,
        preset="ultrafast",
        target_lufs=None,
    )
    assert cin_res["receipt_path"] and Path(cin_res["receipt_path"]).is_file()
    assert verify_video_receipt(cin_res["receipt_path"])["ok"] is True
    with pytest.raises(FileExistsError):
        encode_cinema_video_two_pass(
            lambda p, fi, t: None,
            out_mp4=cin_mp4,
            audio_wav=wav_path,
            duration_s=0.8,
            fps=10,
            width=320,
            height=180,
            preset="ultrafast",
            overwrite=False,
        )


# ---------------------------------------------------------------------------
# 6. CLI, Bot Tool, Sandboxing, Policy & Lean-Install Safety
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe required")
def test_video_studio_cli_and_sandboxed_bot_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))

    from annolid.core.agent.tools.annolid_run import AnnolidRunTool
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.core.agent.tools.nanobot import register_nanobot_style_tools
    from annolid.core.agent.tools.policy import TOOL_GROUPS, TOOL_PROFILE_BASE
    from annolid.core.agent.tools.video_studio import AnnolidVideoStudioTool

    assert "annolid_video_studio" in TOOL_GROUPS["group:video"]
    assert "annolid_video_studio" in (TOOL_PROFILE_BASE["coding"] or set())

    # CLI presets
    rc = annolid_run_main(["video-studio", "presets", "--json"])
    assert rc == 0
    presets_payload = json.loads(capsys.readouterr().out)
    assert presets_payload["ok"] is True
    assert any(p["name"] == "youtube_shorts" for p in presets_payload["platforms"])

    # Prepare workspace + outside directory for sandboxing checks
    ws = tmp_path / "workspace"
    outside = tmp_path / "outside"
    ws.mkdir()
    outside.mkdir()
    vid_in = _make_synthetic_mp4(ws / "sample.mp4", duration_s=1.2)
    vid_outside = _make_synthetic_mp4(outside / "secret.mp4", duration_s=1.0)

    # CLI qc
    rc_qc = annolid_run_main(["video-studio", "qc", "--video", str(vid_in), "--json"])
    assert rc_qc == 0
    qc_payload = json.loads(capsys.readouterr().out)
    assert qc_payload["ok"] is True
    assert qc_payload["quality_score"] > 0

    # Nanobot tool registration
    reg = FunctionToolRegistry()
    asyncio.run(register_nanobot_style_tools(reg, allowed_dir=ws))
    assert reg.get("annolid_video_studio") is not None

    # Bot tool execution + sandbox enforcement
    tool = AnnolidVideoStudioTool(allowed_dir=ws)
    res_presets = json.loads(asyncio.run(tool.execute(action="list_presets")))
    assert res_presets["ok"] is True

    res_qc = json.loads(asyncio.run(tool.execute(action="qc", video_path=str(vid_in))))
    assert res_qc["ok"] is True

    # Sandbox blocks reading video outside workspace
    res_blocked = json.loads(
        asyncio.run(tool.execute(action="qc", video_path=str(vid_outside)))
    )
    assert res_blocked["ok"] is False
    assert (
        "outside" in res_blocked["error"].lower()
        or "allowed" in res_blocked["error"].lower()
    )

    # Sandbox blocks tampered receipt pointing outside workspace
    bad_receipt = ws / "bad_receipt.json"
    bad_receipt.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "receipt_id": "bad",
                "outputs": [
                    {
                        "role": "video",
                        "path": str(vid_outside),
                        "exists": True,
                        "sha256": "abc",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    res_bad_rec = json.loads(
        asyncio.run(
            tool.execute(action="verify_receipt", receipt_path=str(bad_receipt))
        )
    )
    assert res_bad_rec["ok"] is False

    # annolid_run blocks mutating video-studio commands unless allow_mutation=True
    run_tool = AnnolidRunTool(allowed_dir=ws)
    blocked_mut = json.loads(
        asyncio.run(
            run_tool.execute(
                command=f"video-studio repurpose --video {vid_in} --out {ws / 'out.mp4'}"
            )
        )
    )
    assert blocked_mut.get("ok") is False or "error" in blocked_mut

    # annolid_run blocks --inputs path escape even with allow_mutation=True
    blocked_escape = json.loads(
        asyncio.run(
            run_tool.execute(
                command=f"video-studio merge --inputs {vid_in} {vid_outside} --out {ws / 'merged.mp4'}",
                allow_mutation=True,
            )
        )
    )
    assert blocked_escape.get("ok") is False or "error" in blocked_escape

    # Symlink inside bundle_dir pointing outside workspace is blocked by both tools
    bad_bundle = ws / "symlink_bundle"
    (bad_bundle / "voiceover").mkdir(parents=True)
    (bad_bundle / "voiceover" / "timeline.json").write_text(
        json.dumps(
            {
                "total_duration_s": 1.0,
                "scenes": [
                    {"id": "s1", "chapter_title": "S1", "start_s": 0.0, "end_s": 1.0}
                ],
            }
        ),
        encoding="utf-8",
    )
    sym_mp4 = bad_bundle / "linked.mp4"
    os.symlink(str(vid_outside), str(sym_mp4))
    res_sym_tool = json.loads(
        asyncio.run(
            tool.execute(action="repurpose_chapters", bundle_dir=str(bad_bundle))
        )
    )
    assert res_sym_tool["ok"] is False
    res_sym_cli = json.loads(
        asyncio.run(
            run_tool.execute(
                command=f"video-studio repurpose-chapters --bundle-dir {bad_bundle}",
                allow_mutation=True,
            )
        )
    )
    assert res_sym_cli.get("ok") is False or "error" in res_sym_cli


def test_burn_captions_ffmpeg_ass_renderer_and_path_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify libass FFmpeg caption burn-in path, lavfi escaping, and error handling."""
    from types import SimpleNamespace
    from annolid.services import video_postprocess as vp

    # Special-character path escaping for FFmpeg lavfi filter values
    tricky_dir = tmp_path / "clip's [v1], demo;2"
    tricky_dir.mkdir(parents=True)
    tricky_ass = tricky_dir / "cap:test.ass"
    tricky_ass.write_text("[Script Info]\n", encoding="utf-8")
    escaped = vp._escape_ffmpeg_filter_path(tricky_ass)
    assert r"\'" in escaped
    assert r"\:" in escaped
    assert r"\[" in escaped and r"\]" in escaped
    assert r"\," in escaped and r"\;" in escaped

    src = tricky_dir / "in.mp4"
    src.write_bytes(b"fake-mp4")
    srt = tricky_dir / "in.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:01,500\nHello world\n", encoding="utf-8")
    out_audio = tricky_dir / "out_audio.mp4"
    out_silent = tricky_dir / "out_no_audio.mp4"

    captured_cmds: list[list[str]] = []

    def fake_probe(path: str | Path, **_kw):
        has_a = path != src or len(captured_cmds) == 0
        return {
            "ok": True,
            "path": str(path),
            "size_bytes": 128,
            "duration_s": 1.5,
            "video_codec": "h264",
            "width": 640,
            "height": 360,
            "pix_fmt": "yuv420p",
            "fps": 30.0,
            "video_bitrate": 0,
            "video_duration_s": 1.5,
            "audio_codec": "aac" if has_a else "",
            "sample_rate": 48000 if has_a else 0,
            "channels": 2 if has_a else 0,
            "audio_bitrate": 0,
            "audio_duration_s": 1.5 if has_a else None,
            "subtitle_streams": 0,
            "errors": [],
        }

    def fake_run(cmd, **_kw):
        captured_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"rendered-mp4-bytes")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(vp, "probe_media_streams", fake_probe)
    monkeypatch.setattr(
        vp,
        "preflight_check_video_operation",
        lambda *a, **k: SimpleNamespace(
            ok=True, to_dict=lambda: {"ok": True}, format_errors=lambda: ""
        ),
    )
    monkeypatch.setattr(vp, "ffmpeg_has_filter", lambda name: name == "ass")
    monkeypatch.setattr(vp.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(vp.subprocess, "run", fake_run)

    # 1. With audio: auto selects ffmpeg_ass and preserves -c:a copy
    res1 = vp.burn_captions(
        src, srt, out_audio, renderer="auto", verify=False, overwrite=True
    )
    assert res1["ok"] is True
    assert res1["renderer"] == "ffmpeg_ass"
    assert out_audio.is_file()
    assert verify_video_receipt(res1["receipt_path"])["ok"] is True
    assert "-c:a" in captured_cmds[0] and "copy" in captured_cmds[0]
    vf_idx = captured_cmds[0].index("-vf")
    assert captured_cmds[0][vf_idx + 1].startswith("ass=filename=")

    # 2. Without audio: omits -c:a cleanly
    res2 = vp.burn_captions(
        src, srt, out_silent, renderer="ffmpeg", verify=False, overwrite=True
    )
    assert res2["ok"] is True
    assert "-c:a" not in captured_cmds[1]

    # 3. Missing libass raises crisp RuntimeError when renderer="ffmpeg"
    monkeypatch.setattr(vp, "ffmpeg_has_filter", lambda _name: False)
    with pytest.raises(RuntimeError, match="libass"):
        vp.burn_captions(
            src, srt, tricky_dir / "fail.mp4", renderer="ffmpeg", verify=False
        )

    # 4. Invalid renderer raises ValueError
    with pytest.raises(ValueError, match="Unsupported caption renderer"):
        vp.burn_captions(
            src, srt, tricky_dir / "bad.mp4", renderer="bogus", verify=False
        )


def test_receipt_hardening_and_preflight_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify receipt tamper/corruption handling, single-dimension preflight, and instant fail-closed trim."""
    from types import SimpleNamespace
    from annolid.services import video_postprocess as vp
    from annolid.services import video_quality as vq

    # 1. Malformed JSON receipt returns structured error without crashing
    bad_json = tmp_path / "corrupt_receipt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    r_bad = verify_video_receipt(bad_json)
    assert r_bad["ok"] is False and r_bad["ready_to_publish"] is False

    # 2. Non-object JSON receipt
    list_json = tmp_path / "list_receipt.json"
    list_json.write_text("[]", encoding="utf-8")
    assert verify_video_receipt(list_json)["ok"] is False

    # 3. Empty outputs list cannot verify or be ready_to_publish
    empty_rec = tmp_path / "empty_receipt.json"
    empty_rec.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "receipt_id": "empty",
                "outputs": [],
                "human_review": {"status": "approved"},
            }
        ),
        encoding="utf-8",
    )
    r_empty = verify_video_receipt(empty_rec)
    assert r_empty["ok"] is False
    assert r_empty["ready_to_publish"] is False
    assert r_empty["mismatches"][0]["reason"] == "no_outputs_recorded"

    # 4. Missing sha256 on an output cannot bypass integrity verification
    real_out = tmp_path / "clip.mp4"
    real_out.write_bytes(b"abc")
    no_sha = tmp_path / "nosha_receipt.json"
    no_sha.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "receipt_id": "nosha",
                "outputs": [
                    {"role": "video", "path": "clip.mp4", "exists": True, "sha256": ""}
                ],
            }
        ),
        encoding="utf-8",
    )
    r_nosha = verify_video_receipt(no_sha)
    assert r_nosha["ok"] is False
    assert r_nosha["mismatches"][0]["reason"] == "missing_sha256"

    # 5. Single-dimension preflight (width only or height only) works cleanly
    pf_w_ok = preflight_check_video_operation("merge", width=1280, require_ffmpeg=False)
    assert pf_w_ok.ok is True
    pf_h_odd = preflight_check_video_operation(
        "merge", height=721, require_ffmpeg=False
    )
    assert pf_h_odd.ok is False
    assert any(e.code == "ODD_DIMENSIONS" for e in pf_h_odd.errors)

    # 6. trim_silence fails closed in preflight BEFORE invoking detect_silence_intervals
    called_detect = False

    def _should_not_run(*_a, **_k):
        nonlocal called_detect
        called_detect = True
        raise AssertionError(
            "detect_silence_intervals should not run when output exists"
        )

    monkeypatch.setattr(vp, "detect_silence_intervals", _should_not_run)
    existing = tmp_path / "already_here.mp4"
    existing.write_bytes(b"keep-me")
    with pytest.raises(ValueError, match="OUTPUT_EXISTS"):
        vp.trim_silence(real_out, existing, overwrite=False)
    assert called_detect is False

    # 7. Non-zero FFmpeg exit code during quality gate pass fails the report
    monkeypatch.setattr(
        vq,
        "probe_media_streams",
        lambda path, **_k: {
            "ok": True,
            "path": str(path),
            "size_bytes": 128,
            "duration_s": 2.0,
            "video_codec": "h264",
            "width": 320,
            "height": 180,
            "pix_fmt": "yuv420p",
            "fps": 30.0,
            "video_bitrate": 0,
            "video_duration_s": 2.0,
            "audio_codec": "aac",
            "sample_rate": 48000,
            "channels": 2,
            "audio_bitrate": 0,
            "audio_duration_s": 2.0,
            "subtitle_streams": 0,
            "errors": [],
        },
    )
    monkeypatch.setattr(vq.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        vq,
        "ffmpeg_available_filters",
        lambda _b=None: {"ebur128", "silencedetect", "blackdetect", "freezedetect"},
    )
    monkeypatch.setattr(
        vq.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(
            returncode=1, stdout="", stderr="corrupt bitstream"
        ),
    )
    corrupt_rep = vq.run_video_quality_gates(real_out, profile="youtube_standard")
    assert corrupt_rep.ok is False
    assert any("failed" in e.lower() for e in corrupt_rep.errors)


def test_video_production_modules_lean_install_import_safe() -> None:
    """New video production modules must import cleanly without optional ML/GUI extras."""
    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "torch", "torchvision", "torchaudio", "ultralytics",
            "matplotlib", "scipy", "sklearn", "skimage", "h5py",
            "cv2", "qtpy", "PySide6", "PyQt5", "PyQt6",
            "openai", "anthropic", "lancedb", "fitz", "pocket_tts",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in BLOCKED:
                    raise ModuleNotFoundError(f"Blocked optional dep: {fullname}", name=fullname)
                return None

        sys.meta_path.insert(0, Blocker())

        for mod in (
            "annolid.domain.video_production",
            "annolid.services.video_quality",
            "annolid.services.video_postprocess",
            "annolid.services.video_studio_cli",
            "annolid.core.agent.tools.video_studio",
        ):
            importlib.import_module(mod)
        print("VIDEO_STUDIO_LEAN_OK")
        """
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "VIDEO_STUDIO_LEAN_OK" in proc.stdout
