"""Deterministic regression tests for Workstream 6 bug-fix audit.

Covers:
1. video_quality.py: multi-line & single-line FFmpeg freezedetect parsing
2. video_postprocess.py & video_studio.py: thread-safe Pillow captions/previews,
   preset-aware shorts_social max_duration_s, sequential cap.grab() advancement,
   and trim_silence preflight probe_inputs=True
3. explainer_video_board.py & explainer_motion_core.py: delimiterless left_override,
   brace-depth tracking, TeX dimen regex in matrix row splits, escaped/nested braces
   in arrow/text commands, bounded LRU _LATEX_CACHE, and $$...$$ display math tokens
4. explainer_video_narration.py: uniform 0.90 peak normalization before cache & master
   concatenation, plus timing/chimes/title/caption/voice cache freshness checks
5. explainer_video_kit.py & cinema_video_kit.py: BrokenPipeError stderr preservation,
   QPainter try/finally, proc.wait after kill, and tmp_mp4 cleanup
6. realtime sources/perception/mediapipe_engine/recorder: disconnect deadlock fix,
   MediaPipe confidence forwarding & mask copy, monotonic segment durations
7. bpod_interface.py: hardware_config/info_type/timestamp_scheme/length guards and
   BpodController reconnect & direct serial args
8. large_image common/openslide/tifffile/registry: shared vmin/vmax normalization,
   expanded OPENSLIDE_SUFFIXES, multi-IFD pyramidal TIFF page_count=1, zarr chunked
   reading & bounded level cache, Qt/Pillow caching, edge clamping & mode conversion
9. depth run.py & dc_utils.py: streaming without full RAM buffering, atomic ndjson
   replacement, constant-depth & non-positive fps guards
10. three_d sam3d_runner_cli/sam3d_client/geometry_io: RGB/2D mask reading, real
    torch/inference --probe with --repo-path, PLY unknown types & negative list_len
11. multimodal/molmo.py & agents/tts_router.py: lazy imports, no .to() with
    device_map, video_dir creation, cap.release() in finally, librosa pitch-preserving
    time_stretch with scipy fallback
"""

from __future__ import annotations

import asyncio
import builtins
from collections import OrderedDict
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from PIL import Image
import pytest

from annolid.domain.video_production import SrtCue, get_platform_preset


# ---------------------------------------------------------------------------
# 1. video_quality.py: multi-line & single-line freezedetect parsing
# ---------------------------------------------------------------------------


def test_parse_freeze_segments_multiline_single_line_and_eof() -> None:
    from annolid.services.video_quality import _parse_freeze_segments

    multiline_stderr = "\n".join(
        [
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_start: 1.5",
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_duration: 6.2",
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_end: 7.7",
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_start: 10.0",
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_duration: 3.5",
            "[freezedetect @ 0x1] lavfi.freezedetect.freeze_end: 13.5",
        ]
    )
    segs = _parse_freeze_segments(multiline_stderr, duration_s=20.0)
    assert len(segs) == 2
    assert (segs[0].start_s, segs[0].end_s, segs[0].duration_s) == pytest.approx(
        (1.5, 7.7, 6.2)
    )
    assert (segs[1].start_s, segs[1].end_s, segs[1].duration_s) == pytest.approx(
        (10.0, 13.5, 3.5)
    )

    single_line_stderr = "\n".join(
        [
            "[freezedetect @ 0x1] freeze_start: 2.0",
            "[freezedetect @ 0x1] freeze_duration: 4.0 freeze_end: 6.0",
            "[freezedetect @ 0x1] freeze_start: 8.0",
            "[freezedetect @ 0x1] freeze_end: 11.0 freeze_duration: 3.0",
        ]
    )
    segs2 = _parse_freeze_segments(single_line_stderr, duration_s=15.0)
    assert len(segs2) == 2
    assert (segs2[0].start_s, segs2[0].end_s, segs2[0].duration_s) == pytest.approx(
        (2.0, 6.0, 4.0)
    )
    assert (segs2[1].start_s, segs2[1].end_s, segs2[1].duration_s) == pytest.approx(
        (8.0, 11.0, 3.0)
    )

    # Trailing unclosed freeze emits [pending_start..duration_s]
    unclosed = "[freezedetect @ 0x1] lavfi.freezedetect.freeze_start: 12.0\n"
    segs3 = _parse_freeze_segments(unclosed, duration_s=18.5)
    assert len(segs3) == 1
    assert (segs3[0].start_s, segs3[0].end_s, segs3[0].duration_s) == pytest.approx(
        (12.0, 18.5, 6.5)
    )


# ---------------------------------------------------------------------------
# 2. video_postprocess.py & video_studio.py
# ---------------------------------------------------------------------------


def test_render_safe_area_preview_is_thread_safe_without_qt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import video_postprocess as vp

    real_import = builtins.__import__

    def _forbid_qt(name: str, *args, **kwargs):
        root = name.split(".", 1)[0]
        if root in {"qtpy", "PySide6", "PyQt5", "PyQt6"}:
            raise AssertionError(f"Qt must not be imported on worker thread: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_qt)

    preset = get_platform_preset("youtube_shorts")
    frame = np.full((640, 360, 3), 30, dtype=np.uint8)
    cues = [SrtCue(1, 0.0, 2.0, "Pillow renders captions safely off the GUI thread.")]
    out_jpg = tmp_path / "preview.jpg"

    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            for style in ("pill", "minimal", "karaoke"):
                vp.render_safe_area_preview_jpg(
                    frame,
                    out_jpg,
                    preset=preset,
                    cues=cues,
                    sample_t_s=0.8,
                    caption_style=style,
                    title_banner="Worker Thread Safe Title",
                )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t = threading.Thread(target=_worker)
    t.start()
    t.join(timeout=10.0)
    assert not errors
    assert out_jpg.is_file()
    with Image.open(out_jpg) as img:
        assert img.size == (360, 640)
        arr = np.asarray(img)
        assert not np.all(arr == 30)


def test_repurpose_video_adjusts_shorts_social_max_duration_per_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import video_postprocess as vp

    src = tmp_path / "src.mp4"
    src.write_bytes(b"fake-video")
    seen_profiles: dict[str, object] = {}

    monkeypatch.setattr(
        vp,
        "preflight_check_video_operation",
        lambda *a, **k: SimpleNamespace(
            ok=True, warnings=[], to_dict=lambda: {"ok": True}, format_errors=lambda: ""
        ),
    )
    monkeypatch.setattr(
        vp,
        "probe_media_streams",
        lambda _p: {
            "ok": True,
            "duration_s": 120.0,
            "audio_codec": "aac",
            "video_codec": "h264",
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "errors": [],
        },
    )

    def _fake_render(*_a, out_path: Path, **_k):
        out_path.write_bytes(b"rendered")
        return {"frames_rendered": 10, "shot_cuts_detected": 0}

    monkeypatch.setattr(vp, "_render_piped_video", _fake_render)

    def _fake_qc(_path, *, profile):
        seen_profiles[current_platform] = profile
        return SimpleNamespace(ok=True, to_dict=lambda: {"ok": True})

    monkeypatch.setattr(vp, "run_video_quality_gates", _fake_qc)

    for platform, expected_max in (
        ("youtube_shorts", 60.5),
        ("instagram_reels", 90.5),
        ("x_square", 140.5),
    ):
        current_platform = platform
        out = tmp_path / f"out_{platform}.mp4"
        vp.repurpose_video(
            src,
            out,
            platform=platform,
            overwrite=True,
            verify=True,
            save_safe_area_preview=False,
        )
        prof = seen_profiles[platform]
        assert prof.name == "shorts_social"
        assert prof.max_duration_s == pytest.approx(expected_max)


def test_render_piped_video_uses_cap_grab_for_small_forward_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cv2
    from annolid.services import video_postprocess as vp

    class _FakeCap:
        def __init__(self, _path: str) -> None:
            self.set_calls: list[float] = []
            self.grab_calls = 0
            self.read_calls = 0
            self._pos = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 60.0
            return 0.0

        def set(self, prop: int, val: float) -> bool:
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.set_calls.append(val)
                self._pos = int(val)
            return True

        def grab(self) -> bool:
            self.grab_calls += 1
            self._pos += 1
            return True

        def read(self):
            self.read_calls += 1
            self._pos += 1
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def release(self) -> None:
            return None

    created_caps: list[_FakeCap] = []

    def _cap_factory(path: str) -> _FakeCap:
        cap = _FakeCap(path)
        created_caps.append(cap)
        return cap

    class _FakeStdin:
        def write(self, _data: bytes) -> None:
            return None

        def close(self) -> None:
            return None

    class _FakeProc:
        def __init__(self, cmd, **_kw) -> None:
            self.stdin = _FakeStdin()
            Path(cmd[-1]).write_bytes(b"pass1")

        def wait(self, timeout=None) -> int:
            return 0

    def _fake_run(cmd, **_kw):
        Path(cmd[-1]).write_bytes(b"pass2")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(cv2, "VideoCapture", _cap_factory)
    monkeypatch.setattr(vp.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(vp.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(vp.subprocess, "run", _fake_run)

    # 60 fps source -> 15 fps output (4-frame stride) starting at 2.0s (frame 120)
    vp._render_piped_video(
        source_path=tmp_path / "src.mp4",
        out_path=tmp_path / "out.mp4",
        start_s=2.0,
        end_s=2.4,  # 6 output frames at 15fps: src_idx = 120, 124, 128, 132, 136, 140
        width=64,
        height=64,
        fps=15.0,
        framing="center_crop",
        preset=get_platform_preset("x_square"),
        cues=[SrtCue(1, 0.0, 1.0, "Stride test")],
        caption_style="pill",
        title_banner="Banner",
        crf=20,
        encode_preset="ultrafast",
        target_lufs=None,
        has_audio=False,
        soft_srt_path=None,
        safe_area_preview_path=None,
    )
    cap = created_caps[0]
    # Only the initial jump to frame 120 (>30) should seek; the 5 subsequent +4 steps must use grab()
    assert cap.set_calls == [120.0]
    assert cap.grab_calls == 5 * 3
    assert cap.read_calls == 6


def test_trim_silence_rejects_audio_only_input_in_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import video_postprocess as vp
    from annolid.services import video_quality as vq

    audio_only = tmp_path / "speech.wav"
    audio_only.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    out_mp4 = tmp_path / "trimmed.mp4"

    monkeypatch.setattr(vq.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        vq,
        "probe_media_streams",
        lambda p, **_k: {
            "ok": True,
            "path": str(p),
            "size_bytes": 16,
            "duration_s": 3.0,
            "video_codec": "",
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "audio_codec": "pcm_s16le",
            "errors": [],
        },
    )
    monkeypatch.setattr(
        vp,
        "detect_silence_intervals",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("detect_silence_intervals should not run for audio-only")
        ),
    )

    with pytest.raises(ValueError, match="NO_VIDEO_STREAM"):
        vp.trim_silence(audio_only, out_mp4, overwrite=True)


# ---------------------------------------------------------------------------
# 3. explainer_video_board.py & explainer_motion_core.py
# ---------------------------------------------------------------------------


def test_explainer_latex_parser_delimiters_braces_dimen_arrows_and_lru(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.services import explainer_motion_core as mcore
    from annolid.services import explainer_video_board as board

    # A. left_override must not overwrite bmatrix or leave unmatched \right
    toks_bm = board._parse_composite_latex_tokens(
        r"\left(\begin{bmatrix} 1 \\ 2 \end{bmatrix} + \mathbf{v}\right)"
    )
    envs_bm = [t for t in toks_bm if t["kind"] == "env"]
    assert len(envs_bm) == 1
    assert envs_bm[0]["env"] == "bmatrix"
    assert envs_bm[0]["brackets"] == "square"
    assert toks_bm[0]["kind"] == "tex" and r"\left(" in toks_bm[0]["tex"]
    assert toks_bm[-1]["kind"] == "tex" and r"\right)" in toks_bm[-1]["tex"]

    # Delimiterless array WITHOUT immediate \right must NOT absorb \left[
    toks_unmatched = board._parse_composite_latex_tokens(
        r"\left[\begin{array}{cc} 1 & 2 \end{array} + x\right]"
    )
    envs_un = [t for t in toks_unmatched if t["kind"] == "env"]
    assert len(envs_un) == 1 and envs_un[0]["brackets"] == "none"

    # Delimiterless array WITH immediate matching \right] absorbs both cleanly
    toks_matched = board._parse_composite_latex_tokens(
        r"\left[\begin{array}{cc|c} 1 & 2 & 3 \end{array}\right]"
    )
    assert len(toks_matched) == 1
    assert toks_matched[0]["kind"] == "env"
    assert toks_matched[0]["brackets"] == "square"

    # B. Brace depth tracking prevents mid-command split inside \frac{...}{...}
    toks_frac_ub = board._parse_composite_latex_tokens(
        r"\frac{\underbrace{a+b}_{s}}{2}"
    )
    assert len(toks_frac_ub) == 1 and toks_frac_ub[0]["kind"] == "tex"
    assert toks_frac_ub[0]["tex"] == r"\frac{\underbrace{a+b}_{s}}{2}"

    toks_frac_bm = board._parse_composite_latex_tokens(
        r"\frac{\begin{bmatrix}1\\2\end{bmatrix}}{2}"
    )
    assert len(toks_frac_bm) == 1 and toks_frac_bm[0]["kind"] == "tex"

    # C. _split_top_level_matrix_rows only strips valid TeX dimen brackets
    rows_dimen = board._split_top_level_matrix_rows(
        r"a & b \\[4.5pt] c & d \\[-2em] e & f"
    )
    assert rows_dimen == [["a", "b"], ["c", "d"], ["e", "f"]]

    rows_interval = board._split_top_level_matrix_rows(
        r"x & x > 0 \\ [0,1] & \text{else}"
    )
    assert rows_interval == [["x", "x > 0"], ["[0,1]", r"\text{else}"]]

    # D. _replace_arrow_cmd skips escaped braces & \text{...} handles nested braces
    replaced_arrow = board._replace_arrow_cmd(
        r"A \xrightarrow[\{lo\}]{\{x\} + {y}} B", "xrightarrow", r"\longrightarrow"
    )
    assert replaced_arrow == r"A \longrightarrow B"

    norm_text = board._normalize_mathtext_for_mpl(r"\text{set \{a, b\} with {nested}}")
    assert r"\mathrm{set\ \{a,\ b\}\ with\ {nested}}" in norm_text

    # E. Bounded LRU _LATEX_CACHE
    from annolid.services import explainer_latex as elatex

    assert isinstance(board._LATEX_CACHE, OrderedDict)
    assert board._LATEX_CACHE is elatex._LATEX_CACHE
    saved_cache = OrderedDict(board._LATEX_CACHE)
    board._LATEX_CACHE.clear()
    try:
        monkeypatch.setattr(elatex, "_LATEX_CACHE_MAX_SIZE", 3)
        monkeypatch.setattr(
            elatex,
            "_render_latex_with_axis",
            lambda tex, **_kw: (f"img:{tex}", 10.0),
        )
        board.render_latex_qimage("a")
        board.render_latex_qimage("b")
        board.render_latex_qimage("c")
        # Touch 'a' so 'b' becomes LRU
        assert board.render_latex_qimage("a") == "img:a"
        board.render_latex_qimage("d")
        assert len(board._LATEX_CACHE) == 3
        keys = [k[0] for k in board._LATEX_CACHE]
        assert "b" not in keys and set(keys) == {"a", "c", "d"}
    finally:
        board._LATEX_CACHE.clear()
        board._LATEX_CACHE.update(saved_cache)

    # F. Display-math $$...$$ tokens produce no stray "$"
    tokens = mcore._split_inline_math_tokens(
        r"Energy $$E = mc^2$$ plus $p = mv$ costs \$5."
    )
    assert tokens == [
        ("text", "Energy "),
        ("math", "E = mc^2"),
        ("text", " plus "),
        ("math", "p = mv"),
        ("text", " costs $5."),
    ]
    assert all("$" not in val for kind, val in tokens if kind == "math")


# ---------------------------------------------------------------------------
# 4. explainer_video_narration.py: peak normalization & cache freshness
# ---------------------------------------------------------------------------


def test_narration_uniform_peak_normalization_and_cache_freshness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import explainer_video_narration as nar
    from annolid.services.voice_service import SpeechSynthesisResult
    from annolid.utils import tts_settings

    cfg_dir = tmp_path / ".annolid"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", cfg_dir)
    monkeypatch.setattr(tts_settings, "_SETTINGS_FILE", cfg_dir / "tts_settings.json")
    tts_settings.save_tts_settings(
        {"engine": "kokoro", "voice": "af_heart", "speed": 1.0, "lang": "en-us"}
    )

    calls: list[str] = []

    def _fake_synth(text: str, *, settings=None, **_kw):
        calls.append(text)
        sr = 24000
        t = np.linspace(0.0, 0.30, int(sr * 0.30), dtype=np.float32)
        # Deliberately different raw amplitudes between beat 1 and beat 2
        amp = 0.15 if "First" in text else 0.75
        return SpeechSynthesisResult(
            samples=amp * np.sin(2.0 * np.pi * 300.0 * t),
            sample_rate=sr,
            duration_s=0.30,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", _fake_synth)

    out_dir = tmp_path / "nar_out"
    base_scenes = [
        nar.ExplainerSceneSpec(
            id="s1",
            chapter_title="Chapter One",
            short_tab="Ch1",
            lead_in_s=0.1,
            tail_pad_s=0.1,
            beats=(
                nar.BeatSpec("b1", "First beat caption.", pause_after_s=0.2),
                nar.BeatSpec("b2", "Second beat caption.", pause_after_s=0.2),
            ),
        )
    ]

    res1 = nar.synthesize_beat_narration(base_scenes, out_dir, add_chimes=True)
    assert len(calls) == 2

    # Both beats in master_audio.wav must have matching peak amplitude (no 5x jump!)
    master_loaded = nar._read_mono_wav_float32(res1.master_audio_path)
    assert master_loaded is not None
    master_wav, sr = master_loaded
    b1_rec, b2_rec = res1.timeline["scenes"][0]["beats"]
    seg1 = master_wav[int(b1_rec["start_s"] * sr) : int(b1_rec["end_s"] * sr)]
    seg2 = master_wav[int(b2_rec["start_s"] * sr) : int(b2_rec["end_s"] * sr)]
    peak1 = float(np.max(np.abs(seg1)))
    peak2 = float(np.max(np.abs(seg2)))
    assert abs(peak1 - peak2) / max(peak1, peak2) < 0.03

    # Exact reuse hits cache (zero TTS calls)
    calls.clear()
    reused = nar.synthesize_beat_narration(
        base_scenes, out_dir, reuse_existing=True, add_chimes=True
    )
    assert calls == []
    assert reused.total_duration_s == pytest.approx(res1.total_duration_s)

    # Changing lead_in_s invalidates timeline cache (even while reusing beat WAVs)
    longer_lead = [
        nar.ExplainerSceneSpec(
            id="s1",
            chapter_title="Chapter One",
            short_tab="Ch1",
            lead_in_s=0.6,
            tail_pad_s=0.1,
            beats=base_scenes[0].beats,
        )
    ]
    res_lead = nar.synthesize_beat_narration(
        longer_lead, out_dir, reuse_existing=True, add_chimes=True
    )
    assert res_lead.total_duration_s > res1.total_duration_s + 0.4

    # Changing tail_pad_s invalidates timeline cache
    longer_tail = [
        nar.ExplainerSceneSpec(
            id="s1",
            chapter_title="Chapter One",
            short_tab="Ch1",
            lead_in_s=0.6,
            tail_pad_s=0.8,
            beats=base_scenes[0].beats,
        )
    ]
    res_tail = nar.synthesize_beat_narration(
        longer_tail, out_dir, reuse_existing=True, add_chimes=True
    )
    assert res_tail.total_duration_s > res_lead.total_duration_s + 0.5

    # Changing pause_after_s invalidates timeline cache
    longer_pause = [
        nar.ExplainerSceneSpec(
            id="s1",
            chapter_title="Chapter One",
            short_tab="Ch1",
            lead_in_s=0.6,
            tail_pad_s=0.8,
            beats=(
                nar.BeatSpec("b1", "First beat caption.", pause_after_s=0.9),
                nar.BeatSpec("b2", "Second beat caption.", pause_after_s=0.2),
            ),
        )
    ]
    res_pause = nar.synthesize_beat_narration(
        longer_pause, out_dir, reuse_existing=True, add_chimes=True
    )
    assert res_pause.total_duration_s > res_tail.total_duration_s + 0.5

    # Changing add_chimes invalidates timeline cache
    res_no_chimes = nar.synthesize_beat_narration(
        longer_pause, out_dir, reuse_existing=True, add_chimes=False
    )
    assert res_no_chimes.timeline["add_chimes"] is False

    # Changing chapter_title invalidates timeline cache
    renamed_ch = [
        nar.ExplainerSceneSpec(
            id="s1",
            chapter_title="Renamed Chapter",
            short_tab="Ch1",
            lead_in_s=0.6,
            tail_pad_s=0.8,
            beats=longer_pause[0].beats,
        )
    ]
    res_title = nar.synthesize_beat_narration(
        renamed_ch, out_dir, reuse_existing=True, add_chimes=False
    )
    assert res_title.timeline["scenes"][0]["chapter_title"] == "Renamed Chapter"

    # Changing caption (even with identical tts) updates captions.srt
    new_caption = [
        nar.ExplainerSceneSpec(
            id="s1",
            chapter_title="Renamed Chapter",
            short_tab="Ch1",
            lead_in_s=0.6,
            tail_pad_s=0.8,
            beats=(
                nar.BeatSpec(
                    "b1",
                    "Updated display caption.",
                    tts="First beat caption.",
                    pause_after_s=0.9,
                ),
                nar.BeatSpec("b2", "Second beat caption.", pause_after_s=0.2),
            ),
        )
    ]
    res_cap = nar.synthesize_beat_narration(
        new_caption, out_dir, reuse_existing=True, add_chimes=False
    )
    assert "Updated display caption." in res_cap.captions_path.read_text(
        encoding="utf-8"
    )

    # Explicit voice override invalidates cache and re-synthesizes
    calls.clear()
    res_voice = nar.synthesize_beat_narration(
        new_caption, out_dir, reuse_existing=True, add_chimes=False, voice="am_michael"
    )
    assert len(calls) == 2
    assert res_voice.timeline["voice"] == "am_michael"


# ---------------------------------------------------------------------------
# 5. explainer_video_kit.py & cinema_video_kit.py Pass-1 cleanup
# ---------------------------------------------------------------------------


def test_explainer_video_kit_pass1_broken_pipe_preserves_stderr_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import explainer_video_kit as kit

    class _BrokenStdin:
        def write(self, _data: bytes) -> None:
            raise BrokenPipeError("broken pipe on write")

        def close(self) -> None:
            raise BrokenPipeError("broken pipe on close")

    class _FailPopen:
        def __init__(self, cmd, **_kw) -> None:
            self.stdin = _BrokenStdin()
            stderr_fh = _kw.get("stderr")
            if stderr_fh is not None:
                stderr_fh.write(b"FATAL_FFMPEG_X264_ERROR_MESSAGE")
                stderr_fh.flush()
            Path(cmd[-1]).write_bytes(b"partial-pass1")

        def wait(self) -> int:
            return 1

    monkeypatch.setattr(kit.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(kit.subprocess, "Popen", _FailPopen)

    scenes = [
        kit.ExplainerSceneSpec(
            id="s1",
            chapter_title="S1",
            short_tab="S1",
            lead_in_s=0.05,
            tail_pad_s=0.05,
            beats=(kit.BeatSpec("b1", "Short beat."),),
        )
    ]
    out_dir = tmp_path / "exp_fail"
    with pytest.raises(RuntimeError, match="FATAL_FFMPEG_X264_ERROR_MESSAGE"):
        kit.render_explainer_video(
            scenes,
            {"s1": lambda _p, _t, _b: None},
            out_dir,
            title="Fail Test",
            output_filename="out.mp4",
            silent=True,
            fps=5,
            verify=False,
        )
    assert not (out_dir / ".out.pass1.part.mp4").exists()


def test_cinema_video_kit_pass1_failure_ends_painter_reaps_proc_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.services import cinema_video_kit as ckit

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    out_mp4 = tmp_path / "reel.mp4"
    tmp_mp4 = tmp_path / ".reel.pass1.part.mp4"

    state = {"killed": False, "wait_timeouts": []}

    class _FakeStdin:
        closed = False

        def write(self, _data: bytes) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    class _FakeProc:
        def __init__(self, cmd, **_kw) -> None:
            self.stdin = _FakeStdin()
            self._alive = True
            Path(cmd[-1]).write_bytes(b"partial")

        def poll(self):
            return None if self._alive else -9

        def kill(self) -> None:
            state["killed"] = True
            self._alive = False

        def wait(self, timeout=None) -> int:
            state["wait_timeouts"].append(timeout)
            return -9

    monkeypatch.setattr(ckit.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(ckit.subprocess, "Popen", _FakeProc)

    def _boom_renderer(_p, _fi, _t) -> None:
        raise RuntimeError("renderer crash")

    with pytest.raises(RuntimeError, match="renderer crash"):
        ckit.encode_cinema_video_two_pass(
            _boom_renderer,
            out_mp4=out_mp4,
            audio_wav=wav,
            duration_s=0.2,
            fps=5,
            width=64,
            height=64,
            verify=False,
        )

    assert state["killed"] is True
    assert 5 in state["wait_timeouts"]
    assert not tmp_mp4.exists()


# ---------------------------------------------------------------------------
# 6. realtime sources, mediapipe_engine, perception & recorder
# ---------------------------------------------------------------------------


def test_async_remote_video_player_disconnect_does_not_deadlock() -> None:
    from annolid.realtime.config import Config
    from annolid.realtime.protocol import RecordingStateManager
    from annolid.realtime.sources import AsyncRemoteVideoPlayer

    class _BlockingReader:
        def at_eof(self) -> bool:
            return False

        async def readexactly(self, _n: int) -> bytes:
            await asyncio.sleep(60.0)
            return b""

    class _DummyWriter:
        def __init__(self) -> None:
            self.closed = False

        def is_closing(self) -> bool:
            return self.closed

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            return None

    async def _run() -> None:
        cfg = Config()
        player = AsyncRemoteVideoPlayer(cfg, RecordingStateManager(cfg))
        player.reader = _BlockingReader()  # type: ignore[assignment]
        writer = _DummyWriter()
        player.writer = writer  # type: ignore[assignment]
        player._is_active = True
        player._listener_task = asyncio.create_task(player._listen_for_messages())
        await asyncio.sleep(0.02)

        # Must finish promptly without deadlocking on self._connection_lock
        await asyncio.wait_for(player.disconnect(), timeout=2.0)
        assert player._is_active is False
        assert player._listener_task is None
        assert writer.closed is True

    asyncio.run(_run())


def test_mediapipe_engine_forwards_confidence_and_copies_mask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.realtime.mediapipe_engine import MediaPipeEngine

    created_opts: list[dict[str, object]] = []
    source_mask = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    class _FakeMask:
        def numpy_view(self) -> np.ndarray:
            return source_mask

    class _FakeDetector:
        def __init__(self, opts) -> None:
            self.opts = opts
            self.closed = False

        def detect(self, _img):
            lm = SimpleNamespace(x=0.5, y=0.5, visibility=0.9)
            return SimpleNamespace(
                pose_landmarks=[[lm] * 33],
                segmentation_masks=[_FakeMask()],
            )

        def close(self) -> None:
            self.closed = True

    fake_mp = SimpleNamespace(
        ImageFormat=SimpleNamespace(SRGB=1),
        Image=lambda **_kw: object(),
    )
    fake_python = SimpleNamespace(BaseOptions=lambda **kw: kw)

    def _pose_opts(**kw):
        created_opts.append(kw)
        return kw

    fake_vision = SimpleNamespace(
        RunningMode=SimpleNamespace(IMAGE="IMAGE"),
        PoseLandmarkerOptions=_pose_opts,
        PoseLandmarker=SimpleNamespace(create_from_options=_FakeDetector),
    )

    engine = MediaPipeEngine.__new__(MediaPipeEngine)
    engine.mp = fake_mp
    engine.python = fake_python
    engine.vision = fake_vision
    engine.model_identifier = "mediapipe_pose"
    engine.model_path = tmp_path / "pose.task"
    engine.detector = None
    engine._init_detector(0.77)

    assert created_opts[-1]["min_pose_detection_confidence"] == pytest.approx(0.77)

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    res = engine(frame, conf=0.88)
    assert created_opts[-1]["min_pose_detection_confidence"] == pytest.approx(0.88)
    assert res[0].segmentation_mask is not None
    # Mutating underlying MediaPipe buffer must NOT mutate the copied mask
    source_mask[0, 0] = 999.0
    assert float(res[0].segmentation_mask[0, 0]) == pytest.approx(1.0)


def test_detection_segment_recorder_tracks_monotonic_duration_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from annolid.realtime.config import Config
    from annolid.realtime.recorder import DetectionSegmentRecorder

    class _StubWriter:
        def __init__(self, path: str, *_a) -> None:
            self.path = Path(path)
            self.path.write_bytes(b"ok")

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def write(self, _frame) -> None:
            return None

        def release(self) -> None:
            return None

    monkeypatch.setattr("annolid.realtime.recorder.cv2.VideoWriter", _StubWriter)
    monkeypatch.setattr(
        "annolid.realtime.recorder.cv2.VideoWriter_fourcc", lambda *_a: 0
    )

    cfg = Config(
        save_detection_segments=True,
        detection_segment_targets=["person"],
        detection_segment_output_dir=str(tmp_path),
        detection_segment_prebuffer_sec=0.5,
        detection_segment_postbuffer_sec=1.0,
        detection_segment_min_duration_sec=0.2,
        detection_segment_max_duration_sec=10.0,
        max_fps=10.0,
    )
    recorder = DetectionSegmentRecorder(cfg)
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    # Simulate wall clock stepping backward while monotonic clock advances normally
    recorder.update(frame, 10.0, ["person"], wall_timestamp=1_700_000_100.0)
    recorder.update(frame, 11.2, [], wall_timestamp=1_699_996_500.0)
    completed = recorder.pop_completed_segments()
    assert len(completed) == 1
    assert completed[0]["duration_sec"] == pytest.approx(1.2)


# ---------------------------------------------------------------------------
# 7. bpod_interface.py
# ---------------------------------------------------------------------------


def test_bpod_state_machine_guards_and_controller_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.hardware.bpod import bpod_interface as bi

    class _FakeSerial:
        def __init__(self, payload: bytes = b"") -> None:
            self._buf = bytearray(payload)
            self.is_open = True
            self.closed = False
            self.writes: list[bytes] = []

        def write(self, data: bytes) -> int:
            self.writes.append(bytes(data))
            return len(data)

        def read(self, n: int = 1) -> bytes:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

        def close(self) -> None:
            self.is_open = False
            self.closed = True

    monkeypatch.setattr(bi.time, "sleep", lambda _s: None)

    # 1. get_module_info requires hardware_config first
    sm = bi.BpodStateMachine("/dev/ttyFake")
    monkeypatch.setattr(bi.serial, "Serial", lambda *_a, **_kw: _FakeSerial())
    sm.connect()
    with pytest.raises(RuntimeError, match="Hardware configuration"):
        sm.get_module_info()

    # 2. Unknown info_type fails fast with clear error
    bad_mod_payload = (
        bytes([1])  # module_connected
        + struct.pack("<I", 1)  # firmware version
        + bytes([1])
        + b"A"  # name
        + bytes([1])  # more_info_follows = 1
        + b"Z"  # unknown info_type
    )
    sm.hardware_config = {"nInputs": 0, "outputDescriptionArray": b"U"}
    sm.n_modules = 1
    monkeypatch.setattr(
        bi.serial, "Serial", lambda *_a, **_kw: _FakeSerial(bad_mod_payload)
    )
    sm.connect()
    with pytest.raises(RuntimeError, match="Unknown Bpod module info_type"):
        sm.get_module_info()

    # 3. Unset timestamp_transmission_scheme raises clear error in _read_trial_events
    sm.timestamp_transmission_scheme = None
    with pytest.raises(RuntimeError, match="Timestamp transmission scheme"):
        sm._read_trial_events()

    # 4. send_message_to_module validates len(message) <= 255
    with pytest.raises(ValueError, match="255"):
        sm.send_message_to_module(0, b"x" * 256)

    # 5. BpodController.connect closes existing open serial & passes baudrate/timeout directly
    old_conn = _FakeSerial()
    new_conn = _FakeSerial()
    serial_mock = MagicMock(return_value=new_conn)
    monkeypatch.setattr(bi.serial, "Serial", serial_mock)

    ctrl = bi.BpodController("/dev/ttyUSB0", baudrate=230400, timeout=2.5)
    ctrl.serial_connection = old_conn
    res_conn = ctrl.connect()
    assert old_conn.closed is True
    assert res_conn is new_conn
    serial_mock.assert_called_once_with("/dev/ttyUSB0", baudrate=230400, timeout=2.5)


# ---------------------------------------------------------------------------
# 8. large_image: common, openslide_backend, tifffile_backend, registry
# ---------------------------------------------------------------------------


def test_large_image_shared_vmin_vmax_and_openslide_suffixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.io.large_image import common, openslide_backend, registry

    # Shared vmin/vmax contrast mapping
    tile_a = np.array([[0, 1000], [500, 1000]], dtype=np.uint16)
    tile_b = np.array([[0, 1000], [2000, 4000]], dtype=np.uint16)
    norm_a = common.normalize_array_to_uint8(tile_a, vmin=0.0, vmax=4000.0)
    norm_b = common.normalize_array_to_uint8(tile_b, vmin=0.0, vmax=4000.0)
    assert int(norm_a[0, 1]) == int(norm_b[0, 1]) == 63
    assert int(norm_b[1, 1]) == 255

    # Default local min/max preserved when vmin/vmax omitted
    local_a = common.normalize_array_to_uint8(tile_a)
    assert int(local_a[0, 1]) == 255

    qimg_a = common.array_to_qimage(tile_a, vmin=0.0, vmax=4000.0)
    assert qimg_a.width() == 2 and qimg_a.height() == 2
    assert qimg_a.pixelColor(1, 0).red() == 63

    # Expanded OPENSLIDE_SUFFIXES
    for ext in (
        ".svs",
        ".ndpi",
        ".vms",
        ".vmu",
        ".scn",
        ".mrxs",
        ".svslide",
        ".bif",
        ".qptiff",
        ".tif",
        ".ome.tiff",
    ):
        assert ext in common.OPENSLIDE_SUFFIXES
        assert common.is_openslide_path(f"slide{ext}")

    # OpenSlideBackend.can_handle + sniff_large_image accept native whole-slide formats
    slide_path = tmp_path / "tissue.ndpi"
    slide_path.write_bytes(b"fake-ndpi")

    class _FakeOpenSlide:
        dimensions = (10000, 8000)
        level_count = 3

        def __init__(self, _path: str) -> None:
            return None

        @staticmethod
        def detect_format(_path: str) -> str:
            return "hamamatsu"

        def close(self) -> None:
            return None

    fake_os_mod = SimpleNamespace(OpenSlide=_FakeOpenSlide)
    monkeypatch.setattr(
        openslide_backend.OpenSlideBackend,
        "_import_openslide",
        staticmethod(lambda: fake_os_mod),
    )

    assert openslide_backend.OpenSlideBackend().can_handle(slide_path) is True
    sniffed = registry.sniff_large_image(slide_path)
    assert sniffed["openslide_compatible"] is True
    assert sniffed["recommended_backend"] == "openslide"
    assert sniffed["width"] == 10000
    assert sniffed["levels"] == 3


def test_multi_ifd_pyramidal_tiff_and_zarr_chunk_reader_and_bounded_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tifffile = pytest.importorskip("tifffile")
    from annolid.io.large_image import registry
    from annolid.io.large_image.tifffile_backend import TiffFileBackend

    # 1. Multi-IFD pyramidal TIFF (len(tif.pages) == len(series.levels) == 2, axes='YXS')
    pyr_path = tmp_path / "multi_ifd_pyr.tif"
    lvl0 = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    lvl1 = lvl0[::2, ::2]
    with tifffile.TiffWriter(pyr_path) as tw:
        tw.write(lvl0, tile=(64, 64), compression="zlib")
        tw.write(lvl1, subfiletype=1, tile=(64, 64), compression="zlib")

    with TiffFileBackend(pyr_path) as backend:
        meta = backend.probe()
        assert meta is not None
        assert meta.levels == 2
        assert meta.page_count == 1
        caps = backend.capabilities()
        assert caps.supports_pages is False
        assert caps.supports_pyramids is True

        # Chunked zarr read fetches region accurately without populating full _level_array_cache
        region = backend.read_region(16, 20, 32, 24, level=0)
        assert np.array_equal(region, lvl0[20:44, 16:48])
        assert 0 not in backend._level_array_cache

    sniffed = registry.sniff_large_image(pyr_path)
    assert sniffed["page_count"] == 1
    assert sniffed["is_pyramidal"] is True

    # 2. Pure-tifffile tiled reader works even when optional zarr is unavailable
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "zarr", None)
        with TiffFileBackend(pyr_path) as no_zarr_backend:
            # Cross-tile region on level 0 and clamped edge region on level 1
            cross = no_zarr_backend.read_region(48, 50, 40, 36, level=0)
            assert np.array_equal(cross, lvl0[50:86, 48:88])
            assert 0 not in no_zarr_backend._level_array_cache

            edge_l1 = no_zarr_backend.read_region(110, 100, 40, 50, level=1)
            assert np.array_equal(edge_l1, lvl1[100:128, 110:128])
            assert 1 not in no_zarr_backend._level_array_cache

        # Planar RGB (planarconfig='separate') and non-tile-aligned 16-bit grayscale
        planar_path = tmp_path / "planar_tiled.tif"
        planar_arr = np.arange(3 * 130 * 150, dtype=np.uint8).reshape(3, 130, 150)
        with tifffile.TiffWriter(planar_path) as tw:
            tw.write(
                planar_arr,
                tile=(64, 64),
                compression="zlib",
                planarconfig="separate",
            )
        with TiffFileBackend(planar_path) as planar_backend:
            reg_planar = planar_backend.read_region(50, 60, 110, 80, level=0)
            expected_planar = np.moveaxis(planar_arr[:, 60:130, 50:150], 0, -1)
            assert np.array_equal(reg_planar, expected_planar)
            assert 0 not in planar_backend._level_array_cache

        gray16_path = tmp_path / "gray16_tiled.tif"
        gray16_arr = np.arange(130 * 150, dtype=np.uint16).reshape(130, 150)
        with tifffile.TiffWriter(gray16_path) as tw:
            tw.write(gray16_arr, tile=(64, 64), compression="zlib")
        with TiffFileBackend(gray16_path) as gray16_backend:
            reg_gray = gray16_backend.read_region(55, 62, 100, 75, level=0)
            assert reg_gray.dtype == np.uint16
            assert np.array_equal(reg_gray, gray16_arr[62:130, 55:150])
            assert 0 not in gray16_backend._level_array_cache
            # Out-of-bounds read returns empty 2D array with matching dtype
            empty_gray = gray16_backend.read_region(200, 200, 16, 16, level=0)
            assert empty_gray.shape == (0, 0)
            assert empty_gray.dtype == np.uint16

    # 3. Bounded fallback level cache does not cache oversized arrays
    with TiffFileBackend(pyr_path, max_level_cache_bytes=1024) as small_cache_backend:
        monkeypatch.setattr(
            small_cache_backend, "_memmap_level_array", lambda level=0: None
        )
        monkeypatch.setattr(
            small_cache_backend,
            "_read_region_via_zarr",
            lambda *a, **k: None,
        )
        monkeypatch.setattr(
            small_cache_backend,
            "_read_region_via_tiles",
            lambda *a, **k: None,
        )
        reg2 = small_cache_backend.read_region(0, 0, 16, 16, level=0)
        assert reg2.shape == (16, 16, 3)
        assert len(small_cache_backend._level_array_cache) == 0


def test_qt_and_pillow_backends_cache_clamp_and_convert_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.io.large_image.registry import PillowImageBackend, QtImageBackend
    from annolid.services.explainer_video_board import ensure_offscreen_qt_app

    ensure_offscreen_qt_app()

    # Palette PNG ("P") and CMYK TIFF ("CMYK")
    pal_path = tmp_path / "palette.png"
    pal_img = Image.new("RGB", (20, 16), (120, 180, 240)).convert("P")
    pal_img.save(pal_path)

    cmyk_path = tmp_path / "cmyk.tif"
    cmyk_img = Image.new("CMYK", (20, 16), (0, 255, 255, 0))
    cmyk_img.save(cmyk_path)

    open_calls = 0
    orig_open = Image.open

    def _counting_open(*args, **kwargs):
        nonlocal open_calls
        open_calls += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", _counting_open)

    with PillowImageBackend(pal_path) as pb:
        tile1 = pb.read_region(16, 12, 20, 20)
        tile2 = pb.read_region(0, 0, 8, 8)
        assert tile1.mode == "RGB"
        assert tile1.size == (4, 4)  # Clamped to image bounds, no black padding
        assert tile2.size == (8, 8)
        assert open_calls == 1  # Decoded image cached across multiple reads

    with PillowImageBackend(cmyk_path) as pb_cmyk:
        tile_cmyk = pb_cmyk.read_region(15, 10, 20, 20)
        assert tile_cmyk.mode == "RGB"
        assert tile_cmyk.size == (5, 6)

    with QtImageBackend(pal_path) as qb:
        qtile = qb.read_region(16, 12, 20, 20)
        assert (qtile.width(), qtile.height()) == (4, 4)
        assert qb._cached_qimage is not None


# ---------------------------------------------------------------------------
# 9. depth/run.py & depth/utils/dc_utils.py
# ---------------------------------------------------------------------------


def test_depth_streaming_and_atomic_ndjson_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from annolid.depth import run as depth_run

    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"fake-video")
    out_dir = tmp_path / "depth_out"

    writer_frames: list[np.ndarray] = []

    class _FakeWriter:
        def __init__(self) -> None:
            self.closed = False

        def append_data(self, frame: np.ndarray) -> None:
            writer_frames.append(frame)

        def close(self) -> None:
            self.closed = True

    def _fake_iterate_frames(_path, **_kw):
        def _gen():
            for i in range(3):
                # Verify previous frame was already streamed to video writer before yielding next
                assert len(writer_frames) == i
                yield np.full((8, 10, 3), i * 20, dtype=np.uint8)

        return _gen(), 15.0, [0, 1, 2]

    class _FakeStreamingModel:
        def infer_video_depth_one(self, frame, **_kw):
            h, w = frame.shape[:2]
            return np.linspace(1.0, 2.0, h * w, dtype=np.float32).reshape(h, w)

    monkeypatch.setattr(depth_run, "ensure_checkpoints", lambda *_a, **_k: None)
    monkeypatch.setattr(depth_run, "_iterate_frames", _fake_iterate_frames)
    monkeypatch.setattr(
        depth_run, "_load_model", lambda *_a, **_k: _FakeStreamingModel()
    )
    monkeypatch.setattr(
        depth_run.imageio, "get_writer", lambda *_a, **_k: _FakeWriter()
    )

    # Run twice into the same output_dir -> depth.ndjson must have 3 lines, NOT 6!
    for _ in range(2):
        writer_frames.clear()
        res = depth_run.run_video_depth_anything(
            str(video_path),
            str(out_dir),
            streaming=True,
            save_depth_video=True,
            save_point_clouds=True,
            save_point_cloud_ply=True,
            save_npz=False,
        )
        assert len(writer_frames) == 3
        assert len(res["point_cloud_csv"]) == 3
        assert len(res["point_cloud_ply"]) == 3

    ndjson_lines = [
        ln
        for ln in (out_dir / "depth.ndjson").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(ndjson_lines) == 3
    assert list(out_dir.glob(".depth.*.tmp")) == []


def test_dc_utils_save_video_guards_constant_depth_and_zero_fps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.depth.utils import dc_utils

    captured: dict[str, object] = {"frames": []}

    class _CaptureWriter:
        def append_data(self, frame: np.ndarray) -> None:
            captured["frames"].append(frame)

        def close(self) -> None:
            captured["closed"] = True

    def _fake_get_writer(_path, *, fps, **_kw):
        captured["fps"] = fps
        return _CaptureWriter()

    monkeypatch.setattr(dc_utils.imageio, "get_writer", _fake_get_writer)

    const_depths = np.full((2, 8, 8), 3.14, dtype=np.float32)
    dc_utils.save_video(
        const_depths,
        str(tmp_path / "const.mp4"),
        fps=0,
        is_depths=True,
        grayscale=True,
    )
    assert captured["fps"] == pytest.approx(30.0)
    assert captured["closed"] is True
    assert len(captured["frames"]) == 2
    assert captured["frames"][0].dtype == np.uint8
    assert np.all(captured["frames"][0] == 0)


# ---------------------------------------------------------------------------
# 10. three_d: sam3d_runner_cli, sam3d_client, geometry_io
# ---------------------------------------------------------------------------


def test_sam3d_runner_cli_rgb_mask_and_real_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from annolid.three_d import sam3d_client, sam3d_runner_cli

    rgba_img = tmp_path / "frame.png"
    Image.new("RGBA", (12, 10), (10, 20, 30, 255)).save(rgba_img)
    rgb_mask = tmp_path / "mask.png"
    m_arr = np.zeros((10, 12, 3), dtype=np.uint8)
    m_arr[2:5, 3:7, :] = 255
    Image.fromarray(m_arr, mode="RGB").save(rgb_mask)

    img_arr = sam3d_runner_cli._read_image(rgba_img)
    mask_bool = sam3d_runner_cli._read_mask(rgb_mask)
    assert img_arr.shape == (10, 12, 3)
    assert mask_bool.shape == (10, 12)
    assert mask_bool.dtype == np.bool_
    assert int(mask_bool.sum()) == 12

    # --probe with nonexistent repo-path fails cleanly instead of returning ok=True
    rc = sam3d_runner_cli.main(["--probe", "--repo-path", str(tmp_path / "no_repo")])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False

    # _probe_subprocess passes --repo-path to runner CLI
    captured_cmd: list[str] = []

    def _fake_run(cmd, **_kw):
        captured_cmd.extend(cmd)
        return SimpleNamespace(returncode=0, stdout='{"ok": true}\n', stderr="")

    monkeypatch.setattr(sam3d_client.subprocess, "run", _fake_run)
    cfg = sam3d_client.Sam3DClientConfig(
        repo_path=tmp_path / "sam3d_repo",
        python_executable=sys.executable,
    )
    ok, err = sam3d_client._probe_subprocess(cfg)
    assert ok is True and err is None
    assert "--repo-path" in captured_cmd
    assert str(tmp_path / "sam3d_repo") in captured_cmd


def test_read_ply_rejects_unknown_list_types_and_negative_list_len(
    tmp_path: Path,
) -> None:
    from annolid.three_d.geometry_io import read_ply

    # Unknown count_type -> ValueError (not KeyError)
    bad_count = tmp_path / "bad_count.ply"
    bad_count.write_bytes(
        b"ply\nformat binary_little_endian 1.0\n"
        b"element face 1\nproperty list bogus int vertex_indices\nend_header\n\x00\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="Unsupported PLY list count type"):
        read_ply(bad_count)

    # Unknown item_type -> ValueError (not KeyError)
    bad_item = tmp_path / "bad_item.ply"
    bad_item.write_bytes(
        b"ply\nformat binary_little_endian 1.0\n"
        b"element face 1\nproperty list uchar bogus_item vertex_indices\nend_header\n\x03\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="Unsupported PLY list item type"):
        read_ply(bad_item)

    # Negative list_len -> ValueError
    neg_len = tmp_path / "neg_len.ply"
    neg_len.write_bytes(
        b"ply\nformat binary_little_endian 1.0\n"
        b"element face 1\nproperty list char int vertex_indices\nend_header\n"
        + struct.pack("<b", -1)
    )
    with pytest.raises(ValueError, match="negative PLY list length"):
        read_ply(neg_len)


# ---------------------------------------------------------------------------
# 11. multimodal/molmo.py & agents/tts_router.py
# ---------------------------------------------------------------------------


def test_molmo_lazy_import_device_map_and_process_video_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Lean import check: importing molmo must not pull in torch or transformers
    code = (
        "import sys; import annolid.multimodal.molmo; "
        "bad = [m for m in ('torch', 'transformers') if m in sys.modules]; "
        "assert not bad, f'Eager imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    from annolid.multimodal import molmo

    # load_model_and_processor must NOT call .to(...) when device_map is used
    to_called = False

    class _FakeModel:
        def __init__(self) -> None:
            self.eval_called = False

        def to(self, *_a, **_k):
            nonlocal to_called
            to_called = True
            return self

        def eval(self) -> None:
            self.eval_called = True

    fake_model = _FakeModel()
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: SimpleNamespace()
    )
    fake_transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *_a, **_k: fake_model
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(molmo, "processor", None)
    monkeypatch.setattr(molmo, "model", None)
    monkeypatch.setattr(molmo, "DEVICE", "cpu")

    molmo.load_model_and_processor()
    assert to_called is False
    assert fake_model.eval_called is True

    # process_video creates video_dir and always releases VideoCapture in finally
    import cv2

    released = False

    class _FakeCap:
        def __init__(self, _p: str) -> None:
            self._n = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self):
            self._n += 1
            if self._n == 1:
                return True, np.zeros((16, 16, 3), dtype=np.uint8)
            raise KeyboardInterrupt("abort mid-video")

        def release(self) -> None:
            nonlocal released
            released = True

    monkeypatch.setattr(cv2, "VideoCapture", _FakeCap)
    monkeypatch.setattr(molmo, "describe_image", lambda _img: "mouse exploring")
    saved_paths: list[str] = []
    monkeypatch.setattr(
        molmo,
        "save_caption",
        lambda fn, _shape, _cap: saved_paths.append(fn) or [],
    )

    vid_path = tmp_path / "trial_clip.mp4"
    with pytest.raises(KeyboardInterrupt):
        molmo.process_video(str(vid_path))
    assert (tmp_path / "trial_clip").is_dir()
    assert released is True
    assert len(saved_paths) == 1


def test_tts_router_adjust_pocket_speed_prefers_librosa_with_scipy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from annolid.agents import tts_router

    samples = np.sin(np.linspace(0.0, 20.0, 4000, dtype=np.float32))
    librosa_calls: list[float] = []

    fake_effects = types.ModuleType("librosa.effects")

    def _fake_time_stretch(y, *, rate: float):
        librosa_calls.append(rate)
        n_out = max(1, int(round(y.shape[-1] / rate)))
        return np.zeros((*y.shape[:-1], n_out), dtype=np.float32)

    fake_effects.time_stretch = _fake_time_stretch  # type: ignore[attr-defined]
    fake_librosa = types.ModuleType("librosa")
    fake_librosa.effects = fake_effects  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "librosa", fake_librosa)
    monkeypatch.setitem(sys.modules, "librosa.effects", fake_effects)

    out_lib = tts_router._adjust_pocket_speed(samples, 1.25)
    assert librosa_calls == [1.25]
    assert out_lib.dtype == np.float32
    assert len(out_lib) == int(round(4000 / 1.25))

    # When librosa is unavailable, falls back cleanly to scipy.signal.resample
    real_import = builtins.__import__

    def _block_librosa(name: str, *args, **kwargs):
        if name == "librosa" or name.startswith("librosa."):
            raise ImportError("no librosa")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "librosa", raising=False)
    monkeypatch.delitem(sys.modules, "librosa.effects", raising=False)
    monkeypatch.setattr(builtins, "__import__", _block_librosa)

    out_scipy = tts_router._adjust_pocket_speed(samples, 2.0)
    assert out_scipy.dtype == np.float32
    assert len(out_scipy) == 2000
