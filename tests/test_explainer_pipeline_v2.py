"""Regression & integration tests for Annolid's long-form explainer pipeline v2.

Covers:
1. Uncapped multi-act & segmented chapter top ribbon (auto/tabs/chapters/acts/minimal)
   across 4..32 scenes plus subtle ambient stage motion.
2. YouTube documentary storytelling primitives & templates (`act_interlude`,
   `prediction_challenge`), narrative visual-rhythm auditing, and Act-grouped
   YouTube descriptions.
3. Crash-resilient per-beat TTS checkpointing (`beat_cache_index.json`) & retry.
4. Zero-copy ring-buffered pipelined Pass 1 FFmpeg encoding, cinematic transitions
   (`dip_to_black`, `slide_left`), atomic Pass 2 muxing, fast `--scenes` subset QA,
   and optional sidechain-ducked documentary background music.
5. Sandbox path enforcement for custom `background_music` paths in both
   `AnnolidExplainerVideoTool` and `AnnolidRunTool`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from annolid.domain.explainer_video import (
    ExplainerStoryboardSpec,
    SUPPORTED_EXPLAINER_TEMPLATES,
    SUPPORTED_RIBBON_STYLES,
    SUPPORTED_SCENE_TRANSITIONS,
    StoryboardBeatSpec,
    StoryboardSceneSpec,
    load_explainer_storyboard,
    save_explainer_storyboard,
    validate_explainer_storyboard,
)
from annolid.services import explainer_video_board as board
from annolid.services import explainer_video_kit as kit
from annolid.services.explainer_storyboard import (
    render_explainer_storyboard,
    render_storyboard_frame_qimage,
)
from annolid.services.voice_service import SpeechSynthesisResult
from annolid.utils import tts_settings


@pytest.fixture
def isolated_tts_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    cfg_dir = tmp_path / ".annolid"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tts_settings, "_SETTINGS_DIR", cfg_dir)
    monkeypatch.setattr(tts_settings, "_SETTINGS_FILE", cfg_dir / "tts_settings.json")
    return cfg_dir


def test_long_form_ribbon_styles_scale_beyond_12_scenes_and_ambient_life() -> None:
    kit.ensure_offscreen_qt_app()
    from qtpy import QtGui

    pal = kit.THREE_BLUE_ONE_BROWN_PALETTE

    short_scenes = [
        {"id": f"s{i:02d}", "short_tab": f"Step {i + 1}", "duration_s": 20.0}
        for i in range(6)
    ]
    long_scenes = [
        {
            "id": f"s{i:02d}",
            "chapter_title": f"Deep Concept Chapter {i + 1}",
            "short_tab": f"Ch {i + 1}",
            "duration_s": 25.0 + (i % 4) * 5.0,
        }
        for i in range(24)
    ]
    multi_act_scenes = [
        {
            "id": f"s{i:02d}",
            "chapter_title": f"Act Scene {i + 1}",
            "short_tab": f"Scene {i + 1}",
            "act": f"Act {i // 5 + 1} · Part {i // 5 + 1}",
            "duration_s": 30.0,
        }
        for i in range(22)
    ]

    assert board._resolve_ribbon_style("auto", short_scenes) == "tabs"
    assert board._resolve_ribbon_style("auto", long_scenes) == "chapters"
    assert board._resolve_ribbon_style("auto", multi_act_scenes) == "acts"
    assert board._resolve_ribbon_style("acts", long_scenes) == "chapters"
    assert board._resolve_ribbon_style("minimal", multi_act_scenes) == "minimal"

    for style in SUPPORTED_RIBBON_STYLES:
        for deck, active in (
            (short_scenes, 2),
            (long_scenes, 16),
            (multi_act_scenes, 13),
        ):
            canvas = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
            p = QtGui.QPainter(canvas)
            try:
                kit.draw_board_background(p, palette=pal)
                kit.draw_top_ribbon(
                    p,
                    deck,
                    active,
                    global_progress=0.62,
                    brand_label="DOCUMENTARY",
                    ribbon_style=style,
                    elapsed_s=312.0,
                    total_s=504.0,
                    palette=pal,
                )
            finally:
                p.end()
            assert not canvas.isNull()

    # Ambient stage life gently animates pixels across time so calm slides stay alive
    img_a = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    img_b = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    for target_img, t_val, bp in ((img_a, 0.5, 0.2), (img_b, 4.5, 0.8)):
        p = QtGui.QPainter(target_img)
        try:
            kit.draw_board_background(p, palette=pal)
            kit.draw_ambient_stage_life(p, t_val, active_beat_progress=bp, palette=pal)
        finally:
            p.end()

    view_a = kit._qimage_to_rgb_view(img_a, 1920, 1080)
    view_b = kit._qimage_to_rgb_view(img_b, 1920, 1080)
    assert isinstance(view_a, memoryview)
    assert len(view_a) == 1920 * 1080 * 3
    assert bytes(view_a) != bytes(view_b)

    # Plotting card captions support inline $...$ STIX LaTeX cleanly
    from qtpy import QtCore

    plot_img = QtGui.QImage(960, 480, QtGui.QImage.Format_RGB888)
    plot_img.fill(QtGui.QColor(pal.bg_top))
    pp = QtGui.QPainter(plot_img)
    try:
        kit.draw_1d_signal_card(
            pp,
            QtCore.QRectF(20.0, 20.0, 440.0, 440.0),
            np.sin(np.linspace(0.0, 6.28, 64)),
            badge="SIGNAL",
            caption=r"Induced $\mathcal{E}(t) = -\mathrm{d}\Phi/\mathrm{d}t$",
            palette=pal,
        )
        kit.draw_heatmap_panel(
            pp,
            QtCore.QRectF(490.0, 20.0, 440.0, 440.0),
            np.outer(np.linspace(0.0, 1.0, 32), np.linspace(0.0, 1.0, 32)),
            badge="FIELD",
            caption=r"Inverse $\mathcal{F}^{-1}\{S(\mathbf{k})\}$",
            palette=pal,
        )
    finally:
        pp.end()
    assert not plot_img.isNull()


def test_act_interlude_and_prediction_challenge_templates_and_rhythm_linter(
    tmp_path: Path,
) -> None:
    assert "act_interlude" in SUPPORTED_EXPLAINER_TEMPLATES
    assert "prediction_challenge" in SUPPORTED_EXPLAINER_TEMPLATES
    assert set(SUPPORTED_SCENE_TRANSITIONS) == {
        "crossfade",
        "dip_to_black",
        "slide_left",
    }

    spec = ExplainerStoryboardSpec(
        title="Multi-Act Documentary Spec",
        brand_label="SCIENCE STORY",
        ribbon_style="acts",
        ambient_motion=True,
        background_music="documentary",
        scenes=[
            StoryboardSceneSpec(
                id="01_act_break",
                template="act_interlude",
                act="Act I · The Puzzle",
                transition="dip_to_black",
                chapter_title="Why Intuition Fails at Scale",
                short_tab="Act I",
                concept_goal="Reset viewer attention with the central scaling mystery.",
                beats=[
                    StoryboardBeatSpec(
                        "b1",
                        "Before diving into equations, pause and test your physical intuition.",
                    )
                ],
                payload={
                    "act_label": "ACT I · THE PUZZLE",
                    "title": "Why Intuition Fails at Scale",
                    "hook_question": "Does a 50% rise followed by a 50% drop bring you back to even?",
                    "hero_tex": r"1.5 \times 0.5 = 0.75",
                    "upcoming_chapters": ["Pause & Predict", "Live Proof", "Impact"],
                },
            ),
            StoryboardSceneSpec(
                id="02_challenge",
                template="prediction_challenge",
                act="Act II · The Test",
                transition="slide_left",
                chapter_title="The 50% Up, 50% Down Trap",
                short_tab="Predict",
                concept_goal="Expose multiplicative percentage asymmetry interactively.",
                beats=[
                    StoryboardBeatSpec(
                        "b1", "Take a quick guess before the reveal.", focus="pose"
                    ),
                    StoryboardBeatSpec(
                        "b2",
                        "Most people pick breaking even — but that is the classic additive trap.",
                        focus="trap",
                    ),
                    StoryboardBeatSpec(
                        "b3",
                        "Because percentages multiply, you actually finish down twenty-five percent.",
                        focus="reveal",
                    ),
                ],
                payload={
                    "badge": "PAUSE & PREDICT",
                    "question": "After +50% on Monday and -50% on Tuesday, where do you land?",
                    "formula_tex": r"x \xrightarrow{+50\%} 1.5x \xrightarrow{-50\%} ?",
                    "options": [
                        "Back at 100% (no net change)",
                        "Up 5% overall",
                        r"Down $25\%$ ($0.75x$)",
                        r"Down $50\%$ ($0.50x$)",
                    ],
                    "trap_index": 0,
                    "correct_index": 2,
                    "explanation": r"Percentages multiply: $1.5 \times 0.5 = 0.75$, a net $-25\%$ drop.",
                },
            ),
        ],
    )

    # Round-trip serialization preserves act, transition, ribbon_style, background_music
    saved = save_explainer_storyboard(spec, tmp_path / "doc.json")
    reloaded = load_explainer_storyboard(saved)
    assert reloaded.ribbon_style == "acts"
    assert reloaded.background_music == "documentary"
    assert reloaded.scenes[0].act == "Act I · The Puzzle"
    assert reloaded.scenes[0].transition == "dip_to_black"
    assert reloaded.scenes[1].transition == "slide_left"

    audit = validate_explainer_storyboard(reloaded)
    assert audit.ok, audit.errors
    assert audit.stats["acts_count"] == 2
    assert audit.stats["has_prediction_challenge"] is True

    # Render all 3 challenge stages + act interlude cleanly
    for s_idx, t_loc in ((0, 1.0), (1, 0.8), (1, 3.8), (1, 7.5)):
        frame = render_storyboard_frame_qimage(reloaded, s_idx, t_loc)
        assert not frame.isNull() and frame.width() == 1920 and frame.height() == 1080

    # Subset QA preview via render_explainer_storyboard renders only requested scene
    sb_qa_dir = tmp_path / "sb_subset_qa"
    sb_qa = render_explainer_storyboard(
        reloaded,
        sb_qa_dir,
        qa_only=True,
        qa_per_beat=True,
        qa_scenes=["02_challenge"],
        silent=True,
    )
    assert len(sb_qa.qa_stills) == 1
    assert "02_challenge" in sb_qa.qa_stills[0].name
    assert len(sb_qa.contact_sheets) == 1

    # Visual rhythm linter warns when 4+ consecutive static scenes occur
    static_scenes = [
        StoryboardSceneSpec(
            id=f"0{i}_static",
            template="comparison_split",
            chapter_title=f"Static {i}",
            short_tab=f"S{i}",
            concept_goal="Compare two static lists.",
            beats=[StoryboardBeatSpec("b1", f"Static explanation number {i}.")],
            payload={
                "left_points": ["Point A"],
                "right_points": ["Point B"],
            },
        )
        for i in range(1, 5)
    ]
    rhythm_audit = validate_explainer_storyboard(
        ExplainerStoryboardSpec(title="Monotone Test", scenes=static_scenes)
    )
    assert rhythm_audit.stats["max_consecutive_static"] == 4
    assert any("consecutive text/equation scenes" in w for w in rhythm_audit.warnings)

    # Bespoke audit_scene_beats flags long >=13 scene decks with no Act groupings
    long_bespoke = [
        kit.ExplainerSceneSpec(
            id=f"s{i:02d}",
            chapter_title=f"Scene {i}",
            short_tab=f"S{i}",
            step_kind="equation_derivation" if i < 4 else "intuition_visual",
            beats=[kit.BeatSpec("b1", "Short crisp narration beat?")],
        )
        for i in range(14)
    ]
    b_audit = kit.audit_scene_beats(long_bespoke)
    assert b_audit["max_consecutive_static"] == 4
    assert any("consecutive equation/text scenes" in n for n in b_audit["story_notes"])
    assert any("no Act groupings" in n for n in b_audit["story_notes"])


def test_resumable_per_beat_tts_checkpoint_and_transient_retry(
    isolated_tts_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts_settings.save_tts_settings(
        {"engine": "kokoro", "voice": "af_heart", "speed": 1.0, "lang": "en-us"}
    )

    attempts: dict[str, int] = {}
    crash_third = {"enabled": True}

    def flaky_synth(text: str, *, settings=None, **_kwargs):
        attempts[text] = attempts.get(text, 0) + 1
        # Beat 1 fails once transiently -> automatic retry succeeds!
        if "Beat one" in text and attempts[text] == 1:
            raise RuntimeError("transient tts glitch")
        # Beat 3 crashes persistently on run 1 to simulate mid-run interruption!
        if "Beat three" in text and crash_third["enabled"]:
            raise RuntimeError("simulated mid-run crash")
        sr = 24000
        t = np.linspace(0.0, 0.30, int(sr * 0.30), dtype=np.float32)
        wav = 0.25 * np.sin(2.0 * np.pi * 240.0 * t)
        return SpeechSynthesisResult(
            samples=wav,
            sample_rate=sr,
            duration_s=0.30,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", flaky_synth)

    scenes = [
        kit.ExplainerSceneSpec(
            id="01_story",
            chapter_title="Story Act",
            short_tab="Story",
            act="Act I · Opening",
            transition="dip_to_black",
            beats=[
                kit.BeatSpec("b1", "Beat one starts the story."),
                kit.BeatSpec("b2", "Beat two raises the puzzle."),
                kit.BeatSpec("b3", "Beat three hits the turning point."),
                kit.BeatSpec("b4", "Beat four delivers the payoff."),
            ],
        )
    ]

    out_dir = tmp_path / "resumable_tts"
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        kit.synthesize_beat_narration(scenes, out_dir, max_retries=1)

    # Beats 1 & 2 are ALREADY persisted in beat_cache_index.json despite crash on beat 3!
    idx_path = out_dir / "voiceover" / "beat_cache_index.json"
    assert idx_path.is_file()
    saved_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(saved_idx) == 2

    # Fix crash and resume -> beats 1 & 2 are reused (0 new calls), ONLY beats 3 & 4 synthesize!
    crash_third["enabled"] = False
    attempts.clear()
    res = kit.synthesize_beat_narration(
        scenes, out_dir, reuse_existing=True, max_retries=1
    )
    assert len(attempts) == 2
    assert all("Beat three" in k or "Beat four" in k for k in attempts)
    assert res.master_audio_path.is_file()
    assert res.timeline["scenes"][0]["act"] == "Act I · Opening"
    assert res.timeline["scenes"][0]["transition"] == "dip_to_black"


def test_subset_qa_transitions_soundtrack_and_pipelined_mp4_encode(
    isolated_tts_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tts_settings.save_tts_settings(
        {"engine": "kokoro", "voice": "af_heart", "speed": 1.0, "lang": "en-us"}
    )

    def fake_synth(text: str, *, settings=None, **_kwargs):
        sr = 24000
        t = np.linspace(0.0, 0.45, int(sr * 0.45), dtype=np.float32)
        wav = 0.30 * np.sin(2.0 * np.pi * 220.0 * t)
        return SpeechSynthesisResult(
            samples=wav,
            sample_rate=sr,
            duration_s=0.45,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", fake_synth)

    scenes = [
        kit.ExplainerSceneSpec(
            id="01_intro",
            chapter_title="Opening Hook",
            short_tab="Hook",
            act="Act I · Setup",
            lead_in_s=0.1,
            tail_pad_s=0.1,
            beats=[kit.BeatSpec("b1", "Why does this pattern emerge?")],
        ),
        kit.ExplainerSceneSpec(
            id="02_break",
            chapter_title="Act II Turn",
            short_tab="Act II",
            act="Act II · Payoff",
            transition="dip_to_black",
            lead_in_s=0.1,
            tail_pad_s=0.1,
            beats=[kit.BeatSpec("b1", "Now watch the hidden law reveal itself.")],
        ),
        kit.ExplainerSceneSpec(
            id="03_slide",
            chapter_title="Sliding Lab",
            short_tab="Lab",
            act="Act II · Payoff",
            transition="slide_left",
            lead_in_s=0.1,
            tail_pad_s=0.1,
            beats=[kit.BeatSpec("b1", "Every point locks smoothly into place.")],
        ),
    ]

    def _draw(label: str):
        def _fn(p, _t, _beats) -> None:
            kit.draw_scene_header(
                p, "PIPELINE V2", label, palette=kit.THREE_BLUE_ONE_BROWN_PALETTE
            )

        return _fn

    renderers = {
        "01_intro": _draw("Hook"),
        "02_break": _draw("Dip Transition"),
        "03_slide": _draw("Slide Transition"),
    }

    # 1. Subset QA (--scenes) renders ONLY the targeted scene still & contact sheet
    subset_dir = tmp_path / "subset_qa"
    rc = kit.run_explainer_cli_script(
        scenes,
        renderers,
        subset_dir,
        title="Long-Form Demo",
        output_filename="long_form_demo.mp4",
        argv=[
            "--qa-only",
            "--qa-per-beat",
            "--scenes",
            "02_break",
            "--ribbon-style",
            "acts",
            "--silent",
        ],
    )
    assert rc == 0
    qa_files = sorted((subset_dir / "qa_stills").glob("scene_*.jpg"))
    assert len(qa_files) == 1 and "02_break" in qa_files[0].name
    yt_txt = (subset_dir / "youtube_description.txt").read_text(encoding="utf-8")
    assert "00:00 Opening Hook" in yt_txt
    assert "Story Arc (Acts):" in yt_txt
    assert "Act I · Setup" in yt_txt
    assert "Act II · Payoff (2 chapters)" in yt_txt

    # 2. Full pipelined MP4 render with transitions + ducked documentary soundtrack + atomic Pass 2
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        out_dir = tmp_path / "full_mp4"
        res = kit.render_explainer_video(
            scenes,
            renderers,
            out_dir,
            title="Long-Form Pipelined Demo",
            output_filename="pipelined_demo.mp4",
            ribbon_style="auto",
            ambient_motion=True,
            background_music="documentary",
            palette=kit.THREE_BLUE_ONE_BROWN_PALETTE,
            fps=10,
            preset="ultrafast",
            xfade_s=0.25,
            verify=True,
        )
        assert res.video_path is not None and res.video_path.is_file()
        assert res.verification is not None and res.verification.ok
        assert (out_dir / "voiceover" / "soundtrack_documentary.wav").is_file()
        assert (out_dir / "voiceover" / "master_audio_mixed.wav").is_file()
        assert res.receipt_path is not None and res.receipt_path.is_file()
        receipt = json.loads(res.receipt_path.read_text(encoding="utf-8"))
        enc_op = receipt["operations"][1]
        assert enc_op["background_music"] == "documentary"
        assert enc_op["ambient_motion"] is True


def test_background_music_path_sandboxed_in_agent_tools(tmp_path: Path) -> None:
    from annolid.core.agent.tools import AnnolidExplainerVideoTool
    from annolid.core.agent.tools.annolid_run import AnnolidRunTool

    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret_wav = outside / "secret_bgm.wav"
    secret_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

    spec = ExplainerStoryboardSpec(
        title="Sandbox Music Test",
        background_music=str(secret_wav),
        scenes=[
            StoryboardSceneSpec(
                id="01_intro",
                template="title_hook",
                chapter_title="Intro",
                short_tab="Intro",
                beats=[StoryboardBeatSpec("b1", "Short test beat.")],
                payload={"question": "Why?"},
            )
        ],
    )
    spec_path = workspace / "sb_bgm.json"
    save_explainer_storyboard(spec, spec_path)

    tool = AnnolidExplainerVideoTool(allowed_dir=workspace)
    res_story = json.loads(
        asyncio.run(tool.execute(action="validate", spec_path=str(spec_path)))
    )
    assert res_story["ok"] is False
    assert "blocked path" in res_story["error"].lower()

    # Clean storyboard with external CLI background_music override must also be blocked
    clean_spec = ExplainerStoryboardSpec(
        title="Clean Storyboard",
        scenes=spec.scenes,
    )
    clean_path = workspace / "sb_clean.json"
    save_explainer_storyboard(clean_spec, clean_path)

    res_kw = json.loads(
        asyncio.run(
            tool.execute(
                action="preview",
                spec_path=str(clean_path),
                out_dir=str(workspace / "out"),
                background_music=str(secret_wav),
            )
        )
    )
    assert res_kw["ok"] is False

    run_tool = AnnolidRunTool(allowed_dir=workspace)
    with pytest.raises(PermissionError, match="outside allowed roots"):
        run_tool._validate_argv_paths(
            [
                "explainer-video",
                "render",
                "--spec",
                str(clean_path),
                "--out-dir",
                str(workspace / "out"),
                "--background-music",
                str(secret_wav),
            ],
            working_dir=workspace,
            allow_mutation=True,
        )

    # Built-in preset keyword 'documentary' is allowed cleanly!
    run_tool._validate_argv_paths(
        [
            "explainer-video",
            "render",
            "--spec",
            str(clean_path),
            "--out-dir",
            str(workspace / "out"),
            "--background-music",
            "documentary",
        ],
        working_dir=workspace,
        allow_mutation=True,
    )
