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
    assert kit.clean_section_label("Act I · The 1696 Duel") == "The 1696 Duel"
    assert kit.clean_section_label("ACT II: Light & Gravity") == "Light & Gravity"
    assert kit.clean_section_label("Act 3 — Proof") == "Proof"
    assert kit.clean_section_label("Act I") == ""
    assert kit.clean_section_label("Light & Gravity") == "Light & Gravity"
    assert [
        lbl
        for lbl, _ in board._group_acts(
            [{"act": "Act I"}, {"act": "Act II"}, {"act": "Act III · Finale"}]
        )
    ] == ["Part 1", "Part 2", "Finale"]

    # Default draw_top_ribbon puts the segmented chapter line along the BOTTOM edge,
    # keeping the top ribbon's lower seam uncluttered (no cyan/teal bar at y=71)
    rail_canvas = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    rp = QtGui.QPainter(rail_canvas)
    try:
        kit.draw_board_background(rp, palette=pal)
        kit.draw_top_ribbon(
            rp,
            multi_act_scenes,
            10,
            global_progress=0.55,
            brand_label="DOCUMENTARY",
            ribbon_style="acts",
            elapsed_s=240.0,
            total_s=504.0,
            palette=pal,
        )
    finally:
        rp.end()
    top_seam_col = rail_canvas.pixelColor(400, 71)
    bottom_rail_col = rail_canvas.pixelColor(400, 1077)
    assert bottom_rail_col.blue() > top_seam_col.blue() + 80
    assert top_seam_col.green() < 60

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

    # Bottom beat-progress line must be OFF by default and only drawn when opted in
    img_rail_off = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    img_rail_on = QtGui.QImage(1920, 1080, QtGui.QImage.Format_RGB888)
    for target_img, show_rail in ((img_rail_off, False), (img_rail_on, True)):
        p = QtGui.QPainter(target_img)
        try:
            kit.draw_board_background(p, palette=pal)
            kit.draw_ambient_stage_life(
                p,
                2.0,
                active_beat_progress=0.5,
                show_beat_rail=show_rail,
                palette=pal,
            )
        finally:
            p.end()
    # At y=1077 near x=500, opting in paints the bright cyan/teal rail whereas default stays dark
    off_col = img_rail_off.pixelColor(500, 1077)
    on_col = img_rail_on.pixelColor(500, 1077)
    assert off_col.blue() < 45
    assert on_col.blue() > off_col.blue() + 40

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
    assert any("no section groupings" in n for n in b_audit["story_notes"])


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
    assert "Story Arc:" in yt_txt
    assert "Story Arc (Acts):" not in yt_txt
    assert "- 00:00 Setup (1 chapter)" in yt_txt
    assert "Payoff (2 chapters)" in yt_txt
    assert "Act I · Setup" not in yt_txt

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


def test_shared_intro_outro_bookends_music_only_on_ends_and_idempotent_captions(
    isolated_tts_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wave

    tts_settings.save_tts_settings(
        {"engine": "kokoro", "voice": "af_heart", "speed": 1.0, "lang": "en-us"}
    )

    def fake_synth(text: str, *, settings=None, **_kwargs):
        sr = 24000
        # 1.2s clean sine speech proxy so main content has measurable signal
        t = np.linspace(0.0, 1.2, int(sr * 1.2), dtype=np.float32)
        wav = 0.25 * np.sin(2.0 * np.pi * 240.0 * t)
        return SpeechSynthesisResult(
            samples=wav,
            sample_rate=sr,
            duration_s=1.2,
            settings_used=dict(settings or {}),
        )

    monkeypatch.setattr("annolid.services.voice_service.synthesize_text", fake_synth)

    # 1. Verify compose_bookended_audio_track adds music to intro/outro ONLY, leaving main audio untouched
    sr = 24000
    main_wav = tmp_path / "main_dry.wav"
    # Main audio: 0.4s lead silence + 1.5s dry silence in middle + 0.4s tail
    dry_samples = np.zeros(int(2.3 * sr), dtype=np.int16)
    with wave.open(str(main_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(dry_samples.tobytes())

    booked_wav = tmp_path / "booked.wav"
    out_p, exact_s = kit.compose_bookended_audio_track(
        main_wav,
        booked_wav,
        intro_duration_s=2.0,
        outro_duration_s=2.5,
        bookend_music=True,
        silent=False,
    )
    assert out_p == booked_wav and booked_wav.is_file()
    assert exact_s == pytest.approx(6.8, abs=0.02)

    with wave.open(str(booked_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    st = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).astype(np.float64) / 32768.0
    intro_rms = float(np.sqrt(np.mean(st[int(0.4 * sr) : int(1.6 * sr)] ** 2)))
    mid_main_rms = float(np.sqrt(np.mean(st[int(2.8 * sr) : int(3.6 * sr)] ** 2)))
    outro_rms = float(np.sqrt(np.mean(st[int(4.8 * sr) : int(6.0 * sr)] ** 2)))
    assert intro_rms > 0.01, "Intro bumper must contain music"
    assert mid_main_rms < 1e-6, (
        "Main content must remain 100% dry with zero music by default"
    )
    assert outro_rms > 0.01, "Outro bumper must contain music"

    # 2. End-to-end render with default bookends (intro + outro ON, main background_music=None)
    scenes = [
        kit.ExplainerSceneSpec(
            id="01_start",
            chapter_title="Opening Puzzle",
            short_tab="Start",
            act="Act I · Setup",
            lead_in_s=0.35,
            tail_pad_s=0.45,
            beats=[kit.BeatSpec("b1", "First beat after intro.")],
        ),
        kit.ExplainerSceneSpec(
            id="02_end",
            chapter_title="Final Insight",
            short_tab="End",
            act="Act II · Payoff",
            lead_in_s=0.35,
            tail_pad_s=0.55,
            beats=[kit.BeatSpec("b1", "Second beat before outro.")],
        ),
    ]

    def _noop_draw(p, _t, _b):
        kit.draw_scene_header(
            p,
            "BOOKEND TEST",
            "Clean Dry Main Content",
            palette=kit.THREE_BLUE_ONE_BROWN_PALETTE,
        )

    renderers = {"01_start": _noop_draw, "02_end": _noop_draw}
    out_dir = tmp_path / "bookend_render"
    res1 = kit.render_explainer_video(
        scenes,
        renderers,
        out_dir,
        title="Bookend Test Video",
        output_filename="bookend_test.mp4",
        intro_duration_s=1.5,
        outro_duration_s=2.0,
        intro_hero_tex=r"E = m c^2",
        key_takeaways=["Takeaway one.", "Takeaway two."],
        qa_only=True,
        palette=kit.THREE_BLUE_ONE_BROWN_PALETTE,
    )
    assert len(res1.qa_stills) == 2
    assert len(res1.bookend_qa_stills) == 2
    assert all(p.is_file() for p in res1.bookend_qa_stills)
    srt1 = res1.captions_path.read_text(encoding="utf-8")
    # Beat 1 starts at lead_in (0.35s) + intro (1.5s) = 1.85s -> "00:00:01,850"
    assert "00:00:01,850" in srt1
    assert "Thank you for watching!" in srt1
    assert "liking and subscribing" in srt1
    assert (out_dir / "voiceover" / "bookend_outro_voice.wav").is_file()

    # Re-running with reuse_voiceover=True must stay 100% idempotent (never double-shift SRT!)
    res2 = kit.render_explainer_video(
        scenes,
        renderers,
        out_dir,
        title="Bookend Test Video",
        output_filename="bookend_test.mp4",
        intro_duration_s=1.5,
        outro_duration_s=2.0,
        qa_only=True,
        reuse_voiceover=True,
        palette=kit.THREE_BLUE_ONE_BROWN_PALETTE,
    )
    assert res2.captions_path.read_text(encoding="utf-8") == srt1

    # Chapter 1 stays at 00:00 for YouTube validity; section labels strip 'Act I · '
    yt_text = res2.youtube_description_path.read_text(encoding="utf-8")
    assert "00:00 Opening Puzzle" in yt_text
    assert "Act I · Setup" not in yt_text
    assert "- 00:00 Setup (1 chapter)" in yt_text

    # Full MP4 render with bookends verifies cleanly and keeps main_background_music empty
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        full = kit.render_explainer_video(
            scenes,
            renderers,
            out_dir,
            title="Bookend Test Video",
            output_filename="bookend_test.mp4",
            intro_duration_s=1.5,
            outro_duration_s=2.0,
            intro_hero_tex=r"E = m c^2",
            key_takeaways=["Takeaway one.", "Takeaway two."],
            reuse_voiceover=True,
            fps=10,
            preset="ultrafast",
            verify=True,
            palette=kit.THREE_BLUE_ONE_BROWN_PALETTE,
        )
        assert full.video_path is not None and full.video_path.is_file()
        assert full.verification is not None and full.verification.ok
        # Total duration includes 1.5s intro + ~4.1s main + >=2.6s spoken outro (~8.2s)
        assert full.verification.duration_s >= 7.5
        assert (out_dir / "voiceover" / "master_audio_bookended.wav").is_file()
        assert not (out_dir / "voiceover" / "master_audio_mixed.wav").exists()
        rec = json.loads(full.receipt_path.read_text(encoding="utf-8"))
        assert rec["operations"][1]["include_intro"] is True
        assert rec["operations"][1]["include_outro"] is True
        assert rec["operations"][1]["bookend_music"] is True
        assert rec["operations"][1]["outro_speech"] is True
        assert rec["operations"][1]["background_music"] == ""
        assert rec["operations"][1]["show_beat_rail"] is False


def test_three_d_axes_wide_labels_and_showcase_notation_title() -> None:
    from qtpy import QtCore, QtGui

    kit.ensure_offscreen_qt_app()

    # 1. ThreeDAxes plain-text labels wider than 56 px must not be truncated
    img = QtGui.QImage(960, 640, QtGui.QImage.Format_RGB888)
    img.fill(QtGui.QColor("#090D16"))
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    vp = QtCore.QRectF(40.0, 40.0, 880.0, 560.0)
    cam = kit.Camera3D(phi_deg=60.0, theta_deg=-45.0, distance=7.5, fov_deg=35.0)
    axes = kit.ThreeDAxes(
        x_range=(-2.0, 2.0, 1.0),
        y_range=(-2.0, 2.0, 1.0),
        z_range=(0.0, 2.5, 0.5),
        x_label="Long Horizontal Axis Label",
        y_label="Wide Secondary Axis",
        z_label="Vertical Time Axis",
    )
    axes.draw(p, vp, cam, progress=1.0, show_floor_grid=False)
    p.end()

    # Verify x-axis label draws cyan pixels wider than the old 56 px cap
    w1 = axes.c2w(2.0, 0.0, 0.0)
    w0 = axes.c2w(-2.0, 0.0, 0.0)
    x0, y0, _, _ = cam.project_point(w0, vp)
    x1, y1, _, _ = cam.project_point(w1, vp)
    ang = float(np.arctan2(y1 - y0, x1 - x0))
    lx = int(round(x1 + np.cos(ang) * 18.0))
    ly = int(round(y1 + np.sin(ang) * 18.0))
    arr = np.frombuffer(
        img.bits().tobytes() if hasattr(img.bits(), "tobytes") else img.bits(),
        dtype=np.uint8,
    ).reshape(img.height(), img.bytesPerLine())[:, : img.width() * 3]
    rgb = arr.reshape(img.height(), img.width(), 3)
    band = rgb[
        max(0, ly - 16) : min(640, ly + 16), max(0, lx - 120) : min(960, lx + 120)
    ]
    bright_cols = np.where((band.max(axis=2) > 90).any(axis=0))[0]
    assert bright_cols.size > 0
    assert int(bright_cols[-1] - bright_cols[0]) > 70

    # 2. draw_equation_showcase accepts custom notation_title cleanly
    img2 = QtGui.QImage(1280, 720, QtGui.QImage.Format_RGB888)
    img2.fill(QtGui.QColor("#090D16"))
    p2 = QtGui.QPainter(img2)
    p2.setRenderHint(QtGui.QPainter.Antialiasing, True)
    eq_rect, not_rects = kit.draw_equation_showcase(
        p2,
        QtCore.QRectF(40.0, 40.0, 1200.0, 600.0),
        r"E = m c^2",
        badge="CORE LAW",
        notation=[
            kit.NotationItem(r"E", "Energy", "Total relativistic energy", "#58C4DD"),
            kit.NotationItem(r"m", "Mass", "Rest mass", "#F7C844"),
        ],
        notation_title="TWO PILLARS OF MASS-ENERGY",
        progress=1.0,
    )
    p2.end()
    assert eq_rect.width() > 0
    assert len(not_rects) == 2
