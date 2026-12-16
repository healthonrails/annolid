"""Focused tests for Annolid's shared Tutorial Video Studio across domain, service, CLI, and Bot tool."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import shutil

import pytest

from annolid.domain.tutorial_video import (
    CodeCard,
    ComparisonBar,
    ComparisonPanel,
    HighlightMetric,
    MediaAsset,
    PipelineStage,
    SideCallout,
    SpotlightCallout,
    TutorialSceneSpec,
    TutorialVideoSpec,
    build_starter_tutorial_spec,
    load_tutorial_spec,
    sanitize_output_filename,
    sanitize_scene_id,
    save_tutorial_spec,
    scaffold_tutorial_spec_from_markdown,
    validate_tutorial_spec,
)
from annolid.engine.cli import main as annolid_run_main
from annolid.services.tutorial_video_renderer import capture_qt_widget_png
from annolid.services.tutorial_video_service import (
    format_chapter_timestamp,
    render_tutorial_video,
    verify_tutorial_video,
)


def _write_test_png(
    path: Path, color: str = "#0D9488", w: int = 320, h: int = 180
) -> Path:
    from qtpy import QtGui

    path.parent.mkdir(parents=True, exist_ok=True)
    img = QtGui.QImage(w, h, QtGui.QImage.Format_ARGB32)
    img.fill(QtGui.QColor(color))
    assert img.save(str(path), "PNG")
    return path


# ---------------------------------------------------------------------------
# 1. Domain schema, validation, sanitization & Markdown scaffolding
# ---------------------------------------------------------------------------


def test_sanitizers_block_traversal_and_normalize_names() -> None:
    assert sanitize_output_filename("../../etc/passwd") == "passwd.mp4"
    assert sanitize_output_filename("demo_clip") == "demo_clip.mp4"
    assert sanitize_output_filename("") == "tutorial_video.mp4"
    assert sanitize_scene_id("../Step 1A: Rat!") == "step_1a_rat"
    assert sanitize_scene_id("   ", fallback="intro") == "intro"


def test_spec_json_roundtrip_and_validation_errors(tmp_path: Path) -> None:
    starter = build_starter_tutorial_spec("Test Walkthrough")
    spec_file = save_tutorial_spec(starter, tmp_path / "storyboard.json")
    loaded = load_tutorial_spec(spec_file)
    assert loaded.title == "Test Walkthrough"
    assert len(loaded.scenes) == 4
    assert validate_tutorial_spec(loaded, base_dir=tmp_path, check_assets=True) == []

    bad = TutorialVideoSpec(
        title="",
        width=641,
        height=360,
        fps=0,
        theme="unknown_theme",
        scenes=[
            TutorialSceneSpec(
                id="dup",
                layout="bogus_layout",
                media=[MediaAsset(path="missing.png")],
                spotlights=[
                    SpotlightCallout(
                        nx=1.5,
                        ny=0.1,
                        nw=0.0,
                        nh=0.2,
                        start_frac=0.8,
                        end_frac=0.2,
                        tag_pos="nope",
                    )
                ],
            ),
            TutorialSceneSpec(id="dup", layout="full_media"),
        ],
    )
    errs = validate_tutorial_spec(bad, base_dir=tmp_path, check_assets=True)
    joined = "\n".join(errs)
    assert "title" in joined
    assert "even dimensions" in joined
    assert "FPS" in joined
    assert "Unsupported theme" in joined
    assert "Duplicate scene id" in joined
    assert "unsupported layout" in joined
    assert "does not exist" in joined
    assert "origin" in joined
    assert "start_frac" in joined
    assert "tag_pos" in joined


def test_scaffold_from_markdown_extracts_images_bullets_and_code(
    tmp_path: Path,
) -> None:
    img1 = _write_test_png(tmp_path / "imgs" / "step1.png", "#0D9488")
    img2 = _write_test_png(tmp_path / "imgs" / "step2a.png", "#EA580C")
    img3 = _write_test_png(tmp_path / "imgs" / "step2b.png", "#2563EB")

    md = tmp_path / "guide.md"
    md.write_text(
        "# Build 3D Twins\n\n"
        "Create digital twins quickly in Annolid using interactive 3D viewers.\n\n"
        "## Step 1: Launch Viewer\n\n"
        "Open the built-in viewer to explore arenas.\n\n"
        f"![Viewer]({img1.relative_to(tmp_path)})\n\n"
        "- Open View -> 3D Examples\n"
        "- Toggle the 13-keypoint skeleton\n\n"
        "## Step 2: Compare Coats\n\n"
        "Compare coat textures side by side in real time.\n\n"
        f"![Coat A]({img2.relative_to(tmp_path)})\n"
        f"![Coat B]({img3.relative_to(tmp_path)})\n\n"
        "```python\n"
        "from annolid.simulation import run_rat_ncap_rollout\n"
        "res = run_rat_ncap_rollout(steps=30)\n"
        "```\n\n"
        "```bash\n"
        "annolid-run sim2real sample --video trial.mp4\n"
        "```\n",
        encoding="utf-8",
    )

    spec = scaffold_tutorial_spec_from_markdown(
        md,
        asset_relative_to=tmp_path,
    )
    assert spec.title == "Build 3D Twins"
    assert spec.scenes[0].layout == "hero_intro"
    assert len(spec.scenes[0].media) == 3
    assert spec.scenes[1].layout == "spotlight_walkthrough"
    assert spec.scenes[2].layout == "dual_media_stack"
    assert spec.scenes[-1].layout == "code_and_cli_outro"
    assert "run_rat_ncap_rollout" in (
        spec.scenes[-1].left_code.code if spec.scenes[-1].left_code else ""
    )
    assert "annolid-run sim2real" in (
        spec.scenes[-1].right_code.code if spec.scenes[-1].right_code else ""
    )
    assert validate_tutorial_spec(spec, base_dir=tmp_path, check_assets=True) == []


def test_format_chapter_timestamp() -> None:
    assert format_chapter_timestamp(0) == "00:00"
    assert format_chapter_timestamp(65.4) == "01:05"
    assert format_chapter_timestamp(3661) == "1:01:01"


# ---------------------------------------------------------------------------
# 2. End-to-end rendering of all 7 layouts, reuse_voiceover, scene_hook, Qt capture
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for tutorial video rendering tests",
)
def test_render_all_seven_layouts_reuse_voiceover_and_hook(tmp_path: Path) -> None:
    img_a = _write_test_png(tmp_path / "assets" / "a.png", "#0F766E")
    img_b = _write_test_png(tmp_path / "assets" / "b.png", "#1D4ED8")
    seq_dir = tmp_path / "assets" / "seq"
    for i, col in enumerate(("#0D9488", "#14B8A6", "#2DD4BF")):
        _write_test_png(seq_dir / f"frame_{i:02d}.png", col)

    spec = TutorialVideoSpec(
        title="All 7 Studio Layouts",
        brand="Annolid QA",
        output_filename="all_layouts_test.mp4",
        width=640,
        height=360,
        fps=10,
        preset="ultrafast",
        fade_s=0.1,
        scenes=[
            TutorialSceneSpec(
                id="intro",
                layout="hero_intro",
                badge="TEST STUDIO",
                title="All 7 Layouts",
                subtitle="Hero intro cover",
                narration="Welcome to the all layouts test.",
                media=[
                    MediaAsset(path=str(seq_dir), label="Animated Seq", fit="cover"),
                    MediaAsset(path=str(img_a), label="Static A"),
                ],
                highlights=[
                    HighlightMetric("7 Layouts", "Built-in templates"),
                    HighlightMetric("Auto QA", "Per-scene stills"),
                ],
            ),
            TutorialSceneSpec(
                id="spotlight",
                layout="spotlight_walkthrough",
                badge="STEP 1",
                title="Spotlight Walkthrough",
                subtitle="Highlight UI controls",
                narration="Spotlights guide the eye.",
                media=[MediaAsset(path=str(img_a), label="Main GUI")],
                spotlights=[
                    SpotlightCallout(
                        nx=0.1,
                        ny=0.15,
                        nw=0.5,
                        nh=0.4,
                        label="Key Control",
                        start_frac=0.0,
                        end_frac=1.0,
                        tag_pos="top-right",
                    )
                ],
                side_callout=SideCallout(
                    heading="Highlights",
                    kpi_big="100%",
                    kpi_sub="Headless offscreen render",
                    bullets=["First bullet point.", "Second bullet point."],
                ),
            ),
            TutorialSceneSpec(
                id="dual",
                layout="dual_media_stack",
                badge="STEP 2",
                title="Dual Media Stack",
                subtitle="Top and bottom cards",
                narration="Two stacked views.",
                media=[
                    MediaAsset(
                        path=str(seq_dir), label="Top Live Sequence", fit="cover"
                    ),
                    MediaAsset(path=str(img_b), label="Bottom Pose View", fit="cover"),
                ],
                side_callout=SideCallout(
                    heading="Dual View", bullets=["Stacked nicely."]
                ),
            ),
            TutorialSceneSpec(
                id="triptych",
                layout="triptych_showcase",
                badge="STEP 3",
                title="Triptych + Comparison",
                subtitle="3 coats + animated bars",
                narration="Compare three conditions.",
                media=[
                    MediaAsset(path=str(seq_dir), label="Coat 1", fit="cover"),
                    MediaAsset(path=str(img_a), label="Coat 2", fit="cover"),
                    MediaAsset(path=str(img_b), label="Coat 3", fit="cover"),
                ],
                comparison_title="Gait Comparison",
                comparison_panels=[
                    ComparisonPanel(
                        title="Intact",
                        subtitle="Trot",
                        accent="#0D9488",
                        bars=[ComparisonBar("FR (Front Right)", 0.0, 0.5)],
                    ),
                    ComparisonPanel(
                        title="Ablated",
                        subtitle="Bound",
                        accent="#EA580C",
                        bars=[ComparisonBar("FR (Front Right)", 0.25, 0.4)],
                    ),
                ],
                side_callout=SideCallout(
                    heading="3 Coats", kpi_big="3x", bullets=["Synchronized."]
                ),
            ),
            TutorialSceneSpec(
                id="pipeline",
                layout="pipeline_with_media",
                badge="STEP 4",
                title="Pipeline + Dialog",
                subtitle="Workflow diagram + media",
                narration="Four pipeline stages.",
                media=[MediaAsset(path=str(img_a))],
                pipeline_title="Four-Stage Pipeline",
                pipeline_stages=[
                    PipelineStage("1. Track", "2D/3D pose"),
                    PipelineStage("2. Map", "YAML sites"),
                    PipelineStage("3. Solve", "31-DOF IK"),
                    PipelineStage("4. View", "3D rollout"),
                ],
                side_callout=SideCallout(
                    heading="Pipeline", bullets=["Stage by stage."]
                ),
            ),
            TutorialSceneSpec(
                id="full",
                layout="full_media",
                badge="STEP 5",
                title="Full Frame Media",
                subtitle="Full-bleed visual",
                narration="Full frame showcase.",
                media=[MediaAsset(path=str(img_b), label="Full Preview")],
            ),
            TutorialSceneSpec(
                id="outro",
                layout="code_and_cli_outro",
                badge="STEP 6",
                title="Python & CLI Outro",
                subtitle="Automate everything",
                narration="Run from Python or CLI.",
                left_code=CodeCard(
                    title="Python",
                    code="print('hello annolid')",
                    footer_title="Verified",
                    footer_lines=["• Fast", "• Reproducible"],
                ),
                right_code=CodeCard(
                    title="CLI",
                    code="annolid-run tutorial-video layouts",
                    footer_title="Docs",
                    footer_lines=["docs/tutorial_video_studio.md"],
                ),
            ),
        ],
    )

    out_dir = tmp_path / "bundle"
    hook_calls: list[str] = []

    def _hook(ctx, painter):
        hook_calls.append(ctx.scene.id)
        return False

    res = render_tutorial_video(
        spec,
        out_dir,
        silent=True,
        silent_scene_duration_s=0.6,
        verify=True,
        write_publish_copy=True,
        scene_hook=_hook,
    )

    assert res.video_path.is_file()
    assert res.thumbnail_path.is_file()
    assert res.captions_path is not None and res.captions_path.is_file()
    assert len(res.qa_stills) == 7
    assert all(p.is_file() for p in res.qa_stills)
    assert (
        res.youtube_description_path is not None
        and res.youtube_description_path.is_file()
    )
    assert "00:00" in res.youtube_description_path.read_text(encoding="utf-8")
    assert res.x_post_path is not None and res.x_post_path.is_file()
    assert res.readme_path is not None and res.readme_path.is_file()
    assert set(hook_calls) == {s.id for s in spec.scenes}

    assert res.verification is not None
    assert res.verification.ok is True
    assert res.verification.video_codec == "h264"
    assert res.verification.width == 640
    assert res.verification.height == 360
    assert res.verification.audio_codec == "aac"
    assert res.verification.sample_rate == 44100
    assert res.verification.channels == 2

    # Fast re-render reusing existing voiceover_manifest.json (must not invoke TTS)
    manifest_mtime = res.voiceover_manifest_path.stat().st_mtime
    res2 = render_tutorial_video(
        out_dir / "storyboard.json",
        out_dir,
        reuse_voiceover=True,
        verify=True,
    )
    assert res2.video_path.is_file()
    assert res2.voiceover_manifest_path.stat().st_mtime == manifest_mtime
    assert res2.verification is not None and res2.verification.ok is True


def test_capture_qt_widget_png_isolates_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "real_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))

    def _factory():
        from qtpy import QtWidgets

        lbl = QtWidgets.QLabel("Hello Tutorial Studio")
        return lbl

    out_png = capture_qt_widget_png(
        _factory,
        tmp_path / "captured.png",
        width=320,
        height=120,
        isolate_home=True,
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 100
    assert Path(str(fake_home)).exists()
    assert list(fake_home.iterdir()) == []


# ---------------------------------------------------------------------------
# 3. CLI (`annolid-run tutorial-video ...`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg and ffprobe are required for CLI render tests",
)
def test_cli_tutorial_video_workflow(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert annolid_run_main(["tutorial-video", "layouts", "--json"]) == 0
    layouts_data = json.loads(capsys.readouterr().out)
    assert len(layouts_data["layouts"]) == 7
    assert len(layouts_data["themes"]) == 3

    spec_path = tmp_path / "demo.json"
    assert (
        annolid_run_main(
            [
                "tutorial-video",
                "scaffold",
                "--title",
                "CLI Smoke Test",
                "--out",
                str(spec_path),
                "--json",
            ]
        )
        == 0
    )
    scaf_data = json.loads(capsys.readouterr().out)
    assert scaf_data["ok"] is True
    assert spec_path.is_file()

    # Trim to 2 tiny scenes at 320x240 @ 10 FPS for fast CLI render check
    spec = load_tutorial_spec(spec_path)
    spec.width = 320
    spec.height = 240
    spec.fps = 10
    spec.preset = "ultrafast"
    spec.scenes = spec.scenes[:2]
    save_tutorial_spec(spec, spec_path)

    assert (
        annolid_run_main(
            ["tutorial-video", "validate", "--spec", str(spec_path), "--json"]
        )
        == 0
    )
    val_data = json.loads(capsys.readouterr().out)
    assert val_data["ok"] is True

    out_dir = tmp_path / "out"
    assert (
        annolid_run_main(
            [
                "tutorial-video",
                "render",
                "--spec",
                str(spec_path),
                "--out-dir",
                str(out_dir),
                "--silent",
                "--silent-duration",
                "0.5",
                "--json",
            ]
        )
        == 0
    )
    ren_data = json.loads(capsys.readouterr().out)
    assert ren_data["ok"] is True
    assert Path(ren_data["video_path"]).is_file()
    assert Path(ren_data["youtube_description_path"]).is_file()
    assert Path(ren_data["x_post_path"]).is_file()

    # Non-JSON human CLI summary also prints both YouTube and X Post paths
    assert (
        annolid_run_main(
            [
                "tutorial-video",
                "render",
                "--spec",
                str(spec_path),
                "--out-dir",
                str(out_dir),
                "--reuse-voiceover",
            ]
        )
        == 0
    )
    human_out = capsys.readouterr().out
    assert "YouTube   :" in human_out
    assert "X Post    :" in human_out

    assert (
        annolid_run_main(
            ["tutorial-video", "verify", "--video", ren_data["video_path"], "--json"]
        )
        == 0
    )
    ver_data = json.loads(capsys.readouterr().out)
    assert ver_data["ok"] is True
    assert ver_data["width"] == 320


# ---------------------------------------------------------------------------
# 4. Annolid Bot Tool (`annolid_tutorial_video`) & Security Sandboxing
# ---------------------------------------------------------------------------


def test_bot_tool_enforces_workspace_and_nested_storyboard_paths(
    tmp_path: Path,
) -> None:
    from annolid.core.agent.tools import AnnolidTutorialVideoTool
    from annolid.core.agent.tools.policy import TOOL_GROUPS, TOOL_PROFILE_BASE

    assert "annolid_tutorial_video" in TOOL_GROUPS["group:video"]
    assert "annolid_tutorial_video" in (TOOL_PROFILE_BASE["coding"] or set())

    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret_img = _write_test_png(outside / "secret.png")
    secret_wav = outside / "secret.wav"
    secret_wav.write_bytes(b"RIFF")

    tool = AnnolidTutorialVideoTool(
        allowed_dir=workspace,
        allowed_read_roots=[workspace],
    )

    # 1. list_layouts succeeds
    res_layouts = json.loads(asyncio.run(tool.execute(action="list_layouts")))
    assert res_layouts["ok"] is True
    assert len(res_layouts["layouts"]) == 7

    # 2. scaffold inside workspace succeeds; outside workspace is blocked
    spec_path = workspace / "storyboard.json"
    res_scaf = json.loads(
        asyncio.run(
            tool.execute(action="scaffold", title="Bot Demo", out_path=str(spec_path))
        )
    )
    assert res_scaf["ok"] is True
    res_escape_write = json.loads(
        asyncio.run(
            tool.execute(
                action="scaffold",
                title="Escape",
                out_path=str(outside / "escape.json"),
            )
        )
    )
    assert res_escape_write["ok"] is False
    assert "outside allowed" in res_escape_write["error"].lower()

    # 3. Indirect media path traversal inside storyboard is blocked on BOTH validate and render
    spec = load_tutorial_spec(spec_path)
    spec.scenes[0].media = [MediaAsset(path=str(secret_img))]
    save_tutorial_spec(spec, spec_path)

    res_val_blocked = json.loads(
        asyncio.run(tool.execute(action="validate", spec_path=str(spec_path)))
    )
    assert res_val_blocked["ok"] is False
    assert "blocked path" in res_val_blocked["error"].lower()

    res_render_blocked = json.loads(
        asyncio.run(
            tool.execute(
                action="render",
                spec_path=str(spec_path),
                out_dir=str(workspace / "out"),
                silent=True,
            )
        )
    )
    assert res_render_blocked["ok"] is False
    assert "blocked path" in res_render_blocked["error"].lower()

    # 4. Indirect voice.prompt_path outside allowed_read_roots is also blocked
    spec.scenes[0].media = []
    spec.voice.prompt_path = str(secret_wav)
    save_tutorial_spec(spec, spec_path)
    res_prompt_blocked = json.loads(
        asyncio.run(tool.execute(action="validate", spec_path=str(spec_path)))
    )
    assert res_prompt_blocked["ok"] is False
    assert "voice.prompt_path" in res_prompt_blocked["error"]

    # 5. Clean storyboard inside workspace validates and passes verify_tutorial_video check
    spec.voice.prompt_path = None
    save_tutorial_spec(spec, spec_path)
    res_val_ok = json.loads(
        asyncio.run(tool.execute(action="validate", spec_path=str(spec_path)))
    )
    assert res_val_ok["ok"] is True


def test_verify_missing_video_returns_clean_error(tmp_path: Path) -> None:
    report = verify_tutorial_video(tmp_path / "does_not_exist.mp4")
    assert report.ok is False
    assert report.errors


def test_tutorial_video_modules_stay_lean_without_qt_or_ml_extras() -> None:
    import subprocess
    import sys
    import textwrap

    probe = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys

        BLOCKED = {
            "qtpy", "PySide6", "PyQt5", "cv2", "torch", "torchvision",
            "ultralytics", "matplotlib", "scipy", "pandas", "pocket_tts",
        }

        class Blocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname.split(".", 1)[0] in BLOCKED:
                    raise ModuleNotFoundError(fullname)
                return None

        sys.meta_path.insert(0, Blocker())
        for mod in (
            "annolid.domain.tutorial_video",
            "annolid.services.tutorial_video_renderer",
            "annolid.services.tutorial_video_service",
            "annolid.services.tutorial_video_cli",
            "annolid.core.agent.tools.tutorial_video",
        ):
            importlib.import_module(mod)
        print("TUTORIAL_LEAN_OK")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "TUTORIAL_LEAN_OK" in proc.stdout


def test_nanobot_registration_exposes_annolid_tutorial_video(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from annolid.core.agent.tools.function_registry import FunctionToolRegistry
    from annolid.core.agent.tools.nanobot import register_nanobot_style_tools

    monkeypatch.setenv("HOME", str(tmp_path))
    registry = FunctionToolRegistry()
    asyncio.run(
        register_nanobot_style_tools(
            registry,
            allowed_dir=tmp_path,
            allowed_read_roots=[tmp_path],
            cron_store_path=tmp_path / "cron" / "jobs.json",
        )
    )
    assert registry.get("annolid_tutorial_video") is not None
