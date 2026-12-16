---
name: explainer-video
description: Create 1080p beat-synchronized animated concept explainer videos (e.g. Andrew Ng / 3Blue1Brown whiteboard lectures) reusing Annolid's default PDF Speech / Voice Studio settings, acronym pronunciation rules, studio board primitives, and deadlock-free two-pass FFmpeg + loudnorm encoding. Use whenever asked to create an educational or step-by-step explainer video in this repository so you never need to re-discover TTS paths, voice settings, fonts, or FFmpeg flags.
---

# Animated Explainer Video Kit (`annolid.services.explainer_video_kit`)

Use `annolid.services.explainer_video_kit` for custom animated concept explainer videos (step-by-step math, ML metrics, algorithms, whiteboard animations). For declarative GUI walkthroughs over screenshots/clips, use `annolid-run tutorial-video` (see `annolid/core/agent/skills/tutorial-video/SKILL.md`).

## Automatic Annolid Defaults (Zero Repeated Searching)

Never hardcode `~/.annolid/kokoro/...` paths, voice names, or custom FFmpeg pipes:

1. **Voice / PDF Speech settings**: `synthesize_beat_narration(...)` and `render_explainer_video(...)` automatically inherit the user's active Annolid PDF Speech / Voice Studio settings from `~/.annolid/tts_settings.json` (and named profiles in `~/.annolid/voice_profiles.json`) via `annolid.services.voice_service.resolve_voice_settings(...)`.
   - Works seamlessly with **Kokoro**, **Pocket TTS** (built-in voices or custom voice prompt WAVs), and **Chatterbox**.
   - Only pass `profile=`, `engine=`, `voice=`, `prompt_path=`, `speed=`, or `lang=` when the user explicitly requests an override.
   - Note for sandboxed environments: TTS synthesis reads `~/.annolid/` (model cache / `tts_settings.json` / voice prompts), so only the TTS synthesis step needs outside-sandbox access; visual QA (`qa_only=True`), frame rendering, and FFmpeg encoding run fully sandboxed.
2. **Acronym pronunciation**: Leave `BeatSpec.tts=None` to auto-normalize technical terms (`mAP`, `IoU`, `AP`, `TP/FP/FN`, `PASCAL VOC`, `PR curve`, `OKS`, `AUROC`, decimals, etc.) for TTS while keeping clean technical typography in `captions.srt`. Pass `extra_pronunciations={...}` for domain-specific terms.
3. **1080p Studio Board Primitives**: Import directly from `annolid.services.explainer_video_kit`:
   - `DARK_LECTURE_PALETTE` / `ANNOLID_TEAL_BOARD_PALETTE`
   - Timing: `beat_prog(t, beats, "b1")`, `beat_span(t, beats, "b2", 0.2, 0.8)`, `ease_out`, `ease_in_out`
   - Board & layout: `draw_board_background` (cached), `draw_top_ribbon`, `draw_scene_header`, `draw_card`, `draw_pill` (`align_left` / `align_right`), `draw_fraction`, `draw_latex` & `draw_latex_matrix` (cached STIX mathtext equations & vector-bracket matrices via lazy `matplotlib`), `draw_hand_underline`, `draw_hand_oval`, `draw_arrow`, `draw_bbox`, `compute_iou`, `draw_pr_axes`
4. **Deadlock-Free Two-Pass FFmpeg + Broadcast Audio + Publishing Drafts + Verification**:
   - `render_explainer_video(...)` runs Pass 1 (raw RGB24 + master WAV only, avoiding FFmpeg `mov_text` + `-shortest` EOF deadlocks), Pass 2 (lossless `-c:v copy` + EBU R128 `loudnorm=I=-16:TP=-1.5:LRA=11` + embedded soft English `mov_text` captions + `+faststart`), writes **`youtube_description.txt`**, **`x_post.txt`** (with ready-to-post launch copy, key takeaways/chapters, and optional `x_hashtags` / `x_post_text` overrides), and `README.txt` via `write_explainer_publish_bundle(...)`, and runs `verify_tutorial_video(...)` automatically.

## Standard Fast Workflow (Every New Explainer Video)

1. Create a folder `output/videos/<slug>/` with one script (e.g. `build_video.py`) defining:
   - `SCENES: list[ExplainerSceneSpec]` with concise beats (`caption` only; `tts` auto-normalized)
   - `SCENE_RENDERERS: dict[str, SceneRenderFn]` drawing the animated visuals with `beat_prog`/`beat_span`
   - Optional `render_thumbnail(painter, scenes)`
2. **Dry-run visual QA first (1 second, zero TTS wait)**:
   - Run `render_explainer_video(..., qa_only=True, silent=True)` (or `reuse_voiceover=True` once audio is generated).
   - Inspect every `qa_stills/scene_*.jpg` and `thumbnail.jpg` with `read_file` to catch any text overlap, clipping, or brush bug BEFORE encoding!
3. **Synthesize voiceover with the user's active Annolid PDF Speech voice**:
   - Call `synthesize_beat_narration(SCENES, OUT_DIR)` (inherits `~/.annolid/tts_settings.json` automatically; pass `profile=`/`voice=`/`speed=` only if requested).
4. **Final 1080p render + verify (skips TTS via `reuse_voiceover=True`)**:
   - Call `render_explainer_video(SCENES, SCENE_RENDERERS, OUT_DIR, reuse_voiceover=True, ...)`.
   - Confirm `result.verification.ok == True` and report resolution, FPS, duration, size, loudness (`mean_volume_db`, `max_volume_db`), and links to the MP4, thumbnail, captions, QA stills, `youtube_description.txt`, and `x_post.txt`.

## Minimal Starter Template

```python
from pathlib import Path
from annolid.services.explainer_video_kit import (
    BeatSpec,
    DARK_LECTURE_PALETTE,
    ExplainerSceneSpec,
    beat_prog,
    draw_card,
    draw_scene_header,
    render_explainer_video,
)

OUT_DIR = Path(__file__).resolve().parent
PAL = DARK_LECTURE_PALETTE

SCENES = [
    ExplainerSceneSpec(
        id="01_intro",
        chapter_title="Why This Concept Matters",
        short_tab="Intro",
        beats=[
            BeatSpec("b1", "Welcome! Let's build the intuition for IoU and mAP step by step."),
        ],
    ),
]

def render_scene_01(p, t, beats):
    draw_scene_header(p, "STEP 1 · INTUITION", "Why This Concept Matters", PAL.cyan)
    _ = beat_prog(t, beats, "b1")

result = render_explainer_video(
    SCENES,
    {"01_intro": render_scene_01},
    OUT_DIR,
    title="Concept Explained Step by Step",
    output_filename="concept_explained.mp4",
    brand_label="CONCEPT · STEP BY STEP",
    x_hashtags=["#MachineLearning", "#ComputerVision", "#Annolid"],
    qa_only=False,          # set True for 1s QA pass first
    reuse_voiceover=False,  # set True after audio is synthesized
)
print(result.to_dict())  # includes youtube_description_path and x_post_path
```

## Full-Bleed Cinema Showcases & Sizzle Reels (`annolid.services.cinema_video_kit`)

For cinematic 3D digital-twin demos, before/after look-dev wipes, and music-driven sizzle reels, pair `explainer_video_kit` with `annolid.services.cinema_video_kit` (all heavy dependencies lazily imported):

- **Live Video Clip Compositing**: `VideoClipReader` & `CinemaAssetStore` read real MP4 clips (`get_qimage`, `get_at_frac`, `get_at_time`) directly into offscreen `QPainter` scenes.
- **Intersect-Safe Cinema Primitives**: `draw_cover_image` (`Qt.IntersectClip`), `draw_contain_image`, `draw_vignette`, `draw_glass_box`, `draw_cinema_badge`, `draw_cinema_lower_third`, `draw_callout_chip`, `draw_chapter_bar`, `draw_wipe_comparison` (glowing split-screen slider comparing two static or live `QImage` sources), and `draw_audio_spectrum`.
- **Studio Soundtrack & Sidechain Ducking**: `synthesize_studio_soundtrack(..., energy="documentary" | "sizzle")` creates an original electronic-science stereo track + 16-band FFT `audio_reactive.json` (with pure-NumPy filter fallbacks if `scipy` is absent), and `mix_voiceover_with_ducked_music(...)` smoothly sidechain-ducks the music beneath Annolid Voice Studio narration.
- **Standalone Two-Pass Cinema Encode & Publishing Bundle**: `encode_cinema_video_two_pass(...)` encodes frame callbacks directly to 1080p H.264 + EBU R128 `loudnorm` + `48 kHz` stereo AAC + `+faststart` + `verify_tutorial_video(...)`. Pair it with `write_cinema_publish_bundle(...)` so every standalone cinema showcase or sizzle reel also writes `youtube_description.txt`, `x_post.txt`, and `README.txt`.
- **Live Three.js Mouse Capture**: `annolid.simulation.mouse_cinema_capture` (`capture_mouse_cinema_clips`, `build_hero_orbit_specs`, `build_macro_sweep_specs`, `build_ventral_sexing_specs`, `build_arena_orbit_specs`, `build_dyad_follow_specs`) deterministically records 30 FPS WebGL + MuJoCo clips and synchronized `telemetry.json`.
