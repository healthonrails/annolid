---
name: explainer-video
description: Create 3Blue1Brown / Andrew Ng style 1080p animated concept explainer videos with 1-concept-per-step storyboards, historical timelines, color-coded equation anatomy, step-by-step derivations, and live ValueTracker math dynamics using Annolid's Explainer Video Studio.
metadata: '{"annolid":{"always":false,"tags":["explainer","video","3blue1brown","manim","andrew-ng","math","equation","lecture","whiteboard","animation","history","dynamics","voiceover","youtube"]}}'
requires:
  any_bins:
    - ffmpeg
---

# Concept Explainer Video Production (3Blue1Brown + Andrew Ng Style)

Use `annolid_explainer_video` (or `annolid-run explainer-video`) to build animated 1920x1080 concept explainer videos where every step teaches **one focused concept**, opens with motivation and human history, breaks hard equations into color-coded named components, and moves live parameters continuously via `ValueTracker`.

## Tool: `annolid_explainer_video`

| Action | Purpose |
| --- | --- |
| `list_templates` | Inspect all 16 animated templates (`title_hook`, `act_interlude`, `prediction_challenge`, `discovery_story`, `case_study`, `intuition_visual`, `equation_notation`, `equation_anatomy`, `equation_derivation`, `function_dynamics`, `linear_transform`, `scene_3d`, `pipeline_flow`, `comparison_split`, `summary_takeaways`, plus optional `history_timeline`), 4 board palettes (`3b1b_classic`, `dark_lecture`, `annolid_teal_board`, `chalkboard_warm`), and 4 story-woven presets. |
| `scaffold` | Generate a complete storyboard JSON/YAML (from preset `softmax_3b1b`, `linear_transform`, `gradient_descent`, or `concept_starter`) plus optional clean `build_video.py` driver (`write_script=true`). |
| `validate` | Validate schema, safe AST math expressions, 1-concept-per-step frame density (warns when scenes are overcrowded), visual rhythm variety across long-form multi-act arcs, raw non-LaTeX math detection, notation coverage, anti-history-dump woven storytelling & real-world stakes checks, optional STIX LaTeX parsing (`check_latex=true`), and optional pre-flight TTS pronunciation & language audit (`check_tts=true`, `lang=...`). |
| `preview` | 1-second silent visual QA render writing per-scene stills (with optional `scenes=[...]` subset filtering for `<0.5s` iteration on 20-scene docs), per-beat stills, scene contact sheets (`qa_stills/contact_sheet_*.jpg`), and `thumbnail.jpg`. |
| `render` | Full crash-resilient beat-synced narration (inheriting Annolid's active PDF Speech voice with per-beat checkpointed WAV cache & retry), shared animated intro/outro bookends with intro/outro-only bumper music and a spoken + visual thank-you/like/subscribe sign-off (dry clean main voiceover by default; optional `background_music="documentary"`), bottom segmented chapter bar, pipelined zero-copy 1080p H.264 + atomic EBU R128 loudnorm MP4, intro-aligned SRT captions, Story-Arc-outlined `youtube_description.txt`, `x_post.txt`, `README.txt`, and `ffprobe` audit. |

## Standard Production Workflow

1. **Scaffold a 1-concept-per-step storyboard**:
   - `annolid_explainer_video(action="scaffold", preset="concept_starter", topic="...", palette="3b1b_classic", write_script=true, out_path="output/videos/<slug>/storyboard.json")`
2. **Craft a Story-Woven Pedagogical Arc** (edit `storyboard.json` — weave real human discovery stories across the whole video instead of trapping history in one isolated slide!):
   - **Less Per Frame — Uncapped Long-Form Multi-Section Arcs (Zero 12-Tab Ceiling!)**: Never cram two labs, two proofs, or dense card walls onto one 1080p frame — and never truncate a rich story to 12 slides! Organize complete 12–25+ slide documentaries into 3–5 descriptive story sections (`act="The Mystery"`, `act="The Hidden Law"` — never write literal `"Act I"` / `"Act II"` prefixes!) with `act_interlude` breathers (`transition="dip_to_black"`), interactive `prediction_challenge` viewer intuition puzzles, and `ribbon_style="auto"` (clean section pills at top + proportional YouTube-style segmented chapter bar along the **bottom edge** of the frame!). Keep `>= 25–30%` dark negative space, `<= 3–4` concise points per card, main body text `>= 17–19 px`, and `<= 4` beats (`20–42` words each, `<= 160` words per scene), avoiding 4+ consecutive static text/equation scenes without a visual/3D/story break. Shared animated start/end segments (`include_intro=true`, `include_outro=true`, `bookend_music=true`) add studio music ONLY to the intro and outro (with a spoken + visual thank-you, like, and subscribe outro sign-off) while keeping main narration clean and dry by default, and subtle `ambient_motion=true` (bottom beat rail off by default) prevents static freeze penalties!
   - **Cold-Open Hook (`title_hook`)**: Skip robotic "In this video we will..." openers; start with a concrete human mystery, paradox, or vivid discovery moment + glowing hero formula.
   - **Never Dump History Into One Slide**: Do NOT pack all pioneers and dates onto a standalone "Slide 2: History Timeline"! Introduce each discoverer, rivalry, or breakthrough naturally right on the concept slide where their insight solves the puzzle via `story_aside` (`story_kind="origin"|"eureka"|"failure"|"triumph"|"near_miss"|"rivalry"|"paradox"`), `discovery_story`, and `case_study`.
   - **Real-World Success & Failure Case Studies (`case_study`)**: Include at least one fact-checked real-world failure, near-miss, rivalry, or engineering triumph showing the stakes, the exact STIX LaTeX mathematical cause, and the fix/lesson so the video is both scientifically rigorous and gripping to watch! Never fabricate quotes or incidents.
   - **Woven `characters` & `story_aside` Cameos**: Attach outcome-tagged `story_aside` cameos (person/incident, year, `story_kind`, inline `$...$` anecdote, optional portrait) directly onto `title_hook`, `equation_notation`, `equation_anatomy`, `equation_derivation`, `intuition_visual`, `linear_transform`, and `function_dynamics` scenes — headers automatically avoid overlap!
   - **Explain Every Math Notation (`equation_notation` & `payload.notation`)**: Never leave mathematical symbols mysterious! Dedicate a calm `equation_notation` slide (or `NotationItem` + `draw_notation_legend` / `draw_equation_showcase`) whenever introducing a key formula so every Greek letter, operator, subscript, and domain is rendered in color-coded STIX LaTeX with its plain-English meaning!
   - **Color-Coded Equation Anatomy & Live `ValueTracker` Dynamics**: Spotlight ONE colored symbol per beat with concrete numbers, and move continuous curves, slopes, warped grids, or optics benches smoothly across beats (1 focused live lab per slide rather than two squished panels!).
   - **Summary & Lineage Callbacks (`summary_takeaways`)**: Tie the pioneers' thread together under the master equation + 3 golden rules.
   - **No External Creator Names in Viewer Output**: Never write `3B1B`, `3Blue1Brown`, `Andrew Ng`, or other style-reference names on slides, top-left `brand_label` tabs, badges, eyebrows, thumbnails, narration, captions, or publishing descriptions/hashtags — use clean topic-only labels (e.g., `brand_label="SOFTMAX"`).
   - **Publication-Grade LaTeX Everywhere (Zero Raw Math)**: Never put Python-list matrices (`[[1, 2], [3, 4]]`), ASCII/Unicode box brackets, or raw subscripts/powers (`A_k`, `p_i`, `lambda^n`, `e^{-m}`) onto slides. Render all equations, matrices, vectors, determinants, piecewise definitions, labeled arrows (`\xrightarrow[sub]{sup}`, `\xleftarrow`, `\xleftrightarrow`), `\overbrace`/`\underbrace`, `\overset`/`\underset`/`\stackrel`/`\triangleq`, `\boxed{...}`, and derivations via `draw_latex` / `draw_write_latex` / `draw_equation_showcase` or `draw_latex_matrix(..., brackets=..., max_width=..., max_height=...)`. Use `parse_math=True` on `draw_text_box` / `draw_callout_banner` (default-on across all storyboard templates!) and wrap inline equations/symbols in `$...$` (never use crude Unicode fallback scripts like `𝒩` in plain text). Run `validate` with `check_latex=true` (`--check-latex`) to verify zero silent STIX fallbacks!
3. **Audit layout, LaTeX & TTS pronunciation before rendering**:
   - Keep `caption` natural and human-readable — never put phonetic hacks into captions! Use automatic `tts_pronunciation` normalization, storyboard-level `extra_pronunciations`, or per-beat `tts` overrides for custom names/acronyms, and pass `lang` explicitly for non-English scripts (multilingual engines like NeuTTS automatically lock one consistent document language across all beats to prevent mid-video accent drift).
   - `annolid_explainer_video(action="validate", spec_path="output/videos/<slug>/storyboard.json", check_latex=true, check_tts=true)`
4. **Fast 1-second Visual QA + Contact Sheets**:
   - `annolid_explainer_video(action="preview", spec_path=..., out_dir="output/videos/<slug>", per_beat=true)`
   - Inspect `qa_stills/contact_sheet_*.jpg` and `thumbnail.jpg` to verify zero text/brace overlaps and clean progressive reveals.
5. **Render final 1080p MP4**:
   - `annolid_explainer_video(action="render", spec_path=..., out_dir="output/videos/<slug>", reuse_voiceover=true, per_beat=true)`
   - When tweaking 1 beat later, `reuse_voiceover=true` keeps unchanged beat WAVs cached via content hash and only re-synthesizes the modified beat!

## Repo Hygiene (No Video-Specific Writes or Commits)

- Keep all video-specific files strictly inside gitignored `output/videos/<slug>/` (storyboards, `build_*.py`, local topic-specific helper modules, generated assets, QA stills, voiceover, and MP4s).
- Never write video-specific helpers, domain acronym lists, anecdotes, or topic catalogs into `SKILL.md` (`.agents/skills/` or `annolid/core/agent/skills/`), `docs/`, `annolid/`, or `tests/`.
- Pass topic-specific acronyms and proper nouns locally via `extra_pronunciations` (in `storyboard.json` or `run_explainer_cli_script`) or per-beat `BeatSpec.tts` rather than editing shared narration modules.
- Never commit video-specific scripts, helpers, assets, or skill edits to git.

## Headless CLI Equivalent

```bash
annolid-run explainer-video templates
annolid-run explainer-video scaffold --preset softmax_3b1b --write-script --out output/videos/softmax_3b1b/storyboard.json
annolid-run explainer-video validate --spec output/videos/softmax_3b1b/storyboard.json --check-latex --check-tts
annolid-run explainer-video preview --spec output/videos/softmax_3b1b/storyboard.json --out-dir output/videos/softmax_3b1b --per-beat
annolid-run explainer-video render --spec output/videos/softmax_3b1b/storyboard.json --out-dir output/videos/softmax_3b1b --reuse-voiceover --per-beat --deep-verify
annolid-run video-studio qc --video output/videos/softmax_3b1b/softmax_3b1b.mp4 --quality-profile dark_lecture
annolid-run video-studio repurpose-chapters --bundle-dir output/videos/softmax_3b1b --platform youtube_shorts --caption-style karaoke
annolid-run video-studio receipt-verify --receipt output/videos/softmax_3b1b/video_receipt.json
```

Every completed render writes a SHA-256 `video_receipt.json` with `human_review.status: "pending"`. Use `annolid_video_studio` (or `annolid-run video-studio`) for deep FFmpeg quality gates (`qc`), Shorts/Reels/TikTok/Square chapter repurposing with platform safe-area previews & burned captions (`repurpose`, `repurpose_chapters`, `burn_captions`), dead-air trimming (`trim_silence`), preflight-checked clip merges (`merge`), and receipt verification/approval (`verify_receipt`, `approve_receipt`).

For bespoke custom animations in Python, import reusable primitives from `annolid.services.explainer_video_kit` (`run_explainer_cli_script` with `--check-tts` / `--qa-only --qa-per-beat --scenes ... --silent` / `--ribbon-style` / `--background-music` / `--encoder` and `extra_pronunciations={...}`, `check_latex_expression`, `draw_ambient_stage_life`, `draw_act_interlude`, `draw_prediction_challenge`, `NotationItem`, `draw_notation_legend`, `draw_equation_showcase`, `STORY_KIND_STYLES`, `draw_case_study_card`, `ValueTracker`, `Camera2D`, `Camera3D`, `Camera3DTrack`, `ThreeDAxes`, `draw_surface_3d`, `draw_parametric_curve_3d`, `draw_spheres_3d`, `draw_plane_3d`, `draw_vector_3d`, `draw_vector_field_3d`, `draw_mesh_3d`, `transform_mesh_3d`, `draw_billboard_latex_3d`, `ThreeJSSceneConfig`, `build_threejs_lattice_object`, `render_threejs_explainer_clip`, `NumberPlane`, `draw_function_graph`, `draw_scatter_with_fit`, `draw_heatmap_panel`, `draw_1d_signal_card`, `draw_dual_signal_compare_card`, `draw_vector_field_2d`, `draw_portrait_medallion`, `draw_archival_plate`, `draw_story_cameo`, `draw_scene_header_with_cameo`, `draw_quote_ribbon`, `draw_beat_stepper`, `draw_history_timeline`, `draw_equation_anatomy`, `draw_equation_derivation`), and keep any topic-specific custom drawing or simulation helpers local to `output/videos/<slug>/`.

For GUI desktop authoring with a live interactive timeline scrubber and `ValueTracker` test slider, open **AI & Models → Explainer Video Studio (3B1B / Lecture)…** in Annolid.
