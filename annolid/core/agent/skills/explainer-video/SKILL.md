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
| `list_templates` | Inspect all 11 animated templates (`title_hook`, `history_timeline`, `discovery_story`, `intuition_visual`, `equation_anatomy`, `equation_derivation`, `function_dynamics`, `linear_transform`, `pipeline_flow`, `comparison_split`, `summary_takeaways`), 4 board palettes (`3b1b_classic`, `dark_lecture`, `annolid_teal_board`, `chalkboard_warm`), and 4 built-in presets. |
| `scaffold` | Generate a complete storyboard JSON/YAML (from preset `softmax_3b1b`, `linear_transform`, `gradient_descent`, or `concept_starter`) plus optional clean `build_video.py` driver (`write_script=true`). |
| `validate` | Validate schema, safe AST math expressions, 1-concept-per-step rules, and woven storytelling engagement (dry-opener detection, multi-scene human story continuity, portrait/anecdote presence). |
| `preview` | 1-second silent visual QA render writing per-scene stills, per-beat stills, scene contact sheets (`qa_stills/contact_sheet_*.jpg`), and `thumbnail.jpg`. |
| `render` | Full beat-synced narration (inheriting Annolid's active PDF Speech voice with incremental per-beat hash caching), 1080p H.264 + EBU R128 loudnorm MP4, SRT captions, `youtube_description.txt`, `x_post.txt`, `README.txt`, and `ffprobe` audit. |

## Standard Production Workflow

1. **Scaffold a 1-concept-per-step storyboard**:
   - `annolid_explainer_video(action="scaffold", preset="concept_starter", topic="...", palette="3b1b_classic", write_script=true, out_path="output/videos/<slug>/storyboard.json")`
2. **Craft a Story-Woven Pedagogical Arc** (edit `storyboard.json` — weave real human discovery stories across the whole video instead of trapping history in one isolated slide!):
   - **Cold-Open Hook (`title_hook`)**: Skip robotic "In this video we will..." openers; start with a concrete human mystery, paradox, or vivid discovery moment + glowing hero formula.
   - **Archival Discovery Vignettes (`discovery_story` / `history_timeline`)**: Pair real scientist life details, struggles, and homemade experiments with portrait medallions and Ken Burns archival plates (or generate cohesive zero-text dark-obsidian illustrations into `assets/`). Never fabricate direct quotes; verify dates & credits.
   - **Woven `characters` & `story_aside` Cameos**: Attach `story_aside` (scientist name, years, life anecdote, portrait path) directly onto `equation_anatomy`, `equation_derivation`, `intuition_visual`, and `function_dynamics` scenes so each pioneer re-appears right beside the equation their insight unlocked!
   - **Color-Coded Equation Anatomy & Live `ValueTracker` Dynamics**: Spotlight ONE colored symbol per beat with concrete numbers, and move continuous curves, slopes, warped grids, or optics benches smoothly across beats.
   - **Summary & Lineage Callbacks (`summary_takeaways`)**: Tie the pioneers' thread together under the master equation + 3 golden rules.
   - **No External Creator Names in Viewer Output**: Never write `3B1B`, `3Blue1Brown`, `Andrew Ng`, or other style-reference names on slides, top-left `brand_label` tabs, badges, eyebrows, thumbnails, narration, captions, or publishing descriptions/hashtags — use clean topic-only labels (e.g., `brand_label="SOFTMAX"`).
   - **Real LaTeX Matrices & Equations Everywhere**: Never put Python-list matrices (`[[1, 2], [3, 4]]`), ASCII/Unicode box brackets, or raw underscore variables (`A_k`, `t_x`) onto slides. Render all matrices, vectors, determinants, piecewise definitions, and derivations via `draw_latex` / `draw_write_latex` (`\begin{bmatrix}`, `\begin{pmatrix}`, `\begin{vmatrix}`, `\begin{Vmatrix}`, `\begin{cases}`, `\begin{aligned}`, augmented `\left[\begin{array}{cc|c}...\end{array}\right]`, `\underbrace{...}_{...}`) or `draw_latex_matrix(..., brackets=..., max_width=..., max_height=...)`, and use `parse_math=True` on `draw_text_box` / `draw_callout_banner` for prose mixed with inline `$...$` equations and matrices.
3. **Audit before rendering**:
   - `annolid_explainer_video(action="validate", spec_path="output/videos/<slug>/storyboard.json")`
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
annolid-run explainer-video validate --spec output/videos/softmax_3b1b/storyboard.json
annolid-run explainer-video preview --spec output/videos/softmax_3b1b/storyboard.json --out-dir output/videos/softmax_3b1b --per-beat
annolid-run explainer-video render --spec output/videos/softmax_3b1b/storyboard.json --out-dir output/videos/softmax_3b1b --reuse-voiceover --per-beat --deep-verify
annolid-run video-studio qc --video output/videos/softmax_3b1b/softmax_3b1b.mp4 --quality-profile dark_lecture
annolid-run video-studio repurpose-chapters --bundle-dir output/videos/softmax_3b1b --platform youtube_shorts --caption-style karaoke
annolid-run video-studio receipt-verify --receipt output/videos/softmax_3b1b/video_receipt.json
```

Every completed render writes a SHA-256 `video_receipt.json` with `human_review.status: "pending"`. Use `annolid_video_studio` (or `annolid-run video-studio`) for deep FFmpeg quality gates (`qc`), Shorts/Reels/TikTok/Square chapter repurposing with platform safe-area previews & burned captions (`repurpose`, `repurpose_chapters`, `burn_captions`), dead-air trimming (`trim_silence`), preflight-checked clip merges (`merge`), and receipt verification/approval (`verify_receipt`, `approve_receipt`).

For bespoke custom animations in Python, import reusable primitives from `annolid.services.explainer_video_kit` (`run_explainer_cli_script` with `--check-tts` / `--qa-only --qa-per-beat --silent` and `extra_pronunciations={...}`, `ValueTracker`, `Camera2D`, `NumberPlane`, `draw_function_graph`, `draw_scatter_with_fit`, `draw_heatmap_panel`, `draw_1d_signal_card`, `draw_dual_signal_compare_card`, `draw_vector_field_2d`, `draw_portrait_medallion`, `draw_archival_plate`, `draw_story_cameo`, `draw_scene_header_with_cameo`, `draw_quote_ribbon`, `draw_beat_stepper`, `draw_history_timeline`, `draw_equation_anatomy`, `draw_equation_derivation`), and keep any topic-specific custom drawing or simulation helpers local to `output/videos/<slug>/`.

For GUI desktop authoring with a live interactive timeline scrubber and `ValueTracker` test slider, open **AI & Models → Explainer Video Studio (3B1B / Lecture)…** in Annolid.
