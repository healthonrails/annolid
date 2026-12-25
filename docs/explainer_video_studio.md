# Explainer Video Studio (3Blue1Brown / Andrew Ng Style)

Annolid includes an end-to-end **Explainer Video Studio** (Desktop GUI, Headless CLI, Python motion kit, and Annolid Bot tool) designed specifically for clear, animated **1920×1080** concept lectures inspired by **3Blue1Brown (Manim)** and **Andrew Ng's** step-by-step teaching style.

Instead of cramming walls of static bullet cards onto one slide, the studio centers around four pedagogical principles:

1. **One Concept Per Slide — Add More Slides Instead of Cramming**: Every scene states a single `concept_goal` and reveals ideas progressively with generous dark blackboard whitespace (`3b1b_classic`, `dark_lecture`, `annolid_teal_board`, or `chalkboard_warm`). The top chapter ribbon scales cleanly to 10–16+ slides (compact `i / N` badge + sliding tab window), and storyboard validation flags overcrowded slides.
2. **Woven Human Storytelling & Real-World Success/Failure Stakes Across Every Chapter**: Never trap history inside a single isolated "Slide 2" timeline dump. Introduce each pioneer right at the concept their insight unlocked (`story_aside` with `story_kind="origin"|"eureka"|"failure"|"triumph"|"near_miss"|"rivalry"|"paradox"`, `discovery_story`, `draw_archival_plate`), and anchor the math in real-world engineering triumphs, failures, and near-misses (`case_study` / `draw_case_study_card`) backed by exact STIX LaTeX causes.
3. **Publication-Grade LaTeX, Explicit Notation Guides & Color-Coded Derivations**: Explain unfamiliar mathematical symbols up front with a dedicated `equation_notation` slide (`NotationItem` + `draw_notation_legend` / `draw_equation_showcase`) or optional `payload.notation` symbol keys, render all display and inline `$...$` equations via STIX LaTeX (including matrices, block-matrix `\hline` dividers, labeled arrows `\xrightarrow`, `\underbrace`/`\overbrace`, `\overset`/`\underset`, and `\boxed`), then dissect terms (`equation_anatomy`) and animate derivations step by step (`equation_derivation`).
4. **Live Continuous Dynamics (`ValueTracker`, `NumberPlane`, `Camera2D`)**: Smoothly sweep parameters across beats while curves, tangent slopes, isotropic 2×2 linear transformation grids (`NumberPlane(..., equal_aspect=True)`), probability bars, and architecture signal pulses update continuously at 30 FPS.

---

## Desktop GUI Studio (Live Timeline Preview)

Open **AI & Models → Explainer Video Studio (3B1B / Lecture)…** inside Annolid:

- **Tab 1 — Storyboard & Pedagogy**: Pick a built-in preset (`softmax_3b1b`, `linear_transform`, `gradient_descent`, `concept_starter`) or open an existing JSON/YAML storyboard, reorder scenes, attach optional **Story Cameos** (scientist name, life/discovery anecdote, and portrait or discovery illustration picker) to any scene, assign beat `focus` IDs and `ValueTracker` parameter targets, and view live pedagogical + storytelling audit feedback.
- **Tab 2 — Live Animated Preview**: Play or scrub any scene in real time on a 16:9 canvas, jump directly to individual beats, and toggle **Interactive ValueTracker Override** to sweep Temperature, tangent position, or matrix warp interactively with your mouse.
- **Tab 3 — Voice, Script & Export**: Reuse your active [Voice & Narration Studio](voice_and_narration.md) voice, export a clean runnable `build_video.py`, generate 1-second per-beat QA contact sheets, or render a verified 1080p H.264 + EBU R128 `loudnorm` MP4 in a background thread.

---

## Headless CLI (`annolid-run explainer-video`)

```bash
# 1. Inspect built-in 3B1B/Andrew Ng templates, palettes, and presets
annolid-run explainer-video templates

# 2. Scaffold a storyboard and runnable Python driver
annolid-run explainer-video scaffold \
  --preset softmax_3b1b \
  --palette 3b1b_classic \
  --write-script \
  --out output/videos/softmax_3b1b/storyboard.json

# 3. Validate schema, safe AST math, frame density, notation coverage, and STIX LaTeX
annolid-run explainer-video validate \
  --spec output/videos/softmax_3b1b/storyboard.json \
  --check-latex

# 4. Fast 1-second visual QA stills + per-beat contact sheets
QT_QPA_PLATFORM=offscreen annolid-run explainer-video preview \
  --spec output/videos/softmax_3b1b/storyboard.json \
  --out-dir output/videos/softmax_3b1b \
  --per-beat

# 5. Render final 1080p MP4 (reuses unchanged beat WAVs automatically via content hash)
QT_QPA_PLATFORM=offscreen annolid-run explainer-video render \
  --spec output/videos/softmax_3b1b/storyboard.json \
  --out-dir output/videos/softmax_3b1b \
  --reuse-voiceover --per-beat
```

---

## Built-In Animated Scene Templates

| Template | Best For | Visual Dynamics |
| --- | --- | --- |
| `title_hook` | Opening curiosity hook | Hero question + progressive `Write`-style LaTeX teaser + woven origin cameo |
| `discovery_story` | Scientist life & picture vignette | Ken Burns archival discovery plate, portrait medallion, human backstory/quote, and formula link |
| `case_study` | Real failure, near-miss & triumph stakes | 3-act beat reveal: real-world incident stakes, STIX LaTeX hidden math cause, and fix/lesson (+ optional plate & quote) |
| `equation_notation` | Explaining symbols before proofs | Dedicated STIX LaTeX hero equation paired with a beat-spotlighted color-coded notation & domain glossary |
| `history_timeline` | Optional multi-era recap rail | Glowing timeline rail (use sparingly; prefer weaving origins naturally across concept scenes) |
| `equation_anatomy` | Breaking hard equations apart | Color-coded LaTeX terms, single-term spotlighting, `SurroundingRectangle`, `Brace`, worked check |
| `equation_derivation` | Algebraic proofs & tricks | Stacked progressive steps with transformation reason pills & dimmed prior context |
| `intuition_visual` | Live parameter intuition | `ValueTracker` dial sweeping morphing Softmax/bar distributions or 1D `NumberLine` |
| `function_dynamics` | Calculus & curves | `NumberPlane`, safe AST-evaluated `f(x, p)`, area shading, Riemann bars, live tangent slope |
| `linear_transform` | Linear algebra intuition | Real-time 2×2 grid warp `I → A`, glowing `î` / `ĵ` basis vectors, determinant parallelogram |
| `pipeline_flow` | Algorithms & architectures | Glowing flow nodes with animated light packets travelling along edges |
| `comparison_split` | Naive vs. principled contrast | Beat-synced two-column contrast + bottom design rule banner |
| `summary_takeaways` | Master reference & rules | Hero master equation + 3 staggered golden rule cards |

---

## Manim-Inspired Python Primitives (`explainer_video_kit` & `explainer_motion`)

For bespoke animations in Python, import directly from `annolid.services.explainer_video_kit` (lazy Qt/Matplotlib imports keep lean `annolid[gui]` clean):

- **Rate functions**: `smooth`, `smootherstep`, `rush_into`, `rush_from`, `there_and_back`, `overshoot`, `spring`, `wiggle`, `lagged_progress`, `beat_window`, `beat_pulse`.
- **Continuous state & camera**: `ValueTracker`, `Camera2D`, `CameraState`, `camera_focus_rect`.
- **Pedagogical, notation & documentary storytelling builders**: `NotationItem` + `draw_notation_legend` + `draw_equation_showcase`, `EquationTerm` + `draw_equation_anatomy`, `DerivationStep` + `draw_equation_derivation`, `STORY_KIND_STYLES` + `draw_case_study_card`, `HistoryMilestone` (`formula_tex`, `key_insight`, `portrait_path`, `years`, `location`, `life_note`, `portrait_focus`) + `draw_history_timeline`, `draw_portrait_medallion`, `draw_archival_plate` (with continuous Ken Burns motion), `draw_story_cameo` (`story_kind=` + inline `$...$` math), `draw_scene_header_with_cameo`, `draw_quote_ribbon`, `draw_beat_stepper`, `draw_write_latex`, `draw_callout_banner`, `check_latex_expression`.
- **Math, plotting, signal & flow visuals**: `NumberPlane` (`.draw`, `.draw_transformed_grid`, `equal_aspect=True`), `draw_function_graph`, `draw_scatter_with_fit`, `draw_heatmap_panel`, `draw_1d_signal_card`, `draw_dual_signal_compare_card`, `draw_vector_field_2d`, `draw_number_line`, `draw_vector_2d`, `draw_curly_brace`, `draw_surrounding_rect`, `draw_focus_dimmer`, `draw_parameter_slider`, `draw_morphing_bars`, `draw_flow_node`, `draw_signal_flow`.
- **Zero-boilerplate script runner**: `run_explainer_cli_script(...)` + `audit_scene_beats(...)` for custom Python explainer scripts (`--audit-only`, `--check-tts`, `--qa-only`, `--qa-per-beat`, `--synthesize-only`, `--reuse-voiceover`).
- **Incremental per-beat TTS caching**: `synthesize_beat_narration(..., reuse_existing=True)` hashes each beat's spoken text and active voice settings so editing a single beat only re-synthesizes that beat, normalizing common ML/scientific acronyms and units while accepting per-video overrides via `extra_pronunciations={...}` or `BeatSpec.tts`.
- **Project hygiene**: Keep all video-specific build scripts, custom topic visualizers/simulations, `extra_pronunciations` maps, storyboards, and assets inside gitignored `output/videos/<slug>/` — never add single-video content into agent skills, docs, or shared `annolid/` modules.

---

## Post-Render Quality Gates, Video Receipts & Multi-Format Repurposing

Every completed render writes a verifiable `video_receipt.json` containing SHA-256 digests of inputs and outputs, pipeline operations, quality results, and a `human_review.status: "pending"` checkpoint.

Use `annolid-run video-studio` (or the sandboxed `annolid_video_studio` Bot tool) for local-first post-production:

```bash
# Inspect platform presets (YouTube 1080p, Shorts, TikTok, Reels, X Square) & QC profiles
annolid-run video-studio presets

# Run deep FFmpeg quality gates (EBU R128 loudness, true peak, black/freeze/silence, A/V drift)
annolid-run video-studio qc --video output/videos/softmax_3b1b/softmax_3b1b.mp4 --quality-profile dark_lecture

# Repurpose chapters into 9:16 Shorts with safe-area burned captions & safe-area QA preview still
annolid-run video-studio repurpose-chapters \
  --bundle-dir output/videos/softmax_3b1b \
  --platform youtube_shorts \
  --framing letterbox_blur \
  --caption-style karaoke

# Verify SHA-256 provenance and record human review approval before publishing
annolid-run video-studio receipt-verify --receipt output/videos/softmax_3b1b/video_receipt.json
annolid-run video-studio receipt-approve --receipt output/videos/softmax_3b1b/video_receipt.json --reviewer "editor"
```

---

## Using With Annolid Bot

Annolid exposes the sandboxed `annolid_explainer_video` tool (`list_templates`, `scaffold`, `validate`, `preview`, `render`) alongside `annolid_video_studio` (`list_presets`, `qc`, `repurpose`, `repurpose_chapters`, `burn_captions`, `trim_silence`, `merge`, `verify_receipt`, `approve_receipt`) and the built-in `explainer-video` skill. For screenshot-based GUI walkthroughs, see [Tutorial Video Studio](tutorial_video_studio.md).
