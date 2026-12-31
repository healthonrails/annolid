---
name: explainer-video
description: Create 1080p beat-synchronized 3Blue1Brown / Andrew Ng animated concept explainer videos with 1-concept-per-step pedagogy, historical timelines, color-coded equation anatomy, step-by-step derivations, Manim-inspired motion & live ValueTracker math dynamics, interactive GUI Studio preview, incremental per-beat TTS caching, per-beat QA contact sheets, and deadlock-free two-pass FFmpeg + loudnorm encoding. Use whenever asked to create an educational or step-by-step concept explainer video in this repository.
---

# 3Blue1Brown / Andrew Ng Animated Explainer Video Studio

Use Annolid's upgraded explainer stack (`annolid.domain.explainer_video`, `annolid.services.explainer_motion`, `annolid.services.explainer_storyboard`, `annolid.services.explainer_video_kit`, CLI `annolid-run explainer-video`, Bot tool `annolid_explainer_video`, and desktop **Explainer Video Studio**) for step-by-step animated lectures on math, ML, algorithms, physics, systems, or biology.

For screenshot/clip-based GUI walkthroughs, use `annolid-run tutorial-video` (`annolid/core/agent/skills/tutorial-video/SKILL.md`).

---

## 0. Hard Boundary: Keep Video-Specific Content Out of Skills, Repo Modules & Git

Producing an individual explainer video must **never** modify or pollute tracked repository files:

1. **Keep all video-specific files strictly inside gitignored `output/videos/<slug>/`**: storyboards, `build_*.py` scripts, local topic-specific helper modules (e.g., `output/videos/<slug>/<topic>_primitives.py`), generated archival illustrations/portraits, QA stills, voiceover WAVs, captions, and MP4s.
2. **Never write video-specific content into skills** (`.agents/skills/*/SKILL.md` or `annolid/core/agent/skills/*/SKILL.md`) or `docs/`: do not add per-video helper catalogs, domain-specific drawing/simulation functions, topic acronym dumps, or one-off historical anecdotes from a video you produced.
3. **Never add video-specific helper modules, TTS acronym rules, or tests into `annolid/` or `tests/`** as a side effect of making a video. Keep topic-specific visuals/simulations local to `output/videos/<slug>/`, and pass topic-specific acronyms or proper nouns via `extra_pronunciations={...}` (or per-beat `BeatSpec.tts=...`) rather than editing `explainer_video_narration.py`.
4. **Never commit video-specific content, helpers, assets, or skill edits.** Only modify shared `annolid/` studio modules, docs, or skills when explicitly asked to add a reusable cross-topic capability — and still never run `git commit` unless explicitly instructed.

---

## 1. The 3Blue1Brown + Andrew Ng + Documentary Storytelling Playbook (Follow Every Time)

Never generate static walls of 6 dense bullet cards fading in at once, and **never isolate human history inside a single disconnected timeline slide**. Every explainer video must obey seven core craft rules:

1. **One Concept Per Slide — Uncapped Long-Form Multi-Act Structure (No 12-Tab Ceiling!)**:
   - Give each slide ONE clear `concept_goal` and generous dark obsidian breathing space (`THREE_BLUE_ONE_BROWN_PALETTE` / `3b1b_classic` by default — aim for **>= 25–30% calm negative space**).
   - **Never compress a rich story into 10–12 cramped slides!** Tell complete, gripping stories across **12–25+ spacious single-focus slides organized into 3–5 narrative sections** (`act="The Mystery"`, `act="The Hidden Law"`, `act="3D Lab"`, `act="Real-World Stakes"` — **never put literal `"Act I"` / `"Act II"` prefixes** in section labels, headers, or narration!).
   - `draw_top_ribbon(..., ribbon_style="auto", rail_position="bottom")` automatically scales cleanly to **any length** and places the proportional YouTube-style segmented chapter bar along the **bottom edge** of the frame (keeping the top bar uncluttered):
     - When scenes specify section labels (`act`), it renders clean **section pills (with any accidental `"Act I"` prefixes stripped) + active chapter pill + bottom segmented chapter bar** (`"acts"` mode).
     - When decks have `> 10` scenes without sections, it switches cleanly to **active-chapter breadcrumb + Next teaser + bottom segmented chapter bar** (`"chapters"` mode) — zero cramped 11px truncated tabs!
     - Use `"tabs"` for compact `<= 10` scene decks, or `"minimal"` for maximum cinema/3D canvas space.
   - **Frame Visual Density Budget**: at most **1 primary visual hero** (plot, 3D stage, archival plate, or equation stage) + **1 concise takeaway card** per slide; keep cards to `<= 3–4` concise points, main body copy `>= 17–19 px`, and `<= 4` spoken beats (`20–42` words per beat, `<= 160` words per scene) so beats stay crisp (`~8–13 s`).
   - **YouTube Documentary Pacing & Storytelling Rhythm**:
     - Use **`act_interlude`** (`draw_act_interlude`) with `transition="dip_to_black"` between major story acts to create cinematic breathers that reset viewer attention in 10–25 minute documentaries!
     - Use **`prediction_challenge`** (`draw_prediction_challenge`) to pose surprising **"Pause & Predict"** intuition traps (crossing out the common misconception in crimson before illuminating the verified mathematical truth in emerald/gold!).
     - Vary visual rhythm — never run 4+ consecutive static equation/text slides without interleaving a live simulation, 3D lab, `prediction_challenge`, `case_study`, or `act_interlude` (enforced by `validate_explainer_storyboard` and `audit_scene_beats`!).
     - Keep subtle continuous stage motion active (`ambient_motion=True`, enabled by default via `draw_ambient_stage_life`; the bottom beat progress bar stays **off** by default unless `show_beat_rail=True` is explicitly opted in) so calm slides breathe smoothly and avoid false-positive `freeze_frames` QC penalties.
     - **Shared Studio Intro & Outro Bookends (Bumper-Only Music + Spoken Sign-Off by Default)**: Every explainer automatically opens with a shared 3.2 s animated title bumper (`include_intro=True`) and closes with a shared *Key Takeaways* + YouTube end-screen card (`include_outro=True`) that both displays and speaks *"Thank you for watching! If you enjoyed this video, please consider liking and subscribing for more visual explainers."* over gently ducked warm intro/outro studio music (`bookend_music=True`), while keeping the **main spoken content 100% clean and dry by default** (`background_music=None` unless you explicitly opt into `"documentary"` / `"sizzle"` / custom WAV under narration). Pass `--no-intro`, `--no-outro`, `--no-bookend-music`, or `--no-outro-speech` to customize.
     - Use per-scene `transition="crossfade" | "dip_to_black" | "slide_left"` to match narrative beats.
   - Split multi-part derivations (setup/geometry slide → algebra derivation slide), split multi-parameter `ValueTracker` labs (1 full-width live lab per slide instead of two squished side-by-side plots), and give dense equations their own **Notation & Symbol Guide** slide (`equation_notation`) before dissecting or proving them!
2. **Cold-Open Human Mystery (Zero Dry Lecture Openers)**: Never begin with *"Hello everyone, in this video we will learn..."*. Open inside a concrete human puzzle, paradox, experimental surprise, or historical turning point that pulls viewers forward.
3. **Weave History, Human Drama & Real-World Success/Failure Stories Naturally Across Frames (NEVER Dump History Onto One Slide!)**:
   - **Ban the "Slide 2: History Timeline" Dump!** Never trap all pioneers, dates, and eras inside a single disconnected history slide (`history_timeline`). Instead, introduce each scientist, rivalry, or turning point **right on the slide where their idea unlocks the viewer's puzzle** (e.g., introduce Boltzmann right where Temperature $T$ appears; introduce Cayley right where chained warps become matrix products)!
   - **Add Real-World Failure, Near-Miss & Triumph Stories**: Make every video scientifically rigorous *and* gripping to watch by weaving verified real-world stakes — famous engineering failures, aerospace near-misses, scientific rivalries, serendipitous breakthroughs, or modern triumphs — using the dedicated **`case_study`** template (`draw_case_study_card`), `discovery_story`, and outcome-styled `story_aside` cameos (`story_kind="origin" | "eureka" | "failure" | "triumph" | "near_miss" | "rivalry" | "paradox"`). Every dramatic story must link directly to its **exact STIX LaTeX mathematical cause** (what happened → why the math caused it → how engineers/scientists solved it)!
   - **Scientific & Historical Accuracy**: Fact-check all years, locations, biographies, incidents, and credit attributions. Never fabricate quotes or fictional disasters — label real paraphrases clearly (`paraphrased` or `principle`) and credit public-domain / AI-illustrated archival plates honestly.
   - **Generating Cohesive Discovery & Case-Study Plates**: When local portraits/plates are not supplied, use the `image-generator` (Nano Banana) subagent to generate 3–4 unified 4:3 dark-obsidian + antique-gold + cyan museum-editorial documentary illustrations (with **zero text inside images**) stored in `<out_dir>/assets/`, then weave them naturally across Acts I–III (`draw_archival_plate` + `draw_portrait_medallion` + `draw_quote_ribbon`).
4. **Explain Every Math Notation & Dissect Hard Equations in Color**:
   - **Never show unfamiliar math symbols without defining them!** Whenever a key formula introduces Greek letters, operators, indices, or spaces (e.g., $\mu, \sigma, \nabla_\theta \mathcal{L}, \mathbb{R}^n$), dedicate a calm **`equation_notation`** slide (or `NotationItem` + `draw_notation_legend` / `draw_equation_showcase`) rendering every symbol in color-coded STIX LaTeX alongside its plain-English name, domain/units, and intuition!
   - Never dump an intimidating equation in flat white. Use `EquationTerm` + `draw_equation_anatomy` (or template `equation_anatomy`) to color-code each semantic term and spotlight **one term per beat** — dimming inactive terms, tracing a glowing Manim `SurroundingRectangle` + cubic-Bézier `Brace` underneath, and showing the intuition + concrete worked numerical check (with inline `$...$` LaTeX enabled automatically)!
5. **Animate Algebraic Derivations Step by Step**: Use `DerivationStep` + `draw_equation_derivation` (or template `equation_derivation`) so previous steps softly dim above while the new transformation reveals with `draw_write_latex` and a transformation reason pill — ideally paired side-by-side with the discoverer's archival plate or cameo!
6. **Move Continuous Math Dynamics (`ValueTracker` + `NumberPlane` + `Camera2D` + 3D `Camera3D`)**: Instead of showing 3 static frozen snapshots side-by-side, drive live parameters smoothly across beats with `ValueTracker`:
   - Morphing probability distributions (`draw_morphing_bars` + `draw_parameter_slider`)
   - Live `NumberPlane` curves with shaded area, Riemann bars, or a sliding tangent line & slope readout (`draw_function_graph(..., tangent_x=...)`)
   - Real-time 2x2 Essence-of-Linear-Algebra warped coordinate grids with basis vectors & determinant area (`plane.draw_transformed_grid(...)`)
   - Native Manim-style 3D math & physics (`Camera3D`, `Camera3DTrack`, `ThreeDAxes`, `draw_surface_3d`, `draw_parametric_curve_3d`, `draw_vector_3d`, `draw_vector_field_3d`, `draw_mesh_3d`, `transform_mesh_3d`, `draw_billboard_latex_3d`) or declarative `scene_3d` scenes — plus optional Tier-2 GPU PBR WebGL clips via Annolid's bundled offline Three.js (`annolid.services.explainer_threejs_3d`) when a scene needs PBR shadows, intersecting meshes, or `.glb`/`.stl`/`.obj`/`.ply` models!
   - Scientific plots, fields, and signal cards (`draw_scatter_with_fit`, `draw_heatmap_panel`, `draw_1d_signal_card`, `draw_dual_signal_compare_card`, `draw_vector_field_2d`, `draw_flow_node`, `draw_signal_flow`)
   - Smooth pan/zoom focus (`Camera2D` + `CameraState` + `camera_focus_rect`)
7. **Pre-Flight TTS Audit + Instant Subset QA + Crash-Resilient Incremental TTS + Pipelined Encoding**: Always run `--check-tts` (checks pronunciation & story pacing in 0.1s) and `qa_only=True, qa_per_beat=True, silent=True` first, inspecting EVERY `qa_stills/contact_sheet_*.jpg` + `thumbnail.jpg` with `read_file` BEFORE synthesizing or encoding! When polishing a single scene of a long 20-scene documentary, pass `--scenes <id1,id2>` (or `qa_scenes=[...]`) for `< 0.5 s` subset QA previews! During TTS synthesis, every beat WAV and `voiceover/beat_cache_index.json` is checkpointed immediately (with bounded automatic retry), so even an interrupted 60-beat narration resumes cleanly with `--reuse-voiceover`. Pass 1 encoding runs through a zero-copy ring-buffered async FFmpeg pipe (with optional `--encoder videotoolbox` on macOS), and Pass 2 atomically replaces the final MP4!
8. **Never Put Style-Inspiration or External Creator Names in Viewer-Facing Output**: Adopt clear visual geometry and step-by-step intuition without ever writing `3B1B`, `3Blue1Brown`, `Andrew Ng`, or similar creator/channel references onto slides, top-left `brand_label` tabs, badges, eyebrows, thumbnails, narration, captions, or YouTube/X descriptions and hashtags (it confuses viewers into thinking those creators authored the video). Use clean topic-focused labels like `brand_label="SOFTMAX"` or `brand_label="SIGMOID"`.
9. **Publication-Grade LaTeX Rendering Everywhere (Zero Raw Math, Zero Silent Fallbacks)**:
   - **Never** write matrices as Python lists (`[[1, 2], [3, 4]]`), ASCII brackets, Unicode box-drawing brackets (`⎡ ⎢ ⎣`), or raw subscripts/powers (`A_k`, `p_i`, `lambda^n`, `e^{-m}`) in plain slide text or cards!
   - Always render ALL display equations, matrices, vectors, determinants, piecewise definitions, labeled arrows, stacked relations, overbraces/underbraces, and highlighted results with real LaTeX via `draw_latex` / `draw_write_latex` / `draw_equation_showcase` (`\begin{bmatrix}`, `\begin{pmatrix}`, `\begin{vmatrix}`, `\begin{Vmatrix}`, `\begin{Bmatrix}`, `\begin{cases}`, `\begin{aligned}`, augmented `\left[\begin{array}{cc|c}...\end{array}\right]`, post-bracket scripts `^\top`/`^{-1}`/`^+`, `\underbrace{...}_{...}`, `\overbrace{...}^{...}`, **real labeled arrows** `\xrightarrow[sub]{sup}` / `\xleftarrow` / `\xleftrightarrow`, `\overset`, `\underset`, `\stackrel`, `\triangleq`, `\boxed{...}`, `\operatorname{...}`), or `draw_latex_matrix(..., brackets=..., max_width=..., max_height=..., vdividers=...)` for per-cell color-coded matrices.
   - Inside cards that mix prose with math, pass `parse_math=True` to `draw_text_box` or `draw_callout_banner` (enabled by default across all declarative storyboard templates, `draw_equation_anatomy`, `draw_equation_derivation`, and `draw_notation_legend`!) and wrap ALL inline formulas/matrices/symbols in `$...$` (escape literal currency as `\$`). Pass `max_height=...` alongside `max_width=...` inside fixed-height cards so tall expressions never clip, and avoid ugly fallback Unicode script glyphs (`𝒩`, `𝔰`) in plain Qt text—use true LaTeX `$\mathcal{N}$`, `$\mathfrak{g}$` instead!
   - Run `annolid-run explainer-video validate --spec ... --check-latex` (or call `check_latex_expression(tex)` in custom Python scripts) before rendering to guarantee 100% STIX LaTeX parsing with zero silent fallbacks.

---

## 2. Three Ways to Produce an Explainer Video

### Option A — Fast Declarative Storyboard + CLI / Bot Tool (Recommended Default)

Supports 16 built-in 3Blue1Brown + Andrew Ng + YouTube Documentary templates (`title_hook`, `act_interlude`, `prediction_challenge`, `discovery_story`, `case_study`, `intuition_visual`, `equation_notation`, `equation_anatomy`, `equation_derivation`, `function_dynamics`, `linear_transform`, `scene_3d`, `pipeline_flow`, `comparison_split`, `summary_takeaways`, plus optional legacy `history_timeline`), multi-act `act` grouping + per-scene `transition` (`crossfade` | `dip_to_black` | `slide_left`), scalable `ribbon_style` (`auto` | `acts` | `chapters` | `tabs` | `minimal`), optional `background_music` (`documentary` | `sizzle` | WAV path), woven `characters` + outcome-typed `story_aside` cameos (`story_kind="origin"|"eureka"|"failure"|"triumph"|"near_miss"|"rivalry"|"paradox"`), optional `payload.notation` symbol keys, 4 palettes (`3b1b_classic`, `dark_lecture`, `annolid_teal_board`, `chalkboard_warm`), and 4 story-woven presets (`softmax_3b1b`, `linear_transform`, `gradient_descent`, `concept_starter`):

```bash
# 1. Inspect templates, palettes, and built-in presets
annolid-run explainer-video templates

# 2. Scaffold a storyboard (+ optional clean 80-line build_video.py driver)
annolid-run explainer-video scaffold \
  --preset softmax_3b1b \
  --topic "Softmax & Temperature" \
  --palette 3b1b_classic \
  --write-script \
  --out output/videos/my_concept/storyboard.json

# 3. Run schema + safe-math + frame-density + notation + STIX LaTeX + TTS pronunciation audit
annolid-run explainer-video validate --spec output/videos/my_concept/storyboard.json --check-latex --check-tts

# 4. 1-second silent Visual QA stills + per-beat contact sheets (100% sandboxed)
QT_QPA_PLATFORM=offscreen annolid-run explainer-video preview \
  --spec output/videos/my_concept/storyboard.json \
  --out-dir output/videos/my_concept \
  --per-beat

# 5. Synthesize narration using Annolid's active PDF Speech / Voice Studio voice
#    (only TTS step needs access to ~/.annolid/ when sandboxed)
QT_QPA_PLATFORM=offscreen annolid-run explainer-video narrate \
  --spec output/videos/my_concept/storyboard.json \
  --out-dir output/videos/my_concept \
  --reuse-voiceover

# 6. Final 1080p H.264 + EBU R128 loudnorm + soft captions + YouTube/X drafts + ffprobe verify
QT_QPA_PLATFORM=offscreen annolid-run explainer-video render \
  --spec output/videos/my_concept/storyboard.json \
  --out-dir output/videos/my_concept \
  --reuse-voiceover --per-beat
```

### Option B — Interactive Desktop UI (**Explainer Video Studio**)

Open **AI & Models → Explainer Video Studio (3B1B / Lecture)…** in Annolid to:
- Edit storyboards, beats, focus terms, `ValueTracker` targets, and equation/history/math payloads with live pedagogical audit feedback.
- Scrub and play any scene live on a 16:9 Qt canvas (**Tab 2: Live Animated Preview**) with beat-jump buttons and an interactive `ValueTracker` parameter slider.
- Export `build_video.py`, run 1s per-beat QA previews, or render 1080p MP4s in a background thread.

### Option C — Bespoke Custom Python Animation Script (`explainer_video_kit` + `explainer_motion`)

Import directly from `annolid.services.explainer_video_kit` (re-exports all Manim-style primitives from `explainer_motion` with lazy Qt/Matplotlib imports):

- **Palettes**: `THREE_BLUE_ONE_BROWN_PALETTE` (`3b1b_classic`), `DARK_LECTURE_PALETTE`, `ANNOLID_TEAL_BOARD_PALETTE`, `CHALKBOARD_WARM_PALETTE`
- **Manim Rate Functions & Choreography**: `smooth`, `smootherstep`, `rush_into`, `rush_from`, `there_and_back`, `there_and_back_with_pause`, `double_smooth`, `overshoot`, `spring`, `wiggle`, `lerp`, `lagged_progress`, `beat_prog`, `beat_span`, `beat_window`, `beat_pulse`
- **Continuous Variables & Camera**: `ValueTracker` (`.animate_to(beat_id, target, frac_start, frac_end)`), `Camera2D`, `CameraState`, `camera_focus_rect`
- **Pedagogical, Notation & Documentary Storytelling Components**: `NotationItem` + `draw_notation_legend` + `draw_equation_showcase`, `EquationTerm` + `draw_equation_anatomy`, `DerivationStep` + `draw_equation_derivation`, `STORY_KIND_STYLES`, `draw_act_interlude` (cinematic multi-act chapter break card), `draw_prediction_challenge` (interactive viewer intuition puzzle with trap cross-out & verified payoff), `draw_case_study_card` (3-act real-world failure, near-miss, rivalry, or triumph stakes + STIX math cause + fix), `HistoryMilestone` (`formula_tex`, `key_insight`, `portrait_path`, `years`, `location`, `life_note`, `portrait_focus`) + `draw_history_timeline`, `draw_portrait_medallion` (face-framed circular medallion with image or engraved monogram crest), `draw_archival_plate` (museum-framed picture with continuous non-freezing Ken Burns pan/zoom, year/location stamp, caption & credit), `draw_story_cameo` (outcome-styled woven backstory strip with `story_kind=` and inline `$...$` math), `draw_scene_header_with_cameo` (auto-fitting header + beat stepper + top-right cameo), `draw_quote_ribbon` (serif italic historical quote card), `draw_beat_stepper`, `draw_callout_banner` (Greek-case-safe badges + inline `$...$` math), `draw_text_box`, `draw_write_latex`, `check_latex_expression`
- **Manim Math, 3D Geometry, Plotting, Signal & Flow Primitives**: `NumberPlane` (`.c2p`, `.p2c`, `.draw`, `.draw_transformed_grid`), `draw_function_graph` (`fill_under`, `riemann_n`, `tangent_x`), **Tier-1 Native 3D Engine** (`Camera3D`, `Camera3DTrack`, `ThreeDAxes`, `Mesh3D`, `COLORMAPS_3D`, `draw_surface_3d` with heightfields/parametric/morph/partial-slice curves, `draw_parametric_curve_3d` with `project_xy`/`project_xz`/`project_yz` coordinate-plane shadows, `draw_spheres_3d` with specular spheres & bonds, `draw_plane_3d` translucent cutting planes, `draw_vector_3d`, `draw_vector_field_3d`, `draw_mesh_3d`, `transform_mesh_3d`, `make_sphere_mesh`/`make_torus_mesh`/`make_cylinder_mesh`/`make_cone_mesh`/`make_cube_mesh`, `draw_point_3d`, `draw_billboard_latex_3d`), **Tier-2 Optional Offline Three.js PBR Bridge** (`ThreeJSSceneConfig`, `build_threejs_surface_object`, `build_threejs_tube_object`, `build_threejs_lattice_object`, `build_threejs_solid_object`, `build_threejs_model_object`, `build_threejs_orbit_frames`, `check_threejs_capture_available`, `render_threejs_explainer_clip` with zero-socket Playwright routing & per-frame mesh updates), `draw_scatter_with_fit` (measured data + model curve), `draw_heatmap_panel` & `array_to_colormap_qimage` (2D scientific field cards), `draw_1d_signal_card` & `draw_dual_signal_compare_card` (1D signal plots & side-by-side comparisons), `draw_vector_field_2d`, `draw_number_line`, `draw_vector_2d`, `draw_curly_brace`, `draw_surrounding_rect`, `draw_focus_dimmer`, `draw_parameter_slider`, `draw_morphing_bars`, `draw_flow_node`, `draw_signal_flow` (put any topic- or video-specific diagrams/simulations in a local module inside `output/videos/<slug>/`, never in `annolid/services/` or this skill)
- **Drop-In Script Runner & Pre-Flight Audits**: `run_explainer_cli_script(...)` (replaces 60 lines of `argparse` boilerplate with `--audit-only`, `--check-tts`, `--lang`, `--qa-only`, `--qa-per-beat`, `--scenes`, `--synthesize-only`, `--reuse-voiceover`, `--no-cache`, `--silent`, `--ribbon-style`, `--background-music`, `--no-ambient-motion`, `--show-beat-rail`, `--no-intro`, `--no-outro`, `--no-bookend-music`, `--encoder`), `audit_scene_beats(...)`, and `annolid.services.tts_pronunciation` (`normalize_tts_text`, `detect_document_language`, `audit_narration_pronunciation`)
- **Classic, Bookend & Navigation Primitives**: `draw_board_background`, `draw_ambient_stage_life`, `draw_top_ribbon` (`ribbon_style="auto"|"acts"|"chapters"|"tabs"|"minimal"`, `rail_position="bottom"|"top"|"none"`), `clean_section_label`, `SUPPORTED_RIBBON_STYLES`, `BookendConfig`, `DEFAULT_OUTRO_CTA`, `DEFAULT_OUTRO_SUBTEXT`, `DEFAULT_OUTRO_SPEECH`, `draw_explainer_intro_frame`, `draw_explainer_outro_frame`, `synthesize_bookend_music_bumper`, `synthesize_bookend_outro_voice`, `compose_bookended_audio_track`, `draw_scene_header`, `draw_card`, `draw_pill`, `draw_fraction`, `draw_latex`, `draw_latex_matrix`, `draw_hand_underline`, `draw_hand_oval`, `draw_arrow`, `draw_bbox`, `compute_iou`, `draw_pr_axes`

> **LaTeX & Matrix Tip**: `render_latex_qimage` (in `annolid.services.explainer_latex`, re-exported via `explainer_video_kit`) renders STIX mathtext via lazy Matplotlib combined with crisp Qt vector delimiters and ornaments for `\begin{bmatrix}`, `\begin{pmatrix}`, `\begin{vmatrix}`, `\begin{Vmatrix}`, `\begin{Bmatrix}`, `\begin{matrix}`, `\begin{smallmatrix}`, `\begin{cases}`, `\begin{aligned}`, augmented `\left[\begin{array}{cc|c}...\end{array}\right]`, post-bracket scripts (`^\top`, `^{-1}`, `^+`), `\underbrace{...}_{...}`, `\overbrace{...}^{...}`, real labeled arrows (`\xrightarrow[sub]{sup}`, `\xleftarrow`, `\xleftrightarrow`), stacked relations (`\overset`, `\underset`, `\stackrel`, `\triangleq`), and `\boxed{...}`. It also auto-normalizes `\bm` → `\boldsymbol`, `\operatorname` → `\mathrm`, `\textstyle`/`\displaystyle`, `\iff`/`\implies`/`\impliedby`, `\coloneqq`, `\le`/`\ge`/`\ne`, `\tfrac`/`\dfrac`, escaped `\&`/`\%`/`\_` inside `\text{...}`, and `\Big`/`\big`, with a pure-Qt Unicode fallback if Matplotlib is absent. Use `draw_text_box(..., parse_math=True)` / `draw_callout_banner(..., parse_math=True)` for mixed prose + inline `$...$` equations and matrices, `check_latex_expression(tex)` to verify zero silent fallbacks, and set `max_height=` on `draw_latex` / `draw_write_latex` / `draw_latex_matrix` inside fixed-height panels.

## 3. Automatic Annolid Defaults, Language Locking & Pronunciation Accuracy (Zero Hardcoded Paths)

1. **Voice / PDF Speech settings & Document-Level Language Locking**: Inherited automatically from `~/.annolid/tts_settings.json` and `~/.annolid/voice_profiles.json` (Kokoro, Pocket TTS + custom prompts, NeuTTS). Pass `profile=` / `engine=` / `voice=` / `prompt_path=` / `speed=` / `lang=` (`--lang`) only when explicitly requested. For multilingual engines such as NeuTTS, the document language is detected across all captions and locked for the entire video so a single beat mentioning a European surname or math notation never flips accent mid-video; non-English scripts are protected from English word injection while still applying punctuation cleanup and `extra_pronunciations`.
2. **Clean Captions vs. Spoken Pronunciation (`tts_pronunciation`)**: Always write natural, readable text in `caption` (never put phonetic hacks like spaced-out letters into captions!). When `BeatSpec.tts` is omitted, `normalize_tts_text` automatically normalizes common scientific/software acronyms, keyboard shortcuts, ratios/dimensions, math & Greek symbols, file extensions, units, decimals, and commonly mispronounced scientific surnames for TTS while keeping clean notation in `captions.srt`. Pass **topic- or video-specific product names, acronyms, and proper nouns** locally via `extra_pronunciations={...}` (in `storyboard.json`, `run_explainer_cli_script`, or `render_explainer_video`) or per-beat `BeatSpec.tts=...` — never edit shared narration modules for an individual video. Always run `--check-tts` (`annolid-run explainer-video validate --spec ... --check-tts` or `build_video.py --check-tts`) before synthesis to inspect every caption vs. spoken string, verify the detected language, and catch raw LaTeX, URLs, `snake_case`, CLI flags, or unexpanded acronyms in 0.1s!
3. **Deadlock-Free Two-Pass FFmpeg + Broadcast Audio + Publishing Drafts**: Pass 1 raw RGB24 + master WAV (with cached outgoing transition frames); Pass 2 lossless `-c:v copy` + EBU R128 `loudnorm=I=-16:TP=-1.5:LRA=11` + soft `mov_text` captions + `+faststart` + `youtube_description.txt` + `x_post.txt` + `README.txt` + `verify_tutorial_video`.

## 4. Minimal Custom-Script Starter (Using New 3B1B Primitives)

```python
from pathlib import Path
from qtpy.QtCore import QRectF
from annolid.services.explainer_video_kit import (
    BeatSpec,
    EquationTerm,
    ExplainerSceneSpec,
    THREE_BLUE_ONE_BROWN_PALETTE as PAL,
    ValueTracker,
    beat_prog,
    draw_equation_anatomy,
    draw_parameter_slider,
    draw_scene_header,
    render_explainer_video,
    smooth,
)

OUT_DIR = Path(__file__).resolve().parent

SCENES = [
    ExplainerSceneSpec(
        id="01_anatomy",
        chapter_title="Dissecting the Sigmoid Function",
        short_tab="Anatomy",
        step_kind="equation_anatomy",
        concept_goal="Understand each symbol of sigmoid one beat at a time.",
        beats=[
            BeatSpec("b1", "Here is the sigmoid function — let's unpack it piece by piece."),
            BeatSpec("b2", "The exponential term e to the minus z drives large positive scores toward zero.", focus="exp"),
        ],
    ),
]

TERMS = [
    EquationTerm("lhs", r"\sigma(z)", "Probability", "Clean output bounded strictly between 0 and 1.", PAL.teal),
    EquationTerm("one", r"1 /", "Unit Numerator", "Caps the maximum output cleanly at 1.0.", PAL.cyan, operator_before="="),
    EquationTerm("exp", r"(1 + e^{-z})", "Smooth Denominator", "Shrinks toward 1 for huge +z and grows huge for negative z.", PAL.amber, example="At z = 0, 1 / (1 + 1) = 0.50."),
]

def render_01(p, t, beats):
    draw_scene_header(p, "STEP 1 · EQUATION ANATOMY", "Dissecting Sigmoid", PAL.cyan, palette=PAL)
    p1 = smooth(beat_prog(t, beats, "b1"))
    p2 = smooth(beat_prog(t, beats, "b2"))
    active = "exp" if p2 > 0.05 else None
    draw_equation_anatomy(
        p, 960, 420, TERMS, active_term_id=active, reveal_progress=p1, highlight_progress=p2,
        callout_rect=QRectF(96, 650, 1728, 280), palette=PAL,
    )

result = render_explainer_video(
    SCENES,
    {"01_anatomy": render_01},
    OUT_DIR,
    title="Sigmoid Explained Step by Step",
    output_filename="sigmoid_explained.mp4",
    brand_label="SIGMOID",
    palette=PAL,
    qa_only=True,          # 1s visual QA first!
    qa_per_beat=True,      # inspect qa_stills/contact_sheet_*.jpg!
    reuse_voiceover=True,  # per-beat hash cache skips unchanged beats!
    silent=True,
)
print(result.to_dict())
```

## 5. Full-Bleed Cinema Showcases & Sizzle Reels (`annolid.services.cinema_video_kit`)

Pair `explainer_video_kit` with `annolid.services.cinema_video_kit` for 3D digital-twin demos, before/after look-dev wipes, and music-driven sizzle reels:
- `VideoClipReader` & `CinemaAssetStore`, `draw_cover_image`, `draw_contain_image`, `draw_vignette`, `draw_glass_box`, `draw_cinema_badge`, `draw_cinema_lower_third`, `draw_callout_chip`, `draw_chapter_bar`, `draw_wipe_comparison`, `draw_audio_spectrum`.
- `synthesize_studio_soundtrack(..., energy="documentary" | "sizzle")`, `mix_voiceover_with_ducked_music(...)`, `encode_cinema_video_two_pass(...)`, `write_cinema_publish_bundle(...)`.
- `annolid.simulation.mouse_cinema_capture` for deterministic 30 FPS WebGL + MuJoCo clips.

## 6. Post-Render Quality Gates, Video Receipts & Multi-Format Repurposing (`annolid-run video-studio`)

Every render automatically writes a verifiable `video_receipt.json` (SHA-256 input/output digests, operation trail, quality report, and `human_review.status: "pending"` checkpoint). Use `annolid-run video-studio` (or Bot tool `annolid_video_studio`) for guardrailed post-production:
- **Deep Quality Gates (`qc`)**: `annolid-run video-studio qc --video <mp4> --quality-profile dark_lecture` (EBU R128 integrated LUFS/LRA/True Peak, `blackdetect`, `freezedetect`, `silencedetect`, A/V sync drift, 0–100 scorecard). Pass `--deep-verify` / `--no-overwrite` during render for fail-closed checks.
- **Shorts / Reels / TikTok / Square Repurposing (`repurpose`, `repurpose-chapters`)**: Slice rendered chapters from `voiceover/timeline.json` into 9:16 or 1:1 clips (`letterbox_blur` for math/slides, `center_crop`, or `motion_track` damped subject tracking) with safe-area burned-in captions (`pill` | `minimal` | `karaoke`, zero-`libass` Qt fallback) and a `*_safe_area_preview.jpg` UI overlay still.
- **Dead-Air Cleanup, Safe Merge & Receipt Audit**: `trim-silence` (`--dry-run` first), `merge` (preflight resolution/FPS/audio normalization + optional crossfade), `receipt-verify`, and `receipt-approve --reviewer <name>`.
