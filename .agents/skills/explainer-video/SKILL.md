---
name: explainer-video
description: Create 1080p beat-synchronized 3Blue1Brown / Andrew Ng animated concept explainer videos with 1-concept-per-step pedagogy, historical timelines, color-coded equation anatomy, step-by-step derivations, Manim-inspired motion & live ValueTracker math dynamics, interactive GUI Studio preview, incremental per-beat TTS caching, per-beat QA contact sheets, and deadlock-free two-pass FFmpeg + loudnorm encoding. Use whenever asked to create an educational or step-by-step concept explainer video in this repository.
---

# 3Blue1Brown / Andrew Ng Animated Explainer Video Studio

Use Annolid's upgraded explainer stack (`annolid.domain.explainer_video`, `annolid.services.explainer_motion`, `annolid.services.explainer_storyboard`, `annolid.services.explainer_video_kit`, CLI `annolid-run explainer-video`, Bot tool `annolid_explainer_video`, and desktop **Explainer Video Studio**) for step-by-step animated lectures on math, ML, algorithms, physics, systems, or biology.

For screenshot/clip-based GUI walkthroughs, use `annolid-run tutorial-video` (`annolid/core/agent/skills/tutorial-video/SKILL.md`).

---

## 1. The 3Blue1Brown + Andrew Ng + Documentary Storytelling Playbook (Follow Every Time)

Never generate static walls of 6 dense bullet cards fading in at once, and **never isolate human history inside a single disconnected timeline slide**. Every explainer video must obey seven core craft rules:

1. **One Concept Per Step**: Give each scene ONE clear `concept_goal` and generous dark obsidian breathing space (`THREE_BLUE_ONE_BROWN_PALETTE` / `3b1b_classic` by default). Keep every spoken beat concise (20–45 words) and rhythmic for the ear.
2. **Cold-Open Human Mystery (Zero Dry Lecture Openers)**: Never begin with *"Hello everyone, in this video we will learn..."*. Open inside a concrete human puzzle, paradox, or historical moment (e.g., 1729 candlelight vs. the full moon, 1868 invisible gas atoms, 1974 frustrating heartbeat noise on an oscilloscope) that pulls viewers forward.
3. **Weave Author Life Stories & Discovery Pictures Across the Entire Video**:
   - Embed the human story directly into the math scenes that each discovery unlocked — pairing real **author biography details** (struggles, homemade instruments, rivalries, humble origins, eureka moments) with **museum-editorial archival illustrations or public-domain portraits**!
   - Use the `discovery_story` template (or `draw_archival_plate` with slow Ken Burns motion + `draw_portrait_medallion` + `draw_quote_ribbon`) for key breakthroughs, and attach compact `story_aside` / `draw_story_cameo` medallions inside derivation, anatomy, and live-simulation scenes so the human thread runs from Act I to the Finale!
   - **Scientific & Historical Accuracy**: Fact-check all years, locations, biographies, and credit attributions. Never fabricate direct quotes — label real paraphrases clearly (`paraphrased` or `principle`) and credit public-domain / AI-illustrated archival plates honestly.
   - **Generating Cohesive Discovery Plates**: When local portraits/plates are not supplied, use the `image-generator` (Nano Banana) subagent to generate 3–4 unified 4:3 dark-obsidian + antique-gold + cyan museum-editorial documentary illustrations (with **zero text inside images**) stored in `<out_dir>/assets/`, then frame faces in circular medallions via `x_bias` / `y_bias` / `portrait_zoom`.
4. **Break Hard Equations into Color-Coded Components**: Never dump an intimidating equation in flat white. Use `EquationTerm` + `draw_equation_anatomy` (or template `equation_anatomy`) to color-code each semantic term and spotlight **one term per beat** — dimming inactive terms, tracing a glowing Manim `SurroundingRectangle` + cubic-Bézier `Brace` underneath, and showing the Andrew Ng intuition + concrete worked numerical check!
5. **Animate Algebraic Derivations Step by Step**: Use `DerivationStep` + `draw_equation_derivation` (or template `equation_derivation`) so previous steps softly dim above while the new transformation reveals with `draw_write_latex` and a transformation reason pill — ideally paired side-by-side with the discoverer's archival plate or cameo!
6. **Move Continuous Math Dynamics (`ValueTracker` + `NumberPlane` + `Camera2D`)**: Instead of showing 3 static frozen snapshots side-by-side, drive live parameters smoothly across beats with `ValueTracker`:
   - Morphing probability distributions (`draw_morphing_bars` + `draw_parameter_slider`)
   - Live `NumberPlane` curves with shaded area, Riemann bars, or a sliding tangent line & slope readout (`draw_function_graph(..., tangent_x=...)`)
   - Real-time 2x2 Essence-of-Linear-Algebra warped coordinate grids with basis vectors & determinant area (`plane.draw_transformed_grid(...)`)
   - Physics & optics benches (`draw_vector_field_2d`, `draw_em_wave_3d`, `draw_light_beam_cuvette`, `draw_spectrum_bar`, `draw_scatter_with_fit`)
   - Smooth pan/zoom focus (`Camera2D` + `CameraState` + `camera_focus_rect`)
7. **Pre-Flight TTS Audit + Beat-by-Beat Visual QA + Incremental TTS Caching**: Always run `--check-tts` (checks pronunciation & story pacing in 0.1s) and `qa_only=True, qa_per_beat=True, silent=True` first, inspecting EVERY `qa_stills/contact_sheet_*.jpg` + `thumbnail.jpg` with `read_file` BEFORE synthesizing or encoding! When iterating after voiceover synthesis, pass `reuse_voiceover=True` so per-beat SHA-256 content hashes (`beat_hash`) reuse unchanged WAVs and only re-synthesize edited beats.

---

## 2. Three Ways to Produce an Explainer Video

### Option A — Fast Declarative Storyboard + CLI / Bot Tool (Recommended Default)

Supports 11 built-in 3Blue1Brown + Andrew Ng + Documentary templates (`title_hook`, `history_timeline`, `discovery_story`, `intuition_visual`, `equation_anatomy`, `equation_derivation`, `function_dynamics`, `linear_transform`, `pipeline_flow`, `comparison_split`, `summary_takeaways`), woven `characters` + per-scene `story_aside` cameos, 4 palettes (`3b1b_classic`, `dark_lecture`, `annolid_teal_board`, `chalkboard_warm`), and 4 showcase presets (`softmax_3b1b`, `linear_transform`, `gradient_descent`, `concept_starter`):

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

# 3. Run schema + safe-math + 1-concept-per-step pedagogical audit
annolid-run explainer-video validate --spec output/videos/my_concept/storyboard.json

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
- **Pedagogical & Documentary Storytelling Components**: `EquationTerm` + `draw_equation_anatomy`, `DerivationStep` + `draw_equation_derivation`, `HistoryMilestone` (`formula_tex`, `key_insight`, `portrait_path`, `years`, `location`, `life_note`, `portrait_focus`) + `draw_history_timeline`, `draw_portrait_medallion` (face-framed circular medallion with image or engraved monogram crest), `draw_archival_plate` (museum-framed picture with slow Ken Burns pan/zoom, year/location stamp, caption & credit), `draw_story_cameo` (woven human backstory strip for any math/plot scene), `draw_scene_header_with_cameo` (auto-fitting header + beat stepper + top-right cameo), `draw_quote_ribbon` (serif italic historical quote card), `draw_beat_stepper`, `draw_callout_banner`, `draw_text_box`, `draw_write_latex`
- **Manim Math, Physics, Optics & Tomography Dynamics**: `NumberPlane` (`.c2p`, `.p2c`, `.draw`, `.draw_transformed_grid`), `draw_function_graph` (`fill_under`, `riemann_n`, `tangent_x`), `draw_scatter_with_fit` (measured lab dots + ideal law + nonlinear roll-off), `make_shepp_logan_phantom` / `make_point_phantom` / `compute_radon_sinogram` / `filter_sinogram_1d` / `get_fbp_filter_curve` / `compute_backprojection` / `compute_iterative_ct_reconstruction` (exact pure-NumPy Radon transform, naive 1/r backprojection, 4 clinical FBP kernels `ram-lak`/`shepp-logan`/`cosine`/`hann`, and normalized SIRT/MBIR-TV iterative CT solver), `draw_ct_gantry_and_sinogram` (live rotating CT gantry + real-time sinogram painter), `draw_polar_jacobian_diagram` (visual polar pie-wedge proof of `dωₓ dωᵧ = |ω| dω dθ`), `draw_kaczmarz_projection_diagram` (live orthogonal ART/Kaczmarz hyperplane zig-zag proof), `draw_hounsfield_scale_bar` (calibrated clinical HU tissue scale `-1000` to `+1000`), `draw_heatmap_panel` & `array_to_colormap_qimage` (2D medical/FFT scientific field cards), `draw_1d_signal_card` & `draw_dual_signal_compare_card` (1D projections, negative side-lobe shading & multi-filter comparison), `wavelength_to_hex` (380–780 nm visible spectrum + UV/NIR), `draw_spectrum_bar`, `draw_light_beam_cuvette`, `draw_vector_field_2d`, `draw_curl_loop`, `draw_gaussian_surface`, `draw_em_wave_3d`, `draw_number_line`, `draw_vector_2d`, `draw_curly_brace`, `draw_surrounding_rect`, `draw_focus_dimmer`, `draw_parameter_slider`, `draw_morphing_bars`, `draw_flow_node`, `draw_signal_flow`
- **Drop-In Script Runner & Pre-Flight Audits**: `run_explainer_cli_script(...)` (replaces 60 lines of `argparse` boilerplate with `--audit-only`, `--check-tts`, `--qa-only`, `--qa-per-beat`, `--synthesize-only`, `--reuse-voiceover`, `--no-cache`, `--silent`) and `audit_scene_beats(...)`
- **Classic Primitives**: `draw_board_background`, `draw_top_ribbon`, `draw_scene_header`, `draw_card`, `draw_pill`, `draw_fraction`, `draw_latex`, `draw_latex_matrix`, `draw_hand_underline`, `draw_hand_oval`, `draw_arrow`, `draw_bbox`, `compute_iou`, `draw_pr_axes`

> **LaTeX Tip**: `render_latex_qimage` uses STIX mathtext via lazy Matplotlib, auto-normalizes `\le` → `\leq`, `\ge` → `\geq`, `\tfrac`/`\dfrac` → `\frac`, `\xrightarrow`/`\xleftarrow`/`\xleftrightarrow` → standard arrows, `\text{...}` → `\mathrm{...}` (preserving word spaces), and strips unsupported `\Big`/`\big`, with a pure-Qt Unicode math fallback if Matplotlib is absent.

## 3. Automatic Annolid Defaults (Zero Hardcoded Paths)

1. **Voice / PDF Speech settings**: Inherited automatically from `~/.annolid/tts_settings.json` and `~/.annolid/voice_profiles.json` (Kokoro, Pocket TTS + custom prompts, Chatterbox). Pass `profile=` / `engine=` / `voice=` / `prompt_path=` / `speed=` only when explicitly requested.
2. **Expanded Acronym & Unit Pronunciation**: `BeatSpec.tts=None` automatically normalizes ML/systems (`mAP`, `IoU`, `PDE`, `ODE`, `PCA`, `SVD`, `FFT`, `KL`, `MLP`, `GQA`, `KV`, `RoPE`, `ReLU`, `GELU`, `LoRA`, `RLHF`, `DPO`, `PPO`, `SFT`, `MCMC`, `AES`, `RSA`, `SHA`, `HMAC`, `ECDSA`, `PKI`, `CBC`, `GCM`, `FP16/FP32/BF16/INT8`, `NaN`, `SRAM`, `HBM`, `LogSumExp`, `argmax`, `PyTorch`), physics/EM/CT (`CT`, `FBP`, `X-ray/X-rays`, `EMI`, `RAF`, `EM`, `RF`, `AC`, `DC`, `Wi-Fi`, `MRI`, `Hz/kHz/MHz/GHz`, `m/s`, `1D/2D/3D`, `°` → `degree`/`degrees`), and chemistry/optics (`UV-Vis`, `NIR`, `UV`, `IR`, `LED/LEDs`, `SpO2`, `HbO2`, `CO2`, `DNA`, `RNA`, `pH`, `OD600`, `mol/L`, `nm/cm/mm` with singular/plural agreement, `mM`, `μM`, `%` → `percent`, `log10`, decimals), while keeping crisp notation in `captions.srt`. Always run `--check-tts` before synthesis to audit every spoken string in 0.1s!
3. **Deadlock-Free Two-Pass FFmpeg + Broadcast Audio + Publishing Drafts**: Pass 1 raw RGB24 + master WAV (with cached outgoing transition frames); Pass 2 lossless `-c:v copy` + EBU R128 `loudnorm=I=-16:TP=-1.5:LRA=11` + soft English `mov_text` captions + `+faststart` + `youtube_description.txt` + `x_post.txt` + `README.txt` + `verify_tutorial_video`.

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
    brand_label="SIGMOID · 3B1B",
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
