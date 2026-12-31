---
name: tutorial-video
description: Create narrated 1080p step-by-step tutorial videos from declarative JSON/YAML storyboards or Markdown docs using Annolid's shared Tutorial Video Studio and active Voice Service.
metadata: '{"annolid":{"always":false,"tags":["tutorial","video","walkthrough","narration","voiceover","storyboard","screencast","youtube","captions","demo","pocket","tts"]}}'
requires:
  any_bins:
    - ffmpeg
---

# Tutorial Video Production

Use `annolid_tutorial_video` (or `annolid-run tutorial-video`) to turn Annolid workflows, GUI screenshots, animated 3D clips, or Markdown tutorials into polished 1920x1080 30 FPS narrated tutorial videos complete with thumbnails, SRT captions, per-scene QA stills, `ffprobe`/loudness audits, and YouTube/X publishing drafts.

## Tool: `annolid_tutorial_video`

| Action | Purpose |
| --- | --- |
| `list_layouts` | Inspect all 7 built-in studio layouts (`hero_intro`, `spotlight_walkthrough`, `dual_media_stack`, `triptych_showcase`, `pipeline_with_media`, `code_and_cli_outro`, `full_media`) and color themes. |
| `scaffold` | Generate a starter storyboard JSON/YAML, or auto-parse an existing Markdown guide (`from_doc`) into scenes, referenced images, bullets, and code blocks. |
| `validate` | Validate storyboard schema, normalized `[0, 1]` spotlight coordinates, referenced asset paths, and optional pre-flight TTS pronunciation & document-language audit (`check_tts=true`). |
| `render` | Synthesize narration (inheriting the user's active Annolid PDF Speech voice unless overridden), compose 1080p H.264 + AAC stereo MP4, save `thumbnail.jpg` and `qa_stills/qa_*.jpg`, verify streams/loudness, and write `youtube_description.txt`, `x_post.txt`, and `README.txt`. |
| `verify` | Run `ffprobe` stream inspection and `ffmpeg volumedetect` loudness check on an existing MP4. |
| `publish` | Regenerate `youtube_description.txt` (with exact `MM:SS` chapters), `x_post.txt`, and `README.txt` from a storyboard and `voiceover_manifest.json`. |

## Standard Production Workflow (Bot & Coding Agents)

1. **Discover layouts** if needed via `annolid_tutorial_video(action="list_layouts")`.
2. **Scaffold a storyboard** inside the workspace (e.g., `output/videos/<slug>/storyboard.json`):
   - From an existing written guide: `annolid_tutorial_video(action="scaffold", from_doc="docs/tutorials/<guide>.md", out_path="output/videos/<slug>/storyboard.json")`.
   - From scratch: `annolid_tutorial_video(action="scaffold", title="...", out_path="output/videos/<slug>/storyboard.json")`.
3. **Curate real visuals, calm frame density & crisp narration**:
   - Attach real GUI screenshots (PNG/JPG), animated frame folders (`.jpg`/`.png` sequences), or MP4 clips in each scene's `media[]` array.
   - Add timed `spotlights[]` (`nx, ny, nw, nh`, `start_frac..end_frac`, `tag_pos`) to draw viewer attention to specific buttons, tabs, or inputs.
   - **Never overcrowd a single slide**: limit each slide to 1 focused workflow action (at most 2–3 spotlight boxes or 3–4 short bullets). Split multi-step dialogs or dense parameter panels across consecutive slides so every UI label stays large and uncluttered.
   - Keep each scene's `narration` concise (25–55 words; ~12–28s per scene), factual, and written in clean human-readable prose — **never put phonetic spelling hacks into `narration`** (which populates `captions.srt`). Annolid's shared `tts_pronunciation` normalizer automatically expands acronyms, file extensions, units, keyboard shortcuts, math/UI symbols, and commonly mispronounced names for TTS while keeping clean text in `captions.srt`, and locks a single document language across scenes so multilingual engines like NeuTTS never switch accents mid-video. Put video-specific product/proper-noun pronunciations in `voice.extra_pronunciations` (or top-level `extra_pronunciations`) or a per-scene `tts` override, and set `voice.lang` explicitly when narrating in a specific non-English language.
4. **Validate schema, assets & TTS pronunciation before rendering**:
   - Call `annolid_tutorial_video(action="validate", spec_path=..., check_tts=true)` (or `annolid-run tutorial-video validate --spec ... --check-tts`) to verify zero schema/asset errors, inspect caption vs. spoken text, confirm detected language consistency, and catch raw URLs, CLI flags, `snake_case`, or unexpanded acronyms before synthesis.
5. **Render** (use `silent=true` for a fast layout dry-run, or omit `silent` to voice with the user's active Annolid Voice / Pocket TTS setup):
   - `annolid_tutorial_video(action="render", spec_path=..., out_dir="output/videos/<slug>")`.
   - Pass `profile`, `engine`, `voice`, `prompt_path`, or `speed` only when the user asks to override their active Annolid PDF Speech voice.
6. **Visual QA & Fast Polish Loop**:
   - Inspect every saved still under `<out_dir>/qa_stills/qa_*.jpg` and `<out_dir>/thumbnail.jpg` using `read_file`.
   - Check that no spotlight border cuts through UI labels, no pill clips text, and all contrast is readable.
   - If any spotlight or text needs adjustment, edit `storyboard.json` and re-render with `reuse_voiceover=true` (`--reuse-voiceover`) so TTS is skipped and the visual pass completes in seconds.
7. **Report verified outputs & optional post-production**:
   - Confirm `verification.ok == true`, report exact resolution/FPS/duration/size, loudness (`mean_volume_db`, `max_volume_db`, or EBU R128 `integrated_lufs` with `deep_verify=true`), and link the final MP4, thumbnail, captions, QA stills, `video_receipt.json` (with `human_review.status: "pending"`), `youtube_description.txt`, and `x_post.txt`.
   - Use `annolid_video_studio` (or `annolid-run video-studio`) for deep FFmpeg quality gates (`qc`), repurposing tutorial chapters into vertical 9:16 Shorts/Reels/TikTok or 1:1 Square clips with burned safe-area captions (`repurpose`, `repurpose_chapters`, `burn_captions`), silence trimming (`trim_silence`), clip merging (`merge`), and receipt verification/approval (`verify_receipt`, `approve_receipt`).

## Repo Hygiene (No Video-Specific Writes or Commits)

- Keep every video's storyboard, scripts, custom helpers, captures, assets, and rendered outputs strictly inside gitignored `output/videos/<slug>/`.
- Never write video-specific content, custom helpers, or one-off assets into skills (`SKILL.md`), `docs/`, or shared `annolid/` modules, and never commit video-specific artifacts or skill edits.

## Headless CLI Equivalent

```bash
annolid-run tutorial-video scaffold --from-doc docs/tutorials/create_3d_animal_digital_twins.md --out output/videos/my_demo/storyboard.json
annolid-run tutorial-video validate --spec output/videos/my_demo/storyboard.json --check-tts
annolid-run tutorial-video render --spec output/videos/my_demo/storyboard.json --out-dir output/videos/my_demo
annolid-run tutorial-video render --spec output/videos/my_demo/storyboard.json --out-dir output/videos/my_demo --reuse-voiceover
```

## Custom Animated Whiteboard / Concept Explainer Videos

For beat-synchronized concept explainers (1-concept-per-step math, historical timelines, color-coded equation anatomy, live `ValueTracker` graphs & linear transformations in Andrew Ng / 3Blue1Brown style), use `annolid_explainer_video` / `annolid-run explainer-video` (see `annolid/core/agent/skills/explainer-video/SKILL.md` and `.agents/skills/explainer-video/SKILL.md`) or build bespoke scenes directly on `annolid.services.explainer_video_kit` and `annolid.services.explainer_motion`. Both automatically inherit Annolid's active PDF Speech / Voice Studio settings (`~/.annolid/tts_settings.json` and named profiles), support incremental per-beat hash caching and per-beat QA contact sheets, run deadlock-free two-pass FFmpeg + EBU R128 loudness normalization + soft `mov_text` captions + `verify_tutorial_video`, and write `youtube_description.txt`, `x_post.txt`, and `README.txt`.
