---
name: vlm-research-bench
description: Run reproducible, cached multimodal VLM & Annolid Agent perception/behavior benchmarks (Antigravity Gemini 4 Neon low/medium/high/xhigh, Claude Opus, pose-free zoomed dyads, real Frame-0 Cutie VOS, Mondrian conformal thinking-token UQ, matched-classifier 100-seed MC distillation, and leak-free downstream FastPose training). Use whenever benchmarking VLMs, designing pose-vs-parts-vs-agent ablations, or reproducing animal-behavior papers in Annolid.
---

# VLM & Agent Research Benchmark Kit (`annolid.services.vlm_benchmark_kit`)

Use `annolid.services.vlm_benchmark_kit` and `annolid.services.perception_router` whenever reproducing, improving, or benchmarking multimodal VLM/agent workflows in Annolid (zero-shot pose drafting, direct frame-grid behavior labeling, coat-identical VOS tracking, Mondrian conformal abstention, or teacher--student distillation). For manuscript writing, 6-expert peer review, visual figure auditing, and arXiv packaging, pair this skill with `research-paper-studio`.

## Empirically Verified Guardrails (Do Not Repeat These Pitfalls)

1. **Headless Antigravity CLI (`agy`) discipline**:
   - Always use `run_agy_vision_json(...)` (from `annolid.services.vlm_benchmark_kit`) or `call_vlm_for_keypoint_draft(...)` (`provider="antigravity_cli"`).
   - Never pass `--sandbox` for non-interactive `agy -p` vision calls that read local images, and instruct `agy` explicitly to call `read_file` on the attached image(s) without invoking shell commands or reading unrelated files.
   - Always honor effort-aware timeout floors (`recommended_agy_timeout_s(model)`): `medium >= 240 s`, `high >= 480 s`, `xhigh/max >= 900 s`. Spatial localization with `gemini-4-neon-xhigh` routinely consumes `30k–150k` thinking tokens (`4–12 min`).
   - Run `6–8` concurrent `agy` workers via `ResumableVLMTaskCache.run_cached_batch(...)` and cache every item atomically under `output/<bench_slug>/cache/<model>/<condition>/<item_id>.json`. Never overwrite valid cache entries; re-run only invalid/missing items.
2. **Coordinate grounding & pose-free visual prompting**:
   - **Never add exterior border margins or outside coordinate rulers** around crops when querying Gemini native `0–1000` grounding — exterior padding misaligns grounding (`+87%` error) and inflates thinking tokens (`+71%`). Always use `prepare_fullbleed_crop(..., upscale_factor=2, enhance_clahe=True)`.
   - **Avoid overlay visual self-refinement on a model's own draft**: redrawing draft dots onto the crop induces visual confirmation bias (`-1.2 pp` PCK, AUROC `0.781 -> 0.671`). Fuse independent multi-scale views with mask/polarity/chirality guards (`fuse_multiscale_instance_drafts`).
   - **Pose-free zoomed dyads beat Sampling DPI**: when small interacting animals occupy a wide cage, crop a pose-free background-subtracted union bounding box around moving foreground blobs before composing a `3x3` contact sheet (`+19.0 pp` zero-shot `attack` F1 on CalMS21 at `-18%` thinking tokens).
3. **Telemetry Grounding Criterion (Recall-Gated AND Class-Separable)**:
   - Never inject hardcoded sentinel distances (e.g., `300.0 px`) or fake `0.0 px/frame` speeds when `detection_recall < 0.95`. Pass `None` so `build_telemetry_grounded_behavior_prompt` triggers its recall gate.
   - **Separability gate**: inject quantitative scalars into VLM prompts *only* when empirically class-separable across the assay's camera geometry. Overlapping 2D overhead projections (e.g., overhead rearing `L_w / L_med` median `0.992x`) bias VLMs toward the majority background class even under strictly neutral prompts with zero heuristic rules (`-3.6 pp`; `-5.2 pp` with heuristic `<0.82x` rule). Always run a **3-way ablation** (`zero-shot` vs. `neutral raw scalars` vs. `rule-guided`) when testing telemetry prompts.
4. **Assay-Stratified Mondrian Conformal UQ (`thinking_tokens`)**:
   - Always capture `usage.thinking_tokens` (Gemini, OpenAI `reasoning_tokens`, Anthropic `thinking`, Ollama `message.thinking`) alongside verbalized `self_conf`. For providers returning `0` thinking tokens (e.g., `claude-opus-5-5-high`), automatically fall back to Vovk-smoothed `self_conf`.
   - **Never pool heterogeneous assays without stratification**: cross-assay reasoning-token scale shifts inflate raw pooled AUROC (`0.809` raw vs. `0.746` z-scored) and cause naive unstratified conformal thresholds to silently under-cover harder assays (`-4.1` to `-8.1 pp`).
   - Always use `compute_stratified_zscore_auroc(...)`, `inductive_composite_ranks(...)` (strictly calibration-only ECDF ranks — zero test-set leakage), exact rational quantiles (`split_conformal_quantile`), Vovk analytical tie-smoothing (`smooth_ties=True`) to decompose discrete tie penalties from intrinsic ranking gain, and `evaluate_mondrian_conformal_abstention(...)`.
5. **Real Frame-0 VOS Evaluation Hygiene (Coat-Identical Multi-Animal)**:
   - Never benchmark VOS tracking with per-frame GT centroid resets or synthetic proxies; run actual `CutieEngine` seeded **once on Frame 0** of each contiguous clip (`dt <= 20` frames — split on unrendered video jumps).
   - Gate predicted masks strictly (`area >= 20 px` and keypoint-in-mask or `<80 px` centroid distance) so empty masks never score free points via diagonal Hungarian tie-breaking.
   - Compare against an unsupervised foreground-blob tracker, luminance/histogram Re-ID, and an explicit Oracle GT-Centroid upper bound, and measure real coat contrast (`Cohen's d`).
6. **Leakage-Free Stats, Matched Classifiers & Honest Economics**:
   - Enforce `>= ±15`-frame guard bands around test frames, evaluate `0`-click downstream models with deterministic `last.pt` checkpoints (never human-val early stopping), and enforce strict `LOMO` / `LOCO` / `LOVO` isolation.
   - **Match CV clustering units**: pair window-level `exact_mcnemar_test` with session/camera/video-level `compute_cluster_bootstrap_ci`, `paired_cluster_bootstrap_delta`, `paired_cluster_sign_flip_p`, and `holm_bonferroni_adjust`.
   - **Matched-classifier & 100-seed MC distillation**: compare distilled vs. human-supervised students across matched classifier families (`LogReg`, `HGB`, `RF`), distinguish `0` behavior clicks (given pose) from `0` pose clicks, evaluate active review against `100`-seed random draws via `monte_carlo_active_review_pvalue`, and report natural-prevalence Bayes precision/F1 alongside balanced metrics.
   - **Honest throughput & API economics**: separate CPU component FPS (`FastPose` vs. `ResNet-18` vs. `Cutie` CPU/MPS/CUDA), report **total thinking tokens, USD, and wall-time** (never `% calls saved` alone — Call-vs.-Token Mirage!), and report both agent-CLI harness costs and stateless direct-API equivalents (`~1.9k` input tokens + measured output/thinking tokens).
   - Use `round_half_up(val, decimals=1)` consistently across JSON summaries, tables, prose, and figures.

## Fast Reusable Workflow

1. **Route representation via `annolid.services.perception_router`**:
   - Call `recommend_perception_representation(PerceptionTaskSpec(..., coat_identical=...))` to select `Q1` (pose-free VLM, `<=15 min / 900w`), `Q2` (VLM-bootstrapped sparse keypoints), `Q3` (body-part regions + Cutie VOS for occlusion/coat-identical cohorts), or `Q4` (Dual-System + offline distillation for `>=30 min / 1,800w`).
2. **Pilot 1–2 items first**:
   - Verify image reading, JSON schema parsing, thinking-token latency, and quota before launching full sweeps.
3. **Run cached ablations with `ResumableVLMTaskCache`**:
   - Keep paired items identical across conditions (`zeroshot`, `neutral_telemetry`, `telemetry`, `zoomed_dyad`, fast-tier `neon-low`, cross-family `claude-opus-5-5-high`).
4. **Audit statistics & Mondrian conformal calibration**:
   - Run `exact_mcnemar_test`, `compute_cluster_bootstrap_ci`, `paired_cluster_sign_flip_p`, `compute_stratified_zscore_auroc`, `monte_carlo_active_review_pvalue`, and `evaluate_mondrian_conformal_abstention(..., smooth_ties=...)`.
5. **Hand off to `research-paper-studio`**:
   - Generate 100% JSON-driven figures, compile dual-edition LaTeX/arXiv packages, run 6-expert parallel peer review, and clean-room verify the arXiv tarball via `scripts/paper_kit.py`.

## Minimal Starter Template

```python
from annolid.services.vlm_benchmark_kit import (
    ResumableVLMTaskCache,
    compute_stratified_zscore_auroc,
    evaluate_mondrian_conformal_abstention,
    exact_mcnemar_test,
    monte_carlo_active_review_pvalue,
    round_half_up,
    run_agy_vision_json,
)

cache = ResumableVLMTaskCache("output/my_vlm_bench/cache")

def _worker(item: dict) -> dict:
    res = run_agy_vision_json(
        prompt=item["prompt"],
        image_paths=[item["image_path"]],
        model="gemini-4-neon-medium",
    )
    return {"item_id": item["id"], **res.to_dict()}

records = cache.run_cached_batch(
    items=dataset_items,
    item_id_fn=lambda x: x["id"],
    worker_fn=_worker,
    model="gemini-4-neon-medium",
    condition="zeroshot",
    max_workers=8,
)
```
