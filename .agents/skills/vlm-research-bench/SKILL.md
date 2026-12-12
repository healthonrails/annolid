---
name: vlm-research-bench
description: Run reproducible, cached multimodal VLM & Annolid Agent perception/behavior benchmarks (Antigravity Gemini 4 Neon low/medium/high/xhigh, Claude Opus, multi-scale fusion, thinking-token uncertainty auditing, leak-free downstream FastPose training, and publication-grade figures/LaTeX). Use whenever benchmarking VLMs, designing pose-vs-parts-vs-agent ablations, or reproducing animal-behavior papers in Annolid.
---

# VLM & Agent Research Benchmark Kit (`annolid.services.vlm_benchmark_kit`)

Use `annolid.services.vlm_benchmark_kit` and `annolid.services.perception_router` whenever reproducing, improving, or benchmarking multimodal VLM/agent workflows in Annolid (zero-shot pose drafting, direct frame-grid behavior labeling, body-part segmentation comparisons, or downstream FastPose/SuperMouse distillation).

## Empirically Verified Guardrails (Do Not Repeat These Pitfalls)

1. **Headless Antigravity CLI (`agy`) discipline**:
   - Always use `run_agy_vision_json(...)` (from `annolid.services.vlm_benchmark_kit`) or `call_vlm_for_keypoint_draft(...)` (`provider="antigravity_cli"`).
   - Never pass `--sandbox` for non-interactive `agy -p` vision calls that read local images, and always instruct `agy` explicitly to call `read_file` on the attached image(s) without invoking shell commands or reading other files.
   - Always honor effort-aware timeout floors (`recommended_agy_timeout_s(model)`): `medium >= 240 s`, `high >= 480 s`, `xhigh/max >= 900 s`. Spatial localization with `gemini-4-neon-xhigh` routinely consumes `30k–150k` thinking tokens (`4–12 min`).
   - Run `6–8` concurrent `agy` workers via `ResumableVLMTaskCache.run_cached_batch(...)` and cache every item atomically under `output/<bench_slug>/cache/<model>/<condition>/<item_id>.json` so partial runs resume with zero lost work.
2. **Coordinate grounding & visual prompting**:
   - **Never add exterior border margins or outside coordinate rulers** around crops when querying Gemini native `0–1000` grounding — exterior padding misaligns Gemini's visual grounding head and inflates thinking tokens. Always use `prepare_fullbleed_crop(..., upscale_factor=2, enhance_clahe=True)` (strictly edge-to-edge full-bleed).
   - **Avoid overlay visual self-refinement on a model's own draft**: drawing the VLM's own predicted dots onto the image induces visual confirmation bias (`-1.2 pp`). Prefer independent multi-scale views (`full_frame` + `full-bleed 2x CLAHE crop`) fused with polarity/chirality/mask guards (`fuse_multiscale_instance_drafts`).
3. **Zero-cost epistemic uncertainty (`thinking_tokens`)**:
   - Always record `usage.thinking_tokens` from Antigravity CLI, Gemini, OpenAI (`reasoning_tokens`), Anthropic (`thinking` blocks), or Ollama (`message.thinking`). Thinking-token count is a free side-channel (mouse-level Spearman $\rho = 0.64$–$0.87$ on Caltech MARS; $0.85$ AUROC on telemetry-contradiction detection) that combines with verbalized confidence + multi-scale disagreement via `combine_uncertainty_ranks(...)` (`annolid.services.vlm_benchmark_kit`) or `compute_composite_uncertainty_scores(...)` (`annolid.services.vlm_keypoint_draft_eval`). Always report both mouse-level and keypoint-level AUROC and never omit verbalized confidence comparisons.
4. **Leakage-free evaluation & statistics**:
   - Enforce a `>= ±15`-frame guard band around held-out test frames when sampling training/validation frames from video archives, and **never** select "0-click" VLM-trained checkpoints using a human-labeled validation set.
   - Report 95% **whole-frame / whole-session cluster-bootstrap confidence intervals** (`compute_cluster_bootstrap_ci`), exact small-cluster sign-flip randomization p-values (`paired_cluster_sign_flip_p`), and Holm–Bonferroni multiple-testing adjustments (`holm_bonferroni_adjust`).
   - Use **bout-grouped / session-grouped CV** on video time series and repeated fold-averaged CV + permutation nulls on small imbalanced samples (never single-seed pooled OOF AUROC).
5. **Recall-gated telemetry & Call-Savings vs. Token-Savings Mirage**:
   - Never inject hardcoded sentinel distances (e.g., `300.0 px`) or fake `0.0 px/frame` speeds into System-2 VLM prompts when System-1 has a detection dropout (`detection_recall < 0.95`). Pass `None` for unmeasured metrics and let `build_telemetry_grounded_behavior_prompt` trigger its recall gate.
   - When evaluating adaptive reasoning VLMs under Dual-System routing, always report **total thinking tokens, dollar cost, and wall-clock time** alongside `% VLM calls saved` (escalated hard bouts can burn 10× more tokens than skipped routine bouts; on multi-hour cohorts, distill System-2 labels into a local student).

## Fast Reusable Workflow

1. **Choose representation via `annolid.services.perception_router`**:
   - Call `recommend_perception_representation(PerceptionTaskSpec(...))` to decide between `Q1` (pose-free VLM), `Q2` (VLM-bootstrapped sparse keypoints), `Q3` (chirality-free body-part regions + Cutie VOS), or `Q4` (Dual-System hybrid cascade + student distillation).
2. **Pilot 1–2 items first**:
   - Verify image reading, JSON schema parsing, thinking-token latency, and `agy usage` quota before launching full sweeps.
3. **Run cached ablations with `ResumableVLMTaskCache`**:
   - Keep paired frames identical across all conditions (`paper_full_frame`, `clahe_crop`, `pose_free_vlm`, `telemetry_grounded_vlm`, `dual_system_router`).
4. **Audit metrics & uncertainty**:
   - Run `compute_cluster_bootstrap_ci`, `paired_cluster_bootstrap_delta`, and `audit_uncertainty_signals` (reporting AUROC and 20%-review gain over random review).
5. **Compile figures & manuscript**:
   - Save high-DPI PNG + vector PDF figures (`matplotlib.use("Agg")`) directly from verified JSONs (zero hardcoded numeric literals) and compile LaTeX via `pdflatex` (on `PATH` or TeX Live bin directory) into `paper/<slug>/<slug>.pdf`.

## Minimal Starter Template

```python
from pathlib import Path
from annolid.services.vlm_benchmark_kit import (
    ResumableVLMTaskCache,
    audit_uncertainty_signals,
    combine_uncertainty_ranks,
    run_agy_vision_json,
)

cache = ResumableVLMTaskCache("output/my_vlm_bench/cache")

def _worker(item: dict) -> dict:
    res = run_agy_vision_json(
        prompt=item["prompt"],
        image_paths=[item["image_path"]],
        model="gemini-4-neon-high",
    )
    return {"item_id": item["id"], **res.to_dict()}

records = cache.run_cached_batch(
    items=dataset_items,
    item_id_fn=lambda x: x["id"],
    worker_fn=_worker,
    model="gemini-4-neon-high",
    condition="direct_vlm_agent",
    max_workers=8,
)
```
