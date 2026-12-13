# Paper Innovation, Positioning & Title Architecture

Reusable workflow for elevating raw engineering experiments into a coherent, memorable, top-venue (*Nature Methods*, *Nature Machine Intelligence*, NeurIPS, CVPR, MICCAI) research contribution.

---

## 1. Extracting the Unifying Scientific Principle (Paper Innovation)

Top papers do not present a bag of tricks; they diagnose a **structural failure mode** and prove a **simple, transferable principle** that resolves it across architectures and domains.

### Four-Step Innovation Framing Loop
1. **Isolate the structural failure mode (not just "low score"):**
   - Run error decomposition on the baseline until you can name 1–2 mechanistic causes (e.g., *point-texture fragility* + *chirality entanglement*, *tail-to-snout inversion* on full-tail animals, *confirmation bias* in same-paradigm self-training, or *information-theoretic capacity limits* of sparse keypoints).
   - Quantify the exact failure rate in a real-world regime (e.g., `20.7%` left/right swaps under cranial headstage occlusion, `6.3%` white-coat collapse).
2. **Formulate a crisp, falsifiable design principle:**
   - Express the core insight in one sentence that a domain scientist will remember a year later (e.g., *"Anatomical body parts are region-supported, shape-defined, and strictly chirality-free"* or *"Decouple perception semantics from handedness/control"*).
   - Test whether the principle transfers across **at least two distinct model families** (e.g., single-frame detector + temporal VOS + atlas/U-Net) and **multiple independent real-world cohorts** (multi-lab / multi-rig / cross-species).
3. **Design causal controls & de-confounded ablations BEFORE writing prose:**
   - **Same-paradigm causal control:** Whenever claiming a new supervision signal or paradigm works (e.g., cross-paradigm `Parts2Points-Distill`), build an exact budget-matched control (`Points2Points-Distill` using the identical frame pool, gate, replay, and sample cap) to prove causality.
   - **Pure-synthetic vs. Real2Sim de-confounding:** Never bundle arena geometry, articulated physics, real-video photometry, and background pasting into one unseparated tier. Run iso-budget (`N` matched) pure-synthetic ablations that toggle ONE axis at a time (framing, ethogram physics, pelage/rendering, active scenario allocation, validation balance).
   - **Backbone / pretraining provenance control:** If a frozen or compressed backbone has any prior domain exposure, retrain fresh multi-seed heads on an untouched upstream baseline to rule out pretraining leakage.
   - **Matched-capacity / matched-classifier baselines:** Compare representations (`parts` vs. `points`, `VLM` vs. `pose`) at identical parameter budgets and identical downstream classifier families (`LogReg`, `HGB`, `RF`) at uniform numeric precision (`fp32`).
   - **Document informative negative results:** Always report intuitive ideas that degraded performance or showed real trade-offs (e.g., cross-lab background pasting seams, uncalibrated linear-blend collapse, absolute-threshold locking silence, pure-synthetic ADTS mean-vs.-variance trade-off). Honest negative results dramatically increase reviewer trust.

### Innovation Readiness Checklist (Score Each 0–2 Before Drafting)
- [ ] **Named structural failure mode** backed by quantitative diagnostic breakdown.
- [ ] **Transferable principle** validated across `>=2` architectures or deployment regimes.
- [ ] **Causal control** ruling out confounds (budget, backbone pretraining, silhouette-only shortcut, static-vs.-temporal kinematics).
- [ ] **Explicit protocol boundaries** (zero-GT-mask raw RGB vs. tracked silhouettes; zero-shot vs. transductive; pure-synthetic vs. Real2Sim).
- [ ] **Downstream biological / domain endpoint** (not just pixel/keypoint proxy metrics).

---

## 2. Title Architecture & Quality Gates

A strong research title is **memorable, specific, discoverable, and zero-hype**.

### Proven Title Formula
```text
<Iconic 2–4 Word Principle>: <Concrete Mechanism(s)> for <Specific Scientific Problem>
```
Examples from Annolid:
- *Parts Before Points: Anatomy-First Digital Twins for Cross-Laboratory Multi-Animal Pose* (10 words, 87 chars; crisp two-line fit)
- *Beyond Point Clicking: Visual-Language Perception and Conformal Active Review for Ethological Behavior Analysis*

### Hard Title Rules (Enforced via `paper_kit.py audit-title-style` & `set-title`)
1. **Length target:** `8–16` words ideal (`<= 120` chars for a balanced 2-line display; hard warning outside `[5, 24]` words or `> 190` chars).
2. **Zero hype / empty adjectives:** Never use `Novel`, `New`, `SOTA`, `State-of-the-Art`, `Revolutionary`, `Groundbreaking`, `Breakthrough`, `Simple and Effective`, `Unified Framework` (without concrete nouns).
3. **Exact scope alignment:** Never promise "Universal", "Zero-Shot" (if headline relies on transductive unlabeled distillation), or "Open-Source" (if license is non-commercial `CC BY-NC 4.0`). Match the exact scope proven by the tables.
4. **Cross-surface metadata parity:** `\title{...}`, `pdftitle={...}` in `\hypersetup`, companion `<slug>.md`, and `arxiv/ARXIV_SUBMISSION.md` must match verbatim. Keep `\shorttitle{...}` and running headers `<= 64` characters. Use `scripts/paper_kit.py set-title` to update all surfaces atomically and `audit-readability --check-title-parity` to verify zero drift.

---

## 3. High-Density Abstract Formula (`<= 200` Words, 0 Citations)

Target `175–196` words (strictly `<= 200` words, enforced by `paper_kit.py audit --max-abstract-words 200`):
1. **Sentence 1 (Problem, ~18w):** State the exact real-world failure under domain shift.
2. **Sentence 2 (Root Cause, ~15w):** Name the structural cause diagnosed by the paper.
3. **Sentence 3 (Core Principle, ~22w):** State `<Method Name>` and its unifying geometric/statistical mechanism.
4. **Sentence 4 (Instantiation, ~30w):** List architectures, data/simulation generator, and key algorithmic ingredients with compact parameter/size anchors.
5. **Sentence 5 (Primary Controlled Result, ~25w):** Headline causal gain + speed + exact Holm-adjusted p-value.
6. **Sentence 6 (External Multi-Lab / Downstream Transfer, ~75w):** Separate raw-RGB vs. tracked-mask regimes cleanly; report multi-seed `mean ± SD`, cluster p-values, cross-architecture transfer, and honest exploratory wording on any suggestive endpoint.

Run immediately after editing:
```bash
.venv/bin/python scripts/paper_kit.py audit paper/<slug>/<slug>.tex --max-abstract-words 200 --require-ascii
.venv/bin/python scripts/paper_kit.py audit-title-style paper/<slug>/<slug>.tex --strict-title --require-governance
```
