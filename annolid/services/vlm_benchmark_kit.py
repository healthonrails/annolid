"""Reusable VLM benchmark, caching, cropping, bootstrap, and uncertainty-audit kit.

Distills battle-tested patterns for reproducible multimodal VLM and agent
experiments inside Annolid without eager ML/CV imports so lean ``annolid[gui]``
installs stay unaffected.

Core primitives:
- ``ResumableVLMTaskCache``: atomic per-item JSON caching + parallel execution.
- ``run_agy_vision_json``: hardened headless Antigravity CLI (``agy``) visual
  runner with ``read_file``-only prompt discipline, effort-aware timeout floors,
  fenced-JSON extraction, and ``thinking_tokens`` capture.
- ``prepare_fullbleed_crop``: edge-to-edge full-bleed 2x crop with optional
  55/45 LAB CLAHE contrast enhancement and thin target mask contour (zero
  exterior border padding so native 0-1000 grounding stays 1:1 aligned).
- ``compute_cluster_bootstrap_ci`` / ``paired_cluster_bootstrap_delta``:
  frame- or session-clustered 95% bootstrap confidence intervals.
- ``audit_uncertainty_signals``: AUROC, Spearman rho, 5-bin ECE, 20%-review
  accuracy gain vs random review, and percentile-rank composite uncertainty.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import random
import re
import subprocess
import time
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from annolid.utils.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from raw or markdown-fenced VLM text."""
    text = str(raw_text or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJ_RE.search(text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def recommended_agy_timeout_s(model: str, requested_timeout_s: float = 0.0) -> int:
    """Return a safe timeout floor for headless ``agy`` reasoning models."""
    low = str(model or "").strip().lower()
    floor = 180.0
    if "xhigh" in low or "max" in low:
        floor = 900.0
    elif "high" in low:
        floor = 480.0
    elif "medium" in low:
        floor = 240.0
    if requested_timeout_s > 0.0:
        return int(max(floor, float(requested_timeout_s)))
    return int(floor)


@dataclass(frozen=True)
class AgyVisionResult:
    """Structured result from one headless Antigravity CLI visual turn."""

    ok: bool
    model: str
    status: str
    response_text: str
    parsed_json: Optional[Dict[str, Any]]
    elapsed_s: float
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    thinking_tokens: Optional[int]
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "model": self.model,
            "status": self.status,
            "response_text": self.response_text,
            "parsed_json": self.parsed_json,
            "elapsed_s": round(float(self.elapsed_s), 2),
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "thinking_tokens": self.thinking_tokens,
            },
            "error": self.error,
        }


def run_agy_vision_json(
    *,
    prompt: str,
    image_paths: Sequence[str | Path],
    model: str = "gemini-4-neon-xhigh",
    timeout_s: float = 0.0,
    cli_path: str = "agy",
    retries: int = 1,
    validator: Optional[Callable[[Optional[Dict[str, Any]]], bool]] = None,
) -> AgyVisionResult:
    """Run one headless ``agy -p`` visual JSON turn with effort-safe timeouts.

    Always instructs the agent to inspect every attached image with ``read_file``
    without calling other tools, avoiding print-mode stalls and tool-permission
    deadlocks while preserving ``usage.thinking_tokens`` for uncertainty auditing.
    """
    resolved_imgs = [Path(p).expanduser().resolve() for p in image_paths]
    if not resolved_imgs:
        raise ValueError("At least one image path is required.")
    for img in resolved_imgs:
        if not img.is_file():
            raise FileNotFoundError(f"Image not found: {img}")

    eff_timeout = recommended_agy_timeout_s(model, timeout_s)
    if len(resolved_imgs) == 1:
        header = (
            f"You MUST first call read_file on `{resolved_imgs[0]}` to visually inspect "
            "the image. Do NOT run shell commands or inspect any other files. "
            "After viewing the image, reply with ONLY the requested valid JSON object."
        )
    else:
        bullets = "\n".join(f"- `{p}`" for p in resolved_imgs)
        header = (
            "You MUST first call read_file on ALL listed images in parallel to visually "
            f"inspect them:\n{bullets}\n"
            "Do NOT run shell commands or inspect any other files. "
            "After viewing all images, reply with ONLY the requested valid JSON object."
        )
    full_prompt = f"{header}\n\n{prompt}"

    cmd: List[str] = [
        str(cli_path or "agy"),
        "-p",
        full_prompt,
        "--model",
        str(model),
        "--output-format",
        "json",
        "--disable-slash-commands",
        "--print-timeout",
        f"{eff_timeout}s",
    ]
    seen_dirs: set[str] = set()
    for img in resolved_imgs:
        parent = str(img.parent)
        if parent not in seen_dirs:
            seen_dirs.add(parent)
            cmd.extend(["--add-dir", parent])

    last_res: Optional[AgyVisionResult] = None
    for attempt in range(max(0, int(retries)) + 1):
        t0 = time.monotonic()
        try:
            proc = subprocess.run(  # noqa: S603 - explicit argv list, shell=False
                cmd,
                text=True,
                capture_output=True,
                timeout=eff_timeout + 45,
                check=False,
            )
            dt = time.monotonic() - t0
            envelope: Dict[str, Any] = {}
            for line in reversed(proc.stdout.splitlines()):
                cand = line.strip()
                if cand.startswith("{"):
                    try:
                        loaded = json.loads(cand)
                        if isinstance(loaded, dict):
                            envelope = loaded
                            break
                    except json.JSONDecodeError:
                        continue
            resp_text = str(envelope.get("response") or "").strip()
            status = str(envelope.get("status") or "").strip()
            usage = (
                dict(envelope.get("usage"))
                if isinstance(envelope.get("usage"), Mapping)
                else {}
            )
            parsed = extract_json_object(resp_text)
            is_valid = parsed is not None and (
                validator(parsed) if callable(validator) else True
            )
            err_msg = (
                ""
                if is_valid
                else str(envelope.get("error") or proc.stderr[:400] or "invalid_json")
            )
            last_res = AgyVisionResult(
                ok=bool(is_valid),
                model=str(model),
                status=status or ("SUCCESS" if proc.returncode == 0 else "ERROR"),
                response_text=resp_text,
                parsed_json=parsed,
                elapsed_s=dt,
                input_tokens=(
                    int(usage["input_tokens"])
                    if usage.get("input_tokens") is not None
                    else None
                ),
                output_tokens=(
                    int(usage["output_tokens"])
                    if usage.get("output_tokens") is not None
                    else None
                ),
                thinking_tokens=(
                    int(usage["thinking_tokens"])
                    if usage.get("thinking_tokens") is not None
                    else None
                ),
                error=err_msg,
            )
            if is_valid:
                return last_res
        except subprocess.TimeoutExpired:
            last_res = AgyVisionResult(
                ok=False,
                model=str(model),
                status="TIMEOUT",
                response_text="",
                parsed_json=None,
                elapsed_s=time.monotonic() - t0,
                input_tokens=None,
                output_tokens=None,
                thinking_tokens=None,
                error=f"subprocess timed out after {eff_timeout + 45}s",
            )
        logger.debug(
            "run_agy_vision_json retry %d/%d model=%s status=%s",
            attempt + 1,
            retries,
            model,
            last_res.status if last_res else "unknown",
        )

    assert last_res is not None
    return last_res


class ResumableVLMTaskCache:
    """Atomic per-item JSON cache + parallel batch executor for VLM experiments."""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def item_path(self, *, model: str, condition: str, item_id: str) -> Path:
        safe_m = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model))
        safe_c = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(condition))
        safe_i = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(item_id))
        return self.cache_root / safe_m / safe_c / f"{safe_i}.json"

    def load(
        self, *, model: str, condition: str, item_id: str
    ) -> Optional[Dict[str, Any]]:
        path = self.item_path(model=model, condition=condition, item_id=item_id)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError) as exc:
            logger.debug("Corrupt cache entry %s ignored: %s", path, exc)
            return None

    def save(
        self,
        *,
        model: str,
        condition: str,
        item_id: str,
        payload: Mapping[str, Any],
    ) -> Path:
        path = self.item_path(model=model, condition=condition, item_id=item_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, dict(payload))
        return path

    def run_cached_batch(
        self,
        *,
        items: Sequence[Any],
        item_id_fn: Callable[[Any], str],
        worker_fn: Callable[[Any], Dict[str, Any]],
        model: str,
        condition: str,
        max_workers: int = 8,
        overwrite: bool = False,
        is_valid_fn: Optional[Callable[[Mapping[str, Any]], bool]] = None,
        on_item_done: Optional[Callable[[str, Dict[str, Any], bool], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Execute ``worker_fn`` concurrently only for uncached/invalid items."""
        valid_check = is_valid_fn or (lambda rec: bool(rec.get("ok")))
        results: Dict[str, Dict[str, Any]] = {}
        todo: List[Tuple[str, Any]] = []

        for item in items:
            iid = str(item_id_fn(item))
            if not overwrite:
                cached = self.load(model=model, condition=condition, item_id=iid)
                if cached is not None and valid_check(cached):
                    results[iid] = cached
                    if callable(on_item_done):
                        on_item_done(iid, cached, True)
                    continue
            todo.append((iid, item))

        if not todo:
            return results

        def _exec(pair: Tuple[str, Any]) -> Tuple[str, Dict[str, Any]]:
            iid, item = pair
            rec = worker_fn(item)
            self.save(model=model, condition=condition, item_id=iid, payload=rec)
            return iid, rec

        if int(max_workers) <= 1 or len(todo) == 1:
            for pair in todo:
                iid, rec = _exec(pair)
                results[iid] = rec
                if callable(on_item_done):
                    on_item_done(iid, rec, False)
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, int(max_workers))
            ) as ex:
                futs = [ex.submit(_exec, pair) for pair in todo]
                for fut in concurrent.futures.as_completed(futs):
                    iid, rec = fut.result()
                    results[iid] = rec
                    if callable(on_item_done):
                        on_item_done(iid, rec, False)

        return results


def prepare_fullbleed_crop(
    image_path: str | Path,
    bbox: Tuple[float, float, float, float],
    out_path: str | Path,
    *,
    padding_ratio: float = 0.35,
    upscale_factor: int = 2,
    enhance_clahe: bool = True,
    contour_mask: Optional[Any] = None,
    contour_bgr: Tuple[int, int, int] = (0, 230, 255),
) -> Tuple[Path, Dict[str, int]]:
    """Create a strictly full-bleed (zero exterior margin) zoomed crop for VLM grounding.

    Keeping crops edge-to-edge ensures native 0-1000 VLM visual grounding aligns 1:1
    with ``[cx0, cx1] x [cy0, cy1]``. Optional 55/45 LAB CLAHE sharpens low-contrast
    subjects (e.g., albino animals on bright bedding) and optional 1 px mask contour
    resolves multi-animal identity ambiguity in crowded huddles.
    """
    import cv2  # type: ignore  # lazy import for lean-install safety
    import numpy as np  # type: ignore

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    h_img, w_img = img.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    span = max(1.0, x2 - x1, y2 - y1)
    pad = max(int(round(max(0.0, float(padding_ratio)) * span)), 20)
    cx0 = max(0, int(math.floor(x1 - pad)))
    cy0 = max(0, int(math.floor(y1 - pad)))
    cx1 = min(w_img, int(math.ceil(x2 + pad)))
    cy1 = min(h_img, int(math.ceil(y2 + pad)))
    if cx1 <= cx0:
        cx1 = min(w_img, cx0 + 1)
    if cy1 <= cy0:
        cy1 = min(h_img, cy0 + 1)

    crop = img[cy0:cy1, cx0:cx1].copy()
    ch, cw = crop.shape[:2]
    scale = max(1, int(upscale_factor))
    if scale > 1:
        crop = cv2.resize(crop, (cw * scale, ch * scale), interpolation=cv2.INTER_CUBIC)
    if enhance_clahe and crop.ndim == 3 and crop.shape[2] >= 3:
        lab = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(l_ch)
        eq_bgr = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
        crop = cv2.addWeighted(eq_bgr, 0.55, crop[:, :, :3], 0.45, 0)
    if contour_mask is not None:
        m_arr = np.asarray(contour_mask)
        m_crop = (m_arr[cy0:cy1, cx0:cx1] > 0).astype(np.uint8)
        if scale > 1:
            m_crop = cv2.resize(
                m_crop, (cw * scale, ch * scale), interpolation=cv2.INTER_NEAREST
            )
        contours, _ = cv2.findContours(
            m_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(crop, contours, -1, contour_bgr, 1, cv2.LINE_AA)

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst), crop):
        raise RuntimeError(f"Failed writing crop image: {dst}")
    return dst, {"cx0": cx0, "cy0": cy0, "cx1": cx1, "cy1": cy1, "cw": cw, "ch": ch}


def compute_cluster_bootstrap_ci(
    group_values: Mapping[Any, Sequence[float]],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return ``(point_mean, ci95_lo, ci95_hi)`` using whole-cluster bootstrap resampling."""
    keys = list(group_values.keys())
    if not keys:
        return 0.0, 0.0, 0.0
    sums = [float(sum(group_values[k])) for k in keys]
    cnts = [max(1, len(group_values[k])) for k in keys]
    point = sum(sums) / float(sum(cnts))
    rng = random.Random(int(seed))
    n_k = len(keys)
    boots: List[float] = []
    for _ in range(max(100, int(n_resamples))):
        s_tot = 0.0
        c_tot = 0
        for _ in range(n_k):
            idx = rng.randrange(n_k)
            s_tot += sums[idx]
            c_tot += cnts[idx]
        boots.append(s_tot / float(max(1, c_tot)))
    boots.sort()
    lo_idx = max(0, int(math.floor(0.025 * (len(boots) - 1))))
    hi_idx = min(len(boots) - 1, int(math.ceil(0.975 * (len(boots) - 1))))
    return point, boots[lo_idx], boots[hi_idx]


def paired_cluster_bootstrap_delta(
    group_a: Mapping[Any, Sequence[float]],
    group_b: Mapping[Any, Sequence[float]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired ``mean(A) - mean(B)`` with 95% cluster-bootstrap CI and two-sided p."""
    keys = [k for k in group_a.keys() if k in group_b]
    if not keys:
        return {"delta": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_boot": 1.0}
    sa = [float(sum(group_a[k])) for k in keys]
    sb = [float(sum(group_b[k])) for k in keys]
    cnts = [max(1, len(group_a[k])) for k in keys]
    obs = (sum(sa) - sum(sb)) / float(sum(cnts))
    rng = random.Random(int(seed))
    n_k = len(keys)
    deltas: List[float] = []
    le_zero = 0
    ge_zero = 0
    for _ in range(max(100, int(n_resamples))):
        da = 0.0
        db = 0.0
        ct = 0
        for _ in range(n_k):
            idx = rng.randrange(n_k)
            da += sa[idx]
            db += sb[idx]
            ct += cnts[idx]
        val = (da - db) / float(max(1, ct))
        deltas.append(val)
        if val <= 0.0:
            le_zero += 1
        if val >= 0.0:
            ge_zero += 1
    deltas.sort()
    lo_idx = max(0, int(math.floor(0.025 * (len(deltas) - 1))))
    hi_idx = min(len(deltas) - 1, int(math.ceil(0.975 * (len(deltas) - 1))))
    p_boot = min(1.0, 2.0 * min(le_zero, ge_zero) / float(len(deltas)))
    return {
        "delta": obs,
        "ci95_lo": deltas[lo_idx],
        "ci95_hi": deltas[hi_idx],
        "p_boot": p_boot,
    }


def _auroc_mann_whitney(
    scores: Sequence[float], binary_errors: Sequence[int]
) -> Optional[float]:
    pos = [float(s) for s, y in zip(scores, binary_errors) if int(y) == 1]
    neg = [float(s) for s, y in zip(scores, binary_errors) if int(y) == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _rank01(values: Sequence[float]) -> List[float]:
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j) / float(n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def audit_uncertainty_signals(
    *,
    is_correct: Sequence[int],
    uncertainties: Mapping[str, Sequence[float]],
    review_fraction: float = 0.20,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Audit multiple uncertainty signals (higher = more uncertain) on binary correctness."""
    n = len(is_correct)
    if n == 0:
        return {}
    correct_bin = [1 if int(c) else 0 for c in is_correct]
    error_bin = [1 - c for c in correct_bin]
    base_acc = 100.0 * sum(correct_bin) / float(n)
    k_rev = max(1, min(n, int(round(float(review_fraction) * n))))
    rand_acc = base_acc + (k_rev / float(n)) * (100.0 - base_acc)

    report: Dict[str, Dict[str, Optional[float]]] = {}
    for name, vals in uncertainties.items():
        if len(vals) != n:
            continue
        auroc = _auroc_mann_whitney(vals, error_bin)
        order = sorted(range(n), key=lambda i: float(vals[i]), reverse=True)
        fixed = sum(error_bin[i] for i in order[:k_rev])
        guided_acc = 100.0 * (sum(correct_bin) + fixed) / float(n)
        report[str(name)] = {
            "auroc": round(auroc, 4) if auroc is not None else None,
            "base_acc_pct": round(base_acc, 2),
            "acc_after_review_pct": round(guided_acc, 2),
            "gain_vs_random_pp": round(guided_acc - rand_acc, 2),
        }
    return report


def combine_uncertainty_ranks(
    signals: Mapping[str, Tuple[Sequence[float], float]],
) -> List[float]:
    """Combine multiple heterogeneous uncertainty signals via weighted percentile ranks."""
    active = [
        (vals, float(w)) for vals, w in signals.values() if vals and float(w) > 0.0
    ]
    if not active:
        return []
    n = len(active[0][0])
    w_sum = sum(w for _, w in active)
    out = [0.0] * n
    for vals, w in active:
        if len(vals) != n:
            raise ValueError("All uncertainty signals must have equal length.")
        ranks = _rank01([float(v) for v in vals])
        for i, r in enumerate(ranks):
            out[i] += (w / w_sum) * r
    return out


__all__ = [
    "AgyVisionResult",
    "ResumableVLMTaskCache",
    "audit_uncertainty_signals",
    "combine_uncertainty_ranks",
    "compute_cluster_bootstrap_ci",
    "extract_json_object",
    "paired_cluster_bootstrap_delta",
    "prepare_fullbleed_crop",
    "recommended_agy_timeout_s",
    "run_agy_vision_json",
]
