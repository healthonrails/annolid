"""Reusable VLM benchmark, caching, cropping, bootstrap, and uncertainty-audit kit.

Distills battle-tested patterns for reproducible multimodal VLM and agent
experiments inside Annolid without eager ML/CV imports so lean ``annolid[gui]``
installs stay unaffected.

Core primitives:
- ``ResumableVLMTaskCache``: traversal-safe atomic per-item JSON cache + parallel executor.
- ``run_agy_vision_json``: hardened headless Antigravity CLI (``agy``) visual
  runner with ``read_file``-only prompt discipline, effort-aware timeout floors,
  fenced/raw_decode JSON extraction, graceful CLI-missing handling, and
  ``thinking_tokens`` capture.
- ``prepare_fullbleed_crop``: edge-to-edge full-bleed 2x crop with optional
  55/45 LAB CLAHE contrast enhancement and shape-checked thin target mask contour
  (zero exterior border padding so native 0-1000 grounding stays 1:1 aligned).
- ``compute_cluster_bootstrap_ci``, ``paired_cluster_bootstrap_delta``,
  ``paired_cluster_sign_flip_p``, ``holm_bonferroni_adjust``, ``wilson_ci``:
  rigorous clustered resampling, exact small-cluster randomization, and multiple-testing control.
- ``audit_uncertainty_signals``: tie-aware O(N log N) AUROC, Spearman rho, 5-bin ECE,
  exact expected random-tie 20%-review accuracy gain, and percentile-rank composite uncertainty.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import concurrent.futures
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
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

_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE
)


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

    for match in _FENCED_JSON_RE.finditer(text):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(text):
        brace = text.find("{", idx)
        if brace < 0:
            break
        try:
            obj, _end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = brace + 1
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
    """Run one headless ``agy -p`` visual JSON turn with effort-safe timeouts."""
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
        except FileNotFoundError:
            return AgyVisionResult(
                ok=False,
                model=str(model),
                status="CLI_NOT_FOUND",
                response_text="",
                parsed_json=None,
                elapsed_s=time.monotonic() - t0,
                input_tokens=None,
                output_tokens=None,
                thinking_tokens=None,
                error=f"CLI executable not found: {cli_path}",
            )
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


def _sanitize_cache_segment(raw: str, *, label: str) -> str:
    text = str(raw or "")
    if ".." in text or "/" in text or "\\" in text:
        raise ValueError(f"Invalid cache path segment for {label}: {raw!r}")
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text).strip(".")
    if not cleaned or ".." in cleaned:
        raise ValueError(f"Invalid cache path segment for {label}: {raw!r}")
    return cleaned


class ResumableVLMTaskCache:
    """Traversal-safe atomic per-item JSON cache + parallel batch executor."""

    def __init__(self, cache_root: str | Path) -> None:
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)

    def item_path(self, *, model: str, condition: str, item_id: str) -> Path:
        safe_m = _sanitize_cache_segment(model, label="model")
        safe_c = _sanitize_cache_segment(condition, label="condition")
        safe_i = _sanitize_cache_segment(item_id, label="item_id")
        candidate = (self.cache_root / safe_m / safe_c / f"{safe_i}.json").resolve()
        if not candidate.is_relative_to(self.cache_root):
            raise ValueError(f"Cache path escaped cache_root: {candidate}")
        return candidate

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
    """Create a strictly full-bleed (zero exterior margin) zoomed crop for VLM grounding."""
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
        if m_arr.ndim < 2 or m_arr.shape[:2] != (h_img, w_img):
            raise ValueError(
                f"contour_mask spatial shape {m_arr.shape[:2]} does not match image {(h_img, w_img)}"
            )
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


def wilson_ci(
    successes: int, total: int, *, z: float = 1.95996398454
) -> Tuple[float, float]:
    """Return 95% Wilson score interval ``(lo, hi)`` in ``[0, 1]``."""
    n = int(total)
    if n <= 0:
        return 0.0, 1.0
    p = max(0.0, min(1.0, float(successes) / float(n)))
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denom
    half = (
        float(z) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))
    ) / denom
    return max(0.0, center - half), min(1.0, center + half)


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


def paired_cluster_sign_flip_p(
    group_a: Mapping[Any, Sequence[float]],
    group_b: Mapping[Any, Sequence[float]],
    *,
    max_exact_clusters: int = 16,
    n_permutations: int = 20000,
    seed: int = 42,
) -> float:
    """Two-sided exact (for G <= 16) or Monte Carlo paired cluster sign-flip randomization p."""
    keys = [k for k in group_a.keys() if k in group_b]
    if not keys:
        return 1.0
    diffs: List[float] = []
    for k in keys:
        va, vb = group_a[k], group_b[k]
        if len(va) != len(vb):
            raise ValueError(
                f"Paired cluster {k!r} has mismatched lengths: {len(va)} vs {len(vb)}"
            )
        diffs.append(float(sum(va)) - float(sum(vb)))
    obs = abs(sum(diffs))
    if obs == 0.0:
        return 1.0
    g = len(diffs)
    if g <= int(max_exact_clusters):
        ge = 0
        total = 1 << g
        for mask in range(total):
            s = 0.0
            for j in range(g):
                s += diffs[j] if (mask >> j) & 1 else -diffs[j]
            if abs(s) >= obs - 1e-12:
                ge += 1
        return min(1.0, float(ge) / float(total))

    rng = random.Random(int(seed))
    ge = 0
    n_p = max(100, int(n_permutations))
    for _ in range(n_p):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return min(1.0, float(ge + 1) / float(n_p + 1))


def paired_cluster_bootstrap_delta(
    group_a: Mapping[Any, Sequence[float]],
    group_b: Mapping[Any, Sequence[float]],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute paired ``mean(A) - mean(B)`` with 95% cluster-bootstrap CI, Phipson-Smyth p, and sign-flip p."""
    keys = [k for k in group_a.keys() if k in group_b]
    if not keys:
        return {
            "delta": 0.0,
            "ci95_lo": 0.0,
            "ci95_hi": 0.0,
            "p_boot": 1.0,
            "p_sign_flip": 1.0,
        }
    sa: List[float] = []
    sb: List[float] = []
    cnts: List[int] = []
    for k in keys:
        va, vb = group_a[k], group_b[k]
        if len(va) != len(vb):
            raise ValueError(
                f"Paired cluster {k!r} has mismatched lengths: {len(va)} vs {len(vb)}"
            )
        sa.append(float(sum(va)))
        sb.append(float(sum(vb)))
        cnts.append(max(1, len(va)))

    obs = (sum(sa) - sum(sb)) / float(sum(cnts))
    rng = random.Random(int(seed))
    n_k = len(keys)
    n_b = max(100, int(n_resamples))
    deltas: List[float] = []
    le_zero = 0
    ge_zero = 0
    for _ in range(n_b):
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
    # Phipson-Smyth finite-sample correction avoids impossible p = 0.0
    p_boot = min(1.0, 2.0 * float(min(le_zero, ge_zero) + 1) / float(n_b + 1))
    p_sf = paired_cluster_sign_flip_p(group_a, group_b, seed=seed)
    return {
        "delta": obs,
        "ci95_lo": deltas[lo_idx],
        "ci95_hi": deltas[hi_idx],
        "p_boot": p_boot,
        "p_sign_flip": p_sf,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Return Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: float(p_values[i]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * float(m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Compute 1-based average ranks with exact tie handling in O(N log N)."""
    n = len(values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: float(values[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        v_i = float(values[order[i]])
        while j + 1 < n and float(values[order[j + 1]]) == v_i:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _auroc_mann_whitney(
    scores: Sequence[float], binary_errors: Sequence[int]
) -> Optional[float]:
    """Compute exact tie-aware Mann-Whitney AUROC in O(N log N)."""
    n = len(scores)
    if n != len(binary_errors) or n == 0:
        return None
    n_pos = sum(1 for y in binary_errors if int(y) == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    pos_rank_sum = sum(ranks[i] for i in range(n) if int(binary_errors[i]) == 1)
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / float(n_pos * n_neg)


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Compute exact tie-aware Spearman rank correlation."""
    n = len(xs)
    if n != len(ys) or n < 2:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / float(n)
    my = sum(ry) / float(n)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 0.0 or dy <= 0.0:
        return None
    return num / (dx * dy)


def _ece_binned(
    confidences: Sequence[float], is_correct: Sequence[int], *, n_bins: int = 5
) -> Optional[float]:
    """Compute equal-width B-bin Expected Calibration Error for confidences in [0, 1]."""
    n = len(confidences)
    if n != len(is_correct) or n == 0:
        return None
    vals = [float(c) for c in confidences]
    if min(vals) < -1e-6 or max(vals) > 1.0 + 1e-6:
        return None
    ece = 0.0
    for b in range(n_bins):
        lo = b / float(n_bins)
        hi = (b + 1) / float(n_bins)
        idxs = [
            i
            for i, c in enumerate(vals)
            if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)
        ]
        if not idxs:
            continue
        mean_c = sum(vals[i] for i in idxs) / float(len(idxs))
        mean_a = sum(int(is_correct[i]) for i in idxs) / float(len(idxs))
        ece += (len(idxs) / float(n)) * abs(mean_a - mean_c)
    return ece


def _expected_top_k_errors_tie_aware(
    scores: Sequence[float], error_bin: Sequence[int], k_rev: int
) -> float:
    """Exact expected number of errors captured in top-k under uniform random tie-breaking."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    rem = int(k_rev)
    fixed = 0.0
    i = 0
    while i < n and rem > 0:
        j = i
        v_i = float(scores[order[i]])
        while j + 1 < n and float(scores[order[j + 1]]) == v_i:
            j += 1
        grp = order[i : j + 1]
        grp_err = float(sum(error_bin[idx] for idx in grp))
        if len(grp) <= rem:
            fixed += grp_err
            rem -= len(grp)
        else:
            fixed += grp_err * (float(rem) / float(len(grp)))
            rem = 0
        i = j + 1
    return fixed


def _rank01(values: Sequence[float]) -> List[float]:
    n = len(values)
    if n <= 1:
        return [0.0] * n
    ranks = _average_ranks(values)
    return [(r - 1.0) / float(n - 1) for r in ranks]


def audit_uncertainty_signals(
    *,
    is_correct: Sequence[int],
    uncertainties: Mapping[str, Sequence[float]],
    review_fraction: float = 0.20,
    continuous_errors: Optional[Sequence[float]] = None,
    confidences_for_ece: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Audit uncertainty signals (higher = more uncertain) with tie-aware AUROC, Spearman, ECE & review gain."""
    n = len(is_correct)
    if n == 0:
        return {}
    correct_bin = [1 if int(c) else 0 for c in is_correct]
    error_bin = [1 - c for c in correct_bin]
    base_acc = 100.0 * sum(correct_bin) / float(n)
    k_rev = max(1, min(n, int(round(float(review_fraction) * n))))
    rand_acc = base_acc + (k_rev / float(n)) * (100.0 - base_acc)
    err_target = (
        [float(e) for e in continuous_errors]
        if continuous_errors is not None and len(continuous_errors) == n
        else [float(e) for e in error_bin]
    )

    report: Dict[str, Dict[str, Optional[float]]] = {}
    for name, vals in uncertainties.items():
        if len(vals) != n:
            continue
        auroc = _auroc_mann_whitney(vals, error_bin)
        rho = _spearman_rho(vals, err_target)
        fixed = _expected_top_k_errors_tie_aware(vals, error_bin, k_rev)
        guided_acc = 100.0 * (sum(correct_bin) + fixed) / float(n)
        ece: Optional[float] = None
        if confidences_for_ece and name in confidences_for_ece:
            ece = _ece_binned(confidences_for_ece[name], correct_bin, n_bins=5)
        elif min(float(v) for v in vals) >= 0.0 and max(float(v) for v in vals) <= 1.0:
            ece = _ece_binned([1.0 - float(v) for v in vals], correct_bin, n_bins=5)
        report[str(name)] = {
            "auroc": round(auroc, 4) if auroc is not None else None,
            "spearman_rho": round(rho, 4) if rho is not None else None,
            "ece_5bin": round(ece, 4) if ece is not None else None,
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


def _validate_no_nan(values: Sequence[float], label: str) -> List[float]:
    out = [float(v) for v in values]
    for v in out:
        if math.isnan(v):
            raise ValueError(f"{label} must not contain NaN values.")
    return out


def _exact_conformal_rank(n: int, alpha: float) -> int:
    """Compute exact integer ceil((n + 1) * (1 - alpha)) without float64 drift."""
    a = float(alpha)
    if math.isnan(a) or not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    frac_a = Fraction(str(a))
    expr = Fraction(n + 1, 1) * (Fraction(1, 1) - frac_a)
    return int((expr.numerator + expr.denominator - 1) // expr.denominator)


def inductive_rank_scores(
    cal_values: Sequence[float],
    eval_values: Sequence[float],
) -> Tuple[List[float], List[float]]:
    """Map calibration and evaluation values through a calibration-only empirical CDF.

    Each value ``x`` is mapped to
    ``(#{v in cal : v < x} + 0.5 * #{v in cal : v == x}) / len(cal)`` in ``[0, 1]``.
    Evaluation values never influence calibration ranks, preventing transductive
    leakage in conformal calibration.
    """
    cal = _validate_no_nan(cal_values, "cal_values")
    ev = _validate_no_nan(eval_values, "eval_values")
    if not cal:
        raise ValueError("cal_values must be non-empty.")
    cal_sorted = sorted(cal)
    n_cal = float(len(cal_sorted))

    def _map(vals: Sequence[float]) -> List[float]:
        out: List[float] = []
        for x in vals:
            lo = bisect_left(cal_sorted, x)
            hi = bisect_right(cal_sorted, x)
            out.append((lo + 0.5 * (hi - lo)) / n_cal)
        return out

    return _map(cal), _map(ev)


def inductive_composite_ranks(
    cal_signals: Mapping[str, Tuple[Sequence[float], float]],
    eval_signals: Mapping[str, Sequence[float]],
) -> Tuple[List[float], List[float]]:
    """Combine multiple uncertainty signals via strictly inductive calibration-only ranks."""
    active: List[Tuple[str, List[float], List[float], float]] = []
    for name, (cal_vals, w) in cal_signals.items():
        wf = float(w)
        if wf <= 0.0 or not cal_vals:
            continue
        if name not in eval_signals:
            raise ValueError(f"Missing evaluation signal for {name!r}.")
        active.append(
            (
                name,
                _validate_no_nan(cal_vals, f"cal_signals[{name!r}]"),
                _validate_no_nan(eval_signals[name], f"eval_signals[{name!r}]"),
                wf,
            )
        )
    if not active:
        return [], []
    n_cal = len(active[0][1])
    n_eval = len(active[0][2])
    w_sum = sum(item[3] for item in active)
    cal_out = [0.0] * n_cal
    eval_out = [0.0] * n_eval
    for name, c_vals, e_vals, wf in active:
        if len(c_vals) != n_cal or len(e_vals) != n_eval:
            raise ValueError(
                f"Signal {name!r} length mismatch (expected cal={n_cal}, eval={n_eval})."
            )
        c_ranks, e_ranks = inductive_rank_scores(c_vals, e_vals)
        scale = wf / w_sum
        for i, r in enumerate(c_ranks):
            cal_out[i] += scale * r
        for i, r in enumerate(e_ranks):
            eval_out[i] += scale * r
    return cal_out, eval_out


def split_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Return exact finite-sample split conformal (1 - alpha) quantile.

    Computes the ceil((n + 1) * (1 - alpha))-th order statistic of ``scores``
    using exact rational arithmetic and rejects ``NaN`` inputs. Returns ``+inf``
    when ``ceil((n + 1) * (1 - alpha)) > n`` so finite-sample coverage >= 1 - alpha
    holds strictly even for small calibration sets.
    """
    n = len(scores)
    if n == 0:
        return math.inf
    k = _exact_conformal_rank(n, alpha)
    ordered = sorted(_validate_no_nan(scores, "scores"))
    if k <= 1:
        return ordered[0]
    if k > n:
        return math.inf
    return ordered[k - 1]


def calibrate_conformal_abstention(
    cal_uncertainty: Sequence[float],
    cal_is_correct: Sequence[int],
    *,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Calibrate logit-free split-conformal abstention on black-box VLM uncertainty.

    Uses the exact nonconformity score:
        E_i = -inf          if y_hat_i == y_i   (always covered)
        E_i = -u_i          if y_hat_i != y_i   (covered iff abstained: u_i >= tau)

    For a new sample with uncertainty ``u`` (higher = more uncertain), the
    conformal set is ``{y_hat}`` (auto-accept) when ``u < tau`` (equivalently
    ``-u > q_hat``) and the full label space ``Y`` (abstain/review) when
    ``u >= tau``. Under exchangeability, this guarantees:
        P(auto_accepted AND wrong) <= alpha
    i.e., P(Y in C(X)) >= 1 - alpha with zero access to softmax probabilities.
    """
    cal_u = _validate_no_nan(cal_uncertainty, "cal_uncertainty")
    n = len(cal_u)
    if n != len(cal_is_correct) or n == 0:
        raise ValueError(
            "cal_uncertainty and cal_is_correct must be non-empty and equal length."
        )
    nonconf: List[float] = [
        -math.inf if int(ok) else -u for u, ok in zip(cal_u, cal_is_correct)
    ]
    q_hat = split_conformal_quantile(nonconf, alpha=float(alpha))
    # Auto-accept iff -u > q_hat  <=>  u < -q_hat.
    # When q_hat == -inf (base error rate < alpha), tau = +inf (auto-accept all!).
    # When q_hat == +inf (too few calibration points), tau = -inf (abstain all!).
    tau = -q_hat
    return {
        "alpha": float(alpha),
        "target_coverage": round(1.0 - float(alpha), 4),
        "n_calibration": float(n),
        "q_hat": float(q_hat),
        "accept_if_uncertainty_lt": float(tau),
    }


def _smooth_conformal_accept_prob(
    cal_nonconf_sorted: Sequence[float],
    eval_uncertainty: float,
    alpha: float,
) -> float:
    """Exact Vovk (2005) smoothed split-conformal auto-accept probability.

    Under uniform tie-breaking ``tau_rand ~ Unif(0, 1)``, candidate label
    ``y != y_hat`` with score ``e = -u`` is excluded (auto-accepting ``y_hat``)
    iff ``(n_gt + tau_rand * (n_eq + 1)) / (n + 1) <= alpha``.
    """
    n = len(cal_nonconf_sorted)
    if n == 0:
        return 0.0
    e = -float(eval_uncertainty)
    lo = bisect_left(cal_nonconf_sorted, e)
    hi = bisect_right(cal_nonconf_sorted, e)
    n_eq = hi - lo
    n_gt = n - hi
    frac_a = Fraction(str(float(alpha)))
    budget = frac_a * Fraction(n + 1, 1) - Fraction(n_gt, 1)
    if budget <= 0:
        return 0.0
    denom = Fraction(n_eq + 1, 1)
    if budget >= denom:
        return 1.0
    return float(budget / denom)


def _fold_conformal_outcomes(
    *,
    groups: Sequence[Any],
    uncertainties: Optional[Sequence[float]],
    is_correct: Sequence[int],
    alpha: float,
    smooth_ties: bool = False,
    signal_components: Optional[Mapping[str, Tuple[Sequence[float], float]]] = None,
) -> Tuple[Dict[Any, List[float]], Dict[Any, List[float]], float, float, float, float]:
    """Run one Leave-One-Group-Out conformal evaluation pass and return per-group arrays."""
    n = len(groups)
    if n != len(is_correct) or n == 0:
        raise ValueError("groups and is_correct must be non-empty and equal length.")
    if signal_components is None:
        if uncertainties is None or len(uncertainties) != n:
            raise ValueError(
                "Provide either uncertainties (matching length) or signal_components."
            )
        u_all = _validate_no_nan(uncertainties, "uncertainties")
    else:
        u_all = []
        for name, (vals, _w) in signal_components.items():
            if len(vals) != n:
                raise ValueError(f"signal_components[{name!r}] length mismatch.")
            _validate_no_nan(vals, f"signal_components[{name!r}]")

    uniq_groups = sorted(set(groups), key=str)
    if len(uniq_groups) < 2:
        raise ValueError(
            "At least 2 distinct groups are required for Leave-One-Group-Out evaluation."
        )

    covered = 0.0
    accepted = 0.0
    accepted_correct = 0.0
    unreviewed_errors = 0.0
    per_group_cov: Dict[Any, List[float]] = {}
    per_group_acc_rate: Dict[Any, List[float]] = {}

    for g in uniq_groups:
        cal_idx = [i for i in range(n) if groups[i] != g]
        ev_idx = [i for i in range(n) if groups[i] == g]
        cal_ok = [int(is_correct[i]) for i in cal_idx]

        if signal_components is not None:
            cal_sig = {
                name: ([float(vals[i]) for i in cal_idx], float(w))
                for name, (vals, w) in signal_components.items()
            }
            ev_sig = {
                name: [float(vals[i]) for i in ev_idx]
                for name, (vals, _w) in signal_components.items()
            }
            cal_u, ev_u = inductive_composite_ranks(cal_sig, ev_sig)
        else:
            cal_u = [u_all[i] for i in cal_idx]
            ev_u = [u_all[i] for i in ev_idx]

        if smooth_ties:
            cal_nonconf_sorted = sorted(
                -math.inf if ok else -u for u, ok in zip(cal_u, cal_ok)
            )
            tau = 0.0  # unused in smooth branch
        else:
            cal = calibrate_conformal_abstention(cal_u, cal_ok, alpha=alpha)
            tau = float(cal["accept_if_uncertainty_lt"])
            cal_nonconf_sorted = []

        g_covs: List[float] = []
        g_acc_flags: List[float] = []
        for local_pos, idx in enumerate(ev_idx):
            u = float(ev_u[local_pos])
            ok = 1 if int(is_correct[idx]) else 0
            if smooth_ties:
                p_acc = _smooth_conformal_accept_prob(cal_nonconf_sorted, u, alpha)
            else:
                p_acc = 1.0 if u < tau else 0.0
            accepted += p_acc
            g_acc_flags.append(p_acc)
            if ok:
                accepted_correct += p_acc
                covered += 1.0
                g_covs.append(1.0)
            else:
                unreviewed_errors += p_acc
                covered += 1.0 - p_acc
                g_covs.append(1.0 - p_acc)
        per_group_cov[g] = g_covs
        per_group_acc_rate[g] = g_acc_flags

    return (
        per_group_cov,
        per_group_acc_rate,
        covered,
        accepted,
        accepted_correct,
        unreviewed_errors,
    )


def evaluate_group_conformal_abstention(
    *,
    groups: Sequence[Any],
    uncertainties: Optional[Sequence[float]] = None,
    is_correct: Sequence[int],
    n_classes: int = 4,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    smooth_ties: bool = False,
    signal_components: Optional[Mapping[str, Tuple[Sequence[float], float]]] = None,
) -> Dict[str, Any]:
    """Run strict Leave-One-Group-Out logit-free conformal abstention evaluation.

    For each held-out animal/video group ``g``, fits split-conformal abstention
    exclusively on ``groups != g`` (and when ``signal_components`` is supplied,
    fits inductive ECDF ranks strictly on the calibration split), then evaluates
    on ``g``. Setting ``smooth_ties=True`` evaluates Vovk (2005) analytical
    randomized tie-breaking in closed form.
    """
    n = len(groups)
    k_cls = max(2, int(n_classes))
    uniq_groups = sorted(set(groups), key=str)
    results: Dict[str, Any] = {}
    for alpha in alphas:
        a = float(alpha)
        (
            per_group_cov,
            per_group_acc_rate,
            covered,
            accepted,
            accepted_correct,
            unreviewed_errors,
        ) = _fold_conformal_outcomes(
            groups=groups,
            uncertainties=uncertainties,
            is_correct=is_correct,
            alpha=a,
            smooth_ties=bool(smooth_ties),
            signal_components=signal_components,
        )

        emp_cov = covered / float(n)
        acc_rate = accepted / float(n)
        abstain_rate = 1.0 - acc_rate
        avg_set_size = acc_rate * 1.0 + abstain_rate * float(k_cls)
        acc_on_accepted = (
            accepted_correct / float(accepted) if accepted > 1e-12 else None
        )
        _cov_mean, cov_lo, cov_hi = compute_cluster_bootstrap_ci(
            per_group_cov, n_resamples=3000, seed=42
        )
        _acc_mean, acc_lo, acc_hi = compute_cluster_bootstrap_ci(
            per_group_acc_rate, n_resamples=3000, seed=42
        )
        results[f"alpha_{a:.2f}"] = {
            "alpha": a,
            "smooth_ties": bool(smooth_ties),
            "target_coverage_pct": round(100.0 * (1.0 - a), 2),
            "empirical_coverage_pct": round(100.0 * emp_cov, 2),
            "empirical_coverage_cluster_ci95_pct": [
                round(100.0 * cov_lo, 2),
                round(100.0 * cov_hi, 2),
            ],
            "unreviewed_error_rate_pct": round(
                100.0 * (unreviewed_errors / float(n)), 2
            ),
            "auto_accept_rate_pct": round(100.0 * acc_rate, 2),
            "auto_accept_cluster_ci95_pct": [
                round(100.0 * acc_lo, 2),
                round(100.0 * acc_hi, 2),
            ],
            "human_review_rate_pct": round(100.0 * abstain_rate, 2),
            "accepted_accuracy_pct": (
                round(100.0 * acc_on_accepted, 2)
                if acc_on_accepted is not None
                else None
            ),
            "avg_set_size": round(avg_set_size, 3),
            "n_samples": n,
            "n_groups": len(uniq_groups),
        }
    return results


def evaluate_mondrian_conformal_abstention(
    *,
    strata: Sequence[Any],
    groups: Sequence[Any],
    uncertainties: Optional[Sequence[float]] = None,
    is_correct: Sequence[int],
    n_classes: int = 4,
    n_classes_by_stratum: Optional[Mapping[Any, int]] = None,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20),
    smooth_ties: bool = False,
    signal_components: Optional[Mapping[str, Tuple[Sequence[float], float]]] = None,
) -> Dict[str, Any]:
    """Run assay-stratified Mondrian Leave-One-Group-Out conformal abstention.

    Calibrates thresholds strictly within each stratum (e.g. each behavioral assay)
    so heterogeneous token-length distributions and base accuracies cannot induce
    cross-assay under-coverage in harder domains. Returns both ``per_stratum``
    and ``mondrian_pooled`` reports.
    """
    n = len(strata)
    if n != len(groups) or n != len(is_correct) or n == 0:
        raise ValueError(
            "strata, groups, and is_correct must be non-empty and equal length."
        )
    uniq_strata = sorted(set(strata), key=str)
    per_stratum: Dict[str, Dict[str, Any]] = {}
    stratum_indices: Dict[Any, List[int]] = {
        s: [i for i in range(n) if strata[i] == s] for s in uniq_strata
    }

    for s in uniq_strata:
        idxs = stratum_indices[s]
        s_groups = [groups[i] for i in idxs]
        s_ok = [is_correct[i] for i in idxs]
        s_u = [uncertainties[i] for i in idxs] if uncertainties is not None else None
        s_comp = (
            {
                name: ([vals[i] for i in idxs], w)
                for name, (vals, w) in signal_components.items()
            }
            if signal_components is not None
            else None
        )
        k_s = (
            int(n_classes_by_stratum[s])
            if n_classes_by_stratum and s in n_classes_by_stratum
            else int(n_classes)
        )
        per_stratum[str(s)] = evaluate_group_conformal_abstention(
            groups=s_groups,
            uncertainties=s_u,
            is_correct=s_ok,
            n_classes=k_s,
            alphas=alphas,
            smooth_ties=smooth_ties,
            signal_components=s_comp,
        )

    pooled_out: Dict[str, Any] = {}
    for alpha in alphas:
        a = float(alpha)
        key = f"alpha_{a:.2f}"
        all_group_cov: Dict[str, List[float]] = {}
        all_group_acc: Dict[str, List[float]] = {}
        tot_cov = 0.0
        tot_acc = 0.0
        tot_acc_ok = 0.0
        tot_unrev_err = 0.0
        tot_set_size = 0.0
        min_s_cov = 100.0
        max_under_cov = 0.0

        for s in uniq_strata:
            idxs = stratum_indices[s]
            s_groups = [groups[i] for i in idxs]
            s_ok = [is_correct[i] for i in idxs]
            s_u = (
                [uncertainties[i] for i in idxs] if uncertainties is not None else None
            )
            s_comp = (
                {
                    name: ([vals[i] for i in idxs], w)
                    for name, (vals, w) in signal_components.items()
                }
                if signal_components is not None
                else None
            )
            k_s = max(
                2,
                int(n_classes_by_stratum[s])
                if n_classes_by_stratum and s in n_classes_by_stratum
                else int(n_classes),
            )
            g_cov, g_acc, cov, acc, acc_ok, unrev_err = _fold_conformal_outcomes(
                groups=s_groups,
                uncertainties=s_u,
                is_correct=s_ok,
                alpha=a,
                smooth_ties=smooth_ties,
                signal_components=s_comp,
            )
            for g, vals in g_cov.items():
                all_group_cov[f"{s}::{g}"] = vals
            for g, vals in g_acc.items():
                all_group_acc[f"{s}::{g}"] = vals
            tot_cov += cov
            tot_acc += acc
            tot_acc_ok += acc_ok
            tot_unrev_err += unrev_err
            tot_set_size += acc * 1.0 + (len(idxs) - acc) * float(k_s)
            s_cov_pct = 100.0 * cov / float(len(idxs))
            min_s_cov = min(min_s_cov, s_cov_pct)
            max_under_cov = max(max_under_cov, 100.0 * (1.0 - a) - s_cov_pct)

        emp_cov = tot_cov / float(n)
        acc_rate = tot_acc / float(n)
        abstain_rate = 1.0 - acc_rate
        acc_on_acc = tot_acc_ok / float(tot_acc) if tot_acc > 1e-12 else None
        _cm, cov_lo, cov_hi = compute_cluster_bootstrap_ci(
            all_group_cov, n_resamples=3000, seed=42
        )
        _am, acc_lo, acc_hi = compute_cluster_bootstrap_ci(
            all_group_acc, n_resamples=3000, seed=42
        )
        pooled_out[key] = {
            "alpha": a,
            "smooth_ties": bool(smooth_ties),
            "target_coverage_pct": round(100.0 * (1.0 - a), 2),
            "empirical_coverage_pct": round(100.0 * emp_cov, 2),
            "empirical_coverage_cluster_ci95_pct": [
                round(100.0 * cov_lo, 2),
                round(100.0 * cov_hi, 2),
            ],
            "min_stratum_coverage_pct": round(min_s_cov, 2),
            "max_stratum_under_coverage_pp": round(max_under_cov, 2),
            "unreviewed_error_rate_pct": round(100.0 * (tot_unrev_err / float(n)), 2),
            "auto_accept_rate_pct": round(100.0 * acc_rate, 2),
            "auto_accept_cluster_ci95_pct": [
                round(100.0 * acc_lo, 2),
                round(100.0 * acc_hi, 2),
            ],
            "human_review_rate_pct": round(100.0 * abstain_rate, 2),
            "accepted_accuracy_pct": (
                round(100.0 * acc_on_acc, 2) if acc_on_acc is not None else None
            ),
            "avg_set_size": round(tot_set_size / float(n), 3),
            "n_samples": n,
            "n_groups": len(all_group_cov),
            "n_strata": len(uniq_strata),
        }

    return {
        "mondrian_pooled": pooled_out,
        "per_stratum": per_stratum,
    }


def round_half_up(value: float, decimals: int = 1) -> float:
    """Deterministic round-half-up (avoids Python banker's-rounding drift in tables/figures)."""
    val = float(value)
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"round_half_up requires a finite number, got {value!r}")
    q = Decimal(1) if decimals <= 0 else Decimal(f"1e-{int(decimals)}")
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def exact_mcnemar_test(
    correct_a: Sequence[int],
    correct_b: Sequence[int],
) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired binary correctness indicators.

    ``a_only_correct`` counts items where ``correct_a[i] == 1`` and ``correct_b[i] == 0``.
    ``b_only_correct`` counts items where ``correct_a[i] == 0`` and ``correct_b[i] == 1``.
    """
    n = len(correct_a)
    if len(correct_b) != n or n == 0:
        raise ValueError("correct_a and correct_b must be non-empty of equal length.")
    a_bin = [1 if bool(v) else 0 for v in correct_a]
    b_bin = [1 if bool(v) else 0 for v in correct_b]
    a_only = sum(1 for a, b in zip(a_bin, b_bin) if a == 1 and b == 0)
    b_only = sum(1 for a, b in zip(a_bin, b_bin) if a == 0 and b == 1)
    disc = a_only + b_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(disc, i) for i in range(k + 1)) / float(2**disc)
        p_val = min(1.0, 2.0 * tail)
    acc_a = 100.0 * sum(a_bin) / float(n)
    acc_b = 100.0 * sum(b_bin) / float(n)
    return {
        "n": n,
        "acc_a_pct": round(acc_a, 4),
        "acc_b_pct": round(acc_b, 4),
        "delta_a_minus_b_pp": round(acc_a - acc_b, 4),
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": disc,
        "p_value": round(p_val, 6),
    }


def compute_stratified_zscore_auroc(
    strata: Sequence[str],
    uncertainties: Sequence[float],
    is_correct: Sequence[int],
) -> Dict[str, Any]:
    """De-confound pooled error-detection AUROC via within-stratum z-scoring.

    Comparing raw pooled AUROC against within-stratum z-scored AUROC isolates
    cross-assay difficulty/token-scale confounding from true error ranking power.
    """
    n = len(strata)
    if not (n > 0 and len(uncertainties) == n and len(is_correct) == n):
        raise ValueError(
            "strata, uncertainties, and is_correct must be non-empty of equal length."
        )
    u_vals = _validate_no_nan(uncertainties, "uncertainties")
    err_bin = [0 if bool(c) else 1 for c in is_correct]
    raw_auroc = _auroc_mann_whitney(u_vals, err_bin)

    by_stratum: Dict[str, List[int]] = {}
    for idx, s in enumerate(strata):
        by_stratum.setdefault(str(s), []).append(idx)

    z_vals = [0.0] * n
    per_stratum: Dict[str, Optional[float]] = {}
    for s, idxs in by_stratum.items():
        vals = [u_vals[i] for i in idxs]
        errs = [err_bin[i] for i in idxs]
        s_auroc = _auroc_mann_whitney(vals, errs)
        per_stratum[s] = round(s_auroc, 4) if s_auroc is not None else None
        mu = sum(vals) / float(len(vals))
        var = sum((v - mu) ** 2 for v in vals) / float(len(vals))
        sd = math.sqrt(var)
        for i in idxs:
            z_vals[i] = (u_vals[i] - mu) / sd if sd > 1e-12 else 0.0

    z_auroc = _auroc_mann_whitney(z_vals, err_bin)
    confound_delta = (
        round(raw_auroc - z_auroc, 4)
        if raw_auroc is not None and z_auroc is not None
        else None
    )
    return {
        "n": n,
        "n_strata": len(by_stratum),
        "raw_pooled_auroc": round(raw_auroc, 4) if raw_auroc is not None else None,
        "within_stratum_zscore_auroc": (
            round(z_auroc, 4) if z_auroc is not None else None
        ),
        "confounding_delta_auroc": confound_delta,
        "per_stratum_auroc": per_stratum,
    }


def monte_carlo_active_review_pvalue(
    active_score: float,
    random_scores: Sequence[float],
) -> Dict[str, Any]:
    """One-sided Phipson-Smyth Monte Carlo p-value comparing active vs random review draws."""
    draws = _validate_no_nan(random_scores, "random_scores")
    if not draws:
        raise ValueError("random_scores must be non-empty.")
    act = float(active_score)
    if math.isnan(act):
        raise ValueError("active_score must not be NaN.")
    n_trials = len(draws)
    mean_r = sum(draws) / float(n_trials)
    sd_r = (
        math.sqrt(sum((x - mean_r) ** 2 for x in draws) / float(n_trials - 1))
        if n_trials > 1
        else 0.0
    )
    n_ge = sum(1 for x in draws if x >= act - 1e-12)
    n_beaten = sum(1 for x in draws if act > x + 1e-12)
    p_mc = float(1 + n_ge) / float(1 + n_trials)
    return {
        "active_score": round(act, 6),
        "random_mean": round(mean_r, 6),
        "random_sd": round(sd_r, 6),
        "delta_vs_random": round(act - mean_r, 6),
        "n_trials": n_trials,
        "n_beaten": n_beaten,
        "p_mc": round(p_mc, 6),
    }


__all__ = [
    "AgyVisionResult",
    "ResumableVLMTaskCache",
    "audit_uncertainty_signals",
    "calibrate_conformal_abstention",
    "combine_uncertainty_ranks",
    "compute_cluster_bootstrap_ci",
    "compute_stratified_zscore_auroc",
    "evaluate_group_conformal_abstention",
    "evaluate_mondrian_conformal_abstention",
    "exact_mcnemar_test",
    "extract_json_object",
    "holm_bonferroni_adjust",
    "inductive_composite_ranks",
    "inductive_rank_scores",
    "monte_carlo_active_review_pvalue",
    "paired_cluster_bootstrap_delta",
    "paired_cluster_sign_flip_p",
    "prepare_fullbleed_crop",
    "recommended_agy_timeout_s",
    "round_half_up",
    "run_agy_vision_json",
    "split_conformal_quantile",
    "wilson_ci",
]
