"""Lean first-party runtime helpers for Annolid's CountGD detector integration.

Generic checkpoint discovery, box sanitization, and dense-scene tiling are
implemented once in :mod:`annolid.detector.checkpoints`,
:mod:`annolid.detector.text_prompt`, and :mod:`annolid.detector.tiling` and
re-exported here for backward compatibility.

Dependency invariant:
    Uses only the Python standard library and NumPy at import time so detector
    helpers stay safe for lean ``annolid[gui]`` and frozen desktop bundles
    without importing ``torch``, ``transformers``, ``timm``, ``matplotlib``,
    or GUI modules.
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
import json
from pathlib import Path
import re
import threading
from typing import Any

import numpy as np

from annolid.detector.checkpoints import (
    GROUNDING_DINO_SPECIAL_TOKEN_IDS,
    bundled_bert_tokenizer_path,
    resolve_detector_checkpoint,
)
from annolid.detector.text_prompt import normalize_prompt_boxes
from annolid.detector.tiling import compute_tile_windows, offset_tile_candidates
from annolid.utils.bbox import normalized_xywh_to_xyxy

__all__ = [
    "BERT_BASE_UNCASED_CONFIG",
    "COUNTGD_AUTO_TILE_DENSITY_THRESHOLD",
    "COUNTGD_CHECKPOINT_FILENAME",
    "COUNTGD_CHECKPOINT_MD5",
    "COUNTGD_CHECKPOINT_URL",
    "COUNTGD_EXEMPLAR_TOKEN_ID",
    "COUNTGD_NUM_QUERIES",
    "COUNTGD_RELEASE_BASE_URL",
    "COUNTGD_SPECIAL_TOKEN_IDS",
    "DEFAULT_CONF_THRESH",
    "compute_countgd_resize_size",
    "compute_tile_windows",
    "filter_and_score_countgd_outputs",
    "load_countgd_config",
    "normalize_exemplar_boxes",
    "offset_tile_candidates",
    "resolve_countgd_bert_source",
    "resolve_countgd_checkpoint_path",
    "select_countgd_token_indices",
]

DEFAULT_CONF_THRESH = 0.23
COUNTGD_RELEASE_BASE_URL = (
    "https://github.com/healthonrails/annolid/releases/download/v1.2.0"
)
COUNTGD_CHECKPOINT_FILENAME = "checkpoint_best_regular.pth"
COUNTGD_CHECKPOINT_URL = f"{COUNTGD_RELEASE_BASE_URL}/{COUNTGD_CHECKPOINT_FILENAME}"
COUNTGD_CHECKPOINT_MD5 = "1492bfdd161ac1de471d0aafb32b174d"

COUNTGD_SPECIAL_TOKEN_IDS: frozenset[int] = GROUNDING_DINO_SPECIAL_TOKEN_IDS
COUNTGD_EXEMPLAR_TOKEN_ID = 1008
COUNTGD_NUM_QUERIES = 900
COUNTGD_AUTO_TILE_DENSITY_THRESHOLD = 700

# Backward-compatible alias for generic prompt box normalization.
normalize_exemplar_boxes = normalize_prompt_boxes

# Canonical HuggingFace bert-base-uncased architecture configuration.
# CountGD checkpoints already bundle all 199 BERT weight tensors, so building
# BertModel from this config + bundled tokenizer JSON works 100% offline in
# pip wheels and frozen desktop bundles without downloading model.safetensors.
BERT_BASE_UNCASED_CONFIG: dict[str, Any] = {
    "architectures": ["BertModel"],
    "attention_probs_dropout_prob": 0.1,
    "classifier_dropout": None,
    "gradient_checkpointing": False,
    "hidden_act": "gelu",
    "hidden_dropout_prob": 0.1,
    "hidden_size": 768,
    "initializer_range": 0.02,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-12,
    "max_position_embeddings": 512,
    "model_type": "bert",
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "pad_token_id": 0,
    "position_embedding_type": "absolute",
    "type_vocab_size": 2,
    "use_cache": True,
    "vocab_size": 30522,
}

_PUNCT_EDGE_RE = re.compile(r"^[\s.,;:!?\"'()\[\]{}]+|[\s.,;:!?\"'()\[\]{}]+$")


def _normalize_word_token(word: str) -> str:
    return _PUNCT_EDGE_RE.sub("", str(word or "").strip().casefold())


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _parse_python_literal_config(
    path: Path,
    *,
    _seen: set[Path] | None = None,
) -> dict[str, Any]:
    """Safely parse top-level literal assignments from a CountGD ``.py`` config."""
    resolved = path.resolve()
    seen = set(_seen) if _seen is not None else set()
    if resolved in seen:
        raise ValueError(f"Cyclic CountGD _base_ config reference: {resolved}")
    seen.add(resolved)

    source = resolved.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(resolved))
    parsed: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = ast.literal_eval(node.value)
            for target in node.targets:
                if isinstance(target, ast.Name) and not target.id.startswith("_"):
                    parsed[target.id] = value
                elif isinstance(target, ast.Name) and target.id == "_base_":
                    parsed["_base_"] = value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name) and (
                not node.target.id.startswith("_") or node.target.id == "_base_"
            ):
                parsed[node.target.id] = ast.literal_eval(node.value)

    base_spec = parsed.pop("_base_", None)
    if not base_spec:
        return parsed

    merged: dict[str, Any] = {}
    base_list = [base_spec] if isinstance(base_spec, str) else list(base_spec)
    for rel_base in base_list:
        base_path = (resolved.parent / str(rel_base)).resolve()
        merged.update(_load_countgd_config_impl(base_path, _seen=seen))
    merged.update(parsed)
    return merged


def _load_countgd_config_impl(
    config_path: str | Path,
    *,
    _seen: set[Path] | None = None,
) -> dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"CountGD config file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"CountGD JSON config must be a mapping: {path}")
        return dict(loaded)
    if suffix in {".yaml", ".yml"}:
        import yaml

        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"CountGD YAML config must be a mapping: {path}")
        return dict(loaded)
    return _parse_python_literal_config(path, _seen=_seen)


def load_countgd_config(config_path: str | Path) -> dict[str, Any]:
    """Load a CountGD ``.py``, ``.json``, or ``.yaml`` config with zero optional deps."""
    return _load_countgd_config_impl(config_path)


def resolve_countgd_checkpoint_path(
    model_path: str | Path | None,
    *,
    countgd_dir: str | Path,
    download_url: str = COUNTGD_CHECKPOINT_URL,
    md5: str | None = COUNTGD_CHECKPOINT_MD5,
    stop_event: threading.Event | None = None,
) -> str:
    """Resolve an existing CountGD checkpoint via the shared detector checkpoint resolver."""
    base_dir = Path(countgd_dir).resolve()
    return resolve_detector_checkpoint(
        model_path,
        default_filename=COUNTGD_CHECKPOINT_FILENAME,
        download_url=download_url,
        cache_subdir="countgd",
        local_dirs=(base_dir, base_dir / "checkpoints"),
        model_zoo_id="countgd_dense_counting",
        md5=md5,
        stop_event=stop_event,
        detector_name="CountGD",
    )


def resolve_countgd_bert_source(countgd_dir: str | Path) -> str:
    """Resolve an offline-capable BERT tokenizer/config source for CountGD."""
    base_dir = Path(countgd_dir).resolve()
    local_bert_dir = base_dir / "checkpoints" / "bert-base-uncased"
    has_config = _is_nonempty_file(local_bert_dir / "config.json")
    has_tokenizer = _is_nonempty_file(
        local_bert_dir / "tokenizer.json"
    ) or _is_nonempty_file(local_bert_dir / "vocab.txt")
    if has_config and has_tokenizer:
        return str(local_bert_dir)

    bundled_tokenizer = bundled_bert_tokenizer_path("bert-base-uncased")
    if _is_nonempty_file(bundled_tokenizer):
        return str(bundled_tokenizer)

    return "bert-base-uncased"


def select_countgd_token_indices(
    *,
    text_prompt: str,
    word_ids: Sequence[int | None] | None,
    input_ids: Sequence[int] | None = None,
    keywords: str = "",
    has_exemplars: bool = False,
) -> list[int]:
    """Select active logit token column indices for CountGD postprocessing.

    Correctly accounts for visual exemplar ``*`` tokens (token id ``1008``)
    inserted into ``input_ids`` by CountGD's ``add_exemplar_tokens`` (which are
    not reflected in ``BatchEncoding[0].word_ids``), handles visual-only
    exemplar queries, and performs case-insensitive punctuation-tolerant keyword
    matching.
    """
    ids_list = [int(v) for v in input_ids] if input_ids is not None else None
    word_id_list = list(word_ids) if word_ids is not None else []
    cleaned_keywords = str(keywords or "").strip()

    if cleaned_keywords:
        raw_words = [w for w in str(text_prompt or "").split() if w.strip()]
        norm_words = [_normalize_word_token(w) for w in raw_words]
        keyword_list = [kw.strip() for kw in cleaned_keywords.split(",") if kw.strip()]
        word_inds: list[int] = []
        for keyword in keyword_list:
            norm_kw = _normalize_word_token(keyword)
            start_idx = 0 if not word_inds else word_inds[-1] + 1
            matched_idx: int | None = None
            for pos in range(start_idx, len(raw_words)):
                if raw_words[pos] == keyword or (
                    norm_kw and norm_words[pos] == norm_kw
                ):
                    matched_idx = pos
                    break
            if matched_idx is None:
                raise ValueError(
                    f"Keyword '{keyword}' not found in input text: '{text_prompt}'"
                )
            word_inds.append(matched_idx)

        matched_positions = [
            idx for idx, wid in enumerate(word_id_list) if wid in word_inds
        ]
        if ids_list is not None and COUNTGD_EXEMPLAR_TOKEN_ID in ids_list:
            first_exemp = ids_list.index(COUNTGD_EXEMPLAR_TOKEN_ID)
            exemp_count = sum(1 for tid in ids_list if tid == COUNTGD_EXEMPLAR_TOKEN_ID)
            matched_positions = [
                pos + exemp_count if pos >= first_exemp else pos
                for pos in matched_positions
            ]
        return matched_positions

    cleaned_text = str(text_prompt or "").strip()
    if not cleaned_text and has_exemplars:
        if ids_list is not None:
            exemp_indices = [
                idx
                for idx, tid in enumerate(ids_list)
                if tid == COUNTGD_EXEMPLAR_TOKEN_ID
            ]
            if exemp_indices:
                return exemp_indices
            non_special = [
                idx
                for idx, tid in enumerate(ids_list)
                if tid not in COUNTGD_SPECIAL_TOKEN_IDS
            ]
            if non_special:
                return non_special
            return list(range(len(ids_list)))
        return list(range(len(word_id_list)))

    if ids_list is not None and len(ids_list) > 0:
        active = [
            idx
            for idx, tid in enumerate(ids_list)
            if tid not in COUNTGD_SPECIAL_TOKEN_IDS
        ]
        if active:
            return active
        return list(range(len(ids_list)))

    non_none = [idx for idx, wid in enumerate(word_id_list) if wid is not None]
    if non_none:
        return non_none
    return list(range(len(word_id_list)))


def filter_and_score_countgd_outputs(
    pred_logits_sigmoid: np.ndarray,
    pred_boxes_cxcywh: np.ndarray,
    *,
    image_width: int,
    image_height: int,
    token_indices: Sequence[int],
    confidence_threshold: float = DEFAULT_CONF_THRESH,
    require_all_tokens: bool = False,
) -> tuple[list[list[int]], list[float]]:
    """Threshold CountGD sigmoid logits and return score-sorted pixel boxes & scores."""
    logits = np.asarray(pred_logits_sigmoid, dtype=np.float32)
    boxes = np.asarray(pred_boxes_cxcywh, dtype=np.float32)
    if logits.ndim != 2 or boxes.ndim != 2 or logits.shape[0] == 0:
        return [], []

    valid_cols = [int(i) for i in token_indices if 0 <= int(i) < logits.shape[1]]
    if not valid_cols:
        return [], []

    selected = logits[:, valid_cols]
    thresh = float(confidence_threshold)
    if require_all_tokens:
        scores = selected.min(axis=-1)
        keep_mask = np.all(selected > thresh, axis=-1)
    else:
        scores = selected.max(axis=-1)
        keep_mask = scores > thresh

    kept_indices = np.flatnonzero(keep_mask)
    if kept_indices.size == 0:
        return [], []

    kept_scores = scores[kept_indices]
    kept_boxes_cxcywh = boxes[kept_indices]

    order = np.lexsort((kept_indices, -kept_scores))
    sorted_scores = [float(kept_scores[i]) for i in order]
    sorted_cxcywh = kept_boxes_cxcywh[order]

    xyxy = normalized_xywh_to_xyxy(sorted_cxcywh, image_height, image_width, clip=True)
    pixel_boxes = [[int(v) for v in row] for row in xyxy.tolist()]
    return pixel_boxes, sorted_scores


def compute_countgd_resize_size(
    width: int,
    height: int,
    *,
    size: int = 800,
    max_size: int = 1333,
) -> tuple[int, int]:
    """Return ``(out_height, out_width)`` matching CountGD's aspect-preserving resize."""
    w = int(width)
    h = int(height)
    target_size = int(size)
    if max_size is not None and w > 0 and h > 0:
        min_orig = float(min(w, h))
        max_orig = float(max(w, h))
        if (max_orig / min_orig) * target_size > float(max_size):
            target_size = int(round(float(max_size) * min_orig / max_orig))
    if (w <= h and w == target_size) or (h <= w and h == target_size):
        return (h, w)
    if w < h:
        ow = target_size
        oh = int(target_size * h / w)
    else:
        oh = target_size
        ow = int(target_size * w / h)
    return (max(1, oh), max(1, ow))
