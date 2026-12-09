"""Pure ONNX Runtime adapter for LlamaIndex OCRia-nano-1.

Implements the verified ``llamaindex/OCRia-nano-1`` (v1.0.0) local CPU OCR
pipeline directly on ONNX Runtime + OpenCV + NumPy without requiring PyTorch,
Rust toolchains, or external OCR daemons:

- ``det.onnx`` (+ ``det.meta.json``): depthwise-separable text-line detector
  with kernel unclipping (``SHRINK = 0.3``), collinear line merging, adaptive
  two-pass small-print detection, faint short-token recovery, and optional
  dense large-page tiling.
- ``router.onnx``: script router (``latin``, ``cjk``, ``rtl``, ``world``) and
  upside-down page orientation detector.
- ``rec_{latin,cjk,rtl,world}.onnx`` (+ ``.charset.json`` / ``.meta.json``):
  int8 CTC line recognizers with in-graph greedy decoding, per-word bounding
  boxes, low-confidence script rescue, homoglyph folding, and junk filtering.

Algorithmic details mirror the Apache-2.0 reference implementation in
``run-llama/liteparse`` (``crates/liteparse/src/ocr/ocria/``). Model weights
are licensed under the ``OCRia-nano-1`` OpenRAIL-M license from LlamaIndex.

ONNX Runtime is imported lazily inside runtime methods so lean ``annolid[gui]``
installs import this module cleanly without optional extras.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from annolid.core.models.adapters.ocria_postprocess import (
    _ADAPTIVE_MAX_SIDE as _ADAPTIVE_MAX_SIDE,
    _ADAPTIVE_MIN_COVER as _ADAPTIVE_MIN_COVER,
    _ADAPTIVE_MIN_GAIN as _ADAPTIVE_MIN_GAIN,
    _ADAPTIVE_MIN_H as _ADAPTIVE_MIN_H,
    _ADAPTIVE_MIN_TEXT_H as _ADAPTIVE_MIN_TEXT_H,
    _ADAPTIVE_QUANTILE as _ADAPTIVE_QUANTILE,
    _ADAPTIVE_TARGET_H as _ADAPTIVE_TARGET_H,
    _CYR_FROM as _CYR_FROM,
    _CYR_MAP as _CYR_MAP,
    _CYR_TO as _CYR_TO,
    _DET_DEFAULT_MERGE as _DET_DEFAULT_MERGE,
    _DET_DEFAULT_THRESH as _DET_DEFAULT_THRESH,
    _DET_MIN_SCORE as _DET_MIN_SCORE,
    _DIGIT_ZEROS as _DIGIT_ZEROS,
    _DISPLAY_RATIO as _DISPLAY_RATIO,
    _FAINT_CONF as _FAINT_CONF,
    _FAINT_MAX as _FAINT_MAX,
    _FAINT_THRESH as _FAINT_THRESH,
    _HOMO_EXTRA_FROM as _HOMO_EXTRA_FROM,
    _HOMO_EXTRA_TO as _HOMO_EXTRA_TO,
    _HOMO_FROM as _HOMO_FROM,
    _HOMO_MAP as _HOMO_MAP,
    _HOMO_TO as _HOMO_TO,
    _LARGE_PIECE_H as _LARGE_PIECE_H,
    _RTL_BRACKET_MIRROR as _RTL_BRACKET_MIRROR,
    _SHRINK as _SHRINK,
    _TILE_LARGE_LINE as _TILE_LARGE_LINE,
    _TILE_MAX_MEDIAN_H as _TILE_MAX_MEDIAN_H,
    _TILE_MIN_BOXES as _TILE_MIN_BOXES,
    _TILE_MIN_TEXT_COVER as _TILE_MIN_TEXT_COVER,
    _cut_text as _cut_text,
    _dedup_tiled as _dedup_tiled,
    _is_latin_letter as _is_latin_letter,
    _is_rtl_char as _is_rtl_char,
    _latin_letters as _latin_letters,
    _latin_lookalike as _latin_lookalike,
    _long_lines as _long_lines,
    _looks_sideways as _looks_sideways,
    _merge_scales as _merge_scales,
    _mostly_tall as _mostly_tall,
    _otsu_threshold as _otsu_threshold,
    _rule_columns as _rule_columns,
    _script_chars as _script_chars,
    _softmax_rows as _softmax_rows,
    _sort_reading_quads as _sort_reading_quads,
    _trigrams as _trigrams,
    _visual_to_logical_rtl as _visual_to_logical_rtl,
    _word_boxes as _word_boxes,
    build_ocr_line,
    clean_latin,
    compute_adaptive_side,
    decode_ctc_sequence,
    extract_detector_boxes,
    extract_faint_boxes,
    is_dense_large_page,
    is_junk,
    is_short_token,
    merge_collinear,
    split_gutters,
)
from annolid.core.models.adapters.ocria_preprocess import (
    _REC_BATCH as _REC_BATCH,
    _REC_BUCKET_W as _REC_BUCKET_W,
    _REC_H as _REC_H,
    _REC_MAX_W as _REC_MAX_W,
    _REC_STRIDE_DEFAULT as _REC_STRIDE_DEFAULT,
    _ROUTER_BATCH as _ROUTER_BATCH,
    _ROUTER_W as _ROUTER_W,
    _TILE_OVERLAP as _TILE_OVERLAP,
    _TILE_SIZE as _TILE_SIZE,
    _crop_quad as _crop_quad,
    _crop_quad_rotated_tall as _crop_quad_rotated_tall,
    _inside_quad_extent as _inside_quad_extent,
    _prep_line_gray as _prep_line_gray,
    _quad_center as _quad_center,
    _quad_crop_size as _quad_crop_size,
    _quad_extent as _quad_extent,
    _quad_height as _quad_height,
    _reading_frame as _reading_frame,
    _tile_core as _tile_core,
    _tile_starts as _tile_starts,
    crop_image_roi,
    ensure_rgb_uint8,
    order_quad,
    pad_recognizer_batch,
    prep_router_crop,
    prepare_detector_input,
)
from annolid.domain.ocr import (
    OCRIA_NANO_MODEL_ID,
    OCRIA_NANO_REVISION,
    OCRIA_SCRIPT_GROUPS,
    OCRLine,
    OCROptions,
    OCRPageResult,
    OCRWord as OCRWord,
    format_layout_as_markdown,
    format_lines_as_markdown,
    format_lines_as_text,
)
from annolid.utils.model_assets import (
    _http_chunked_download,
    pretrained_models_dir,
    sha256sum,
)

OCRIA_MODEL_DIR_ENV = "ANNOLID_OCRIA_MODEL_DIR"
OCRIA_MODEL_BASE_URL = (
    f"https://huggingface.co/{OCRIA_NANO_MODEL_ID}/resolve/{OCRIA_NANO_REVISION}"
)

ProgressCallback = Callable[[int, int | None, str], None]

DETECTOR_FILE = "det.onnx"
DETECTOR_META_FILE = "det.meta.json"
ROUTER_FILE = "router.onnx"

_SIDEWAYS_RETRY_MAX_CONF = 0.56
_SIDEWAYS_RETRY_MIN_BOXES = 4
_SIDEWAYS_RETRY_MAX_LONG_SHARE = 0.45
_SIDEWAYS_RETRY_MARGIN = 0.15


@dataclass(frozen=True)
class PinnedOcriaArtifact:
    """One pinned file in the ``llamaindex/OCRia-nano-1`` release manifest."""

    name: str
    size: int
    sha256: str
    group: str  # "core", "latin", "cjk", "rtl", "world", or "layout"

    @property
    def url(self) -> str:
        return f"{OCRIA_MODEL_BASE_URL}/{self.name}"


# Verified v1.0.0 artifact manifest matching llamaindex/OCRia-nano-1.
OCRIA_NANO_OCR_ARTIFACTS: tuple[PinnedOcriaArtifact, ...] = (
    PinnedOcriaArtifact(
        name="det.onnx",
        size=347580,
        sha256="70ea641d74c4d7d3acb734002cc1507350d8350ad44aeedc6f8ac6017dbcff7a",
        group="core",
    ),
    PinnedOcriaArtifact(
        name="det.meta.json",
        size=17,
        sha256="ada6b3c5de0800eb43fa81dbec714d47cd2a712a22952ef23cf38c805b27350e",
        group="core",
    ),
    PinnedOcriaArtifact(
        name="router.onnx",
        size=159029,
        sha256="daccb2e3ce3891b7cb95037ada3861e05fd288d7678d2a1e662d9483e04dd361",
        group="core",
    ),
    PinnedOcriaArtifact(
        name="rec_latin.onnx",
        size=943530,
        sha256="7ac8f6815b4b127f244c14f86c51f65224c82e022c1ee71f867f2be955be4da4",
        group="latin",
    ),
    PinnedOcriaArtifact(
        name="rec_latin.charset.json",
        size=4933,
        sha256="d386eea5691a4f3d9e40f48a3979cf859caf626c3ec43214c7911a713e1f4ed0",
        group="latin",
    ),
    PinnedOcriaArtifact(
        name="rec_cjk.onnx",
        size=5077778,
        sha256="ad7154b54a549dbfead48dd49142bcc76ee168cb0cd874f6efacab543f0b9262",
        group="cjk",
    ),
    PinnedOcriaArtifact(
        name="rec_cjk.charset.json",
        size=43274,
        sha256="0e48eca81c1c0afa5a3e081fdf5fcbdc669e746e7e0a7f264e85ac76c496035b",
        group="cjk",
    ),
    PinnedOcriaArtifact(
        name="rec_rtl.onnx",
        size=2842451,
        sha256="9ccee36bb07b81ef310c6b50e707adabe8c6b92caea61105213686ea8977f4cf",
        group="rtl",
    ),
    PinnedOcriaArtifact(
        name="rec_rtl.charset.json",
        size=1876,
        sha256="8ad9b8f6c1bdc17b42a2351948e84a73c487f5bed7f783bc5e8474efad126a80",
        group="rtl",
    ),
    PinnedOcriaArtifact(
        name="rec_rtl.meta.json",
        size=20,
        sha256="31fd2893cc4d48ec50b4b21a1f113f527ae9a4ac1b3ea395b0cc5969f56d46b5",
        group="rtl",
    ),
    PinnedOcriaArtifact(
        name="rec_world.onnx",
        size=3913987,
        sha256="c57d01a945d741886d356bdedc636f0572d0810c6a7c2f26dbb9ce0466b92220",
        group="world",
    ),
    PinnedOcriaArtifact(
        name="rec_world.charset.json",
        size=11602,
        sha256="ebfd39142cec3f267eda2b81b42966ac9b0f73841a52285770f4db40a016d689",
        group="world",
    ),
)

OCRIA_NANO_LAYOUT_ARTIFACTS: tuple[PinnedOcriaArtifact, ...] = (
    PinnedOcriaArtifact(
        name="tablenet.onnx",
        size=17182635,
        sha256="3b913866067d6e43f73a4e4c9c1eace955b7959447043cc39ea1d30e4c552a95",
        group="layout",
    ),
    PinnedOcriaArtifact(
        name="tablenet.bin",
        size=17084482,
        sha256="27b5f3ff2d6842d397a21954026b1e6411e8b35085b0b32c616e67e33852d1b4",
        group="layout",
    ),
)

_ARTIFACT_BY_NAME: dict[str, PinnedOcriaArtifact] = {
    art.name: art for art in (*OCRIA_NANO_OCR_ARTIFACTS, *OCRIA_NANO_LAYOUT_ARTIFACTS)
}


def artifacts_for_scripts(
    scripts: Sequence[str] = OCRIA_SCRIPT_GROUPS,
    *,
    include_layout: bool = False,
) -> tuple[PinnedOcriaArtifact, ...]:
    """Return pinned OCRia-nano-1 files needed for the requested script groups."""
    selected = {"core", "latin"}
    for raw in scripts:
        key = str(raw or "").strip().lower()
        if key in OCRIA_SCRIPT_GROUPS:
            selected.add(key)
    out = [art for art in OCRIA_NANO_OCR_ARTIFACTS if art.group in selected]
    if include_layout:
        # Native ONNX LayoutNet only needs tablenet.onnx (skip duplicate Rust tablenet.bin).
        out.extend(
            art for art in OCRIA_NANO_LAYOUT_ARTIFACTS if art.name == "tablenet.onnx"
        )
    return tuple(out)


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def default_ocria_model_dir(model_dir: str | Path | None = None) -> Path:
    """Resolve the local directory storing OCRia-nano-1 ONNX weights."""
    if model_dir is not None and str(model_dir).strip():
        return Path(model_dir).expanduser()
    env_dir = str(os.environ.get(OCRIA_MODEL_DIR_ENV, "") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    annolid_dir = pretrained_models_dir() / "ocria_nano_1"
    if _safe_is_file(annolid_dir / DETECTOR_FILE):
        return annolid_dir
    # Reuse an existing LiteParse cache if present to avoid duplicate downloads.
    liteparse_env = str(os.environ.get("LITEPARSE_MODEL_DIR", "") or "").strip()
    candidates: list[Path] = []
    if liteparse_env:
        candidates.append(Path(liteparse_env).expanduser() / "ocria-nano")
    if os.name == "nt":
        local_app = str(os.environ.get("LOCALAPPDATA", "") or "").strip()
        if local_app:
            candidates.append(Path(local_app) / "liteparse" / "models" / "ocria-nano")
    else:
        candidates.append(
            Path.home() / ".cache" / "liteparse" / "models" / "ocria-nano"
        )
    for cand in candidates:
        if _safe_is_file(cand / DETECTOR_FILE) and _safe_is_file(
            cand / "rec_latin.onnx"
        ):
            return cand
    return annolid_dir


def inspect_ocria_model_dir(
    model_dir: str | Path | None = None,
    *,
    scripts: Sequence[str] = OCRIA_SCRIPT_GROUPS,
    include_layout: bool = False,
    verify_checksums: bool = False,
) -> dict[str, Any]:
    """Inspect installed OCRia-nano-1 artifacts in ``model_dir``."""
    target_dir = default_ocria_model_dir(model_dir)
    wanted = artifacts_for_scripts(scripts, include_layout=include_layout)
    present: list[dict[str, Any]] = []
    missing: list[str] = []
    mismatched: list[str] = []
    installed_scripts: list[str] = []

    for art in wanted:
        path = target_dir / art.name
        if not path.is_file():
            missing.append(art.name)
            continue
        size = path.stat().st_size
        checksum_ok: bool | None = None
        if verify_checksums:
            digest = sha256sum(path)
            checksum_ok = hmac.compare_digest(digest.lower(), art.sha256.lower()) and (
                size == art.size
            )
            if not checksum_ok:
                mismatched.append(art.name)
        present.append(
            {
                "name": art.name,
                "group": art.group,
                "size": size,
                "expected_size": art.size,
                "verified": checksum_ok,
            }
        )

    for grp in OCRIA_SCRIPT_GROUPS:
        if (target_dir / f"rec_{grp}.onnx").is_file() and (
            target_dir / f"rec_{grp}.charset.json"
        ).is_file():
            installed_scripts.append(grp)

    layout_path = target_dir / "tablenet.onnx"
    layout_ready = layout_path.is_file() and "tablenet.onnx" not in mismatched
    core_ready = (
        (target_dir / DETECTOR_FILE).is_file()
        and (target_dir / ROUTER_FILE).is_file()
        and "latin" in installed_scripts
    )
    return {
        "model_id": OCRIA_NANO_MODEL_ID,
        "revision": OCRIA_NANO_REVISION,
        "model_dir": str(target_dir),
        "ready": bool(core_ready and not mismatched),
        "layout_ready": bool(layout_ready),
        "all_requested_installed": bool(not missing and not mismatched),
        "installed_scripts": installed_scripts,
        "present_files": present,
        "missing_files": missing,
        "mismatched_files": mismatched,
        "total_expected_bytes": sum(art.size for art in wanted),
        "installed_bytes": sum(int(item["size"]) for item in present),
    }


def download_ocria_models(
    model_dir: str | Path | None = None,
    *,
    scripts: Sequence[str] = OCRIA_SCRIPT_GROUPS,
    include_layout: bool = False,
    force: bool = False,
    verify_checksums: bool = True,
    progress_callback: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Download and SHA-256 verify OCRia-nano-1 ONNX artifacts."""
    target_dir = (
        Path(model_dir).expanduser()
        if model_dir is not None and str(model_dir).strip()
        else (
            Path(os.environ[OCRIA_MODEL_DIR_ENV]).expanduser()
            if str(os.environ.get(OCRIA_MODEL_DIR_ENV, "") or "").strip()
            else pretrained_models_dir() / "ocria_nano_1"
        )
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    wanted = artifacts_for_scripts(scripts, include_layout=include_layout)
    downloaded: list[str] = []
    reused: list[str] = []
    total = len(wanted)

    for idx, art in enumerate(wanted, start=1):
        dest = target_dir / art.name
        needs_download = force or not dest.is_file()
        if not needs_download and verify_checksums:
            if dest.stat().st_size != art.size or not hmac.compare_digest(
                sha256sum(dest).lower(), art.sha256.lower()
            ):
                needs_download = True
        if not needs_download:
            reused.append(art.name)
            if progress_callback is not None:
                progress_callback(idx, total, f"Verified cached {art.name}")
            continue

        if progress_callback is not None:
            progress_callback(
                idx, total, f"Downloading {art.name} ({art.size / 1e6:.2f} MB)..."
            )
        _http_chunked_download(art.url, dest)
        if verify_checksums:
            actual_size = dest.stat().st_size
            actual_sha = sha256sum(dest).lower()
            if actual_size != art.size or not hmac.compare_digest(
                actual_sha, art.sha256.lower()
            ):
                dest.unlink(missing_ok=True)
                raise ValueError(
                    f"Checksum mismatch for {art.name}: got size={actual_size} "
                    f"sha256={actual_sha[:16]}..., expected size={art.size} "
                    f"sha256={art.sha256[:16]}..."
                )
        downloaded.append(art.name)

    status = inspect_ocria_model_dir(
        target_dir,
        scripts=scripts,
        include_layout=include_layout,
        verify_checksums=verify_checksums,
    )
    status["downloaded_files"] = downloaded
    status["reused_files"] = reused
    return status


# ---------------------------------------------------------------------------
# Lazy ONNX Runtime session helper
# ---------------------------------------------------------------------------


def _import_onnxruntime() -> Any:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "ONNX Runtime is required to run OCRia-nano-1. "
            'Install it with `pip install "annolid[onnx]"` (or `pip install onnxruntime`).'
        ) from exc
    return ort


def _create_ort_session(model_path: Path, *, threads: int = 0) -> Any:
    ort = _import_onnxruntime()
    opts = ort.SessionOptions()
    if int(threads or 0) > 0:
        opts.intra_op_num_threads = int(threads)
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Suppress verbose ORT startup chatter where supported.
    if hasattr(opts, "log_severity_level"):
        opts.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


# ---------------------------------------------------------------------------
# Component wrappers (Detector, Router, Recognizer)
# ---------------------------------------------------------------------------


class _OcriaDetector:
    def __init__(
        self,
        session: Any,
        *,
        long_side: int = 1600,
        thresh: float = _DET_DEFAULT_THRESH,
        merge: float = _DET_DEFAULT_MERGE,
        adaptive: bool = True,
        faint: bool = True,
    ) -> None:
        self.session = session
        self.long_side = max(64, int(long_side))
        self.thresh = float(thresh)
        self.min_score = _DET_MIN_SCORE
        self.merge = float(merge)
        self.adaptive = bool(adaptive)
        self.faint = bool(faint)

    def _run_prob(
        self, img_rgb: np.ndarray, long_side: int
    ) -> tuple[np.ndarray, float, float, float, float]:
        x, s, sx, sy, h = prepare_detector_input(img_rgb, long_side)
        (prob,) = self.session.run(["prob"], {"x": x})
        prob_arr = np.asarray(prob, dtype=np.float32)
        if prob_arr.ndim == 4:
            prob_2d = prob_arr[0, 0]
        elif prob_arr.ndim == 3:
            prob_2d = prob_arr[0]
        else:
            prob_2d = prob_arr
        stride = float(h) / float(max(1, prob_2d.shape[0]))
        return prob_2d, s, sx, sy, stride

    def detect_at(
        self, img_rgb: np.ndarray, long_side: int
    ) -> tuple[list[np.ndarray], float, list[np.ndarray]]:
        big_h, big_w = img_rgb.shape[:2]
        prob_2d, s, sx, sy, stride = self._run_prob(img_rgb, long_side)
        boxes, mask = extract_detector_boxes(
            prob_2d,
            thresh=self.thresh,
            min_score=self.min_score,
            merge=self.merge,
            stride=stride,
            sx=sx,
            sy=sy,
            img_w=big_w,
            img_h=big_h,
        )
        faint_quads: list[np.ndarray] = []
        if self.faint and boxes:
            faint_quads = self._faint_boxes(
                prob_2d, mask, stride, sx, sy, boxes, big_w, big_h
            )
        return boxes, s, faint_quads

    def _faint_boxes(
        self,
        prob_2d: np.ndarray,
        mask: np.ndarray,
        stride: float,
        sx: float,
        sy: float,
        boxes: Sequence[np.ndarray],
        img_w: int,
        img_h: int,
    ) -> list[np.ndarray]:
        return extract_faint_boxes(prob_2d, mask, stride, sx, sy, boxes, img_w, img_h)

    def _adaptive_side(
        self, boxes: Sequence[np.ndarray], scale: float, img_rgb: np.ndarray
    ) -> tuple[int, float] | None:
        if not self.adaptive:
            return None
        return compute_adaptive_side(
            boxes, scale, img_rgb.shape, long_side=self.long_side
        )

    def first_pass(
        self, img_rgb: np.ndarray
    ) -> tuple[list[np.ndarray], float, list[np.ndarray]]:
        return self.detect_at(img_rgb, self.long_side)

    def detect_with_faint_from(
        self,
        img_rgb: np.ndarray,
        first: tuple[list[np.ndarray], float, list[np.ndarray]],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        boxes, scale, faint = first
        adaptive_spec = self._adaptive_side(boxes, scale, img_rgb)
        if adaptive_spec is None:
            return boxes, faint
        side, small_h = adaptive_spec
        fine, _, fine_faint = self.detect_at(img_rgb, side)
        merged = _sort_reading_quads(
            _merge_scales(boxes, fine, _DISPLAY_RATIO * small_h)
        )
        kept_faint = [
            fq
            for fq in fine_faint
            if not any(_inside_quad_extent(q, _quad_center(fq)) for q in merged)
        ]
        return merged, kept_faint

    def detect(self, img_rgb: np.ndarray) -> list[np.ndarray]:
        return self.detect_with_faint_from(img_rgb, self.first_pass(img_rgb))[0]

    def detect_coarse(self, img_rgb: np.ndarray) -> list[np.ndarray]:
        return self.detect_at(img_rgb, self.long_side)[0]

    def dense_large_page(
        self,
        img_rgb: np.ndarray,
        first: tuple[list[np.ndarray], float, list[np.ndarray]],
    ) -> bool:
        if not self.adaptive:
            return False
        boxes, scale, _ = first
        return is_dense_large_page(boxes, scale, img_rgb.shape)


class _OcriaRouter:
    def __init__(self, session: Any) -> None:
        self.session = session

    @staticmethod
    def _prep_crop(crop: np.ndarray) -> np.ndarray:
        return prep_router_crop(crop)

    def route(
        self, crops: Sequence[np.ndarray]
    ) -> tuple[list[int], bool, tuple[float, float, float, float]]:
        if not crops:
            return [], False, (0.0, 0.0, 0.0, 0.0)
        gp_rows: list[np.ndarray] = []
        fp_vals: list[float] = []
        for start in range(0, len(crops), _ROUTER_BATCH):
            part = crops[start : start + _ROUTER_BATCH]
            batch = np.stack([self._prep_crop(c) for c in part], axis=0)[:, None, :, :]
            batch = np.ascontiguousarray(batch, dtype=np.float32)
            g_out, f_out = self.session.run(["group", "flip"], {"x": batch})
            g_probs = _softmax_rows(np.asarray(g_out, dtype=np.float32))
            f_probs = _softmax_rows(np.asarray(f_out, dtype=np.float32))
            gp_rows.append(g_probs)
            fp_vals.extend(float(v) for v in f_probs[:, 1])

        gp = np.vstack(gp_rows)
        ws = np.array([float(c.shape[1]) for c in crops], dtype=np.float64)
        wsum = max(1e-9, float(ws.sum()))
        share_arr = (gp.astype(np.float64) * ws[:, None]).sum(axis=0) / wsum
        dom = int(np.argmax(share_arr))
        if dom != 0 and float(share_arr[dom]) <= 0.65:
            dom = 0

        groups: list[int] = []
        for idx, crop in enumerate(crops):
            probs = gp[idx]
            own = int(np.argmax(probs))
            pmax = float(probs[own])
            if (
                own != dom
                and pmax > 0.9
                and float(crop.shape[1]) >= 4.0 * float(max(1, crop.shape[0]))
            ):
                groups.append(own)
            else:
                groups.append(dom)

        vote = float(np.dot(np.asarray(fp_vals, dtype=np.float64), ws))
        flip = len(crops) >= 3 and vote > 0.7 * wsum
        share = (
            float(share_arr[0]),
            float(share_arr[1]),
            float(share_arr[2]),
            float(share_arr[3]),
        )
        return groups, flip, share


class _OcriaRecognizer:
    def __init__(
        self,
        session: Any,
        chars: Sequence[str],
        *,
        visual_rtl: bool = False,
    ) -> None:
        self.session = session
        self.chars = list(chars)
        self.visual_rtl = bool(visual_rtl)
        # Probe timestep stride dynamically just like upstream Recognizer::new.
        probe = np.ones((1, 1, _REC_H, 64), dtype=np.float32)
        (ids_probe,) = self.session.run(["ids"], {"x": probe})
        steps = (
            int(np.asarray(ids_probe).shape[1])
            if np.asarray(ids_probe).ndim >= 2
            else 16
        )
        self.stride = max(1, 64 // max(1, steps))

    def read(
        self, crops: Sequence[np.ndarray]
    ) -> list[tuple[str, float, list[tuple[float, float]]]]:
        if not crops:
            return []
        lines = [_prep_line_gray(c, _REC_STRIDE_DEFAULT * 2, _REC_MAX_W) for c in crops]
        order = sorted(range(len(lines)), key=lambda i: lines[i].shape[1])
        out: list[tuple[str, float, list[tuple[float, float]]]] = [
            ("", 0.0, []) for _ in range(len(lines))
        ]
        for start in range(0, len(order), _REC_BATCH):
            batch_idx = order[start : start + _REC_BATCH]
            x = pad_recognizer_batch(lines, batch_idx)
            ids_out, conf_out = self.session.run(["ids", "conf"], {"x": x})
            ids_arr = np.asarray(ids_out, dtype=np.int64)
            conf_arr = np.asarray(conf_out, dtype=np.float32)
            for j, i in enumerate(batch_idx):
                out[i] = decode_ctc_sequence(
                    ids_arr[j],
                    conf_arr[j],
                    lw=lines[i].shape[1],
                    stride=self.stride,
                    chars=self.chars,
                    visual_rtl=self.visual_rtl,
                )
        return out


# ---------------------------------------------------------------------------
# Full OCRia-nano-1 Engine
# ---------------------------------------------------------------------------


class OcriaNanoOnnxEngine:
    """Pure ONNX Runtime OCR engine running ``llamaindex/OCRia-nano-1``."""

    def __init__(
        self,
        *,
        detector: _OcriaDetector,
        router: _OcriaRouter,
        recognizers: Sequence[_OcriaRecognizer],
        layout_net: Any | None = None,
        options: OCROptions | None = None,
        model_dir: Path | None = None,
    ) -> None:
        if len(recognizers) != 4:
            raise ValueError("OcriaNanoOnnxEngine requires 4 recognizer slots.")
        self._det = detector
        self._router = router
        self._recs = list(recognizers)
        self._layout_net = layout_net
        self._opts = options or OCROptions()
        self.model_dir = model_dir

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path | None = None,
        *,
        options: OCROptions | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> OcriaNanoOnnxEngine:
        opts = options or OCROptions(model_dir=model_dir)
        scripts = opts.normalized_scripts()
        need_layout = bool(opts.enable_layout)
        resolved = default_ocria_model_dir(
            model_dir if model_dir is not None else opts.model_dir
        )
        status = inspect_ocria_model_dir(
            resolved,
            scripts=scripts,
            include_layout=need_layout,
            verify_checksums=False,
        )
        if not status["all_requested_installed"]:
            if not opts.auto_download:
                missing_list = ", ".join(status["missing_files"])
                raise FileNotFoundError(
                    f"OCRia-nano-1 model files missing in {resolved}: {missing_list}. "
                    "Run `annolid-run ocr download` or enable auto_download."
                )
            download_ocria_models(
                resolved,
                scripts=scripts,
                include_layout=need_layout,
                verify_checksums=opts.verify_checksums,
                progress_callback=progress_callback,
            )

        det_meta: Mapping[str, Any] = {}
        det_meta_path = resolved / DETECTOR_META_FILE
        if det_meta_path.is_file():
            try:
                det_meta = json.loads(det_meta_path.read_text(encoding="utf-8"))
            except Exception:
                det_meta = {}

        thresh = (
            float(opts.det_thresh)
            if opts.det_thresh is not None
            else float(det_meta.get("thresh", _DET_DEFAULT_THRESH))
        )
        merge = (
            float(opts.det_merge)
            if opts.det_merge is not None
            else float(det_meta.get("merge", _DET_DEFAULT_MERGE))
        )

        det_sess = _create_ort_session(resolved / DETECTOR_FILE, threads=opts.threads)
        router_sess = _create_ort_session(resolved / ROUTER_FILE, threads=opts.threads)

        def _load_rec(group: str) -> _OcriaRecognizer | None:
            model_p = resolved / f"rec_{group}.onnx"
            charset_p = resolved / f"rec_{group}.charset.json"
            if not model_p.is_file() or not charset_p.is_file():
                return None
            chars = json.loads(charset_p.read_text(encoding="utf-8"))
            meta_p = resolved / f"rec_{group}.meta.json"
            visual_rtl = False
            if meta_p.is_file():
                try:
                    visual_rtl = bool(
                        json.loads(meta_p.read_text(encoding="utf-8")).get(
                            "visual_rtl", False
                        )
                    )
                except Exception:
                    visual_rtl = False
            sess = _create_ort_session(model_p, threads=opts.threads)
            return _OcriaRecognizer(sess, chars, visual_rtl=visual_rtl)

        latin_rec = _load_rec("latin")
        if latin_rec is None:
            raise FileNotFoundError(
                f"Required Latin recognizer missing in {resolved} (rec_latin.onnx / rec_latin.charset.json)."
            )
        recs: list[_OcriaRecognizer] = [latin_rec]
        for grp in OCRIA_SCRIPT_GROUPS[1:]:
            loaded = _load_rec(grp) if grp in scripts else None
            recs.append(loaded if loaded is not None else latin_rec)

        detector = _OcriaDetector(
            det_sess,
            long_side=opts.det_long_side,
            thresh=thresh,
            merge=merge,
            adaptive=opts.adaptive_small_print,
            faint=opts.detect_faint,
        )
        layout_net = None
        if need_layout:
            from annolid.core.models.adapters.ocria_layout_onnx import (
                LAYOUT_MODEL_FILE,
                OcriaLayoutNetOnnx,
            )

            layout_net = OcriaLayoutNetOnnx.from_model_path(
                resolved / LAYOUT_MODEL_FILE,
                threads=opts.threads,
            )
        return cls(
            detector=detector,
            router=_OcriaRouter(router_sess),
            recognizers=recs,
            layout_net=layout_net,
            options=opts,
            model_dir=resolved,
        )

    @staticmethod
    def _ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
        return ensure_rgb_uint8(image)

    @staticmethod
    def _read_conf(reads: Sequence[tuple[str, float, Any]]) -> float:
        num = 0.0
        den = 0.0
        for text, conf, _ in reads:
            n = float(max(1, len(text.strip())))
            num += float(conf) * n
            den += n
        return num / den if den > 0.0 else 0.0

    def _sample_conf(
        self, img_rgb: np.ndarray, boxes: Sequence[np.ndarray]
    ) -> tuple[float, bool]:
        if not boxes:
            return 0.0, False
        by_w = sorted(
            boxes,
            key=lambda q: float(q[:, 0].max() - q[:, 0].min()),
            reverse=True,
        )[:24]
        reads, flip, _dom, _groups = self._read_boxes(img_rgb, by_w, flip_hint=None)
        return self._read_conf(reads), flip

    def _read_boxes(
        self,
        img_rgb: np.ndarray,
        boxes: Sequence[np.ndarray],
        *,
        flip_hint: bool | None = None,
    ) -> tuple[
        list[tuple[str, float, list[tuple[float, float]]]],
        bool,
        int,
        list[int],
    ]:
        crops = [_crop_quad(img_rgb, q) for q in boxes]
        groups, flip_vote, share = self._router.route(crops)
        flip = flip_vote if flip_hint is None else bool(flip_hint)
        if flip:
            crops = [np.ascontiguousarray(np.rot90(c, 2)) for c in crops]

        n = len(crops)
        out: list[tuple[str, float, list[tuple[float, float]]]] = [
            ("", 0.0, []) for _ in range(n)
        ]
        for gi in range(4):
            idxs = [i for i in range(n) if groups[i] == gi]
            if not idxs:
                continue
            sub_res = self._recs[gi].read([crops[i] for i in idxs])
            for i, res in zip(idxs, sub_res):
                out[i] = res

        # Majority script group (lowest index on ties, matching np.bincount.argmax).
        counts = [0, 0, 0, 0]
        for g in groups:
            counts[g] += 1
        dom = int(np.argmax(counts))

        keep_conf = 0.75
        if self._opts.script_rescue and dom == 0:
            lat = [i for i in range(n) if groups[i] == 0]
            if lat and any(s >= 0.2 for s in share[1:]):
                lat_conf = sum(out[i][1] for i in lat) / len(lat)
                if lat_conf < 0.75:
                    sample_idx = lat[:40]
                    best_gi: int | None = None
                    best_conf = lat_conf + 0.15
                    for gi in range(1, 4):
                        if share[gi] < 0.2 or self._recs[gi] is self._recs[0]:
                            continue
                        trial = self._recs[gi].read([crops[i] for i in sample_idx])
                        c = sum(r[1] for r in trial) / max(1, len(trial))
                        if c >= best_conf:
                            best_gi = gi
                            best_conf = c
                    if best_gi is not None:
                        rescued = self._recs[best_gi].read([crops[i] for i in lat])
                        for i, res in zip(lat, rescued):
                            if not (out[i][1] >= keep_conf and out[i][1] >= res[1]):
                                out[i] = res
                                groups[i] = best_gi
                        dom = best_gi

            if dom == 0:
                for gi in range(1, 4):
                    if share[gi] < 0.15 or self._recs[gi] is self._recs[0]:
                        continue
                    weak = [i for i in range(n) if groups[i] == 0]
                    if not weak:
                        break
                    rescued = self._recs[gi].read([crops[i] for i in weak])
                    for i, res in zip(weak, rescued):
                        sc = _script_chars(gi, res[0])
                        if (
                            res[1] >= out[i][1] + 0.1
                            and res[1] >= 0.8
                            and sc >= 3
                            and sc > _latin_letters(res[0])
                        ):
                            out[i] = res
                            groups[i] = gi

        odd = [i for i in range(n) if groups[i] != dom]
        if odd:
            dom_reads = self._recs[dom].read([crops[i] for i in odd])
            for i, res in zip(odd, dom_reads):
                sc = _script_chars(groups[i], out[i][0])
                routed_ok = (
                    out[i][1] >= keep_conf
                    and sc >= 2
                    and sc > _latin_letters(out[i][0])
                )
                if not routed_ok and (out[i][1] < res[1] + 0.1 or sc < 3):
                    out[i] = res
                    groups[i] = dom

        cleaned_out = [(clean_latin(text), conf, spans) for text, conf, spans in out]
        return cleaned_out, flip, dom, groups

    def _run_image_in(
        self,
        img0: np.ndarray,
        *,
        is_tile: bool = False,
        first: tuple[list[np.ndarray], float, list[np.ndarray]] | None = None,
    ) -> list[OCRLine]:
        if first is None:
            first = self._det.first_pass(img0)
        boxes, faint = self._det.detect_with_faint_from(img0, first)
        sideways = False
        flip_hint: bool | None = None
        turned: np.ndarray | None = None

        tall = _mostly_tall(boxes)
        if self._opts.auto_orient and not is_tile and (_looks_sideways(boxes) or tall):
            t_img = np.ascontiguousarray(np.rot90(img0, 1))
            tboxes = self._det.detect(t_img)
            longer = _long_lines(tboxes) > 2 * _long_lines(boxes) + 5
            margin = 0.05 if longer else 0.1
            if longer or tall:
                conf_t, flip_t = self._sample_conf(t_img, tboxes)
                conf_0, _ = self._sample_conf(img0, boxes)
                if conf_t > conf_0 + margin:
                    turned = t_img
                    boxes = tboxes
                    faint = []
                    sideways = True
                    flip_hint = flip_t

        active_img = turned if turned is not None else img0
        if self._opts.split_gutters:
            boxes = split_gutters(active_img, boxes)

        if boxes:
            reads, flip, dom, groups = self._read_boxes(
                active_img, boxes, flip_hint=flip_hint
            )
        else:
            reads, flip, dom, groups = [], False, 0, []

        if (
            self._opts.auto_orient
            and not is_tile
            and not sideways
            and len(boxes) >= _SIDEWAYS_RETRY_MIN_BOXES
            and self._read_conf(reads) < _SIDEWAYS_RETRY_MAX_CONF
            and float(_long_lines(boxes)) <= _SIDEWAYS_RETRY_MAX_LONG_SHARE * len(boxes)
        ):
            t_img = np.ascontiguousarray(np.rot90(img0, 1))
            coarse = self._det.detect_coarse(t_img)
            if _long_lines(coarse) > 2 * _long_lines(boxes) + 5:
                tboxes = self._det.detect(t_img)
                conf_t, flip_t = self._sample_conf(t_img, tboxes)
                if conf_t > self._read_conf(reads) + _SIDEWAYS_RETRY_MARGIN:
                    turned = t_img
                    active_img = t_img
                    boxes = (
                        split_gutters(t_img, tboxes)
                        if self._opts.split_gutters
                        else tboxes
                    )
                    faint = []
                    sideways = True
                    reads, flip, dom, groups = self._read_boxes(
                        t_img, boxes, flip_hint=flip_t
                    )

        n_main = len(boxes)
        if faint and not flip:
            faint_crops = [_crop_quad(active_img, fq) for fq in faint]
            faint_res = self._recs[dom].read(faint_crops)
            for fq, (f_text, f_conf, _) in zip(faint, faint_res):
                cleaned_f = clean_latin(f_text)
                if f_conf >= _FAINT_CONF and is_short_token(cleaned_f):
                    boxes.append(fq)
                    reads.append((cleaned_f, f_conf, []))
                    groups.append(dom)

        orig_w = img0.shape[1]
        min_conf = float(self._opts.min_confidence or 0.0)
        results: list[OCRLine] = []
        for idx, (quad, (text, conf, spans), gi) in enumerate(
            zip(boxes, reads, groups)
        ):
            if not text.strip():
                continue
            if self._opts.filter_junk and is_junk(text, conf):
                continue
            if conf < min_conf:
                continue
            results.append(
                build_ocr_line(
                    quad,
                    text=text,
                    conf=conf,
                    spans=spans,
                    group_idx=gi,
                    recs=self._recs,
                    auto_orient=bool(self._opts.auto_orient),
                    flip=flip,
                    sideways=sideways,
                    orig_w=orig_w,
                    faint=idx >= n_main,
                )
            )
        return results

    def _run_tiled(
        self, img0: np.ndarray, first_boxes: Sequence[np.ndarray]
    ) -> list[OCRLine]:
        ih, iw = img0.shape[:2]
        xs = _tile_starts(iw, _TILE_SIZE, _TILE_OVERLAP)
        ys = _tile_starts(ih, _TILE_SIZE, _TILE_OVERLAP)
        raw_items: list[tuple[OCRLine, bool]] = []
        edge_tol = 6.0

        for yi, y0 in enumerate(ys):
            y1 = min(y0 + _TILE_SIZE, ih)
            cy0, cy1 = _tile_core(ys, yi, ih, _TILE_SIZE)
            for xi, x0 in enumerate(xs):
                x1 = min(x0 + _TILE_SIZE, iw)
                cx0, cx1 = _tile_core(xs, xi, iw, _TILE_SIZE)
                tile = img0[y0:y1, x0:x1]
                tw, th = float(x1 - x0), float(y1 - y0)
                for line in self._run_image_in(tile, is_tile=True):
                    gx = 0.5 * (line.bbox[0] + line.bbox[2]) + float(x0)
                    gy = 0.5 * (line.bbox[1] + line.bbox[3]) + float(y0)
                    if not (cx0 <= gx < cx1 and cy0 <= gy < cy1):
                        continue
                    cut = (
                        (line.bbox[0] <= edge_tol and x0 > 0)
                        or (line.bbox[2] >= tw - edge_tol and x1 < iw)
                        or (line.bbox[1] <= edge_tol and y0 > 0)
                        or (line.bbox[3] >= th - edge_tol and y1 < ih)
                    )
                    raw_items.append((line.shifted(float(x0), float(y0)), cut))

        out = _dedup_tiled(raw_items)
        # Recover large headlines wider than tile overlap from first-pass boxes.
        if first_boxes:
            hs = sorted(_quad_extent(q)[3] - _quad_extent(q)[1] for q in first_boxes)
            med_h = hs[len(hs) // 2]
            large = [
                q
                for q in first_boxes
                if (_quad_extent(q)[3] - _quad_extent(q)[1]) >= _TILE_LARGE_LINE * med_h
            ]
            if large:
                out = self._merge_large_lines(img0, out, large)
        out.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return out

    def _merge_large_lines(
        self,
        img0: np.ndarray,
        out: list[OCRLine],
        large: Sequence[np.ndarray],
    ) -> list[OCRLine]:
        reads, flip, _dom, groups = self._read_boxes(img0, large, flip_hint=None)
        if flip:
            return out
        min_conf = float(self._opts.min_confidence or 0.0)
        for quad, (text, conf, spans), gi in zip(large, reads, groups):
            if not text.strip():
                continue
            if self._opts.filter_junk and is_junk(text, conf):
                continue
            if conf < min_conf:
                continue
            pts = (
                _reading_frame(quad, False, False, img0.shape[1])
                if self._opts.auto_orient
                else quad
            )
            x0, y0, x1, y1 = _quad_extent(pts)

            def _inside(
                r: OCRLine,
                *,
                _x0: float = x0,
                _y0: float = y0,
                _x1: float = x1,
                _y1: float = y1,
            ) -> bool:
                gx = 0.5 * (r.bbox[0] + r.bbox[2])
                gy = 0.5 * (r.bbox[1] + r.bbox[3])
                return (
                    _x0 <= gx <= _x1
                    and _y0 <= gy <= _y1
                    and r.height >= _LARGE_PIECE_H * (_y1 - _y0)
                )

            num = 0.0
            den = 0.0
            for r in out:
                if _inside(r):
                    nc = float(max(1, len(r.text.strip())))
                    num += r.confidence * nc
                    den += nc
            if den > 0.0 and conf < num / den:
                continue
            out = [r for r in out if not _inside(r)]
            out.append(
                build_ocr_line(
                    quad,
                    text=text,
                    conf=conf,
                    spans=spans,
                    group_idx=gi,
                    recs=self._recs,
                    auto_orient=bool(self._opts.auto_orient),
                    flip=False,
                    sideways=False,
                    orig_w=img0.shape[1],
                    faint=False,
                )
            )
        return out

    def recognize_rgb(
        self,
        image_rgb: np.ndarray,
        *,
        tiling: bool | None = None,
        roi: tuple[int, int, int, int] | None = None,
    ) -> list[OCRLine]:
        """Run OCRia-nano-1 on an RGB ``uint8`` numpy array."""
        img = self._ensure_rgb_uint8(image_rgb)
        ih, iw = img.shape[:2]
        if ih < 2 or iw < 2:
            return []

        active_roi = roi if roi is not None else self._opts.roi
        cropped, dx, dy = crop_image_roi(img, active_roi)
        if cropped is None:
            return []
        img = cropped

        first = self._det.first_pass(img)
        use_tiling = self._opts.enable_tiling if tiling is None else bool(tiling)
        if use_tiling and self._det.dense_large_page(img, first):
            lines = self._run_tiled(img, first[0])
        else:
            lines = self._run_image_in(img, is_tile=False, first=first)

        if dx != 0.0 or dy != 0.0:
            lines = [line.shifted(dx, dy) for line in lines]
        return lines

    def recognize_page(
        self,
        image_rgb: np.ndarray,
        *,
        source_type: str = "image",
        source_path: str | None = None,
        page_index: int | None = None,
        frame_index: int | None = None,
        timestamp_s: float | None = None,
        tiling: bool | None = None,
        roi: tuple[int, int, int, int] | None = None,
        enable_layout: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> OCRPageResult:
        """Run OCRia-nano-1 on an RGB image and return a structured ``OCRPageResult``."""
        t0 = time.perf_counter()
        arr = self._ensure_rgb_uint8(image_rgb)
        ih, iw = arr.shape[:2]
        raw_lines = self.recognize_rgb(arr, tiling=tiling, roi=roi)
        meta = dict(metadata or {})
        active_roi = roi if roi is not None else self._opts.roi
        if active_roi is not None:
            meta["roi"] = list(active_roi)

        tables: tuple[Any, ...] = ()
        layout_blocks: tuple[Any, ...] = ()
        run_layout = (
            self._layout_net is not None
            if enable_layout is None
            else (bool(enable_layout) and self._layout_net is not None)
        )
        if run_layout and raw_lines:
            dpi_val = float(meta.get("dpi", 150.0) or 150.0)
            raw_lines, tables, layout_blocks = self._layout_net.analyze(
                arr, raw_lines, dpi=dpi_val
            )
            meta["layout_enabled"] = True

        lines = tuple(raw_lines)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        markdown = (
            format_layout_as_markdown(lines, tables, layout_blocks)
            if (tables or layout_blocks)
            else format_lines_as_markdown(lines)
        )
        return OCRPageResult(
            source_type=source_type,  # type: ignore[arg-type]
            source_path=source_path,
            page_index=page_index,
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            width=int(iw),
            height=int(ih),
            lines=lines,
            text=format_lines_as_text(lines),
            markdown=markdown,
            backend=(
                "ocria-nano-onnx+layoutnet"
                if (run_layout and meta.get("layout_enabled"))
                else "ocria-nano-onnx"
            ),
            model_id=OCRIA_NANO_MODEL_ID,
            duration_ms=elapsed_ms,
            used_ocr=True,
            tables=tables,
            layout_blocks=layout_blocks,
            metadata=meta,
        )


# ---------------------------------------------------------------------------
# Process-wide engine cache
# ---------------------------------------------------------------------------

_ENGINE_CACHE: dict[tuple[Any, ...], OcriaNanoOnnxEngine] = {}
_ENGINE_CACHE_LOCK = threading.Lock()


def get_cached_ocria_engine(
    options: OCROptions | None = None,
    *,
    progress_callback: ProgressCallback | None = None,
) -> OcriaNanoOnnxEngine:
    """Return a cached ``OcriaNanoOnnxEngine`` for the given options."""
    opts = options or OCROptions()
    resolved_dir = default_ocria_model_dir(opts.model_dir)
    key = (
        str(resolved_dir.resolve()) if resolved_dir.exists() else str(resolved_dir),
        opts.normalized_scripts(),
        int(opts.det_long_side),
        opts.det_thresh,
        opts.det_merge,
        bool(opts.adaptive_small_print),
        bool(opts.split_gutters),
        bool(opts.auto_orient),
        bool(opts.script_rescue),
        bool(opts.filter_junk),
        bool(opts.detect_faint),
        bool(opts.enable_tiling),
        bool(opts.enable_layout),
        float(opts.min_confidence),
        int(opts.threads),
        tuple(opts.roi) if opts.roi is not None else None,
    )
    with _ENGINE_CACHE_LOCK:
        cached = _ENGINE_CACHE.get(key)
        if cached is not None:
            return cached
    engine = OcriaNanoOnnxEngine.from_model_dir(
        resolved_dir,
        options=opts,
        progress_callback=progress_callback,
    )
    with _ENGINE_CACHE_LOCK:
        _ENGINE_CACHE[key] = engine
    return engine


def clear_ocria_engine_cache() -> None:
    """Release cached OCRia-nano-1 ONNX Runtime sessions."""
    with _ENGINE_CACHE_LOCK:
        _ENGINE_CACHE.clear()


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


__all__ = [
    "DETECTOR_FILE",
    "DETECTOR_META_FILE",
    "OCRIA_MODEL_BASE_URL",
    "OCRIA_MODEL_DIR_ENV",
    "OCRIA_NANO_LAYOUT_ARTIFACTS",
    "OCRIA_NANO_OCR_ARTIFACTS",
    "OcriaNanoOnnxEngine",
    "PinnedOcriaArtifact",
    "ROUTER_FILE",
    "artifacts_for_scripts",
    "clean_latin",
    "clear_ocria_engine_cache",
    "compute_sha256_bytes",
    "default_ocria_model_dir",
    "download_ocria_models",
    "get_cached_ocria_engine",
    "inspect_ocria_model_dir",
    "is_junk",
    "is_short_token",
    "merge_collinear",
    "order_quad",
    "split_gutters",
]
