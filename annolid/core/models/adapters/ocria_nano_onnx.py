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

from collections import Counter
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from annolid.domain.ocr import (
    OCRIA_NANO_MODEL_ID,
    OCRIA_NANO_REVISION,
    OCRIA_SCRIPT_GROUPS,
    OCRLine,
    OCROptions,
    OCRPageResult,
    OCRWord,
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

# Pipeline constants matching upstream benchmarked defaults.
_SHRINK = 0.3
_DET_DEFAULT_THRESH = 0.5
_DET_DEFAULT_MERGE = 0.6
_DET_MIN_SCORE = 0.6
_ADAPTIVE_MIN_H = 14.0
_ADAPTIVE_TARGET_H = 22.0
_ADAPTIVE_MAX_SIDE = 3200
_ADAPTIVE_QUANTILE = 0.25
_ADAPTIVE_MIN_COVER = 0.003
_ADAPTIVE_MIN_GAIN = 1.15
_ADAPTIVE_MIN_TEXT_H = 6.0
_DISPLAY_RATIO = 3.0
_FAINT_THRESH = 0.1
_FAINT_MAX = 24
_FAINT_CONF = 0.9
_TILE_SIZE = 1024
_TILE_OVERLAP = 300
_TILE_MIN_BOXES = 400
_TILE_MAX_MEDIAN_H = 15.0
_TILE_MIN_TEXT_COVER = 0.15
_TILE_LARGE_LINE = 2.5
_LARGE_PIECE_H = 0.4
_SIDEWAYS_RETRY_MAX_CONF = 0.56
_SIDEWAYS_RETRY_MIN_BOXES = 4
_SIDEWAYS_RETRY_MAX_LONG_SHARE = 0.45
_SIDEWAYS_RETRY_MARGIN = 0.15
_REC_H = 32
_REC_STRIDE_DEFAULT = 4
_REC_MAX_W = 1280
_REC_BUCKET_W = 128
_REC_BATCH = 32
_ROUTER_W = 512
_ROUTER_BATCH = 64

# Homoglyph cleanup tables matching run-llama/liteparse page.rs.
_HOMO_FROM = "аеорсухкіјѕԁԛԝАВЕКМНОРСТХІЈЅΑΒΕΖΗΙΚΜΝΟΡΤΥΧοαν"
_HOMO_TO = "aeopcyxkijsdqwABEKMHOPCTXIJSABEZHIKMNOPTYXoav"
_HOMO_EXTRA_FROM = "ՍսՕօոհցզաԼՏนทรอบ๐ບນຣ໐၀ဝ"
_HOMO_EXTRA_TO = "UuOonhgqwLSunsououusooo"
_HOMO_MAP: dict[str, str] = dict(
    zip(_HOMO_FROM + _HOMO_EXTRA_FROM, _HOMO_TO + _HOMO_EXTRA_TO)
)
_CYR_FROM = "aceopxyiABCEHKMOPTXYIΑΒΓΕΗΚΜΟΠΡΤΧαο"
_CYR_TO = "асеорхуіАВСЕНКМОРТХУІАВГЕНКМОПРТХао"
_CYR_MAP: dict[str, str] = dict(zip(_CYR_FROM, _CYR_TO))
_DIGIT_ZEROS: tuple[int, ...] = (
    0x0660,
    0x06F0,
    0x0966,
    0x09E6,
    0x0A66,
    0x0AE6,
    0x0B66,
    0x0BE6,
    0x0C66,
    0x0CE6,
    0x0D66,
    0x0DE6,
    0x0E50,
    0x0ED0,
    0x0F20,
    0x1040,
    0x1090,
    0x17E0,
)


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
# Geometry, image prep, and post-processing helpers (verified against LiteParse)
# ---------------------------------------------------------------------------


def _quad_extent(q: np.ndarray) -> tuple[float, float, float, float]:
    xs = q[:, 0]
    ys = q[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _quad_center(q: np.ndarray) -> tuple[float, float]:
    return float(q[:, 0].mean()), float(q[:, 1].mean())


def _quad_height(q: np.ndarray) -> float:
    dx = float(q[3, 0] - q[0, 0])
    dy = float(q[3, 1] - q[0, 1])
    return math.hypot(dx, dy)


def _inside_quad_extent(q: np.ndarray, pt: tuple[float, float]) -> bool:
    x0, y0, x1, y1 = _quad_extent(q)
    return x0 <= pt[0] <= x1 and y0 <= pt[1] <= y1


def order_quad(q: np.ndarray) -> np.ndarray:
    """Order 4 corners as ``[TL, TR, BR, BL]`` along the line's long axis."""
    pts = np.asarray(q, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    e1 = pts[1] - pts[0]
    e2 = pts[2] - pts[1]
    u = e1 if float(np.hypot(e1[0], e1[1])) >= float(np.hypot(e2[0], e2[1])) else e2
    n = float(np.hypot(u[0], u[1])) + 1e-6
    u = u / n
    if u[0] < 0.0:
        u = -u
    v = np.array([-u[1], u[0]], dtype=np.float32)
    rel = pts - c
    a = rel @ u
    b = rel @ v
    tl = int(np.argmin(a + b))
    tr = int(np.argmax(a - b))
    br = int(np.argmax(a + b))
    bl = int(np.argmin(a - b))
    return pts[[tl, tr, br, bl]].copy()


def _sort_reading_quads(boxes: list[np.ndarray]) -> list[np.ndarray]:
    return sorted(
        boxes,
        key=lambda q: (round(float(q[:, 1].min()) / 8.0), float(q[:, 0].min())),
    )


def merge_collinear(boxes: Sequence[np.ndarray], gap: float = 0.6) -> list[np.ndarray]:
    """Join near-horizontal collinear line quads separated by at most ``gap`` line heights."""
    n = len(boxes)
    if n < 2:
        return [np.asarray(b, dtype=np.float32) for b in boxes]
    max_tilt = 0.35
    max_perp = 0.35
    min_h_ratio = 0.6
    max_dangle = 0.07
    cos_min = 1.0 - max_dangle * max_dangle / 2.0

    centers = [b.mean(axis=0) for b in boxes]
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    lengths: list[float] = []
    heights: list[float] = []
    flat: list[bool] = []
    for q in boxes:
        d = q[1] - q[0]
        l_val = max(1e-3, float(np.hypot(d[0], d[1])))
        u = d / l_val
        h_val = max(1e-3, float(np.hypot(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1])))
        us.append(u)
        vs.append(np.array([-u[1], u[0]], dtype=np.float32))
        lengths.append(l_val)
        heights.append(h_val)
        flat.append(abs(float(u[1])) <= max_tilt and l_val >= 0.5 * h_val)

    right = [-1] * n
    left_best_g = [math.inf] * n
    left_best_a = [-1] * n

    for a in range(n):
        if not flat[a]:
            continue
        best_g = math.inf
        best_b = -1
        ua = us[a]
        va = vs[a]
        ca = centers[a]
        la = lengths[a]
        ha = heights[a]
        for b in range(n):
            if a == b or not flat[b]:
                continue
            dx = float(centers[b][0] - ca[0])
            dy = float(centers[b][1] - ca[1])
            along = dx * float(ua[0]) + dy * float(ua[1])
            if along <= 0.0:
                continue
            hb = heights[b]
            if min(ha, hb) / max(ha, hb) < min_h_ratio:
                continue
            if abs(float(ua[0] * us[b][0] + ua[1] * us[b][1])) < cos_min:
                continue
            hm = 0.5 * (ha + hb)
            perp = abs(dx * float(va[0]) + dy * float(va[1]))
            if perp > max_perp * hm:
                continue
            g = along - 0.5 * (la + lengths[b])
            if g <= gap * hm and g >= -0.5 * min(la, lengths[b]):
                if g < best_g:
                    best_g = g
                    best_b = b
                if g < left_best_g[b]:
                    left_best_g[b] = g
                    left_best_a[b] = a
        right[a] = best_b

    nxt = [-1] * n
    has_prev = [False] * n
    for a in range(n):
        b = right[a]
        if b >= 0 and left_best_a[b] == a:
            nxt[a] = b
            has_prev[b] = True

    out: list[np.ndarray] = []
    seen = [False] * n
    for a in range(n):
        if has_prev[a] or seen[a]:
            continue
        chain = [a]
        seen[a] = True
        while True:
            nx = nxt[chain[-1]]
            if nx < 0 or seen[nx]:
                break
            chain.append(nx)
            seen[nx] = True
        if len(chain) == 1:
            out.append(boxes[a])
            continue
        pts = np.vstack([boxes[i] for i in chain])
        k = max(chain, key=lambda idx: lengths[idx])
        ca = pts.mean(axis=0)
        ua = us[k]
        va = vs[k]
        rel = pts - ca
        pa = rel @ ua
        pb = rel @ va
        a0, a1 = float(pa.min()), float(pa.max())
        b0, b1 = float(pb.min()), float(pb.max())
        merged = np.array(
            [
                ca + ua * a0 + va * b0,
                ca + ua * a1 + va * b0,
                ca + ua * a1 + va * b1,
                ca + ua * a0 + va * b1,
            ],
            dtype=np.float32,
        )
        out.append(order_quad(merged))

    for i in range(n):
        if not seen[i]:
            out.append(boxes[i])
    return out


def _merge_scales(
    coarse: Sequence[np.ndarray],
    fine: Sequence[np.ndarray],
    display_h: float,
) -> list[np.ndarray]:
    same_line_h = 0.6
    missed = 0.2
    blob = 0.4
    whole = 0.8
    drop_fine = [False] * len(fine)
    fine_ext = [_quad_extent(f) for f in fine]
    fine_ctr = [_quad_center(f) for f in fine]
    fine_h = [_quad_height(f) for f in fine]
    kept: list[np.ndarray] = []

    for b in coarse:
        bh = _quad_height(b)
        if bh < display_h:
            continue
        bx0, by0, bx1, by1 = _quad_extent(b)
        area = max(1.0, (bx1 - bx0) * (by1 - by0))
        covered = 0.0
        for fx0, fy0, fx1, fy1 in fine_ext:
            ix = max(0.0, min(fx1, bx1) - max(fx0, bx0))
            iy = max(0.0, min(fy1, by1) - max(fy0, by0))
            covered += ix * iy
        if covered < missed * area:
            kept.append(b)
            continue
        within = [
            i
            for i in range(len(fine))
            if not drop_fine[i] and _inside_quad_extent(b, fine_ctr[i])
        ]
        pieces = [i for i in within if fine_h[i] >= same_line_h * bh]
        lower = [i for i in within if fine_h[i] < same_line_h * bh]
        lower_area = sum(
            (fine_ext[i][2] - fine_ext[i][0]) * (fine_ext[i][3] - fine_ext[i][1])
            for i in lower
        )
        if not pieces or lower_area >= blob * area:
            continue
        span = max(fine_ext[i][2] - fine_ext[i][0] for i in pieces)
        if len(pieces) >= 2 or span < whole * (bx1 - bx0):
            kept.append(b)
            for i in pieces:
                drop_fine[i] = True

    kept.extend(f for f, d in zip(fine, drop_fine) if not d)
    return kept


def _crop_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    w = max(
        2,
        int(
            max(
                float(np.hypot(q[1, 0] - q[0, 0], q[1, 1] - q[0, 1])),
                float(np.hypot(q[2, 0] - q[3, 0], q[2, 1] - q[3, 1])),
            )
        ),
    )
    h = max(
        2,
        int(
            max(
                float(np.hypot(q[3, 0] - q[0, 0], q[3, 1] - q[0, 1])),
                float(np.hypot(q[2, 0] - q[1, 0], q[2, 1] - q[1, 1])),
            )
        ),
    )
    dst = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(q, dst)
    cropped = cv2.warpPerspective(
        img,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if float(h) / float(w) >= 1.5:
        return np.ascontiguousarray(np.rot90(cropped, 1))
    return cropped


def _prep_line_gray(crop: np.ndarray, min_w: int, max_w: int) -> np.ndarray:
    if crop.ndim == 3 and crop.shape[2] >= 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    elif crop.ndim == 3:
        gray = crop[:, :, 0]
    else:
        gray = crop
    gh, gw = gray.shape[:2]
    nw = max(
        min_w, min(max_w, int(round(float(gw) * float(_REC_H) / float(max(1, gh)))))
    )
    if nw == gw and gh == _REC_H:
        return gray
    interp = cv2.INTER_AREA if gh > _REC_H else cv2.INTER_LINEAR
    return cv2.resize(gray, (nw, _REC_H), interpolation=interp)


def _softmax_rows(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _is_rtl_char(ch: str) -> bool:
    code = ord(ch)
    return (0x0590 <= code <= 0x08FF) or (0xFB1D <= code <= 0xFEFF)


_RTL_BRACKET_MIRROR: dict[str, str] = {
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
    "<": ">",
    ">": "<",
    "«": "»",
    "»": "«",
}


def _visual_to_logical_rtl(text: str) -> str:
    """Convert visual-order RTL OCR readings into logical Unicode order."""
    try:
        from bidi.algorithm import get_display  # type: ignore[import-not-found]

        return str(get_display(text, base_dir="R"))
    except Exception:
        pass
    # Dependency-free UAX#9-aligned fallback:
    # 1) Reverse visual order and mirror paired brackets in RTL context.
    # 2) Keep embedded LTR runs (including multi-word Latin/number phrases)
    #    in left-to-right character & word order.
    reversed_chars = text[::-1]
    out: list[str] = []
    ltr_buf: list[str] = []

    def _is_ltr_token_char(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch in "._-+/:%")

    def _flush_ltr() -> None:
        if not ltr_buf:
            return
        # Trim trailing spaces inside ltr_buf so spaces separating LTR from RTL
        # stay on the RTL side.
        trailing: list[str] = []
        while ltr_buf and ltr_buf[-1] == " ":
            trailing.append(ltr_buf.pop())
        out.extend(reversed(ltr_buf))
        out.extend(trailing)
        ltr_buf.clear()

    n = len(reversed_chars)
    for idx, ch in enumerate(reversed_chars):
        if _is_ltr_token_char(ch):
            ltr_buf.append(ch)
        elif (
            ch == " "
            and ltr_buf
            and idx + 1 < n
            and _is_ltr_token_char(reversed_chars[idx + 1])
        ):
            ltr_buf.append(ch)
        else:
            _flush_ltr()
            out.append(_RTL_BRACKET_MIRROR.get(ch, ch))
    _flush_ltr()
    return "".join(out)


def _is_latin_letter(ch: str) -> bool:
    code = ord(ch)
    return (
        (0x41 <= code <= 0x5A)
        or (0x61 <= code <= 0x7A)
        or (ch.isalpha() and 0x00C0 <= code <= 0x024F)
    )


def _latin_letters(text: str) -> int:
    return sum(1 for ch in text if _is_latin_letter(ch))


def _script_chars(group: int, text: str) -> int:
    count = 0
    for ch in text:
        u = ord(ch)
        if group == 0:
            if (
                (0x41 <= u <= 0x5A)
                or (0x61 <= u <= 0x7A)
                or (0x00C0 <= u <= 0x024F)
                or (0x0370 <= u <= 0x04FF)
            ):
                count += 1
        elif group == 1:
            if (
                (0x3040 <= u <= 0x30FF)
                or (0x3400 <= u <= 0x9FFF)
                or (0xAC00 <= u <= 0xD7AF)
                or (0xF900 <= u <= 0xFAFF)
            ):
                count += 1
        elif group == 2:
            if (
                (0x0590 <= u <= 0x08FF)
                or (0xFB1D <= u <= 0xFDFF)
                or (0xFE70 <= u <= 0xFEFF)
            ):
                count += 1
        else:
            if (
                (0x0900 <= u <= 0x0DFF)
                or (0x0E00 <= u <= 0x0EFF)
                or (0x0F00 <= u <= 0x109F)
                or (0x10A0 <= u <= 0x10FF)
                or (0x0530 <= u <= 0x058F)
                or (0x1200 <= u <= 0x139F)
                or (0x1780 <= u <= 0x17FF)
            ):
                count += 1
    return count


def _latin_lookalike(ch: str, upper: bool) -> str | None:
    mapped = _HOMO_MAP.get(ch)
    if mapped is not None:
        return mapped
    if ch == "т":
        return "T" if upper else "t"
    if ch == "н":
        return "H" if upper else "h"
    if ch == "м":
        return "M" if upper else "m"
    if ch in ("п", "л"):
        return "n"
    if ch == "г":
        return "r"
    return None


def clean_latin(text: str) -> str:
    """Fold lookalike glyphs and non-ASCII decimal digits in Latin/Cyrillic words."""
    lat = _latin_letters(text)
    oth = sum(1 for ch in text if ch.isalpha() and not _is_latin_letter(ch))
    latin_line = lat > 0 and lat >= 2 * oth
    cyr_line = sum(1 for ch in text if 0x0400 <= ord(ch) <= 0x04FF) > lat

    out_words: list[str] = []
    # Match Rust's split(char::is_whitespace): preserve exact whitespace-separated token count.
    words: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch.isspace():
            words.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    words.append("".join(cur))

    for word in words:
        wl = _latin_letters(word)
        wo = sum(1 for ch in word if ch.isalpha() and not _is_latin_letter(ch))
        upper = sum(1 for ch in word if ch.isupper()) > sum(
            1 for ch in word if ch.islower()
        )
        all_lookalike = wo > 0 and all(
            (not ch.isalpha())
            or _is_latin_letter(ch)
            or (
                _latin_lookalike(ch, upper) is not None
                and not (0x0370 <= ord(ch) <= 0x03FF)
            )
            for ch in word
        )
        cg = sum(1 for ch in word if 0x0370 <= ord(ch) <= 0x04FF)
        fold_cg = cg > 0 and wl >= cg
        fold = latin_line and wo > 0 and (wl >= wo or all_lookalike)

        cyr = sum(1 for ch in word if 0x0400 <= ord(ch) <= 0x04FF)
        lookalikes_only = all(
            ch in _CYR_MAP
            for ch in word
            if ch.isalpha() and not (0x0400 <= ord(ch) <= 0x04FF)
        )
        to_cyr = (cyr >= 2 and cyr > wl + (cg - cyr)) or (
            cyr >= 1 and cyr_line and lookalikes_only
        )

        chars_out: list[str] = []
        for ch in word:
            if to_cyr:
                ch = _CYR_MAP.get(ch, ch)
            elif fold or (fold_cg and 0x0370 <= ord(ch) <= 0x04FF):
                ch = _latin_lookalike(ch, upper) or ch
            u = ord(ch)
            if latin_line:
                replaced = False
                for z in _DIGIT_ZEROS:
                    if z <= u < z + 10:
                        chars_out.append(chr(ord("0") + (u - z)))
                        replaced = True
                        break
                if replaced:
                    continue
            chars_out.append(ch)
        out_words.append("".join(chars_out))
    return " ".join(out_words)


def is_short_token(text: str) -> bool:
    t = text.strip()
    return (
        bool(t)
        and len(t) <= 6
        and not any(ch.isspace() for ch in t)
        and any(ch.isalnum() for ch in t)
    )


def is_junk(text: str, conf: float) -> bool:
    alnum = sum(1 for ch in text if ch.isalnum())
    return alnum == 0 or (alnum <= 2 and conf < 0.8)


def _long_lines(boxes: Sequence[np.ndarray]) -> int:
    count = 0
    for q in boxes:
        x0, y0, x1, y1 = _quad_extent(q)
        dx, dy = x1 - x0, y1 - y0
        if dx >= 30.0 and dx >= 3.0 * dy:
            count += 1
    return count


def _looks_sideways(boxes: Sequence[np.ndarray]) -> bool:
    return len(boxes) >= 15 and float(_long_lines(boxes)) < 0.25 * float(len(boxes))


def _mostly_tall(boxes: Sequence[np.ndarray]) -> bool:
    tall = 0
    for q in boxes:
        x0, y0, x1, y1 = _quad_extent(q)
        if (y1 - y0) > 1.5 * (x1 - x0):
            tall += 1
    return len(boxes) >= 4 and tall * 10 >= len(boxes) * 4


def _reading_frame(
    q: np.ndarray, flip: bool, sideways: bool, orig_w: int
) -> np.ndarray:
    p = q.copy()
    if flip:
        p = p[[2, 3, 0, 1]].copy()
    if sideways:
        mapped = np.empty_like(p)
        mapped[:, 0] = float(orig_w) - 1.0 - p[:, 1]
        mapped[:, 1] = p[:, 0]
        p = mapped
    return p


def _otsu_threshold(values: np.ndarray) -> int:
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    n = max(1.0, float(hist.sum()))
    probs = hist / n
    cum_w = np.cumsum(probs)
    cum_mu = np.cumsum(probs * np.arange(256, dtype=np.float64))
    mu_t = cum_mu[-1]
    denom = cum_w * (1.0 - cum_w)
    valid = denom > 0.0
    sigma = np.full(256, -np.inf, dtype=np.float64)
    sigma[valid] = ((mu_t * cum_w[valid] - cum_mu[valid]) ** 2) / denom[valid]
    return int(np.argmax(sigma))


def _rule_columns(
    gray: np.ndarray,
    xa: int,
    xb: int,
    y0: float,
    y1: float,
    thr: int,
) -> set[int]:
    gh, gw = gray.shape[:2]
    h = y1 - y0
    band = int(math.ceil(0.35 * h))
    top = int(y0)
    bot = int(math.ceil(y1))

    def _inked_share(x: int, ya: int, yb: int) -> float:
        ya_c = max(0, min(gh, ya))
        yb_c = max(0, min(gh, yb))
        if yb_c <= ya_c or x < 0 or x >= gw:
            return 0.0
        col = gray[ya_c:yb_c, x]
        return float(np.count_nonzero(col < thr)) / float(yb_c - ya_c)

    solid = [
        _inked_share(x, top, bot) >= 0.9
        and _inked_share(x, top - band, top) >= 0.8
        and _inked_share(x, bot, bot + band) >= 0.8
        for x in range(xa, xb)
    ]
    max_w = max(3, int(math.ceil(0.15 * h)))
    flank = max(3, int(math.ceil(0.25 * h)))
    out: set[int] = set()
    i = 0
    while i < len(solid):
        if not solid[i]:
            i += 1
            continue
        start = i
        while i < len(solid) and solid[i]:
            i += 1
        rs = xa + start
        re_x = xa + i

        def _blank_side(fr: int, to: int) -> bool:
            if to <= fr:
                return False
            blanks = sum(1 for x in range(fr, to) if _inked_share(x, top, bot) < 0.1)
            return blanks * 2 >= (to - fr)

        if (
            (i - start) <= max_w
            and _blank_side(rs - flank, rs)
            and _blank_side(re_x, re_x + flank)
        ):
            pad = max(2, int(math.ceil(0.06 * h)))
            out.update(range(rs - pad, re_x + pad))
    return out


def split_gutters(img: np.ndarray, boxes: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Split near-horizontal line boxes that span across a multi-column gutter."""
    if len(boxes) < 3:
        return list(boxes)
    if img.ndim == 3:
        gray = img.mean(axis=2).astype(np.uint8)
    else:
        gray = img
    gh, gw = gray.shape[:2]
    ext = [_quad_extent(q) for q in boxes]
    gutter_min = 0.4
    out: list[np.ndarray] = []

    for i, q in enumerate(boxes):
        x0, y0, x1, y1 = ext[i]
        h = y1 - y0
        tilt = abs(float(q[1, 1] - q[0, 1]))
        if h < 6.0 or (x1 - x0) < 4.0 * h or tilt > 0.25 * h:
            out.append(q)
            continue
        ya = max(0, min(gh, int(y0 + 0.15 * h)))
        yb = max(0, min(gh, int(math.ceil(y1 - 0.15 * h))))
        xa = max(0, int(x0))
        xb = min(gw, int(math.ceil(x1)))
        if yb <= ya or xb <= xa:
            out.append(q)
            continue
        patch = gray[ya:yb, xa:xb]
        if int(patch.max()) - int(patch.min()) < 60:
            out.append(q)
            continue
        thr = _otsu_threshold(patch)
        rule = _rule_columns(gray, xa, xb, y0, y1, thr)
        col_ink = np.any(patch < thr, axis=0)
        if rule:
            for rx in rule:
                if xa <= rx < xb:
                    col_ink[rx - xa] = False
        idx = np.nonzero(col_ink)[0]
        if len(idx) < 2:
            out.append(q)
            continue

        cy = 0.5 * (y0 + y1)
        tol = 0.6 * h
        cuts: list[tuple[float, float]] = []
        for g in range(len(idx) - 1):
            if float(idx[g + 1] - idx[g]) <= gutter_min * h:
                continue
            a = float(xa + int(idx[g]) + 1)
            b = float(xa + int(idx[g + 1]))
            left_c = 0
            right_c = 0
            for j, (ex0, ey0, ex1, ey1) in enumerate(ext):
                if j == i:
                    continue
                eh = ey1 - ey0
                if abs(0.5 * (ey0 + ey1) - cy) < 25.0 * h and 0.5 * h < eh < 2.0 * h:
                    if abs(ex0 - b) < tol:
                        left_c += 1
                    if abs(ex1 - a) < tol:
                        right_c += 1
            if (
                left_c < 1
                or right_c < 1
                or (left_c + right_c) < 3
                or (a - x0) < 3.0 * h
            ):
                continue
            margin = max(1, int((b - a) * 0.25))
            sa = int(a + margin)
            sb = int(b - margin)
            if sb <= sa:
                continue
            ok = 0
            bad = 0
            for j, (ex0, ey0, ex1, ey1) in enumerate(ext):
                if j == i:
                    continue
                eh = ey1 - ey0
                if abs(0.5 * (ey0 + ey1) - cy) > 4.0 * h or not (
                    0.5 * h < eh < 2.0 * h
                ):
                    continue
                if ex1 <= sa or ex0 >= sb:
                    ok += 1
                    continue
                ra = max(0, min(gh, int(ey0 + 0.15 * eh)))
                rb = max(0, min(gh, int(math.ceil(ey1 - 0.15 * eh))))
                ca = max(0, min(gw, sa))
                cb = max(0, min(gw, sb))
                if rb > ra and cb > ca:
                    sub = gray[ra:rb, ca:cb] < thr
                    if rule:
                        mask_cols = [
                            c_idx for c_idx in range(ca, cb) if c_idx not in rule
                        ]
                        inked = bool(mask_cols and np.any(gray[ra:rb, mask_cols] < thr))
                    else:
                        inked = bool(np.any(sub))
                else:
                    inked = False
                if inked:
                    bad += 1
                else:
                    ok += 1
            if ok >= 2 and (bad == 0 or (bad == 1 and ok >= 3)):
                cuts.append((a, b))

        if not cuts:
            out.append(q)
            continue
        pad = 0.15 * h
        edges = [x0]
        for a, b in cuts:
            edges.append(a + pad)
            edges.append(b - pad)
        edges.append(x1)
        for k in range(0, len(edges) - 1, 2):
            s_val, e_val = edges[k], edges[k + 1]
            if e_val - s_val > 0.5 * h:
                out.append(
                    np.array(
                        [[s_val, y0], [e_val, y0], [e_val, y1], [s_val, y1]],
                        dtype=np.float32,
                    )
                )
    return out


def _word_boxes(
    text: str,
    spans: Sequence[tuple[float, float]],
    pts: np.ndarray,
) -> tuple[OCRWord, ...]:
    words = text.split()
    if len(words) < 2 or len(words) != len(spans):
        return ()
    p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
    out: list[OCRWord] = []
    for word, (f0, f1) in zip(words, spans):
        c0 = p0 + (p1 - p0) * f0
        c1 = p0 + (p1 - p0) * f1
        c2 = p3 + (p2 - p3) * f1
        c3 = p3 + (p2 - p3) * f0
        xs = (float(c0[0]), float(c1[0]), float(c2[0]), float(c3[0]))
        ys = (float(c0[1]), float(c1[1]), float(c2[1]), float(c3[1]))
        out.append(
            OCRWord(
                text=word,
                bbox=(min(xs), min(ys), max(xs), max(ys)),
            )
        )
    return tuple(out)


def _tile_starts(n: int, size: int, overlap: int) -> list[int]:
    if n <= size or size <= overlap:
        return [0]
    k = math.ceil((n - overlap) / (size - overlap))
    step = float(n - size) / float(k - 1)
    return [int(round(i * step)) for i in range(k)]


def _tile_core(starts: Sequence[int], i: int, n: int, size: int) -> tuple[float, float]:
    lo = 0.0 if i == 0 else 0.5 * (starts[i] + min(starts[i - 1] + size, n))
    hi = (
        float(n)
        if i + 1 == len(starts)
        else 0.5 * (starts[i + 1] + min(starts[i] + size, n))
    )
    return lo, hi


def _trigrams(text: str) -> Counter[str]:
    chars = "".join(ch.lower() for ch in text if ch.isalnum())
    if len(chars) < 3:
        return Counter()
    return Counter(chars[i : i + 3] for i in range(len(chars) - 2))


def _cut_text(text: str, at: float, head: bool) -> str:
    n = len(text)
    k = min(n, int(round(max(0.0, min(1.0, at)) * n)))
    boundaries = [i for i in range(n + 1) if i == 0 or i == n or text[i - 1] == " "]
    split_idx = min(boundaries, key=lambda idx: abs(idx - k)) if boundaries else k
    return text[:split_idx] if head else text[split_idx:]


def _dedup_tiled(items: Sequence[tuple[OCRLine, bool]]) -> list[OCRLine]:
    ordered = sorted(items, key=lambda pair: (pair[1], -len(pair[0].text)))
    kept: list[list[Any]] = []  # [OCRLine, cut, trigrams]

    def _overlaps(a: OCRLine, b: OCRLine) -> bool:
        return (
            a.bbox[0] < b.bbox[2]
            and b.bbox[0] < a.bbox[2]
            and a.bbox[1] < b.bbox[3]
            and b.bbox[1] < a.bbox[3]
        )

    def _same_line(a: OCRLine, b: OCRLine) -> bool:
        v = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
        return v > 0.5 * min(a.height, b.height)

    def _side_by_side(a: OCRLine, b: OCRLine) -> bool:
        tol = 4.0
        ov = a.bbox[0] < b.bbox[2] and b.bbox[0] < a.bbox[2]
        a_sp = a.bbox[0] <= b.bbox[0] + tol and a.bbox[2] >= b.bbox[2] - tol
        b_sp = b.bbox[0] <= a.bbox[0] + tol and b.bbox[2] >= a.bbox[2] - tol
        return ov and not a_sp and not b_sp

    def _agree_in_overlap(a: OCRLine, b: OCRLine) -> bool:
        left, right = (a, b) if a.bbox[0] <= b.bbox[0] else (b, a)
        lw = max(1.0, left.width)
        rw = max(1.0, right.width)
        tail = _cut_text(left.text, (right.bbox[0] - left.bbox[0]) / lw, head=False)
        head = _cut_text(right.text, (left.bbox[2] - right.bbox[0]) / rw, head=True)
        gt, gh = _trigrams(tail), _trigrams(head)
        n_tri = min(sum(gt.values()), sum(gh.values()))
        if n_tri == 0:
            return False
        shared = sum(min(c, gh.get(tri, 0)) for tri, c in gt.items())
        return shared * 2 >= n_tri

    def _stitch(a: OCRLine, b: OCRLine) -> OCRLine:
        left, right = (a, b) if a.bbox[0] <= b.bbox[0] else (b, a)
        seam = 0.5 * (right.bbox[0] + left.bbox[2])
        if left.words and right.words:
            words = tuple(
                [w for w in left.words if 0.5 * (w.bbox[0] + w.bbox[2]) < seam]
                + [w for w in right.words if 0.5 * (w.bbox[0] + w.bbox[2]) >= seam]
            )
            text = " ".join(w.text for w in words)
        else:
            l_txt = _cut_text(
                left.text,
                (seam - left.bbox[0]) / max(1.0, left.width),
                head=True,
            )
            r_txt = _cut_text(
                right.text,
                (seam - right.bbox[0]) / max(1.0, right.width),
                head=False,
            )
            text = f"{l_txt.rstrip()} {r_txt.lstrip()}".strip()
            words = ()
        bbox = (
            min(left.bbox[0], right.bbox[0]),
            min(left.bbox[1], right.bbox[1]),
            max(left.bbox[2], right.bbox[2]),
            max(left.bbox[3], right.bbox[3]),
        )
        nl = float(max(1, len(left.text)))
        nr = float(max(1, len(right.text)))
        conf = (left.confidence * nl + right.confidence * nr) / (nl + nr)
        poly = (
            (bbox[0], bbox[1]),
            (bbox[2], bbox[1]),
            (bbox[2], bbox[3]),
            (bbox[0], bbox[3]),
        )
        return OCRLine(
            text=text,
            bbox=bbox,
            confidence=conf,
            polygon=poly,
            words=words,
            script=left.script,
            faint=False,
        )

    for line, cut in ordered:
        stitched = False
        for slot in kept:
            k_line, k_cut, _ = slot
            if (
                (cut or k_cut)
                and _same_line(line, k_line)
                and _side_by_side(line, k_line)
                and _agree_in_overlap(line, k_line)
            ):
                merged = _stitch(k_line, line)
                slot[0] = merged
                slot[1] = False
                slot[2] = _trigrams(merged.text)
                stitched = True
                break
        if stitched:
            continue
        tri = _trigrams(line.text)
        n_tri = sum(tri.values())
        is_dup = n_tri > 0 and any(
            _overlaps(line, slot[0])
            and sum(min(c, slot[2].get(t, 0)) for t, c in tri.items()) >= 0.6 * n_tri
            for slot in kept
        )
        if not is_dup:
            kept.append([line, cut, tri])
    return [slot[0] for slot in kept]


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
        big_h, big_w = float(img_rgb.shape[0]), float(img_rgb.shape[1])
        s = min(float(long_side) / max(big_h, big_w, 1.0), 1.0)
        h = max(32, int(round(big_h * s / 32.0)) * 32)
        w = max(32, int(round(big_w * s / 32.0)) * 32)
        sx, sy = float(w) / max(big_w, 1.0), float(h) / max(big_h, 1.0)
        if w == img_rgb.shape[1] and h == img_rgb.shape[0]:
            small = img_rgb
        else:
            small = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_AREA)
        x = (small.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, ...]
        x = np.ascontiguousarray(x, dtype=np.float32)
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
        mask = prob_2d > self.thresh
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        boxes: list[np.ndarray] = []
        for lbl in range(1, int(num_labels)):
            if int(stats[lbl, cv2.CC_STAT_AREA]) < 2:
                continue
            cx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy0 = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            sub_mask = labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == lbl
            sub_prob = prob_2d[cy0 : cy0 + ch, cx0 : cx0 + cw]
            if float(sub_prob[sub_mask].mean()) < self.min_score:
                continue
            pts_list: list[tuple[float, float]] = []
            for row_i in range(ch):
                xs = np.nonzero(sub_mask[row_i])[0]
                if xs.size == 0:
                    continue
                lx = float(cx0 + int(xs[0]))
                rx = float(cx0 + int(xs[-1])) + 1.0
                ry = float(cy0 + row_i)
                pts_list.extend(
                    (
                        (lx * stride, ry * stride),
                        (lx * stride, (ry + 1.0) * stride),
                        (rx * stride, ry * stride),
                        (rx * stride, (ry + 1.0) * stride),
                    )
                )
            if not pts_list:
                continue
            pts_np = np.asarray(pts_list, dtype=np.float32)
            (rcx, rcy), (rw, rh), angle = cv2.minAreaRect(pts_np)
            w_is_horizontal = abs(((float(angle) + 90.0) % 180.0) - 90.0) < 45.0
            kernel_h = float(rh) if w_is_horizontal else float(rw)
            line_h = kernel_h / (1.0 - 2.0 * _SHRINK)
            expand = 2.0 * _SHRINK * line_h
            quad = cv2.boxPoints(
                (
                    (float(rcx), float(rcy)),
                    (float(rw) + expand, float(rh) + expand),
                    float(angle),
                )
            )
            quad[:, 0] = np.clip(quad[:, 0] / sx, 0.0, float(big_w))
            quad[:, 1] = np.clip(quad[:, 1] / sy, 0.0, float(big_h))
            boxes.append(order_quad(quad))

        if self.merge > 0.0:
            boxes = merge_collinear(boxes, self.merge)
        boxes = _sort_reading_quads(boxes)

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
        pad = 0.35
        lines = [_quad_extent(q) for q in boxes]
        rows = [
            ext
            for q, ext in zip(boxes, lines)
            if abs(float(q[1, 1] - q[0, 1])) <= 0.1 * (ext[2] - ext[0])
        ]
        if not rows:
            return []
        weak = (prob_2d > _FAINT_THRESH).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            weak, connectivity=4
        )
        cands: list[tuple[float, np.ndarray]] = []
        for lbl in range(1, int(num_labels)):
            cx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            cy0 = int(stats[lbl, cv2.CC_STAT_TOP])
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            sub_c = labels[cy0 : cy0 + ch, cx0 : cx0 + cw] == lbl
            if bool(np.any(mask[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_c])):
                continue
            x0 = float(cx0) * stride / sx
            y0 = float(cy0) * stride / sy
            x1 = float(cx0 + cw) * stride / sx
            y1 = float(cy0 + ch) * stride / sy
            cy = 0.5 * (y0 + y1)
            matching_rows = [
                r
                for r in rows
                if r[1] + 0.25 * (r[3] - r[1]) <= cy <= r[3] - 0.25 * (r[3] - r[1])
            ]
            if not matching_rows:
                continue
            best_row = min(matching_rows, key=lambda r: abs(r[1] + r[3] - 2.0 * cy))
            rh = best_row[3] - best_row[1]
            if (y1 - y0) > 0.8 * rh or (x1 - x0) > 1.5 * rh:
                continue
            bx0 = max(0.0, x0 - pad * rh)
            bx1 = min(float(img_w), x1 + pad * rh)
            by0 = max(0.0, best_row[1])
            by1 = min(float(img_h), best_row[3])
            area = max(1e-6, (bx1 - bx0) * (by1 - by0))
            covered = any(
                max(0.0, min(bx1, l_ext[2]) - max(bx0, l_ext[0]))
                * max(0.0, min(by1, l_ext[3]) - max(by0, l_ext[1]))
                > 0.2 * area
                for l_ext in lines
            )
            if covered:
                continue
            peak = float(prob_2d[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_c].max())
            quad = np.array(
                [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32
            )
            cands.append((peak, quad))
        cands.sort(key=lambda item: item[0], reverse=True)
        return [q for _, q in cands[:_FAINT_MAX]]

    def _adaptive_side(
        self, boxes: Sequence[np.ndarray], scale: float, img_rgb: np.ndarray
    ) -> tuple[int, float] | None:
        if not self.adaptive or len(boxes) < 8:
            return None
        hs: list[tuple[float, float]] = []
        for q in boxes:
            hq = _quad_height(q) * scale
            if hq >= _ADAPTIVE_MIN_TEXT_H:
                length = float(np.hypot(q[1, 0] - q[0, 0], q[1, 1] - q[0, 1]))
                hs.append((hq, length))
        if not hs:
            return None
        hs.sort(key=lambda item: item[0])
        total_len = sum(item[1] for item in hs)
        acc = 0.0
        h_q = hs[-1][0]
        for hk, length in hs:
            acc += length
            if acc >= _ADAPTIVE_QUANTILE * total_len:
                h_q = hk
                break
        if h_q >= _ADAPTIVE_MIN_H:
            return None
        page_area = float(max(1, img_rgb.shape[0] * img_rgb.shape[1]))
        cover = (
            sum(
                (ext[2] - ext[0]) * (ext[3] - ext[1])
                for q in boxes
                if _ADAPTIVE_MIN_TEXT_H <= _quad_height(q) * scale < _ADAPTIVE_MIN_H
                for ext in (_quad_extent(q),)
            )
            / page_area
        )
        if cover < _ADAPTIVE_MIN_COVER:
            return None
        side = min(int(self.long_side * _ADAPTIVE_TARGET_H / h_q), _ADAPTIVE_MAX_SIDE)
        side = (side // 32) * 32
        side = min(side, max(img_rgb.shape[0], img_rgb.shape[1]))
        if float(side) < float(self.long_side) * _ADAPTIVE_MIN_GAIN:
            return None
        return side, h_q / max(scale, 1e-6)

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
        if max(img_rgb.shape[0], img_rgb.shape[1]) <= _ADAPTIVE_MAX_SIDE:
            return False
        boxes, scale, _ = first
        if len(boxes) < _TILE_MIN_BOXES:
            return False
        hs = sorted((_quad_extent(q)[3] - _quad_extent(q)[1]) * scale for q in boxes)
        page_area = float(max(1, img_rgb.shape[0] * img_rgb.shape[1]))
        cover = (
            sum(
                (ext[2] - ext[0]) * (ext[3] - ext[1])
                for q in boxes
                for ext in (_quad_extent(q),)
            )
            / page_area
        )
        return hs[len(hs) // 2] <= _TILE_MAX_MEDIAN_H and cover >= _TILE_MIN_TEXT_COVER


class _OcriaRouter:
    def __init__(self, session: Any) -> None:
        self.session = session

    @staticmethod
    def _prep_crop(crop: np.ndarray) -> np.ndarray:
        gray = _prep_line_gray(crop, 8, 1_000_000)
        gw = gray.shape[1]
        if gw < _ROUTER_W:
            reps = (_ROUTER_W + gw - 1) // gw
            tiled = np.tile(gray, (1, reps))[:, :_ROUTER_W]
        else:
            tiled = gray[:, :_ROUTER_W]
        return (tiled.astype(np.float32) / 127.5) - 1.0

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
            maxw = max(lines[i].shape[1] for i in batch_idx)
            padded_w = ((maxw + _REC_BUCKET_W - 1) // _REC_BUCKET_W) * _REC_BUCKET_W
            x = np.ones((len(batch_idx), 1, _REC_H, padded_w), dtype=np.float32)
            for j, i in enumerate(batch_idx):
                line_img = lines[i]
                lw = line_img.shape[1]
                x[j, 0, :, :lw] = (line_img.astype(np.float64) / 127.5 - 1.0).astype(
                    np.float32
                )
            ids_out, conf_out = self.session.run(["ids", "conf"], {"x": x})
            ids_arr = np.asarray(ids_out, dtype=np.int64)
            conf_arr = np.asarray(conf_out, dtype=np.float32)
            t_all = int(ids_arr.shape[1])
            for j, i in enumerate(batch_idx):
                lw = lines[i].shape[1]
                t_steps = min(lw // self.stride, t_all)
                prev = 0
                chars_out: list[str] = []
                confs: list[float] = []
                spans: list[list[int]] = []
                in_word = False
                row_ids = ids_arr[j]
                row_conf = conf_arr[j]
                for k in range(t_steps):
                    c = int(row_ids[k])
                    if c != 0 and c != prev:
                        char_idx = c - 1
                        if 0 <= char_idx < len(self.chars):
                            token = self.chars[char_idx]
                            chars_out.append(token)
                            if not token.strip():
                                in_word = False
                            elif in_word and spans:
                                spans[-1][1] = k
                            else:
                                spans.append([k, k])
                                in_word = True
                        confs.append(float(row_conf[k]))
                    prev = c

                text = "".join(chars_out)
                word_spans: list[tuple[float, float]] = []
                if self.visual_rtl and any(_is_rtl_char(ch) for ch in text):
                    text = _visual_to_logical_rtl(text)
                else:
                    wl = float(max(1, lw))
                    px = float(self.stride)
                    for a_k, b_k in spans:
                        x0 = max(0.0, float(a_k) * px - px) / wl
                        x1 = min(wl, float(b_k + 1) * px + px) / wl
                        word_spans.append((x0, x1))
                mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
                out[i] = (text, mean_conf, word_spans)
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
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                finite = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
                max_val = float(finite.max()) if finite.size else 0.0
                if max_val <= 1.0 + 1e-6:
                    arr = np.clip(finite * 255.0, 0.0, 255.0).astype(np.uint8)
                elif max_val > 255.0:
                    scale = 255.0 / max_val
                    arr = np.clip(finite * scale, 0.0, 255.0).astype(np.uint8)
                else:
                    arr = np.clip(finite, 0.0, 255.0).astype(np.uint8)
            elif arr.dtype == np.uint16:
                max_val = int(arr.max()) if arr.size else 0
                if max_val > 4095:
                    arr = (arr >> 8).astype(np.uint8)
                elif max_val > 255:
                    scale = 255.0 / float(max_val)
                    arr = np.clip(arr.astype(np.float32) * scale, 0.0, 255.0).astype(
                        np.uint8
                    )
                else:
                    arr = arr.astype(np.uint8)
            elif np.issubdtype(arr.dtype, np.integer):
                max_val = int(arr.max()) if arr.size else 0
                if max_val > 255:
                    scale = 255.0 / float(max_val)
                    arr = np.clip(arr.astype(np.float32) * scale, 0.0, 255.0).astype(
                        np.uint8
                    )
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return np.ascontiguousarray(arr)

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
            pts = (
                _reading_frame(quad, flip, sideways, orig_w)
                if self._opts.auto_orient
                else quad
            )
            x0, y0, x1, y1 = _quad_extent(pts)
            upright = (
                not flip
                and not sideways
                and float(pts[1, 0]) > float(pts[0, 0])
                and abs(float(pts[1, 1] - pts[0, 1]))
                < 0.2 * float(pts[1, 0] - pts[0, 0])
            )
            words = _word_boxes(text, spans, pts) if upright else ()
            script_idx = 0 if (0 < gi < 4 and self._recs[gi] is self._recs[0]) else gi
            results.append(
                OCRLine(
                    text=text,
                    bbox=(
                        math.trunc(x0),
                        math.trunc(y0),
                        math.trunc(x1),
                        math.trunc(y1),
                    ),
                    confidence=float(conf),
                    polygon=tuple((float(p[0]), float(p[1])) for p in pts),
                    words=words,
                    script=(
                        OCRIA_SCRIPT_GROUPS[script_idx]
                        if 0 <= script_idx < 4
                        else "latin"
                    ),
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

            def _inside(r: OCRLine) -> bool:
                gx = 0.5 * (r.bbox[0] + r.bbox[2])
                gy = 0.5 * (r.bbox[1] + r.bbox[3])
                return (
                    x0 <= gx <= x1
                    and y0 <= gy <= y1
                    and r.height >= _LARGE_PIECE_H * (y1 - y0)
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
            upright = float(pts[1, 0]) > float(pts[0, 0]) and abs(
                float(pts[1, 1] - pts[0, 1])
            ) < 0.2 * float(pts[1, 0] - pts[0, 0])
            words = _word_boxes(text, spans, pts) if upright else ()
            out.append(
                OCRLine(
                    text=text,
                    bbox=(
                        math.trunc(x0),
                        math.trunc(y0),
                        math.trunc(x1),
                        math.trunc(y1),
                    ),
                    confidence=float(conf),
                    polygon=tuple((float(p[0]), float(p[1])) for p in pts),
                    words=words,
                    script=OCRIA_SCRIPT_GROUPS[gi] if 0 <= gi < 4 else "latin",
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

        dx = 0.0
        dy = 0.0
        active_roi = roi if roi is not None else self._opts.roi
        if active_roi is not None:
            rx1, ry1, rx2, ry2 = active_roi
            rx1 = max(0, min(iw, int(rx1)))
            ry1 = max(0, min(ih, int(ry1)))
            rx2 = max(0, min(iw, int(rx2)))
            ry2 = max(0, min(ih, int(ry2)))
            if rx2 - rx1 < 2 or ry2 - ry1 < 2:
                return []
            img = np.ascontiguousarray(img[ry1:ry2, rx1:rx2])
            dx, dy = float(rx1), float(ry1)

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
        if self._layout_net is not None and raw_lines:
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
                if self._layout_net is not None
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
    "PinnedOcriaArtifact",
    "ROUTER_FILE",
    "OcriaNanoOnnxEngine",
    "artifacts_for_scripts",
    "clean_latin",
    "clear_ocria_engine_cache",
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
