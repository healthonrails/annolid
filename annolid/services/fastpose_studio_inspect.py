"""Hardware detection, source/checkpoint inspection, and model discovery for FastPose Studio.

All optional ML dependencies (``torch``, ``onnx``, ``onnxruntime``, ``cv2``)
are imported lazily inside functions.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

from annolid.services.fastpose_studio_models import (
    FastPoseHardwareSummary,
    FastPoseModelInfo,
    FastPoseSourceSummary,
    _IMAGE_EXTS,
    _VIDEO_EXTS,
)
from annolid.utils.runs import shared_runs_root

logger = logging.getLogger(__name__)

__all__ = [
    "_detect_perf_cores",
    "_estimate_median_animal_span_frac",
    "_is_image_file",
    "_is_video_file",
    "_parse_input_size",
    "_sample_native_hw",
    "detect_fastpose_hardware_summary",
    "discover_fastpose_models",
    "generate_fastpose_demo_dataset",
    "inspect_fastpose_checkpoint",
    "inspect_fastpose_source",
]


# Helpers
# ---------------------------------------------------------------------------
def _parse_input_size(
    raw: str,
    *,
    native_hw: Optional[Tuple[int, int]] = None,
    target_long_side: int = 320,
) -> Tuple[int, int]:
    text = str(raw or "auto").strip().lower()
    if not text or text == "auto":
        if native_hw is not None:
            from annolid.pose.dataset import recommend_input_size

            return recommend_input_size(native_hw, target_long_side=target_long_side)
        return (256, 256)
    if "x" in text:
        sh, sw = text.split("x", 1)
        h = max(64, (int(sh.strip()) // 16) * 16)
        w = max(64, (int(sw.strip()) // 16) * 16)
        return (h, w)
    sz = max(64, (int(text) // 16) * 16)
    return (sz, sz)


def _is_video_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _VIDEO_EXTS


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _IMAGE_EXTS


def _detect_perf_cores() -> Optional[int]:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        ).strip()
        val = int(out)
        return val if val > 0 else None
    except Exception:
        return None


def detect_fastpose_hardware_summary() -> FastPoseHardwareSummary:
    """Detect available accelerators, P-cores, and ONNX Runtime providers safely."""
    cpu_count = int(os.cpu_count() or 1)
    perf_cores = _detect_perf_cores()
    torch_ok = importlib.util.find_spec("torch") is not None
    cuda_ok = False
    mps_ok = False
    if torch_ok:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            mps_ok = bool(
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            )
        except (ImportError, OSError, RuntimeError, AttributeError):
            logger.debug(
                "Failed to probe PyTorch accelerator availability for FastPose",
                exc_info=True,
            )
    rec_dev = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")

    onnx_ok = importlib.util.find_spec("onnx") is not None
    ort_ok = importlib.util.find_spec("onnxruntime") is not None
    provs: Tuple[str, ...] = ()
    if ort_ok:
        try:
            import onnxruntime as ort

            provs = tuple(str(p) for p in ort.get_available_providers())
        except Exception:
            provs = ()

    plat = f"{platform.system()} {platform.machine()}"
    return FastPoseHardwareSummary(
        platform_label=plat,
        cpu_count=cpu_count,
        perf_cores=perf_cores,
        recommended_device=rec_dev,
        torch_available=torch_ok,
        cuda_available=cuda_ok,
        mps_available=mps_ok,
        onnx_available=onnx_ok,
        onnxruntime_available=ort_ok,
        ort_providers=provs,
    )


def _sample_native_hw(samples: Sequence[Any]) -> Optional[Tuple[int, int]]:
    import cv2

    for s in samples:
        if getattr(s, "image_rgb", None) is not None:
            arr = s.image_rgb
            return (int(arr.shape[0]), int(arr.shape[1]))
        p = getattr(s, "image_path", None)
        if p is not None and Path(p).is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                return (int(img.shape[0]), int(img.shape[1]))
    return None


def generate_fastpose_demo_dataset(
    output_dir: str | Path,
    *,
    multi_animal: bool = False,
    num_frames: int = 48,
    image_size: Tuple[int, int] = (256, 256),
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a synthetic pose dataset + matching demo `.mp4` video for quick end-to-end tutorials."""
    import cv2

    from annolid.pose.synthetic import (
        SyntheticPoseDatasetSpec,
        generate_synthetic_pose_dataset,
    )

    out_root = Path(output_dir).expanduser().resolve()
    ds_dir = out_root / "dataset"
    out_root.mkdir(parents=True, exist_ok=True)
    art = generate_synthetic_pose_dataset(
        ds_dir,
        SyntheticPoseDatasetSpec(
            num_frames=max(16, int(num_frames)),
            image_size=(int(image_size[0]), int(image_size[1])),
            min_animals=2 if multi_animal else 1,
            max_animals=2 if multi_animal else 1,
            negative_fraction=0.08,
            allow_close_interaction=bool(multi_animal),
            seed=int(seed),
            dataset_name="demo_multi_mouse" if multi_animal else "demo_single_mouse",
        ),
    )

    # Also stitch the last 16 rendered frames into a real .mp4 clip for Tab 2 video inference!
    img_paths = sorted(ds_dir.glob("*.png"))
    clip_frames = img_paths[-min(16, len(img_paths)) :]
    video_path = out_root / "demo_clip.mp4"
    if clip_frames:
        first = cv2.imread(str(clip_frames[0]), cv2.IMREAD_COLOR)
        if first is not None:
            h, w = first.shape[:2]
            writer = cv2.VideoWriter(
                str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h)
            )
            try:
                for p in clip_frames:
                    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if bgr is not None:
                        writer.write(bgr)
            finally:
                writer.release()

    return {
        "output_dir": str(out_root),
        "dataset_dir": str(ds_dir),
        "video_path": str(video_path) if video_path.is_file() else None,
        "pose_schema_path": str(art.pose_schema_path),
        "num_frames": int(art.num_frames),
        "num_negative_frames": int(art.num_negative_frames),
        "multi_animal": bool(multi_animal),
        "image_size": [int(image_size[0]), int(image_size[1])],
    }


def _estimate_median_animal_span_frac(
    samples: Sequence[Any], native_hw: Optional[Tuple[int, int]]
) -> Optional[float]:
    """Estimate median animal span as a fraction of the frame's longer dimension."""
    if not samples or native_hw is None:
        return None
    denom = float(max(int(native_hw[0]), int(native_hw[1])))
    if denom <= 0.0:
        return None
    spans: List[float] = []
    for s in samples:
        kps = getattr(s, "keypoints_xyv", None)
        if kps is None or getattr(kps, "ndim", 0) != 3 or kps.shape[0] == 0:
            continue
        for i in range(kps.shape[0]):
            vis = kps[i, :, 2] > 0.0
            if int(vis.sum()) < 2:
                continue
            xs = kps[i, vis, 0]
            ys = kps[i, vis, 1]
            span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
            if span > 1.0:
                spans.append(span / denom)
    if not spans:
        return None
    spans.sort()
    mid = len(spans) // 2
    med = spans[mid] if len(spans) % 2 == 1 else 0.5 * (spans[mid - 1] + spans[mid])
    return round(float(med), 4)


def inspect_fastpose_source(
    source_path: str | Path,
    *,
    pose_schema: Optional[str | Path] = None,
    max_video_samples: int = 120,
) -> FastPoseSourceSummary:
    """Inspect a dataset folder/file or video+annotations source before training."""
    from annolid.annotation.pose_schema import find_pose_schema_in_dir
    from annolid.pose.dataset import (
        PoseAugmentConfig,
        adapt_augment_config_for_samples,
        infer_pose_metadata,
        load_pose_samples,
        load_video_pose_samples,
        recommend_input_size,
    )

    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Training source not found: {src}")

    notes: List[str] = []
    if _is_video_file(src):
        source_kind = "video"
        samples, schema, _gt = load_video_pose_samples(
            src,
            pose_schema=pose_schema,
            max_samples=max(16, int(max_video_samples)),
        )
        schema_path_found = (
            Path(pose_schema).expanduser().resolve()
            if pose_schema
            else find_pose_schema_in_dir(src.parent, search_parent=True)
        )
    else:
        source_kind = "dataset"
        samples, schema = load_pose_samples(
            src, pose_schema=pose_schema, include_negative_frames=True
        )
        schema_path_found = (
            Path(pose_schema).expanduser().resolve()
            if pose_schema
            else find_pose_schema_in_dir(
                src if src.is_dir() else src.parent, search_parent=True
            )
        )

    if not samples:
        raise ValueError(f"No valid pose annotations found in: {src}")

    mode, kp_names, _edges, _sym = infer_pose_metadata(
        samples, schema, requested_mode="auto"
    )
    neg_count = sum(1 for s in samples if getattr(s, "is_negative", False))
    native_hw = _sample_native_hw(samples)
    span_frac = _estimate_median_animal_span_frac(samples, native_hw)
    target_long = (
        384 if (mode == "multi" and native_hw and max(native_hw) >= 640) else 256
    )
    if (
        span_frac is not None
        and span_frac < 0.07
        and native_hw is not None
        and max(native_hw) >= 512
    ):
        target_long = max(target_long, 320)
    rec_hw = (
        recommend_input_size(native_hw, target_long_side=target_long)
        if native_hw is not None
        else (256, 256)
    )

    adapted = adapt_augment_config_for_samples(samples, PoseAugmentConfig())
    if adapted.vflip_prob == 0.0:
        orient_txt = (
            f"Tethered / side-view orientation detected (auto-aug limits rotation "
            f"to ±{adapted.rotation_deg:.0f}°, vflip OFF)"
        )
        rec_preset = "insect_compact" if mode == "single" else "multi_peak_accuracy"
    else:
        orient_txt = "Free-roaming 360° orientation detected (full ±180° + flip aug)"
        if mode == "multi":
            rec_preset = (
                "multi_v4_hrnet" if len(samples) >= 80 else "multi_peak_accuracy"
            )
        else:
            rec_preset = "single_cpu_fast"

    regime_parts: List[str] = []
    if span_frac is not None and span_frac < 0.07:
        msg = (
            f"Wide-field tiny-animal geometry ({span_frac * 100.0:.1f}% < 7% frame span): "
            "low-res single-stage risks Nyquist keypoint aliasing — raise input size (>=320) "
            "or use the 7.37 MB pure-CPU INT8 cascade (CascadePosePredictor, 38.6 FPS)."
        )
        notes.append(msg)
        regime_parts.append(msg)
    elif mode == "single" and len(kp_names) >= 8:
        regime_parts.append(
            "Single-animal multi-keypoint arena: use v4 ShuffleNetV2 Compact (279–303 FPS) "
            "or v4 ResNet-18 Compact (2.98 MB, 165 FPS, peak accuracy)."
        )
    elif mode == "multi":
        regime_parts.append(
            "Multi-animal scene: v4 HRNet-W18s s32 (4.83 MB, 85–92 FPS) or ResNet-18 "
            "(3.22 MB, 129–135 FPS); add Voronoi Re-ID for distinct coats or Cutie Audit for identical coats."
        )

    if len(samples) <= 50:
        low_n_msg = (
            f"Few-shot regime ({len(samples)} frames): enable Adaptive EMA (on by default) "
            "and consider panoptic Init Weights + Memory Replay for 5–50 frame transfer."
        )
        notes.append(low_n_msg)
        regime_parts.append(low_n_msg)

    if source_kind == "video":
        notes.append(
            "Video-direct loading uses chronological temporal train/val split with a dropped gap."
        )
    if neg_count > 0:
        notes.append(
            f"Detected {neg_count} negative (empty) frame(s) for focal false-positive suppression."
        )

    return FastPoseSourceSummary(
        source_path=str(src),
        source_kind=source_kind,
        num_samples=len(samples),
        num_negative_frames=neg_count,
        detected_mode=mode,
        keypoints=tuple(kp_names),
        native_hw=native_hw,
        recommended_input_hw=rec_hw,
        orientation_summary=orient_txt,
        recommended_preset=rec_preset,
        pose_schema_path=str(schema_path_found) if schema_path_found else None,
        notes=tuple(notes),
        median_animal_span_frac=span_frac,
        regime_recommendation=" ".join(regime_parts),
    )


def inspect_fastpose_checkpoint(weights_path: str | Path) -> FastPoseModelInfo:
    """Read metadata for a FastPose `.pt` checkpoint or `.onnx` model."""
    from annolid.pose.export import onnx_metadata_path_for

    p = Path(weights_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")

    size_mb = float(p.stat().st_size) / (1024.0 * 1024.0)
    run_dir = p.parent
    summary_path = run_dir / "train_summary.json"
    summary: Dict[str, Any] = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}

    cfg: Dict[str, Any] = {}
    backend_kind = "onnx" if p.suffix.lower() == ".onnx" else "torch"
    if backend_kind == "onnx":
        meta_p = onnx_metadata_path_for(p)
        if meta_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                cfg = dict(meta.get("config") or {})
            except Exception:
                cfg = {}
    if not cfg and isinstance(summary.get("config"), dict):
        cfg = dict(summary["config"])
    if not cfg and backend_kind == "torch":
        from annolid.utils.safe_torch_load import safe_torch_load

        payload = safe_torch_load(p, map_location="cpu")
        if isinstance(payload, dict) and isinstance(payload.get("config"), dict):
            cfg = dict(payload["config"])

    backbone = str(cfg.get("backbone") or "repres")
    mode = str(cfg.get("mode") or "single")
    in_sz = cfg.get("input_size") or [256, 256]
    if isinstance(in_sz, (list, tuple)) and len(in_sz) == 2:
        input_hw = (int(in_sz[0]), int(in_sz[1]))
    else:
        input_hw = (int(in_sz), int(in_sz))
    kps = tuple(str(k) for k in (cfg.get("keypoint_names") or ()))
    is_int8 = "int8" in p.stem.lower()
    tag = "ONNX INT8" if is_int8 else ("ONNX" if backend_kind == "onnx" else "PyTorch")
    display = f"{run_dir.name}/{p.name} [{backbone} · {mode} · {input_hw[0]}x{input_hw[1]} · {tag}]"

    return FastPoseModelInfo(
        path=str(p),
        display_name=display,
        backend_kind=backend_kind,
        backbone=backbone,
        mode=mode,
        input_size=input_hw,
        keypoints=kps,
        size_mb=round(size_mb, 3),
        run_dir=str(run_dir) if summary_path.is_file() else None,
        best_val_rmse_px=(
            float(summary["best_val_rmse_px"])
            if summary.get("best_val_rmse_px") is not None
            else None
        ),
        best_val_loss=(
            float(summary["best_val_loss"])
            if summary.get("best_val_loss") is not None
            else None
        ),
        num_parameters=(
            int(summary["num_parameters"])
            if summary.get("num_parameters") is not None
            else None
        ),
        is_int8=is_int8,
        subpixel_mode=str(cfg.get("subpixel_mode") or "centroid"),
        use_repvgg_heads=bool(cfg.get("use_repvgg_heads", False)),
        compact_heads=bool(cfg.get("compact_heads", False)),
    )


def discover_fastpose_models(
    extra_roots: Sequence[str | Path] = (),
    *,
    limit: int = 24,
) -> List[FastPoseModelInfo]:
    """Discover trained FastPose `.pt` / `.onnx` checkpoints under runs roots."""
    roots: List[Path] = []
    seen_roots: set[str] = set()
    candidates_roots: List[str | Path] = []
    try:
        candidates_roots.append(shared_runs_root())
    except OSError:
        pass
    candidates_roots.extend(extra_roots)
    for root in candidates_roots:
        if not root:
            continue
        try:
            rp = Path(root).expanduser().resolve()
            is_dir = rp.is_dir()
        except OSError:
            continue
        key = str(rp)
        if is_dir and key not in seen_roots:
            seen_roots.add(key)
            roots.append(rp)

    found: List[Tuple[float, Path]] = []
    seen_files: set[str] = set()
    for root in roots:
        # Look for FastPose train_summary.json or *.fastpose.json safely (skip unreadable dirs).
        for pattern in ("train_summary.json", "*.fastpose.json"):
            try:
                matches = list(root.rglob(pattern))
            except OSError:
                continue
            for match in matches:
                parent = match.parent
                if pattern == "train_summary.json":
                    try:
                        data = json.loads(match.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if "best_checkpoint" not in data or "config" not in data:
                        continue
                    for fname in ("best_int8.onnx", "best.onnx", "best.pt"):
                        fp = parent / fname
                        if fp.is_file() and str(fp) not in seen_files:
                            seen_files.add(str(fp))
                            found.append((fp.stat().st_mtime, fp))
                else:
                    stem = match.name[: -len(".fastpose.json")]
                    fp = parent / f"{stem}.onnx"
                    if fp.is_file() and str(fp) not in seen_files:
                        seen_files.add(str(fp))
                        found.append((fp.stat().st_mtime, fp))

    found.sort(key=lambda item: item[0], reverse=True)
    out: List[FastPoseModelInfo] = []
    for _mtime, fp in found[: max(1, int(limit))]:
        try:
            out.append(inspect_fastpose_checkpoint(fp))
        except Exception:
            continue
    return out
