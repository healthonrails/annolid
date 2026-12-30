"""Shared, lean-install-safe YOLO inference helpers.

Centralizes Ultralytics inference kwargs normalization (device/MPS/half guards),
tracker state & callback reset, letterbox mask unpadding, and keypoint label
resolution so batch, CLI, GUI, and realtime YOLO pipelines stay consistent.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.yolo.runtime import ensure_mps_fallback_env, resolve_yolo_device

logger = logging.getLogger(__name__)


def _is_cuda_device_token(token: str) -> bool:
    low = token.strip().lower()
    if not low:
        return False
    if low in {"cuda", "gpu"} or low.startswith("cuda:"):
        return True
    if low.isdigit():
        return True
    return "," in low and all(part.strip().isdigit() for part in low.split(","))


def build_ultralytics_infer_kwargs(
    *,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    imgsz: Optional[int] = None,
    max_det: Optional[int] = None,
    device: Optional[Any] = None,
    half: Optional[bool] = None,
    is_coreml: bool = False,
    retina_masks: Optional[bool] = None,
    agnostic_nms: Optional[bool] = None,
    augment: Optional[bool] = None,
    classes: Optional[Sequence[int]] = None,
    verbose: bool = False,
    resolve_auto_device: bool = False,
) -> Dict[str, Any]:
    """Build normalized Ultralytics predict/track kwargs with safe device and FP16 guards.

    Only populates keys explicitly provided (non-None) alongside ``verbose`` so callers
    can rely on deterministic minimal dicts.
    """
    kwargs: Dict[str, Any] = {"verbose": bool(verbose)}
    if conf is not None:
        kwargs["conf"] = float(conf)
    if iou is not None:
        kwargs["iou"] = float(iou)
    if imgsz is not None and int(imgsz) > 0:
        kwargs["imgsz"] = int(imgsz)
    if max_det is not None and int(max_det) > 0:
        kwargs["max_det"] = int(max_det)
    if retina_masks is not None:
        kwargs["retina_masks"] = bool(retina_masks)
    if agnostic_nms is not None:
        kwargs["agnostic_nms"] = bool(agnostic_nms)
    if augment is not None:
        kwargs["augment"] = bool(augment)
    if classes is not None:
        kwargs["classes"] = [int(c) for c in classes]

    raw_dev = "" if device is None else str(device).strip()
    dev_lower = raw_dev.lower()
    eff_device: Optional[str] = None
    if raw_dev:
        if dev_lower in {"auto", "best"}:
            eff_device = resolve_yolo_device(None)
        elif dev_lower == "cpu":
            eff_device = "cpu"
        elif dev_lower == "mps" or dev_lower.startswith("mps:"):
            ensure_mps_fallback_env()
            eff_device = "mps" if dev_lower == "mps" else raw_dev
        elif dev_lower in {"cuda", "gpu"}:
            eff_device = "0"
        else:
            eff_device = raw_dev
        kwargs["device"] = eff_device
    elif resolve_auto_device:
        eff_device = resolve_yolo_device(None)
        kwargs["device"] = eff_device

    if half is not None:
        eff_half = bool(half)
        if eff_half:
            check_dev = (
                eff_device if eff_device is not None else resolve_yolo_device(None)
            )
            if is_coreml or not _is_cuda_device_token(check_dev):
                logger.warning(
                    "Disabling half=True for YOLO inference on device=%r (CoreML=%s); "
                    "FP16 requires CUDA.",
                    check_dev,
                    is_coreml,
                )
                eff_half = False
        if eff_half:
            kwargs["half"] = True
        elif half is False:
            kwargs["half"] = False

    return kwargs


def release_ultralytics_predictor_handles(model: Any) -> None:
    """Release any open VideoCapture/VideoWriter held by an aborted Ultralytics predictor."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    dataset = getattr(predictor, "dataset", None)
    if dataset is not None:
        close_fn = getattr(dataset, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                logger.debug("Failed closing predictor dataset", exc_info=True)
        caps = getattr(dataset, "caps", None)
        if isinstance(caps, (list, tuple)):
            for cap_item in caps:
                if cap_item is not None and hasattr(cap_item, "release"):
                    try:
                        cap_item.release()
                    except Exception:
                        logger.debug(
                            "Failed releasing predictor dataset.caps item",
                            exc_info=True,
                        )
        cap = getattr(dataset, "cap", None)
        if cap is not None and hasattr(cap, "release"):
            try:
                cap.release()
            except Exception:
                logger.debug("Failed releasing predictor dataset.cap", exc_info=True)
    vid_writer = getattr(predictor, "vid_writer", None)
    if isinstance(vid_writer, dict):
        for writer_obj in vid_writer.values():
            if writer_obj is not None and hasattr(writer_obj, "release"):
                try:
                    writer_obj.release()
                except Exception:
                    logger.debug("Failed releasing predictor vid_writer", exc_info=True)
        vid_writer.clear()


def _is_tracker_callback(cb: Any) -> bool:
    """Return True if *cb* is an Ultralytics tracker callback registered by ``model.track``."""
    target = getattr(cb, "func", cb)
    mod = str(getattr(target, "__module__", "") or "")
    name = str(getattr(target, "__name__", "") or "")
    if "ultralytics.trackers" in mod:
        return True
    return name in {"on_predict_start", "on_predict_postprocess_end"} and (
        "tracker" in mod or "track" in mod
    )


def reset_ultralytics_tracker(model: Any, *, clear_callbacks: bool = False) -> None:
    """Reset Ultralytics tracker state and optionally strip permanently-registered tracker callbacks.

    Ultralytics ``model.track(..., persist=True)`` permanently attaches tracker hooks to
    ``model.callbacks`` and caches ``predictor.trackers`` across calls. Calling this helper
    between videos, after cancellations, across non-contiguous frame skips, or before
    switching from ``track()`` back to ``predict()`` prevents cross-video track ID leaks
    and unexpected tracker execution during plain ``predict()`` calls.
    """
    if model is None:
        return

    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        trackers = getattr(predictor, "trackers", None)
        if trackers is not None:
            for tracker in (
                trackers if isinstance(trackers, (list, tuple)) else [trackers]
            ):
                reset_fn = getattr(tracker, "reset", None)
                if callable(reset_fn):
                    try:
                        reset_fn()
                    except Exception:
                        logger.debug("Tracker reset() failed", exc_info=True)
            if hasattr(predictor, "vid_path"):
                try:
                    cur_vp = getattr(predictor, "vid_path", None)
                    if isinstance(cur_vp, list):
                        setattr(predictor, "vid_path", [None] * len(cur_vp))
                    else:
                        setattr(predictor, "vid_path", None)
                except (AttributeError, TypeError):
                    logger.debug("Could not reset predictor.vid_path", exc_info=True)

        if clear_callbacks:
            reid_targets: List[Any] = [predictor]
            if trackers is not None:
                for tracker in (
                    trackers if isinstance(trackers, (list, tuple)) else [trackers]
                ):
                    enc = getattr(tracker, "encoder", None)
                    if enc is not None:
                        reid_targets.append(enc)
            for target in reid_targets:
                reid_hook = getattr(target, "_hook", None)
                if reid_hook is not None:
                    remove_fn = getattr(reid_hook, "remove", None)
                    if callable(remove_fn):
                        try:
                            remove_fn()
                        except Exception:
                            logger.debug(
                                "Failed removing tracker ReID hook", exc_info=True
                            )
                    try:
                        delattr(target, "_hook")
                    except (AttributeError, TypeError):
                        try:
                            setattr(target, "_hook", None)
                        except (AttributeError, TypeError):
                            logger.debug(
                                "Could not clear tracker ReID _hook attribute",
                                exc_info=True,
                            )
                if hasattr(target, "_feats"):
                    try:
                        setattr(target, "_feats", None)
                    except (AttributeError, TypeError):
                        logger.debug(
                            "Could not clear tracker ReID _feats attribute",
                            exc_info=True,
                        )

            pred_cbs = getattr(predictor, "callbacks", None)
            if isinstance(pred_cbs, dict):
                for event in ("on_predict_start", "on_predict_postprocess_end"):
                    hooks = pred_cbs.get(event)
                    if isinstance(hooks, list):
                        pred_cbs[event] = [
                            cb for cb in hooks if not _is_tracker_callback(cb)
                        ]

            # Only remove predictor.trackers when tracker callbacks were also stripped
            # so Ultralytics model.track() never re-registers duplicate callbacks!
            if trackers is not None:
                try:
                    delattr(predictor, "trackers")
                except (AttributeError, TypeError):
                    try:
                        setattr(predictor, "trackers", None)
                    except (AttributeError, TypeError):
                        pass

    if clear_callbacks:
        model_cbs = getattr(model, "callbacks", None)
        if isinstance(model_cbs, dict):
            for event in ("on_predict_start", "on_predict_postprocess_end"):
                hooks = model_cbs.get(event)
                if isinstance(hooks, list):
                    model_cbs[event] = [
                        cb for cb in hooks if not _is_tracker_callback(cb)
                    ]


def unpad_and_resize_mask(
    mask: Any,
    orig_hw: Tuple[int, int],
    *,
    threshold: Optional[float] = None,
    interpolation: Optional[int] = None,
) -> Any:
    """Unpad a letterboxed Ultralytics mask tensor/array back to ``orig_hw=(H, W)``.

    Mirrors ``ultralytics.utils.ops.scale_masks`` so masks produced when
    ``retina_masks=False`` align accurately with original image pixels instead of
    being squashed by letterbox padding.
    """
    import cv2
    import numpy as np

    orig_h, orig_w = int(orig_hw[0]), int(orig_hw[1])
    if orig_h <= 0 or orig_w <= 0:
        return np.zeros((max(orig_h, 0), max(orig_w, 0)), dtype=np.uint8)

    if hasattr(mask, "detach"):
        mask = mask.detach()
    if hasattr(mask, "cpu"):
        mask = mask.cpu()
    if hasattr(mask, "numpy"):
        mask = mask.numpy()
    arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)

    mask_h, mask_w = int(arr.shape[0]), int(arr.shape[1])
    if (mask_h, mask_w) != (orig_h, orig_w):
        gain = min(float(mask_h) / float(orig_h), float(mask_w) / float(orig_w))
        if gain > 0.0:
            pad_w = (float(mask_w) - float(orig_w) * gain) / 2.0
            pad_h = (float(mask_h) - float(orig_h) * gain) / 2.0
            top = max(0, int(round(pad_h - 0.1)))
            left = max(0, int(round(pad_w - 0.1)))
            bottom = min(mask_h, mask_h - int(round(pad_h + 0.1)))
            right = min(mask_w, mask_w - int(round(pad_w + 0.1)))
            if bottom > top and right > left:
                arr = arr[top:bottom, left:right]
        interp = (
            int(interpolation) if interpolation is not None else int(cv2.INTER_NEAREST)
        )
        arr = cv2.resize(arr, (orig_w, orig_h), interpolation=interp)

    if threshold is not None:
        return (arr > float(threshold)).astype(np.uint8)
    return arr


def resolve_keypoint_names_from_mapping(
    source: Any,
    *,
    class_id: Optional[int] = None,
) -> Optional[List[str]]:
    """Extract an ordered list of keypoint names from list, dict, or per-class mapping.

    Handles:
      - ``["nose", "tail"]``
      - ``{0: "nose", 1: "tail"}`` or ``{"0": "nose", "10": "tail"}`` (numeric key sort)
      - ``{0: ["nose", "tail"], 1: ["head", "rump"]}`` (Ultralytics per-class ``kpt_names``)
    """
    if source is None:
        return None
    if isinstance(source, (list, tuple)):
        cleaned = [str(v).strip() for v in source if str(v).strip()]
        return cleaned or None
    if isinstance(source, Mapping) and source:
        # Per-class mapping: {class_idx: [kp_name, ...]}
        if any(isinstance(v, (list, tuple)) for v in source.values()):
            candidates: List[Any] = []
            if class_id is not None:
                candidates.extend([class_id, str(class_id)])
            candidates.extend([0, "0"])
            for key in candidates:
                if key in source and isinstance(source[key], (list, tuple)):
                    cleaned = [str(v).strip() for v in source[key] if str(v).strip()]
                    if cleaned:
                        return cleaned
            for val in source.values():
                if isinstance(val, (list, tuple)):
                    cleaned = [str(v).strip() for v in val if str(v).strip()]
                    if cleaned:
                        return cleaned
            return None

        # Index-to-name mapping: {0: "nose", 1: "left_ear", ...}
        def _sort_key(item: Tuple[Any, Any]) -> Tuple[int, Any]:
            k = item[0]
            try:
                return (0, int(str(k).strip()))
            except (TypeError, ValueError):
                return (1, str(k))

        ordered = [
            str(v).strip()
            for _, v in sorted(source.items(), key=_sort_key)
            if str(v).strip()
        ]
        return ordered or None
    return None


def infer_keypoint_names_from_data_yaml_payload(
    payload: Mapping[str, Any],
    *,
    class_id: Optional[int] = None,
) -> Optional[List[str]]:
    """Extract ordered keypoint names from a parsed YOLO ``data.yaml`` dict."""
    if not isinstance(payload, Mapping):
        return None
    for key in ("kpt_names", "kpt_labels", "keypoints", "keypoint_names"):
        if key in payload:
            resolved = resolve_keypoint_names_from_mapping(
                payload.get(key), class_id=class_id
            )
            if resolved:
                return resolved
    return None


def resolve_yolo_class_name(
    names_source: Any,
    cls_id: int,
    *,
    fallback_names: Optional[Sequence[str]] = None,
    default: str = "object",
) -> str:
    """Safely look up a class label from Ultralytics ``names`` (dict or list) or fallback list."""
    if isinstance(names_source, Mapping):
        val = names_source.get(cls_id)
        if val is None:
            val = names_source.get(str(cls_id))
        if val is not None and str(val).strip():
            return str(val).strip()
    elif isinstance(names_source, (list, tuple)) and 0 <= cls_id < len(names_source):
        val = names_source[cls_id]
        if val is not None and str(val).strip():
            return str(val).strip()

    if fallback_names and 0 <= cls_id < len(fallback_names):
        val = fallback_names[cls_id]
        if val is not None and str(val).strip():
            return str(val).strip()
    return default


def resolve_source_dir_label(path: Path | str) -> str:
    """Return a clean stem for labeling inferred sources without empty fallback."""
    return Path(str(path)).stem or "source"
