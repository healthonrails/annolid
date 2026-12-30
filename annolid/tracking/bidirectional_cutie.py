"""Bidirectional Video Object Segmentation (Cutie) segment runner & disagreement verification.

Implements forward + reverse VOS propagation between manual anchor seed frames
``[start_frame, end_frame]`` (inclusive) and invokes ``compare_bidirectional_tracks``
to auto-verify high-agreement spans and isolate identity swaps for targeted review
(Wang, Quine, Jordan, Dasari, Manoli & Kirst, bioRxiv 2025).

Heavy ML dependencies (``torch``, Cutie) are imported lazily inside the default
propagation backend so lean ``annolid[gui]`` installs remain unaffected.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from annolid.postprocessing._identity_common import (
    is_whole_instance_shape,
    shape_instance_label,
    shape_points,
    write_json_atomic,
)
from annolid.postprocessing.bidirectional_verification import (
    BidirectionalVerificationError,
    BidirectionalVerificationResult,
    compare_bidirectional_tracks,
)
from annolid.tracking.domain import normalize_group_id
from annolid.utils.annotation_store_codec import (
    AnnotationStoreError,
    load_labelme_json,
)
from annolid.utils.logger import logger
from annolid.utils.mask_geometry import extract_index_mask_bboxes

__all__ = [
    "BidirectionalPropagateFn",
    "run_bidirectional_vos_segment",
]

# Lazy/monkeypatchable Cutie sentinels (resolved on demand when None so lean
# `annolid[gui]` installs never import torch/cutie_vos at module load).
CutieCoreVideoProcessor: Any = None
InferenceCore: Any = None
image_to_torch: Any = None
torch_prob_to_numpy_mask: Any = None


def _resolve_cutie_processor_cls() -> Any:
    if CutieCoreVideoProcessor is not None:
        return CutieCoreVideoProcessor
    from annolid.segmentation.cutie_vos.predict import (
        CutieCoreVideoProcessor as _CutieCoreVideoProcessor,
    )

    return _CutieCoreVideoProcessor


def _resolve_inference_core_cls() -> Any:
    if InferenceCore is not None:
        return InferenceCore
    from annolid.segmentation.cutie_vos.inference.inference_core import (
        InferenceCore as _InferenceCore,
    )

    return _InferenceCore


def _resolve_interactive_utils() -> Tuple[Any, Any]:
    img_fn = image_to_torch
    prob_fn = torch_prob_to_numpy_mask
    if img_fn is None or prob_fn is None:
        from annolid.segmentation.cutie_vos.interactive_utils import (
            image_to_torch as _image_to_torch,
            torch_prob_to_numpy_mask as _torch_prob_to_numpy_mask,
        )

        if img_fn is None:
            img_fn = _image_to_torch
        if prob_fn is None:
            prob_fn = _torch_prob_to_numpy_mask
    return img_fn, prob_fn


def _clear_accelerator_cache() -> None:
    try:
        from annolid.utils.devices import clear_device_cache

        clear_device_cache()
    except Exception:
        logger.debug(
            "Unable to clear accelerator cache during bidirectional VOS",
            exc_info=True,
        )


# Signature: (frame_sequence, seed_payload, direction) -> dict[frame_number, labelme_payload]
BidirectionalPropagateFn = Callable[
    [Sequence[Tuple[int, np.ndarray]], Mapping[str, Any], str],
    Dict[int, Dict[str, Any]],
]


def _load_seed_payload(seed_json: Path | str) -> Dict[str, Any]:
    p = Path(seed_json).expanduser().resolve()
    try:
        data = load_labelme_json(p)
    except AnnotationStoreError as exc:
        if not p.is_file():
            raise FileNotFoundError(f"Seed frame JSON not found: {p}") from exc
        raise BidirectionalVerificationError(
            f"Failed to resolve LabelMe seed JSON {p}: {exc}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise BidirectionalVerificationError(
            f"Invalid LabelMe seed JSON {p}: {exc}"
        ) from exc
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        raise BidirectionalVerificationError(f"Invalid LabelMe seed JSON: {p}")
    return data


def _read_video_segment_inclusive(
    video_path: Path,
    start_frame: int,
    end_frame: int,
) -> List[Tuple[int, np.ndarray]]:
    """Read RGB frames across inclusive range ``[start_frame, end_frame]``."""
    import cv2

    s_idx = int(start_frame)
    e_idx = int(end_frame)
    explicit_end = e_idx >= 0
    if s_idx < 0:
        raise BidirectionalVerificationError(
            f"start_frame must be >= 0, got {start_frame}"
        )
    if e_idx < -1:
        raise BidirectionalVerificationError(
            f"end_frame must be >= 0 or -1 (last frame), got {end_frame}"
        )

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise BidirectionalVerificationError(f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if e_idx == -1:
            if total <= 0:
                raise BidirectionalVerificationError(
                    "Could not infer total_frames; specify a non-negative end_frame."
                )
            e_idx = total - 1
        elif total > 0:
            if e_idx >= total:
                raise BidirectionalVerificationError(
                    f"end_frame ({e_idx}) exceeds video frame count ({total})."
                )
            e_idx = min(e_idx, total - 1)
        if total > 0 and s_idx >= total:
            raise BidirectionalVerificationError(
                f"start_frame ({s_idx}) exceeds video frame count ({total})."
            )
        if e_idx < s_idx:
            raise BidirectionalVerificationError(
                f"end_frame ({e_idx}) must be >= start_frame ({s_idx})."
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, float(s_idx))
        frames: List[Tuple[int, np.ndarray]] = []
        for fnum in range(s_idx, e_idx + 1):
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append((fnum, rgb))
    finally:
        cap.release()

    if not frames:
        raise BidirectionalVerificationError(
            f"No video frames read from {video_path} in [{s_idx}, {e_idx}]."
        )
    if explicit_end and frames[-1][0] != e_idx:
        raise BidirectionalVerificationError(
            f"Video ended early at frame {frames[-1][0]} before requested end_frame {e_idx}; "
            "cannot align backward seed."
        )
    return frames


def _build_index_mask_with_metadata(
    seed_payload: Mapping[str, Any], height: int, width: int
) -> Tuple[np.ndarray, Dict[int, str], Dict[int, Optional[int]]]:
    import cv2

    h = int(height)
    w = int(width)
    if h <= 0 or w <= 0:
        return np.zeros((max(0, h), max(0, w)), dtype=np.int32), {}, {}

    mask = np.zeros((h, w), dtype=np.int32)
    id_to_label: Dict[int, str] = {}
    id_to_group_id: Dict[int, Optional[int]] = {}
    key_to_id: Dict[Tuple[str, Optional[int]], int] = {}
    next_id = 1
    unnamed_ordinal = 0

    for shp in seed_payload.get("shapes") or []:
        if not isinstance(shp, Mapping) or not is_whole_instance_shape(shp):
            continue
        lbl = shape_instance_label(shp)
        pts = shape_points(shp)
        if not lbl or len(pts) < 3:
            continue
        gid = normalize_group_id(shp.get("group_id"))
        if gid is not None:
            key: Tuple[str, Optional[int]] = (lbl, gid)
            oid = key_to_id.get(key)
        else:
            # Distinct unlabeled polygons with the same class label should not
            # collapse into one VOS object ID.
            unnamed_ordinal += 1
            key = (lbl, -unnamed_ordinal)
            oid = None
        if oid is None:
            oid = next_id
            key_to_id[key] = oid
            id_to_label[oid] = lbl
            id_to_group_id[oid] = gid
            next_id += 1
        poly = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mask, [poly], color=int(oid))
    return mask, id_to_label, id_to_group_id


def _build_index_mask_from_seed(
    seed_payload: Mapping[str, Any], height: int, width: int
) -> Tuple[np.ndarray, Dict[int, str]]:
    mask, id_to_label, _ = _build_index_mask_with_metadata(seed_payload, height, width)
    return mask, id_to_label


def _index_mask_to_labelme_payload(
    frame_number: int,
    index_mask: np.ndarray,
    id_to_label: Mapping[int, str],
    *,
    video_stem: str,
    id_to_group_id: Optional[Mapping[int, Optional[int]]] = None,
) -> Dict[str, Any]:
    import cv2

    h, w = index_mask.shape[:2]
    bboxes = extract_index_mask_bboxes(index_mask)
    shapes: List[Dict[str, Any]] = []
    for oid, lbl in sorted(id_to_label.items()):
        bbox = bboxes.get(int(oid))
        if bbox is None:
            continue
        bx0, by0, bx1, by1 = bbox
        x0 = max(0, bx0 - 2)
        y0 = max(0, by0 - 2)
        x1 = min(w, bx1 + 2)
        y1 = min(h, by1 + 2)
        binary = (index_mask[y0:y1, x0:x1] == int(oid)).astype(np.uint8)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < 4.0:
            continue
        eps = 0.005 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, eps, True)
        pts = [[float(pt[0][0] + x0), float(pt[0][1] + y0)] for pt in approx]
        if len(pts) < 3:
            pts = [[float(pt[0][0] + x0), float(pt[0][1] + y0)] for pt in largest]
        if len(pts) < 3:
            continue
        preserved_gid = id_to_group_id.get(oid) if id_to_group_id is not None else None
        group_id_val = int(preserved_gid) if preserved_gid is not None else int(oid)
        shapes.append(
            {
                "label": lbl,
                "points": pts,
                "group_id": group_id_val,
                "shape_type": "polygon",
                "flags": {},
            }
        )
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": f"{video_stem}_{frame_number:09d}.png",
        "imageData": None,
        "imageHeight": int(h),
        "imageWidth": int(w),
    }


def _resolve_cutie_device(device: str) -> str:
    import torch

    eff_dev = str(device or "auto").strip().lower()
    if eff_dev == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return eff_dev


def _create_cutie_processor(
    *,
    video_stem: str,
    device: str,
    results_folder: Optional[Path] = None,
) -> Tuple[Any, str]:
    processor_cls = _resolve_cutie_processor_cls()
    eff_dev = _resolve_cutie_device(device)
    try:
        processor = processor_cls(
            video_name=video_stem,
            results_folder=str(results_folder) if results_folder is not None else None,
            use_cpu_only=(eff_dev == "cpu"),
        )
        current_dev = str(getattr(processor, "device", "") or "").strip().lower()
        if current_dev != eff_dev:
            cutie_model = getattr(processor, "cutie", None)
            to_fn = getattr(cutie_model, "to", None)
            if callable(to_fn):
                processor.cutie = to_fn(eff_dev)
            processor.device = eff_dev
        return processor, eff_dev
    except Exception as exc:
        if eff_dev != "cpu" and "out of memory" in str(exc).lower():
            logger.warning(
                "Bidirectional Cutie initialization OOM on %s (%s); falling back to CPU.",
                eff_dev,
                exc,
            )
            _clear_accelerator_cache()
            processor = processor_cls(
                video_name=video_stem,
                results_folder=(
                    str(results_folder) if results_folder is not None else None
                ),
                use_cpu_only=True,
            )
            processor.device = "cpu"
            return processor, "cpu"
        raise


def _run_cutie_pass_with_processor(
    frame_sequence: Sequence[Tuple[int, np.ndarray]],
    seed_payload: Mapping[str, Any],
    *,
    seed_mask: np.ndarray,
    id_to_label: Mapping[int, str],
    id_to_group_id: Mapping[int, Optional[int]],
    video_stem: str,
    processor: Any,
    eff_dev: str,
) -> Dict[int, Dict[str, Any]]:
    import torch

    inference_core_cls = _resolve_inference_core_cls()
    img_to_torch_fn, prob_to_mask_fn = _resolve_interactive_utils()

    first_num, first_rgb = frame_sequence[0]
    h, w = first_rgb.shape[:2]
    core = inference_core_cls(processor.cutie, cfg=getattr(processor, "cfg", None))
    objects = sorted(id_to_label.keys())
    prepare_fn = getattr(processor, "_prepare_frame_tensor", None)
    cfg = getattr(processor, "cfg", None)
    amp_enabled = bool(getattr(cfg, "amp", False)) and eff_dev.startswith("cuda")

    def _to_frame_tensor(rgb: np.ndarray) -> Any:
        if callable(prepare_fn):
            return prepare_fn(rgb)
        return img_to_torch_fn(rgb, device=eff_dev)

    outputs: Dict[int, Dict[str, Any]] = {}
    with torch.inference_mode():
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            first_tensor = _to_frame_tensor(first_rgb)
            # Keep seed mask on CPU int32 until InferenceCore resizes and transfers it
            # to match `first_tensor.device` (avoids unnecessary full-res VRAM copies).
            mask_tensor = torch.from_numpy(np.ascontiguousarray(seed_mask))
            core.step(first_tensor, mask_tensor, objects=objects, idx_mask=True)
            outputs[int(first_num)] = copy.deepcopy(dict(seed_payload))

            for fnum, rgb in frame_sequence[1:]:
                if rgb.shape[:2] != (h, w):
                    raise BidirectionalVerificationError(
                        f"Frame {fnum} has shape {rgb.shape[:2]}, expected {(h, w)}."
                    )
                ft = _to_frame_tensor(rgb)
                prob = core.step(ft)
                output_prob_to_mask = getattr(core, "output_prob_to_mask", None)
                if callable(output_prob_to_mask):
                    prob = output_prob_to_mask(prob)
                pred_mask = prob_to_mask_fn(prob)
                outputs[int(fnum)] = _index_mask_to_labelme_payload(
                    int(fnum),
                    pred_mask,
                    id_to_label,
                    video_stem=video_stem,
                    id_to_group_id=id_to_group_id,
                )
    return outputs


def _default_cutie_propagate(
    frame_sequence: Sequence[Tuple[int, np.ndarray]],
    seed_payload: Mapping[str, Any],
    direction: str,
    *,
    video_stem: str = "frame",
    device: str = "auto",
    results_folder: Optional[Path] = None,
    processor: Any = None,
    processor_state: Optional[Dict[str, Any]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Propagate masks across *frame_sequence* using Cutie under ``torch.inference_mode()``."""
    if not frame_sequence:
        return {}
    _first_num, first_rgb = frame_sequence[0]
    h, w = first_rgb.shape[:2]
    seed_mask, id_to_label, id_to_group_id = _build_index_mask_with_metadata(
        seed_payload, h, w
    )
    if not id_to_label:
        raise BidirectionalVerificationError(
            f"Seed payload for {direction} pass contains no whole-animal polygon shapes."
        )

    active_processor = (
        processor_state.get("processor")
        if processor_state is not None and processor is None
        else processor
    )
    if active_processor is None:
        active_processor, eff_dev = _create_cutie_processor(
            video_stem=video_stem,
            device=device,
            results_folder=results_folder,
        )
        if processor_state is not None:
            processor_state["processor"] = active_processor
            processor_state["device"] = eff_dev
    else:
        eff_dev = (
            str(
                getattr(active_processor, "device", "") or _resolve_cutie_device(device)
            )
            .strip()
            .lower()
        )

    try:
        outputs = _run_cutie_pass_with_processor(
            frame_sequence,
            seed_payload,
            seed_mask=seed_mask,
            id_to_label=id_to_label,
            id_to_group_id=id_to_group_id,
            video_stem=video_stem,
            processor=active_processor,
            eff_dev=eff_dev,
        )
    except Exception as exc:
        if eff_dev != "cpu" and "out of memory" in str(exc).lower():
            logger.warning(
                "Bidirectional Cutie %s pass OOM on %s (%s); migrating to CPU.",
                direction,
                eff_dev,
                exc,
            )
            active_processor = None
            _clear_accelerator_cache()
            active_processor, eff_dev = _create_cutie_processor(
                video_stem=video_stem,
                device="cpu",
                results_folder=results_folder,
            )
            if processor_state is not None:
                processor_state["processor"] = active_processor
                processor_state["device"] = eff_dev
            outputs = _run_cutie_pass_with_processor(
                frame_sequence,
                seed_payload,
                seed_mask=seed_mask,
                id_to_label=id_to_label,
                id_to_group_id=id_to_group_id,
                video_stem=video_stem,
                processor=active_processor,
                eff_dev=eff_dev,
            )
        else:
            raise

    logger.debug(
        "Cutie %s pass propagated %d frames across %d object(s).",
        direction,
        len(outputs),
        len(id_to_label),
    )
    return outputs


def _clear_stale_frame_jsons(directory: Path) -> None:
    if not directory.is_dir():
        return
    for stale in directory.glob("*.json"):
        try:
            stale.unlink()
        except OSError as exc:
            logger.debug("Could not remove stale JSON %s: %s", stale, exc)


def run_bidirectional_vos_segment(
    video_path: Path | str,
    *,
    start_seed_json: Path | str,
    end_seed_json: Path | str,
    output_dir: Path | str,
    start_frame: int,
    end_frame: int,
    iou_threshold: float = 0.5,
    merge_gap_frames: int = 2,
    device: str = "auto",
    propagate_fn: Optional[BidirectionalPropagateFn] = None,
) -> BidirectionalVerificationResult:
    """Run forward and reverse VOS passes between two anchor seeds and verify identity agreement."""
    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")
    start_seed = _load_seed_payload(start_seed_json)
    end_seed = _load_seed_payload(end_seed_json)

    frames_fwd = _read_video_segment_inclusive(vpath, start_frame, end_frame)
    frames_bwd = list(reversed(frames_fwd))

    out_root = Path(output_dir).expanduser().resolve()
    fwd_dir = out_root / "forward"
    bwd_dir = out_root / "backward"
    merged_dir = out_root / "verified"
    fwd_dir.mkdir(parents=True, exist_ok=True)
    bwd_dir.mkdir(parents=True, exist_ok=True)

    if propagate_fn is not None:
        fwd_outputs = propagate_fn(frames_fwd, start_seed, "forward")
        bwd_outputs = propagate_fn(frames_bwd, end_seed, "backward")
    else:
        processor_state: Dict[str, Any] = {}
        try:
            shared_processor, eff_dev = _create_cutie_processor(
                video_stem=vpath.stem,
                device=device,
                results_folder=out_root,
            )
            processor_state["processor"] = shared_processor
            processor_state["device"] = eff_dev
            fwd_outputs = _default_cutie_propagate(
                frames_fwd,
                start_seed,
                "forward",
                video_stem=vpath.stem,
                device=eff_dev,
                results_folder=out_root,
                processor_state=processor_state,
            )
            bwd_outputs = _default_cutie_propagate(
                frames_bwd,
                end_seed,
                "backward",
                video_stem=vpath.stem,
                device=str(processor_state.get("device", eff_dev)),
                results_folder=out_root,
                processor_state=processor_state,
            )
        finally:
            processor_state.clear()
            _clear_accelerator_cache()

    _clear_stale_frame_jsons(fwd_dir)
    _clear_stale_frame_jsons(bwd_dir)

    for fnum, payload in sorted(fwd_outputs.items()):
        write_json_atomic(fwd_dir / f"{vpath.stem}_{int(fnum):09d}.json", payload)
    for fnum, payload in sorted(bwd_outputs.items()):
        write_json_atomic(bwd_dir / f"{vpath.stem}_{int(fnum):09d}.json", payload)

    return compare_bidirectional_tracks(
        fwd_dir,
        bwd_dir,
        iou_threshold=iou_threshold,
        merge_gap_frames=merge_gap_frames,
        start_frame=frames_fwd[0][0],
        end_frame=frames_fwd[-1][0],
        merged_output_dir=merged_dir,
        report_path=out_root / "bidirectional_verification_report.json",
    )
