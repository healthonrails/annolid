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
import json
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
from annolid.utils.logger import logger

__all__ = [
    "BidirectionalPropagateFn",
    "run_bidirectional_vos_segment",
]

# Signature: (frame_sequence, seed_payload, direction) -> dict[frame_number, labelme_payload]
BidirectionalPropagateFn = Callable[
    [Sequence[Tuple[int, np.ndarray]], Mapping[str, Any], str],
    Dict[int, Dict[str, Any]],
]


def _load_seed_payload(seed_json: Path | str) -> Dict[str, Any]:
    p = Path(seed_json).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Seed frame JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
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
    if s_idx < 0:
        raise BidirectionalVerificationError(
            f"start_frame must be >= 0, got {start_frame}"
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise BidirectionalVerificationError(f"Cannot open video: {video_path}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if e_idx < 0:
            if total <= 0:
                raise BidirectionalVerificationError(
                    "Could not infer total_frames; specify a non-negative end_frame."
                )
            e_idx = total - 1
        if e_idx < s_idx:
            raise BidirectionalVerificationError(
                f"end_frame ({e_idx}) must be >= start_frame ({s_idx})."
            )
        if total > 0:
            e_idx = min(e_idx, total - 1)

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
    return frames


def _build_index_mask_from_seed(
    seed_payload: Mapping[str, Any], height: int, width: int
) -> Tuple[np.ndarray, Dict[int, str]]:
    import cv2

    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    id_to_label: Dict[int, str] = {}
    label_to_id: Dict[str, int] = {}
    next_id = 1
    for shp in seed_payload.get("shapes") or []:
        if not isinstance(shp, Mapping) or not is_whole_instance_shape(shp):
            continue
        lbl = shape_instance_label(shp)
        pts = shape_points(shp)
        if not lbl or len(pts) < 3:
            continue
        oid = label_to_id.get(lbl)
        if oid is None:
            if next_id > 255:
                break
            oid = next_id
            label_to_id[lbl] = oid
            id_to_label[oid] = lbl
            next_id += 1
        poly = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mask, [poly], color=int(oid))
    return mask, id_to_label


def _index_mask_to_labelme_payload(
    frame_number: int,
    index_mask: np.ndarray,
    id_to_label: Mapping[int, str],
    *,
    video_stem: str,
) -> Dict[str, Any]:
    import cv2

    h, w = index_mask.shape[:2]
    shapes: List[Dict[str, Any]] = []
    for oid, lbl in sorted(id_to_label.items()):
        binary = (index_mask == int(oid)).astype(np.uint8)
        if not np.any(binary):
            continue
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
        pts = [[float(pt[0][0]), float(pt[0][1])] for pt in approx]
        if len(pts) < 3:
            pts = [[float(pt[0][0]), float(pt[0][1])] for pt in largest]
        if len(pts) < 3:
            continue
        shapes.append(
            {
                "label": lbl,
                "points": pts,
                "group_id": int(oid),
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


def _default_cutie_propagate(
    frame_sequence: Sequence[Tuple[int, np.ndarray]],
    seed_payload: Mapping[str, Any],
    direction: str,
    *,
    video_stem: str = "frame",
    device: str = "auto",
    results_folder: Optional[Path] = None,
) -> Dict[int, Dict[str, Any]]:
    """Propagate masks across *frame_sequence* using Cutie under ``torch.inference_mode()``."""
    import torch

    from annolid.segmentation.cutie_vos.inference.inference_core import InferenceCore
    from annolid.segmentation.cutie_vos.interactive_utils import (
        image_to_torch,
        torch_prob_to_numpy_mask,
    )
    from annolid.segmentation.cutie_vos.predict import CutieCoreVideoProcessor

    if not frame_sequence:
        return {}
    first_num, first_rgb = frame_sequence[0]
    h, w = first_rgb.shape[:2]
    seed_mask, id_to_label = _build_index_mask_from_seed(seed_payload, h, w)
    if not id_to_label:
        raise BidirectionalVerificationError(
            f"Seed payload for {direction} pass contains no whole-animal polygon shapes."
        )

    eff_dev = str(device or "auto").strip().lower()
    if eff_dev == "auto":
        if torch.cuda.is_available():
            eff_dev = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            eff_dev = "mps"
        else:
            eff_dev = "cpu"

    processor = CutieCoreVideoProcessor(
        video_name=video_stem,
        results_folder=str(results_folder) if results_folder is not None else None,
        use_cpu_only=(eff_dev == "cpu"),
    )
    if str(getattr(processor, "device", "")) != eff_dev:
        processor.cutie = processor.cutie.to(eff_dev)
        processor.device = eff_dev
    core = InferenceCore(processor.cutie, cfg=processor.cfg)
    objects = sorted(id_to_label.keys())

    outputs: Dict[int, Dict[str, Any]] = {}
    with torch.inference_mode():
        first_tensor = image_to_torch(first_rgb, device=eff_dev)
        mask_tensor = (
            torch.from_numpy(np.ascontiguousarray(seed_mask)).long().to(eff_dev)
        )
        core.step(first_tensor, mask_tensor, objects=objects, idx_mask=True)
        outputs[int(first_num)] = copy.deepcopy(dict(seed_payload))

        for fnum, rgb in frame_sequence[1:]:
            ft = image_to_torch(rgb, device=eff_dev)
            prob = core.step(ft)
            pred_mask = torch_prob_to_numpy_mask(core.output_prob_to_mask(prob))
            outputs[int(fnum)] = _index_mask_to_labelme_payload(
                int(fnum), pred_mask, id_to_label, video_stem=video_stem
            )
    logger.debug(
        "Cutie %s pass propagated %d frames across %d object(s).",
        direction,
        len(outputs),
        len(objects),
    )
    return outputs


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

    runner: BidirectionalPropagateFn = propagate_fn or (
        lambda seq, seed, direction: _default_cutie_propagate(
            seq,
            seed,
            direction,
            video_stem=vpath.stem,
            device=device,
            results_folder=out_root,
        )
    )
    fwd_outputs = runner(frames_fwd, start_seed, "forward")
    bwd_outputs = runner(frames_bwd, end_seed, "backward")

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
