"""Service-layer orchestration for 3D Mouse Atlas ANTs SyN & MousePartMorphNet.

Provides framework-agnostic use-cases consumed by the GUI studio, canvas right-click
actions, CLI commands, and Python scripting workflows:

- Single-frame / single-instance Cutie-mask estimation with diagnostic previews
- Batch video Cutie-mask propagation (dual JSON + AnnotationStore support)
- Small neural network (``MousePartMorphNet``) synthetic + Cutie-adapted training
- CLI runners for ``annolid-run register-mouse-parts`` and ``train-mouse-part-net``
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.segmentation.ants_registration import (
    AtlasRegistrationResult,
    render_deformation_grid_rgb,
    render_part_overlay_rgb,
)
from annolid.segmentation.body_parts import (
    BodyPartSegmentationConfig,
    InstanceBodyPartSegmenter,
    InstanceBodyPartVideoProcessor,
    PartPrediction,
)
from annolid.segmentation.body_parts_geometry import (
    _InstanceCrop,
    _prepare_instance_crop,
    parse_frame_instances_and_seed_parts,
)
from annolid.segmentation.mouse_3d_atlas import (
    ATLAS_GRANULARITY_SPECS,
    VALID_ATLAS_GRANULARITIES,
    VALID_CAMERA_VIEWS,
    render_atlas_preview_rgb,
)
from annolid.utils.annotation_store import (
    AnnotationStore,
    AnnotationStoreError,
    load_labelme_json,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.body_part_shapes import build_body_part_shape_dict
from annolid.version import get_version

VALID_MOUSE_PART_METHODS: Tuple[str, ...] = (
    "atlas_3d_syn",
    "morph_net",
    "atlas_hybrid",
)


@dataclass(slots=True)
class MouseBodyPartEstimationRequest:
    """Parameters for estimating anatomical mouse body parts from instance masks."""

    method: str = "atlas_3d_syn"  # atlas_3d_syn | morph_net | atlas_hybrid
    camera_view: str = "auto"  # auto | top | oblique | side | bottom
    granularity: str = "semantic"  # coarse | coarse_limbs | semantic | fine
    tail_mode: str = "auto"  # auto | include | exclude
    polarity_override: str = "auto"  # auto | keep | flip
    work_size: int = 96
    syn_iterations: Tuple[int, int] = (18, 12)
    syn_grad_sigma: float = 2.6
    crop_size: int = 224
    crop_padding_ratio: float = 0.12
    boundary_refine: bool = True
    potts_refine: bool = True
    polygon_epsilon: float = 1.0
    min_part_area_px: int = 6
    qualify_label_with_instance: bool = False
    emit_estimated_keypoints: bool = False
    morph_checkpoint_path: Optional[str] = None
    morph_preset: str = "micro"
    auto_bootstrap_morph_net: bool = True
    device: Optional[str] = None

    def __post_init__(self) -> None:
        self.method = str(self.method or "atlas_3d_syn").strip().lower()
        if self.method not in VALID_MOUSE_PART_METHODS:
            raise ValueError(
                f"Unsupported method '{self.method}'. "
                f"Expected one of {VALID_MOUSE_PART_METHODS}."
            )
        self.camera_view = str(self.camera_view or "auto").strip().lower()
        if self.camera_view not in VALID_CAMERA_VIEWS:
            raise ValueError(
                f"Unsupported camera_view '{self.camera_view}'. "
                f"Expected one of {VALID_CAMERA_VIEWS}."
            )
        self.granularity = str(self.granularity or "semantic").strip().lower()
        if self.granularity not in VALID_ATLAS_GRANULARITIES:
            raise ValueError(
                f"Unsupported granularity '{self.granularity}'. "
                f"Expected one of {VALID_ATLAS_GRANULARITIES}."
            )

    def to_segmentation_config(
        self,
        *,
        persist_json: bool = False,
    ) -> BodyPartSegmentationConfig:
        return BodyPartSegmentationConfig(
            mode=self.method,
            feature_backend="fast",
            crop_size=int(self.crop_size),
            crop_padding_ratio=float(self.crop_padding_ratio),
            partition_full_instance=True,
            boundary_refine=bool(self.boundary_refine),
            potts_refine=bool(self.potts_refine),
            polygon_epsilon=float(self.polygon_epsilon),
            min_part_area_px=int(self.min_part_area_px),
            qualify_label_with_instance=bool(self.qualify_label_with_instance),
            persist_json=bool(persist_json),
            device=self.device,
            atlas_camera_view=self.camera_view,
            atlas_granularity=self.granularity,
            atlas_tail_mode=self.tail_mode,
            atlas_polarity_override=self.polarity_override,
            atlas_work_size=int(self.work_size),
            atlas_syn_iterations=tuple(int(v) for v in self.syn_iterations),
            atlas_syn_grad_sigma=float(self.syn_grad_sigma),
            morph_net_checkpoint=self.morph_checkpoint_path,
            morph_net_preset=self.morph_preset,
            auto_bootstrap_morph_net=bool(self.auto_bootstrap_morph_net),
            emit_estimated_keypoints=bool(self.emit_estimated_keypoints),
        )


@dataclass(slots=True)
class InstancePartEstimate:
    """Estimation result + optional diagnostic renders for one animal instance."""

    instance_label: str
    method: str
    part_predictions: Dict[str, PartPrediction]
    part_shapes: List[Dict[str, Any]]
    keypoint_shapes: List[Dict[str, Any]]
    keypoints_full: Dict[str, Tuple[float, float]]
    registration: Optional[AtlasRegistrationResult]
    part_overlay_rgb: Optional[np.ndarray] = None
    atlas_preview_rgb: Optional[np.ndarray] = None
    deformation_grid_rgb: Optional[np.ndarray] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    pose_dict: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class FramePartEstimationResult:
    """Aggregated body-part estimation results across all requested instances on a frame."""

    method: str
    instances: Dict[str, InstancePartEstimate]
    all_part_shapes: List[Dict[str, Any]]
    all_keypoint_shapes: List[Dict[str, Any]]
    summary: Dict[str, Any]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_full_frame_keypoints_from_result(
    inst_label: str,
    crop: _InstanceCrop,
    part_preds: Mapping[str, PartPrediction],
    reg_res: Optional[AtlasRegistrationResult],
    *,
    group_id: Optional[int | str] = None,
    qualify_label: bool = False,
) -> Tuple[Dict[str, Tuple[float, float]], List[Dict[str, Any]]]:
    cx0, cy0, cx1, cy1 = crop.crop_bbox
    ch = max(1, cy1 - cy0)
    cw = max(1, cx1 - cx0)
    wh, ww = crop.work_mask.shape
    inv_sx = float(cw) / float(max(1, ww))
    inv_sy = float(ch) / float(max(1, wh))

    kps_full: Dict[str, Tuple[float, float]] = {}
    score_val = float(reg_res.metrics.confidence) if reg_res is not None else 0.75

    if reg_res is not None and reg_res.keypoints_work:
        for kname, (wx, wy) in reg_res.keypoints_work.items():
            kps_full[kname] = (
                round(float(cx0) + float(wx) * inv_sx, 2),
                round(float(cy0) + float(wy) * inv_sy, 2),
            )
    elif part_preds:
        from annolid.postprocessing.body_part_to_pose import (
            extract_pose_from_part_masks,
        )

        pm_dict = {pl: pr.crop_mask for pl, pr in part_preds.items()}
        derived, _ = extract_pose_from_part_masks(pm_dict)
        for kname, kpt in derived.items():
            kps_full[kname] = (
                round(float(cx0) + float(kpt.x), 2),
                round(float(cy0) + float(kpt.y), 2),
            )

    kp_shapes: List[Dict[str, Any]] = []
    for kname, (fx, fy) in kps_full.items():
        lbl = f"{inst_label}:{kname}" if qualify_label else kname
        kp_shapes.append(
            {
                "label": lbl,
                "points": [[float(fx), float(fy)]],
                "group_id": group_id,
                "shape_type": "point",
                "flags": {},
                "visible": True,
                "description": "Mouse3DAtlasKeypoint",
                "display_label": kname,
                "instance_label": inst_label,
                "score": round(score_val, 4),
            }
        )
    return kps_full, kp_shapes


def estimate_mouse_body_parts_on_frame(
    frame_rgb: np.ndarray,
    instance_masks: Mapping[str, np.ndarray],
    *,
    request: Optional[MouseBodyPartEstimationRequest] = None,
    parent_polygons: Optional[Mapping[str, Sequence[Tuple[float, float]]]] = None,
    group_ids: Optional[Mapping[str, Optional[int | str]]] = None,
    keypoints_by_instance: Optional[
        Mapping[str, Mapping[str, Tuple[float, float]]]
    ] = None,
    render_diagnostics: bool = True,
    segmenter: Optional[InstanceBodyPartSegmenter] = None,
) -> FramePartEstimationResult:
    """Estimate anatomical body parts for one or more Cutie instance masks on a single frame."""
    req = request or MouseBodyPartEstimationRequest()
    seg_cfg = req.to_segmentation_config(persist_json=False)
    seg = segmenter if segmenter is not None else InstanceBodyPartSegmenter(seg_cfg)

    preds_by_inst = seg.segment_frame(
        frame_rgb,
        instance_masks,
        keypoints_by_instance=keypoints_by_instance,
        parent_polygons=parent_polygons,
        group_ids=group_ids,
        allow_merge_split=False,
    )

    instances_out: Dict[str, InstancePartEstimate] = {}
    all_part_shapes: List[Dict[str, Any]] = []
    all_kp_shapes: List[Dict[str, Any]] = []
    dice_list: List[float] = []
    runtime_list: List[float] = []

    for inst_lbl, inst_mask in instance_masks.items():
        part_preds = preds_by_inst.get(inst_lbl) or {}
        reg_res = seg._last_registration_by_instance.get(inst_lbl)
        gid = (group_ids or {}).get(inst_lbl)

        part_shapes: List[Dict[str, Any]] = []
        for pname, pred in part_preds.items():
            lbl_ov = f"{inst_lbl}:{pname}" if req.qualify_label_with_instance else pname
            polys = pred.polygons if pred.polygons else (pred.polygon,)
            for sub_poly in polys:
                part_shapes.append(
                    build_body_part_shape_dict(
                        points=[[float(x), float(y)] for x, y in sub_poly],
                        parent_instance=inst_lbl,
                        part_label=pname,
                        group_id=pred.group_id if pred.group_id is not None else gid,
                        label_override=lbl_ov,
                        confidence=pred.confidence,
                        area_ratio=pred.area_ratio,
                        mode=req.method,
                    )
                )

        crop_obj = _prepare_instance_crop(
            frame_rgb,
            inst_mask,
            crop_size=req.crop_size,
            padding_ratio=req.crop_padding_ratio,
        )
        kps_full: Dict[str, Tuple[float, float]] = {}
        kp_shapes: List[Dict[str, Any]] = []
        if crop_obj is not None:
            kps_full, kp_shapes = _build_full_frame_keypoints_from_result(
                inst_lbl,
                crop_obj,
                part_preds,
                reg_res,
                group_id=gid,
                qualify_label=req.qualify_label_with_instance,
            )

        overlay_rgb: Optional[np.ndarray] = None
        atlas_rgb: Optional[np.ndarray] = None
        grid_rgb: Optional[np.ndarray] = None
        if render_diagnostics and crop_obj is not None and reg_res is not None:
            kps_crop_viz: Optional[Dict[str, Tuple[float, float]]] = None
            if req.emit_estimated_keypoints and kps_full:
                cx0, cy0, _cx1, _cy1 = crop_obj.crop_bbox
                kps_crop_viz = {
                    k: (pt[0] - cx0, pt[1] - cy0) for k, pt in kps_full.items()
                }
            # Resize work_part_probs to native crop for crisp overlay display
            ch, cw = crop_obj.crop_mask.shape
            k_n = reg_res.work_part_probs.shape[0]
            c_probs = np.zeros((k_n, ch, cw), dtype=np.float32)
            for k_i in range(k_n):
                c_probs[k_i] = cv2.resize(
                    reg_res.work_part_probs[k_i],
                    (cw, ch),
                    interpolation=cv2.INTER_LINEAR,
                )
            overlay_rgb = render_part_overlay_rgb(
                crop_obj.crop_rgb,
                crop_obj.crop_mask,
                reg_res.part_names,
                c_probs,
                keypoints_xy=kps_crop_viz,
            )
            # Side-by-side Rigid 3D Atlas (left) vs Target-Warped Atlas (right)
            rigid_vis = render_atlas_preview_rgb(reg_res.square_atlas_rigid)
            warped_vis = render_part_overlay_rgb(
                np.full((*reg_res.square_fixed_mask.shape, 3), 24, dtype=np.uint8),
                reg_res.square_warped_atlas_mask,
                reg_res.part_names,
                reg_res.square_part_probs,
                alpha=0.85,
            )
            rigid_up = cv2.resize(
                rigid_vis, (160, 160), interpolation=cv2.INTER_NEAREST
            )
            warped_up = cv2.resize(
                warped_vis, (160, 160), interpolation=cv2.INTER_NEAREST
            )
            sep = np.full((160, 3, 3), 71, dtype=np.uint8)
            atlas_rgb = np.concatenate([rigid_up, sep, warped_up], axis=1)
            grid_rgb = render_deformation_grid_rgb(
                reg_res.displacement_xy,
                reg_res.jacobian_det,
                reg_res.square_fixed_mask,
                out_size=224,
                grid_step=8,
            )

        metrics_dict = reg_res.metrics.to_dict() if reg_res is not None else {}
        pose_dict = reg_res.fitted_pose.to_dict() if reg_res is not None else {}
        if reg_res is not None:
            dice_list.append(float(reg_res.metrics.dice_final))
            runtime_list.append(float(reg_res.metrics.runtime_ms))

        instances_out[inst_lbl] = InstancePartEstimate(
            instance_label=inst_lbl,
            method=req.method,
            part_predictions=part_preds,
            part_shapes=part_shapes,
            keypoint_shapes=kp_shapes if req.emit_estimated_keypoints else [],
            keypoints_full=kps_full,
            registration=reg_res,
            part_overlay_rgb=overlay_rgb,
            atlas_preview_rgb=atlas_rgb,
            deformation_grid_rgb=grid_rgb,
            metrics=metrics_dict,
            pose_dict=pose_dict,
        )
        all_part_shapes.extend(part_shapes)
        if req.emit_estimated_keypoints:
            all_kp_shapes.extend(kp_shapes)

    return FramePartEstimationResult(
        method=req.method,
        instances=instances_out,
        all_part_shapes=all_part_shapes,
        all_keypoint_shapes=all_kp_shapes,
        summary={
            "instance_count": len(instances_out),
            "part_shape_count": len(all_part_shapes),
            "keypoint_shape_count": len(all_kp_shapes),
            "mean_dice": round(float(np.mean(dice_list)), 4) if dice_list else 0.0,
            "total_runtime_ms": round(float(np.sum(runtime_list)), 2),
        },
    )


def extract_cutie_instance_crops_from_video(
    video_path: str | Path,
    *,
    annotation_dir: Optional[str | Path] = None,
    max_crops: int = 48,
    crop_size: int = 128,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Sample tracked Cutie instance ``(crop_rgb, crop_mask)`` pairs from a video project."""
    from annolid.data.videos import CV2Video

    resolved_video = Path(video_path).expanduser().resolve()
    if not resolved_video.is_file():
        return []
    resolved_dir = (
        Path(annotation_dir).expanduser().resolve()
        if annotation_dir is not None
        else resolved_video.with_suffix("")
    )
    if not resolved_dir.is_dir():
        return []

    vloader = CV2Video(str(resolved_video))
    try:
        num_frames = int(vloader.total_frames())
        vid_h = int(vloader.get_height())
        vid_w = int(vloader.get_width())

        # Discover frames from both JSON files and AnnotationStore NDJSON
        frame_map: Dict[int, Path] = {}
        stem = resolved_dir.name
        for jp in sorted(resolved_dir.glob("*.json")):
            import re

            m = re.search(r"(\d+)(?=\.json$)", jp.name)
            if m is not None:
                fnum = int(m.group(1))
                if 0 <= fnum < max(1, num_frames):
                    frame_map[fnum] = jp
        store = AnnotationStore.for_frame_path(resolved_dir / f"{stem}_000000000.json")
        if store.store_path.exists():
            for fnum in store.iter_frame_numbers_fast():
                idx = int(fnum)
                if 0 <= idx < max(1, num_frames):
                    frame_map.setdefault(idx, resolved_dir / f"{stem}_{idx:09d}.json")

        if not frame_map:
            return []

        all_frames = sorted(frame_map.keys())
        sample_stride = max(1, len(all_frames) // max(1, int(max_crops)))
        sampled_frames = all_frames[::sample_stride]

        crops: List[Tuple[np.ndarray, np.ndarray]] = []
        for fnum in sampled_frames:
            if len(crops) >= int(max_crops):
                break
            try:
                payload = load_labelme_json(frame_map[fnum])
            except (FileNotFoundError, AnnotationStoreError, ValueError):
                continue
            p_masks, _p_polys, _p_gids, _s_parts, _kps = (
                parse_frame_instances_and_seed_parts(
                    payload, default_height=vid_h, default_width=vid_w
                )
            )
            if not p_masks:
                continue
            frame_rgb = vloader.load_frame(int(fnum))
            for _lbl, msk in p_masks.items():
                if len(crops) >= int(max_crops):
                    break
                crop_obj = _prepare_instance_crop(
                    frame_rgb, msk, crop_size=crop_size, padding_ratio=0.14
                )
                if (
                    crop_obj is not None
                    and int(np.count_nonzero(crop_obj.work_mask)) >= 24
                ):
                    crops.append((crop_obj.work_rgb.copy(), crop_obj.work_mask.copy()))
        return crops
    finally:
        vloader.release()


def run_mouse_body_part_video_registration(
    video_path: str | Path,
    *,
    annotation_dir: Optional[str | Path] = None,
    request: Optional[MouseBodyPartEstimationRequest] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    step: int = 1,
    persist_json: bool = False,
    export_csv: bool = False,
    export_ethogram: bool = False,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Run batch 3D Mouse Atlas SyN / MorphNet body-part estimation across tracked video frames."""
    req = request or MouseBodyPartEstimationRequest()
    resolved_video = Path(video_path).expanduser().resolve()
    if not resolved_video.is_file():
        raise FileNotFoundError(f"Video file not found: {resolved_video}")

    resolved_dir = (
        Path(annotation_dir).expanduser().resolve()
        if annotation_dir is not None
        else resolved_video.with_suffix("")
    )
    if not resolved_dir.is_dir():
        raise FileNotFoundError(
            f"Tracked annotation directory not found: {resolved_dir}"
        )

    seg_cfg = req.to_segmentation_config(persist_json=persist_json)

    class _CallbackBridge:
        """Minimal duck-typed worker adapter forwarding InstanceBodyPartVideoProcessor progress."""

        class _Sig:
            def __init__(self, fn: Callable[[Any], None]) -> None:
                self._fn = fn

            def emit(self, val: Any) -> None:
                self._fn(val)

        def __init__(self) -> None:
            self.stop_event = cancel_event
            self.progress_reported = self._Sig(
                lambda pct: (
                    progress_callback(
                        int(pct), f"Processing tracked frames ({pct}%)..."
                    )
                    if progress_callback is not None
                    else None
                )
            )
            self.message_reported = self._Sig(
                lambda msg: log_callback(str(msg)) if log_callback is not None else None
            )

    if log_callback is not None:
        log_callback(
            f"Starting {req.method} mouse body-part estimation "
            f"(view={req.camera_view}, granularity={req.granularity}) on {resolved_video.name}..."
        )

    processor = InstanceBodyPartVideoProcessor(
        str(resolved_video),
        results_folder=str(resolved_dir),
        body_part_config=seg_cfg,
        pred_worker=_CallbackBridge(),
        stop_event=cancel_event,
    )
    try:
        message = processor.process_video_frames(
            start_frame=max(0, int(start_frame)),
            end_frame=end_frame,
            step=max(1, int(step)),
            stop_event=cancel_event,
        )
        summary = dict(processor.last_summary)
    finally:
        processor.cleanup()

    csv_path_out: Optional[str] = None
    if export_csv and int(summary.get("frames_processed", 0) or 0) > 0:
        from annolid.annotation.labelme2csv import convert_json_to_csv

        csv_target = resolved_dir.parent / f"{resolved_dir.name}_tracking.csv"
        convert_json_to_csv(
            str(resolved_dir),
            csv_file=str(csv_target),
            force_rewrite_tracking_csv=True,
        )
        if csv_target.exists():
            csv_path_out = str(csv_target)

    ethogram_json_out: Optional[str] = None
    if export_ethogram and int(summary.get("frames_processed", 0) or 0) > 0:
        from annolid.data.videos import CV2Video
        from annolid.postprocessing.body_part_ethogram import (
            analyze_body_part_ethogram,
            export_body_part_ethogram_csvs,
        )

        vloader = CV2Video(str(resolved_video))
        try:
            vid_fps = float(vloader.get_fps() or 30.0)
            if vid_fps <= 0.0:
                vid_fps = 30.0
        finally:
            vloader.release()
        eth_report = analyze_body_part_ethogram(
            resolved_dir, fps=vid_fps, camera_view=req.camera_view
        )
        eth_out = export_body_part_ethogram_csvs(
            eth_report, resolved_dir.parent, stem=resolved_dir.name
        )
        ethogram_json_out = str(eth_out["ethogram_json"])

    if log_callback is not None:
        log_callback(message)
    if progress_callback is not None:
        progress_callback(100, message)

    return {
        "video_path": str(resolved_video),
        "annotation_dir": str(resolved_dir),
        "method": req.method,
        "message": message,
        "tracking_csv": csv_path_out,
        "ethogram_json": ethogram_json_out,
        **summary,
        "provenance": {
            "schema": "mouse_body_part_registration/v1",
            "annolid_version": str(get_version() or "0.0.0"),
            "generated_at_utc": _utc_now_iso(),
            "request": asdict(req),
        },
    }


def train_mouse_part_morph_net_service(
    *,
    preset: str = "balanced",
    granularity: str = "semantic",
    camera_view: str = "top",
    use_rgb: bool = True,
    canonical_align: bool = True,
    num_train_samples: int = 320,
    num_val_samples: int = 64,
    epochs: int = 18,
    batch_size: int = 16,
    learning_rate: float = 2.5e-3,
    device: Optional[str] = None,
    seed: int = 42,
    include_tail_prob: float = 0.80,
    adaptation_video_path: Optional[str | Path] = None,
    adaptation_annotation_dir: Optional[str | Path] = None,
    max_adaptation_crops: int = 40,
    save_path: Optional[str | Path] = None,
    export_onnx_path: Optional[str | Path] = None,
    log_callback: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Train/optimize a compact :class:`MousePartMorphNet` and save checkpoint + JSON report."""
    from annolid.segmentation.mouse_part_network import (
        MorphNetTrainConfig,
        MousePartMorphNetConfig,
        default_morph_net_checkpoint_dir,
        train_mouse_part_morph_net,
    )

    model_cfg = MousePartMorphNetConfig.from_preset(
        preset=preset,
        granularity=granularity,
        camera_view=camera_view,
        use_rgb=use_rgb,
        canonical_align=canonical_align,
    )

    cutie_crops: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    if adaptation_video_path:
        if log_callback is not None:
            log_callback(
                f"Harvesting real Cutie instance masks from {Path(adaptation_video_path).name} "
                "for ANTs SyN self-supervised distillation..."
            )
        cutie_crops = extract_cutie_instance_crops_from_video(
            adaptation_video_path,
            annotation_dir=adaptation_annotation_dir,
            max_crops=int(max_adaptation_crops),
            crop_size=max(96, model_cfg.input_size),
        )
        if log_callback is not None:
            log_callback(f"Collected {len(cutie_crops)} real Cutie instance crop(s).")

    resolved_save: Path
    if save_path:
        resolved_save = Path(save_path).expanduser().resolve()
    else:
        resolved_save = (
            default_morph_net_checkpoint_dir()
            / f"mouse_morph_{model_cfg.preset}_{model_cfg.granularity}_{model_cfg.camera_view}.pt"
        )

    train_cfg = MorphNetTrainConfig(
        model_config=model_cfg,
        num_train_samples=max(16, int(num_train_samples)),
        num_val_samples=max(8, int(num_val_samples)),
        epochs=max(1, int(epochs)),
        batch_size=max(2, int(batch_size)),
        learning_rate=float(learning_rate),
        device=device,
        seed=int(seed),
        include_tail_prob=float(include_tail_prob),
        cutie_adaptation_crops=cutie_crops,
        save_path=resolved_save,
        export_onnx_path=export_onnx_path,
    )

    report = train_mouse_part_morph_net(
        train_cfg,
        log_callback=log_callback,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    payload = report.to_dict()
    report_json_path = resolved_save.with_name(f"{resolved_save.stem}_report.json")
    atomic_write_json(report_json_path, payload, indent=2, ensure_ascii=False)
    payload["report_json_path"] = str(report_json_path)
    return payload


# ---------------------------------------------------------------------------
# CLI Entrypoints
# ---------------------------------------------------------------------------


def run_register_mouse_parts_cli(
    *,
    video_path: str | Path,
    annotation_dir: Optional[str | Path] = None,
    method: str = "atlas_3d_syn",
    camera_view: str = "auto",
    granularity: str = "semantic",
    tail_mode: str = "auto",
    polarity_override: str = "auto",
    work_size: int = 96,
    syn_iters_coarse: int = 18,
    syn_iters_fine: int = 12,
    syn_grad_sigma: float = 2.6,
    morph_checkpoint: Optional[str] = None,
    morph_preset: str = "micro",
    auto_bootstrap: bool = True,
    emit_keypoints: bool = False,
    qualify_labels: bool = False,
    persist_json: bool = False,
    device: Optional[str] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    step: int = 1,
    export_csv: bool = False,
    export_ethogram: bool = False,
    json_stdout: bool = False,
    out_json: Optional[str | Path] = None,
) -> int:
    """Execute ``annolid-run register-mouse-parts`` and return process exit code."""
    try:
        req = MouseBodyPartEstimationRequest(
            method=method,
            camera_view=camera_view,
            granularity=granularity,
            tail_mode=tail_mode,
            polarity_override=polarity_override,
            work_size=work_size,
            syn_iterations=(max(0, int(syn_iters_coarse)), max(0, int(syn_iters_fine))),
            syn_grad_sigma=float(syn_grad_sigma),
            qualify_label_with_instance=qualify_labels,
            emit_estimated_keypoints=emit_keypoints,
            morph_checkpoint_path=morph_checkpoint,
            morph_preset=morph_preset,
            auto_bootstrap_morph_net=bool(auto_bootstrap),
            device=device,
        )
        report = run_mouse_body_part_video_registration(
            video_path,
            annotation_dir=annotation_dir,
            request=req,
            start_frame=start_frame,
            end_frame=end_frame,
            step=step,
            persist_json=persist_json,
            export_csv=export_csv,
            export_ethogram=export_ethogram,
        )
    except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if out_json is not None:
        atomic_write_json(Path(out_json), report, indent=2, ensure_ascii=False)

    if json_stdout:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(report.get("message", "Mouse 3D body-part registration completed."))
        if report.get("mean_registration_dice") is not None:
            print(f"Mean Registration Dice: {report['mean_registration_dice']:.4f}")
        if report.get("polarity_anchor_frame") is not None:
            print(f"Polarity Anchor Frame: {report['polarity_anchor_frame']}")
        if report.get("polarity_ambiguous_frames"):
            print(f"Ambiguous Polarity Frames: {report['polarity_ambiguous_frames']}")
        if report.get("keypoints_emitted"):
            print(f"Estimated Keypoints Emitted: {report['keypoints_emitted']}")
        if report.get("tracking_csv"):
            print(f"Tracking CSV: {report['tracking_csv']}")

    return 0 if int(report.get("frames_processed", 0) or 0) > 0 else 2


def run_train_mouse_part_net_cli(
    *,
    preset: str = "balanced",
    granularity: str = "semantic",
    camera_view: str = "top",
    no_rgb: bool = False,
    num_train_samples: int = 320,
    num_val_samples: int = 64,
    epochs: int = 18,
    batch_size: int = 16,
    learning_rate: float = 2.5e-3,
    device: Optional[str] = None,
    seed: int = 42,
    adapt_video: Optional[str] = None,
    adapt_annotations: Optional[str] = None,
    max_adapt_crops: int = 40,
    output_checkpoint: Optional[str] = None,
    export_onnx: Optional[str] = None,
    json_stdout: bool = False,
    out_json: Optional[str | Path] = None,
) -> int:
    """Execute ``annolid-run train-mouse-part-net`` and return process exit code."""
    try:
        report = train_mouse_part_morph_net_service(
            preset=preset,
            granularity=granularity,
            camera_view=camera_view,
            use_rgb=not bool(no_rgb),
            num_train_samples=num_train_samples,
            num_val_samples=num_val_samples,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            seed=seed,
            adaptation_video_path=adapt_video,
            adaptation_annotation_dir=adapt_annotations,
            max_adaptation_crops=max_adapt_crops,
            save_path=output_checkpoint,
            export_onnx_path=export_onnx,
            log_callback=(None if json_stdout else print),
        )
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        RuntimeError,
        InterruptedError,
    ) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if out_json is not None:
        atomic_write_json(Path(out_json), report, indent=2, ensure_ascii=False)

    if json_stdout:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(
            f"MousePartMorphNet trained ({report['param_count']:,} params, "
            f"{report['checkpoint_size_kb']:.1f} KB FP16) | "
            f"best_val_dice={report['best_val_dice']:.4f} | "
            f"checkpoint={report['checkpoint_path']}"
        )
    return 0


def run_benchmark_body_parts_cli(
    *,
    threejs_dir: Optional[str | Path] = None,
    train_dataset_dir: Optional[str | Path] = None,
    output_dir: str | Path = "output/mouse_3d_body_part_paper_benchmark",
    device: str = "cpu",
    seed: int = 42,
    quick: bool = False,
    budgets: Optional[Sequence[int]] = None,
    no_figures: bool = False,
    json_stdout: bool = False,
) -> int:
    """Execute ``annolid-run benchmark-body-parts`` and return process exit code."""
    from annolid.segmentation.body_part_benchmark import (
        run_body_part_paper_benchmark,
    )

    try:
        report = run_body_part_paper_benchmark(
            threejs_dir=threejs_dir,
            train_dataset_dir=train_dataset_dir,
            output_dir=output_dir,
            device=device,
            seed=int(seed),
            quick=bool(quick),
            budgets=budgets,
            render_figures=not bool(no_figures),
            verbose=not bool(json_stdout),
        )
    except (
        FileNotFoundError,
        ValueError,
        OSError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"[annolid-run] {exc}", file=sys.stderr)
        return 2

    if json_stdout:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "ATLAS_GRANULARITY_SPECS",
    "FramePartEstimationResult",
    "InstancePartEstimate",
    "MouseBodyPartEstimationRequest",
    "VALID_ATLAS_GRANULARITIES",
    "VALID_CAMERA_VIEWS",
    "VALID_MOUSE_PART_METHODS",
    "estimate_mouse_body_parts_on_frame",
    "extract_cutie_instance_crops_from_video",
    "run_benchmark_body_parts_cli",
    "run_mouse_body_part_video_registration",
    "run_register_mouse_parts_cli",
    "run_train_mouse_part_net_cli",
    "train_mouse_part_morph_net_service",
]
