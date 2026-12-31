"""YOLO, OBB, classification, and DINO-KpSeg result extraction and LabelMe export mixin."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from annolid.annotation.keypoints import save_labels
from annolid.annotation.polygons import simplify_polygons
from annolid.gui.shape import Shape
from annolid.segmentation.dino_kpseg.inference_bridge import (
    extract_results as extract_dino_kpseg_results,
    instance_masks_from_shapes,
    load_prompt_shapes as load_dino_kpseg_prompt_shapes,
)
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.logger import logger

__all__ = ["YoloResultExtractionMixin"]


class YoloResultExtractionMixin:
    """Extract detection, segmentation, OBB, pose, and classification results into LabelMe shapes."""

    @staticmethod
    def _extract_classification_metadata(
        detection_result: Any,
    ) -> Tuple[Optional[Dict[str, bool]], Optional[Dict[str, Any]]]:
        """Extract LabelMe frame flags + structured metadata from Ultralytics ``result.probs``."""
        probs = getattr(detection_result, "probs", None)
        if probs is None:
            return None, None
        names = getattr(detection_result, "names", {}) or {}

        def _name_for(idx: int) -> str:
            if isinstance(names, dict):
                return str(names.get(idx, names.get(str(idx), idx)))
            if isinstance(names, (list, tuple)) and 0 <= idx < len(names):
                return str(names[idx])
            return str(idx)

        try:
            top1_idx = int(getattr(probs, "top1"))
            top1_conf_raw = getattr(probs, "top1conf", None)
            if hasattr(top1_conf_raw, "item"):
                top1_conf = float(top1_conf_raw.item())
            elif top1_conf_raw is not None:
                top1_conf = float(top1_conf_raw)
            else:
                top1_conf = 1.0
        except Exception:
            return None, None

        top1_label = _name_for(top1_idx)
        top5_entries: List[Dict[str, Any]] = []
        raw_top5 = getattr(probs, "top5", None)
        raw_top5conf = getattr(probs, "top5conf", None)
        if raw_top5 is not None:
            try:
                idxs = list(raw_top5)
                confs = (
                    raw_top5conf.cpu().tolist()
                    if hasattr(raw_top5conf, "cpu")
                    else (list(raw_top5conf) if raw_top5conf is not None else [])
                )
                for rank_i, cls_idx in enumerate(idxs):
                    c_i = int(cls_idx)
                    c_val = float(confs[rank_i]) if rank_i < len(confs) else None
                    top5_entries.append(
                        {"class_id": c_i, "label": _name_for(c_i), "score": c_val}
                    )
            except Exception:
                top5_entries = []

        flags = {top1_label: True}
        other_data: Dict[str, Any] = {
            "classification": {
                "top1_id": top1_idx,
                "top1_label": top1_label,
                "top1_conf": top1_conf,
                "top5": top5_entries,
            }
        }
        return flags, other_data

    @staticmethod
    def _legacy_labelme_json_path(output_dir: Path, *, frame_index: int) -> Path:
        return output_dir / f"{int(frame_index):09d}.json"

    @classmethod
    def _frame_has_existing_output(cls, output_dir: Path, *, frame_index: int) -> bool:
        # Support both the current "<folder>_000000123.json" and the legacy "000000123.json".
        candidates = (
            cls._labelme_json_path(output_dir, frame_index=int(frame_index)),
            cls._legacy_labelme_json_path(output_dir, frame_index=int(frame_index)),
        )
        for path in candidates:
            try:
                if path.exists() and path.stat().st_size > 0:
                    return True
            except Exception:
                continue
        return False

    def _frame_has_existing_store_record(
        self, output_dir: Path, *, frame_index: int
    ) -> bool:
        store = AnnotationStore.for_frame_path(
            self._labelme_json_path(output_dir, frame_index=int(frame_index))
        )
        try:
            return store.has_frame_fast(int(frame_index))
        except Exception:
            return False

    def _load_prompt_shapes(
        self,
        output_directory: Path,
        *,
        frame_index: int,
    ) -> List[Dict[str, object]]:
        return load_dino_kpseg_prompt_shapes(
            output_directory,
            frame_index=int(frame_index),
            labelme_json_path=self._labelme_json_path,
            legacy_labelme_json_path=self._legacy_labelme_json_path,
        )

    def _instance_masks_from_shapes(
        self,
        shapes: Sequence[Dict[str, object]],
        *,
        frame_hw: Tuple[int, int],
    ) -> List[Tuple[int, np.ndarray]]:
        return instance_masks_from_shapes(
            shapes,
            frame_hw=(int(frame_hw[0]), int(frame_hw[1])),
            pose_schema=getattr(self, "pose_schema", None),
            instance_label_to_gid=getattr(self, "_instance_label_to_gid", {}),
        )

    def extract_dino_kpseg_results(
        self,
        frame_bgr: np.ndarray,
        *,
        bboxes: Optional[np.ndarray] = None,
        instance_masks: Optional[Sequence[Tuple[int, np.ndarray]]] = None,
        instance_ids: Optional[Sequence[object]] = None,
    ) -> list:
        return extract_dino_kpseg_results(
            frame_bgr=frame_bgr,
            model=self.model,
            model_type=self.model_type,
            keypoint_names=self.keypoint_names,
            inference_config=getattr(self, "_dino_kpseg_inference_config", {}),
            bboxes=bboxes,
            instance_masks=instance_masks,
            instance_ids=instance_ids,
            shape_factory=Shape,
            log=logger,
        )

    @staticmethod
    def _extract_finite_track_ids(track_tensor: Any, num_instances: int) -> List[int]:
        fallback = list(range(num_instances))
        if track_tensor is None or num_instances <= 0:
            return fallback
        try:
            raw = (
                track_tensor.cpu().tolist()
                if hasattr(track_tensor, "cpu")
                else track_tensor
            )
            if not isinstance(raw, list):
                raw = [raw]
            if len(raw) != num_instances:
                return fallback
            out: List[int] = []
            for idx, val in enumerate(raw):
                fval = float(val)
                out.append(int(round(fval)) if math.isfinite(fval) else idx)
            return out
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "Failed extracting YOLO track IDs; using sequential group IDs: %s",
                exc,
                exc_info=True,
            )
            return fallback

    def _extract_obb_results(
        self,
        obb_obj: Any,
        *,
        names: Any,
        resolve_class_name,
    ) -> List[Shape]:
        annotations: List[Shape] = []
        corners_tensor = getattr(obb_obj, "xyxyxyxy", None)
        if corners_tensor is None:
            return annotations
        try:
            corners_list = (
                corners_tensor.cpu().tolist()
                if hasattr(corners_tensor, "cpu")
                else list(corners_tensor)
            )
        except Exception:
            return annotations
        if not isinstance(corners_list, list) or not corners_list:
            return annotations

        num_instances = len(corners_list)
        xywhr_tensor = getattr(obb_obj, "xywhr", None)
        xywhr_list = None
        if xywhr_tensor is not None:
            try:
                raw_r = (
                    xywhr_tensor.cpu().tolist()
                    if hasattr(xywhr_tensor, "cpu")
                    else list(xywhr_tensor)
                )
                if isinstance(raw_r, list):
                    xywhr_list = raw_r
            except Exception:
                xywhr_list = None

        conf_tensor = getattr(obb_obj, "conf", None)
        conf_list = None
        if conf_tensor is not None:
            try:
                raw_c = (
                    conf_tensor.cpu().tolist()
                    if hasattr(conf_tensor, "cpu")
                    else list(conf_tensor)
                )
                conf_list = raw_c if isinstance(raw_c, list) else [raw_c]
            except Exception:
                conf_list = None

        cls_ids: List[int] = []
        cls_tensor = getattr(obb_obj, "cls", None)
        if cls_tensor is not None:
            try:
                raw_cls = (
                    cls_tensor.int().cpu().tolist()
                    if hasattr(cls_tensor, "cpu")
                    else list(cls_tensor)
                )
                cls_ids = (
                    [int(c) for c in raw_cls]
                    if isinstance(raw_cls, list)
                    else [int(raw_cls)]
                )
            except Exception:
                cls_ids = []

        group_ids = self._extract_finite_track_ids(
            getattr(obb_obj, "id", None), num_instances
        )
        class_names = [
            resolve_class_name(cls_ids[idx], names) if idx < len(cls_ids) else ""
            for idx in range(num_instances)
        ]
        class_name_counts = {k: class_names.count(k) for k in set(class_names) if k}

        for idx in range(num_instances):
            pts = corners_list[idx]
            if not isinstance(pts, (list, tuple)) or len(pts) < 4:
                continue
            clean_pts: List[List[float]] = []
            valid = True
            for pt in pts[:4]:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    valid = False
                    break
                px, py = float(pt[0]), float(pt[1])
                if not (math.isfinite(px) and math.isfinite(py)):
                    valid = False
                    break
                clean_pts.append([px, py])
            if not valid or len(clean_pts) < 4:
                continue
            group_id = int(group_ids[idx])
            class_name = class_names[idx] or "object"
            instance_label = class_name
            if class_names[idx] and class_name_counts.get(class_names[idx], 0) > 1:
                instance_label = f"{class_names[idx]}_{group_id}"
            obb_shape = Shape(
                class_name,
                shape_type="polygon",
                description=self.model_type,
                flags={},
                group_id=group_id,
                visible=True,
            )
            obb_shape.points = clean_pts
            obb_shape.other_data["instance_id"] = int(group_id)
            obb_shape.other_data["instance_label"] = instance_label
            obb_shape.other_data["obb"] = True
            if conf_list is not None and idx < len(conf_list):
                cval = float(conf_list[idx])
                if math.isfinite(cval):
                    obb_shape.other_data["score"] = cval
            if xywhr_list is not None and idx < len(xywhr_list):
                row = xywhr_list[idx]
                if isinstance(row, (list, tuple)) and len(row) >= 5:
                    vals = [float(v) for v in row[:5]]
                    if all(math.isfinite(v) for v in vals):
                        obb_shape.other_data["obb_xywhr"] = vals
                        obb_shape.other_data["angle_rad"] = vals[4]
            annotations.append(obb_shape)

        self.detection_count = int(getattr(self, "detection_count", 0)) + len(
            annotations
        )
        return annotations

    def extract_yolo_results(
        self,
        detection_result,
        save_bbox: bool = False,
        save_track: bool = False,
        *,
        kpt_conf: Optional[float] = None,
    ) -> list:
        """
        Extracts YOLO results from a single detection result, returning a list of Shape objects.

        Supports Detection (``boxes``), Instance Segmentation (``masks``), Pose Estimation
        (``keypoints``), and Oriented Bounding Boxes (``obb``).
        """
        annotations: List[Shape] = []
        eff_kpt_conf = (
            float(kpt_conf) if kpt_conf is not None else getattr(self, "kpt_conf", None)
        )

        def _resolve_class_name(cls_id: int, names_obj: object) -> str:
            prompt_names = getattr(self, "prompt_class_names", None)
            if isinstance(prompt_names, list) and 0 <= int(cls_id) < len(prompt_names):
                name = str(prompt_names[int(cls_id)]).strip()
                if name:
                    return name
            if isinstance(names_obj, dict):
                return str(
                    names_obj.get(int(cls_id), names_obj.get(str(int(cls_id)), cls_id))
                )
            if isinstance(names_obj, (list, tuple)) and 0 <= int(cls_id) < len(
                names_obj
            ):
                return str(names_obj[int(cls_id)])
            return str(cls_id)

        names = getattr(detection_result, "names", {}) or {}
        boxes_obj = getattr(detection_result, "boxes", None)
        obb_obj = getattr(detection_result, "obb", None)
        if boxes_obj is None and obb_obj is not None:
            return self._extract_obb_results(
                obb_obj, names=names, resolve_class_name=_resolve_class_name
            )

        def _safe_tolist(obj: Any) -> Any:
            if obj is None:
                return None
            val = obj.detach() if hasattr(obj, "detach") else obj
            val = val.cpu() if hasattr(val, "cpu") else val
            if hasattr(val, "tolist"):
                return val.tolist()
            return list(val)

        boxes_xywh = (
            _safe_tolist(getattr(boxes_obj, "xywh", None))
            if boxes_obj is not None
            else []
        )
        boxes_xywh_list = boxes_xywh if isinstance(boxes_xywh, list) else None
        boxes_conf = getattr(boxes_obj, "conf", None) if boxes_obj is not None else None
        boxes_conf_list = None
        if boxes_conf is not None:
            try:
                raw_conf = _safe_tolist(boxes_conf)
                if isinstance(raw_conf, list):
                    boxes_conf_list = raw_conf
                else:
                    boxes_conf_list = [raw_conf]
            except Exception:
                boxes_conf_list = None

        keypoints = getattr(detection_result, "keypoints", None)
        kpts_xy = getattr(keypoints, "xy", None) if keypoints is not None else None
        kpts_conf = getattr(keypoints, "conf", None) if keypoints is not None else None

        num_instances = 0
        try:
            num_instances = (
                len(boxes_xywh_list)
                if boxes_xywh_list is not None
                else int(len(boxes_xywh))
            )
        except Exception:
            num_instances = 0
        if num_instances == 0 and kpts_xy is not None:
            try:
                shape_k = getattr(kpts_xy, "shape", None)
                if shape_k is not None and len(shape_k) >= 2 and int(shape_k[1]) > 0:
                    num_instances = int(shape_k[0])
            except Exception:
                num_instances = 0

        group_ids: List[int] = self._extract_finite_track_ids(
            getattr(boxes_obj, "id", None) if boxes_obj is not None else None,
            num_instances,
        )

        masks = getattr(detection_result, "masks", None)
        cls_ids: List[int] = []
        if boxes_obj is not None:
            cls_tensor = getattr(boxes_obj, "cls", None)
            if cls_tensor is not None:
                try:
                    raw_cls = cls_tensor.int().cpu().tolist()
                    if isinstance(raw_cls, list):
                        cls_ids = [int(c) for c in raw_cls]
                    else:
                        cls_ids = [int(raw_cls)]
                except Exception:
                    cls_ids = []
            if not cls_ids:
                try:
                    cls_ids = [int(box.cls) for box in boxes_obj]
                except Exception:
                    cls_ids = []
        class_names: List[str] = []
        for idx in range(num_instances):
            name = ""
            if idx < len(cls_ids):
                name = _resolve_class_name(cls_ids[idx], names)
            class_names.append(name)
        class_name_counts = {k: class_names.count(k) for k in set(class_names) if k}

        # Process each detection instance (bbox/mask/keypoints share the same index).
        for idx in range(num_instances):
            group_id = int(group_ids[idx])
            class_name = class_names[idx] if idx < len(class_names) else ""
            safe_label = class_name or "object"
            instance_label = safe_label
            if class_name and class_name_counts.get(class_name, 0) > 1:
                instance_label = f"{class_name}_{group_id}"

            if kpts_xy is not None:
                try:
                    xy_row = _safe_tolist(kpts_xy[idx]) or []
                except Exception:
                    xy_row = []
                conf_row = None
                if kpts_conf is not None:
                    try:
                        conf_row = _safe_tolist(kpts_conf[idx])
                    except Exception:
                        conf_row = None

                for kpt_id, kpt in enumerate(xy_row):
                    if not isinstance(kpt, (list, tuple)) or len(kpt) < 2:
                        continue
                    kx, ky = float(kpt[0]), float(kpt[1])
                    if not (math.isfinite(kx) and math.isfinite(ky)):
                        continue
                    conf_val = (
                        float(conf_row[kpt_id])
                        if conf_row is not None and kpt_id < len(conf_row)
                        else None
                    )
                    if conf_val is not None and not math.isfinite(conf_val):
                        if eff_kpt_conf is not None:
                            continue
                        conf_val = None
                    # Ultralytics encodes undetected keypoints as (0.0, 0.0) with conf == 0.0.
                    # Do not emit them as visible keypoints at the image origin.
                    if (
                        kx == 0.0
                        and ky == 0.0
                        and (conf_val is None or conf_val <= 0.0)
                    ):
                        continue
                    if (
                        eff_kpt_conf is not None
                        and conf_val is not None
                        and conf_val < float(eff_kpt_conf)
                    ):
                        continue
                    if self.keypoint_names and kpt_id < len(self.keypoint_names):
                        kpt_label = str(self.keypoint_names[kpt_id])
                    else:
                        kpt_label = str(kpt_id)
                    keypoint_shape = Shape(
                        kpt_label,
                        shape_type="point",
                        description=self.model_type,
                        flags={},
                        group_id=group_id,
                    )
                    keypoint_shape.points = [[kx, ky]]
                    if conf_val is not None:
                        keypoint_shape.other_data["score"] = conf_val
                    keypoint_shape.other_data["instance_id"] = int(group_id)
                    keypoint_shape.other_data["instance_label"] = instance_label
                    if class_name:
                        keypoint_shape.other_data["class_name"] = class_name
                    annotations.append(keypoint_shape)

            box_coords = None
            if boxes_xywh_list is not None and idx < len(boxes_xywh_list):
                box_coords = boxes_xywh_list[idx]
            elif boxes_xywh is not None and idx < len(boxes_xywh):
                box_coords = boxes_xywh[idx].tolist()

            if save_bbox and box_coords is not None:
                x, y, w, h = [float(v) for v in box_coords[:4]]
                if all(math.isfinite(v) for v in (x, y, w, h)):
                    x1, y1 = x - w / 2, y - h / 2
                    x2, y2 = x + w / 2, y + h / 2
                    bbox_shape = Shape(
                        safe_label,
                        shape_type="rectangle",
                        description=self.model_type,
                        flags={},
                        group_id=group_id,
                    )
                    bbox_shape.points = [[x1, y1], [x2, y2]]
                    bbox_shape.other_data["instance_id"] = int(group_id)
                    bbox_shape.other_data["instance_label"] = instance_label
                    if boxes_conf_list is not None and idx < len(boxes_conf_list):
                        bbox_shape.other_data["score"] = float(boxes_conf_list[idx])
                    annotations.append(bbox_shape)

            if save_track and box_coords is not None:
                x, y, w, h = [float(v) for v in box_coords[:4]]
                if math.isfinite(x) and math.isfinite(y):
                    track_key = str(group_id)
                    track = self.track_history[track_key]
                    track.append((x, y))
                    if len(track) > 30:
                        track.pop(0)
                    if len(track) > 1:
                        shape_track = Shape(
                            f"track_{track_key}",
                            shape_type="linestrip",
                            description=self.model_type,
                            flags={},
                            group_id=group_id,
                            visible=True,
                        )
                        shape_track.points = np.array(track).tolist()
                        shape_track.other_data["instance_id"] = int(group_id)
                        shape_track.other_data["instance_label"] = instance_label
                        annotations.append(shape_track)

            if masks is not None:
                try:
                    mask = masks[idx]
                except Exception:
                    mask = None
                if mask is not None:
                    try:
                        import cv2

                        raw_xy = [
                            poly
                            for poly in (getattr(mask, "xy", None) or [])
                            if poly is not None and len(poly) > 0
                        ]
                        polygons = simplify_polygons(raw_xy)
                        emitted_any = False
                        for poly_idx, polygon in enumerate(polygons):
                            contour_points = polygon.tolist()
                            if len(contour_points) <= 2 and poly_idx < len(raw_xy):
                                # Small masks can collapse below 3 vertices after approxPolyDP;
                                # fall back to the unsimplified contour before dropping.
                                raw_pts = np.asarray(raw_xy[poly_idx], dtype=np.float32)
                                if raw_pts.ndim == 2 and len(raw_pts) >= 3:
                                    contour_points = raw_pts.tolist()
                            if len(contour_points) <= 2:
                                continue
                            area = float(
                                cv2.contourArea(
                                    np.asarray(contour_points, dtype=np.float32)
                                )
                            )
                            if not math.isfinite(area) or area <= 0.0:
                                continue
                            segmentation_shape = Shape(
                                safe_label,
                                shape_type="polygon",
                                description=self.model_type,
                                flags={},
                                group_id=group_id,
                                visible=True,
                            )
                            segmentation_shape.points = contour_points
                            segmentation_shape.other_data["instance_id"] = int(group_id)
                            segmentation_shape.other_data["instance_label"] = (
                                instance_label
                            )
                            if boxes_conf_list is not None and idx < len(
                                boxes_conf_list
                            ):
                                segmentation_shape.other_data["score"] = float(
                                    boxes_conf_list[idx]
                                )
                            annotations.append(segmentation_shape)
                            emitted_any = True
                        if not emitted_any and box_coords is not None and not save_bbox:
                            # Preserve detection via bbox fallback when mask contour was degenerate.
                            x, y, w, h = [float(v) for v in box_coords[:4]]
                            if (
                                all(math.isfinite(v) for v in (x, y, w, h))
                                and w > 0
                                and h > 0
                            ):
                                fb_shape = Shape(
                                    safe_label,
                                    shape_type="rectangle",
                                    description=self.model_type,
                                    flags={},
                                    group_id=group_id,
                                )
                                fb_shape.points = [
                                    [x - w / 2, y - h / 2],
                                    [x + w / 2, y + h / 2],
                                ]
                                fb_shape.other_data["instance_id"] = int(group_id)
                                fb_shape.other_data["instance_label"] = instance_label
                                if boxes_conf_list is not None and idx < len(
                                    boxes_conf_list
                                ):
                                    fb_shape.other_data["score"] = float(
                                        boxes_conf_list[idx]
                                    )
                                annotations.append(fb_shape)
                    except Exception as exc:
                        logger.error("Error processing mask: %s", exc)

        self.detection_count = int(getattr(self, "detection_count", 0)) + int(
            num_instances
        )
        return annotations

    @staticmethod
    def _labelme_json_path(output_dir: Path, *, frame_index: int) -> Path:
        return output_dir / f"{output_dir.name}_{int(frame_index):09d}.json"

    def save_yolo_to_labelme(
        self,
        annotations: list,
        frame_shape: tuple,
        output_dir: Path,
        *,
        frame_index: Optional[int] = None,
        image_path: str = "",
        flags: Optional[Dict[str, Any]] = None,
        other_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Append YOLO annotations to the per-folder annotation store, and (optionally) write a LabelMe JSON file.

        Args:
            annotations (list): List of Shape objects.
            frame_shape (tuple): Tuple containing (height, width, channels).
            output_dir (Path): Output directory where JSON will be saved.
        """
        height, width, _ = frame_shape
        if frame_index is None:
            frame_index = int(self.frame_count)
        output_path = self._labelme_json_path(output_dir, frame_index=int(frame_index))
        save_labels(
            filename=str(output_path),
            imagePath=str(image_path or ""),
            label_list=annotations,
            height=height,
            width=width,
            save_image_to_json=False,
            flags=flags,
            otherData=other_data,
            persist_json=bool(getattr(self, "persist_json", False)),
        )
