"""
Torchvision-based Mask R-CNN inference / tracking for Annolid.

No detectron2 dependency.  Uses the same torchvision model as
``detectron2_train.py`` and the standalone :class:`BBoxIOUTracker`.
"""

from __future__ import annotations

import itertools
import logging
import queue
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

import pycocotools.mask as mask_util

from annolid.annotation.keypoints import save_labels
from annolid.annotation.masks import mask_iou
from annolid.data import videos
from annolid.data.videos import key_frames
from annolid.postprocessing.quality_control import TracksResults, pred_dict_to_labelme
from annolid.segmentation.maskrcnn.coco_dataset import load_class_names
from annolid.segmentation.maskrcnn.model import build_maskrcnn_model
from annolid.tracker.simple_instances import SimpleInstances
from annolid.utils.bbox import nms_xyxy
from annolid.utils.devices import resolve_device_str
from annolid.utils.draw import blend_mask_overlay

logger = logging.getLogger(__name__)


def _get_device(device: Optional[str] = None) -> str:
    """Return the best available torch device string (MPS skipped by default for Mask R-CNN)."""
    if device is not None and str(device).strip():
        return resolve_device_str(device, allow_mps=False, torch_module=torch)
    return resolve_device_str(allow_mps=False, torch_module=torch)


def _nms_boxes(boxes: Any, scores: Any, iou_threshold: float) -> Any:
    """Run xyxy NMS using torchvision when available, else Annolid's NumPy kernel."""
    try:
        from torchvision.ops import nms

        return nms(boxes, scores, iou_threshold)
    except ImportError:
        kept = nms_xyxy(boxes, scores, iou_threshold)
        return torch.as_tensor(kept, dtype=torch.long)


def _build_model(
    num_classes: int,
    weights_path: str,
    device: str,
    model_arch: Optional[str] = None,
):
    """Load a trained torchvision Mask R-CNN model for inference."""
    model = build_maskrcnn_model(
        num_classes=num_classes,
        weights=weights_path,
        model_arch=model_arch,
        finetuning=True,
        pretrained=False,
    )
    model.to(device)
    model.eval()
    return model


def _to_instances(output: dict, image_size: tuple) -> SimpleInstances:
    """Convert a torchvision model output dict to SimpleInstances."""
    inst = SimpleInstances(image_size=image_size)
    inst.pred_boxes = output["boxes"]
    inst.pred_classes = output["labels"]
    inst.scores = output["scores"]
    if "masks" in output:
        # torchvision masks are [N, 1, H, W] probabilities → [N, H, W] binary
        inst.pred_masks = (output["masks"].squeeze(1) > 0.5).byte()
    return inst


class Segmentor:
    """Instance segmentation / tracking using torchvision Mask R-CNN.

    Drop-in replacement for the former detectron2-based ``Segmentor``.
    """

    def __init__(
        self,
        dataset_dir=None,
        model_pth_path=None,
        score_threshold=0.15,
        overlap_threshold=0.95,
        model_config=None,
        num_instances_per_class=1,
        model_arch: Optional[str] = None,
        *,
        device: Optional[str] = None,
        class_names: Optional[list[str]] = None,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.score_threshold = score_threshold
        self.overlap_threshold = overlap_threshold

        # Resolve class names: explicit arg -> COCO dataset_dir -> checkpoint metadata
        resolved_names: Optional[list[str]] = (
            [str(n) for n in class_names] if class_names else None
        )
        if resolved_names is None and self.dataset_dir:
            train_ann = Path(self.dataset_dir) / "train" / "annotations.json"
            if train_ann.is_file():
                resolved_names = load_class_names(str(train_ann))
        if resolved_names is None and model_pth_path:
            from annolid.utils.safe_torch_load import safe_torch_load

            ckpt_meta = safe_torch_load(model_pth_path, map_location="cpu")
            if isinstance(ckpt_meta, dict) and isinstance(
                ckpt_meta.get("class_names"), list
            ):
                resolved_names = [str(n) for n in ckpt_meta["class_names"]]
        if resolved_names is None:
            if not self.dataset_dir:
                raise ValueError(
                    "class_names could not be resolved: provide dataset_dir, class_names, or a checkpoint containing class_names metadata."
                )
            train_ann = Path(self.dataset_dir) / "train" / "annotations.json"
            resolved_names = load_class_names(str(train_ann))

        self.class_names = resolved_names
        self.num_classes = len(self.class_names) + 1  # +1 for background

        self.subject_queue: queue.PriorityQueue = queue.PriorityQueue(3)
        self.left_object_queue: queue.PriorityQueue = queue.PriorityQueue(3)
        self.right_object_queue: queue.PriorityQueue = queue.PriorityQueue(3)
        self.right_interact_queue: queue.PriorityQueue = queue.PriorityQueue(3)
        self.left_interact_queue: queue.PriorityQueue = queue.PriorityQueue(3)
        self._queue_counter = itertools.count()
        self.subject_instance_name = "Mouse"
        self.left_object_name = "LeftTeaball"
        self.right_object_name = "RightTeaball"
        self.left_interact_name = "LeftInteract"
        self.right_interact_name = "RightInteract"
        self.num_instances_per_class = num_instances_per_class
        self.custom_activation: dict = {}

        self.device = _get_device(device)
        self.model = _build_model(
            self.num_classes,
            model_pth_path,
            self.device,
            model_arch=model_arch,
        )

    def _predict(self, image_bgr: np.ndarray) -> SimpleInstances:
        """Run inference on a single BGR image and return SimpleInstances."""
        img_rgb = image_bgr[:, :, ::-1].copy()
        img_tensor = torch.as_tensor(
            img_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
        ).to(self.device)

        with torch.inference_mode():
            outputs = self.model([img_tensor])

        output = outputs[0]
        h, w = image_bgr.shape[:2]
        instances = _to_instances(output, (h, w))
        return instances.to("cpu")

    # ------------------------------------------------------------------
    # Output helpers
    # ------------------------------------------------------------------

    def to_labelme(self, instances, image_path: str, height: int, width: int) -> str:
        """Convert ``instances`` to a LabelMe JSON file and return its path."""
        import pandas as pd

        results = self._process_instances(instances, width=width)
        if results:
            df_res = pd.DataFrame(results)
            df_res = df_res.groupby(["instance_name"], sort=False).head(
                self.num_instances_per_class
            )
            results = df_res.to_dict(orient="records")
        frame_label_list = []
        for res in results:
            label_list = pred_dict_to_labelme(res)
            frame_label_list += label_list
        json_path = str(Path(image_path).with_suffix(".json"))
        save_labels(
            json_path,
            str(Path(image_path).name),
            frame_label_list,
            height,
            width,
            imageData=None,
            save_image_to_json=False,
        )
        return json_path

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def on_image(self, image_path: str, display: bool = True) -> None:
        """Run instance segmentation on a single image."""
        image = cv2.imread(image_path)
        if image is None:
            logger.warning("Failed to read image: %s", image_path)
            return
        height, width, _ = image.shape
        instances = self._predict(image)

        if len(instances) >= 1:
            self.to_labelme(instances, image_path, height, width)

        if display:
            vis_img = self._visualize(image, instances)
            cv2.imshow("Frame", vis_img)
            cv2.waitKey(0)

    def _visualize(self, image: np.ndarray, instances: SimpleInstances) -> np.ndarray:
        """Draw bounding boxes, labels, and semi-transparent masks on *image*."""
        vis = image.copy()
        boxes = instances.pred_boxes
        scores = instances.scores
        classes = instances.pred_classes
        has_mask = instances.has("pred_masks")

        # Generate distinct colours for each class without mutating global RNG state
        rng = np.random.default_rng(42)
        colors = rng.integers(0, 255, size=(self.num_classes + 1, 3)).tolist()

        for i in range(len(instances)):
            if scores[i] < self.score_threshold:
                continue

            cls_id = int(classes[i])
            # Map 1-based label back to 0-based class_names index
            cls_idx = cls_id - 1 if cls_id > 0 else 0
            color = tuple(colors[cls_id])
            label = (
                self.class_names[cls_idx]
                if 0 <= cls_idx < len(self.class_names)
                else f"cls_{cls_id}"
            )
            score = float(scores[i])

            x1, y1, x2, y2 = [int(v) for v in boxes[i].tolist()]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            text = f"{label} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
            cv2.putText(
                vis,
                text,
                (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

            if has_mask:
                mask = instances.pred_masks[i].numpy()
                blend_mask_overlay(vis, mask, color, alpha=0.4, in_place=True)

        return vis

    def on_image_folder(self, image_folder: str) -> None:
        """Run inference on all JPG/JPEG/PNG images in a folder in sorted order."""
        folder = Path(image_folder)
        imgs = sorted(
            str(p)
            for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
            for p in folder.glob(pattern)
            if p.is_file()
        )
        for img_path in imgs:
            self.on_image(img_path, display=False)

    def on_video(
        self,
        video_path: str,
        skip_frames: int = 1,
        on_keyframes: bool = False,
        tracking: bool = False,
        output_dir: Optional[str] = None,
    ):
        """Run inference (and optionally tracking) on a video file."""
        if not Path(video_path).exists():
            return

        step = max(1, int(skip_frames))
        self.cap = cv2.VideoCapture(video_path)
        is_opened = getattr(self.cap, "isOpened", None)
        if callable(is_opened) and not is_opened():
            self.cap.release()
            logger.warning("Failed to open video: %s", video_path)
            return
        try:
            num_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            tracker = None
            if tracking:
                from annolid.tracker.bbox_iou_tracker import BBoxIOUTracker

                tracker = BBoxIOUTracker(
                    video_height=height,
                    video_width=width,
                    max_num_instances=200,
                    max_lost_frame_count=30,
                    min_box_rel_dim=0.02,
                    min_instance_period=1,
                    track_iou_threshold=0.3,
                )

            if on_keyframes:
                out_img_dir = key_frames(video_path)
                self.on_image_folder(out_img_dir)

            tracking_results = []
            frame_number = 0
            for frame in videos.frame_from_video(self.cap, num_frames):
                if frame_number % step == 0:
                    instances = self._predict(frame)
                    out_dict: dict = {}
                    if tracker:
                        instances = tracker.update(instances)
                    num_instance = len(instances)
                    if num_instance == 0:
                        out_dict["frame_number"] = frame_number
                        out_dict["x1"] = None
                        out_dict["y1"] = None
                        out_dict["x2"] = None
                        out_dict["y2"] = None
                        out_dict["instance_name"] = None
                        out_dict["class_score"] = None
                        out_dict["segmentation"] = None
                        out_dict["tracking_id"] = None
                        tracking_results.append(out_dict)
                    else:
                        _res = self._process_instances(instances, frame_number, width)
                        tracking_results += _res
                frame_number += 1
                if frame_number % 100 == 0:
                    logger.info("Processing frame number: %d", frame_number)
        finally:
            self.cap.release()

        import pandas as pd

        if tracking_results:
            df = pd.DataFrame(tracking_results)
            df_top = df.groupby(
                ["frame_number", "instance_name"], sort=False, dropna=False
            ).head(self.num_instances_per_class)
        else:
            df_top = pd.DataFrame(
                columns=[
                    "frame_number",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "instance_name",
                    "class_score",
                    "segmentation",
                    "tracking_id",
                ]
            )
        if output_dir:
            output_dir_path = Path(output_dir)
            output_dir_path.mkdir(parents=True, exist_ok=True)
            tracking_results_csv = (
                output_dir_path / f"{Path(video_path).stem}"
                "_mask_rcnn_tracking_results_with_segmentation.csv"
            )
        else:
            tracking_results_csv = (
                str(Path(video_path).with_suffix(""))
                + "_mask_rcnn_tracking_results_with_segmentation.csv"
            )
        df_top.to_csv(tracking_results_csv)

        if on_keyframes:
            logger.info("Done. Please check your results in folder: %s", out_img_dir)
            return out_img_dir
        logger.info("Done!")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _save_pred_history(
        self, out_dict: dict, instance_name: str, instance_queue: queue.PriorityQueue
    ) -> None:
        if out_dict["instance_name"] == instance_name:
            if instance_queue.full():
                instance_queue.get()
            counter = getattr(self, "_queue_counter", None)
            if counter is None:
                counter = itertools.count()
                self._queue_counter = counter
            instance_queue.put((1 - out_dict["class_score"], next(counter), out_dict))

    @staticmethod
    def _overlap_with_queue(
        instance_queue: queue.PriorityQueue, out_dict: dict
    ) -> bool:
        if instance_queue.qsize() == 0:
            return True
        best_entry = instance_queue.get()
        try:
            return (
                mask_iou(best_entry[-1]["segmentation"], out_dict["segmentation"]) > 0
            )
        finally:
            instance_queue.put(best_entry)

    @staticmethod
    def _queues_overlap(
        queue_a: queue.PriorityQueue, queue_b: queue.PriorityQueue
    ) -> bool:
        if queue_a.qsize() == 0 or queue_b.qsize() == 0:
            return True
        entry_a = queue_a.get()
        entry_b = queue_b.get()
        try:
            return (
                mask_iou(entry_a[-1]["segmentation"], entry_b[-1]["segmentation"]) > 0
            )
        finally:
            queue_a.put(entry_a)
            queue_b.put(entry_b)

    def _overlap_with_subject_instance(self, out_dict: dict) -> bool:
        return self._overlap_with_queue(self.subject_queue, out_dict)

    def _overlap_with_left_object(self, out_dict: dict) -> bool:
        return self._overlap_with_queue(self.left_object_queue, out_dict)

    def _overlap_with_right_object(self, out_dict: dict) -> bool:
        return self._overlap_with_queue(self.right_object_queue, out_dict)

    def subject_overlap_with_right_object(self) -> bool:
        return self._queues_overlap(self.right_object_queue, self.subject_queue)

    def subject_overlap_with_left_object(self) -> bool:
        return self._queues_overlap(self.left_object_queue, self.subject_queue)

    def _process_instances(self, instances, frame_number: int = 0, width=None) -> list:
        """Convert ``SimpleInstances`` to a list of result dicts."""
        results = []
        out_dict: dict = {}
        num_instance = len(instances)
        boxes = instances.pred_boxes
        scores = instances.scores
        classes = instances.pred_classes

        if instances.has("ID"):
            tracking_ids = instances.ID
        else:
            tracking_ids = None

        # Apply global NMS across all classes
        boxes_t = (
            boxes
            if isinstance(boxes, torch.Tensor)
            else torch.as_tensor(boxes, dtype=torch.float32)
        )
        scores_t = (
            scores
            if isinstance(scores, torch.Tensor)
            else torch.as_tensor(scores, dtype=torch.float32)
        )
        _keep = _nms_boxes(boxes_t, scores_t, self.overlap_threshold)
        keep_indices = [
            int(idx) for idx in (_keep.tolist() if hasattr(_keep, "tolist") else _keep)
        ]
        boxes_np = (
            boxes_t[_keep].detach().cpu().numpy()
            if len(keep_indices) > 0
            else np.zeros((0, 4), dtype=np.float32)
        )
        scores_list = (
            scores_t[_keep].detach().cpu().tolist() if len(keep_indices) > 0 else []
        )
        if isinstance(classes, torch.Tensor):
            classes_list = (
                classes[_keep].detach().cpu().tolist() if len(keep_indices) > 0 else []
            )
        else:
            classes_list = [classes[idx] for idx in keep_indices]
        if tracking_ids is not None:
            if isinstance(tracking_ids, torch.Tensor):
                tracking_ids = (
                    tracking_ids[_keep].detach().cpu().tolist()
                    if len(keep_indices) > 0
                    else []
                )
            else:
                tracking_ids = [tracking_ids[idx] for idx in keep_indices]

        boxes = boxes_np.tolist()
        scores = scores_list
        classes = classes_list

        has_mask = instances.has("pred_masks")
        if has_mask and keep_indices:
            raw_masks = instances.pred_masks
            if isinstance(raw_masks, torch.Tensor):
                kept_masks = [
                    raw_masks[idx].detach().cpu().numpy() for idx in keep_indices
                ]
            else:
                kept_masks = [np.asarray(raw_masks[idx]) for idx in keep_indices]
            rles = [
                mask_util.encode(np.array(mask[:, :, None], order="F", dtype="uint8"))[
                    0
                ]
                for mask in kept_masks
            ]
            for rle in rles:
                rle["counts"] = rle["counts"].decode("utf-8")
        else:
            rles = []

        num_instance = len(boxes)

        for k in range(num_instance):
            box = boxes[k]
            out_dict["frame_number"] = frame_number
            out_dict["x1"] = box[0]
            out_dict["y1"] = box[1]
            out_dict["x2"] = box[2]
            out_dict["y2"] = box[3]
            out_dict["cx"] = (out_dict["x1"] + out_dict["x2"]) / 2
            out_dict["cy"] = (out_dict["y1"] + out_dict["y2"]) / 2
            # Map 1-based torchvision labels to 0-based class_names
            cls_idx = int(classes[k]) - 1
            if 0 <= cls_idx < len(self.class_names):
                out_dict["instance_name"] = self.class_names[cls_idx]
            else:
                out_dict["instance_name"] = f"cls_{classes[k]}"
            out_dict["class_score"] = scores[k]
            out_dict["segmentation"] = rles[k] if k < len(rles) else None
            if tracking_ids is not None:
                out_dict["tracking_id"] = tracking_ids[k]
            elif len(self.class_names) <= 1:
                out_dict["tracking_id"] = 0
            else:
                out_dict["tracking_id"] = None

            if scores[k] >= self.score_threshold:
                out_dict["instance_name"] = TracksResults.switch_left_right(
                    out_dict, width=width
                )

                if out_dict["instance_name"] == self.subject_instance_name:
                    self._save_pred_history(
                        out_dict, self.subject_instance_name, self.subject_queue
                    )
                elif out_dict["instance_name"] == self.left_object_name:
                    self._save_pred_history(
                        out_dict, self.left_object_name, self.left_object_queue
                    )
                elif out_dict["instance_name"] == self.right_object_name:
                    self._save_pred_history(
                        out_dict, self.right_object_name, self.right_object_queue
                    )
                elif out_dict["instance_name"] == self.left_interact_name:
                    self._save_pred_history(
                        out_dict, self.left_interact_name, self.left_interact_queue
                    )
                    if not self._overlap_with_subject_instance(out_dict):
                        out_dict = {}
                        continue
                    if not self._overlap_with_left_object(out_dict):
                        out_dict = {}
                        continue
                elif out_dict["instance_name"] == self.right_interact_name:
                    self._save_pred_history(
                        out_dict, self.right_interact_name, self.right_interact_queue
                    )
                    if not self._overlap_with_subject_instance(out_dict):
                        out_dict = {}
                        continue
                    if not self._overlap_with_right_object(out_dict):
                        out_dict = {}
                        continue

                results.append(out_dict)
            out_dict = {}
        return results

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def extract_mask_roi_features(self, frame):
        """Extract Mask R-CNN ROI features from a video frame."""
        im = frame[:, :, ::-1].copy()
        image = torch.as_tensor(im.astype("float32").transpose(2, 0, 1) / 255.0).to(
            self.device
        )

        self.model.eval()
        with torch.inference_mode():
            images, _ = self.model.transform([image])
            features = self.model.backbone(images.tensors)
            _proposals, _ = self.model.rpn(images, features)
            # Return backbone features as a proxy
            return features

    def extract_backbone_features(self, frame):
        """Extract backbone feature maps from a video frame."""
        im = frame[:, :, ::-1].copy()
        image = torch.as_tensor(im.astype("float32").transpose(2, 0, 1) / 255.0).to(
            self.device
        )

        self.model.eval()
        with torch.inference_mode():
            images, _ = self.model.transform([image])
            return self.model.backbone(images.tensors)

    def get_activation_from_layer(self, layer_name: str):
        """Return a forward-hook that captures output from a named layer."""

        def hook(model, input, output):
            self.custom_activation[layer_name] = output

        return hook

    # Preserve legacy spelling for external callers
    get_activation_frome_layer = get_activation_from_layer
