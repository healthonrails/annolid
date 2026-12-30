from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from annolid.engine.registry import ModelPluginBase, register_model
from annolid.yolo import is_prompt_free_yoloe, is_yoloe_model

logger = logging.getLogger(__name__)


def _split_classes(value: Optional[str]) -> List[str]:
    if not value:
        return []
    out: List[str] = []
    for part in str(value).replace("\n", ",").split(","):
        name = part.strip()
        if name:
            out.append(name)
    return out


def _looks_like_prompt_free_yoloe(weight: str) -> bool:
    return is_prompt_free_yoloe(weight)


def _load_visual_prompts_json(path: Path) -> Tuple[Dict[str, Any], Optional[List[str]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Visual prompts file must contain a JSON object: {path}")

    prompts = raw.get("visual_prompts", raw)
    if not isinstance(prompts, dict):
        raise ValueError(
            f"Visual prompts must be a JSON object with keys 'bboxes' and 'cls': {path}"
        )

    names = raw.get("names", None)
    if names is None and isinstance(prompts.get("names", None), list):
        names = prompts.get("names", None)
    if names is not None:
        if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
            raise ValueError(
                f"'names' must be a JSON list of strings if provided: {path}"
            )

    bboxes = prompts.get("bboxes", None)
    cls = prompts.get("cls", None)
    if bboxes is None or cls is None:
        raise ValueError(f"Visual prompts JSON must include 'bboxes' and 'cls': {path}")
    if not isinstance(bboxes, list) or not isinstance(cls, list):
        raise ValueError(
            f"Visual prompts 'bboxes' and 'cls' must be lists (will be converted to numpy arrays internally): {path}"
        )
    if len(bboxes) != len(cls):
        raise ValueError(
            f"Visual prompts length mismatch: {len(bboxes)} bboxes vs {len(cls)} cls: {path}"
        )

    if not bboxes or not cls:
        raise ValueError(
            f"Visual prompts must contain at least one bbox and class: {path}"
        )
    validated_bboxes: List[List[float]] = []
    validated_cls: List[int] = []
    for idx, (box, cls_val) in enumerate(zip(bboxes, cls)):
        if isinstance(cls_val, bool):
            raise ValueError(
                f"Visual prompt cls #{idx} must be a non-negative integer, not bool: {path}"
            )
        cls_int = int(cls_val)
        if cls_int < 0:
            raise ValueError(
                f"Visual prompt cls #{idx} must be non-negative, got {cls_int}: {path}"
            )
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(
                f"Visual prompt bbox #{idx} must have 4 coordinates [x1, y1, x2, y2]: {path}"
            )
        coords = [float(v) for v in box]
        if not all(math.isfinite(v) for v in coords):
            raise ValueError(
                f"Visual prompt bbox #{idx} contains non-finite coordinates: {path}"
            )
        x1, y1, x2, y2 = (
            min(coords[0], coords[2]),
            min(coords[1], coords[3]),
            max(coords[0], coords[2]),
            max(coords[1], coords[3]),
        )
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                f"Visual prompt bbox #{idx} is degenerate (zero width/height): {path}"
            )
        validated_bboxes.append([x1, y1, x2, y2])
        validated_cls.append(cls_int)

    return {"bboxes": validated_bboxes, "cls": validated_cls}, (
        list(names) if names else None
    )


def _load_visual_prompts_from_labelme(path: Path) -> Tuple[Dict[str, Any], List[str]]:
    from annolid.utils.annotation_store import load_labelme_json

    data = load_labelme_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"LabelMe JSON must be an object: {path}")
    shapes = data.get("shapes", [])
    if not isinstance(shapes, list):
        raise ValueError(f"LabelMe JSON 'shapes' must be a list: {path}")

    rectangles: List[Tuple[str, List[float]]] = []
    for shape in shapes:
        if not isinstance(shape, dict):
            continue
        shape_type = str(shape.get("shape_type", "")).lower()
        if shape_type not in {"rectangle", "polygon"}:
            continue
        label = str(shape.get("label", "") or "").strip()
        points = shape.get("points", None)
        min_pts = 2 if shape_type == "rectangle" else 3
        if not label or not isinstance(points, list) or len(points) < min_pts:
            continue
        xs: List[float] = []
        ys: List[float] = []
        for pt in points:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            px, py = float(pt[0]), float(pt[1])
            if math.isfinite(px) and math.isfinite(py):
                xs.append(px)
                ys.append(py)
        if len(xs) < min_pts:
            continue
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x2 <= x1 or y2 <= y1:
            continue
        rectangles.append((label, [x1, y1, x2, y2]))

    if not rectangles:
        raise ValueError(f"No labeled rectangle or polygon shapes found in: {path}")

    class_names = sorted({label for label, _ in rectangles})
    mapping = {name: idx for idx, name in enumerate(class_names)}
    bboxes: List[List[float]] = []
    cls: List[int] = []
    for label, bbox in rectangles:
        bboxes.append(bbox)
        cls.append(int(mapping[label]))

    return {"bboxes": bboxes, "cls": cls}, class_names


@register_model
class YOLOLabelMePlugin(ModelPluginBase):
    name = "yolo_labelme"
    description = (
        "Run Ultralytics YOLO/YOLOE inference and export LabelMe JSON "
        "(supports custom trained weights, YOLOE text/visual prompts, batching, and CSV export)."
    )
    required_capabilities = ("yolo",)
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--source",
                "--weights",
            ),
        ),
        (
            "Outputs and run location",
            (
                "--output-dir",
                "--save-video",
                "--save-csv",
            ),
        ),
        (
            "Model and runtime",
            (
                "--device",
                "--imgsz",
                "--half",
                "--batch",
            ),
        ),
        (
            "Inference controls",
            (
                "--conf",
                "--iou",
                "--max-det",
                "--skip-existing",
            ),
        ),
        (
            "Prompting controls",
            (
                "--classes",
                "--visual-prompts",
                "--visual-prompts-labelme",
            ),
        ),
        (
            "Frame range and tracking",
            (
                "--start-frame",
                "--end-frame",
                "--step",
                "--no-tracking",
                "--tracker",
            ),
        ),
        (
            "Export behavior",
            ("--save-pose-bbox",),
        ),
    )
    predict_examples = (
        "annolid-run predict yolo_labelme --weights /path/to/best.pt --source /path/to/video.mp4 --conf 0.3 --save-csv",
        "annolid-run predict yolo_labelme --weights yoloe-26s-seg.pt --source /path/to/video.mp4 --classes 'mouse,arena'",
        "annolid-run predict yolo_labelme --weights yolo11s-seg.pt --source /path/to/video.mp4 --no-tracking --batch 8 --skip-existing",
    )

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--weights",
            default="yoloe-26s-seg.pt",
            help="YOLO/YOLOE weights (asset name or path). For prompt-free YOLOE use '*-pf.pt'.",
        )
        parser.add_argument(
            "--source",
            required=True,
            help="Image/video path. Writes LabelMe JSON into an output folder.",
        )
        parser.add_argument(
            "--output-dir",
            default=None,
            help="Output directory. Default: <source-without-suffix>/",
        )
        parser.add_argument(
            "--device",
            default=None,
            help="Inference device: auto, 'cpu', 'mps', or '0' for CUDA GPU 0",
        )
        parser.add_argument(
            "--conf",
            type=float,
            default=None,
            help="Confidence threshold (e.g. 0.25)",
        )
        parser.add_argument(
            "--iou",
            type=float,
            default=None,
            help="NMS IoU threshold (e.g. 0.7)",
        )
        parser.add_argument(
            "--imgsz",
            type=int,
            default=None,
            help="Inference image size in pixels (e.g. 640)",
        )
        parser.add_argument(
            "--max-det",
            type=int,
            default=None,
            help="Maximum detections per frame",
        )
        parser.add_argument(
            "--half",
            action="store_true",
            help="Use FP16 half precision on supported GPUs",
        )
        parser.add_argument(
            "--batch",
            type=int,
            default=1,
            help="Frame batch size for video inference when --no-tracking is set",
        )
        parser.add_argument(
            "--skip-existing",
            action="store_true",
            help="Resume by skipping frames that already have saved annotations",
        )
        parser.add_argument(
            "--save-video",
            default=None,
            help="Optional path to write an annotated preview video",
        )
        parser.add_argument(
            "--save-csv",
            action="store_true",
            help="Also export Annolid tracking CSV files next to --output-dir",
        )
        parser.add_argument(
            "--classes",
            default="",
            help="Comma-separated class names for YOLOE text prompting (e.g. 'person,bus'). Ignored for prompt-free YOLOE.",
        )
        parser.add_argument(
            "--visual-prompts",
            default=None,
            help="JSON file containing visual prompts with keys 'bboxes' and 'cls' (optionally 'names').",
        )
        parser.add_argument(
            "--visual-prompts-labelme",
            default=None,
            help="LabelMe JSON file; uses labeled rectangle shapes as YOLOE visual prompts (labels become class names).",
        )
        parser.add_argument("--start-frame", type=int, default=0)
        parser.add_argument("--end-frame", type=int, default=None)
        parser.add_argument("--step", type=int, default=1)
        parser.add_argument(
            "--no-tracking",
            action="store_true",
            help="Disable tracking (uses predict() instead of track()).",
        )
        parser.add_argument(
            "--tracker",
            default=None,
            help="Optional Ultralytics tracker config (e.g. 'botsort.yaml').",
        )
        parser.add_argument(
            "--save-pose-bbox",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="For pose models, save bounding boxes alongside keypoints (use --no-save-pose-bbox to disable).",
        )
        parser.add_argument(
            "--no-persist-json",
            action="store_true",
            help="Write annotations only to the fast AnnotationStore NDJSON instead of per-frame JSON files.",
        )
        parser.add_argument(
            "--retina-masks",
            action="store_true",
            help="Use high-resolution segmentation masks at original image resolution.",
        )
        parser.add_argument(
            "--agnostic-nms",
            action="store_true",
            help="Enable class-agnostic NMS.",
        )
        parser.add_argument(
            "--kpt-conf",
            type=float,
            default=None,
            help="Minimum keypoint confidence threshold for YOLO pose exports.",
        )

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.segmentation.yolos import InferenceProcessor

        weights = str(args.weights)
        source = str(args.source)
        source_resolved = Path(source).expanduser().resolve()
        if args.output_dir:
            output_dir = Path(args.output_dir).expanduser().resolve()
        else:
            default_out = source_resolved.with_suffix("")
            output_dir = (
                source_resolved.parent / f"{source_resolved.name}_annotations"
                if default_out == source_resolved and source_resolved.is_file()
                else default_out
            )

        visual_prompts = None
        text_classes: List[str] = []
        prompt_class_names: Optional[List[str]] = None
        yoloe_text_prompt = True

        if args.visual_prompts and args.visual_prompts_labelme:
            raise ValueError(
                "Provide only one of --visual-prompts or --visual-prompts-labelme."
            )

        if args.visual_prompts:
            prompts_path = Path(args.visual_prompts).expanduser().resolve()
            visual_prompts, names_from_file = _load_visual_prompts_json(prompts_path)
            if names_from_file:
                prompt_class_names = list(names_from_file)
            yoloe_text_prompt = False

        if args.visual_prompts_labelme:
            labelme_path = Path(args.visual_prompts_labelme).expanduser().resolve()
            visual_prompts, label_names = _load_visual_prompts_from_labelme(
                labelme_path
            )
            prompt_class_names = list(label_names)
            yoloe_text_prompt = False

        text_classes = _split_classes(str(args.classes))

        if _looks_like_prompt_free_yoloe(weights):
            if visual_prompts is not None or text_classes:
                logger.warning(
                    "Prompt-free YOLOE weight %r ignores --classes and visual prompts.",
                    weights,
                )
            visual_prompts = None
            prompt_class_names = None
            text_classes = []
            yoloe_text_prompt = False
        elif visual_prompts is not None and not is_yoloe_model(weights):
            logger.warning(
                "Visual prompts were provided for non-YOLOE weight %r and may be ignored.",
                weights,
            )

        batch_val = max(1, int(getattr(args, "batch", 1) or 1))
        if batch_val > 1 and not bool(args.no_tracking):
            logger.warning(
                "--batch=%d is ignored while tracking is enabled; pass --no-tracking for batched inference.",
                batch_val,
            )

        device_arg = (
            str(args.device).strip()
            if getattr(args, "device", None) is not None and str(args.device).strip()
            else None
        )
        half_arg = True if bool(getattr(args, "half", False)) else None
        save_video_path = (
            Path(args.save_video).expanduser().resolve()
            if getattr(args, "save_video", None)
            else None
        )

        init_kwargs: Dict[str, Any] = {
            "model_name": weights,
            "model_type": "yolo",
            "class_names": text_classes or None,
            "persist_json": not bool(getattr(args, "no_persist_json", False)),
            "yoloe_text_prompt": bool(yoloe_text_prompt),
            "prompt_class_names": prompt_class_names,
            "device": device_arg,
            "conf": getattr(args, "conf", None),
            "iou": getattr(args, "iou", None),
            "imgsz": getattr(args, "imgsz", None),
            "max_det": getattr(args, "max_det", None),
            "half": half_arg,
        }
        if bool(getattr(args, "retina_masks", False)):
            init_kwargs["retina_masks"] = True
        if bool(getattr(args, "agnostic_nms", False)):
            init_kwargs["agnostic_nms"] = True
        if getattr(args, "kpt_conf", None) is not None:
            init_kwargs["kpt_conf"] = float(args.kpt_conf)

        processor = InferenceProcessor(**init_kwargs)

        run_kwargs: Dict[str, Any] = {
            "source": source,
            "visual_prompts": visual_prompts,
            "start_frame": int(args.start_frame),
            "end_frame": (int(args.end_frame) if args.end_frame is not None else None),
            "step": int(args.step),
            "skip_existing": bool(getattr(args, "skip_existing", False)),
            "output_directory": output_dir,
            "enable_tracking": not bool(args.no_tracking),
            "tracker": (str(args.tracker).strip() if args.tracker else None),
            "save_pose_bbox": getattr(args, "save_pose_bbox", None),
            "conf": getattr(args, "conf", None),
            "iou": getattr(args, "iou", None),
            "imgsz": getattr(args, "imgsz", None),
            "max_det": getattr(args, "max_det", None),
            "device": device_arg,
            "half": half_arg,
            "batch_size": max(1, int(getattr(args, "batch", 1) or 1)),
            "save_video_path": save_video_path,
        }
        if bool(getattr(args, "retina_masks", False)):
            run_kwargs["retina_masks"] = True
        if bool(getattr(args, "agnostic_nms", False)):
            run_kwargs["agnostic_nms"] = True
        if getattr(args, "kpt_conf", None) is not None:
            run_kwargs["kpt_conf"] = float(args.kpt_conf)

        message = processor.run_inference(**run_kwargs)
        print(str(message))
        if isinstance(message, str) and message.startswith("Error:"):
            raise RuntimeError(message)

        if bool(getattr(args, "save_csv", False)):
            from annolid.annotation.labelme2csv import convert_json_to_csv

            tracking_csv = output_dir.parent / f"{output_dir.name}_tracking.csv"
            tracked_csv = output_dir.parent / f"{output_dir.name}_tracked.csv"
            convert_json_to_csv(
                str(output_dir),
                csv_file=str(tracking_csv),
                tracked_csv_file=str(tracked_csv),
            )
            print(f"[YOLO] Exported CSV: {tracking_csv} (tracked: {tracked_csv})")
        return 0
