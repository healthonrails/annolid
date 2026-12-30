from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from annolid.engine.registry import ModelPluginBase, register_model
from annolid.engine.run_config import get_cfg_value, load_run_config


# Available torchvision backbone choices
_ARCH_CHOICES = ["resnet50_fpn_v2", "resnet50_fpn"]


@dataclass(frozen=True)
class Detectron2TrainSettings:
    dataset_dir: str
    output_dir: Optional[str]
    max_iterations: int
    batch_size: int
    weights: Optional[str]
    model_config: str
    score_threshold: float
    overlap_threshold: float
    base_lr: float
    num_workers: int
    checkpoint_period: int
    roi_batch_size_per_image: int
    sampler_train: str
    repeat_threshold: float
    model_arch: str = "resnet50_fpn_v2"
    export_torchscript: bool = False


def _resolve_train_settings(args: argparse.Namespace) -> Detectron2TrainSettings:
    payload: Dict[str, Any] = {}
    if getattr(args, "run_config", None):
        payload = load_run_config(str(args.run_config))

    defaults = {
        "model_config": None,  # no longer used; torchvision handles model selection
        "max_iterations": 3000,
        "batch_size": 8,
        "score_threshold": 0.15,
        "overlap_threshold": 0.7,
        "base_lr": 0.0025,
        "num_workers": 2,
        "checkpoint_period": 1000,
        "roi_batch_size_per_image": 128,
        "sampler_train": "RepeatFactorTrainingSampler",
        "repeat_threshold": 0.3,
    }

    dataset_dir_cfg = get_cfg_value(
        payload, "dataset_dir", "train.dataset_dir", "dataset.path"
    )
    output_dir_cfg = get_cfg_value(
        payload, "output_dir", "train.output_dir", "output.path"
    )
    weights_cfg = get_cfg_value(payload, "weights", "train.weights", "model.weights")

    dataset_dir = args.dataset_dir if args.dataset_dir is not None else dataset_dir_cfg
    if not dataset_dir:
        raise ValueError(
            "dataset_dir is required. Provide --dataset-dir or set it in run config."
        )

    def pick(name: str, *cfg_keys: str) -> Any:
        arg_value = getattr(args, name, None)
        if arg_value is not None:
            return arg_value
        cfg_value = get_cfg_value(payload, *cfg_keys)
        if cfg_value is not None:
            return cfg_value
        return defaults[name]

    output_dir = args.output_dir if args.output_dir is not None else output_dir_cfg

    # Resolve model_arch (torchvision backbone name)
    model_arch = str(
        getattr(args, "model_arch", None)
        or get_cfg_value(payload, "model_arch", "train.model_arch", "model.arch")
        or "resnet50_fpn_v2"
    )
    # model_config is kept for backward compat but no longer drives model selection
    model_config = getattr(args, "model_config", None) or get_cfg_value(
        payload, "model_config", "train.model_config", "model.config"
    )

    settings = Detectron2TrainSettings(
        dataset_dir=str(Path(dataset_dir).expanduser().resolve()),
        output_dir=(
            str(Path(output_dir).expanduser().resolve()) if output_dir else None
        ),
        max_iterations=int(
            pick(
                "max_iterations",
                "max_iterations",
                "train.max_iterations",
                "solver.max_iterations",
            )
        ),
        batch_size=int(
            pick("batch_size", "batch_size", "train.batch_size", "solver.batch_size")
        ),
        weights=(
            str(Path(args.weights).expanduser().resolve())
            if args.weights
            else (
                str(Path(weights_cfg).expanduser().resolve()) if weights_cfg else None
            )
        ),
        model_config=model_config,
        score_threshold=float(
            pick(
                "score_threshold",
                "score_threshold",
                "train.score_threshold",
                "detectron2.score_threshold",
            )
        ),
        overlap_threshold=float(
            pick(
                "overlap_threshold",
                "overlap_threshold",
                "train.overlap_threshold",
                "detectron2.overlap_threshold",
            )
        ),
        base_lr=float(pick("base_lr", "base_lr", "solver.base_lr")),
        num_workers=int(pick("num_workers", "num_workers", "dataloader.num_workers")),
        checkpoint_period=int(
            pick("checkpoint_period", "checkpoint_period", "solver.checkpoint_period")
        ),
        roi_batch_size_per_image=int(
            pick(
                "roi_batch_size_per_image",
                "roi_batch_size_per_image",
                "model.roi_batch_size_per_image",
                "detectron2.roi_batch_size_per_image",
            )
        ),
        sampler_train=str(
            pick("sampler_train", "sampler_train", "dataloader.sampler_train")
        ),
        repeat_threshold=float(
            pick("repeat_threshold", "repeat_threshold", "dataloader.repeat_threshold")
        ),
        model_arch=model_arch,
        export_torchscript=False,  # only relevant at predict time
    )
    return settings


@register_model
class MaskRCNNDetectron2Plugin(ModelPluginBase):
    name = "maskrcnn_detectron2"
    description = "Detectron2 Mask R-CNN train/predict wrapper."
    required_capabilities = ("ml",)
    train_help_sections = (
        (
            "Required inputs",
            (
                "--dataset-dir",
                "--run-config",
            ),
        ),
        (
            "Outputs and run location",
            (
                "--output-dir",
                "--weights",
            ),
        ),
        (
            "Model and runtime",
            (
                "--model-arch",
                "--model-config",
            ),
        ),
        (
            "Training controls",
            (
                "--max-iterations",
                "--batch-size",
                "--base-lr",
                "--checkpoint-period",
                "--num-workers",
                "--score-threshold",
                "--overlap-threshold",
                "--roi-batch-size-per-image",
                "--sampler-train",
                "--repeat-threshold",
            ),
        ),
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--dataset-dir",
                "--weights",
                "--image",
            ),
        ),
        (
            "Model and runtime",
            (
                "--model-arch",
                "--model-config",
            ),
        ),
        (
            "Inference controls",
            (
                "--score-threshold",
                "--overlap-threshold",
            ),
        ),
        (
            "Outputs and display",
            (
                "--output-dir",
                "--output-csv",
                "--no-display",
                "--export-torchscript",
            ),
        ),
    )

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--dataset-dir",
            default=None,
            help="Dataset directory containing train/valid COCO folders",
        )
        parser.add_argument(
            "--output-dir", default=None, help="Training outputs directory"
        )
        parser.add_argument(
            "--run-config",
            default=None,
            help="Path to run config YAML. CLI flags override YAML values.",
        )
        parser.add_argument("--max-iterations", type=int, default=None)
        parser.add_argument("--batch-size", type=int, default=None)
        parser.add_argument(
            "--weights", default=None, help="Optional initial weights checkpoint path"
        )
        parser.add_argument(
            "--model-config",
            default=None,
            help="Legacy model config (ignored; torchvision is used)",
        )
        parser.add_argument("--score-threshold", type=float, default=None)
        parser.add_argument("--overlap-threshold", type=float, default=None)
        parser.add_argument("--base-lr", type=float, default=None)
        parser.add_argument("--num-workers", type=int, default=None)
        parser.add_argument("--checkpoint-period", type=int, default=None)
        parser.add_argument("--roi-batch-size-per-image", type=int, default=None)
        parser.add_argument("--sampler-train", default=None)
        parser.add_argument("--repeat-threshold", type=float, default=None)
        parser.add_argument(
            "--model-arch",
            default=None,
            choices=_ARCH_CHOICES,
            help="Torchvision backbone architecture.",
        )

    def train(self, args: argparse.Namespace) -> int:
        from annolid.segmentation.maskrcnn.detectron2_train import Segmentor

        settings = _resolve_train_settings(args)
        seg = Segmentor(
            dataset_dir=settings.dataset_dir,
            out_put_dir=settings.output_dir,
            score_threshold=settings.score_threshold,
            overlap_threshold=settings.overlap_threshold,
            max_iterations=settings.max_iterations,
            batch_size=settings.batch_size,
            model_pth_path=settings.weights,
            model_config=settings.model_config,
            base_lr=settings.base_lr,
            num_workers=settings.num_workers,
            checkpoint_period=settings.checkpoint_period,
            roi_batch_size_per_image=settings.roi_batch_size_per_image,
            sampler_train=settings.sampler_train,
            repeat_threshold=settings.repeat_threshold,
            model_arch=settings.model_arch,
        )
        seg.train()
        print(str(seg.out_put_dir))
        return 0

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--dataset-dir",
            required=True,
            help="Dataset directory containing train/valid COCO folders",
        )
        parser.add_argument(
            "--weights", required=True, help="Trained model weights (.pth)"
        )
        parser.add_argument("--image", required=True, help="Image path")
        parser.add_argument("--score-threshold", type=float, default=0.15)
        parser.add_argument("--overlap-threshold", type=float, default=0.95)
        parser.add_argument(
            "--model-config", default=None, help="Legacy config (ignored)"
        )
        parser.add_argument(
            "--model-arch",
            default=None,
            choices=_ARCH_CHOICES,
            help="Torchvision backbone architecture.",
        )
        parser.add_argument(
            "--output-dir",
            default=None,
            help="Optional directory to save LabelMe JSON, summary CSV/JSON, and exported artifacts.",
        )
        parser.add_argument(
            "--output-csv",
            default=None,
            help="Optional path to write prediction summary CSV.",
        )
        parser.add_argument(
            "--no-display", action="store_true", help="Do not open an OpenCV window"
        )
        parser.add_argument(
            "--export-torchscript",
            action="store_true",
            help="Export the model to TorchScript format after inference.",
        )

    def predict(self, args: argparse.Namespace) -> int:
        import csv
        import io
        import json
        import shutil

        from annolid.inference.predict import Segmentor
        from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

        image_path = Path(args.image).expanduser().resolve()
        seg = Segmentor(
            dataset_dir=str(Path(args.dataset_dir).expanduser().resolve()),
            model_pth_path=str(Path(args.weights).expanduser().resolve()),
            score_threshold=float(args.score_threshold),
            overlap_threshold=float(args.overlap_threshold),
            model_arch=getattr(args, "model_arch", None),
        )
        seg.on_image(
            str(image_path),
            display=not bool(args.no_display),
        )

        raw_output_dir = getattr(args, "output_dir", None)
        raw_output_csv = getattr(args, "output_csv", None)
        out_dir = (
            Path(str(raw_output_dir)).expanduser().resolve() if raw_output_dir else None
        )
        csv_path = (
            Path(str(raw_output_csv)).expanduser().resolve()
            if raw_output_csv
            else (
                out_dir / f"{image_path.stem}_predictions.csv"
                if out_dir is not None
                else None
            )
        )

        if out_dir is not None or csv_path is not None:
            sibling_json = image_path.with_suffix(".json")
            shapes: list[dict[str, Any]] = []
            if sibling_json.is_file():
                try:
                    raw_payload = json.loads(sibling_json.read_text(encoding="utf-8"))
                    if isinstance(raw_payload, dict) and isinstance(
                        raw_payload.get("shapes"), list
                    ):
                        shapes = [
                            item
                            for item in raw_payload["shapes"]
                            if isinstance(item, dict)
                        ]
                except (OSError, json.JSONDecodeError):
                    shapes = []

            copied_labelme: str = ""
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                if sibling_json.is_file():
                    dst_json = (out_dir / sibling_json.name).resolve()
                    if dst_json != sibling_json.resolve():
                        shutil.copy2(sibling_json, dst_json)
                    copied_labelme = str(dst_json)
                atomic_write_json(
                    out_dir / f"{image_path.stem}_predictions.json",
                    {
                        "image": str(image_path),
                        "labelme_json": copied_labelme,
                        "num_shapes": len(shapes),
                        "shapes": shapes,
                    },
                    indent=2,
                )

            if csv_path is not None:
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                buf = io.StringIO()
                writer = csv.DictWriter(
                    buf,
                    fieldnames=[
                        "image",
                        "label",
                        "shape_type",
                        "group_id",
                        "score",
                        "num_points",
                    ],
                )
                writer.writeheader()
                for shape in shapes:
                    pts = shape.get("points")
                    writer.writerow(
                        {
                            "image": image_path.name,
                            "label": str(shape.get("label") or ""),
                            "shape_type": str(shape.get("shape_type") or ""),
                            "group_id": (
                                ""
                                if shape.get("group_id") is None
                                else str(shape.get("group_id"))
                            ),
                            "score": (
                                ""
                                if shape.get("score") is None
                                else str(shape.get("score"))
                            ),
                            "num_points": len(pts) if isinstance(pts, list) else 0,
                        }
                    )
                atomic_write_text(csv_path, buf.getvalue())

        if getattr(args, "export_torchscript", False):
            try:
                import torch
                import cv2

                seg.model.eval()
                try:
                    script_model = torch.jit.script(seg.model)
                except Exception:
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise FileNotFoundError(
                            f"Could not read image: {image_path}"
                        ) from None
                    img_tensor = torch.as_tensor(
                        image[:, :, ::-1].copy().astype("float32").transpose(2, 0, 1)
                        / 255.0
                    ).to(seg.device)
                    with torch.inference_mode():
                        script_model = torch.jit.trace(seg.model, ([img_tensor],))
                if out_dir is not None:
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = str(
                        out_dir / Path(args.weights).with_suffix(".torchscript.pt").name
                    )
                else:
                    out_path = str(Path(args.weights).with_suffix(".torchscript.pt"))
                script_model.save(out_path)
                print(f"TorchScript model saved to {out_path}")
            except Exception as exc:
                print(f"Warning: TorchScript export failed: {exc}")

        return 0
