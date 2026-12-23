from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from annolid.engine.registry import ModelPluginBase, register_model

logger = logging.getLogger(__name__)

BACKBONE_CHOICES = ("clip", "resnet18", "dinov3")
DEFAULT_DINOV3_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"


def _resolve_device(requested: str | None):
    import torch

    raw = str(requested or "auto").strip().lower()
    if raw in {"", "auto"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(raw)


@register_model
class BehaviorClassifierPlugin(ModelPluginBase):
    name = "behavior_classifier"
    description = "Video-folder behavior classifier (train/infer)."
    required_capabilities = ("ml",)
    train_required_capabilities = ("training",)
    train_help_sections = (
        (
            "Required inputs",
            (
                "--video-folder",
                "--run-config",
            ),
        ),
        (
            "Outputs and run location",
            (
                "--checkpoint-dir",
                "--tensorboard-log-dir",
            ),
        ),
        (
            "Model and runtime",
            (
                "--feature-backbone",
                "--dinov3-model-name",
                "--transformer-dim",
                "--feature-dim",
                "--device",
            ),
        ),
        (
            "Training controls",
            (
                "--batch-size",
                "--epochs",
                "--learning-rate",
                "--validation-split",
                "--unfreeze-dinov3",
            ),
        ),
    )
    predict_help_sections = (
        (
            "Required inputs",
            (
                "--video-folder",
                "--checkpoint-path",
            ),
        ),
        (
            "Model and runtime",
            (
                "--feature-backbone",
                "--dinov3-model-name",
                "--transformer-dim",
                "--feature-dim",
                "--device",
            ),
        ),
        (
            "Inference controls",
            ("--batch-size",),
        ),
        (
            "Outputs",
            (
                "--output-dir",
                "--output-csv",
            ),
        ),
    )

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--run-config",
            default=None,
            help="Path to run config YAML. CLI flags override YAML values.",
        )
        parser.add_argument(
            "--video-folder",
            default=None,
            help="Folder of labeled videos (or provide video_folder in --run-config).",
        )
        parser.add_argument("--batch-size", type=int, default=None)
        parser.add_argument("--epochs", type=int, default=None)
        parser.add_argument("--learning-rate", type=float, default=None)
        parser.add_argument("--checkpoint-dir", default=None)
        parser.add_argument(
            "--tensorboard-log-dir",
            default=None,
            help="TensorBoard log directory (default: <checkpoint-dir>/tensorboard).",
        )
        parser.add_argument("--validation-split", type=float, default=None)
        parser.add_argument(
            "--feature-backbone", choices=BACKBONE_CHOICES, default=None
        )
        parser.add_argument("--dinov3-model-name", type=str, default=None)
        parser.add_argument("--unfreeze-dinov3", action="store_true", default=None)
        parser.add_argument("--feature-dim", type=int, default=None)
        parser.add_argument("--transformer-dim", type=int, default=None)
        parser.add_argument(
            "--num-workers",
            type=int,
            default=None,
            help="DataLoader worker processes (default: 0 for cross-platform safety).",
        )
        parser.add_argument(
            "--device", default=None, help="auto|cuda|mps|cpu (default: auto)"
        )

    def train(self, args: argparse.Namespace) -> int:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, random_split

        from annolid.behavior.data_loading.datasets import BehaviorDataset
        from annolid.behavior.pipeline import build_classifier, build_transform
        from annolid.behavior.training.train import train_model
        from annolid.engine.run_config import get_cfg_value, load_run_config
        from annolid.utils.atomic_io import atomic_write_json

        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
        )

        payload = {}
        cfg_base = Path.cwd()
        if getattr(args, "run_config", None):
            cfg_path = Path(str(args.run_config)).expanduser().resolve()
            payload = load_run_config(str(cfg_path))
            cfg_base = cfg_path.parent

        def _pick(cli_val, *cfg_keys, default):
            if cli_val is not None:
                return cli_val
            val = get_cfg_value(payload, *cfg_keys)
            return default if val is None else val

        video_folder = args.video_folder or get_cfg_value(
            payload, "video_folder", "dataset.path", "data.video_folder"
        )
        if not video_folder:
            raise ValueError(
                "video_folder is required. Provide --video-folder or set video_folder in --run-config."
            )
        vf_path = Path(str(video_folder)).expanduser()
        if not vf_path.is_absolute():
            cand = (cfg_base / vf_path).resolve()
            vf_path = cand if cand.exists() else vf_path.resolve()
        else:
            vf_path = vf_path.resolve()

        feature_backbone = str(
            _pick(
                args.feature_backbone,
                "feature_backbone",
                "model.feature_backbone",
                "model.backbone",
                default="dinov3",
            )
        ).strip()
        if feature_backbone not in BACKBONE_CHOICES:
            raise ValueError(
                f"Unsupported feature_backbone '{feature_backbone}'. Valid: {BACKBONE_CHOICES}"
            )
        dinov3_model_name = str(
            _pick(
                args.dinov3_model_name,
                "dinov3_model_name",
                "model.dinov3_model_name",
                default=DEFAULT_DINOV3_MODEL,
            )
        )
        unfreeze_dinov3 = bool(
            _pick(
                args.unfreeze_dinov3,
                "unfreeze_dinov3",
                "model.unfreeze_dinov3",
                default=False,
            )
        )
        feature_dim_raw = _pick(
            args.feature_dim, "feature_dim", "model.feature_dim", default=None
        )
        feature_dim = int(feature_dim_raw) if feature_dim_raw is not None else None
        transformer_dim = int(
            _pick(
                args.transformer_dim,
                "transformer_dim",
                "model.transformer_dim",
                default=768,
            )
        )
        batch_size = max(
            1, int(_pick(args.batch_size, "batch_size", "train.batch_size", default=1))
        )
        epochs = max(1, int(_pick(args.epochs, "epochs", "train.epochs", default=10)))
        learning_rate = float(
            _pick(
                args.learning_rate,
                "learning_rate",
                "train.learning_rate",
                "lr",
                default=1e-3,
            )
        )
        validation_split = float(
            _pick(
                args.validation_split,
                "validation_split",
                "train.validation_split",
                default=0.2,
            )
        )
        num_workers = max(
            0,
            int(
                _pick(
                    getattr(args, "num_workers", None),
                    "num_workers",
                    "train.num_workers",
                    default=0,
                )
            ),
        )
        device = _resolve_device(
            args.device or get_cfg_value(payload, "device", "train.device")
        )
        ckpt_dir_raw = _pick(
            args.checkpoint_dir,
            "checkpoint_dir",
            "output_dir",
            "output.dir",
            default="checkpoints",
        )
        ckpt_path = Path(str(ckpt_dir_raw)).expanduser()
        if not ckpt_path.is_absolute() and getattr(args, "run_config", None):
            ckpt_path = (cfg_base / ckpt_path).resolve()
        else:
            ckpt_path = ckpt_path.resolve()
        checkpoint_dir = str(ckpt_path)

        transform = build_transform(feature_backbone)
        dataset = BehaviorDataset(
            str(vf_path), transform=transform, split="all", val_ratio=0.0
        )
        num_classes = int(dataset.get_num_classes())

        total_len = len(dataset)
        if total_len < 1:
            raise ValueError(f"No labeled videos found in {vf_path}")
        if total_len >= 2 and validation_split > 0:
            val_size = max(1, min(total_len - 1, int(validation_split * total_len)))
        else:
            val_size = 0
        train_size = total_len - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        model = build_classifier(
            num_classes=num_classes,
            backbone=feature_backbone,
            device=device,
            dinov3_model=dinov3_model_name,
            feature_dim=feature_dim,
            transformer_dim=transformer_dim,
            unfreeze_dinov3=unfreeze_dinov3,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()

        os.makedirs(checkpoint_dir, exist_ok=True)
        atomic_write_json(
            Path(checkpoint_dir) / "train_config.json",
            {
                "task": "behavior_classifier",
                "model": f"behavior_{feature_backbone}",
                "feature_backbone": feature_backbone,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "validation_split": validation_split,
                "num_classes": num_classes,
                "device": str(device),
            },
            indent=2,
        )
        tb_dir_raw = str(
            _pick(
                getattr(args, "tensorboard_log_dir", None),
                "tensorboard_log_dir",
                "output.tensorboard_log_dir",
                default="",
            )
            or ""
        ).strip()
        if tb_dir_raw:
            tb_dir = Path(tb_dir_raw).expanduser().resolve()
        else:
            tb_dir = Path(checkpoint_dir) / "tensorboard"

        writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(str(tb_dir))
        except ImportError:
            logger.warning(
                "TensorBoard is not installed; logging behavior_classifier metrics to training_log.csv only."
            )
        try:
            train_model(
                model,
                train_loader,
                val_loader,
                epochs,
                device,
                optimizer,
                criterion,
                checkpoint_dir,
                writer,
            )
        finally:
            if writer is not None:
                writer.flush()
                writer.close()

        print(str(Path(checkpoint_dir) / "best_model.pth"))
        return 0

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--video-folder", required=True, help="Folder of videos for inference"
        )
        parser.add_argument(
            "--checkpoint-path", required=True, help="Path to trained weights (.pth)"
        )
        parser.add_argument("--batch-size", type=int, default=1)
        parser.add_argument(
            "--feature-backbone", choices=BACKBONE_CHOICES, default="clip"
        )
        parser.add_argument(
            "--dinov3-model-name", type=str, default=DEFAULT_DINOV3_MODEL
        )
        parser.add_argument("--feature-dim", type=int, default=None)
        parser.add_argument("--transformer-dim", type=int, default=768)
        parser.add_argument(
            "--device", default=None, help="cuda|mps|cpu (default: auto)"
        )
        parser.add_argument(
            "--output-dir",
            default=None,
            help="Optional directory to write prediction CSV and JSON artifacts.",
        )
        parser.add_argument(
            "--output-csv",
            default=None,
            help="Optional path to write predictions CSV.",
        )

    def predict(self, args: argparse.Namespace) -> int:
        import csv
        import io
        from torch.utils.data import DataLoader

        from annolid.behavior.data_loading.datasets import BehaviorDataset
        from annolid.behavior.inference import predict as run_predict
        from annolid.behavior.pipeline import build_transform, load_classifier
        from annolid.utils.atomic_io import atomic_write_json, atomic_write_text

        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
        )

        device = _resolve_device(args.device)

        transform = build_transform(args.feature_backbone)
        dataset = BehaviorDataset(
            str(args.video_folder), transform=transform, split="all", val_ratio=0.0
        )
        num_classes = int(dataset.get_num_classes())
        loader = DataLoader(
            dataset, batch_size=int(args.batch_size), shuffle=False, num_workers=0
        )

        model = load_classifier(
            checkpoint_path=str(Path(args.checkpoint_path).expanduser().resolve()),
            num_classes=num_classes,
            backbone=str(args.feature_backbone),
            device=device,
            dinov3_model=str(args.dinov3_model_name),
            feature_dim=args.feature_dim,
            transformer_dim=int(args.transformer_dim),
        )
        preds = run_predict(model, loader, device)
        idx_to_label: dict[int, str] = {}
        raw_mapping = getattr(dataset, "label_mapping", None)
        if isinstance(raw_mapping, dict):
            for label_name, label_idx in raw_mapping.items():
                try:
                    idx_to_label[int(label_idx)] = str(label_name)
                except (TypeError, ValueError):
                    continue

        rows: list[dict[str, object]] = []
        for video_name, pred in preds:
            pred_int = int(pred)
            print(f"{video_name}\t{pred_int}")
            rows.append(
                {
                    "video_name": str(video_name),
                    "predicted_class": pred_int,
                    "predicted_label": idx_to_label.get(pred_int, ""),
                }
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
                out_dir / "behavior_classifier_predictions.csv"
                if out_dir is not None
                else None
            )
        )
        if csv_path is not None:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            buf = io.StringIO()
            writer = csv.DictWriter(
                buf,
                fieldnames=["video_name", "predicted_class", "predicted_label"],
            )
            writer.writeheader()
            writer.writerows(rows)
            atomic_write_text(csv_path, buf.getvalue())
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                out_dir / "behavior_classifier_predictions.json",
                {
                    "video_folder": str(Path(args.video_folder).expanduser().resolve()),
                    "checkpoint_path": str(
                        Path(args.checkpoint_path).expanduser().resolve()
                    ),
                    "num_predictions": len(rows),
                    "predictions": rows,
                },
                indent=2,
            )
        return 0
