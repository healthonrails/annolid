from __future__ import annotations

import argparse

from annolid.engine.registry import ModelPluginBase, register_model


@register_model
class PolygonClassifierPlugin(ModelPluginBase):
    name = "polygon_classifier"
    description = (
        "Polygon behavior classifier from Annolid tracking annotations "
        "(TCN or ConvNet)."
    )
    required_capabilities = ("ml",)
    train_help_sections = (
        (
            "Required inputs",
            (
                "--train-video",
                "--test-video",
                "--train-csv",
                "--test-csv",
                "--run-config",
            ),
        ),
        (
            "Outputs and run location",
            (
                "--csv-output-dir",
                "--output-dir",
                "--run-name",
            ),
        ),
        (
            "Model and runtime",
            (
                "--model-type",
                "--device",
                "--num-points",
            ),
        ),
        (
            "Training controls",
            (
                "--num-epochs",
                "--batch-size",
                "--learning-rate",
                "--window-size",
                "--hidden-dim",
                "--num-residual-blocks",
                "--kernel-size",
                "--dropout",
            ),
        ),
    )
    train_examples = (
        "annolid-run train polygon_classifier --help-model",
        "annolid-run train polygon_classifier --model-type tcn --train-csv train_polygon_points.csv --test-csv test_polygon_points.csv",
        "annolid-run train polygon_classifier --train-video /path/to/train_video /path/to/train_labels.csv --test-video /path/to/test_video /path/to/test_labels.csv",
    )
    predict_help_sections = (
        ("Required inputs", ("--input", "--checkpoint-path")),
        ("Outputs", ("--output-csv",)),
        ("Runtime", ("--device", "--smoothing-window")),
    )
    predict_examples = (
        "annolid-run predict polygon_classifier --input ./features.csv --checkpoint-path ./polygon_tcn_classifier_best.pt --output-csv ./predictions.csv",
    )

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        from annolid.behavior.polygon_classifier_cli import add_train_args

        parser.add_argument(
            "--run-config",
            default=None,
            help="Path to run config YAML. CLI flags override YAML values.",
        )
        add_train_args(parser)

    def train(self, args: argparse.Namespace) -> int:
        from annolid.behavior.polygon_classifier_cli import run_train_command

        return int(run_train_command(args))

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--input",
            "--feature-csv",
            dest="feature_csv",
            required=True,
            help="Polygon feature CSV to score.",
        )
        parser.add_argument(
            "--checkpoint-path",
            "--weights",
            dest="checkpoint_path",
            required=True,
            help="Path to trained polygon classifier checkpoint (.pt).",
        )
        parser.add_argument(
            "--output-csv",
            default="polygon_classifier_predictions.csv",
            help="Destination CSV path for per-frame behavior predictions.",
        )
        parser.add_argument(
            "--device",
            default=None,
            help="Torch device (cpu, cuda, mps, or auto).",
        )
        parser.add_argument(
            "--smoothing-window",
            type=int,
            default=1,
            help="Temporal majority smoothing window in frames (default: 1 = off).",
        )

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.behavior.polygon_classifier_workflow import (
            predict_polygon_classifier_csv,
        )

        outcome = predict_polygon_classifier_csv(
            feature_csv=args.feature_csv,
            checkpoint_path=args.checkpoint_path,
            output_csv=args.output_csv,
            device=args.device,
            smoothing_window=max(1, int(getattr(args, "smoothing_window", 1) or 1)),
        )
        print(str(outcome.output_csv))
        return 0
