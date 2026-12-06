"""CLI helpers for polygon behavior classifier training."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from annolid.utils.runs import shared_runs_root

try:
    from annolid.behavior.polygon_classifier_workflow import (
        generate_polygon_train_test_csvs,
        train_polygon_classifier,
    )
except ImportError:
    generate_polygon_train_test_csvs = None  # type: ignore[assignment]
    train_polygon_classifier = None  # type: ignore[assignment]


_TCN_DEFAULTS = {
    "num_epochs": 500,
    "learning_rate": 1e-4,
    "batch_size": 8,
    "window_size": 1000,
    "hidden_dim": 32,
    "num_residual_blocks": 2,
    "kernel_size": 9,
    "dropout": 0.1,
}
_CONVNET_DEFAULTS = {
    "num_epochs": 30,
    "learning_rate": 4e-3,
    "batch_size": 64,
    "window_size": 11,
    "hidden_dim": 128,
    "num_residual_blocks": 6,
    "kernel_size": 9,
    "dropout": 0.3,
}


def _add_optional_default(
    parser: argparse.ArgumentParser,
    *flags: str,
    option_type: type,
    help_text: str,
) -> None:
    parser.add_argument(
        *flags,
        dest=flags[-1].lstrip("-").replace("-", "_"),
        type=option_type,
        default=None,
        help=help_text,
    )


def add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--train-video",
        metavar=("ANNOTATION_DIR", "LABEL_CSV"),
        nargs=2,
        action="append",
        default=[],
        help="Training video annotation folder and manual behavior label CSV.",
    )
    parser.add_argument(
        "--test-video",
        metavar=("ANNOTATION_DIR", "LABEL_CSV"),
        nargs=2,
        action="append",
        default=[],
        help="Test video annotation folder and manual behavior label CSV.",
    )
    parser.add_argument(
        "--train-csv", default=None, help="Existing training feature CSV."
    )
    parser.add_argument("--test-csv", default=None, help="Existing test feature CSV.")
    parser.add_argument(
        "--csv-output-dir",
        default=None,
        help="Where generated train/test polygon point CSVs are written.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(shared_runs_root() / "polygon_classifier" / "train"),
        help="Directory where training run folders are written.",
    )
    parser.add_argument(
        "--model-type",
        choices=("tcn", "convnet"),
        default=None,
        help="Classifier architecture. Defaults to TCN (or run-config value).",
    )
    parser.add_argument(
        "--run-name", default=None, help="Run directory prefix (default: exp)."
    )
    parser.add_argument(
        "--no-run-subdir",
        action="store_true",
        default=False,
        help="Write run artifacts directly into --output-dir without creating a nested timestamped folder.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=None,
        help="Number of resampled points per polygon when generating CSVs (default: 50).",
    )
    parser.add_argument(
        "--include-unlabeled",
        action="store_true",
        default=None,
        help="Include polygon frames without manual labels when generating CSVs.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device, for example cpu, cuda, or mps. Defaults to auto.",
    )
    _add_optional_default(
        parser,
        "--num-epochs",
        option_type=int,
        help_text="Training epochs. Defaults depend on --model-type.",
    )
    _add_optional_default(
        parser,
        "--batch-size",
        option_type=int,
        help_text="Batch size. Defaults depend on --model-type.",
    )
    _add_optional_default(
        parser,
        "--learning-rate",
        option_type=float,
        help_text="Learning rate. Defaults depend on --model-type.",
    )
    _add_optional_default(
        parser,
        "--window-size",
        option_type=int,
        help_text="Temporal sequence length for TCN, or sliding window size for ConvNet. Defaults depend on --model-type.",
    )
    _add_optional_default(
        parser,
        "--hidden-dim",
        option_type=int,
        help_text="Hidden feature dimension. Defaults depend on --model-type.",
    )
    _add_optional_default(
        parser,
        "--num-residual-blocks",
        option_type=int,
        help_text="Number of residual blocks. Defaults depend on --model-type.",
    )
    _add_optional_default(
        parser,
        "--kernel-size",
        option_type=int,
        help_text="TCN convolution kernel size. Defaults to DAART n_lags=4, kernel size 9.",
    )
    _add_optional_default(
        parser,
        "--dropout",
        option_type=float,
        help_text="Dropout rate. Defaults depend on --model-type.",
    )


def _model_defaults(model_type: str) -> dict[str, int | float]:
    return dict(_TCN_DEFAULTS if model_type == "tcn" else _CONVNET_DEFAULTS)


def _resolve_training_csvs(args: argparse.Namespace) -> tuple[str, str, dict[str, Any]]:
    has_csvs = bool(args.train_csv) or bool(args.test_csv)
    has_videos = bool(args.train_video) or bool(args.test_video)
    if has_csvs and has_videos:
        raise ValueError(
            "Use either --train-csv/--test-csv or --train-video/--test-video, not both."
        )
    if has_csvs:
        if not args.train_csv or not args.test_csv:
            raise ValueError("--train-csv and --test-csv must be provided together.")
        return (
            str(Path(args.train_csv).expanduser()),
            str(Path(args.test_csv).expanduser()),
            {},
        )
    if not args.train_video or not args.test_video:
        raise ValueError(
            "Provide training data with either --train-csv/--test-csv or repeated "
            "--train-video and --test-video pairs."
        )

    csv_output_dir = args.csv_output_dir
    if not csv_output_dir:
        csv_output_dir = Path(args.output_dir).expanduser() / "generated_csvs"
    csv_generator = generate_polygon_train_test_csvs
    if csv_generator is None:
        from annolid.behavior.polygon_classifier_workflow import (
            generate_polygon_train_test_csvs as csv_generator,
        )
    dataset = csv_generator(
        train_assignments=args.train_video,
        test_assignments=args.test_video,
        output_dir=csv_output_dir,
        num_points=int(args.num_points),
        include_unlabeled=bool(args.include_unlabeled),
    )
    return dataset.train.csv, dataset.test.csv, {"dataset": asdict(dataset)}


def _resolve_yaml_path(raw: Any, base_dir: Path) -> str:
    p = Path(str(raw).strip()).expanduser()
    if p.is_absolute():
        return str(p)
    cand = (base_dir / p).resolve()
    if cand.exists():
        return str(cand)
    if p.exists():
        return str(p.resolve())
    return str(cand)


def _parse_video_pair(entry: Any, base_dir: Path) -> list[str] | None:
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        return [
            _resolve_yaml_path(entry[0], base_dir),
            _resolve_yaml_path(entry[1], base_dir),
        ]
    if isinstance(entry, dict):
        ann = entry.get("annotation_dir") or entry.get("video_dir") or entry.get("dir")
        lbl = entry.get("label_csv") or entry.get("labels") or entry.get("csv")
        if ann and lbl:
            return [
                _resolve_yaml_path(ann, base_dir),
                _resolve_yaml_path(lbl, base_dir),
            ]
    return None


def _apply_run_config(args: argparse.Namespace) -> argparse.Namespace:
    """Merge optional ``--run-config`` YAML values into ``args`` (CLI flags take precedence)."""
    run_cfg_raw = getattr(args, "run_config", None)
    if not run_cfg_raw:
        return args
    from annolid.engine.run_config import get_cfg_value, load_run_config

    cfg_path = Path(str(run_cfg_raw)).expanduser().resolve()
    payload = load_run_config(str(cfg_path))
    base_dir = cfg_path.parent

    if not getattr(args, "train_csv", None):
        val = get_cfg_value(payload, "train_csv", "data.train_csv")
        if val:
            args.train_csv = _resolve_yaml_path(val, base_dir)
    if not getattr(args, "test_csv", None):
        val = get_cfg_value(payload, "test_csv", "data.test_csv")
        if val:
            args.test_csv = _resolve_yaml_path(val, base_dir)

    if not getattr(args, "train_video", None):
        raw_tv = get_cfg_value(
            payload, "train_video", "train_videos", "data.train_videos"
        )
        if isinstance(raw_tv, list):
            parsed = [
                pair
                for item in raw_tv
                if (pair := _parse_video_pair(item, base_dir)) is not None
            ]
            if parsed:
                args.train_video = parsed
    if not getattr(args, "test_video", None):
        raw_ev = get_cfg_value(payload, "test_video", "test_videos", "data.test_videos")
        if isinstance(raw_ev, list):
            parsed = [
                pair
                for item in raw_ev
                if (pair := _parse_video_pair(item, base_dir)) is not None
            ]
            if parsed:
                args.test_video = parsed

    if not getattr(args, "csv_output_dir", None):
        val = get_cfg_value(payload, "csv_output_dir", "output.csv_output_dir")
        if val:
            args.csv_output_dir = _resolve_yaml_path(val, base_dir)
    if getattr(args, "model_type", None) is None:
        val = get_cfg_value(payload, "model_type", "model.type")
        if val:
            args.model_type = str(val).strip().lower()
    if getattr(args, "run_name", None) is None:
        val = get_cfg_value(payload, "run_name", "output.run_name")
        if val:
            args.run_name = str(val).strip()
    if getattr(args, "num_points", None) is None:
        val = get_cfg_value(payload, "num_points", "data.num_points")
        if val is not None:
            args.num_points = int(val)
    if getattr(args, "include_unlabeled", None) is None:
        val = get_cfg_value(payload, "include_unlabeled", "data.include_unlabeled")
        if val is not None:
            args.include_unlabeled = bool(val)
    if getattr(args, "device", None) is None:
        val = get_cfg_value(payload, "device", "train.device")
        if val:
            args.device = str(val).strip()

    for key in (
        "num_epochs",
        "batch_size",
        "learning_rate",
        "window_size",
        "hidden_dim",
        "num_residual_blocks",
        "kernel_size",
        "dropout",
    ):
        if getattr(args, key, None) is None:
            val = get_cfg_value(payload, key, f"train.{key}", f"model.{key}")
            if val is not None:
                setattr(args, key, val)
    return args


def run_train_command(args: argparse.Namespace) -> int:
    args = _apply_run_config(args)
    if not getattr(args, "model_type", None):
        args.model_type = "tcn"
    if not getattr(args, "run_name", None):
        args.run_name = "exp"
    if getattr(args, "num_points", None) is None:
        args.num_points = 50
    if getattr(args, "include_unlabeled", None) is None:
        args.include_unlabeled = False
    defaults = _model_defaults(args.model_type)
    params = {
        name: getattr(args, name) if getattr(args, name) is not None else value
        for name, value in defaults.items()
    }
    train_csv, test_csv, payload = _resolve_training_csvs(args)
    trainer = train_polygon_classifier
    if trainer is None:
        from annolid.behavior.polygon_classifier_workflow import (
            train_polygon_classifier as trainer,
        )
    trainer_kwargs: dict[str, Any] = {
        "train_csv": train_csv,
        "test_csv": test_csv,
        "output_dir": args.output_dir,
        "model_type": args.model_type,
        "run_name": args.run_name,
        "num_epochs": int(params["num_epochs"]),
        "batch_size": int(params["batch_size"]),
        "learning_rate": float(params["learning_rate"]),
        "window_size": int(params["window_size"]),
        "hidden_dim": int(params["hidden_dim"]),
        "num_residual_blocks": int(params["num_residual_blocks"]),
        "kernel_size": int(params["kernel_size"]),
        "dropout": float(params["dropout"]),
        "device": args.device,
    }
    if bool(getattr(args, "no_run_subdir", False)):
        trainer_kwargs["use_output_dir_directly"] = True
    outcome = trainer(**trainer_kwargs)
    payload.update(
        {
            "training": asdict(outcome),
            "parameters": {
                "model_type": args.model_type,
                **params,
                "device": args.device or "auto",
            },
        }
    )
    print(json.dumps(payload, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m annolid.behavior.polygon_classifier_cli",
        description=(
            "Train a polygon classifier. Prefer "
            "`annolid-run train polygon_classifier` for installed environments."
        ),
    )
    add_train_args(parser)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return int(run_train_command(args))
    except Exception as exc:
        parser.exit(2, f"polygon classifier: error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
