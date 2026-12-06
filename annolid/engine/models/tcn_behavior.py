from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from annolid.engine.registry import ModelPluginBase, register_model


def _read_config(path: str | Path):
    import yaml

    from annolid.behavior.tcn import TCNRunConfig, TCNSession

    cfg_path = Path(path).expanduser().resolve()
    with cfg_path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    config = TCNRunConfig.from_mapping(payload)
    base_dir = cfg_path.parent
    resolved_sessions = []
    for sess in config.sessions:
        feat = sess.features
        if not feat.is_absolute():
            cand = (base_dir / feat).resolve()
            if cand.exists():
                feat = cand
        lbl = sess.labels
        if lbl is not None and not lbl.is_absolute():
            cand = (base_dir / lbl).resolve()
            if cand.exists():
                lbl = cand
        resolved_sessions.append(
            TCNSession(
                session_id=sess.session_id,
                features=feat,
                labels=lbl,
                split=sess.split,
            )
        )
    config.sessions = resolved_sessions
    return config


def _split_sessions(config: Any, split: str):
    wanted = str(split).strip().lower()
    return [s for s in config.sessions if str(s.split).strip().lower() == wanted]


def _normalization_from_payload(payload: dict[str, Any] | None) -> Any:
    if not payload:
        return None
    import numpy as np

    from annolid.behavior.tcn import TCNNormalization

    return TCNNormalization(
        mean=np.asarray(payload["mean"], dtype=np.float32),
        std=np.asarray(payload["std"], dtype=np.float32),
    )


def _write_prediction_csv(
    path: Path, predictions: dict[str, Any], label_names: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["session_id", "frame", "predicted_index", "predicted_label"])
        for session_id, values in predictions.items():
            for frame_idx, class_idx in enumerate(values.tolist()):
                writer.writerow(
                    [
                        session_id,
                        int(frame_idx),
                        int(class_idx),
                        label_names[int(class_idx)],
                    ]
                )


@register_model
class TCNBehaviorPlugin(ModelPluginBase):
    name = "tcn_behavior"
    description = (
        "Frame-level TCN behavior classifier for pose or feature CSV time series."
    )
    required_capabilities = ("ml",)
    train_help_sections = (
        ("Required inputs", ("--config",)),
        ("Outputs and run location", ("--output-dir", "--checkpoint-name")),
        ("Runtime", ("--device", "--epochs")),
    )
    predict_help_sections = (
        ("Required inputs", ("--config", "--checkpoint-path")),
        ("Outputs", ("--output-csv", "--metrics-json")),
        ("Runtime", ("--device",)),
    )

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            required=True,
            help="YAML config with sessions, labels, feature options, model, and training settings.",
        )
        parser.add_argument("--output-dir", default="runs/tcn_behavior")
        parser.add_argument("--checkpoint-name", default="best_model.pt")
        parser.add_argument(
            "--device",
            default=None,
            help="Override config training.device. Use cuda, mps, cpu, or auto.",
        )
        parser.add_argument(
            "--epochs",
            type=int,
            default=None,
            help="Override config training.epochs.",
        )

    def train(self, args: argparse.Namespace) -> int:
        from annolid.behavior.tcn import (
            BehaviorTCN,
            TCNSequenceDataset,
            evaluate_tcn,
            fit_normalization,
            save_tcn_checkpoint,
            train_tcn,
        )

        config = _read_config(args.config)
        train_sessions = _split_sessions(config, "train")
        test_sessions = _split_sessions(config, "test")
        if not train_sessions:
            raise ValueError(
                "TCN behavior config needs at least one session with split: train"
            )

        training = config.training
        if args.device:
            training = type(training)(
                **{**training.__dict__, "device": str(args.device)}
            )
        if args.epochs is not None:
            training = type(training)(
                **{**training.__dict__, "epochs": int(args.epochs)}
            )
        config.training = training

        normalization = (
            fit_normalization(train_sessions, feature_config=config.feature)
            if config.feature.zscore
            else None
        )
        train_dataset = TCNSequenceDataset(
            train_sessions,
            feature_config=config.feature,
            label_names=config.labels,
            sequence_length=config.training.sequence_length,
            normalization=normalization,
        )
        if not config.labels:
            config.labels = list(train_dataset.label_names)

        def _resolve_background_index(bg_label: Any, names: list[str]) -> int:
            if bg_label is None:
                return 0
            if isinstance(bg_label, int):
                return int(bg_label) if int(bg_label) >= 0 else -100
            token = str(bg_label).strip()
            if not token:
                return -100
            if token in names:
                return names.index(token)
            try:
                parsed = int(token)
                return parsed if parsed >= 0 else -100
            except ValueError:
                return 0

        bg_idx = _resolve_background_index(
            getattr(config.feature, "background_label", 0),
            list(train_dataset.label_names),
        )
        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        from annolid.utils.atomic_io import atomic_write_json

        atomic_write_json(
            output_dir / "train_config.json",
            {
                "task": "tcn_behavior",
                "model": "tcn_behavior",
                "epochs": int(config.training.epochs),
                "batch_size": int(config.training.batch_size),
                "learning_rate": float(config.training.learning_rate),
                "sequence_length": int(config.training.sequence_length),
                "device": str(config.training.device),
                "labels": list(train_dataset.label_names),
            },
            indent=2,
        )

        csv_path = output_dir / "training_log.csv"
        csv_fh = None
        csv_writer = None
        try:
            csv_fh = csv_path.open("w", newline="", encoding="utf-8")
            csv_writer = csv.DictWriter(
                csv_fh, fieldnames=["epoch", "train_loss", "skipped_batches"]
            )
            csv_writer.writeheader()
            csv_fh.flush()
        except OSError:
            csv_fh = None
            csv_writer = None

        def _on_epoch(row: dict[str, float]) -> None:
            if csv_writer is not None and csv_fh is not None:
                try:
                    csv_writer.writerow(
                        {
                            "epoch": int(row["epoch"]),
                            "train_loss": round(float(row["loss"]), 6),
                            "skipped_batches": int(row.get("skipped_batches", 0)),
                        }
                    )
                    csv_fh.flush()
                except OSError:
                    pass

        model = BehaviorTCN(
            input_dim=train_dataset.input_dim,
            num_classes=len(train_dataset.label_names),
            config=config.model,
        )
        try:
            history = train_tcn(
                model,
                train_dataset,
                config=config.training,
                ignore_index=bg_idx,
                epoch_callback=_on_epoch,
            )
        finally:
            if csv_fh is not None:
                try:
                    csv_fh.flush()
                    csv_fh.close()
                except OSError:
                    pass

        checkpoint_path = output_dir / str(args.checkpoint_name)
        save_tcn_checkpoint(
            checkpoint_path,
            model=model,
            run_config=config,
            normalization=normalization,
            input_dim=train_dataset.input_dim,
            label_names=train_dataset.label_names,
        )

        payload: dict[str, Any] = {
            "checkpoint_path": str(checkpoint_path),
            "history": history,
            "labels": train_dataset.label_names,
        }
        if test_sessions:
            test_dataset = TCNSequenceDataset(
                test_sessions,
                feature_config=config.feature,
                label_names=train_dataset.label_names,
                sequence_length=config.training.sequence_length,
                normalization=normalization,
            )
            payload["test_metrics"] = evaluate_tcn(
                model,
                test_dataset,
                device=config.training.device,
                background_index=bg_idx,
            )
        metrics_path = output_dir / "metrics.json"
        atomic_write_json(metrics_path, payload, indent=2)
        print(str(checkpoint_path))
        return 0

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            required=True,
            help="YAML config with sessions to predict. Uses split: test by default.",
        )
        parser.add_argument("--checkpoint-path", required=True)
        parser.add_argument("--output-csv", default="tcn_behavior_predictions.csv")
        parser.add_argument("--metrics-json", default=None)
        parser.add_argument("--split", default="test")
        parser.add_argument("--device", default="auto")
        parser.add_argument(
            "--smoothing-window",
            type=int,
            default=1,
            help=(
                "Centered moving-average window, in frames, applied to class "
                "probabilities before argmax. Use 1 to disable smoothing."
            ),
        )

    def predict(self, args: argparse.Namespace) -> int:
        from annolid.behavior.tcn import (
            TCNRunConfig,
            TCNSequenceDataset,
            evaluate_tcn,
            load_tcn_checkpoint,
            predict_tcn,
        )

        config = _read_config(args.config)
        sessions = _split_sessions(config, str(args.split))
        if not sessions:
            sessions = list(config.sessions)
        model, payload = load_tcn_checkpoint(args.checkpoint_path, device=args.device)
        label_names = [str(v) for v in payload["label_names"]]
        normalization = _normalization_from_payload(payload.get("normalization"))
        run_feature = TCNRunConfig.from_mapping(payload["run_config"]).feature
        run_training = TCNRunConfig.from_mapping(payload["run_config"]).training

        dataset = TCNSequenceDataset(
            sessions,
            feature_config=run_feature,
            label_names=label_names,
            sequence_length=run_training.sequence_length,
            normalization=normalization,
            require_labels=False,
        )
        smoothing_window = max(1, int(getattr(args, "smoothing_window", 1) or 1))
        result = predict_tcn(
            model,
            dataset,
            device=args.device,
            smoothing_window=smoothing_window,
        )
        output_csv = Path(args.output_csv).expanduser().resolve()
        _write_prediction_csv(output_csv, result["predictions"], label_names)

        if args.metrics_json:
            if any(session.labels is not None for session in sessions):
                metrics = evaluate_tcn(
                    model,
                    dataset,
                    device=args.device,
                    smoothing_window=smoothing_window,
                )
            else:
                metrics = {
                    "macro_f1": 0.0,
                    "accuracy_non_background": 0.0,
                    "n_labeled_frames": 0,
                    "per_class": {},
                }
            Path(args.metrics_json).expanduser().resolve().write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
        print(str(output_csv))
        return 0
