"""Temporal convolutional behavior classification from pose or feature CSVs.

This module provides a small, modernized implementation of the DAART-style
supervised TCN pipeline used in Blau et al. 2024:

* load per-frame marker/features CSVs plus one-hot behavior labels
* optionally concatenate per-frame velocity features
* train a dilated temporal convolutional network with ignored background labels
* evaluate frame-level precision/recall/F1 on held-out sessions

The code is intentionally independent from the old DAART package so it can run
with Annolid's current PyTorch/NumPy dependency stack.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset

from annolid.utils.safe_torch_load import safe_torch_load


@dataclass(frozen=True)
class TCNSession:
    """A single labeled behavior session."""

    session_id: str
    features: Path
    labels: Path | None = None
    split: str = "train"


@dataclass(frozen=True)
class TCNFeatureConfig:
    """Feature loading and normalization options."""

    input_type: str = "features"
    add_velocity: bool = False
    zscore: bool = True
    background_label: str | int = 0
    drop_likelihood: bool = True


@dataclass(frozen=True)
class TCNModelConfig:
    """Model architecture options."""

    hidden_dim: int = 32
    num_blocks: int = 2
    kernel_size: int = 9
    dropout: float = 0.10


@dataclass(frozen=True)
class TCNTrainingConfig:
    """Training loop options."""

    epochs: int = 500
    batch_size: int = 8
    sequence_length: int = 1000
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    seed: int = 0
    device: str = "auto"
    num_workers: int = 0
    class_weighting: str = "inverse_frequency"


@dataclass
class TCNRunConfig:
    """Top-level run configuration."""

    sessions: list[TCNSession]
    labels: list[str] = field(default_factory=list)
    feature: TCNFeatureConfig = field(default_factory=TCNFeatureConfig)
    model: TCNModelConfig = field(default_factory=TCNModelConfig)
    training: TCNTrainingConfig = field(default_factory=TCNTrainingConfig)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "TCNRunConfig":
        sessions: list[TCNSession] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(payload.get("sessions", [])):
            features_path = Path(str(item["features"])).expanduser()
            raw_id = item.get("id")
            if raw_id is None or str(raw_id).strip() == "":
                raw_id = item.get("session_id")
            if raw_id is None or str(raw_id).strip() == "":
                base_id = features_path.stem or f"session_{idx + 1}"
            else:
                base_id = str(raw_id).strip()
            session_id = base_id
            suffix = 2
            while session_id in seen_ids:
                session_id = f"{base_id}_{suffix}"
                suffix += 1
            seen_ids.add(session_id)
            sessions.append(
                TCNSession(
                    session_id=session_id,
                    features=features_path,
                    labels=(
                        Path(str(item["labels"])).expanduser()
                        if item.get("labels") is not None
                        else None
                    ),
                    split=str(item.get("split", "train")),
                )
            )
        if not sessions:
            raise ValueError("TCN config requires at least one session")
        return cls(
            sessions=sessions,
            labels=[str(v) for v in payload.get("labels", [])],
            feature=TCNFeatureConfig(**dict(payload.get("feature", {}) or {})),
            model=TCNModelConfig(**dict(payload.get("model", {}) or {})),
            training=TCNTrainingConfig(**dict(payload.get("training", {}) or {})),
        )


@dataclass(frozen=True)
class TCNNormalization:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


def resolve_device(name: str | None = "auto") -> torch.device:
    from annolid.utils.devices import resolve_torch_device

    return resolve_torch_device(name, torch_module=torch)


def read_feature_csv(
    path: str | Path, *, input_type: str, drop_likelihood: bool = True
) -> np.ndarray:
    """Read feature or DLC-style marker CSV into a ``T x C`` float array."""

    path = Path(path).expanduser()
    if input_type == "markers":
        df = pd.read_csv(path, header=[0, 1, 2])
        if "scorer" in df.columns.get_level_values(0):
            df = df.drop(["scorer"], axis=1, level=0)
        values = df.to_numpy(dtype=np.float32)
        if drop_likelihood:
            xs = values[:, 0::3]
            ys = values[:, 1::3]
            return np.concatenate([xs, ys], axis=1).astype(np.float32)
        return values.astype(np.float32)

    df = pd.read_csv(path)
    unnamed = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)
    index_columns = [
        col
        for col in df.columns
        if str(col).strip().lower() in {"frame", "frames", "frame_index", "index"}
    ]
    if index_columns:
        df = df.drop(columns=index_columns)
    return df.to_numpy(dtype=np.float32)


def add_velocity_features(values: np.ndarray) -> np.ndarray:
    velocity = np.zeros_like(values, dtype=np.float32)
    if len(values) > 1:
        diff = values[1:] - values[:-1]
        velocity[1:] = np.where(np.isfinite(diff), diff, 0.0)
    return np.concatenate([values, velocity], axis=1).astype(np.float32)


def _sanitize_feature_matrix(values: np.ndarray, *, normalized: bool) -> np.ndarray:
    """Replace NaN/Inf entries so occluded keypoints cannot poison Conv1d loss or logits."""
    arr = np.asarray(values, dtype=np.float32)
    if np.isfinite(arr).all():
        return arr
    cleaned = arr.copy()
    if normalized:
        cleaned[~np.isfinite(cleaned)] = 0.0
        return cleaned
    for col in range(cleaned.shape[1]):
        col_vals = cleaned[:, col]
        finite_mask = np.isfinite(col_vals)
        if finite_mask.all():
            continue
        fill = float(np.mean(col_vals[finite_mask])) if finite_mask.any() else 0.0
        col_vals[~finite_mask] = fill
    return cleaned


def read_label_csv(
    path: str | Path, labels: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Read one-hot behavior labels into class ids."""

    df = pd.read_csv(Path(path).expanduser())
    unnamed = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)
    if labels:
        missing = [label for label in labels if label not in df.columns]
        if missing:
            raise ValueError(f"Missing label columns in {path}: {missing}")
        df = df[labels]
    else:
        index_columns = [
            col
            for col in df.columns
            if str(col).strip().lower() in {"frame", "frames", "frame_index", "index"}
        ]
        if index_columns:
            df = df.drop(columns=index_columns)
    label_names = [str(col) for col in df.columns]
    values = df.to_numpy(dtype=np.float32)
    class_ids = values.argmax(axis=1).astype(np.int64)
    return class_ids, label_names


def _sequence_starts(
    length: int, sequence_length: int, *, stride: int | None = None
) -> list[int]:
    if length <= 0:
        return []
    stride = int(stride or sequence_length)
    if length <= sequence_length:
        return [0]
    starts = list(range(0, length - sequence_length + 1, stride))
    final = length - sequence_length
    if starts[-1] != final:
        starts.append(final)
    return starts


class TCNSequenceDataset(Dataset):
    """Windowed per-frame dataset for TCN training/evaluation."""

    def __init__(
        self,
        sessions: Iterable[TCNSession],
        *,
        feature_config: TCNFeatureConfig,
        label_names: list[str] | None,
        sequence_length: int,
        normalization: TCNNormalization | None = None,
        require_labels: bool = True,
    ) -> None:
        self.sessions = list(sessions)
        self.feature_config = feature_config
        self.label_names = list(label_names or [])
        self.sequence_length = int(sequence_length)
        self.normalization = normalization
        self.features_by_session: dict[str, np.ndarray] = {}
        self.labels_by_session: dict[str, np.ndarray | None] = {}
        self.index: list[tuple[str, int]] = []

        for session in self.sessions:
            features = read_feature_csv(
                session.features,
                input_type=self.feature_config.input_type,
                drop_likelihood=self.feature_config.drop_likelihood,
            )
            if self.feature_config.add_velocity:
                features = add_velocity_features(features)
            if self.normalization is not None:
                features = self.normalization.apply(features).astype(np.float32)
                features = _sanitize_feature_matrix(features, normalized=True)
            else:
                features = _sanitize_feature_matrix(features, normalized=False)

            labels: np.ndarray | None = None
            if session.labels is not None:
                labels, names = read_label_csv(session.labels, self.label_names or None)
                if not self.label_names:
                    self.label_names = names
                if len(labels) != len(features):
                    raise ValueError(
                        f"{session.session_id}: feature/label length mismatch "
                        f"({len(features)} != {len(labels)})"
                    )
            elif require_labels:
                raise ValueError(f"{session.session_id}: labels are required")

            self.features_by_session[session.session_id] = features.astype(np.float32)
            self.labels_by_session[session.session_id] = labels
            for start in _sequence_starts(len(features), self.sequence_length):
                self.index.append((session.session_id, start))

        if not self.index:
            raise ValueError("No sequences available for TCN dataset")
        self.input_dim = next(iter(self.features_by_session.values())).shape[1]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str | int]:
        session_id, start = self.index[int(idx)]
        features = self.features_by_session[session_id]
        labels = self.labels_by_session[session_id]
        x = np.zeros((self.sequence_length, features.shape[1]), dtype=np.float32)
        y = np.full((self.sequence_length,), -100, dtype=np.int64)
        valid_len = min(self.sequence_length, max(0, len(features) - start))
        x[:valid_len] = features[start : start + valid_len]
        if labels is not None:
            y[:valid_len] = labels[start : start + valid_len]
        return {
            "features": torch.from_numpy(x),
            "labels": torch.from_numpy(y),
            "valid_length": torch.tensor(valid_len, dtype=torch.long),
            "session_id": session_id,
            "start": int(start),
        }


def fit_normalization(
    sessions: Iterable[TCNSession],
    *,
    feature_config: TCNFeatureConfig,
) -> TCNNormalization:
    chunks: list[np.ndarray] = []
    for session in sessions:
        values = read_feature_csv(
            session.features,
            input_type=feature_config.input_type,
            drop_likelihood=feature_config.drop_likelihood,
        )
        if feature_config.add_velocity:
            values = add_velocity_features(values)
        chunks.append(values)
    data = np.concatenate(chunks, axis=0).astype(np.float32)
    mean = np.nanmean(data, axis=0, keepdims=True)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.nanstd(data, axis=0, keepdims=True)
    std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0)
    return TCNNormalization(mean=mean.astype(np.float32), std=std.astype(np.float32))


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[:, :, : -self.chomp_size]


class TCNBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            Chomp1d(padding),
            nn.LeakyReLU(inplace=True),
            nn.Dropout1d(dropout),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
            ),
            Chomp1d(padding),
            nn.LeakyReLU(inplace=True),
            nn.Dropout1d(dropout),
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.activation = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.net(x) + self.downsample(x))


class BehaviorTCN(nn.Module):
    """Dilated TCN returning per-frame behavior logits."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        config: TCNModelConfig | None = None,
    ) -> None:
        super().__init__()
        config = config or TCNModelConfig()
        layers: list[nn.Module] = []
        in_channels = int(input_dim)
        for block_idx in range(int(config.num_blocks)):
            dilation = 2**block_idx
            layers.append(
                TCNBlock(
                    in_channels,
                    int(config.hidden_dim),
                    kernel_size=int(config.kernel_size),
                    dilation=dilation,
                    dropout=float(config.dropout),
                )
            )
            in_channels = int(config.hidden_dim)
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Conv1d(in_channels, int(num_classes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: batch, time, channels
        z = x.transpose(1, 2)
        z = self.encoder(z)
        logits = self.classifier(z)
        return logits.transpose(1, 2)


def class_weights_from_dataset(
    dataset: TCNSequenceDataset,
    *,
    num_classes: int,
    background_index: int = 0,
) -> torch.Tensor:
    n_cls = int(num_classes)
    counts = np.zeros(n_cls, dtype=np.float64)
    for labels in dataset.labels_by_session.values():
        if labels is None:
            continue
        values, curr = np.unique(labels, return_counts=True)
        int_values = values.astype(int)
        valid = (int_values >= 0) & (int_values < n_cls)
        if np.any(valid):
            counts[int_values[valid]] += curr[valid]
    weights = np.ones(int(num_classes), dtype=np.float32)
    has_background = 0 <= int(background_index) < int(num_classes)
    classes = [
        idx
        for idx in range(int(num_classes))
        if not has_background or idx != int(background_index)
    ]
    inv = 1.0 / np.maximum(counts[classes], 1.0)
    weights[classes] = inv / inv.mean()
    if has_background:
        weights[int(background_index)] = 0.0
    return torch.tensor(weights, dtype=torch.float32)


def train_tcn(
    model: BehaviorTCN,
    dataset: TCNSequenceDataset,
    *,
    config: TCNTrainingConfig,
    ignore_index: int = 0,
    epoch_callback: Any | None = None,
) -> list[dict[str, float]]:
    device = resolve_device(config.device)
    model.to(device)
    model._trained_ignore_index = int(ignore_index)
    loader = DataLoader(
        dataset,
        batch_size=int(config.batch_size),
        shuffle=True,
        num_workers=max(0, int(config.num_workers)),
    )
    weights = None
    if config.class_weighting == "inverse_frequency":
        weights = class_weights_from_dataset(
            dataset, num_classes=len(dataset.label_names), background_index=ignore_index
        ).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=int(ignore_index))
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
        amsgrad=True,
    )
    history: list[dict[str, float]] = []
    import random

    random.seed(int(config.seed))
    torch.manual_seed(int(config.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config.seed))
    np.random.seed(int(config.seed))
    with torch.enable_grad():
        for epoch in range(1, int(config.epochs) + 1):
            model.train()
            losses: list[float] = []
            skipped = 0
            for batch in loader:
                x = batch["features"].to(device)
                y = batch["labels"].to(device).clone()
                valid_lengths = batch.get("valid_length")
                if valid_lengths is not None:
                    seq_len = y.shape[1]
                    positions = torch.arange(seq_len, device=device).unsqueeze(0)
                    pad_mask = positions >= valid_lengths.to(device).unsqueeze(1)
                    y[pad_mask] = int(ignore_index)
                else:
                    y[y == -100] = int(ignore_index)
                if not torch.any(y != int(ignore_index)):
                    skipped += 1
                    continue
                optimizer.zero_grad()
                logits = model(x)
                loss = loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
                if not torch.isfinite(loss):
                    skipped += 1
                    continue
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
            row = {
                "epoch": float(epoch),
                "loss": float(np.mean(losses)) if losses else 0.0,
                "skipped_batches": float(skipped),
            }
            history.append(row)
            if callable(epoch_callback):
                epoch_callback(row)
            if not losses:
                raise ValueError(
                    "No finite TCN training batches were available. Check for "
                    "missing features, non-finite numeric values, or labels that "
                    "are all mapped to the ignored background class."
                )
    return history


def predict_tcn(
    model: BehaviorTCN,
    dataset: TCNSequenceDataset,
    *,
    device: str | torch.device = "auto",
    smoothing_window: int = 1,
    ignore_index: int | None = None,
) -> dict[str, np.ndarray]:
    """Predict per-frame labels.

    ``smoothing_window`` applies a centered moving average to class
    probabilities before the final argmax. This is useful for behavior labels
    that are expected to persist across neighboring frames.
    """
    device_t = (
        resolve_device(str(device)) if not isinstance(device, torch.device) else device
    )
    model.to(device_t)
    model.eval()
    pred_by_session: dict[str, np.ndarray] = {
        session_id: np.zeros(len(features), dtype=np.int64)
        for session_id, features in dataset.features_by_session.items()
    }
    score_by_session: dict[str, np.ndarray] = {
        session_id: np.zeros(
            (len(features), len(dataset.label_names)), dtype=np.float32
        )
        for session_id, features in dataset.features_by_session.items()
    }
    counts_by_session: dict[str, np.ndarray] = {
        session_id: np.zeros(len(features), dtype=np.float32)
        for session_id, features in dataset.features_by_session.items()
    }
    effective_ignore = (
        ignore_index
        if ignore_index is not None
        else getattr(model, "_trained_ignore_index", None)
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            session_id = str(batch["session_id"][0])
            start = int(batch["start"][0])
            valid_len = int(batch["valid_length"][0])
            logits = model(batch["features"].to(device_t))
            if (
                effective_ignore is not None
                and logits.shape[-1] > 1
                and 0 <= int(effective_ignore) < logits.shape[-1]
            ):
                logits = logits.clone()
                logits[..., int(effective_ignore)] = float("-inf")
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0, :valid_len]
            stop = start + valid_len
            score_by_session[session_id][start:stop] += probs
            counts_by_session[session_id][start:stop] += 1.0
    for session_id, scores in score_by_session.items():
        counts = np.maximum(counts_by_session[session_id][:, None], 1.0)
        scores = scores / counts
        scores = _smooth_scores(scores, int(smoothing_window))
        score_by_session[session_id] = scores
        pred_by_session[session_id] = scores.argmax(axis=1).astype(np.int64)
    return {"predictions": pred_by_session, "scores": score_by_session}


def _smooth_scores(scores: np.ndarray, smoothing_window: int) -> np.ndarray:
    window = int(smoothing_window)
    if window <= 1 or len(scores) == 0:
        return scores
    if window % 2 == 0:
        window += 1
    pad = window // 2
    kernel = np.ones(window, dtype=np.float32) / float(window)
    padded = np.pad(scores, ((pad, pad), (0, 0)), mode="edge")
    smoothed = np.empty_like(scores)
    for class_idx in range(scores.shape[1]):
        smoothed[:, class_idx] = np.convolve(padded[:, class_idx], kernel, mode="valid")
    return smoothed.astype(scores.dtype, copy=False)


def evaluate_tcn_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    label_names: list[str],
    background_index: int = 0,
) -> dict[str, Any]:
    mask = y_true != int(background_index)
    labels = [idx for idx in range(len(label_names)) if idx != int(background_index)]
    if not np.any(mask):
        return {
            "macro_f1": 0.0,
            "accuracy_non_background": 0.0,
            "n_labeled_frames": 0,
            "per_class": {},
        }
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true[mask],
        y_pred[mask],
        labels=labels,
        average=None,
        zero_division=0,
    )
    per_class = {
        label_names[label]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, label in enumerate(labels)
    }
    return {
        "macro_f1": float(np.mean(f1)),
        "accuracy_non_background": float(accuracy_score(y_true[mask], y_pred[mask])),
        "n_labeled_frames": int(mask.sum()),
        "per_class": per_class,
    }


def evaluate_tcn(
    model: BehaviorTCN,
    dataset: TCNSequenceDataset,
    *,
    background_index: int = 0,
    device: str | torch.device = "auto",
    smoothing_window: int = 1,
) -> dict[str, Any]:
    pred = predict_tcn(
        model, dataset, device=device, smoothing_window=int(smoothing_window)
    )["predictions"]
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for session_id, labels in dataset.labels_by_session.items():
        if labels is None:
            continue
        y_true.append(labels)
        y_pred.append(pred[session_id])
    if not y_true:
        return {
            "macro_f1": 0.0,
            "accuracy_non_background": 0.0,
            "n_labeled_frames": 0,
            "per_class": {},
        }
    return evaluate_tcn_predictions(
        np.concatenate(y_true),
        np.concatenate(y_pred),
        label_names=dataset.label_names,
        background_index=background_index,
    )


def save_tcn_checkpoint(
    path: str | Path,
    *,
    model: BehaviorTCN,
    run_config: TCNRunConfig,
    normalization: TCNNormalization | None,
    input_dim: int,
    label_names: list[str],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "run_config": {
            **asdict(run_config),
            "sessions": [
                {
                    **asdict(session),
                    "features": str(session.features),
                    "labels": str(session.labels) if session.labels else None,
                }
                for session in run_config.sessions
            ],
        },
        "normalization": (
            {
                "mean": normalization.mean.tolist(),
                "std": normalization.std.tolist(),
            }
            if normalization is not None
            else None
        ),
        "input_dim": int(input_dim),
        "label_names": list(label_names),
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def safe_load_behavior_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    extra_globals: Iterable[Any] = (),
    trust_checkpoint: bool = False,
    expected_sha256: str | None = None,
) -> Any:
    tcn_globals = (
        TCNSession,
        TCNFeatureConfig,
        TCNModelConfig,
        TCNTrainingConfig,
        TCNRunConfig,
        TCNNormalization,
        *extra_globals,
    )
    return safe_torch_load(
        path,
        map_location=map_location,
        extra_globals=tcn_globals,
        trust_checkpoint=trust_checkpoint,
        expected_sha256=expected_sha256,
    )


def load_tcn_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    extra_globals: Iterable[Any] = (),
    trust_checkpoint: bool = False,
    expected_sha256: str | None = None,
) -> tuple[BehaviorTCN, dict[str, Any]]:
    device_t = (
        resolve_device(str(device)) if not isinstance(device, torch.device) else device
    )
    payload = safe_load_behavior_checkpoint(
        path,
        map_location=device_t,
        extra_globals=extra_globals,
        trust_checkpoint=trust_checkpoint,
        expected_sha256=expected_sha256,
    )
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid TCN checkpoint: {path}")
    model_cfg = TCNModelConfig(**payload["run_config"]["model"])
    model = BehaviorTCN(
        input_dim=int(payload["input_dim"]),
        num_classes=len(payload["label_names"]),
        config=model_cfg,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device_t)
    model.eval()
    return model, payload
