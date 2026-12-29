"""Training CLI for the DeepSORT ReID appearance backbone.

All argument parsing, dataset loading, and plotting are encapsulated inside
functions so importing this module has zero side effects.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
import time
from typing import Any

__all__ = [
    "build_arg_parser",
    "evaluate_epoch",
    "main",
    "save_training_curve",
    "train_epoch",
]

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ReID training."""
    parser = argparse.ArgumentParser(description="Train DeepSORT ReID network")
    parser.add_argument("--data-dir", default="data", type=str)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--gpu-id", default=0, type=int)
    parser.add_argument("--lr", default=0.1, type=float)
    parser.add_argument("--epochs", default=40, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--interval", "-i", default=20, type=int)
    parser.add_argument("--resume", "-r", action="store_true")
    parser.add_argument("--checkpoint-path", default="./checkpoint/ckpt.t7", type=str)
    parser.add_argument("--curve-path", default="train.jpg", type=str)
    return parser


def train_epoch(
    net: Any,
    trainloader: Any,
    criterion: Any,
    optimizer: Any,
    device: str,
    *,
    epoch: int,
    log_interval: int = 20,
) -> tuple[float, float]:
    """Run one training epoch and return ``(mean_loss, top1_error)``."""
    logger.info("Epoch %d", epoch + 1)
    net.train()
    running_loss = 0.0
    total_loss = 0.0
    correct = 0
    total = 0
    start = time.time()
    n_batches = max(1, len(trainloader))

    for idx, (inputs, labels) in enumerate(trainloader):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = net(inputs)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_val = float(loss.item())
        running_loss += loss_val
        total_loss += loss_val
        correct += int(outputs.max(dim=1)[1].eq(labels).sum().item())
        total += int(labels.size(0))

        if log_interval > 0 and (idx + 1) % log_interval == 0:
            elapsed = time.time() - start
            acc = 100.0 * correct / max(1, total)
            logger.info(
                "[progress:%.1f%%] time:%.2fs Loss:%.5f Correct:%d/%d Acc:%.3f%%",
                100.0 * (idx + 1) / n_batches,
                elapsed,
                running_loss / log_interval,
                correct,
                total,
                acc,
            )
            running_loss = 0.0
            start = time.time()

    return total_loss / n_batches, 1.0 - (correct / max(1, total))


def evaluate_epoch(
    net: Any,
    testloader: Any,
    criterion: Any,
    device: str,
) -> tuple[float, float, float]:
    """Evaluate the model and return ``(mean_loss, top1_error, accuracy_pct)``."""
    import torch

    net.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    n_batches = max(1, len(testloader))
    start = time.time()

    with torch.inference_mode():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            test_loss += float(loss.item())
            correct += int(outputs.max(dim=1)[1].eq(labels).sum().item())
            total += int(labels.size(0))

    elapsed = time.time() - start
    acc = 100.0 * correct / max(1, total)
    logger.info(
        "Testing: time:%.2fs Loss:%.5f Correct:%d/%d Acc:%.3f%%",
        elapsed,
        test_loss / n_batches,
        correct,
        total,
        acc,
    )
    return test_loss / n_batches, 1.0 - (correct / max(1, total)), acc


def save_training_curve(
    epochs: Sequence[int],
    record: dict[str, list[float]],
    output_path: str | Path,
) -> Path:
    """Save loss and top-1 error training curves without keeping figures open."""
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax0, ax1) = plt.subplots(1, 2)
    try:
        ax0.set_title("loss")
        ax1.set_title("top1err")
        ax0.plot(epochs, record["train_loss"], "bo-", label="train")
        ax0.plot(epochs, record["test_loss"], "ro-", label="val")
        ax1.plot(epochs, record["train_err"], "bo-", label="train")
        ax1.plot(epochs, record["test_err"], "ro-", label="val")
        ax0.legend()
        ax1.legend()
        fig.savefig(str(out))
    finally:
        plt.close(fig)
    return out


def _decay_lr(optimizer: Any, factor: float = 0.1) -> None:
    for params in optimizer.param_groups:
        params["lr"] *= factor
        logger.info("Learning rate adjusted to %s", params["lr"])


def main(argv: Sequence[str] | None = None) -> None:
    """Run ReID training from CLI arguments."""
    import torch
    import torch.backends.cudnn as cudnn
    import torchvision

    from annolid.tracker.features.model import Net

    args = build_arg_parser().parse_args(argv)
    use_cuda = torch.cuda.is_available() and not args.no_cuda
    device = f"cuda:{args.gpu_id}" if use_cuda else "cpu"
    if use_cuda:
        cudnn.benchmark = True

    from annolid.utils.numerics import IMAGENET_MEAN, IMAGENET_STD

    data_root = Path(args.data_dir)
    transform_train = torchvision.transforms.Compose(
        [
            torchvision.transforms.RandomCrop((128, 64), padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
        ]
    )
    transform_test = torchvision.transforms.Compose(
        [
            torchvision.transforms.Resize((128, 64)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(list(IMAGENET_MEAN), list(IMAGENET_STD)),
        ]
    )
    trainloader = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(
            str(data_root / "train"), transform=transform_train
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    testloader = torch.utils.data.DataLoader(
        torchvision.datasets.ImageFolder(
            str(data_root / "test"), transform=transform_test
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )
    num_classes = max(len(trainloader.dataset.classes), len(testloader.dataset.classes))

    ckpt_path = Path(args.checkpoint_path)
    start_epoch = 0
    best_acc = 0.0
    net = Net(num_classes=num_classes)
    if args.resume:
        from annolid.utils.safe_torch_load import safe_torch_load

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        checkpoint = safe_torch_load(str(ckpt_path), map_location=device)
        net.load_state_dict(checkpoint["net_dict"])
        best_acc = float(checkpoint["acc"])
        start_epoch = int(checkpoint["epoch"])
    net.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        net.parameters(), args.lr, momentum=0.9, weight_decay=5e-4
    )

    epochs_seen: list[int] = []
    record: dict[str, list[float]] = {
        "train_loss": [],
        "train_err": [],
        "test_loss": [],
        "test_err": [],
    }
    for epoch in range(start_epoch, start_epoch + args.epochs):
        train_loss, train_err = train_epoch(
            net,
            trainloader,
            criterion,
            optimizer,
            device,
            epoch=epoch,
            log_interval=args.interval,
        )
        test_loss, test_err, acc = evaluate_epoch(net, testloader, criterion, device)
        if acc > best_acc:
            best_acc = acc
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"net_dict": net.state_dict(), "acc": acc, "epoch": epoch},
                str(ckpt_path),
            )
            logger.info("Saved checkpoint to %s (acc=%.3f%%)", ckpt_path, acc)

        epochs_seen.append(epoch)
        record["train_loss"].append(train_loss)
        record["train_err"].append(train_err)
        record["test_loss"].append(test_loss)
        record["test_err"].append(test_err)
        save_training_curve(epochs_seen, record, args.curve_path)
        if (epoch + 1) % 20 == 0:
            _decay_lr(optimizer)


if __name__ == "__main__":
    main()
