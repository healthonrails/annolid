import csv
import logging
import os
import tempfile
from pathlib import Path
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from annolid.behavior.data_loading.datasets import BehaviorDataset
from annolid.behavior.pipeline import (
    BACKBONE_CHOICES,
    DEFAULT_DINOV3_MODEL,
    build_classifier,
    build_transform,
)
from annolid.utils.devices import resolve_torch_device
from annolid.utils.safe_torch_load import safe_torch_load

# Configuration (Best practice: Move these to a separate configuration file or use command-line arguments)
BATCH_SIZE = 1
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
# Replace with your video folder
VIDEO_FOLDER = "behaivor_videos"  # Replace with your actual path
CHECKPOINT_DIR = "checkpoints"  # Directory to save checkpoints
VALIDATION_SPLIT = 0.2  # Proportion of the dataset to use for validation
TENSORBOARD_LOG_DIR = "runs"  # Directory for TensorBoard logs

logger = logging.getLogger(__name__)


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs,
    device,
    optimizer,
    criterion,
    checkpoint_dir,
    writer,
):
    """Trains the model and evaluates it on a validation set, logging to TensorBoard."""

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")
    global_step = 0  # Track training steps for TensorBoard

    csv_path = Path(checkpoint_dir) / "training_log.csv"
    csv_fh = None
    csv_writer = None
    try:
        csv_fh = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.DictWriter(
            csv_fh, fieldnames=["epoch", "train_loss", "val_loss", "val_acc"]
        )
        csv_writer.writeheader()
        csv_fh.flush()
    except OSError:
        csv_fh = None
        csv_writer = None

    try:
        for epoch in range(num_epochs):
            model.train()
            epoch_loss_sum = 0.0
            epoch_steps = 0
            for i, batch in enumerate(train_loader):
                try:
                    inputs, labels, _ = batch
                    inputs, labels = inputs.to(device), labels.to(device)
                except Exception as e:
                    logger.error(f"Error processing batch: {e}. Skipping batch.")
                    continue

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                loss_val = float(loss.item())
                epoch_loss_sum += loss_val
                epoch_steps += 1
                progress_info = f"Epoch [{epoch + 1}/{num_epochs}], Step [{i + 1}/{len(train_loader)}], Loss: {loss_val:.4f}"
                print(progress_info)

                # Log training loss to TensorBoard when available
                if writer is not None:
                    writer.add_scalar("Loss/train", loss_val, global_step)

                if (i + 1) % 10 == 0:  # Log every 10 steps
                    logger.info(progress_info)

                global_step += 1

            avg_train_loss = epoch_loss_sum / max(1, epoch_steps)

            # Validation after each epoch
            has_val = len(val_loader) > 0
            val_loss, val_accuracy = validate_model(
                model, val_loader, criterion, device
            )
            logger.info(
                f"Epoch [{epoch + 1}/{num_epochs}], Train Loss: {avg_train_loss:.4f}, "
                f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%"
            )

            # Log validation loss and accuracy to TensorBoard when available
            if writer is not None:
                writer.add_scalar("Loss/validation", val_loss, epoch)
                writer.add_scalar(
                    "Accuracy/validation", val_accuracy / 100.0, epoch
                )  # Scale to 0-1
                writer.flush()

            if csv_writer is not None and csv_fh is not None:
                try:
                    csv_writer.writerow(
                        {
                            "epoch": epoch + 1,
                            "train_loss": round(avg_train_loss, 6),
                            "val_loss": round(val_loss, 6) if has_val else "",
                            "val_acc": round(val_accuracy / 100.0, 6)
                            if has_val
                            else "",
                        }
                    )
                    csv_fh.flush()
                except OSError:
                    pass

            # Save checkpoint atomically if selection loss improves
            selection_loss = val_loss if has_val else avg_train_loss
            if selection_loss < best_val_loss:
                best_val_loss = selection_loss
                checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")
                fd, tmp_name = tempfile.mkstemp(
                    dir=checkpoint_dir, prefix=".best_model.", suffix=".tmp"
                )
                os.close(fd)
                try:
                    torch.save(model.state_dict(), tmp_name)
                    os.replace(tmp_name, checkpoint_path)
                finally:
                    if os.path.exists(tmp_name):
                        try:
                            os.unlink(tmp_name)
                        except OSError:
                            pass
                logger.info(f"New best model saved at {checkpoint_path}")
    finally:
        if csv_fh is not None:
            try:
                csv_fh.flush()
                csv_fh.close()
            except OSError:
                pass

    logger.info("Training finished.")


def validate_model(model, val_loader, criterion, device):
    """Evaluates the model on the validation set and calculates accuracy."""
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.inference_mode():
        for inputs, labels, _ in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if total == 0 or len(val_loader) == 0:
        return 0.0, 0.0
    accuracy = 100 * correct / total
    avg_val_loss = val_loss / len(val_loader)
    return avg_val_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Train animal behavior classifier.")
    parser.add_argument(
        "--video_folder",
        type=str,
        default=VIDEO_FOLDER,
        help="Path to the video folder.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=BATCH_SIZE, help="Batch size."
    )
    parser.add_argument(
        "--num_epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs."
    )
    parser.add_argument(
        "--learning_rate", type=float, default=LEARNING_RATE, help="Learning rate."
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=CHECKPOINT_DIR,
        help="Checkpoint directory.",
    )
    parser.add_argument(
        "--tensorboard_log_dir",
        type=str,
        default=TENSORBOARD_LOG_DIR,
        help="Directory for TensorBoard logs.",
    )
    parser.add_argument(
        "--feature_backbone",
        type=str,
        choices=BACKBONE_CHOICES,
        default="dinov3",
        help="Feature extraction backbone.",
    )
    parser.add_argument(
        "--dinov3_model_name",
        type=str,
        default=DEFAULT_DINOV3_MODEL,
        help="DINOv3 checkpoint to use when --feature_backbone=dinov3.",
    )
    parser.add_argument(
        "--unfreeze_dinov3",
        action="store_true",
        help="Unfreeze DINOv3 weights for fine-tuning.",
    )
    parser.add_argument(
        "--feature_dim",
        type=int,
        default=None,
        help="Optional feature dimension override for the backbone projection.",
    )
    parser.add_argument(
        "--transformer_dim",
        type=int,
        default=768,
        help="Transformer embedding dimension (d_model).",
    )

    args = parser.parse_args()

    console_handler = logging.StreamHandler()
    file_handler = logging.FileHandler("training.log", mode="w")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    device = resolve_torch_device(allow_mps=False, torch_module=torch)
    logger.info(f"Using device: {device}")

    transform = build_transform(args.feature_backbone)

    try:
        dataset = BehaviorDataset(
            args.video_folder, transform=transform, split="all", val_ratio=0.0
        )
    except Exception as e:
        logger.error(f"Error creating dataset: {e}")
        exit(1)

    num_of_classes = dataset.get_num_classes()

    # Split dataset into train and validation sets (grouped by video to prevent leakage)
    total_samples = len(dataset)
    if total_samples < 2:
        logger.error(
            f"Dataset must contain at least 2 samples for train/validation split, got {total_samples}."
        )
        exit(1)
    if len(getattr(dataset, "all_annotations", {})) >= 2:
        train_dataset = BehaviorDataset(
            args.video_folder,
            transform=transform,
            split="train",
            val_ratio=VALIDATION_SPLIT,
        )
        val_dataset = BehaviorDataset(
            args.video_folder,
            transform=transform,
            split="val",
            val_ratio=VALIDATION_SPLIT,
        )
    else:
        val_size = max(1, min(total_samples - 1, int(VALIDATION_SPLIT * total_samples)))
        train_size = total_samples - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    model = build_classifier(
        num_classes=num_of_classes,
        backbone=args.feature_backbone,
        device=device,
        dinov3_model=args.dinov3_model_name,
        feature_dim=args.feature_dim,
        transformer_dim=args.transformer_dim,
        unfreeze_dinov3=bool(args.unfreeze_dinov3),
    )
    print(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    # Initialize optional TensorBoard SummaryWriter
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(args.tensorboard_log_dir)
    except ImportError:
        logger.warning(
            "TensorBoard is not installed; continuing without TensorBoard logging."
        )
    if writer is not None:
        # Add graph to TensorBoard
        try:
            # Get a sample input from the DataLoader to determine the correct shape
            sample_batch = next(iter(train_loader))
            # Get the first item from the batch and add a batch dimension
            dummy_input = sample_batch[0][0].unsqueeze(0).to(device)
            writer.add_graph(model, dummy_input)
        except Exception as e:
            logger.warning(f"Failed to add graph to TensorBoard: {e}")

    train_model(
        model,
        train_loader,
        val_loader,
        args.num_epochs,
        device,
        optimizer,
        criterion,
        args.checkpoint_dir,
        writer,
    )

    # Load best model for final evaluation
    best_model_path = os.path.join(args.checkpoint_dir, "best_model.pth")
    if os.path.isfile(best_model_path):
        model.load_state_dict(safe_torch_load(best_model_path, map_location=device))
    final_val_loss, final_val_accuracy = validate_model(
        model, val_loader, criterion, device
    )
    logger.info(
        f"Final Validation Loss: {final_val_loss:.4f}, Final Validation Accuracy: {final_val_accuracy:.2f}%"
    )

    logger.info("Training and validation completed.")
    if writer is not None:
        writer.flush()
        writer.close()


if __name__ == "__main__":
    main()
