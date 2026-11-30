"""Default configuration values for behavior training utilities."""

from __future__ import annotations


def detect_default_device() -> str:
    """Return ``'cuda'`` when PyTorch CUDA is available, otherwise ``'cpu'``."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class _ConfigMeta(type):
    @property
    def DEVICE(cls) -> str:
        override = cls.__dict__.get("_device_override")
        if override is not None:
            return str(override)
        return detect_default_device()

    @DEVICE.setter
    def DEVICE(cls, value: str) -> None:
        cls._device_override = str(value)


class Config(metaclass=_ConfigMeta):
    VIDEO_FOLDER = "behavior_videos"
    CHECKPOINT_DIR = "checkpoints"
    TENSORBOARD_LOG_DIR = "runs"
    LOG_DIR = "logs"
    LOG_FILE_NAME = "training.log"
    LOG_LEVEL = "INFO"  # Can be "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"
    VALIDATION_SPLIT = 0.2
    BATCH_SIZE = 1
    NUM_EPOCHS = 10
    LEARNING_RATE = 0.001
    MODEL_NAME = "slowfast"  # Default model
    PRETRAINED = True
    NUM_WORKERS = 4
    NUM_FRAMES = 30
    CLIP_LEN = 1  # in seconds
    FPS = 30
    FEATURE_BACKBONE = "clip"
    DINOV3_MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
    TRANSFORMER_DIM = 768
