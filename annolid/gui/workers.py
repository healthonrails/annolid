"""Public GUI background worker facade.

Re-exports worker implementations split across:
- ``annolid.gui.worker_common``
- ``annolid.gui.worker_frame_loader``
- ``annolid.gui.worker_tracking``
- ``annolid.gui.worker_realtime``
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qtpy import QtGui

try:
    import zmq
except ImportError:  # Optional dependency (annolid[realtime])
    zmq = None  # type: ignore[assignment]

from annolid.data.videos import (
    extract_frames_from_video as extract_frames_from_video,
)
from annolid.infrastructure.filesystem import (
    find_manual_labeled_json_files as find_manual_labeled_json_files,
    get_frame_number_from_json as get_frame_number_from_json,
)
from annolid.utils.qt2cv import numpy_to_qimage

try:
    import qimage2ndarray
except ImportError:  # Optional dependency
    qimage2ndarray = None

_TORCH_UNSET = object()
torch: Any = _TORCH_UNSET


def _get_torch() -> Any:
    """Lazily import torch when needed while honoring monkeypatched workers.torch."""
    global torch
    if torch is not _TORCH_UNSET:
        return torch
    try:
        import torch as _torch
    except ImportError:  # PyTorch is optional for lighter desktop bundles
        torch = None
    else:
        torch = _torch
    return torch


def _array_to_qimage(frame: np.ndarray) -> QtGui.QImage:
    """Convert a NumPy frame to an owned, detached QImage."""
    return numpy_to_qimage(frame, fallback_qimage2ndarray=qimage2ndarray)


from annolid.gui.worker_common import (  # noqa: E402
    FlexibleWorker,
    FrameExtractorWorker,
    PerceptionProcessWorker,
    PredictionWorker,
    ProcessVideosWorker,
)
from annolid.gui.worker_frame_loader import LoadFrameThread  # noqa: E402
from annolid.gui.worker_realtime import RealtimeSubscriberWorker  # noqa: E402
from annolid.gui.worker_tracking import TrackAllWorker  # noqa: E402

__all__ = [
    "FlexibleWorker",
    "FrameExtractorWorker",
    "LoadFrameThread",
    "PerceptionProcessWorker",
    "PredictionWorker",
    "ProcessVideosWorker",
    "RealtimeSubscriberWorker",
    "TrackAllWorker",
    "_array_to_qimage",
    "_get_torch",
    "qimage2ndarray",
    "torch",
    "zmq",
]
