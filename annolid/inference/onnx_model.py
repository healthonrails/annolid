"""ONNX Runtime inference base wrapper with cooperative cancellation and cleanup."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import onnxruntime as ort

from annolid.utils.cancellation import (
    InferenceCancelledError,
    is_stop_requested,
    onnx_cancellable_run,
)
from annolid.utils.devices import has_gpu

__all__ = ["ONNXBaseModel"]


def _resolve_omp_threads() -> int:
    try:
        return max(1, int(str(os.environ.get("OMP_NUM_THREADS", "1")).strip() or "1"))
    except ValueError:
        return 1


def _select_providers(device_type: str, available_providers: set[str]) -> list[str]:
    requested = str(device_type or "auto").strip().lower()
    if requested == "auto":
        if "CUDAExecutionProvider" in available_providers and has_gpu():
            requested = "gpu"
        else:
            requested = "cpu"

    if requested == "gpu" and "CUDAExecutionProvider" in available_providers:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if requested == "coreml" and "CoreMLExecutionProvider" in available_providers:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class ONNXBaseModel:
    """Thin ONNX Runtime session wrapper supporting cancellation and context management."""

    def __init__(
        self,
        model_path: str | Path,
        device_type: str = "cpu",
        *,
        stop_event: Any = None,
    ) -> None:
        if is_stop_requested(stop_event):
            raise InferenceCancelledError("ONNX session initialization cancelled.")

        path_str = str(model_path or "").strip()
        if not path_str:
            raise ValueError("model_path must be a non-empty path to an ONNX model.")

        try:
            available_providers = set(ort.get_available_providers())
        except Exception:
            available_providers = set()

        self.sess_opts = ort.SessionOptions()
        self.sess_opts.inter_op_num_threads = _resolve_omp_threads()
        self.providers = _select_providers(device_type, available_providers)
        self.ort_session: Any = ort.InferenceSession(
            path_str,
            providers=self.providers,
            sess_options=self.sess_opts,
        )
        if is_stop_requested(stop_event):
            self.close()
            raise InferenceCancelledError("ONNX session initialization cancelled.")

    def _require_session(self) -> Any:
        if self.ort_session is None:
            raise RuntimeError("ONNXBaseModel session is closed.")
        return self.ort_session

    def close(self) -> None:
        """Release the underlying ONNX Runtime session reference."""
        self.ort_session = None

    def __enter__(self) -> ONNXBaseModel:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def get_onnx_inference(
        self,
        blob: Any,
        input_data: dict[str, Any] | None = None,
        extract: bool = True,
        squeeze: bool = False,
        *,
        stop_event: Any = None,
    ) -> Any:
        """Run ONNX Runtime inference with optional cooperative cancellation."""
        session = self._require_session()
        if input_data is None:
            input_data = {self.get_input_name(): blob}
        outputs = onnx_cancellable_run(
            session,
            None,
            input_data,
            stop_event=stop_event,
        )
        if extract:
            outputs = outputs[0]
        if squeeze:
            outputs = outputs.squeeze(axis=0)
        return outputs

    def get_input_name(self) -> str:
        """Return the primary ONNX input node name."""
        return str(self._require_session().get_inputs()[0].name)

    def get_input_shape(self) -> Any:
        """Return the primary ONNX input tensor shape."""
        return self._require_session().get_inputs()[0].shape

    def get_output_names(self) -> list[str]:
        """Return all ONNX output node names."""
        return [str(out.name) for out in self._require_session().get_outputs()]
