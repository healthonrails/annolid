import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from annolid.annotation.keypoints import format_shape, save_labels
from annolid.utils.annotation_store import AnnotationStore, AnnotationStoreWriteSession
from annolid.utils.logger import logger


def _json_safe(value):
    """
    Recursively convert numpy types to native JSON-safe Python types.
    """
    if isinstance(value, dict):
        return {
            (k if isinstance(k, str) else str(k)): _json_safe(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        py_val = value.item()
        if isinstance(py_val, float) and not np.isfinite(py_val):
            return None
        return py_val
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


class DetectionsWriter:
    """
    Persist detection outputs to the annotation store and optional NDJSON file.

    This utility consolidates the persistence logic used by both offline YOLO
    batch processing and realtime pipelines that need to materialize detections.
    Supports use as a context manager to enable bounded write-behind buffering
    and guaranteed flushing on exit.
    """

    def __init__(
        self,
        output_dir: Path,
        *,
        enable_annotation_store: bool = True,
        ndjson_filename: str = "predictions.ndjson",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.enable_annotation_store = enable_annotation_store
        self._store: Optional[AnnotationStore] = (
            AnnotationStore.for_frame_path(self.output_dir / "000000000.json")
            if enable_annotation_store
            else None
        )
        self._session: Optional[AnnotationStoreWriteSession] = None
        self.ndjson_path: Optional[Path] = (
            self.output_dir / ndjson_filename if ndjson_filename else None
        )
        self._ndjson_fh = None
        self._ndjson_initialized = False

    def __enter__(self) -> "DetectionsWriter":
        if self.enable_annotation_store and self._store is not None:
            self._session = self._store.buffered_writer()
            self._session.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self._session is not None:
                self._session.__exit__(exc_type, exc_val, exc_tb)
                self._session = None
        finally:
            self.close()

    def flush(self) -> None:
        if self._session is not None:
            self._session.flush()
        if self._ndjson_fh is not None and not self._ndjson_fh.closed:
            try:
                self._ndjson_fh.flush()
            except OSError:
                logger.warning(
                    "Failed to flush NDJSON detections file %s",
                    self.ndjson_path,
                    exc_info=True,
                )
                raise

    def close(self) -> None:
        if self._session is not None:
            try:
                self._session.close()
            finally:
                self._session = None
        fh = self._ndjson_fh
        self._ndjson_fh = None
        if fh is not None and not fh.closed:
            try:
                fh.flush()
            except OSError:
                logger.warning(
                    "Failed to flush NDJSON detections file %s during close",
                    self.ndjson_path,
                    exc_info=True,
                )
            finally:
                try:
                    fh.close()
                except OSError:
                    logger.debug(
                        "Failed to close NDJSON handle %s",
                        self.ndjson_path,
                        exc_info=True,
                    )

    def __del__(self) -> None:
        try:
            self.close()
        except (OSError, RuntimeError, ValueError, AttributeError):
            if logger is not None:
                logger.debug(
                    "Ignoring DetectionsWriter cleanup error in __del__",
                    exc_info=True,
                )

    def write(
        self,
        frame_index: int,
        frame_shape: tuple,
        shapes: Iterable,
        frame_other_data: Optional[dict] = None,
    ) -> None:
        frame_idx = int(frame_index)
        if frame_idx < 0:
            raise ValueError(f"frame_index must be non-negative, got {frame_index!r}.")
        shapes = list(shapes)
        if not shapes:
            return
        height, width = int(frame_shape[0]), int(frame_shape[1])
        json_filename = f"{frame_idx:09d}.json"
        json_path = self.output_dir / json_filename

        if self.enable_annotation_store:
            safe_other_data = (
                _json_safe(dict(frame_other_data))
                if isinstance(frame_other_data, dict) and frame_other_data
                else None
            )
            save_labels(
                filename=str(json_path),
                imagePath="",
                label_list=shapes,
                height=height,
                width=width,
                otherData=safe_other_data,
                save_image_to_json=False,
                persist_json=False,
                store=self._store,
            )

        if self.ndjson_path is not None:
            record = {
                "frame_number": frame_idx,
                "imageHeight": height,
                "imageWidth": width,
                "shapes": [format_shape(shape) for shape in shapes],
            }
            if frame_other_data:
                record["frame_other_data"] = frame_other_data
            record = _json_safe(record)
            line = (
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            if not self._ndjson_initialized:
                self._ndjson_fh = self.ndjson_path.open("w", encoding="utf-8")
                self._ndjson_initialized = True
            elif self._ndjson_fh is None or self._ndjson_fh.closed:
                self._ndjson_fh = self.ndjson_path.open("a", encoding="utf-8")
            self._ndjson_fh.write(line)
            if self._session is None:
                self._ndjson_fh.flush()
