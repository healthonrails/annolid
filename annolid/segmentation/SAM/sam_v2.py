"""Shared SAM2 / EfficientTAM / SAM3 video propagation processors for Annolid.

Dependency invariant:
    Keeps ``torch``, ``hydra``, ``huggingface_hub``, and ``annolid.gui`` imports
    lazy so importing ``BaseSAMVideoProcessor`` or utilities stays lean-safe and
    preserves Annolid's 4-layer boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import glob
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Optional

import cv2
import numpy as np

from annolid.annotation.detections_writer import DetectionsWriter
from annolid.annotation.keypoints import save_labels
from annolid.annotation.label_processor import LabelProcessor
from annolid.segmentation.SAM.common import (
    configure_hydra_config_module,
    json_safe_strict as _json_safe_strict,
    parse_frame_index_from_path,
)
from annolid.utils.annotation_compat import shape_to_mask
from annolid.utils.annotation_store import AnnotationStore
from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.cancellation import (
    InferenceCancelledError,
    cancellable_download_file,
    default_model_cache_dir,
    is_stop_requested,
    resolve_stop_event,
    torch_cancellable_forward,
)
from annolid.utils.devices import clear_device_cache, resolve_device_str
from annolid.utils.files import find_manual_seed_json_files
from annolid.utils.logger import logger
from annolid.utils.zone_shapes import is_zone_shape_payload

# Enable CPU fallback for unsupported MPS ops
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


class BaseSAMVideoProcessor:
    """Shared utilities for SAM-style video propagation."""

    _annotation_source: str = "sam3"

    def __init__(
        self,
        video_dir,
        id_to_labels,
        epsilon_for_polygon=2.0,
        *,
        device: str | None = None,
        stop_event=None,
        pred_worker=None,
    ):
        self.video_path = video_dir  # original path (file or dir)
        self.video_dir = self._normalize_video_path(video_dir)
        self.id_to_labels = id_to_labels or {}
        self.epsilon_for_polygon = epsilon_for_polygon
        self._stop_event = stop_event
        self._pred_worker = pred_worker
        self._stop_requested = False
        self.device = resolve_device_str(device)
        self.frame_names = self._load_frame_names()
        self.frame_shape = None
        self.ndjson_writer: Optional[DetectionsWriter] = None

    def close(self) -> None:
        """Release predictor state and clear accelerator caches."""
        if getattr(self, "predictor", None) is not None:
            self.predictor = None
        clear_device_cache(device=getattr(self, "device", None))

    def __enter__(self) -> BaseSAMVideoProcessor:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _resolve_stop_event(self):
        return resolve_stop_event(
            getattr(self, "_stop_event", None), getattr(self, "_pred_worker", None)
        )

    def request_stop(self) -> None:
        self._stop_requested = True
        stop_event = self._resolve_stop_event()
        if stop_event is not None:
            try:
                stop_event.set()
            except Exception:
                logger.debug("Failed setting SAM stop_event", exc_info=True)

    def _should_stop(self) -> bool:
        if self._stop_requested or is_stop_requested(self._resolve_stop_event()):
            return True
        if (
            self._pred_worker is not None
            and getattr(self._pred_worker, "is_stopped", lambda: False)()
        ):
            return True
        return False

    def _init_ndjson_writer(self, ndjson_filename: Optional[str]) -> None:
        """Initialise an NDJSON writer if a filename is provided."""
        if not ndjson_filename:
            return
        try:
            self.ndjson_writer = DetectionsWriter(
                Path(self.video_dir),
                enable_annotation_store=False,
                ndjson_filename=ndjson_filename,
            )
        except Exception as exc:
            logger.warning(
                "Unable to set up NDJSON writer at %s: %s",
                self.video_dir,
                exc,
            )
            self.ndjson_writer = None

    @staticmethod
    def _normalize_video_path(path):
        """Normalize a video file or directory path to its extracted frames directory."""
        if os.path.isfile(path):
            return os.path.splitext(path)[0]
        if os.path.isdir(path):
            return path
        raise ValueError(f"Invalid path: {path}")

    def _load_frame_names(self):
        """Loads and sorts JPEG/PNG frame names from the video directory."""
        try:
            frame_names = [
                p
                for p in os.listdir(self.video_dir)
                if os.path.splitext(p)[-1].lower() in [".jpg", ".jpeg", ".png"]
            ]
            frame_names.sort(key=lambda p: os.path.splitext(p)[0])
            return frame_names
        except FileNotFoundError:
            return []

    def _video_first_frame_shape(self):
        """Read the first frame directly from the video file if available."""
        if not os.path.isfile(self.video_path):
            return None
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return None
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok or frame is None:
            return None
        return frame.shape

    def get_frame_shape(self):
        """Returns the shape of the first frame in the video directory."""
        if self.frame_shape is not None:
            return self.frame_shape

        # For file-backed videos, trust the video stream over any sidecar
        # PNG/JPG artifacts that may exist in the results folder.
        if os.path.isfile(self.video_path):
            shape = self._video_first_frame_shape()
            if shape is not None:
                self.frame_shape = shape
                return self.frame_shape

        # Prefer extracted frames if present.
        if self.frame_names:
            first_frame_path = os.path.join(self.video_dir, self.frame_names[0])
            first_frame = cv2.imread(first_frame_path)
            if first_frame is None:
                raise ValueError(
                    f"Unable to read the first frame from {first_frame_path}"
                )
            self.frame_shape = first_frame.shape
            return self.frame_shape

        # Fallback: read from the video file directly.
        shape = self._video_first_frame_shape()
        if shape is None:
            raise ValueError(
                f"Unable to determine frame shape from {self.video_dir} or {self.video_path}"
            )
        self.frame_shape = shape
        return self.frame_shape

    def total_frames_estimate(self) -> Optional[int]:
        """Best-effort estimate of total frames for progress reporting."""
        # For file-backed videos, prefer container metadata over sidecar image files.
        if os.path.isfile(self.video_path):
            cap = cv2.VideoCapture(self.video_path)
            if cap.isOpened():
                try:
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                finally:
                    cap.release()
                return count if count > 0 else None
        if self.frame_names:
            return len(self.frame_names)
        return None

    def prune_out_of_range_prediction_frames(self, total_frames: Optional[int]) -> int:
        """Drop prediction records that exceed the current video frame bounds.

        This protects reruns in a reused results folder from stale frame indices
        (for example after prior failed/partial runs), which can otherwise
        contaminate progress/completion checks and CSV export.
        """
        try:
            total = int(total_frames) if total_frames is not None else 0
        except (TypeError, ValueError):
            total = 0
        if total <= 0:
            return 0
        max_valid = total - 1
        removed = 0
        frame_pattern = re.compile(r"(?:^|_)(\d{9,})\.json$")
        try:
            for path in Path(self.video_dir).glob("*.json"):
                match = frame_pattern.search(path.name)
                if match is None:
                    continue
                try:
                    frame_idx = int(match.group(1))
                except (TypeError, ValueError):
                    continue
                if frame_idx <= max_valid:
                    continue
                path.unlink(missing_ok=True)
                removed += 1
        except Exception as exc:
            logger.debug(
                "Failed pruning out-of-range JSON files under %s: %s",
                self.video_dir,
                exc,
                exc_info=True,
            )

        try:
            store = AnnotationStore.for_frame_path(
                Path(self.video_dir) / f"{Path(self.video_dir).name}_000000000.json"
            )
            removed += int(store.remove_frames_after(max_valid))
        except Exception as exc:
            logger.debug(
                "Failed pruning out-of-range annotation store frames under %s: %s",
                self.video_dir,
                exc,
                exc_info=True,
            )
        return int(removed)

    def _save_annotations(
        self,
        filename,
        mask_dict,
        frame_shape,
        frame_idx: Optional[int] = None,
        obj_meta: Optional[dict] = None,
        frame_meta: Optional[dict] = None,
        persist_empty_frame: bool = False,
    ):
        """Saves annotations to a JSON file."""
        from annolid.gui.shape import MaskShape

        height, width = frame_shape[:2]
        image_path = os.path.splitext(filename)[0] + ".jpg"
        label_list = []
        ndjson_shapes = []
        meta_lookup = obj_meta or {}
        source_tag = str(getattr(self, "_annotation_source", "sam3") or "sam3")

        for label_id, mask in mask_dict.items():
            label = self.id_to_labels.get(int(label_id), str(label_id))
            current_shape = MaskShape(
                label=label, flags={}, description="grounding_sam"
            )
            current_shape.other_data["annotation_source"] = source_tag
            current_shape.mask = mask
            try:
                current_shape.other_data.update(meta_lookup.get(str(label_id), {}))
            except Exception:
                # Keep best-effort metadata attachment; shapes still persist.
                logger.debug(
                    "Failed attaching object metadata for label_id=%s",
                    label_id,
                    exc_info=True,
                )
            polygons = current_shape.toPolygons(epsilon=self.epsilon_for_polygon)
            if not polygons:
                continue
            current_shape = polygons[0]
            if not isinstance(current_shape.other_data, dict):
                current_shape.other_data = {}
            current_shape.other_data.setdefault("annotation_source", source_tag)
            points = [[point.x(), point.y()] for point in current_shape.points]
            current_shape.points = points
            label_list.append(current_shape)
            # Preserve mask only for NDJSON output to avoid bloating the annotation store.
            nd_shape = copy.deepcopy(current_shape)
            nd_shape.mask = mask
            ndjson_shapes.append(nd_shape)
        if label_list:
            save_labels(
                filename=filename,
                imagePath=image_path,
                label_list=label_list,
                height=height,
                width=width,
                save_image_to_json=False,
                persist_json=False,
            )
        elif persist_empty_frame:
            # Materialize an explicit empty per-frame prediction record so
            # progress/completion logic can still observe coverage for frames
            # where SAM produced no masks (e.g. final tail frames).
            try:
                frame_path = Path(filename)
                should_write_empty = True
                if frame_path.exists():
                    try:
                        json.loads(frame_path.read_text(encoding="utf-8"))
                        should_write_empty = False
                    except Exception:
                        should_write_empty = True
                if should_write_empty:
                    payload = {
                        "version": "5.2.1",
                        "flags": {},
                        "shapes": [],
                        "imagePath": image_path,
                        "imageHeight": int(height),
                        "imageWidth": int(width),
                        "annolid_empty_prediction": True,
                    }
                    if frame_meta:
                        for key, value in frame_meta.items():
                            if key not in payload:
                                payload[str(key)] = _json_safe_strict(value)
                    text = json.dumps(
                        payload,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    atomic_write_text(frame_path, text)
            except Exception as exc:
                logger.debug(
                    "Failed to write empty prediction JSON %s: %s",
                    filename,
                    exc,
                    exc_info=True,
                )
        # Write an NDJSON record if configured.
        frame_number = (
            frame_idx
            if frame_idx is not None
            else AnnotationStore.frame_number_from_path(Path(filename))
        )
        if self.ndjson_writer and frame_number is not None and ndjson_shapes:
            try:
                self.ndjson_writer.write(
                    frame_number,
                    frame_shape,
                    ndjson_shapes,
                    frame_other_data=frame_meta,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to append NDJSON for frame %s: %s",
                    frame_number,
                    exc,
                )
        return label_list


class _VideoMaskPropagationProcessor(BaseSAMVideoProcessor):
    """Shared interactive-prompt + video-propagation pipeline for SAM2 and EfficientTAM."""

    _backend_label: str = "SAM"
    predictor: Any = None

    def add_annotations(self, inference_state, frame_idx, obj_id, annotations):
        """Add point, box, or mask prompts to the video predictor state."""
        for annotation in annotations:
            annot_type = annotation["type"]
            if annot_type == "points":
                self._add_points(
                    inference_state,
                    frame_idx,
                    obj_id,
                    annotation["points"],
                    annotation["labels"],
                )
            elif annot_type == "box":
                self._add_box(inference_state, frame_idx, obj_id, annotation["box"])
            elif annot_type == "mask":
                self._add_mask(inference_state, frame_idx, obj_id, annotation["mask"])
            else:
                logger.warning(
                    "Unknown annotation type for %s: %s",
                    self._backend_label,
                    annot_type,
                )

    def _add_points(self, inference_state, frame_idx, obj_id, points, labels):
        self.predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            points=np.array(points, dtype=np.float32),
            labels=np.array(labels, dtype=np.int32),
        )

    def _add_box(self, inference_state, frame_idx, obj_id, box):
        self.predictor.add_new_points_or_box(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            box=box,
        )

    def _add_mask(self, inference_state, frame_idx, obj_id, mask):
        self.predictor.add_new_mask(
            inference_state=inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            mask=mask,
        )

    def _propagate(self, inference_state):
        """Run mask propagation across video frames and persist per-frame annotations."""
        for (
            out_frame_idx,
            out_obj_ids,
            out_mask_logits,
        ) in self.predictor.propagate_in_video(inference_state):
            if self._should_stop():
                logger.info(
                    "%s propagation stopped cooperatively at frame %s.",
                    self._backend_label,
                    out_frame_idx,
                )
                break
            mask_dict = {}
            filename = os.path.join(self.video_dir, f"{out_frame_idx:09}.json")
            for i, out_obj_id in enumerate(out_obj_ids):
                raw_mask = out_mask_logits[i] > 0.0
                if hasattr(raw_mask, "detach"):
                    raw_mask = raw_mask.detach()
                if hasattr(raw_mask, "cpu"):
                    raw_mask = raw_mask.cpu()
                if hasattr(raw_mask, "numpy"):
                    raw_mask = raw_mask.numpy()
                _obj_mask = np.asarray(raw_mask).squeeze()
                mask_dict[str(out_obj_id)] = _obj_mask
            if self.frame_shape is None:
                self.frame_shape = self.get_frame_shape()
            self._save_annotations(
                filename, mask_dict, self.frame_shape, frame_idx=out_frame_idx
            )
            if self._should_stop():
                logger.info(
                    "%s propagation stopped cooperatively after frame %s.",
                    self._backend_label,
                    out_frame_idx,
                )
                break

    def run(self, annotations, frame_idx):
        """Initialize predictor state, seed all prompts, and propagate through the video."""
        if self._should_stop():
            return "Stopped by user."
        import torch

        with (
            torch.inference_mode(),
            torch_cancellable_forward(self.predictor, self._resolve_stop_event()),
        ):
            inference_state = self.predictor.init_state(
                video_path=self.video_path,
                async_loading_frames=True,
            )
            self.predictor.reset_state(inference_state)
            self.frame_shape = self.get_frame_shape()

            for annotation in annotations:
                if self._should_stop():
                    return "Stopped by user."
                ann_frame_idx = (
                    annotation["ann_frame_idx"]
                    if "ann_frame_idx" in annotation
                    else frame_idx
                )
                self.add_annotations(
                    inference_state,
                    ann_frame_idx,
                    annotation.get("obj_id", 1),
                    [annotation],
                )

            self._propagate(inference_state)
        return None


class SAM2VideoProcessor(_VideoMaskPropagationProcessor):
    BASE_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
    _backend_label = "SAM2"

    def __init__(
        self,
        video_dir,
        id_to_labels,
        checkpoint_path=None,
        model_config="sam2.1_hiera_s.yaml",
        epsilon_for_polygon=2.0,
        *,
        device: str | None = None,
        stop_event=None,
        pred_worker=None,
    ):
        """Initialize SAM2VideoProcessor with checkpoint and config resolution."""
        self.model_config = model_config
        self.checkpoint_path = self._resolve_checkpoint_path(
            checkpoint_path, model_config
        )
        super().__init__(
            video_dir,
            id_to_labels,
            epsilon_for_polygon,
            device=device,
            stop_event=stop_event,
            pred_worker=pred_worker,
        )
        self.predictor = self._initialize_predictor()
        self._handle_device_specific_settings()

    @staticmethod
    def _resolve_checkpoint_path(checkpoint_path, model_config):
        """Resolve a checkpoint path or fall back to the bundled default."""
        if checkpoint_path is not None:
            return checkpoint_path
        current_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint = (
            "sam2.1_hiera_small.pt"
            if "hiera_s" in model_config
            else "sam2.1_hiera_large.pt"
        )
        return os.path.join(
            current_dir, "segment-anything-2", "checkpoints", checkpoint
        )

    def _initialize_predictor(self):
        """Initializes the SAM2 video predictor."""
        build_sam2_video_predictor = self._load_sam2_builder()

        # Ensure Hydra is configured for SAM2 configs, even if another
        # Hydra-based project (e.g. EfficientTAM) was used earlier.
        configure_hydra_config_module("sam2", version_base="1.2")

        if self._should_stop():
            raise InferenceCancelledError("SAM2 initialization cancelled.")
        if not os.path.exists(self.checkpoint_path):
            sam2_checkpoint_url = (
                f"{self.BASE_URL}{os.path.basename(self.checkpoint_path)}"
            )
            self.checkpoint_path = cancellable_download_file(
                sam2_checkpoint_url,
                self.checkpoint_path,
                stop_event=self._resolve_stop_event(),
                cache_subdir="sam2",
            )
        if self._should_stop():
            raise InferenceCancelledError("SAM2 initialization cancelled.")

        logger.info(
            "Initializing SAM2 predictor with config '%s' and checkpoint '%s'",
            self.model_config,
            self.checkpoint_path,
        )
        return build_sam2_video_predictor(
            self.model_config, self.checkpoint_path, device=self.device
        )

    @staticmethod
    def _ensure_sam2_jit_compat() -> None:
        """Allow upstream SAM2Transforms to run on PyTorch builds lacking torch.jit.script."""
        import torch

        if callable(getattr(getattr(torch, "jit", None), "script", None)):
            return
        try:
            from sam2.utils import transforms as sam2_transforms
        except ImportError:
            return
        cls = getattr(sam2_transforms, "SAM2Transforms", None)
        if cls is None or getattr(cls, "_annolid_no_jit_patched", False):
            return

        orig_init = cls.__init__

        def _init_without_jit_script(self, *args, **kwargs):
            if callable(getattr(getattr(torch, "jit", None), "script", None)):
                return orig_init(self, *args, **kwargs)
            try:
                return orig_init(self, *args, **kwargs)
            except AttributeError as exc:
                if "script" not in str(exc):
                    raise
                from torchvision.transforms import Normalize, Resize

                self.transforms = torch.nn.Sequential(
                    Resize((self.resolution, self.resolution)),
                    Normalize(self.mean, self.std),
                )

        cls.__init__ = _init_without_jit_script
        cls._annolid_no_jit_patched = True

    @staticmethod
    def _load_sam2_builder():
        """Load SAM2 builder from installed package or vendored source."""
        try:
            from sam2.build_sam import build_sam2_video_predictor

            SAM2VideoProcessor._ensure_sam2_runtime_deps()
            SAM2VideoProcessor._ensure_sam2_jit_compat()
            return build_sam2_video_predictor
        except ImportError:
            pass

        sam2_repo_dir = Path(__file__).resolve().parent / "segment-anything-2"
        if sam2_repo_dir.is_dir():
            sam2_repo_dir_str = str(sam2_repo_dir)
            if sam2_repo_dir_str not in sys.path:
                sys.path.insert(0, sam2_repo_dir_str)
            try:
                from sam2.build_sam import build_sam2_video_predictor

                SAM2VideoProcessor._ensure_sam2_runtime_deps()
                SAM2VideoProcessor._ensure_sam2_jit_compat()
                logger.info("Loaded SAM2 from vendored source at %s", sam2_repo_dir)
                return build_sam2_video_predictor
            except ImportError as exc:
                raise ModuleNotFoundError(
                    "Unable to import 'sam2' from vendored path "
                    f"'{sam2_repo_dir}'. Install it with: "
                    f"'pip install -e {sam2_repo_dir}'."
                ) from exc

        raise ModuleNotFoundError(
            "SAM2 package not found. Expected vendored source at "
            f"'{sam2_repo_dir}'. Install it with: "
            f"'pip install -e {sam2_repo_dir}'."
        )

    @staticmethod
    def _ensure_sam2_runtime_deps() -> None:
        """Validate non-vendored SAM2 runtime dependencies are available."""
        try:
            from iopath.common.file_io import g_pathmgr
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Missing SAM2 dependency 'iopath'. "
                "Install SAM2 dependencies with:\n"
                "python -m pip install -e "
                f"{Path(__file__).resolve().parent / 'segment-anything-2'}\n"
                "Or install only the missing package with:\n"
                "python -m pip install iopath"
            ) from exc

        _ = g_pathmgr

    def _handle_device_specific_settings(self):
        """Handles settings specific to the device (MPS or CUDA)."""
        if self.device == "mps":
            self._warn_about_mps_support()
        elif str(self.device).startswith("cuda"):
            import torch

            if torch.cuda.is_available():
                self._enable_cuda_optimizations()

    def _warn_about_mps_support(self):
        """Log a warning about preliminary support for MPS devices."""
        logger.warning(
            "Support for MPS devices is preliminary. SAM 2 is trained with CUDA and might "
            "give numerically different outputs and sometimes degraded performance on MPS."
        )

    def _enable_cuda_optimizations(self):
        """Enable TF32 matmul/cuDNN optimizations on Ampere+ CUDA GPUs."""
        import torch

        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True


def load_annotations_from_video(video_path):
    """Load LabelMe annotations that sit next to extracted frames.

    Returns a tuple of ``(annotations, id_to_labels)``.
    """
    video_dir = BaseSAMVideoProcessor._normalize_video_path(video_path)
    anno_jsons = sorted(glob.glob(os.path.join(video_dir, "*.json")))
    if not anno_jsons:
        raise FileNotFoundError(
            "No JSON annotation files found in the video directory."
        )

    id_to_labels = {}
    all_annotations = []

    for anno_json in anno_jsons:
        ann_frame_idx = parse_frame_index_from_path(anno_json, default=0)
        label_processor = LabelProcessor(anno_json)
        annotations = label_processor.convert_shapes_to_annotations(ann_frame_idx)
        all_annotations.extend(annotations)
        id_to_labels.update(label_processor.get_id_to_labels())

    return all_annotations, id_to_labels


def load_manual_seed_annotations_from_video(video_path):
    """Load only manual seed LabelMe annotations backed by PNG+JSON pairs.

    This mirrors CUTIE-style manual seed handling: explicit seed frames are the
    authoritative inputs, while prediction outputs in the annotation store are
    intentionally ignored.
    """
    video_dir = BaseSAMVideoProcessor._normalize_video_path(video_path)
    anno_json_names = find_manual_seed_json_files(video_dir)
    if not anno_json_names:
        raise FileNotFoundError(
            "No manual PNG+JSON seed pairs found in the video directory."
        )

    id_to_labels: dict[int, str] = {}
    all_annotations: list[dict] = []

    for anno_name in anno_json_names:
        anno_json = os.path.join(video_dir, anno_name)
        try:
            with open(anno_json, "r", encoding="utf-8") as fp:
                payload = json.load(fp) or {}
        except Exception:
            continue

        ann_frame_idx = parse_frame_index_from_path(anno_json, default=0)

        image_height = int(payload.get("imageHeight") or 0)
        image_width = int(payload.get("imageWidth") or 0)
        shapes = payload.get("shapes") or []
        if not isinstance(shapes, list) or not shapes:
            continue

        next_obj_id = 1
        for shape in shapes:
            if not isinstance(shape, dict):
                continue
            if is_zone_shape_payload(shape):
                continue
            shape_type = str(shape.get("shape_type", "")).strip().lower()
            label = str(shape.get("label", "") or "").strip()
            if not label:
                continue
            obj_id = None
            try:
                group_id = shape.get("group_id")
                if group_id is not None:
                    obj_id = int(group_id)
                    if obj_id <= 0:
                        obj_id = None
            except Exception:
                obj_id = None
            if obj_id is None:
                obj_id = next_obj_id
                next_obj_id += 1

            id_to_labels[int(obj_id)] = label

            points = shape.get("points") or []
            if shape_type in {"polygon", "polyline", "mask", "rectangle"}:
                if image_height <= 0 or image_width <= 0:
                    continue
                try:
                    mask = shape_to_mask(
                        img_shape=(int(image_height), int(image_width)),
                        points=[[float(x), float(y)] for x, y in points],
                        shape_type="rectangle"
                        if shape_type == "rectangle"
                        else "polygon",
                    )
                except Exception:
                    continue
                if mask is None or not np.any(mask):
                    continue
                all_annotations.append(
                    {
                        "type": "mask",
                        "ann_frame_idx": ann_frame_idx,
                        "mask": mask.astype(np.uint8),
                        "labels": [int(obj_id)],
                        "obj_id": int(obj_id),
                    }
                )
            elif shape_type in {"point", "points"}:
                if not points:
                    continue
                point_labels = shape.get("point_labels") or [1] * len(points)
                converted_points = []
                converted_labels = []
                for idx, pt in enumerate(points):
                    if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                        continue
                    try:
                        x = float(pt[0])
                        y = float(pt[1])
                    except Exception:
                        continue
                    converted_points.append([x, y])
                    raw_label = point_labels[idx] if idx < len(point_labels) else 1
                    try:
                        converted_labels.append(1 if int(raw_label) > 0 else 0)
                    except Exception:
                        converted_labels.append(1)
                if converted_points:
                    all_annotations.append(
                        {
                            "type": "points",
                            "ann_frame_idx": ann_frame_idx,
                            "points": converted_points,
                            "labels": converted_labels,
                            "obj_id": int(obj_id),
                        }
                    )

    return all_annotations, id_to_labels


def _run_sam_video_workflow(
    video_path,
    frame_idx: int,
    build_processor: Callable[[dict[int, str]], _VideoMaskPropagationProcessor],
    *,
    pred_worker=None,
    stop_event=None,
) -> Optional[str]:
    """Shared execution harness for SAM2 and EfficientTAM video propagation."""
    if is_stop_requested(stop_event) or (
        pred_worker is not None and getattr(pred_worker, "is_stopped", lambda: False)()
    ):
        return "Stopped by user."
    all_annotations, id_to_labels = load_annotations_from_video(video_path)

    analyzer: Optional[_VideoMaskPropagationProcessor] = None
    try:
        analyzer = build_processor(id_to_labels)
        analyzer.run(all_annotations, frame_idx)
    except InferenceCancelledError:
        return "Stopped by user."
    except RuntimeError as exc:
        if is_stop_requested(stop_event):
            return "Stopped by user."
        logger.error("SAM video processing failed: %s", exc)
        return None
    finally:
        if analyzer is not None:
            analyzer.close()
    if analyzer._should_stop():
        return "Stopped by user."
    return None


def process_video(
    video_path,
    frame_idx=0,
    checkpoint_path=None,
    model_config="sam2.1_hiera_s.yaml",
    epsilon_for_polygon=2.0,
    *,
    pred_worker=None,
    stop_event=None,
):
    """Process a video by loading annotations and running SAM2 propagation."""
    return _run_sam_video_workflow(
        video_path,
        frame_idx,
        lambda id_to_labels: SAM2VideoProcessor(
            video_dir=video_path,
            id_to_labels=id_to_labels,
            checkpoint_path=checkpoint_path,
            model_config=model_config,
            epsilon_for_polygon=epsilon_for_polygon,
            stop_event=stop_event,
            pred_worker=pred_worker,
        ),
        pred_worker=pred_worker,
        stop_event=stop_event,
    )


process_video.allow_force_thread_terminate = False


# -------------------------------------------------------------------------
# EfficientTAM integration
# -------------------------------------------------------------------------

# Minimal mapping for EfficientTAM video models. Keys correspond to
# checkpoint names (without extension) as used by the upstream project.
EFFICIENTTAM_MODEL_SPECS: Mapping[str, Mapping[str, str]] = {
    "efficienttam_s": {
        "config": "configs/efficienttam/efficienttam_s.yaml",
        "filename": "efficienttam_s.pt",
    },
    "efficienttam_ti": {
        "config": "configs/efficienttam/efficienttam_ti.yaml",
        "filename": "efficienttam_ti.pt",
    },
}

EFFICIENTTAM_REPO_ID = "yunyangx/efficient-track-anything"


def _find_efficienttam_checkpoints_dir() -> Path:
    """Locate a directory for EfficientTAM checkpoints."""
    override = os.getenv("ANNOLID_EFFICIENTTAM_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    return default_model_cache_dir("efficienttam") / "checkpoints"


def _ensure_efficienttam_checkpoint(model_key: str, *, stop_event=None) -> str:
    """Ensure the requested EfficientTAM checkpoint is available locally."""
    if is_stop_requested(stop_event):
        raise InferenceCancelledError("EfficientTAM checkpoint download cancelled.")
    spec = EFFICIENTTAM_MODEL_SPECS.get(model_key)
    if not spec:
        raise ValueError(
            f"Unknown EfficientTAM model '{model_key}'. "
            f"Available: {', '.join(sorted(EFFICIENTTAM_MODEL_SPECS))}"
        )

    dest_dir = _find_efficienttam_checkpoints_dir()
    filename = spec["filename"]
    target = dest_dir / filename

    try:
        if target.is_file() and target.stat().st_size > 0:
            logger.info("Using cached EfficientTAM checkpoint at %s", target)
            return str(target)
    except OSError:
        pass

    logger.info(
        "Downloading EfficientTAM checkpoint '%s' from %s to %s",
        filename,
        EFFICIENTTAM_REPO_ID,
        dest_dir,
    )
    try:
        from huggingface_hub import hf_hub_url
    except ImportError:
        hf_hub_url = None

    if callable(hf_hub_url):
        headers = None
        try:
            from huggingface_hub.utils import build_hf_headers

            headers = dict(build_hf_headers())
        except Exception:
            headers = None
        url = hf_hub_url(repo_id=EFFICIENTTAM_REPO_ID, filename=filename)
        return cancellable_download_file(
            url,
            target,
            stop_event=stop_event,
            cache_subdir="efficienttam/checkpoints",
            headers=headers,
        )

    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download

        output_path = hf_hub_download(
            repo_id=EFFICIENTTAM_REPO_ID,
            filename=filename,
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,
            repo_type="model",
            revision="main",
            cache_dir=None,
        )
        resolved = Path(output_path)
        if resolved != target:
            if target.exists():
                target.unlink()
            resolved.rename(target)
    except Exception as exc:  # pragma: no cover - runtime / network failure
        raise RuntimeError(
            f"Failed to download EfficientTAM checkpoint '{filename}' "
            f"from '{EFFICIENTTAM_REPO_ID}'."
        ) from exc

    return str(target)


def _import_efficienttam_and_configure_hydra():
    """Import vendored EfficientTAM and configure Hydra for its config module."""
    try:
        from annolid.segmentation.SAM import efficienttam  # type: ignore
    except Exception as exc:  # pragma: no cover - import guard
        raise ImportError(
            "The vendored 'annolid.segmentation.SAM.efficienttam' package is missing. "
            "It should be included with the Annolid installation."
        ) from exc

    configure_hydra_config_module(
        "annolid.segmentation.SAM.efficienttam", version_base="1.2"
    )
    return efficienttam


class EfficientTAMVideoProcessor(_VideoMaskPropagationProcessor):
    """Video propagation wrapper for EfficientTAM sharing the SAM2 pipeline."""

    _backend_label = "EfficientTAM"

    def __init__(
        self,
        video_dir,
        id_to_labels,
        model_key: str = "efficienttam_s",
        epsilon_for_polygon: float = 2.0,
        *,
        device: str | None = None,
        stop_event=None,
        pred_worker=None,
    ):
        self.model_key = model_key
        spec = EFFICIENTTAM_MODEL_SPECS.get(model_key)
        if not spec:
            raise ValueError(
                f"Unknown EfficientTAM model '{model_key}'. "
                f"Available: {', '.join(sorted(EFFICIENTTAM_MODEL_SPECS))}"
            )
        self.model_config = spec["config"]
        self.checkpoint_path: Optional[str] = None
        super().__init__(
            video_dir,
            id_to_labels,
            epsilon_for_polygon,
            device=device,
            stop_event=stop_event,
            pred_worker=pred_worker,
        )
        if self._should_stop():
            raise InferenceCancelledError("EfficientTAM initialization cancelled.")
        self.predictor = self._initialize_predictor()

    def _initialize_predictor(self):
        _import_efficienttam_and_configure_hydra()

        from annolid.segmentation.SAM.efficienttam.build_efficienttam import (  # type: ignore
            build_efficienttam_video_predictor,
        )

        self.checkpoint_path = _ensure_efficienttam_checkpoint(
            self.model_key,
            stop_event=self._resolve_stop_event(),
        )
        if self._should_stop():
            raise InferenceCancelledError("EfficientTAM initialization cancelled.")
        logger.info(
            "EfficientTAM model '%s' using config '%s' and checkpoint '%s'",
            self.model_key,
            self.model_config,
            self.checkpoint_path,
        )
        return build_efficienttam_video_predictor(
            config_file=self.model_config,
            ckpt_path=self.checkpoint_path,
            device=self.device,
        )


def process_video_efficienttam(
    video_path,
    frame_idx: int = 0,
    model_key: str = "efficienttam_s",
    epsilon_for_polygon: float = 2.0,
    *,
    pred_worker=None,
    stop_event=None,
):
    """Process a video with EfficientTAM by loading annotations and running tracking."""
    return _run_sam_video_workflow(
        video_path,
        frame_idx,
        lambda id_to_labels: EfficientTAMVideoProcessor(
            video_dir=video_path,
            id_to_labels=id_to_labels,
            model_key=model_key,
            epsilon_for_polygon=epsilon_for_polygon,
            stop_event=stop_event,
            pred_worker=pred_worker,
        ),
        pred_worker=pred_worker,
        stop_event=stop_event,
    )


process_video_efficienttam.allow_force_thread_terminate = False


if __name__ == "__main__":
    video_path = os.path.expanduser("~/Downloads/mouse.mp4")
    process_video(video_path)
