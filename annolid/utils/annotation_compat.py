from __future__ import annotations

import base64
import io
import logging
import math
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger(__name__)


PY2 = False
QT4 = False
QT5 = True


try:
    __version__ = metadata.version("annolid")
except Exception:
    try:
        from annolid.version import __version__
    except Exception:
        __version__ = "unknown"


def get_ai_models() -> list[Any]:
    """Return AI model classes for point-based polygon/mask prediction.

    Annolid historically relied on `labelme.ai.MODELS`. To avoid requiring the
    external `labelme` package, we provide an in-tree fallback backed by the
    ONNX SegmentAnything implementation shipped in `annolid/segmentation/SAM`.
    """
    try:
        from labelme.ai import MODELS as labelme_models  # type: ignore

        return list(labelme_models)
    except (ImportError, OSError, AttributeError, TypeError, RuntimeError):
        logger.debug(
            "Optional labelme.ai.MODELS unavailable; using in-tree fallback",
            exc_info=True,
        )

    # -------------------------------
    # In-tree fallback (no labelme).
    # -------------------------------
    sam_dir = Path(__file__).resolve().parents[1] / "segmentation" / "SAM"
    edge_encoder = sam_dir / "edge_sam_3x_encoder.onnx"
    edge_decoder = sam_dir / "edge_sam_3x_decoder.onnx"

    class _AnnolidSegmentAnythingONNX:
        """Thin wrapper that matches the LabelMe AI model API used by Canvas."""

        def __init__(self, name: str, encoder_path: Path, decoder_path: Path):
            self.name = name
            self._encoder_path = Path(encoder_path)
            self._decoder_path = Path(decoder_path)
            self._model = None

        def _ensure_model(self, *, stop_event=None):
            if stop_event is not None and stop_event.is_set():
                from annolid.utils.cancellation import InferenceCancelledError

                raise InferenceCancelledError("AI model initialization cancelled.")
            if self._model is not None:
                return
            if not self._encoder_path.exists() or not self._decoder_path.exists():
                # Keep AI polygon mode usable in lightweight installs where
                # bundled SAM ONNX weights are intentionally absent.
                self._model = _PointPromptFallbackModel(self.name)
                return
            try:
                from annolid.segmentation.SAM.segment_anything import (
                    SegmentAnythingModel,
                )

                self._model = SegmentAnythingModel(
                    self.name,
                    str(self._encoder_path),
                    str(self._decoder_path),
                    stop_event=stop_event,
                )
            except (ModuleNotFoundError, ImportError) as exc:
                # Keep draw-mode UX/testability when optional ONNX runtime is missing.
                exc_name = getattr(exc, "name", "") or ""
                if exc_name == "onnxruntime" or "onnxruntime" in str(exc).lower():
                    self._model = _PointPromptFallbackModel(self.name)
                else:
                    raise

        def set_image(self, image: np.ndarray, *, stop_event=None):
            self._ensure_model(stop_event=stop_event)
            if stop_event is not None:
                try:
                    return self._model.set_image(image, stop_event=stop_event)
                except TypeError:
                    pass
            return self._model.set_image(image)

        def predict_polygon_from_points(self, points, point_labels, *, stop_event=None):
            self._ensure_model()
            if stop_event is not None:
                try:
                    return self._model.predict_polygon_from_points(
                        points, point_labels, stop_event=stop_event
                    )
                except TypeError:
                    pass
            return self._model.predict_polygon_from_points(points, point_labels)

        def predict_mask_from_points(self, points, point_labels, *, stop_event=None):
            self._ensure_model()
            if stop_event is not None:
                try:
                    return self._model.predict_mask_from_points(
                        points, point_labels, stop_event=stop_event
                    )
                except TypeError:
                    pass
            return self._model.predict_mask_from_points(points, point_labels)

        def close(self) -> None:
            close_fn = getattr(self._model, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except (RuntimeError, OSError, ValueError, AttributeError):
                    logger.debug(
                        "Failed closing fallback AI segmentation model",
                        exc_info=True,
                    )
            self._model = None

    class _PointPromptFallbackModel:
        """Lightweight point-prompt model used when onnxruntime is unavailable."""

        def __init__(self, name: str):
            self.name = name
            self._image: np.ndarray | None = None

        def close(self) -> None:
            self._image = None

        def set_image(self, image: np.ndarray, *, stop_event=None):
            if stop_event is not None and stop_event.is_set():
                from annolid.utils.cancellation import InferenceCancelledError

                raise InferenceCancelledError("Fallback SAM image setup cancelled.")
            self._image = np.asarray(image)

        def predict_mask_from_points(self, points, point_labels, *, stop_event=None):
            if stop_event is not None and stop_event.is_set():
                from annolid.utils.cancellation import InferenceCancelledError

                raise InferenceCancelledError("Fallback SAM prediction cancelled.")
            if self._image is None:
                raise RuntimeError("Image must be set before prediction.")
            height, width = self._image.shape[:2]
            mask = np.zeros((height, width), dtype=bool)
            if points is None or point_labels is None:
                return mask

            radius = max(2, int(round(min(height, width) * 0.08)))
            yy, xx = np.ogrid[:height, :width]
            tl_point = None
            br_point = None
            for (x, y), label in zip(points, point_labels):
                lbl = int(label)
                if lbl == 2 and tl_point is None:
                    tl_point = (float(x), float(y))
                    continue
                if lbl == 3 and br_point is None:
                    br_point = (float(x), float(y))
                    continue
                if lbl < 0:
                    continue
                px = int(round(float(x)))
                py = int(round(float(y)))
                disk = (xx - px) ** 2 + (yy - py) ** 2 <= radius * radius
                if lbl == 1:
                    mask |= disk
                elif lbl == 0:
                    mask &= ~disk
            if tl_point is not None and br_point is not None:
                x0 = max(0.0, min(float(width), min(tl_point[0], br_point[0])))
                x1 = max(0.0, min(float(width), max(tl_point[0], br_point[0])))
                y0 = max(0.0, min(float(height), min(tl_point[1], br_point[1])))
                y1 = max(0.0, min(float(height), max(tl_point[1], br_point[1])))
                rx = max(1.0, (x1 - x0) * 0.5)
                ry = max(1.0, (y1 - y0) * 0.5)
                cx = (x0 + x1) * 0.5
                cy = (y0 + y1) * 0.5
                ellipse = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
                mask |= ellipse
            return mask

        def predict_polygon_from_points(self, points, point_labels):
            mask = self.predict_mask_from_points(points, point_labels)
            mask_u8 = mask.astype(np.uint8)
            import cv2

            contours, _ = cv2.findContours(
                mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                return np.empty((0, 2), dtype=np.float32)

            best_contour = max(contours, key=cv2.contourArea)
            if best_contour.shape[0] < 3:
                return np.empty((0, 2), dtype=np.float32)

            return best_contour.reshape(-1, 2).astype(np.float32)

    def _make_model_class(display_name: str):
        class _Model(_AnnolidSegmentAnythingONNX):
            name = display_name

            def __init__(self):
                super().__init__(display_name, edge_encoder, edge_decoder)

        _Model.__name__ = f"AnnolidSAMONNX_{display_name.replace(' ', '_').replace('(', '').replace(')', '')}"
        return _Model

    # Keep display names aligned with existing Annolid defaults/config.
    # For now, all entries map to the shipped EdgeSAM ONNX weights.
    # (Optional) future: add additional ONNX weights/download support.
    return [
        _make_model_class("SegmentAnything (Edge)"),
        _make_model_class("SegmentAnything (speed)"),
        _make_model_class("SegmentAnything (balanced)"),
        _make_model_class("SegmentAnything (accuracy)"),
        _make_model_class("EfficientSam (speed)"),
        _make_model_class("EfficientSam (accuracy)"),
    ]


AI_MODELS = get_ai_models()


def apply_exif_orientation(image_pil: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image_pil)


def img_data_to_png_data(image_data: bytes) -> bytes:
    with Image.open(io.BytesIO(image_data)) as image:
        with io.BytesIO() as out:
            image.save(out, format="PNG")
            return out.getvalue()


def img_data_to_arr(image_data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image_data)) as image:
        return np.asarray(image)


def img_arr_to_data(image_arr: np.ndarray) -> bytes:
    image = Image.fromarray(np.asarray(image_arr))
    with io.BytesIO() as out:
        image.save(out, format="PNG")
        return out.getvalue()


def img_arr_to_b64(image_arr: np.ndarray) -> str:
    return base64.b64encode(img_arr_to_data(image_arr)).decode("utf-8")


def img_b64_to_arr(image_b64: str | bytes) -> np.ndarray:
    if isinstance(image_b64, str):
        payload = image_b64.encode("utf-8")
    else:
        payload = image_b64
    return img_data_to_arr(base64.b64decode(payload))


def img_pil_to_data(image_pil: Image.Image) -> bytes:
    with io.BytesIO() as out:
        image_pil.save(out, format="PNG")
        return out.getvalue()


def img_qt_to_arr(qimage: Any) -> np.ndarray:
    if qimage is None or (hasattr(qimage, "isNull") and qimage.isNull()):
        return np.zeros((0, 0, 3), dtype=np.uint8)
    try:
        from qtpy import QtGui

        rgb_format = getattr(QtGui.QImage, "Format_RGB888", None)
        if rgb_format is not None and hasattr(qimage, "convertToFormat"):
            image = qimage.convertToFormat(rgb_format)
            width = int(image.width())
            height = int(image.height())
            if width <= 0 or height <= 0:
                return np.zeros((0, 0, 3), dtype=np.uint8)
            bpl = int(image.bytesPerLine())
            total_bytes = (
                int(image.sizeInBytes())
                if hasattr(image, "sizeInBytes")
                else int(image.byteCount())
            )
            ptr = image.constBits() if hasattr(image, "constBits") else image.bits()
            if hasattr(ptr, "setsize"):
                ptr.setsize(total_bytes)
            view = np.ndarray(
                shape=(height, width, 3),
                dtype=np.uint8,
                buffer=ptr,
                strides=(bpl, 3, 1),
            )
            arr = np.array(view, dtype=np.uint8, copy=True, order="C")
            _ = (image, qimage)
            return arr
    except (
        ImportError,
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        BufferError,
    ):
        logger.debug(
            "Fast QImage-to-ndarray conversion failed; falling back to qimage2ndarray",
            exc_info=True,
        )

    from qimage2ndarray import rgb_view

    arr = np.array(rgb_view(qimage), dtype=np.uint8, copy=True, order="C")
    _ = qimage
    return arr


def _points_to_xy(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    return [(float(p[0]), float(p[1])) for p in points]


def _rasterize_shape_patch(
    img_shape: Sequence[int],
    points: Sequence[Sequence[float]],
    shape_type: Optional[str] = None,
    line_width: int = 10,
    point_size: int = 5,
    mask: Any = None,
) -> Optional[tuple[np.ndarray, tuple[int, int, int, int]]]:
    height, width = int(img_shape[0]), int(img_shape[1])
    if height <= 0 or width <= 0:
        return None

    resolved_type = (shape_type or "polygon").lower()
    if resolved_type == "mask" and mask is not None:
        if isinstance(mask, (str, bytes)):
            mask_arr = np.asarray(img_b64_to_arr(mask))
        else:
            mask_arr = np.asarray(mask)
        if mask_arr.ndim > 2:
            mask_arr = np.any(mask_arr != 0, axis=-1)
        else:
            mask_arr = mask_arr.astype(bool)
        if mask_arr.ndim != 2 or mask_arr.size == 0:
            return None
        x0 = 0
        y0 = 0
        if points:
            xy_pts = _points_to_xy(points)
            valid_xy = [
                (px, py)
                for px, py in xy_pts[:2]
                if math.isfinite(px) and math.isfinite(py)
            ]
            if len(valid_xy) >= 2:
                x0 = int(round(min(valid_xy[0][0], valid_xy[1][0])))
                y0 = int(round(min(valid_xy[0][1], valid_xy[1][1])))
            elif len(valid_xy) == 1:
                x0 = int(round(valid_xy[0][0]))
                y0 = int(round(valid_xy[0][1]))
        mh, mw = mask_arr.shape[:2]
        src_x0 = max(0, -x0)
        src_y0 = max(0, -y0)
        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        dst_x1 = min(width, x0 + mw)
        dst_y1 = min(height, y0 + mh)
        if dst_x1 <= dst_x0 or dst_y1 <= dst_y0:
            return None
        crop_w = dst_x1 - dst_x0
        crop_h = dst_y1 - dst_y0
        return (
            mask_arr[src_y0 : src_y0 + crop_h, src_x0 : src_x0 + crop_w].copy(),
            (dst_x0, dst_y0, dst_x1, dst_y1),
        )

    xy = _points_to_xy(points)
    if not xy:
        return None
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in xy):
        return None

    if resolved_type == "circle":
        if len(xy) < 2:
            return None
        (x1, y1), (x2, y2) = xy[0], xy[1]
        radius = math.hypot(x2 - x1, y2 - y1)
        raw_x0, raw_y0 = x1 - radius - 2.0, y1 - radius - 2.0
        raw_x1, raw_y1 = x1 + radius + 2.0, y1 + radius + 2.0
    elif resolved_type == "rectangle":
        if len(xy) < 2:
            return None
        (x1, y1), (x2, y2) = xy[0], xy[1]
        raw_x0, raw_y0 = min(x1, x2) - 2.0, min(y1, y2) - 2.0
        raw_x1, raw_y1 = max(x1, x2) + 2.0, max(y1, y2) + 2.0
    elif resolved_type == "oriented_rectangle":
        if len(xy) < 3:
            return None
        xs = [p[0] for p in xy]
        ys = [p[1] for p in xy]
        raw_x0, raw_y0 = min(xs) - 2.0, min(ys) - 2.0
        raw_x1, raw_y1 = max(xs) + 2.0, max(ys) + 2.0
    elif resolved_type in {"line", "linestrip"}:
        if len(xy) < 2:
            return None
        pad = max(2.0, math.ceil(abs(float(line_width))) + 2.0)
        xs = [p[0] for p in xy]
        ys = [p[1] for p in xy]
        raw_x0, raw_y0 = min(xs) - pad, min(ys) - pad
        raw_x1, raw_y1 = max(xs) + pad, max(ys) + pad
    elif resolved_type in {"point", "points"}:
        x, y = xy[0]
        pad = max(2.0, math.ceil(abs(float(point_size))) + 2.0)
        raw_x0, raw_y0 = x - pad, y - pad
        raw_x1, raw_y1 = x + pad, y + pad
    else:
        if len(xy) < 3:
            return None
        xs = [p[0] for p in xy]
        ys = [p[1] for p in xy]
        raw_x0, raw_y0 = min(xs) - 2.0, min(ys) - 2.0
        raw_x1, raw_y1 = max(xs) + 2.0, max(ys) + 2.0

    px0 = max(0, int(math.floor(raw_x0)))
    py0 = max(0, int(math.floor(raw_y0)))
    px1 = min(width, int(math.ceil(raw_x1)) + 1)
    py1 = min(height, int(math.ceil(raw_y1)) + 1)
    if px1 <= px0 or py1 <= py0:
        return None

    patch_image = Image.new("L", (px1 - px0, py1 - py0), 0)
    draw = ImageDraw.Draw(patch_image)
    shifted_xy = [(x - float(px0), y - float(py0)) for x, y in xy]

    if resolved_type == "circle":
        (x1, y1), (x2, y2) = shifted_xy[0], shifted_xy[1]
        radius = math.hypot(x2 - x1, y2 - y1)
        draw.ellipse((x1 - radius, y1 - radius, x1 + radius, y1 + radius), fill=1)
    elif resolved_type == "rectangle":
        (x1, y1), (x2, y2) = shifted_xy[0], shifted_xy[1]
        draw.rectangle((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)), fill=1)
    elif resolved_type in {"line", "linestrip"}:
        draw.line(xy=shifted_xy, fill=1, width=int(line_width))
    elif resolved_type in {"point", "points"}:
        x, y = shifted_xy[0]
        draw.ellipse(
            (x - point_size, y - point_size, x + point_size, y + point_size), fill=1
        )
    else:
        draw.polygon(xy=shifted_xy, outline=1, fill=1)

    return np.asarray(patch_image, dtype=bool), (px0, py0, px1, py1)


def shape_to_mask(
    img_shape: Sequence[int],
    points: Sequence[Sequence[float]],
    shape_type: Optional[str] = None,
    line_width: int = 10,
    point_size: int = 5,
    mask: Any = None,
) -> np.ndarray:
    height, width = int(img_shape[0]), int(img_shape[1])
    out_mask = np.zeros((height, width), dtype=bool)
    rasterized = _rasterize_shape_patch(
        img_shape,
        points,
        shape_type=shape_type,
        line_width=line_width,
        point_size=point_size,
        mask=mask,
    )
    if rasterized is not None:
        patch_mask, (px0, py0, px1, py1) = rasterized
        out_mask[py0:py1, px0:px1] = patch_mask
    return out_mask


def shapes_to_label(
    img_shape: Sequence[int],
    shapes: Sequence[dict[str, Any]],
    label_name_to_value: dict[str, int],
    *,
    label_name_list: Optional[Sequence[str]] = None,
) -> tuple[np.ndarray, np.ndarray]:
    cls = np.zeros(img_shape[:2], dtype=np.int32)
    ins = np.zeros(img_shape[:2], dtype=np.int32)
    instance_to_id: dict[tuple[str, Any], int] = {}
    allowed_labels = set(label_name_list) if label_name_list is not None else None

    for shape in shapes:
        points = shape.get("points") or []
        shape_mask = shape.get("mask")
        if not points and shape_mask is None:
            continue
        label = str(shape.get("label", ""))
        if not label:
            continue

        if allowed_labels is not None and label not in allowed_labels:
            continue

        cls_id = label_name_to_value.get(label)
        if cls_id is None:
            continue

        rasterized = _rasterize_shape_patch(
            img_shape,
            points,
            shape_type=shape.get("shape_type", "polygon"),
            mask=shape_mask,
        )
        if rasterized is None:
            continue

        group_id = shape.get("group_id")
        if group_id is None:
            group_id = id(shape)

        instance_key = (label, group_id)
        ins_id = instance_to_id.get(instance_key)
        if ins_id is None:
            ins_id = len(instance_to_id) + 1
            instance_to_id[instance_key] = ins_id

        patch_mask, (px0, py0, px1, py1) = rasterized
        cls[py0:py1, px0:px1][patch_mask] = int(cls_id)
        ins[py0:py1, px0:px1][patch_mask] = ins_id

    return cls, ins


def lblsave(filename: str, lbl: np.ndarray) -> None:
    arr = np.asarray(lbl)
    if arr.size > 0:
        min_val = int(np.min(arr))
        max_val = int(np.max(arr))
        if min_val < 0 or max_val > 255:
            raise ValueError(
                f"Label IDs must fit in uint8 [0, 255] for palette PNG export, got [{min_val}, {max_val}]."
            )
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    image = Image.fromarray(arr, mode="P")
    try:
        import imgviz

        colormap = imgviz.label_colormap()
        image.putpalette(colormap.flatten())
    except (ImportError, OSError, ValueError, TypeError, AttributeError):
        logger.debug("Optional imgviz label palette unavailable", exc_info=True)
    image.save(filename)


def distance(point: Any) -> float:
    try:
        x = float(point.x())
        y = float(point.y())
    except Exception:
        arr = np.asarray(point, dtype=float)
        x, y = float(arr[0]), float(arr[1])
    return math.hypot(x, y)


def distancetoline(point: Any, line: Sequence[Any]) -> float:
    p1, p2 = line

    def _xy(obj: Any) -> tuple[float, float]:
        try:
            return float(obj.x()), float(obj.y())
        except Exception:
            arr = np.asarray(obj, dtype=float)
            return float(arr[0]), float(arr[1])

    x0, y0 = _xy(point)
    x1, y1 = _xy(p1)
    x2, y2 = _xy(p2)

    dx = x2 - x1
    dy = y2 - y1
    denom = dx * dx + dy * dy
    if denom == 0:
        return math.hypot(x0 - x1, y0 - y1)

    t = ((x0 - x1) * dx + (y0 - y1) * dy) / denom
    t = max(0.0, min(1.0, t))
    px = x1 + t * dx
    py = y1 + t * dy
    return math.hypot(x0 - px, y0 - py)


def addActions(widget: Any, actions: Iterable[Any]) -> None:
    for action in actions:
        if action is None:
            widget.addSeparator()
        elif hasattr(action, "menuAction"):
            widget.addAction(action.menuAction())
        else:
            widget.addAction(action)


def newAction(
    parent: Any,
    text: str,
    slot: Any = None,
    shortcut: Any = None,
    icon: Optional[str] = None,
    tip: Optional[str] = None,
    checkable: bool = False,
    enabled: bool = True,
    checked: bool = False,
    iconText: Optional[str] = None,
) -> Any:
    from qtpy import QtGui, QtWidgets

    action = QtWidgets.QAction(text, parent)
    if icon:
        action.setIcon(QtGui.QIcon.fromTheme(icon))
    if shortcut is not None:
        if isinstance(shortcut, (list, tuple)):
            action.setShortcuts(shortcut)
        else:
            action.setShortcut(shortcut)
    if tip:
        action.setToolTip(tip)
        action.setStatusTip(tip)
    if slot is not None:
        action.triggered.connect(slot)
    action.setCheckable(checkable)
    action.setEnabled(enabled)
    if checkable:
        action.setChecked(checked)
    if iconText:
        action.setIconText(iconText)
    return action


class _UtilsNamespace:
    apply_exif_orientation = staticmethod(apply_exif_orientation)
    img_data_to_png_data = staticmethod(img_data_to_png_data)
    img_data_to_arr = staticmethod(img_data_to_arr)
    img_arr_to_data = staticmethod(img_arr_to_data)
    img_arr_to_b64 = staticmethod(img_arr_to_b64)
    img_b64_to_arr = staticmethod(img_b64_to_arr)
    img_pil_to_data = staticmethod(img_pil_to_data)
    img_qt_to_arr = staticmethod(img_qt_to_arr)
    shape_to_mask = staticmethod(shape_to_mask)
    shapes_to_label = staticmethod(shapes_to_label)
    lblsave = staticmethod(lblsave)
    distance = staticmethod(distance)
    distancetoline = staticmethod(distancetoline)
    addActions = staticmethod(addActions)
    newAction = staticmethod(newAction)


utils = _UtilsNamespace()
