import base64
import builtins
import contextlib
import io
import os.path as osp

import PIL.Image

from annolid.annotation.shape_io import deserialize_shape_record
from annolid.utils.annotation_compat import __version__
from annolid.utils.logger import logger
from annolid.utils.annotation_compat import utils

from annolid.infrastructure import AnnotationStoreError, load_labelme_json
from annolid.infrastructure.persistence import atomic_write_json

_LARGE_TIFF_SUFFIXES = (".tif", ".tiff", ".ome.tif", ".ome.tiff", ".btf", ".tf8")


def _is_large_tiff_path(path: str) -> bool:
    lowered = str(path or "").lower()
    return lowered.endswith(_LARGE_TIFF_SUFFIXES)


@contextlib.contextmanager
def _allow_large_pil_images():
    previous_limit = PIL.Image.MAX_IMAGE_PIXELS
    PIL.Image.MAX_IMAGE_PIXELS = None
    try:
        yield
    finally:
        PIL.Image.MAX_IMAGE_PIXELS = previous_limit


@contextlib.contextmanager
def open(name, mode):
    if mode not in ("r", "w"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'r' or 'w'.")
    with builtins.open(name, mode, encoding="utf-8") as file_obj:
        yield file_obj


class LabelFileError(Exception):
    pass


class LabelFile:
    suffix = ".json"

    def __init__(self, filename=None, is_video_frame=None):
        self.shapes = []
        self.flags = {}
        self.otherData = {}
        self.imagePath = None
        self.imageData = None
        self.imageHeight = None
        self.imageWidth = None
        self.is_video_frame = is_video_frame
        self.caption = None
        if filename is not None:
            self.load(filename)
        self.filename = filename

    @staticmethod
    def load_image_file(filename):
        try:
            with _allow_large_pil_images():
                with PIL.Image.open(filename) as raw_image:
                    # apply orientation to image according to exif
                    image_pil = utils.apply_exif_orientation(raw_image)
                    image_pil.load()
                    image_copy = image_pil.copy()
        except OSError:
            logger.error("Failed opening image file: %s", filename)
            return None

        with io.BytesIO() as buf:
            ext = osp.splitext(filename)[1].lower()
            image_format = "JPEG" if ext in (".jpg", ".jpeg") else "PNG"
            image_copy.save(buf, format=image_format)
            return buf.getvalue()

    def load(self, filename):
        keys = [
            "version",
            "imageData",
            "imagePath",
            "shapes",  # polygonal annotations
            "flags",  # image level flags
            "imageHeight",
            "imageWidth",
            "caption",
        ]
        try:
            data = load_labelme_json(filename)
        except AnnotationStoreError as err:
            raise LabelFileError(err) from err
        except Exception as e:
            raise LabelFileError(e) from e

        try:
            imageData = None
            imagePath = None
            caption = None

            if data.get("caption") is not None:
                caption = data["caption"]

            if data.get("imageData") is not None:
                imageData = base64.b64decode(data["imageData"])
            elif (
                not self.is_video_frame
                and data.get("imagePath") is not None
                and data["imagePath"] != ""
            ):
                # relative path from label file to relative path from cwd
                raw_image_path = str(data["imagePath"])
                resolved_image_path = osp.join(osp.dirname(filename), raw_image_path)
                if (
                    osp.sep == "/"
                    and "\\" in raw_image_path
                    and not osp.exists(resolved_image_path)
                ):
                    resolved_image_path = osp.join(
                        osp.dirname(filename), raw_image_path.replace("\\", "/")
                    )
                if osp.exists(resolved_image_path) and not _is_large_tiff_path(
                    resolved_image_path
                ):
                    imageData = self.load_image_file(resolved_image_path)
                elif not osp.exists(resolved_image_path):
                    logger.warning(
                        "Referenced image file not found for %s: %s",
                        filename,
                        resolved_image_path,
                    )
            flags = data.get("flags") or {}
            imageHeight = data.get("imageHeight")
            imageWidth = data.get("imageWidth")
            if data.get("imagePath") is not None:
                imagePath = data["imagePath"]
            if not self.is_video_frame and imageData is not None:
                imageHeight, imageWidth = self._check_image_height_and_width(
                    imageData,
                    imageHeight,
                    imageWidth,
                )
            shapes = [deserialize_shape_record(s) for s in data["shapes"]]
        except Exception as e:
            raise LabelFileError(e) from e

        otherData = {}
        for key, value in data.items():
            if key not in keys:
                otherData[key] = value

        # Only replace data after everything is loaded.
        self.flags = flags
        self.shapes = shapes
        self.imagePath = imagePath
        self.imageData = imageData
        self.imageHeight = imageHeight
        self.imageWidth = imageWidth
        self.filename = filename
        self.otherData = otherData
        self.caption = caption

    def get_caption(self):
        return self.caption

    @staticmethod
    def _check_image_height_and_width(imageData, imageHeight, imageWidth):
        try:
            if isinstance(imageData, (bytes, bytearray)):
                raw = bytes(imageData)
            else:
                raw = base64.b64decode(imageData.encode("utf-8"))
            with _allow_large_pil_images():
                with PIL.Image.open(io.BytesIO(raw)) as image:
                    actual_width, actual_height = image.size
        except Exception:
            if isinstance(imageData, (bytes, bytearray)):
                img_arr = utils.img_data_to_arr(bytes(imageData))
            else:
                img_arr = utils.img_b64_to_arr(imageData)
            actual_height, actual_width = img_arr.shape[:2]
        if imageHeight is None:
            imageHeight = actual_height
        elif actual_height != imageHeight:
            logger.error(
                "imageHeight does not match with imageData or imagePath, "
                "so getting imageHeight from actual image."
            )
            imageHeight = actual_height
        if imageWidth is None:
            imageWidth = actual_width
        elif actual_width != imageWidth:
            logger.error(
                "imageWidth does not match with imageData or imagePath, "
                "so getting imageWidth from actual image."
            )
            imageWidth = actual_width
        return imageHeight, imageWidth

    def save(
        self,
        filename,
        shapes,
        imagePath,
        imageHeight,
        imageWidth,
        imageData=None,
        otherData=None,
        flags=None,
        caption=None,
    ):
        raw_image_data = None
        encoded_image_data = None
        if isinstance(imageData, (bytes, bytearray)):
            raw_image_data = bytes(imageData)
            imageHeight, imageWidth = self._check_image_height_and_width(
                raw_image_data, imageHeight, imageWidth
            )
            encoded_image_data = base64.b64encode(raw_image_data).decode("utf-8")
        elif isinstance(imageData, str) and imageData.strip():
            encoded_image_data = imageData.strip()
            raw_image_data = base64.b64decode(encoded_image_data.encode("utf-8"))
            imageHeight, imageWidth = self._check_image_height_and_width(
                raw_image_data, imageHeight, imageWidth
            )
        if otherData is None:
            otherData = {}
        if flags is None:
            flags = {}
        data = dict(
            version=__version__,
            flags=flags,
            shapes=shapes,
            imagePath=imagePath,
            imageData=encoded_image_data,
            imageHeight=imageHeight,
            imageWidth=imageWidth,
            caption=caption,
        )
        for key, value in otherData.items():
            if key not in data:
                data[key] = value
        try:
            atomic_write_json(
                filename,
                data,
                indent=2,
                ensure_ascii=False,
            )
            self.filename = filename
            self.shapes = list(shapes) if shapes is not None else []
            self.flags = dict(flags)
            self.otherData = dict(otherData)
            self.imagePath = imagePath
            self.imageHeight = imageHeight
            self.imageWidth = imageWidth
            self.caption = caption
            if raw_image_data is not None:
                self.imageData = raw_image_data
        except Exception as e:
            raise LabelFileError(e) from e

    @staticmethod
    def is_label_file(filename):
        return osp.splitext(filename)[1].lower() == LabelFile.suffix
