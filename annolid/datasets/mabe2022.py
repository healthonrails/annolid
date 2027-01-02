"""Module to load and handle Mabe 2022: MOUSE-TRIPLETS - VIDEO DATA
https://www.aicrowd.com/showcase/getting-started-mouse-triplets-video-data

"""

from collections import Counter, OrderedDict, defaultdict
import codecs
import os
from pathlib import Path
import pickle
from typing import Any
import numpy as np
from numpy.lib import format as _np_format

from annolid.datasets._utils import sanitize_filename_component

_DEFAULT_MABE_LABELS_PATH = (
    Path(__file__).resolve().parents[1] / "annotation" / "mabe_2022_labels.txt"
)
_KEYPOINT_NAMES_CACHE: dict[str, dict[int, str]] = {}

# Lazy-loaded module hooks (exposed at module level for clean dependency injection / testing).
CV2Video: Any = None
save_labels: Any = None


_SAFE_NPY_BUILTINS: dict[str, Any] = {
    "bool": bool,
    "bytearray": bytearray,
    "bytes": bytes,
    "complex": complex,
    "dict": dict,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "list": list,
    "set": set,
    "slice": slice,
    "str": str,
    "tuple": tuple,
}
_SAFE_NPY_COLLECTIONS: dict[str, Any] = {
    "OrderedDict": OrderedDict,
    "defaultdict": defaultdict,
    "Counter": Counter,
}


def _build_safe_numpy_globals() -> dict[tuple[str, str], Any]:
    allowed: dict[tuple[str, str], Any] = {
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }
    for mod_attr in ("_core", "core"):
        core_mod = getattr(np, mod_attr, None)
        multiarray = (
            getattr(core_mod, "multiarray", None) if core_mod is not None else None
        )
        if multiarray is not None:
            for fn_name in ("_reconstruct", "scalar"):
                fn = getattr(multiarray, fn_name, None)
                if fn is not None:
                    allowed[("numpy.core.multiarray", fn_name)] = fn
                    allowed[("numpy._core.multiarray", fn_name)] = fn
    for scalar_dt in (
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
        np.complex128,
        np.str_,
        np.bytes_,
        np.object_,
    ):
        dt_cls = type(np.dtype(scalar_dt))
        for item in (scalar_dt, dt_cls):
            mod = getattr(item, "__module__", "")
            name = getattr(item, "__qualname__", getattr(item, "__name__", ""))
            if mod and name:
                allowed[(mod, name)] = item
    return allowed


_SAFE_NPY_NUMPY_GLOBALS = _build_safe_numpy_globals()


class _RestrictedNpyUnpickler(pickle.Unpickler):
    """Restricted unpickler for MABe2022 .npy object-array archives."""

    def find_class(self, module: str, name: str) -> Any:
        if module in ("builtins", "__builtin__"):
            if name in _SAFE_NPY_BUILTINS:
                return _SAFE_NPY_BUILTINS[name]
            raise pickle.UnpicklingError(
                f"Blocked unsafe builtin in MABe2022 .npy archive: {module}.{name}"
            )
        if module == "collections":
            if name in _SAFE_NPY_COLLECTIONS:
                return _SAFE_NPY_COLLECTIONS[name]
            raise pickle.UnpicklingError(
                f"Blocked unsafe collections global in MABe2022 .npy archive: {module}.{name}"
            )
        if module in ("_codecs", "codecs") and name == "encode":
            return codecs.encode
        target = _SAFE_NPY_NUMPY_GLOBALS.get((module, name))
        if target is not None:
            return target
        raise pickle.UnpicklingError(
            f"Blocked untrusted global in MABe2022 .npy archive: {module}.{name}"
        )


def _safe_load_npy_item(path: str | os.PathLike[str]) -> Any:
    """Load a MABe2022 .npy file without unrestricted pickle execution."""
    with open(path, "rb") as fp:
        version = _np_format.read_magic(fp)
        if version == (1, 0):
            _shape, _fortran_order, dtype = _np_format.read_array_header_1_0(fp)
        elif version == (2, 0):
            _shape, _fortran_order, dtype = _np_format.read_array_header_2_0(fp)
        else:
            _shape, _fortran_order, dtype = _np_format._read_array_header(fp, version)
        if not dtype.hasobject:
            fp.seek(0)
            arr = np.load(fp, allow_pickle=False)
        else:
            arr = _RestrictedNpyUnpickler(fp).load()
    if isinstance(arr, np.ndarray) and arr.ndim == 0:
        return arr.item()
    return arr


def load_user_train(path_to_train="user_train.npy"):
    if os.path.exists(path_to_train):
        user_train_data = _safe_load_npy_item(path_to_train)
        return user_train_data
    else:
        return


def load_keypoints(path_to_keypoints="submission_keypoints.npy"):
    if os.path.exists(path_to_keypoints):
        keypoints = _safe_load_npy_item(path_to_keypoints)
        return keypoints


def get_body_part_dist(submission_keypoints, frame_id, sk, this_part, other_part):
    """Euclidean distances between two body parts in the given frame

    Args:
        submission_keypoints (dict): submission keypoints
        frame_id (int): frame id
        sk (str): sequence key
        this_part (int): body part number
        other_part (int): body part number

    Returns:
        np.array :  array of distances
    """
    kpts = submission_keypoints["sequences"][sk]["keypoints"]
    kpts_this_part = kpts[frame_id, :, this_part, :]
    kpts_other_part = kpts[frame_id, :, other_part, :]
    dist0_1 = np.linalg.norm(kpts_this_part[0, :] - kpts_other_part[1, :])
    dist1_0 = np.linalg.norm(kpts_this_part[1, :] - kpts_other_part[0, :])
    dist0_2 = np.linalg.norm(kpts_this_part[0, :] - kpts_other_part[2, :])
    dist2_0 = np.linalg.norm(kpts_this_part[2, :] - kpts_other_part[0, :])
    dist1_2 = np.linalg.norm(kpts_this_part[1, :] - kpts_other_part[2, :])
    dist2_1 = np.linalg.norm(kpts_this_part[2, :] - kpts_other_part[1, :])
    return np.array([dist0_1, dist1_0, dist0_2, dist2_0, dist1_2, dist2_1])


def keypoints_to_bbox(keypoints, padbbox=50, crop_size=512, scale_factor=224 / 512):
    """
    Estimate bboxes from keypoints
    """
    bboxes = []
    for frame_number in range(len(keypoints)):
        all_coords = np.int32(keypoints[frame_number].reshape(-1, 2))
        min_vals = (
            max(np.min(all_coords[:, 0]) - padbbox, 0),
            max(np.min(all_coords[:, 1]) - padbbox, 0),
        )
        max_vals = (
            min(np.max(all_coords[:, 0]) + padbbox, crop_size),
            min(np.max(all_coords[:, 1]) + padbbox, crop_size),
        )
        bbox = (*min_vals, *max_vals)
        bbox = np.array(bbox)
        bbox = np.int32(bbox * scale_factor)
        bboxes.append(bbox)
    return np.array(bboxes)


def keypoints_dist_from_prev_frame(keypoint_sequence):
    kshape = keypoint_sequence.shape
    kpts_diff = (
        keypoint_sequence[1:, :, :, :] - keypoint_sequence[0 : kshape[0] - 1, :, :, :]
    )
    _kpts_diff = np.zeros(keypoint_sequence.shape)
    _kpts_diff[1:, :, :, :] = kpts_diff
    return _kpts_diff


def number_to_keypoint_names(labels_text=None):
    """Load MABe2022 keypoint names with package-relative fallback and caching."""
    if labels_text is None:
        resolved = _DEFAULT_MABE_LABELS_PATH
    else:
        cand = Path(labels_text)
        resolved = cand if cand.is_file() else _DEFAULT_MABE_LABELS_PATH
    cache_key = str(resolved.resolve()) if resolved.exists() else str(resolved)
    cached = _KEYPOINT_NAMES_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)
    num_to_keypoints: dict[int, str] = {}
    with open(resolved, encoding="utf-8") as ml:
        names = list(ml.readlines())
        for i, name in enumerate(names[2:]):
            num_to_keypoints[i] = name.strip()
    _KEYPOINT_NAMES_CACHE[cache_key] = dict(num_to_keypoints)
    return num_to_keypoints


def _polygon_shape_from_points(points, label_name, scale_factor=224 / 512):
    from annolid.gui.shape import Shape

    shape = Shape(label=label_name, shape_type="polygon", flags={})
    for x, y in points * scale_factor:
        if x > 0 and y > 0:
            shape.addPoint((int(y), int(x)))
    return shape


def keypoints_to_shapes(
    poses, animal_name="mouse", estimate_animal_mask=True, scale_factor=224 / 512
):
    from annolid.gui.shape import Shape

    keypoint_names = number_to_keypoint_names()
    label_list = []
    for aid, pose in enumerate(poses):
        if estimate_animal_mask:
            try:
                hull_points = pose_to_mask(pose)
                if len(hull_points) >= 4:
                    animal_shape = _polygon_shape_from_points(
                        hull_points.squeeze(), "_".join([animal_name, str(aid)])
                    )
                    label_list.append(animal_shape)

            except (TypeError, ValueError) as err:
                print(err)

        for pid, point in enumerate(pose):
            shape = Shape(label=keypoint_names[pid], shape_type="point", flags={})
            x = point[1] * scale_factor
            y = point[0] * scale_factor
            shape.addPoint((x, y))
            label_list.append(shape)
    return label_list


class MabeVideoDataset:
    """Reads frames from MABe2022 video files with RGB conversion and frame skip."""

    def __init__(
        self,
        videofolder,
        frame_number_map,
        frame_skip,
        num_frames_per_clip=1800,
        image_size=(224, 224),
    ):
        import torchvision.transforms as T

        self.videofolder = videofolder
        self.frame_number_map = frame_number_map
        self.video_keys = list(frame_number_map.keys())
        self.frame_skip = int(frame_skip)
        self.num_frames_per_clip = int(num_frames_per_clip)
        self.image_size = tuple(image_size)

        if self.num_frames_per_clip % (self.frame_skip + 1) != 0:
            raise ValueError("frame_skip+1 should exactly divide num_frames_per_clip")
        self.num_frames = self.num_frames_per_clip // (self.frame_skip + 1)

        from annolid.utils.numerics import IMAGENET_MEAN, IMAGENET_STD

        self.transform = T.Compose(
            [
                T.ToTensor(),
                T.Resize(self.image_size, antialias=True),
                T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
            ]
        )

    def __len__(self):
        return len(self.frame_number_map)

    def __getitem__(self, idx):
        import cv2
        import torch

        video_name = sanitize_filename_component(self.video_keys[idx], fallback="video")
        video_path = os.path.join(self.videofolder, video_name + ".avi")
        frame_array = torch.zeros(
            (self.num_frames, 3, *self.image_size), dtype=torch.float32
        )
        if not os.path.exists(video_path):
            return frame_array

        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                return frame_array
            step = self.frame_skip + 1
            for array_idx, frame_idx in enumerate(
                range(0, self.num_frames_per_clip, step)
            ):
                if step > 1:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                success, frame = cap.read()
                if not success or frame is None:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_array[array_idx] = self.transform(rgb)
        finally:
            cap.release()

        return frame_array


def pose_to_mask(pose):
    import cv2

    arr = np.asarray(pose, dtype=np.float32)
    return cv2.convexHull(arr)


def points_to_labelme(
    video_file,
    seq,
    userTrain_data,
    dest_dir="/data/label_jsons",
    skip_num=20,
    number_to_class=None,
    min_points=9,
):
    """Convert pose keypoints to LabelMe JSON files for a video."""
    import cv2

    video_cls = CV2Video
    if video_cls is None:
        from annolid.data.videos import CV2Video as _CV2Video

        video_cls = _CV2Video
    save_fn = save_labels
    if save_fn is None:
        from annolid.annotation.keypoints import save_labels as _save_labels

        save_fn = _save_labels

    os.makedirs(dest_dir, exist_ok=True)
    safe_seq = sanitize_filename_component(seq, fallback="sequence")
    vfs = video_cls(video_file)
    try:
        width = vfs.get_width()
        height = vfs.get_height()
        if number_to_class is None:
            number_to_class = {
                i: s for i, s in enumerate(userTrain_data.get("vocabulary", []))
            }
        single_sequence = userTrain_data["sequences"][seq]
        keypoint_sequence = single_sequence["keypoints"]
        annos = single_sequence["annotations"]
        scale_factor = (
            float(min(width, height)) / 512.0 if min(width, height) > 0 else 224 / 512
        )
        for i in range(vfs.total_frames()):
            active_class_idx = None
            if annos is not None and i < annos.shape[1]:
                for cls_idx in range(annos.shape[0]):
                    if annos[cls_idx, i] == 1:
                        active_class_idx = cls_idx
                        break
            if i % skip_num == 0 or active_class_idx == 0:
                frame = vfs.load_frame(i)
                if frame is None:
                    continue
                try:
                    pose = keypoint_sequence[i]
                except IndexError:
                    continue
                try:
                    label_list = keypoints_to_shapes(pose, scale_factor=scale_factor)
                except TypeError:
                    label_list = keypoints_to_shapes(pose)
                combined_pose = pose.reshape(-1, 2)
                hull_mask = pose_to_mask(combined_pose)
                if active_class_idx is not None:
                    label = number_to_class.get(
                        active_class_idx, f"class_{active_class_idx}"
                    )
                else:
                    label = "background"
                points = hull_mask.squeeze()
                if points.ndim == 2 and points.shape[0] >= min_points:
                    shapes = _polygon_shape_from_points(
                        points, label, scale_factor=scale_factor
                    )
                    label_list.append(shapes)
                    out_png = Path(dest_dir) / f"{safe_seq}_{i}.png"
                    if not out_png.exists():
                        frame_bgr = (
                            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                            if frame.ndim == 3 and frame.shape[2] == 3
                            else frame
                        )
                        cv2.imwrite(str(out_png), frame_bgr)
                    save_fn(
                        str(out_png.with_suffix(".json")),
                        out_png.name,
                        label_list,
                        height,
                        width,
                    )
    finally:
        vfs.release()


def main(user_train_path, video_folder, dest_dir="/data/label_jsons"):
    userTrain_data = load_user_train(user_train_path)
    if not userTrain_data:
        return
    os.makedirs(dest_dir, exist_ok=True)
    seqs = list(userTrain_data["sequences"].keys())
    for seq in seqs:
        safe_seq = sanitize_filename_component(seq, fallback="sequence")
        video_file = os.path.join(video_folder, safe_seq + ".avi")
        if os.path.exists(video_file):
            points_to_labelme(video_file, seq, userTrain_data, dest_dir)
