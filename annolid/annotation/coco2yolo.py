import os
import json
from pathlib import Path
import shutil


def xywh2cxcywh(box, img_size):
    """convert COCO bounding box format to YOLO format.
    The YOLO format bounding box values were normalized with width and height values


    Args:
        box (list): COCO bounding box format (x_top_left, y_top_left, width, height)
        img_size (tuple): (img_width, img_height)

    Returns:
        tuple: normalized YOLO format bounding box (x_center,y_center, width, height)
    """
    dw = 1.0 / img_size[0]
    dh = 1.0 / img_size[1]

    x = box[0] + box[2] / 2.0
    y = box[1] + box[3] / 2.0

    w = box[2]
    h = box[3]

    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)


def _validate_coco_image_relpath(file_name: str) -> Path:
    raw = str(file_name or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"Unsafe COCO image file_name: {file_name!r}")
    rel = Path(raw)
    if rel.is_absolute() or not rel.parts or any(part == ".." for part in rel.parts):
        raise ValueError(f"Unsafe COCO image file_name: {file_name!r}")
    return rel


def create_dataset(
    json_file="annotation.json",
    results_dir="yolo_dataset",
    dataset_type="train",
    class_id=None,
    is_segmentation: bool = False,
):
    r"""Convert COCO format dataset to YOLOV format

    Args:
        json_file (str, optional): file path for annotation.json. Defaults to 'annotation.json'.
        results_dir (str, optional):  result directory. Defaults to 'yolo_dataset'.
        dataset_type (str, optional): train or val or test. Defaults to 'train'.
        class_id (int, optional): class id. Defaults to None.
        is_segmentation (bool | str, optional): segmentation or detection. Defaults to False.

    For example the YOLOV8 format
    train
       images
          1.jpg
          2.jpg
        labels
            1.txt
            2.txt
    Inside the 1.txt, the first value is class id, cx, cy, width, height, rest of them are x, y pairs
    0 0.6481018062499999 0.2623046875 0.6664123531249999 0.2623046875 0.6526794437500001 0.1952907984375
      0.62596435625 0.18576388906250002 0.6037536625000001 0.189420571875 0.6072265625 0.21825086875
      0.6204650875 0.24717881875 0.6481018062499999 0.2623046875

    How to use this with command line?
    python annolid/main.py --coco2yolo /test_yolov_coco_dataset/train/annotations.json  \
        --dataset_type train  --to test_yolov/

    How to convert COCO format dataset to YOLOV8 detection bbox format?
    python annolid/main.py --coco2yolo ~/Downloads/Test\ frames_coco_dataset/train/annotations.json \
          --dataset_type train  --to ~/Downloads/test_mouse/ --seg_or_detect detect | seg

    Returns:
        list: a list of labeled class names
    """
    if is_segmentation is None:
        is_segmentation = False

    categories = []
    images_path = Path(f"{results_dir}/{dataset_type}/images")
    images_path.mkdir(parents=True, exist_ok=True)

    labels_path = Path(f"{results_dir}/{dataset_type}/labels")
    labels_path.mkdir(parents=True, exist_ok=True)

    with open(json_file, "r", encoding="utf-8") as jf:
        data = json.load(jf)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    img_file_path = Path(json_file).parent.resolve()

    for img in data["images"]:
        file_name = img["file_name"]
        img_width = img["width"]
        img_height = img["height"]

        img_id = img["id"]

        cat_id_to_idx: dict[int, int] = {}
        for c in data.get("categories") or []:
            cid = int(c["id"])
            if cid == 0:
                continue
            if cid not in cat_id_to_idx:
                cat_id_to_idx[cid] = len(cat_id_to_idx)

        rel_path = _validate_coco_image_relpath(file_name)
        src_img_path = (img_file_path / rel_path).resolve()
        try:
            src_img_path.relative_to(img_file_path)
        except ValueError as exc:
            raise ValueError(
                f"COCO image file_name escapes dataset directory: {file_name!r}"
            ) from exc
        shutil.copy(src_img_path, images_path)
        anno_txt_name = Path(rel_path.name).stem + ".txt"
        anno_txt_file = labels_path / anno_txt_name
        with open(anno_txt_file, "w", encoding="utf-8") as atf:
            for ann in data["annotations"]:
                if ann["image_id"] == img_id:
                    target_cls = (
                        class_id
                        if class_id is not None
                        else cat_id_to_idx.get(
                            int(ann["category_id"]), max(0, int(ann["category_id"]) - 1)
                        )
                    )
                    box = (
                        xywh2cxcywh(ann["bbox"], (img_width, img_height))
                        if ann.get("bbox")
                        else None
                    )
                    seg = ann.get("segmentation")
                    if seg and is_segmentation in ("seg", True):
                        polygons = []
                        if isinstance(seg, list):
                            polygons = [
                                poly
                                for poly in seg
                                if isinstance(poly, (list, tuple)) and len(poly) >= 6
                            ]
                        elif isinstance(seg, dict):
                            try:
                                from pycocotools import mask as mask_util
                                from annolid.annotation.masks import mask_to_polygons

                                decoded = mask_util.decode(seg)
                                polys, _ = mask_to_polygons(decoded)
                                polygons = [p.tolist() for p in polys if len(p) >= 6]
                            except Exception:
                                polygons = []
                        for poly in polygons:
                            points = []
                            i = 0
                            while i < len(poly) - 1:
                                points.append(str(poly[i] / img_width))
                                points.append(str(poly[i + 1] / img_height))
                                i += 2
                            if points:
                                atf.write(f"{target_cls} {' '.join(points)}\n")
                    elif is_segmentation in ("detect", False) and box is not None:
                        atf.write(
                            "%s %s %s %s %s\n"
                            % (
                                target_cls,
                                box[0],
                                box[1],
                                box[2],
                                box[3],
                            )
                        )

    for c in data["categories"]:
        # exclude background with id 0
        if not c["id"] == 0:
            categories.append(c["name"])

    data_yaml = Path(f"{results_dir}/data.yaml")
    names = list(categories)
    # dataset folder is in same dir as the yolo folder
    with open(data_yaml, "w", encoding="utf-8") as dy:
        dy.write("train: ../train/images\n")
        dy.write("val: ../val/images\n")
        dy.write("test: ../test/images\n")
        dy.write(f"nc: {len(names)}\n")
        dy.write(f"names: {names}")

    return names
