"""Convert MOT-17 CSV annotations to a deterministic COCO dictionary."""

from __future__ import annotations


def mot_to_coco(mot_anno_file, image_dir):
    """Convert the MOT-17 annotation file to the COCO format.

    Args:
    - mot_anno_file (str): Path to the MOT-17 annotation file.
    - image_dir (str): Path to the directory containing the images.

    Returns:
    - coco_format (dict): A dictionary in the COCO format, containing the annotations and meta information.
    """
    _ = image_dir
    coco_format = {"images": [], "categories": [], "annotations": []}

    with open(mot_anno_file, "r", encoding="utf-8") as f:
        anno_data = f.readlines()

    parsed_rows = []
    for raw_line in anno_data[1:]:
        line = raw_line.strip()
        if not line:
            continue
        cols = line.split(",")
        if len(cols) < 6:
            continue
        parsed_rows.append(cols)

    image_names = sorted({cols[0] for cols in parsed_rows})
    image_name_to_id = {name: idx + 1 for idx, name in enumerate(image_names)}
    for image_name, image_id in image_name_to_id.items():
        coco_format["images"].append(
            {"id": image_id, "file_name": image_name, "width": None, "height": None}
        )

    coco_format["categories"].append(
        {"id": 1, "name": "person", "supercategory": "person"}
    )

    for idx, cols in enumerate(parsed_rows):
        image_id = image_name_to_id[cols[0]]
        xmin, ymin, w, h = map(float, [cols[2], cols[3], cols[4], cols[5]])

        coco_format["annotations"].append(
            {
                "id": idx + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": [xmin, ymin, w, h],
                "area": w * h,
                "iscrowd": 0,
            }
        )

    return coco_format
