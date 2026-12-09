import collections
from pathlib import Path

from annolid.utils.annotation_store import (
    iter_dual_source_frame_records,
    load_labelme_json,
)


class LabelStats:
    def __init__(self, anno_dir):
        self.anno_dir = anno_dir
        self.instance_counter = collections.defaultdict(int)

    def count(self):
        for _vpath, _fnum, label_file, _stat_path in iter_dual_source_frame_records(
            Path(self.anno_dir), recursive=False
        ):
            if not isinstance(label_file, dict):
                continue
            raw_shapes = label_file.get("shapes")
            if not isinstance(raw_shapes, list):
                continue
            for shape in raw_shapes:
                if isinstance(shape, dict) and shape.get("label") is not None:
                    self.instance_counter[shape["label"]] += 1
        return self.instance_counter

    def to_table(self):
        import pandas as pd

        count_dict = self.count()
        df = pd.DataFrame(dict(count_dict).items(), columns=["instance_name", "counts"])
        return df.sort_values(by="counts")


class Augmentation(LabelStats):
    def __init__(self, anno_dir):
        import imgaug as ia

        ia.seed(4)
        self.anno_dir = anno_dir
        super(Augmentation, self).__init__(anno_dir)
        self.df = self.to_table()
        self.df.reset_index(drop=True, inplace=True)
        self.augment_list = []

    def augment(self):
        import imageio
        import imgaug as ia
        from imgaug import augmenters as iaa
        from imgaug.augmentables.polys import Polygon
        import numpy as np

        few_instances = self.df[self.df["counts"] < self.df["counts"].median()]
        aug_list = list(few_instances["instance_name"])
        label_files = Path(self.anno_dir).glob("*.json")

        aug = iaa.Sequential(
            [
                iaa.AdditiveGaussianNoise(scale=10),
                # The following transformations will change the polygon
                # iaa.Affine(rotate=(-0.05, 0.05), translate_percent=(-0.05, 0.05), scale=(0.8, 1.2),
                #            mode=["constant", "edge"], cval=0),
                # iaa.CoarseDropout(0.1,size_px=8),
                # iaa.Fliplr(0.5),
                # iaa.PerspectiveTransform((0.01, 0.01)),
                # iaa.LinearContrast((0.8, 1.2), per_channel=0.5),
                iaa.Sometimes(0.05, iaa.Snowflakes()),
                iaa.AddToHueAndSaturation((-50, 50)),
            ]
        )

        for lf in label_files:
            label_file = load_labelme_json(lf)
            img_path = lf.with_suffix(".jpg")
            img = imageio.imread(img_path)
            image_polys = np.copy(img)

            aug_dir = img_path.parent.parent / (img_path.parent.stem + "_aug")
            aug_dir.mkdir(exist_ok=True)

            for i, shape in enumerate(label_file["shapes"]):
                label = shape["label"]
                if label in aug_list:
                    points = shape["points"]

                    polygon = Polygon(points, [label])
                    psoi = ia.PolygonsOnImage([polygon], shape=image_polys.shape)
                    instance_counts_median = self.df["counts"].median()
                    instance_counts = self.df[self.df["instance_name"] == label][
                        "counts"
                    ].values[0]
                    for j in range(int(instance_counts_median - instance_counts)):
                        aug_img, psoi_aug = aug(image=image_polys, polygons=psoi)
                        aug_img_path = aug_dir / (img_path.stem + f"_{j}_aug.jpg")
                        aug_json_path = aug_img_path.with_suffix(".json")
                        aug_points = psoi_aug.polygons[0].exterior
                        imageio.imsave(aug_img_path, aug_img, ".jpg")
                        label_file["imageData"] = None
                        label_file["imagePath"] = aug_img_path.name
                        label_file["shapes"][i]["points"] = aug_points.tolist()
                        from annolid.utils.atomic_io import atomic_write_json

                        atomic_write_json(
                            aug_json_path, label_file, ensure_ascii=False, indent=2
                        )

                    self.augment_list.append(lf)
        return set(self.augment_list)
