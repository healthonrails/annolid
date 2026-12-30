"""
Modified from here
https://github.com/pytorch/vision/blob/master/references/detection/transforms.py
"""

import random

from torchvision.transforms import functional as F


def _flip_coco_person_keypoints(kps, width):
    flipped_data = kps.clone()
    if flipped_data.ndim >= 2 and int(flipped_data.shape[1]) == 17:
        flip_inds = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
        flipped_data = flipped_data[:, flip_inds]
    flipped_data[..., 0] = width - flipped_data[..., 0]
    # if visibility == 0, then x, y = 0
    inds = flipped_data[..., 2] == 0
    flipped_data[inds] = 0
    return flipped_data


class Compose:
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target


class RandomHorizontalFlip:
    def __init__(self, prob):
        self.prob = prob

    def __call__(self, image, target):
        if random.random() < self.prob:
            height, width = image.shape[-2:]
            image = image.flip(-1)
            target = dict(target)
            bbox = target["boxes"].clone()
            if bbox.numel() > 0:
                bbox[:, [0, 2]] = width - bbox[:, [2, 0]]
            target["boxes"] = bbox

            if "masks" in target:
                target["masks"] = target["masks"].flip(-1)
            if "keypoints" in target:
                keypoints = target["keypoints"]
                if keypoints.numel() > 0:
                    keypoints = _flip_coco_person_keypoints(keypoints, width)
                target["keypoints"] = keypoints
        return image, target


class ToTensor:
    def __call__(self, image, target):
        image = F.to_tensor(image)
        return image, target
