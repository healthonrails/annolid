import numpy as np
from PIL import Image

from annolid.segmentation.SAM.vis import (
    show_box as _sam_show_box,
    show_mask as _sam_show_mask,
    show_points as _sam_show_points,
)


class EfficientSAM:
    """
    Class for EfficientSAM segmentation.
    Reference:
    https://github.com/yformer/EfficientSAM
    @article{xiong2023efficientsam,
    title={EfficientSAM: Leveraged Masked Image Pretraining for Efficient Segment Anything},
    author={Yunyang Xiong, Bala Varadarajan, Lemeng Wu, Xiaoyu Xiang, Fanyi Xiao, Chenchen Zhu,
        Xiaoliang Dai, Dilin Wang, Fei Sun, Forrest Iandola, Raghuraman Krishnamoorthi, Vikas Chandra},
    journal={arXiv:2312.00863},
    year={2023}
    }
    """

    def __init__(self, model):
        """
        Initialize the EfficientSAM with a given model.

        Parameters:
        - model: The model for prediction.
        """
        self.model = model

    def run_box_or_points(self, img_path, pts_sampled, pts_labels):
        """
        Run the box or points algorithm and return the predicted result.

        Parameters:
        - img_path (str): Path to the input image.
        - pts_sampled (list): List of sampled points.
        - pts_labels (list): List of labels corresponding to sampled points.

        Returns:
        - numpy.ndarray: Predicted result as a numpy array.
        """
        import torch
        from torchvision.transforms import ToTensor

        with Image.open(img_path) as image:
            image_np = np.array(image)
        img_tensor = ToTensor()(image_np)
        pts_sampled = torch.reshape(torch.tensor(pts_sampled), [1, 1, -1, 2])
        pts_labels = torch.reshape(torch.tensor(pts_labels), [1, 1, -1])
        with torch.inference_mode():
            predicted_logits, predicted_iou = self.model(
                img_tensor[None, ...],
                pts_sampled,
                pts_labels,
            )

            sorted_ids = torch.argsort(predicted_iou, dim=-1, descending=True)
            predicted_logits = torch.take_along_dim(
                predicted_logits, sorted_ids[..., None, None], dim=2
            )

            return torch.ge(predicted_logits[0, 0, 0, :, :], 0).cpu().detach().numpy()

    def show_mask(self, mask, ax, random_color=False):
        """Show the mask on the given axis."""
        _sam_show_mask(mask, ax, random_color=random_color, default_alpha=0.8)

    def show_points(self, coords, labels, ax, marker_size=375):
        """Show the points on the given axis."""
        _sam_show_points(coords, labels, ax, marker_size=marker_size)

    def show_box(self, box, ax):
        """Show the bounding box on the given axis."""
        _sam_show_box(box, ax, edgecolor="yellow", lw=5)

    def show_annotations(self, mask, ax):
        """
        Show annotations using the given mask on the given axis.

        Parameters:
        - mask (numpy.ndarray): Mask array.
        - ax: Matplotlib axis to display the annotations.
        """
        ax.set_autoscale_on(False)
        img = np.ones((mask.shape[0], mask.shape[1], 4))
        img[:, :, 3] = 0
        color_mask = [0, 1, 0, 0.7]
        img[np.logical_not(mask)] = color_mask
        ax.imshow(img)
