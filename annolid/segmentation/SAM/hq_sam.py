from __future__ import annotations

import cv2
import numpy as np

from annolid.segmentation.SAM.vis import (
    get_preprocess_shape as _sam_get_preprocess_shape,
    show_mask as show_mask,
    show_points as show_points,
)
from annolid.utils.logger import logger
from annolid.utils.onnx_runtime import require_onnxruntime


class ONNXInference:
    def __init__(self, encoder_model_path, decoder_model_path):
        self.target_size = 1024
        self.input_size = (684, 1024)
        self.encoder_session = None
        self.decoder_session = None
        self.initialize_sessions(encoder_model_path, decoder_model_path)

    def initialize_sessions(self, encoder_model_path, decoder_model_path):
        onnxruntime = require_onnxruntime("HQ-SAM ONNX inference")
        providers = [
            p
            for p in onnxruntime.get_available_providers()
            if p != "TensorrtExecutionProvider"
        ]
        self.encoder_session = onnxruntime.InferenceSession(
            encoder_model_path, providers=providers
        )
        self.encoder_input_name = self.encoder_session.get_inputs()[0].name
        self.decoder_session = onnxruntime.InferenceSession(
            decoder_model_path, providers=providers
        )

    def close(self) -> None:
        self.encoder_session = None
        self.decoder_session = None

    def __enter__(self) -> ONNXInference:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def get_input_points(self, prompt):
        points, labels = [], []
        for mark in prompt:
            if mark["type"] == "point":
                points.append(mark["data"])
                labels.append(mark["label"])
            elif mark["type"] == "rectangle":
                points.extend([mark["data"][:2], mark["data"][2:]])
                labels.extend([2, 3])
        points, labels = np.array(points), np.array(labels)
        return points, labels

    def run_encoder(self, encoder_inputs):
        features = self.encoder_session.run(None, encoder_inputs)
        image_embeddings, interm_embeddings = features[0], np.stack(features[1:])
        return image_embeddings, interm_embeddings

    def get_preprocess_shape(self, oldh, oldw, long_side_length):
        return _sam_get_preprocess_shape(oldh, oldw, long_side_length)

    def apply_coords(self, coords, original_size, target_length):
        old_h, old_w = original_size
        new_h, new_w = self.get_preprocess_shape(old_h, old_w, target_length)
        coords = coords.astype(float)
        coords[..., 0] *= new_w / old_w
        coords[..., 1] *= new_h / old_h
        return coords

    def run_decoder(
        self,
        image_embeddings,
        interm_embeddings,
        original_size,
        transform_matrix,
        prompt,
    ):
        input_points, input_labels = self.get_input_points(prompt)
        onnx_coord = np.concatenate([input_points, np.array([[0.0, 0.0]])], axis=0)[
            None, :, :
        ]
        onnx_label = np.concatenate([input_labels, np.array([-1])], axis=0)[
            None, :
        ].astype(np.float32)
        onnx_coord = self.apply_coords(
            onnx_coord, self.input_size, self.target_size
        ).astype(np.float32)
        onnx_coord = np.concatenate(
            [onnx_coord, np.ones((1, onnx_coord.shape[1], 1), dtype=np.float32)], axis=2
        )
        onnx_coord = np.matmul(onnx_coord, transform_matrix.T)
        onnx_coord = onnx_coord[:, :, :2].astype(np.float32)
        onnx_mask_input = np.zeros((1, 1, 256, 256), dtype=np.float32)
        onnx_has_mask_input = np.zeros(1, dtype=np.float32)
        decoder_inputs = {
            "image_embeddings": image_embeddings,
            "interm_embeddings": interm_embeddings,
            "point_coords": onnx_coord,
            "point_labels": onnx_label,
            "mask_input": onnx_mask_input,
            "has_mask_input": onnx_has_mask_input,
            "orig_im_size": np.array(self.input_size, dtype=np.float32),
        }
        masks, _, _ = self.decoder_session.run(None, decoder_inputs)
        inv_transform_matrix = np.linalg.inv(transform_matrix)
        transformed_masks = self.transform_masks(
            masks, original_size, inv_transform_matrix
        )
        return transformed_masks

    def transform_masks(self, masks, original_size, transform_matrix):
        output_masks = []
        for batch in range(masks.shape[0]):
            batch_masks = [
                cv2.warpAffine(
                    mask,
                    transform_matrix[:2],
                    (original_size[1], original_size[0]),
                    flags=cv2.INTER_LINEAR,
                )
                for mask in masks[batch]
            ]
            output_masks.append(batch_masks)
        return np.array(output_masks)

    def encode(self, cv_image):
        original_size = cv_image.shape[:2]
        scale_x = self.input_size[1] / cv_image.shape[1]
        scale_y = self.input_size[0] / cv_image.shape[0]
        scale = min(scale_x, scale_y)
        transform_matrix = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]])
        cv_image = cv2.warpAffine(
            cv_image,
            transform_matrix[:2],
            (self.input_size[1], self.input_size[0]),
            flags=cv2.INTER_LINEAR,
        )
        encoder_inputs = {self.encoder_input_name: cv_image.astype(np.float32)}
        image_embeddings, interm_embeddings = self.run_encoder(encoder_inputs)
        return {
            "image_embeddings": image_embeddings,
            "interm_embeddings": interm_embeddings,
            "original_size": original_size,
            "transform_matrix": transform_matrix,
        }

    def predict_masks(self, embedding, prompt):
        masks = self.run_decoder(
            embedding["image_embeddings"],
            embedding["interm_embeddings"],
            embedding["original_size"],
            embedding["transform_matrix"],
            prompt,
        )
        return masks

    def post_process(self, masks):
        from annolid.annotation.masks import mask_to_polygons

        masks[masks > 0.0] = 255
        masks[masks <= 0.0] = 0
        masks = masks.astype(np.uint8)
        polygon_points_list = mask_to_polygons(masks)
        return polygon_points_list


class ONNXInferenceWrapper:
    def __init__(self, encoder_model_path, decoder_model_path):
        self.model = ONNXInference(encoder_model_path, decoder_model_path)

    def close(self) -> None:
        if self.model is not None:
            self.model.close()

    def __enter__(self) -> ONNXInferenceWrapper:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def infer(self, image_path, prompt):
        try:
            cv_image = cv2.imread(image_path)
            if cv_image is None:
                raise FileNotFoundError(f"Unable to read image: {image_path}")
            embedding = self.model.encode(cv_image)
            masks = self.model.predict_masks(embedding, prompt)
            masks = (masks > 0.0).astype(np.uint8)
            return masks
        except Exception as e:
            logger.warning("Error during HQ-SAM ONNX inference: %s", e)
            return None


if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Run HQ-SAM ONNX inference demo.")
    parser.add_argument("--encoder", required=True, help="Path to HQ-SAM ONNX encoder.")
    parser.add_argument("--decoder", required=True, help="Path to HQ-SAM ONNX decoder.")
    parser.add_argument("--image", required=True, help="Path to input image.")
    cli_args = parser.parse_args()

    onnx_wrapper = ONNXInferenceWrapper(cli_args.encoder, cli_args.decoder)
    prompt = [{"type": "point", "data": [965, 351], "label": 1}]
    image_path = cli_args.image
    result_masks = onnx_wrapper.infer(image_path, prompt)
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    input_point = np.array([[965, 351]])
    input_label = np.array([1])
    polygon = onnx_wrapper.model.post_process(result_masks)
    print(polygon)

    show_points(input_point, input_label, plt.gca())
    show_mask(result_masks, plt.gca())
    plt.axis("off")
    plt.show()
