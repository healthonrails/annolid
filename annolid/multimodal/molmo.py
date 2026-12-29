from __future__ import annotations

import os
from typing import Optional

from PIL import Image

from annolid.annotation.keypoints import save_labels
from annolid.utils.devices import resolve_device_str
from annolid.utils.files import construct_filename

# Define constants
MODEL_NAME = "allenai/Molmo-7B-D-0924"
DEVICE: Optional[str] = None

# Cache the model and processor outside the function
processor = None
model = None


def _resolve_device() -> str:
    global DEVICE
    if DEVICE is not None:
        return DEVICE
    DEVICE = resolve_device_str(allow_mps=False)
    return DEVICE


def save_caption(
    filename,
    frame_shape,
    caption="",
):
    """
    Saves a caption to a JSON file in LabelMe format with basic metadata.

    Args:
        filename (str): The name of the output JSON file.
        frame_shape (tuple): The shape of the frame (height, width, channels).
        caption (str): The caption to include in the JSON file.
    """
    height, width, _ = frame_shape
    parent_dir = os.path.dirname(filename)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    image_path = os.path.splitext(filename)[0] + ".png"
    label_list = []

    # Save all the labels into a LabelMe format JSON
    save_labels(
        filename=filename,
        imagePath=image_path,
        label_list=label_list,
        height=height,
        width=width,
        save_image_to_json=False,
        caption=caption,
    )

    return label_list


def load_model_and_processor():
    global processor, model  # Use global keyword to modify global variables
    from transformers import AutoModelForCausalLM, AutoProcessor

    device = _resolve_device()
    device_map = "auto" if device == "cpu" else {"": device}
    if processor is None:
        processor = AutoProcessor.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            device_map=device_map,
        )
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
            device_map=device_map,
        )
        model.eval()


# Function to describe an image


def describe_image(image, max_new_tokens=200):
    import torch
    from transformers import GenerationConfig

    load_model_and_processor()  # Ensure model and processor are loaded
    target_device = getattr(model, "device", None) or _resolve_device()
    # Use the correct .process method (not direct call) and ensure correct device placement:
    inputs = processor.process(
        images=[image],
        text="Analyze and describe the mouse’s actions, posture, and interactions in this image, detailing any observable behaviors, body language, and interactions with its surroundings.",
    )
    # Move to device *after* processing
    inputs = {k: v.to(target_device).unsqueeze(0) for k, v in inputs.items()}

    with torch.inference_mode():
        output = model.generate_from_batch(
            inputs,
            generation_config=GenerationConfig(
                max_new_tokens=max_new_tokens, stop_strings="<|endoftext|>"
            ),
            tokenizer=processor.tokenizer,
        )  # Use generate_from_batch

    # Get generated tokens
    generated_tokens = output[0, inputs["input_ids"].size(1) :]
    generated_text = processor.tokenizer.decode(
        generated_tokens, skip_special_tokens=True
    )  # Decode using tokenizer
    return generated_text


# Main function to process video frames and describe each


def process_video(video_path, sample_rate=1):  # Reduced default sample rate for testing
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        print(f"Error opening video: unable to read {video_path}.")
        return []

    descriptions = []
    video_dir = os.path.splitext(video_path)[0]
    os.makedirs(video_dir, exist_ok=True)

    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if sample_rate > 1 and (frame_index % sample_rate) != 0:
                frame_index += 1
                continue

            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_shape = frame_rgb.shape
                filename = construct_filename(
                    video_dir, frame_index, extension=".json", padding=9
                )
                pil_image = Image.fromarray(frame_rgb)
                description = describe_image(pil_image)
                save_caption(filename, frame_shape, description)
                descriptions.append((frame_index, description))
                print(f"Frame {frame_index}: {description}")

            except (
                Exception
            ) as e:  # Catch errors during processing, continue to next frame
                print(f"Error processing frame {frame_index}: {e}")

            frame_index += 1
    finally:
        cap.release()
    return descriptions


if __name__ == "__main__":
    video_path = "mouse.mp4"  # Replace with your video path
    descriptions = process_video(video_path)
    print(descriptions)
