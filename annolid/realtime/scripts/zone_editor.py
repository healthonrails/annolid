from __future__ import annotations

import argparse
import copy
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from annolid.utils.atomic_io import atomic_write_text

# --- Configuration ---
CONFIG_FILE_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "events_config.yaml"
)
WINDOW_NAME = "Zone Editor"
INSTRUCTIONS = [
    "CONTROLS:",
    "  'n' - Start new zone",
    "  'd' - Finish current zone (check console for name prompt)",
    "  'c' - Clear last point of current zone",
    "  'r' - Reset all unsaved zones",
    "  's' - Save zones to config file",
    "  'q' - Quit without saving",
    "Left-Click: Add point to current zone",
]


class ZoneEditor:
    """
    An interactive OpenCV tool to draw polygonal zones on a video feed
    and save them atomically to a YAML configuration file.
    """

    def __init__(self, camera_index: int | str, config_path: Path):
        self.camera_index = camera_index
        self.config_path = Path(config_path).expanduser().resolve()

        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            self.cap.release()
            raise IOError(f"Cannot open camera {self.camera_index}")

        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        self.is_drawing = False
        self.current_polygon_pixels: list[tuple[int, int]] = []
        self.zones: list[dict] = []
        self.full_config: dict = {}

        self._load_zones()

    def _load_zones(self) -> None:
        """Loads existing zones from the YAML file to allow for editing/adding."""
        if self.config_path.exists():
            print(f"Loading existing configuration from {self.config_path}...")
            with open(self.config_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                self.full_config = dict(loaded) if isinstance(loaded, dict) else {}
            self.zones = copy.deepcopy(self.full_config.get("zones", []) or [])
            print(f"Loaded {len(self.zones)} existing zones.")
        else:
            print("No existing config file found. Starting fresh.")
            self.full_config = {"zones": [], "events": []}
            self.zones = []

    def _save_zones(self) -> None:
        """Atomically saves the current zones to the YAML file, preserving other keys."""
        print(f"Saving {len(self.zones)} zones to {self.config_path}...")
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.full_config["zones"] = copy.deepcopy(self.zones)
        serialized = yaml.safe_dump(
            self.full_config, sort_keys=False, default_flow_style=False
        )
        atomic_write_text(self.config_path, serialized)
        print("Save complete!")
        time.sleep(0.5)

    def reset_unsaved_zones(self) -> None:
        """Revert unsaved zone edits back to the last loaded/saved state."""
        self.is_drawing = False
        self.current_polygon_pixels = []
        self.zones = copy.deepcopy(self.full_config.get("zones", []) or [])

    def _pixel_to_normalized(self, point: tuple[int, int]) -> list[float]:
        """Converts (x, y) pixel coordinates to normalized [x, y] format."""
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("Frame dimensions are not available yet.")
        x, y = point
        norm_x = round(max(0.0, min(1.0, x / self.frame_width)), 4)
        norm_y = round(max(0.0, min(1.0, y / self.frame_height)), 4)
        return [norm_x, norm_y]

    def _normalized_to_pixel(self, norm_point: list[float]) -> tuple[int, int]:
        """Converts normalized [x, y] to pixel (x, y) format."""
        norm_x, norm_y = norm_point
        x = int(norm_x * self.frame_width)
        y = int(norm_y * self.frame_height)
        return (x, y)

    def _mouse_callback(self, event, x, y, flags, param) -> None:
        """Handles mouse clicks to add points to the current polygon."""
        _ = (flags, param)
        if event == cv2.EVENT_LBUTTONDOWN and self.is_drawing:
            self.current_polygon_pixels.append((int(x), int(y)))
            print(f"Added point: ({x}, {y})")

    def run(self) -> None:
        """Main loop to display the video feed and handle user input."""
        cv2.namedWindow(WINDOW_NAME)
        cv2.setMouseCallback(WINDOW_NAME, self._mouse_callback)

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    print("Error: Failed to grab frame.")
                    break

                frame_h, frame_w = frame.shape[:2]
                if frame_w > 0 and frame_h > 0:
                    self.frame_width = int(frame_w)
                    self.frame_height = int(frame_h)

                display_frame = frame.copy()

                for zone in self.zones:
                    poly = zone.get("polygon") or []
                    if not poly:
                        continue
                    pixel_points = np.array(
                        [self._normalized_to_pixel(p) for p in poly], np.int32
                    )
                    cv2.polylines(
                        display_frame,
                        [pixel_points],
                        isClosed=True,
                        color=(0, 255, 0),
                        thickness=2,
                    )
                    text_pos = pixel_points[0]
                    cv2.putText(
                        display_frame,
                        str(zone.get("name") or ""),
                        (int(text_pos[0]), max(15, int(text_pos[1]) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                if self.is_drawing and self.current_polygon_pixels:
                    for point in self.current_polygon_pixels:
                        cv2.circle(display_frame, point, 5, (0, 0, 255), -1)
                    if len(self.current_polygon_pixels) > 1:
                        pts = np.array(self.current_polygon_pixels, np.int32)
                        cv2.polylines(
                            display_frame,
                            [pts],
                            isClosed=False,
                            color=(0, 255, 255),
                            thickness=2,
                        )

                for i, line in enumerate(INSTRUCTIONS):
                    cv2.putText(
                        display_frame,
                        line,
                        (10, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                cv2.imshow(WINDOW_NAME, display_frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break
                elif key == ord("n"):
                    if not self.is_drawing:
                        self.is_drawing = True
                        self.current_polygon_pixels = []
                        print("\n--- Starting new zone. Click points on the image. ---")
                    else:
                        print("Already drawing a zone. Press 'd' to finish it first.")
                elif key == ord("d"):
                    if self.is_drawing and len(self.current_polygon_pixels) > 2:
                        self.is_drawing = False
                        print("\n--- Zone shape finished. ---")
                        zone_name = input(">>> Enter a name for this zone: ").strip()
                        if zone_name:
                            normalized_points = [
                                self._pixel_to_normalized(p)
                                for p in self.current_polygon_pixels
                            ]
                            self.zones.append(
                                {"name": zone_name, "polygon": normalized_points}
                            )
                            self.current_polygon_pixels = []
                            print(f"Zone '{zone_name}' added.")
                        else:
                            print("Invalid name. Zone not saved.")
                    elif self.is_drawing:
                        print("A zone must have at least 3 points.")
                elif key == ord("c"):
                    if self.is_drawing and self.current_polygon_pixels:
                        self.current_polygon_pixels.pop()
                        print("Removed last point.")
                elif key == ord("r"):
                    self.reset_unsaved_zones()
                    print("Reset all unsaved changes.")
                elif key == ord("s"):
                    self._save_zones()
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("Editor closed.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Zone Editor for Annolid")
    parser.add_argument(
        "--camera-index",
        type=str,
        default="0",
        help="Index of the camera or video path to use for the feed.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(CONFIG_FILE_PATH),
        help="Path to the events configuration YAML file.",
    )
    args = parser.parse_args()
    source: int | str = (
        int(args.camera_index) if args.camera_index.isdigit() else args.camera_index
    )

    editor = ZoneEditor(camera_index=source, config_path=Path(args.config))
    editor.run()


if __name__ == "__main__":
    main()
