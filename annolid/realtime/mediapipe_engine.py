import cv2
import numpy as np
from typing import Any, ClassVar, Dict, List, Optional
from dataclasses import dataclass, field
import urllib.parse
import urllib.request
import os
import subprocess
import sys
import importlib.util
import tempfile
from pathlib import Path

from annolid.utils.logger import logger
from annolid.utils.model_assets import model_downloads_dir


@dataclass
class MediaPipeResult:
    """Native MediaPipe result container for Annolid."""

    model_type: str  # 'pose', 'hands', 'face'
    landmarks: List[Any]  # Native landmark objects
    norm_landmarks: List[List[List[float]]]  # [ [ [x, y, z/vis], ... ], ... ]
    world_landmarks: Optional[List[Any]] = None
    segmentation_mask: Optional[np.ndarray] = None
    names: Dict[int, str] = field(default_factory=dict)
    orig_img: Optional[np.ndarray] = None
    distance_cm: Optional[float] = None  # Estimated distance to subject
    metadata: Dict[str, Any] = field(default_factory=dict)

    def plot(self, **kwargs) -> np.ndarray:
        """Draw detections on the original image and return the annotated frame."""
        if self.orig_img is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        annotated_frame = self.orig_img.copy()
        h, w = annotated_frame.shape[:2]

        # Try to use native drawing utils if available
        try:
            from mediapipe.tasks.python.vision import drawing_utils
            from mediapipe.tasks.python.vision import face_landmarker
            from mediapipe.tasks.python.vision import hand_landmarker
            from mediapipe.tasks.python.vision import pose_landmarker

            if self.model_type == "hands" and hasattr(self.landmarks, "hand_landmarks"):
                for hand_lms in self.landmarks.hand_landmarks:
                    drawing_utils.draw_landmarks(
                        annotated_frame,
                        hand_lms,
                        hand_landmarker.HandLandmarksConnections.HAND_CONNECTIONS,
                    )
            elif self.model_type == "face" and hasattr(
                self.landmarks, "face_landmarks"
            ):
                for face_lms in self.landmarks.face_landmarks:
                    drawing_utils.draw_landmarks(
                        annotated_frame,
                        face_lms,
                        face_landmarker.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
                    )

                    # Highlight Iris and eye contours
                    if len(face_lms) > 477:
                        # Landmarks for eyes and iris
                        # Right eye: 33+
                        RIGHT_EYE_CONTOUR = [
                            33,
                            7,
                            163,
                            144,
                            145,
                            153,
                            154,
                            155,
                            133,
                            173,
                            157,
                            158,
                            159,
                            160,
                            161,
                            246,
                        ]
                        # Left eye: 362+
                        LEFT_EYE_CONTOUR = [
                            362,
                            382,
                            381,
                            380,
                            374,
                            373,
                            390,
                            249,
                            263,
                            466,
                            388,
                            387,
                            386,
                            385,
                            384,
                            398,
                        ]
                        LEFT_IRIS = [468, 469, 470, 471, 472]
                        RIGHT_IRIS = [473, 474, 475, 476, 477]

                        def to_pixels(idx, _face_lms=face_lms):
                            lm = _face_lms[idx]
                            return (int(lm.x * w), int(lm.y * h))

                        # 1. Draw eye contours in red
                        for contour in [LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR]:
                            pts = np.array([to_pixels(i) for i in contour], np.int32)
                            cv2.polylines(
                                annotated_frame,
                                [pts],
                                True,
                                (0, 0, 255),
                                1,
                                cv2.LINE_AA,
                            )

                        # 2. Draw Iris blue circle and green dots
                        for iris_indices in [LEFT_IRIS, RIGHT_IRIS]:
                            center = to_pixels(iris_indices[0])

                            # Draw all key iris points (center, top, bottom, left, right) as green dots
                            for idx in iris_indices:
                                cv2.circle(
                                    annotated_frame, to_pixels(idx), 2, (0, 255, 0), -1
                                )

                            # Draw iris boundary as a blue circle centered at the pupil
                            iris_pts = [to_pixels(i) for i in iris_indices[1:]]
                            if iris_pts:
                                # Average distance from center to boundary points for radius
                                radius = np.mean(
                                    [
                                        np.linalg.norm(np.array(pt) - np.array(center))
                                        for pt in iris_pts
                                    ]
                                )
                                cv2.circle(
                                    annotated_frame,
                                    center,
                                    int(radius),
                                    (255, 0, 0),
                                    1,
                                    cv2.LINE_AA,
                                )

                        if self.distance_cm:
                            text = f"Dist: {self.distance_cm:.1f} cm"
                            cv2.putText(
                                annotated_frame,
                                text,
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2,
                            )
            elif self.model_type == "pose" and hasattr(
                self.landmarks, "pose_landmarks"
            ):
                pose_connections_cls = getattr(
                    pose_landmarker, "PoseLandmarksConnections", None
                )
                pose_connections = (
                    getattr(pose_connections_cls, "POSE_CONNECTIONS", None)
                    if pose_connections_cls is not None
                    else None
                )
                if pose_connections is None:
                    pose_connections = getattr(
                        getattr(pose_landmarker, "PoseLandmarker", None),
                        "POSE_CONNECTIONS",
                        None,
                    )
                if pose_connections is not None:
                    for pose_lms in self.landmarks.pose_landmarks:
                        drawing_utils.draw_landmarks(
                            annotated_frame,
                            pose_lms,
                            pose_connections,
                        )
                else:
                    self._fallback_plot(annotated_frame, h, w)
            else:
                self._fallback_plot(annotated_frame, h, w)
        except Exception as e:
            logger.debug(f"Native drawing failed, using fallback: {e}")
            self._fallback_plot(annotated_frame, h, w)

        return annotated_frame

    def _fallback_plot(self, annotated_frame, h, w):
        for obj_norm_lms in self.norm_landmarks:
            # Draw landmarks
            for pt in obj_norm_lms:
                x, y = int(pt[0] * w), int(pt[1] * h)
                vis = pt[2] if len(pt) > 2 and pt[2] is not None else 1.0
                if vis > 0.3:
                    cv2.circle(annotated_frame, (x, y), 2, (0, 255, 0), -1)

            # Draw bounding box
            if obj_norm_lms:
                xs = [p[0] for p in obj_norm_lms]
                ys = [p[1] for p in obj_norm_lms]
                x1, y1 = int(min(xs) * w), int(min(ys) * h)
                x2, y2 = int(max(xs) * w), int(max(ys) * h)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 1)

                label = self.names.get(0, self.model_type)
                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1,
                )


class MediaPipeEngine:
    """
    Inference engine using MediaPipe Tasks API.
    Provides native MediaPipe results to the perception pipeline.
    """

    MODEL_URLS: ClassVar[Dict[str, str]] = {
        "mediapipe_pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
        "mediapipe_hands": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "mediapipe_face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    }

    @classmethod
    def _normalize_model_identifier(cls, model_identifier: str) -> str:
        raw = str(model_identifier or "mediapipe_pose").strip().lower()
        if "hand" in raw:
            return "mediapipe_hands"
        if "face" in raw:
            return "mediapipe_face"
        return "mediapipe_pose"

    @staticmethod
    def _normalize_confidence(confidence_threshold: Optional[float]) -> float:
        if confidence_threshold is None:
            return 0.5
        return max(0.0, min(1.0, float(confidence_threshold)))

    def __init__(
        self,
        model_identifier: str = "mediapipe_pose",
        confidence_threshold: float = 0.5,
    ):
        # Lazy import MediaPipe
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            self.mp = mp
            self.python = python
            self.vision = vision
        except ImportError as exc:
            raise ImportError(
                "MediaPipe is not installed. Please install it with 'pip install mediapipe' "
                "or use the MediaPipeEngine.install() helper."
            ) from exc

        self.model_identifier = self._normalize_model_identifier(model_identifier)
        self.confidence_threshold = self._normalize_confidence(confidence_threshold)
        self.model_path = self._ensure_model_exists()
        self.detector = None
        self._init_detector(self.confidence_threshold)

    def _init_detector(self, confidence_threshold: float) -> None:
        conf = self._normalize_confidence(confidence_threshold)
        self.confidence_threshold = conf
        base_options = self._build_base_options()

        if "hands" in self.model_identifier:
            options = self.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=self.vision.RunningMode.IMAGE,
                num_hands=2,
                min_hand_detection_confidence=conf,
                min_hand_presence_confidence=conf,
            )
            self.detector = self.vision.HandLandmarker.create_from_options(options)
            self.names = {0: "hand"}
            self.landmark_names = [f"hand_{i}" for i in range(21)]
            self.type = "hands"
        elif "face" in self.model_identifier:
            options = self.vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=self.vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=conf,
            )
            self.detector = self.vision.FaceLandmarker.create_from_options(options)
            self.names = {0: "face"}
            self.landmark_names = [f"face_{i}" for i in range(478)]
            self.type = "face"
        else:
            options = self.vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=self.vision.RunningMode.IMAGE,
                output_segmentation_masks=True,
                min_pose_detection_confidence=conf,
            )
            self.detector = self.vision.PoseLandmarker.create_from_options(options)
            self.names = {0: "person"}
            self.landmark_names = [f"pose_{i}" for i in range(33)]
            self.type = "pose"

    def _build_base_options(self):
        """Build BaseOptions and prefer CPU delegate for headless compatibility."""
        kwargs = {"model_asset_path": str(self.model_path)}
        try:
            delegate_enum = getattr(self.python.BaseOptions, "Delegate", None)
            cpu_delegate = (
                getattr(delegate_enum, "CPU", None)
                if delegate_enum is not None
                else None
            )
            if cpu_delegate is not None:
                kwargs["delegate"] = cpu_delegate
        except (AttributeError, TypeError, RuntimeError):
            # Fall back to default options if delegate enum is unavailable.
            logger.debug(
                "MediaPipe CPU delegate enum unavailable; using default options",
                exc_info=True,
            )
        return self.python.BaseOptions(**kwargs)

    @staticmethod
    def is_installed() -> bool:
        """Check if MediaPipe is installed."""
        return importlib.util.find_spec("mediapipe") is not None

    @staticmethod
    def install(timeout_sec: float = 180.0):
        """Install MediaPipe using pip with a bounded subprocess timeout."""
        logger.info("Attempting to install MediaPipe...")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "mediapipe"],
                timeout=max(10.0, float(timeout_sec)),
            )
            logger.info("MediaPipe installed successfully.")
            return True
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.error(f"Failed to install MediaPipe: {e}")
            return False

    @staticmethod
    def _resolve_writable_models_dir(bundled_dir: Path) -> Path:
        try:
            bundled_dir.mkdir(parents=True, exist_ok=True)
            if os.access(bundled_dir, os.W_OK):
                return bundled_dir
        except OSError:
            pass
        fallback_dir = model_downloads_dir() / "mediapipe"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir

    def _ensure_model_exists(self) -> Path:
        """Return an existing .task model or download atomically to a writable cache."""
        normalized_id = self._normalize_model_identifier(
            getattr(self, "model_identifier", "mediapipe_pose")
        )
        self.model_identifier = normalized_id
        if normalized_id == "mediapipe_hands":
            model_name = "hand_landmarker.task"
        elif normalized_id == "mediapipe_face":
            model_name = "face_landmarker.task"
        else:
            model_name = "pose_landmarker_heavy.task"

        bundled_dir = Path(__file__).parent / "models"
        bundled_path = bundled_dir / model_name
        if bundled_path.is_file():
            return bundled_path

        cache_dir = self._resolve_writable_models_dir(bundled_dir)
        local_path = cache_dir / model_name

        if not local_path.is_file():
            from annolid.utils.safe_http import build_http_request, safe_urlopen

            url = self.MODEL_URLS[normalized_id]
            req = build_http_request(
                url,
                headers={"User-Agent": "Annolid-MediaPipe/1.0"},
                allowed_schemes=("https",),
                allow_private=False,
                allow_loopback=False,
            )
            logger.info("Downloading MediaPipe model from %s to %s", url, local_path)
            max_download_bytes = 256 * 1024 * 1024
            tmp_path: Optional[Path] = None
            try:
                with tempfile.NamedTemporaryFile(
                    dir=cache_dir,
                    prefix=f".{model_name}.",
                    suffix=".part",
                    delete=False,
                ) as out_fh:
                    tmp_path = Path(out_fh.name)
                    downloaded = 0
                    with safe_urlopen(
                        req,
                        timeout=120.0,
                        allowed_schemes=("https",),
                        allow_private=False,
                        allow_loopback=False,
                        urlopen_func=urllib.request.urlopen,
                    ) as resp:
                        while True:
                            chunk = resp.read(1024 * 1024)
                            if not chunk:
                                break
                            downloaded += len(chunk)
                            if downloaded > max_download_bytes:
                                raise ValueError(
                                    f"MediaPipe model download exceeded {max_download_bytes} bytes limit."
                                )
                            out_fh.write(chunk)
                os.replace(tmp_path, local_path)
                tmp_path = None
            finally:
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)

        return local_path

    def _maybe_update_confidence(self, conf: Optional[float]) -> None:
        if conf is None:
            return
        new_conf = self._normalize_confidence(conf)
        current_conf = getattr(self, "confidence_threshold", 0.5)
        if abs(new_conf - float(current_conf)) <= 1e-6:
            return
        self.confidence_threshold = new_conf
        if (
            hasattr(self, "vision")
            and hasattr(self, "python")
            and hasattr(self, "model_path")
        ):
            self.close()
            self._init_detector(new_conf)

    def __call__(self, frame: np.ndarray, **kwargs) -> List[MediaPipeResult]:
        req_conf = kwargs.get("conf", kwargs.get("confidence_threshold"))
        if req_conf is not None:
            self._maybe_update_confidence(float(req_conf))
        return self.process(frame)

    def process(self, frame: np.ndarray) -> List[MediaPipeResult]:
        """Process a BGR frame and return a MediaPipeResult."""
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=image_rgb)

        results = self.detector.detect(mp_image)

        norm_landmarks = []
        mask = None
        distance_cm = None
        metadata: Dict[str, Any] = {}

        if self.type == "hands" and results.hand_landmarks:
            metadata_hands = {"hands": []}
            for i, hand_landmarks in enumerate(results.hand_landmarks):
                hand_info = {
                    "index": i,
                    "landmarks": [
                        [lm.x, lm.y, getattr(lm, "presence", 1.0)]
                        for lm in hand_landmarks
                    ],
                }

                # Get handedness
                if (
                    hasattr(results, "handedness")
                    and results.handedness
                    and i < len(results.handedness)
                    and results.handedness[i]
                ):
                    hand_info["label"] = results.handedness[i][
                        0
                    ].category_name  # "Left" or "Right"
                    hand_info["score"] = results.handedness[i][0].score

                # Basic gesture: Pinch (Thumb tip 4 to Index tip 8)
                if len(hand_landmarks) > 8:
                    p4 = hand_landmarks[4]
                    p8 = hand_landmarks[8]
                    dist = np.sqrt(
                        (p4.x - p8.x) ** 2 + (p4.y - p8.y) ** 2 + (p4.z - p8.z) ** 2
                    )
                    # Threshold for pinch can be around 0.05 normalized distance
                    hand_info["pinch_score"] = float(dist)
                    hand_info["is_pinching"] = bool(dist < 0.05)

                metadata_hands["hands"].append(hand_info)

                # Keep backward compatibility with norm_landmarks
                norm_landmarks.append(hand_info["landmarks"])

            metadata = metadata_hands
        elif self.type == "face" and results.face_landmarks:
            faces_meta: List[Dict[str, Any]] = []
            for face_idx, face_landmarks in enumerate(results.face_landmarks):
                face_lms_norm = [[lm.x, lm.y, 1.0] for lm in face_landmarks]
                norm_landmarks.append(face_lms_norm)

                face_info: Dict[str, Any] = {
                    "index": face_idx,
                    "distance_cm": None,
                }

                # Iris depth estimation
                # Indices: 468-472 (left), 473-477 (right)
                if len(face_landmarks) > 477:
                    try:
                        h, w = frame.shape[:2]

                        # Calculate iris diameter in pixels (average of both eyes)
                        def get_diameter(
                            p1_idx,
                            p3_idx,
                            p2_idx,
                            p4_idx,
                            _lms=face_landmarks,
                            _w=w,
                            _h=h,
                        ):
                            # Horizontal diameter
                            dx = (_lms[p1_idx].x - _lms[p3_idx].x) * _w
                            dy = (_lms[p1_idx].y - _lms[p3_idx].y) * _h
                            d1 = np.sqrt(dx**2 + dy**2)
                            # Vertical diameter
                            dx2 = (_lms[p2_idx].x - _lms[p4_idx].x) * _w
                            dy2 = (_lms[p2_idx].y - _lms[p4_idx].y) * _h
                            d2 = np.sqrt(dx2**2 + dy2**2)
                            return (d1 + d2) / 2.0

                        # Left iris: 469, 471 (horiz), 470, 472 (vert)
                        d_left = get_diameter(469, 471, 470, 472)
                        # Right iris: 474, 476 (horiz), 475, 477 (vert)
                        d_right = get_diameter(474, 476, 475, 477)

                        diameters = [d for d in [d_left, d_right] if d > 0]
                        if diameters:
                            avg_diameter_px = sum(diameters) / len(diameters)

                            # Focal length approximation (f_px = image_width * 0.75)
                            focal_length_px = w * 0.75
                            # Average human iris is 11.7mm
                            real_iris_diameter_mm = 11.7

                            # Distance D = (F * RealSize) / PixelSize
                            distance_mm = (
                                focal_length_px * real_iris_diameter_mm
                            ) / avg_diameter_px
                            face_distance_cm = float(distance_mm / 10.0)
                            face_info["distance_cm"] = face_distance_cm
                            if distance_cm is None:
                                distance_cm = face_distance_cm

                            # Gaze estimation
                            def get_gaze(
                                eye_indices, iris_center_idx, _lms=face_landmarks
                            ):
                                eye_pts = np.array(
                                    [(_lms[i].x, _lms[i].y) for i in eye_indices]
                                )
                                eye_center = np.mean(eye_pts, axis=0)
                                iris_center = np.array(
                                    [
                                        _lms[iris_center_idx].x,
                                        _lms[iris_center_idx].y,
                                    ]
                                )
                                width = np.max(eye_pts[:, 0]) - np.min(eye_pts[:, 0])
                                height = np.max(eye_pts[:, 1]) - np.min(eye_pts[:, 1])
                                gaze_x = (
                                    (iris_center[0] - eye_center[0]) / (width / 2.0)
                                    if width > 0
                                    else 0
                                )
                                gaze_y = (
                                    (iris_center[1] - eye_center[1]) / (height / 2.0)
                                    if height > 0
                                    else 0
                                )
                                return [float(gaze_x), float(gaze_y)]

                            # Indices for eye contours (same as in plot)
                            RIGHT_EYE = [
                                33,
                                7,
                                163,
                                144,
                                145,
                                153,
                                154,
                                155,
                                133,
                                173,
                                157,
                                158,
                                159,
                                160,
                                161,
                                246,
                            ]
                            LEFT_EYE = [
                                362,
                                382,
                                381,
                                380,
                                374,
                                373,
                                390,
                                249,
                                263,
                                466,
                                388,
                                387,
                                386,
                                385,
                                384,
                                398,
                            ]

                            gaze_right = get_gaze(RIGHT_EYE, 473)
                            gaze_left = get_gaze(LEFT_EYE, 468)
                            gaze_avg = [
                                (gaze_left[0] + gaze_right[0]) / 2.0,
                                (gaze_left[1] + gaze_right[1]) / 2.0,
                            ]

                            face_info["gaze_left"] = gaze_left
                            face_info["gaze_right"] = gaze_right
                            face_info["gaze_avg"] = gaze_avg
                            if "gaze_avg" not in metadata:
                                metadata["gaze_left"] = gaze_left
                                metadata["gaze_right"] = gaze_right
                                metadata["gaze_avg"] = gaze_avg
                    except Exception as e:
                        logger.debug(f"Iris depth/gaze estimation error: {e}")

                faces_meta.append(face_info)

            metadata["faces"] = faces_meta
            metadata["distances_cm"] = [f.get("distance_cm") for f in faces_meta]

        elif self.type == "pose" and results.pose_landmarks:
            for pose_landmarks in results.pose_landmarks:
                norm_landmarks.append(
                    [
                        [lm.x, lm.y, getattr(lm, "presence", lm.visibility)]
                        for lm in pose_landmarks
                    ]
                )
            if results.segmentation_masks:
                mask = results.segmentation_masks[0].numpy_view().copy()

        res = MediaPipeResult(
            model_type=self.type,
            landmarks=results,
            norm_landmarks=norm_landmarks,
            segmentation_mask=mask,
            names=self.names,
            orig_img=frame,
            distance_cm=distance_cm,
            metadata=metadata,
        )
        return [res]

    def close(self):
        """Release MediaPipe resources."""
        if hasattr(self, "detector") and self.detector:
            try:
                self.detector.close()
            except Exception as e:
                logger.debug(f"Error closing MediaPipe detector: {e}")
            finally:
                self.detector = None
