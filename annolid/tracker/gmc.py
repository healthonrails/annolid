"""Global Motion Compensation (GMC) camera-warp estimator for multi-object tracking.

Supports sparse Lucas-Kanade optical flow (``"sparseOptFlow"``), ORB/SIFT
feature matching (``"orb"`` / ``"sift"``), Enhanced Correlation Coefficient
alignment (``"ecc"``), precomputed MOTChallenge warp files (``"file"`` /
``"files"``), and pass-through identity mode (``"none"``).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, IO

import cv2
import numpy as np

__all__ = ["GMC"]

logger = logging.getLogger(__name__)

_SEQUENCE_DETECTOR_SUFFIXES: tuple[str, ...] = ("-FRCNN", "-DPM", "-SDP")


class GMC:
    """Estimate frame-to-frame 2x3 affine camera motion warps."""

    def __init__(
        self,
        method: str = "sparseOptFlow",
        downscale: int = 2,
        verbose: Any = None,
    ) -> None:
        raw_method = str(method)
        self.downscale = max(1, int(downscale))
        self.gmcFile: IO[str] | None = None

        if raw_method == "orb":
            self.method = "orb"
            self.detector = cv2.FastFeatureDetector_create(20)
            self.extractor = cv2.ORB_create()
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        elif raw_method == "sift":
            self.method = "sift"
            self.detector = cv2.SIFT_create(
                nOctaveLayers=3, contrastThreshold=0.02, edgeThreshold=20
            )
            self.extractor = self.detector
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        elif raw_method == "ecc":
            self.method = "ecc"
            self.warp_mode = cv2.MOTION_EUCLIDEAN
            self.criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                5000,
                1e-6,
            )
        elif raw_method == "sparseOptFlow":
            self.method = "sparseOptFlow"
            self.feature_params: dict[str, Any] = {
                "maxCorners": 1000,
                "qualityLevel": 0.01,
                "minDistance": 1,
                "blockSize": 3,
                "useHarrisDetector": False,
                "k": 0.04,
            }
        elif raw_method in {"file", "files"}:
            self.method = "file"
            self.gmcFile = self._open_gmc_file(verbose)
        elif raw_method in {"none", "None"}:
            self.method = "none"
        else:
            raise ValueError(f"Unknown CMC method: {method}")

        self.prevFrame: np.ndarray | None = None
        self.prevKeyPoints: Any = None
        self.prevDescriptors: np.ndarray | None = None
        self.initializedFirstFrame: bool = False

    @staticmethod
    def _open_gmc_file(verbose: Any) -> IO[str]:
        if verbose is None or len(verbose) < 2 or not verbose[0]:
            raise ValueError(
                "GMC method='file' requires verbose=(sequence_name, ablation)."
            )
        seq_name = str(verbose[0]).strip()
        if not seq_name or "/" in seq_name or "\\" in seq_name or ".." in seq_name:
            raise ValueError(f"Unsafe GMC sequence name: {verbose[0]!r}")
        ablation = bool(verbose[1])
        file_dir = Path(
            "tracker/GMC_files/MOT17_ablation"
            if ablation
            else "tracker/GMC_files/MOTChallenge"
        )
        for suffix in _SEQUENCE_DETECTOR_SUFFIXES:
            if seq_name.endswith(suffix):
                seq_name = seq_name[: -len(suffix)]
                break
        gmc_path = file_dir / f"GMC-{seq_name}.txt"
        return gmc_path.open("r", encoding="utf-8")

    def close(self) -> None:
        """Close any opened precomputed GMC file handle."""
        fh = getattr(self, "gmcFile", None)
        self.gmcFile = None
        if fh is not None:
            try:
                fh.close()
            except OSError:
                logger.debug("Failed closing GMC file handle", exc_info=True)

    def __enter__(self) -> GMC:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _prepare_gray_frame(
        self,
        raw_frame: np.ndarray,
        *,
        blur: bool = False,
    ) -> tuple[np.ndarray, int, int, float, float]:
        """Convert 2D/BGR/BGRA (any dtype) to uint8 grayscale with configured downscaling."""
        from annolid.motion.optical_flow import to_uint8_grayscale

        frame = to_uint8_grayscale(raw_frame)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        if self.downscale > 1 and height > 0 and width > 0:
            scaled_w = max(1, width // self.downscale)
            scaled_h = max(1, height // self.downscale)
            if blur:
                frame = cv2.GaussianBlur(frame, (3, 3), 1.5)
            frame = cv2.resize(
                frame, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA
            )
            return (
                frame,
                scaled_w,
                scaled_h,
                float(width) / float(scaled_w),
                float(height) / float(scaled_h),
            )
        return frame, width, height, 1.0, 1.0

    def _build_background_mask(
        self,
        height: int,
        width: int,
        detections: Any,
        *,
        scale_x: float | None = None,
        scale_y: float | None = None,
    ) -> np.ndarray:
        """Create a mask covering the interior background while excluding detections."""
        mask = np.zeros((height, width), dtype=np.uint8)
        y0, y1 = int(0.02 * height), max(int(0.02 * height) + 1, int(0.98 * height))
        x0, x1 = int(0.02 * width), max(int(0.02 * width) + 1, int(0.98 * width))
        mask[y0:y1, x0:x1] = 255

        sx = float(scale_x) if (scale_x and scale_x > 0) else float(self.downscale)
        sy = float(scale_y) if (scale_y and scale_y > 0) else float(self.downscale)
        if detections is not None:
            for det in detections:
                coords = np.asarray(det[:4], dtype=np.float64)
                if not np.all(np.isfinite(coords)):
                    continue
                dx0 = int(np.clip(coords[0] / sx, 0, width))
                dy0 = int(np.clip(coords[1] / sy, 0, height))
                dx1 = int(np.clip(coords[2] / sx, 0, width))
                dy1 = int(np.clip(coords[3] / sy, 0, height))
                if dx1 > dx0 and dy1 > dy0:
                    mask[dy0:dy1, dx0:dx1] = 0
        return mask

    def _estimate_partial_affine(
        self,
        prev_points: np.ndarray,
        curr_points: np.ndarray,
        *,
        method_label: str,
        scale_x: float | None = None,
        scale_y: float | None = None,
    ) -> np.ndarray:
        """Fit a rigid 2x3 affine warp via RANSAC and rescale translation for downscale."""
        warp = np.eye(2, 3, dtype=np.float64)
        if prev_points.shape[0] > 4 and prev_points.shape[0] == curr_points.shape[0]:
            finite = np.all(np.isfinite(prev_points), axis=1) & np.all(
                np.isfinite(curr_points), axis=1
            )
            prev_pts = prev_points[finite]
            curr_pts = curr_points[finite]
            if prev_pts.shape[0] <= 4:
                logger.warning(
                    "GMC %s found too few finite matching points.", method_label
                )
                return warp
            estimated, _inliers = cv2.estimateAffinePartial2D(
                prev_pts, curr_pts, cv2.RANSAC
            )
            if estimated is not None:
                cand = np.asarray(estimated, dtype=np.float64)
                if np.all(np.isfinite(cand)):
                    sx = (
                        float(scale_x)
                        if (scale_x and scale_x > 0)
                        else float(self.downscale)
                    )
                    sy = (
                        float(scale_y)
                        if (scale_y and scale_y > 0)
                        else float(self.downscale)
                    )
                    if sx != 1.0 or sy != 1.0:
                        cand[0, 2] *= sx
                        cand[1, 2] *= sy
                    warp = cand
        else:
            logger.warning("GMC %s found too few matching points.", method_label)
        return warp

    def _update_prev_state(
        self,
        frame: np.ndarray,
        *,
        keypoints: Any = None,
        descriptors: np.ndarray | None = None,
    ) -> None:
        self.prevFrame = frame.copy()
        self.prevKeyPoints = (
            list(keypoints)
            if isinstance(keypoints, (list, tuple))
            else (keypoints.copy() if isinstance(keypoints, np.ndarray) else keypoints)
        )
        self.prevDescriptors = (
            descriptors.copy() if isinstance(descriptors, np.ndarray) else descriptors
        )
        self.initializedFirstFrame = True

    def apply(self, raw_frame: np.ndarray, detections: Any = None) -> np.ndarray:
        """Estimate the 2x3 affine camera motion matrix for ``raw_frame``."""
        if self.method in {"orb", "sift"}:
            return self.applyFeatures(raw_frame, detections)
        if self.method == "ecc":
            return self.applyEcc(raw_frame, detections)
        if self.method == "sparseOptFlow":
            return self.applySparseOptFlow(raw_frame, detections)
        if self.method == "file":
            return self.applyFile(raw_frame, detections)
        if self.method == "none":
            return np.eye(2, 3, dtype=np.float64)
        raise ValueError(f"Invalid method selected: {self.method}")

    def applyEcc(self, raw_frame: np.ndarray, detections: Any = None) -> np.ndarray:
        """Estimate frame-to-frame motion via Enhanced Correlation Coefficient (ECC)."""
        frame, width, height, scale_x, scale_y = self._prepare_gray_frame(
            raw_frame, blur=True
        )
        warp_f32 = np.eye(2, 3, dtype=np.float32)

        if not self.initializedFirstFrame or (
            self.prevFrame is not None and self.prevFrame.shape != frame.shape
        ):
            self._update_prev_state(frame)
            return np.eye(2, 3, dtype=np.float64)

        input_mask = (
            self._build_background_mask(
                height, width, detections, scale_x=scale_x, scale_y=scale_y
            )
            if detections is not None
            else None
        )
        try:
            _cc, warp_f32 = cv2.findTransformECC(
                self.prevFrame,
                frame,
                warp_f32,
                self.warp_mode,
                self.criteria,
                input_mask,
                1,
            )
            warp = np.asarray(warp_f32, dtype=np.float64)
            if not np.all(np.isfinite(warp)):
                warp = np.eye(2, 3, dtype=np.float64)
            elif scale_x != 1.0 or scale_y != 1.0:
                warp[0, 2] *= scale_x
                warp[1, 2] *= scale_y
        except cv2.error:
            logger.warning(
                "ECC findTransformECC failed; falling back to identity warp."
            )
            warp = np.eye(2, 3, dtype=np.float64)

        self._update_prev_state(frame)
        return warp

    def applyFeatures(
        self, raw_frame: np.ndarray, detections: Any = None
    ) -> np.ndarray:
        """Estimate rigid affine motion from matched ORB/SIFT keypoints with RANSAC."""
        frame, width, height, scale_x, scale_y = self._prepare_gray_frame(raw_frame)
        warp = np.eye(2, 3, dtype=np.float64)

        mask = self._build_background_mask(
            height, width, detections, scale_x=scale_x, scale_y=scale_y
        )
        if self.detector is self.extractor and hasattr(
            self.detector, "detectAndCompute"
        ):
            keypoints, descriptors = self.detector.detectAndCompute(frame, mask)
        else:
            keypoints = self.detector.detect(frame, mask)
            keypoints, descriptors = self.extractor.compute(frame, keypoints)

        if not self.initializedFirstFrame:
            self._update_prev_state(frame, keypoints=keypoints, descriptors=descriptors)
            return warp

        if (
            self.prevDescriptors is None
            or descriptors is None
            or not self.prevKeyPoints
            or not keypoints
            or len(self.prevDescriptors) < 2
            or len(descriptors) < 2
        ):
            self._update_prev_state(frame, keypoints=keypoints, descriptors=descriptors)
            return warp

        knn_matches = self.matcher.knnMatch(self.prevDescriptors, descriptors, 2)
        if not knn_matches:
            self._update_prev_state(frame, keypoints=keypoints, descriptors=descriptors)
            return warp

        max_dx = 0.25 * width
        max_dy = 0.25 * height
        candidate_matches = []
        displacements = []
        for match_pair in knn_matches:
            if len(match_pair) < 2:
                continue
            best, second = match_pair
            if best.distance < 0.9 * second.distance:
                prev_pt = self.prevKeyPoints[best.queryIdx].pt
                curr_pt = keypoints[best.trainIdx].pt
                dx = prev_pt[0] - curr_pt[0]
                dy = prev_pt[1] - curr_pt[1]
                if abs(dx) < max_dx and abs(dy) < max_dy:
                    displacements.append((dx, dy))
                    candidate_matches.append(best)

        if candidate_matches:
            disp_arr = np.asarray(displacements, dtype=np.float64)
            mean_disp = np.mean(disp_arr, axis=0)
            std_disp = np.std(disp_arr, axis=0)
            inlier_mask = np.all(np.abs(disp_arr - mean_disp) <= 2.5 * std_disp, axis=1)

            prev_points = np.asarray(
                [
                    self.prevKeyPoints[m.queryIdx].pt
                    for m, keep in zip(candidate_matches, inlier_mask)
                    if keep
                ],
                dtype=np.float64,
            )
            curr_points = np.asarray(
                [
                    keypoints[m.trainIdx].pt
                    for m, keep in zip(candidate_matches, inlier_mask)
                    if keep
                ],
                dtype=np.float64,
            )
            warp = self._estimate_partial_affine(
                prev_points,
                curr_points,
                method_label="feature matching",
                scale_x=scale_x,
                scale_y=scale_y,
            )

        self._update_prev_state(frame, keypoints=keypoints, descriptors=descriptors)
        return warp

    # Backward-compatible alias for the original upstream BoT-SORT typo.
    applyFeaures = applyFeatures

    def applySparseOptFlow(
        self, raw_frame: np.ndarray, detections: Any = None
    ) -> np.ndarray:
        """Estimate rigid affine motion via sparse Lucas-Kanade optical flow."""
        frame, width, height, scale_x, scale_y = self._prepare_gray_frame(raw_frame)
        warp = np.eye(2, 3, dtype=np.float64)

        bg_mask = (
            self._build_background_mask(
                height, width, detections, scale_x=scale_x, scale_y=scale_y
            )
            if detections is not None
            else None
        )
        keypoints = cv2.goodFeaturesToTrack(frame, mask=bg_mask, **self.feature_params)
        if not self.initializedFirstFrame or (
            self.prevFrame is not None and self.prevFrame.shape != frame.shape
        ):
            self._update_prev_state(frame, keypoints=keypoints)
            return warp

        if self.prevKeyPoints is None or len(self.prevKeyPoints) == 0:
            self._update_prev_state(frame, keypoints=keypoints)
            return warp

        matched_keypoints, status, _err = cv2.calcOpticalFlowPyrLK(
            self.prevFrame, frame, self.prevKeyPoints, None
        )
        if matched_keypoints is None or status is None:
            self._update_prev_state(frame, keypoints=keypoints)
            return warp

        valid = status.reshape(-1).astype(bool)
        prev_pts_all = np.asarray(self.prevKeyPoints, dtype=np.float64).reshape(-1, 2)
        curr_pts_all = np.asarray(matched_keypoints, dtype=np.float64).reshape(-1, 2)
        valid &= np.all(np.isfinite(prev_pts_all), axis=1) & np.all(
            np.isfinite(curr_pts_all), axis=1
        )
        prev_points = prev_pts_all[valid]
        curr_points = curr_pts_all[valid]
        warp = self._estimate_partial_affine(
            prev_points,
            curr_points,
            method_label="sparse optical flow",
            scale_x=scale_x,
            scale_y=scale_y,
        )

        self._update_prev_state(frame, keypoints=keypoints)
        return warp

    def applyFile(self, raw_frame: np.ndarray, detections: Any = None) -> np.ndarray:
        """Read the next precomputed 2x3 affine matrix from ``self.gmcFile``."""
        del raw_frame, detections
        warp = np.eye(2, 3, dtype=np.float64)
        if self.gmcFile is None:
            logger.warning("GMC file is not open; returning identity warp.")
            return warp

        line = self.gmcFile.readline()
        if not line:
            logger.warning("Reached EOF in GMC file; returning identity warp.")
            return warp

        tokens = line.strip().split("\t")
        if len(tokens) < 7:
            logger.warning(
                "Malformed GMC line (expected >= 7 tab-separated tokens, got %d); "
                "returning identity warp.",
                len(tokens),
            )
            return warp

        try:
            warp[0, :] = [float(tokens[1]), float(tokens[2]), float(tokens[3])]
            warp[1, :] = [float(tokens[4]), float(tokens[5]), float(tokens[6])]
        except ValueError:
            logger.warning(
                "Non-numeric GMC file entry %r; returning identity warp.", line.strip()
            )
            return np.eye(2, 3, dtype=np.float64)

        return warp
