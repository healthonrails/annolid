"""High-speed PyTorch + ONNX Runtime inference engine for FastPoseNet."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from annolid.annotation.keypoint_visibility import KeypointVisibility
from annolid.annotation.negative_frames import NEGATIVE_FRAME_FLAG
from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.annotation.pose_schema import PoseSchema
from annolid.pose.dataset import (
    PoseSample,
    letterbox_image_and_keypoints,
    normalize_rgb_to_chw,
    unletterbox_keypoints,
)
from annolid.pose.export import (
    MULTI_OUTPUT_NAMES,
    SINGLE_OUTPUT_NAMES,
    onnx_metadata_path_for,
)
from annolid.utils.atomic_io import atomic_write_json

__all__ = ["FastPosePredictor"]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def _decode_single_np(
    outputs: Dict[str, np.ndarray],
    *,
    input_hw: Tuple[int, int],
    score_threshold: float = 0.25,
    min_present_keypoints: int = 1,
) -> List[List[Tuple[float, float, float]]]:
    """Pure-NumPy decoder for ONNX Runtime single-animal outputs (zero PyTorch required!)."""
    hm_logits = outputs["hm_logits"]
    coords_dsnt = outputs["coords_dsnt"]
    simcc_x = outputs["simcc_x"]
    simcc_y = outputs["simcc_y"]
    vis_logits = outputs["vis_logits"]

    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    b, k = vis_logits.shape

    px = _softmax_np(simcc_x, axis=-1)
    py = _softmax_np(simcc_y, axis=-1)
    xs_grid = np.arange(w_in, dtype=np.float32) + 0.5
    ys_grid = np.arange(h_in, dtype=np.float32) + 0.5
    sim_x = (px * xs_grid[None, None, :]).sum(axis=-1)
    sim_y = (py * ys_grid[None, None, :]).sum(axis=-1)

    fx = 0.6 * sim_x + 0.4 * coords_dsnt[:, :, 0]
    fy = 0.6 * sim_y + 0.4 * coords_dsnt[:, :, 1]

    hm_peak = _sigmoid_np(hm_logits.max(axis=(2, 3)))
    vis_prob = _sigmoid_np(vis_logits)
    sc = np.sqrt(np.maximum(hm_peak * vis_prob, 0.0))

    results: List[List[Tuple[float, float, float]]] = []
    for bi in range(b):
        present = int((sc[bi] >= float(score_threshold)).sum())
        if present < int(min_present_keypoints):
            results.append([])
            continue
        kps: List[Tuple[float, float, float]] = []
        for ki in range(k):
            score_val = float(sc[bi, ki])
            if score_val < float(score_threshold):
                kps.append((float("nan"), float("nan"), score_val))
            else:
                kps.append((float(fx[bi, ki]), float(fy[bi, ki]), score_val))
        results.append(kps)
    return results


def _max_pool_3x3_np(arr: np.ndarray) -> np.ndarray:
    """Fast 3x3 max filter over last two spatial axes using OpenCV dilate."""
    out = np.empty_like(arr)
    kernel = np.ones((3, 3), dtype=np.uint8)
    flat = arr.reshape(-1, arr.shape[-2], arr.shape[-1])
    out_flat = out.reshape(-1, arr.shape[-2], arr.shape[-1])
    for i in range(flat.shape[0]):
        out_flat[i] = cv2.dilate(flat[i], kernel)
    return out


def _decode_multi_np(
    outputs: Dict[str, np.ndarray],
    *,
    input_hw: Tuple[int, int],
    center_threshold: float = 0.35,
    kp_threshold: float = 0.20,
    snap_radius_stride: float = 4.5,
    max_instances: int = 16,
    nms_radius_px: float = 14.0,
) -> List[List[Dict[str, Any]]]:
    """Pure-NumPy decoder for ONNX Runtime multi-animal outputs (zero PyTorch required!)."""
    center_hm = _sigmoid_np(outputs["center_logits"])
    c_off_np = outputs["center_offsets"]
    c_vis_np = _sigmoid_np(outputs["center_kp_vis"])
    kp_hm = _sigmoid_np(outputs["kp_logits"])
    k_off_np = outputs["kp_offsets"]

    b, k, h4, w4 = kp_hm.shape
    h_in, w_in = int(input_hw[0]), int(input_hw[1])
    stride_x = float(w_in) / float(w4)
    stride_y = float(h_in) / float(h4)

    c_peaks_np = (center_hm * (center_hm == _max_pool_3x3_np(center_hm)))[:, 0]
    k_peaks_np = kp_hm * (kp_hm == _max_pool_3x3_np(kp_hm))

    batch_results: List[List[Dict[str, Any]]] = []
    snap_r = max(1, int(math.ceil(float(snap_radius_stride))))

    for bi in range(b):
        c_map = c_peaks_np[bi]
        ys, xs = (c_map >= float(center_threshold)).nonzero()
        if len(ys) == 0:
            batch_results.append([])
            continue

        order = sorted(
            range(len(ys)), key=lambda idx: float(c_map[ys[idx], xs[idx]]), reverse=True
        )
        kept_centers: List[Tuple[float, float]] = []
        instances: List[Dict[str, Any]] = []

        for idx in order:
            if len(instances) >= int(max_instances):
                break
            cy_i = int(ys[idx])
            cx_i = int(xs[idx])
            c_score = float(c_map[cy_i, cx_i])
            cx_px = (cx_i + 0.5) * stride_x
            cy_px = (cy_i + 0.5) * stride_y
            if any(
                math.hypot(cx_px - kx, cy_px - ky) < float(nms_radius_px)
                for kx, ky in kept_centers
            ):
                continue

            keypoints: List[Tuple[float, float, float]] = []
            valid_count = 0
            for ki in range(k):
                dx_s = float(c_off_np[bi, 2 * ki, cy_i, cx_i])
                dy_s = float(c_off_np[bi, 2 * ki + 1, cy_i, cx_i])
                vis_p = float(c_vis_np[bi, ki, cy_i, cx_i])
                rx = cx_i + dx_s
                ry = cy_i + dy_s

                x0 = max(0, int(math.floor(rx)) - snap_r)
                x1 = min(w4 - 1, int(math.ceil(rx)) + snap_r)
                y0 = max(0, int(math.floor(ry)) - snap_r)
                y1 = min(h4 - 1, int(math.ceil(ry)) + snap_r)

                best_score = -1.0
                best_xy: Optional[Tuple[int, int]] = None
                best_raw_hm = 0.0
                if x1 >= x0 and y1 >= y0:
                    patch = k_peaks_np[bi, ki, y0 : y1 + 1, x0 : x1 + 1]
                    py_rel, px_rel = (patch > 0.05).nonzero()
                    for pr, pc in zip(py_rel, px_rel):
                        gy = y0 + int(pr)
                        gx = x0 + int(pc)
                        d_grid = math.hypot(gx - rx, gy - ry)
                        if d_grid > float(snap_radius_stride):
                            continue
                        hm_v = float(patch[pr, pc])
                        aff = hm_v * math.exp(
                            -0.5
                            * (d_grid / max(1.0, 0.5 * float(snap_radius_stride))) ** 2
                        )
                        if aff > best_score:
                            best_score = aff
                            best_xy = (gx, gy)
                            best_raw_hm = hm_v

                if best_xy is not None and best_raw_hm >= float(kp_threshold):
                    gx, gy = best_xy
                    ox = float(k_off_np[bi, 2 * ki, gy, gx])
                    oy = float(k_off_np[bi, 2 * ki + 1, gy, gx])
                    px_f = (gx + 0.5 + ox) * stride_x
                    py_f = (gy + 0.5 + oy) * stride_y
                    kp_sc = float(math.sqrt(max(0.0, best_raw_hm * max(vis_p, 0.25))))
                    keypoints.append((px_f, py_f, kp_sc))
                    valid_count += 1
                elif vis_p >= max(float(kp_threshold), 0.35):
                    px_f = (rx + 0.5) * stride_x
                    py_f = (ry + 0.5) * stride_y
                    keypoints.append((px_f, py_f, float(vis_p * c_score)))
                    valid_count += 1
                else:
                    keypoints.append(
                        (float("nan"), float("nan"), float(vis_p * c_score))
                    )

            if valid_count == 0:
                continue
            kept_centers.append((cx_px, cy_px))
            instances.append(
                {
                    "score": c_score,
                    "center": (cx_px, cy_px),
                    "keypoints": keypoints,
                }
            )
        batch_results.append(instances)
    return batch_results


class FastPosePredictor:
    """Unified high-speed predictor supporting fused PyTorch (.pt) and ONNX Runtime (.onnx)."""

    def __init__(
        self,
        weights_path: str | Path,
        *,
        backend: str = "auto",
        device: str = "auto",
        score_threshold: float = 0.25,
        center_threshold: float = 0.35,
        kp_threshold: float = 0.20,
        max_instances: int = 16,
    ) -> None:
        self.weights_path = Path(weights_path).expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"FastPose weights not found: {self.weights_path}")

        self.score_threshold = float(score_threshold)
        self.center_threshold = float(center_threshold)
        self.kp_threshold = float(kp_threshold)
        self.max_instances = int(max_instances)

        req_backend = str(backend or "auto").strip().lower()
        if req_backend == "auto":
            req_backend = (
                "onnx" if self.weights_path.suffix.lower() == ".onnx" else "torch"
            )
        if req_backend not in {"torch", "onnx"}:
            raise ValueError(
                f"Unsupported backend {backend!r}; expected 'auto', 'torch', or 'onnx'."
            )
        self.backend = req_backend

        self._torch_model = None
        self._torch_device = None
        self._ort_session = None
        self._ort_output_names: Tuple[str, ...] = ()

        if self.backend == "onnx":
            self._init_onnx(device=device)
        else:
            self._init_torch(device=device)

    def _init_onnx(self, *, device: str) -> None:
        import onnxruntime as ort

        meta_path = onnx_metadata_path_for(self.weights_path)
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Missing FastPose ONNX metadata sidecar: {meta_path}"
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg_dict = meta["config"]
        self.mode = str(cfg_dict.get("mode", "single"))
        self.input_size = (
            int(cfg_dict["input_size"][0]),
            int(cfg_dict["input_size"][1]),
        )
        self.keypoint_names = tuple(
            str(k) for k in cfg_dict.get("keypoint_names") or ()
        )
        self.schema = (
            PoseSchema.from_dict(meta["schema"])
            if isinstance(meta.get("schema"), dict) and meta["schema"].get("keypoints")
            else PoseSchema(version="1.0", keypoints=list(self.keypoint_names))
        )
        self._ort_output_names = tuple(
            meta.get("output_names")
            or (SINGLE_OUTPUT_NAMES if self.mode == "single" else MULTI_OUTPUT_NAMES)
        )

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ["CPUExecutionProvider"]
        if str(device or "auto").lower() != "cpu":
            avail = set(ort.get_available_providers())
            if "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._ort_session = ort.InferenceSession(
            str(self.weights_path), sess_options=sess_opts, providers=providers
        )

    def _init_torch(self, *, device: str) -> None:
        from annolid.pose.model import FastPoseConfig, FastPoseNet
        from annolid.pose.trainer import resolve_torch_device
        from annolid.utils.safe_torch_load import safe_torch_load

        self._torch_device = resolve_torch_device(device)
        payload = safe_torch_load(self.weights_path, map_location="cpu")
        if not isinstance(payload, dict) or "config" not in payload:
            raise ValueError(f"Invalid FastPose checkpoint: {self.weights_path}")

        cfg = FastPoseConfig.from_dict(payload["config"])
        self.mode = cfg.mode
        self.input_size = cfg.input_size
        self.keypoint_names = cfg.keypoint_names
        raw_schema = payload.get("schema")
        self.schema = (
            PoseSchema.from_dict(raw_schema)
            if isinstance(raw_schema, dict) and raw_schema.get("keypoints")
            else PoseSchema(version="1.0", keypoints=list(self.keypoint_names))
        )

        model = FastPoseNet(cfg)
        model.load_state_dict(payload["model_state"])
        model.fuse_for_inference()
        self._torch_model = model.to(self._torch_device).eval()

    def _forward_numpy_batch(self, x_np: np.ndarray) -> Dict[str, np.ndarray]:
        if self.backend == "onnx":
            assert self._ort_session is not None
            raw_outs = self._ort_session.run(None, {"image": x_np})
            return {
                name: np.asarray(arr, dtype=np.float32)
                for name, arr in zip(self._ort_output_names, raw_outs)
            }

        import torch

        assert self._torch_model is not None and self._torch_device is not None
        with torch.inference_mode():
            x_t = torch.from_numpy(x_np).to(self._torch_device)
            out_t = self._torch_model(x_t)
            return {k: v.detach().cpu().numpy() for k, v in out_t.items()}

    def predict_batch_rgb(
        self,
        images_rgb: Sequence[np.ndarray],
    ) -> List[List[PoseInstance]]:
        """Run batched pose inference on a list of uint8 RGB images."""
        if not images_rgb:
            return []
        empty_kps = np.zeros((0, len(self.keypoint_names), 3), dtype=np.float32)
        tensors: List[np.ndarray] = []
        metas: List[Tuple[float, float, float]] = []
        for img in images_rgb:
            lb, _k, meta = letterbox_image_and_keypoints(
                img, empty_kps, self.input_size
            )
            tensors.append(normalize_rgb_to_chw(lb))
            metas.append(meta)

        x_np = np.stack(tensors, axis=0).astype(np.float32, copy=False)
        outputs = self._forward_numpy_batch(x_np)

        batch_instances: List[List[PoseInstance]] = []
        if self.mode == "single":
            decoded = _decode_single_np(
                outputs,
                input_hw=self.input_size,
                score_threshold=self.score_threshold,
                min_present_keypoints=1,
            )
            for kps_list, meta in zip(decoded, metas):
                if not kps_list:
                    batch_instances.append([])
                    continue
                xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
                xy_orig = unletterbox_keypoints(xy, meta)
                kp_dict: Dict[str, PosePoint] = {}
                valid_scores: List[float] = []
                for ki, kp_name in enumerate(self.keypoint_names):
                    px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                    sc = float(kps_list[ki][2])
                    if math.isfinite(px) and math.isfinite(py):
                        kp_dict[kp_name] = PosePoint(
                            x=px,
                            y=py,
                            score=sc,
                            visibility=int(KeypointVisibility.VISIBLE),
                        )
                        valid_scores.append(sc)
                if kp_dict:
                    batch_instances.append(
                        [
                            PoseInstance(
                                instance_name="mouse_1",
                                keypoints=kp_dict,
                                track_id=1,
                                score=float(np.mean(valid_scores)),
                                is_predicted=True,
                            )
                        ]
                    )
                else:
                    batch_instances.append([])
        else:
            decoded_multi = _decode_multi_np(
                outputs,
                input_hw=self.input_size,
                center_threshold=self.center_threshold,
                kp_threshold=self.kp_threshold,
                max_instances=self.max_instances,
            )
            for inst_dicts, meta in zip(decoded_multi, metas):
                out_insts: List[PoseInstance] = []
                for idx, item in enumerate(inst_dicts):
                    kps_list = item["keypoints"]
                    xy = np.array([[p[0], p[1]] for p in kps_list], dtype=np.float32)
                    xy_orig = unletterbox_keypoints(xy, meta)
                    kp_dict = {}
                    for ki, kp_name in enumerate(self.keypoint_names):
                        px, py = float(xy_orig[ki, 0]), float(xy_orig[ki, 1])
                        sc = float(kps_list[ki][2])
                        if math.isfinite(px) and math.isfinite(py):
                            kp_dict[kp_name] = PosePoint(
                                x=px,
                                y=py,
                                score=sc,
                                visibility=int(KeypointVisibility.VISIBLE),
                            )
                    if kp_dict:
                        out_insts.append(
                            PoseInstance(
                                instance_name=f"mouse_{idx + 1}",
                                keypoints=kp_dict,
                                track_id=idx + 1,
                                score=float(item["score"]),
                                is_predicted=True,
                            )
                        )
                batch_instances.append(out_insts)
        return batch_instances

    def predict_image(self, image: str | Path | np.ndarray) -> List[PoseInstance]:
        if isinstance(image, (str, Path)):
            bgr = cv2.imread(str(image), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unable to read image: {image}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = image
        return self.predict_batch_rgb([rgb])[0]

    def predict_samples(
        self,
        samples: Sequence[PoseSample],
        *,
        batch_size: int = 8,
    ) -> Tuple[PoseDataset, Dict[str, float]]:
        """Run inference over ``PoseSample`` items and return ``(PoseDataset, timing_dict)``."""
        rgbs: List[np.ndarray] = []
        for s in samples:
            if s.image_rgb is not None:
                rgbs.append(s.image_rgb)
            elif s.image_path is not None:
                bgr = cv2.imread(str(s.image_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise FileNotFoundError(f"Unable to read image: {s.image_path}")
                rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                raise ValueError("PoseSample missing both image_rgb and image_path.")

        # Warmup 1 step for accurate latency measurement.
        if rgbs:
            _ = self.predict_batch_rgb(rgbs[:1])

        bs = max(1, int(batch_size))
        all_preds: List[List[PoseInstance]] = []
        t0 = time.perf_counter()
        for start in range(0, len(rgbs), bs):
            all_preds.extend(self.predict_batch_rgb(rgbs[start : start + bs]))
        elapsed = max(1e-9, time.perf_counter() - t0)

        frames: List[PoseFrame] = []
        for sample, insts, rgb in zip(samples, all_preds, rgbs):
            frames.append(
                PoseFrame(
                    frame_index=int(sample.frame_index),
                    instances=insts,
                    image_path=sample.image_path.name if sample.image_path else "",
                    image_width=int(rgb.shape[1]),
                    image_height=int(rgb.shape[0]),
                    source_image_path=str(sample.image_path)
                    if sample.image_path
                    else None,
                )
            )
        ds = PoseDataset(
            frames=frames,
            keypoints=list(self.keypoint_names),
            edges=list(self.schema.base_edges()),
            symmetry_pairs=list(self.schema.symmetry_pairs),
            multi_animal=(self.mode == "multi"),
            source_format="fastpose_pred",
        )
        timing = {
            "num_frames": float(len(rgbs)),
            "total_seconds": float(elapsed),
            "ms_per_frame": float(1000.0 * elapsed / max(1, len(rgbs))),
            "fps": float(len(rgbs) / elapsed),
            "batch_size": float(bs),
        }
        return ds, timing

    def _write_labelme_frame(
        self,
        out_json: Path,
        *,
        image_name: str,
        width: int,
        height: int,
        instances: Sequence[PoseInstance],
    ) -> None:
        shapes: List[Dict[str, Any]] = []
        multi = self.mode == "multi" or len(instances) > 1
        for i_idx, inst in enumerate(instances):
            for kp_name, pt in inst.keypoints.items():
                lbl = f"{inst.instance_name}_{kp_name}" if multi else kp_name
                shapes.append(
                    {
                        "label": lbl,
                        "points": [[round(float(pt.x), 3), round(float(pt.y), 3)]],
                        "group_id": i_idx + 1 if multi else None,
                        "shape_type": "point",
                        "flags": {"kp_visible": True},
                        "score": round(float(pt.score), 4)
                        if pt.score is not None
                        else None,
                    }
                )
        flags: Dict[str, bool] = {}
        if not shapes:
            flags[NEGATIVE_FRAME_FLAG] = True
        payload = {
            "version": "5.0.0",
            "flags": flags,
            "shapes": shapes,
            "imagePath": image_name,
            "imageData": None,
            "imageHeight": int(height),
            "imageWidth": int(width),
        }
        atomic_write_json(out_json, payload, indent=2, ensure_ascii=True)

    def predict_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        *,
        batch_size: int = 8,
    ) -> Dict[str, Any]:
        """Run batched inference over a folder of images and write LabelMe JSONs."""
        in_dir = Path(input_dir).expanduser().resolve()
        out_dir = Path(output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        self.schema.save(out_dir / "pose_schema.json")

        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        image_paths = sorted(
            p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
        )
        samples = [
            PoseSample(
                image_path=p,
                frame_index=i,
                keypoints_xyv=np.zeros(
                    (0, len(self.keypoint_names), 3), dtype=np.float32
                ),
            )
            for i, p in enumerate(image_paths)
        ]
        ds, timing = self.predict_samples(samples, batch_size=batch_size)
        for p, frame in zip(image_paths, ds.frames):
            self._write_labelme_frame(
                out_dir / f"{p.stem}.json",
                image_name=p.name,
                width=int(frame.image_width or 0),
                height=int(frame.image_height or 0),
                instances=frame.instances,
            )
        return {
            "input_dir": str(in_dir),
            "output_dir": str(out_dir),
            "frames_processed": len(image_paths),
            "backend": self.backend,
            **timing,
        }

    def predict_video(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        *,
        batch_size: int = 8,
        max_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run batched inference on a video and write per-frame LabelMe JSONs."""
        vpath = Path(video_path).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file not found: {vpath}")
        out_dir = Path(output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        self.schema.save(out_dir / "pose_schema.json")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video: {vpath}")

        stem = vpath.stem
        bs = max(1, int(batch_size))
        buf_rgb: List[np.ndarray] = []
        buf_idx: List[int] = []
        total_frames = 0
        t0 = time.perf_counter()

        def _flush() -> None:
            if not buf_rgb:
                return
            preds = self.predict_batch_rgb(buf_rgb)
            for f_i, rgb, insts in zip(buf_idx, buf_rgb, preds):
                self._write_labelme_frame(
                    out_dir / f"{stem}_{f_i:09d}.json",
                    image_name=f"{stem}_{f_i:09d}.png",
                    width=int(rgb.shape[1]),
                    height=int(rgb.shape[0]),
                    instances=insts,
                )
            buf_rgb.clear()
            buf_idx.clear()

        try:
            f_idx = 0
            while True:
                if max_frames is not None and f_idx >= int(max_frames):
                    break
                ret, bgr = cap.read()
                if not ret or bgr is None:
                    break
                buf_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                buf_idx.append(f_idx)
                f_idx += 1
                total_frames += 1
                if len(buf_rgb) >= bs:
                    _flush()
            _flush()
        finally:
            cap.release()

        elapsed = max(1e-9, time.perf_counter() - t0)
        return {
            "video_path": str(vpath),
            "output_dir": str(out_dir),
            "frames_processed": total_frames,
            "backend": self.backend,
            "total_seconds": float(elapsed),
            "ms_per_frame": float(1000.0 * elapsed / max(1, total_frames)),
            "fps": float(total_frames / elapsed),
        }
