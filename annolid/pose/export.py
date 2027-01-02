"""Structural reparameterization and standalone ONNX export for FastPoseNet."""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from annolid.pose.model import FastPoseConfig, FastPoseNet
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.safe_torch_load import safe_torch_load

logger = logging.getLogger(__name__)

__all__ = [
    "SINGLE_OUTPUT_NAMES",
    "SINGLE_COMPACT_OUTPUT_NAMES",
    "MULTI_OUTPUT_NAMES",
    "MULTI_SCALE_OUTPUT_NAMES",
    "export_fastpose_onnx",
    "quantize_fastpose_onnx_int8",
    "onnx_metadata_path_for",
]

SINGLE_OUTPUT_NAMES: Tuple[str, ...] = (
    "hm_logits",
    "coords_dsnt",
    "simcc_x",
    "simcc_y",
    "vis_logits",
)

SINGLE_COMPACT_OUTPUT_NAMES: Tuple[str, ...] = (
    "hm_logits",
    "simcc_x",
    "simcc_y",
    "vis_logits",
)

MULTI_OUTPUT_NAMES: Tuple[str, ...] = (
    "center_logits",
    "center_offsets",
    "center_kp_vis",
    "kp_logits",
    "kp_offsets",
)

MULTI_SCALE_OUTPUT_NAMES: Tuple[str, ...] = MULTI_OUTPUT_NAMES + ("center_scale",)


def onnx_metadata_path_for(onnx_path: str | Path) -> Path:
    p = Path(onnx_path)
    return p.with_suffix(".fastpose.json")


class _FastPoseOnnxWrapper(nn.Module):
    """Wraps FastPoseNet dict outputs into deterministic tensor tuples for ONNX."""

    def __init__(self, model: FastPoseNet, output_names: Tuple[str, ...]) -> None:
        super().__init__()
        self.model = model
        self.output_names = output_names

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        out: Dict[str, torch.Tensor] = self.model(x)
        return tuple(out[name] for name in self.output_names)


def export_fastpose_onnx(
    checkpoint_path: str | Path,
    onnx_path: str | Path,
    *,
    opset: int = 17,
    dynamic_batch: bool = True,
) -> Path:
    """Fuse RepConv + Conv+BN blocks and export a standalone ONNX FastPose model."""
    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    out_path = Path(onnx_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = safe_torch_load(ckpt_path, map_location="cpu")
    if (
        not isinstance(payload, dict)
        or "config" not in payload
        or "model_state" not in payload
    ):
        raise ValueError(f"Not a valid FastPose checkpoint: {ckpt_path}")

    cfg = FastPoseConfig.from_dict(payload["config"])
    model = FastPoseNet(cfg)
    model.load_state_dict(payload["model_state"])
    model.fuse_for_inference()

    if cfg.mode == "single":
        output_names = (
            SINGLE_COMPACT_OUTPUT_NAMES
            if bool(getattr(cfg, "compact_heads", False))
            else SINGLE_OUTPUT_NAMES
        )
    elif bool(cfg.predict_scale):
        output_names = MULTI_SCALE_OUTPUT_NAMES
    else:
        output_names = MULTI_OUTPUT_NAMES
    wrapper = _FastPoseOnnxWrapper(model, output_names).eval()

    h_in, w_in = cfg.input_size
    dummy = torch.zeros((1, cfg.in_channels, h_in, w_in), dtype=torch.float32)

    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"image": {0: "batch"}}
        for name in output_names:
            dynamic_axes[name] = {0: "batch"}

    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Exporting FastPose checkpoints to ONNX requires the 'onnx' package. "
            "Install it with: pip install 'annolid[ml]' (or pip install 'onnx>=1.16.0')."
        ) from exc

    with torch.inference_mode():
        export_kwargs = dict(
            input_names=["image"],
            output_names=list(output_names),
            opset_version=int(opset),
            do_constant_folding=True,
            dynamic_axes=dynamic_axes,
        )
        try:
            torch.onnx.export(
                wrapper, dummy, str(out_path), dynamo=False, **export_kwargs
            )
        except TypeError:
            torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)

    meta = {
        "format": "annolid_fastpose_onnx_v1",
        "config": cfg.to_dict(),
        "schema": payload.get("schema") or {},
        "output_names": list(output_names),
        "opset": int(opset),
    }
    atomic_write_json(onnx_metadata_path_for(out_path), meta, indent=2)
    return out_path


def _collect_sensitive_quant_nodes(onnx_path: Path) -> list[str]:
    """Identify HardSwish/HardSigmoid and output-head nodes to keep in FP32 during QDQ INT8."""
    try:
        import onnx
    except Exception:
        return []
    model = onnx.load(str(onnx_path))
    graph = model.graph
    out_names = {o.name for o in graph.output}
    exclude: set[str] = set()
    hsig_outputs: set[str] = set()

    # Pass 1: flag HardSwish / HardSigmoid and output-head nodes by name or op_type.
    head_markers = (
        "/head/",
        "head.",
        "hm_head",
        "offset_head",
        "simcc_",
        "vis_fc",
        "center_hm",
        "center_offsets",
        "center_kp_vis",
        "center_scale",
        "kp_hm",
        "kp_offsets",
    )
    for node in graph.node:
        op = str(node.op_type)
        nname = str(node.name or "")
        if op in {"HardSwish", "HardSigmoid"}:
            if nname:
                exclude.add(nname)
            hsig_outputs.update(node.output)
        if any(o in out_names for o in node.output) or any(
            m in nname for m in head_markers
        ):
            if nname:
                exclude.add(nname)

    # Pass 2: exclude Mul/Add/Div/Clip ops directly consuming HardSigmoid outputs (decomposed Hardswish).
    for node in graph.node:
        if any(inp in hsig_outputs for inp in node.input):
            if node.name:
                exclude.add(str(node.name))
    return sorted(exclude)


def _collect_output_head_nodes(onnx_path: Path) -> list[str]:
    """Identify final output-head Conv/Gemm and output-producing nodes to keep in FP32.

    Unlike :func:`_collect_sensitive_quant_nodes`, this keeps all backbone, FPN,
    and head-tower blocks quantized in fast INT8 (preventing mid-graph FP32/INT8
    ping-pong) while preserving full FP32 sub-pixel precision on every leaf
    prediction head (including ``center_scale``, ``kp_offsets``, ``offset_head``,
    and ``simcc_x_net``/``simcc_y_net`` whose Conv/Gemm precedes trailing
    ``Tanh``/``Softplus``/``Add`` graph outputs).
    """
    try:
        import onnx
    except Exception:
        return []
    model = onnx.load(str(onnx_path))
    graph = model.graph
    out_names = {o.name for o in graph.output}
    leaf_markers = (
        "/head/center_hm/",
        "/head/center_offsets/",
        "/head/center_kp_vis/",
        "/head/center_scale/",
        "/head/kp_hm/",
        "/head/kp_offsets/",
        "/head/hm_head/",
        "/head/offset_head/",
        "/head/simcc_x_net/",
        "/head/simcc_y_net/",
        "/head/simcc_x_fc/",
        "/head/simcc_y_fc/",
        "/head/vis_fc/",
        "head.center_hm",
        "head.center_offsets",
        "head.center_kp_vis",
        "head.center_scale",
        "head.kp_hm",
        "head.kp_offsets",
        "head.hm_head",
        "head.offset_head",
        "head.simcc_x_net",
        "head.simcc_y_net",
        "head.simcc_x_fc",
        "head.simcc_y_fc",
        "head.vis_fc",
    )
    exclude: set[str] = set()
    producer_of: Dict[str, Any] = {}
    for node in graph.node:
        for o in node.output:
            if o:
                producer_of[o] = node

    # Reverse walk from every graph output through elementwise/activation/DSNT
    # post-head ops up to (and including) the leaf Conv/Gemm/MatMul projections,
    # guaranteeing zero FP32->INT8->FP32 ping-pong on Tanh/Softplus/DSNT subgraphs.
    leaf_proj_ops = frozenset({"Conv", "Gemm", "MatMul", "ConvTranspose"})
    head_passthrough_ops = frozenset(
        {
            "Tanh",
            "Softplus",
            "Sigmoid",
            "Softmax",
            "ReduceSum",
            "ReduceMean",
            "Mul",
            "Add",
            "Sub",
            "Div",
            "Concat",
            "Reshape",
            "Transpose",
            "Unsqueeze",
            "Squeeze",
            "Flatten",
            "Cast",
            "Clip",
            "Exp",
            "Log",
            "Slice",
            "Gather",
            "Shape",
            "ConstantOfShape",
            "Constant",
            "Range",
            "Identity",
            "Resize",
            "ReduceMax",
        }
    )
    visited_tensors: set[str] = set()
    queue: list[str] = list(out_names)
    while queue:
        tensor_name = queue.pop()
        if tensor_name in visited_tensors:
            continue
        visited_tensors.add(tensor_name)
        prod = producer_of.get(tensor_name)
        if prod is None:
            continue
        nname = str(prod.name or "")
        if nname:
            exclude.add(nname)
        op_type = str(prod.op_type or "")
        if op_type in leaf_proj_ops:
            # Stop right after excluding the leaf projection Conv/Gemm itself.
            continue
        if op_type in head_passthrough_ops or any(o in out_names for o in prod.output):
            for inp in prod.input:
                if inp and inp not in visited_tensors:
                    queue.append(inp)

    for node in graph.node:
        nname = str(node.name or "")
        if not nname:
            continue
        if any(o in out_names for o in node.output) or any(
            m in nname for m in leaf_markers
        ):
            exclude.add(nname)
    return sorted(exclude)


def quantize_fastpose_onnx_int8(
    onnx_path: str | Path,
    output_path: Optional[str | Path] = None,
    *,
    calibration_images_rgb: Sequence[np.ndarray],
    max_calibration_samples: int = 32,
    exclude_sensitive_ops: bool = False,
    exclude_heads_only: bool = False,
    nodes_to_exclude: Optional[Sequence[str]] = None,
    per_channel: bool = True,
    activation_bits: int = 8,
    calibration_method: str = "minmax",
    calibration_percentile: float = 99.9,
    preprocess_graph: bool = True,
) -> Path:
    """Static QDQ INT8/A16W8 quantization for fast CPU ONNX Runtime inference.

    Uses per-channel weight quantization (``per_channel=True``) by default to
    preserve small-norm depthwise/grouped filters. Supports ``calibration_method``
    in ``{"minmax", "percentile", "entropy"}``, ONNX Runtime ``quant_pre_process``
    graph optimization (``preprocess_graph=True``), and optional ``exclude_heads_only``
    (keeps only final output-producing ops in FP32 without mid-graph transitions).
    Copies the ``.fastpose.json`` metadata sidecar beside the quantized model.
    """
    import json
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from annolid.pose.dataset import letterbox_and_normalize_batch_rgb

    act_bits = int(activation_bits)
    if act_bits not in (8, 16):
        raise ValueError(
            f"Unsupported activation_bits={activation_bits!r}; expected 8 or 16."
        )
    act_qtype = QuantType.QUInt16 if act_bits == 16 else QuantType.QUInt8

    cm_key = str(calibration_method or "minmax").strip().lower()
    cm_map = {
        "minmax": CalibrationMethod.MinMax,
        "percentile": CalibrationMethod.Percentile,
        "entropy": CalibrationMethod.Entropy,
    }
    if cm_key not in cm_map:
        raise ValueError(
            f"Unsupported calibration_method={calibration_method!r}; "
            "expected 'minmax', 'percentile', or 'entropy'."
        )
    calib_enum = cm_map[cm_key]
    extra_opts: Dict[str, object] = {}
    if cm_key == "percentile":
        extra_opts["CalibPercentile"] = float(calibration_percentile)

    src_path = Path(onnx_path).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {src_path}")
    meta_path = onnx_metadata_path_for(src_path)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing FastPose ONNX metadata sidecar: {meta_path}")
    if not calibration_images_rgb:
        raise ValueError("calibration_images_rgb must contain at least one RGB image.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    cfg_d = meta["config"]
    input_hw = (int(cfg_d["input_size"][0]), int(cfg_d["input_size"][1]))
    preprocess_mode = str(cfg_d.get("preprocess_mode", "standard")).strip().lower()

    out_path = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else src_path.with_name(f"{src_path.stem}_int8.onnx")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cal_imgs = list(calibration_images_rgb)[: max(1, int(max_calibration_samples))]
    cal_batch, _ = letterbox_and_normalize_batch_rgb(
        cal_imgs, input_hw, preprocess_mode=preprocess_mode
    )
    calib_inputs = [{"image": cal_batch[i : i + 1]} for i in range(len(cal_batch))]

    class _ArrayCalibReader(CalibrationDataReader):
        def __init__(self, items):
            self._iter = iter(items)

        def get_next(self):
            return next(self._iter, None)

    with tempfile.TemporaryDirectory() as tmp_dir:
        quant_input_path = src_path
        if bool(preprocess_graph):
            try:
                from onnxruntime.quantization.shape_inference import quant_pre_process

                prep_path = Path(tmp_dir) / "prep.onnx"
                quant_pre_process(
                    str(src_path), str(prep_path), skip_symbolic_shape=True
                )
                if prep_path.is_file():
                    quant_input_path = prep_path
            except Exception as exc:
                logger.warning(
                    "ONNX quant_pre_process failed (%s); falling back to raw FP32 graph.",
                    exc,
                )
                quant_input_path = src_path

        excl: set[str] = set(str(n) for n in (nodes_to_exclude or ()))
        if exclude_sensitive_ops:
            excl.update(_collect_sensitive_quant_nodes(quant_input_path))
        elif exclude_heads_only:
            excl.update(_collect_output_head_nodes(quant_input_path))

        tmp_out = out_path.with_name(f".{out_path.name}.tmp.onnx")
        try:
            quantize_static(
                model_input=str(quant_input_path),
                model_output=str(tmp_out),
                calibration_data_reader=_ArrayCalibReader(calib_inputs),
                quant_format=QuantFormat.QDQ,
                activation_type=act_qtype,
                weight_type=QuantType.QInt8,
                per_channel=bool(per_channel),
                nodes_to_exclude=sorted(excl) if excl else None,
                calibrate_method=calib_enum,
                extra_options=extra_opts,
            )
            tmp_out.replace(out_path)
        finally:
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
    dst_meta = onnx_metadata_path_for(out_path)
    if meta_path.resolve() != dst_meta.resolve():
        from annolid.utils.atomic_io import install_file

        install_file(meta_path, dst_meta, mode="copy", overwrite=True)
    return out_path
