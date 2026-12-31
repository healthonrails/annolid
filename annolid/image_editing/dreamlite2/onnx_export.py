"""Optimize and export ByteDance/DreamLite2 models to ONNX (FP32, safe FP16, INT8, Hybrid).

Produces a self-contained ONNX bundle directory with:
- ``onnx_manifest.json`` — architecture metadata, scheduler/VAE configs, and runtime specs
- ``tokenizer/`` — Qwen2 tokenizer files (pure-Rust ``tokenizers`` compatible)
- ``vae_encoder.onnx`` — TAEF2 pixel-to-scaled-latent encoder (dynamic H/W)
- ``vae_decoder.onnx`` — TAEF2 scaled-latent-to-pixel decoder (dynamic H/W)
- ``transformer_down.onnx`` — Shared U-DiT Down wing (zero weight duplication across T2I/Edit/Compose)
- ``transformer_core.onnx`` — Caption projection + Middle DiT + Up wing + Unpatch (dynamic B, H, W, N_total, L)
- ``text_encoder.onnx`` — Optional Qwen3.5 text backbone (exact ONNX-native DeltaNet solve)
- ``export_report.json`` — File sizes, compression ratios, parity metrics, and optional speed probe
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Dict, List, Literal, Optional
import warnings

import numpy as np

from annolid.image_editing.errors import EditCancelledError, ImageEditingError
from annolid.image_editing.hub import resolve_dreamlite2_model_dir
from annolid.image_editing.types import DREAMLITE2_REPO_ID, DreamLite2Variant
from annolid.utils.atomic_io import atomic_write_json

logger = logging.getLogger(__name__)

OnnxPrecision = Literal["fp32", "fp16", "int8", "hybrid"]
VALID_ONNX_PRECISIONS = frozenset({"fp32", "fp16", "int8", "hybrid"})

ONNX_MANIFEST_FILENAME = "onnx_manifest.json"
ONNX_REPORT_FILENAME = "export_report.json"
ONNX_MANIFEST_VERSION = 1
DEFAULT_ONNX_MODELS_DIRNAME = "models"
_ONNX_PRECISION_PRIORITY: Dict[str, int] = {
    "int8": 0,
    "hybrid": 1,
    "fp16": 2,
    "fp32": 3,
}

# Keep well under ONNX's 2 GiB protobuf serialization limit.
_EXTERNAL_DATA_THRESHOLD_BYTES = 1_500_000_000

# Ops kept in FP32 during safe mixed-precision FP16 conversion so SANA linear
# attention (num / den), Qwen3.5 Gated DeltaNet exp/cumsum, and normalizations
# never overflow or produce NaNs.
_FP16_KEEP_FP32_OPS = frozenset(
    {
        "BatchNormalization",
        "Cast",
        "CumSum",
        "Div",
        "Erf",
        "Exp",
        "GroupNormalization",
        "InstanceNormalization",
        "LayerNormalization",
        "Log",
        "MeanVarianceNormalization",
        "NonZero",
        "Pow",
        "Range",
        "Reciprocal",
        "ReduceL2",
        "ReduceMean",
        "ReduceSum",
        "Resize",
        "Softmax",
        "Softplus",
        "Sqrt",
        "TopK",
        "Trilu",
        "Where",
    }
)

# Sensitive transformer/text leaf-head patterns excluded from INT8 weight
# quantization to preserve sharp image quality and accurate conditioning.
_INT8_PROTECTED_SUBSTRINGS = (
    "dl2_patch_embed",
    "dl2_unpatch",
    "dl2_time_mlp",
    "time_embed",
    "caption_projection",
    "caption_norm",
    "skip_fuse",
    "embed_tokens",
    "norm",
    "rotary",
)

ProgressCallback = Callable[[str, int, int], None]
CancelCheck = Callable[[], bool]


@dataclass
class DreamLite2OnnxExportConfig:
    """Configuration for converting and optimizing a DreamLite2 checkpoint to ONNX."""

    model_id: str = DREAMLITE2_REPO_ID
    variant: Optional[DreamLite2Variant] = None
    output_dir: str | Path = "dreamlite2_onnx"
    precision: OnnxPrecision = "int8"
    opset: int = 17
    include_text_encoder: bool = True
    compress_text_embeddings_fp16: bool = True
    quantize_vae: bool = False
    verify: bool = True
    benchmark: bool = False
    local_files_only: bool = False
    revision: Optional[str] = None
    token: Optional[str] = None
    text_seq_len: int = 300

    def __post_init__(self) -> None:
        self.precision = str(self.precision or "int8").strip().lower()  # type: ignore[assignment]
        if self.precision not in VALID_ONNX_PRECISIONS:
            raise ValueError(
                f"Unsupported ONNX precision {self.precision!r}. "
                f"Choose from: {', '.join(sorted(VALID_ONNX_PRECISIONS))}."
            )
        self.opset = max(14, int(self.opset))
        self.text_seq_len = max(64, int(self.text_seq_len))


@dataclass
class DreamLite2OnnxExportReport:
    """Summary of an exported and optimized DreamLite2 ONNX bundle."""

    output_dir: str
    variant: str
    precision: str
    opset: int
    components: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    total_size_mb: float = 0.0
    fp32_size_mb: float = 0.0
    compression_ratio: float = 1.0
    parity: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    benchmark: Dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_dreamlite2_onnx_dir(path: str | Path | None) -> bool:
    """Return True when ``path`` is a local directory containing a DreamLite2 ONNX bundle."""
    if not path:
        return False
    try:
        candidate = Path(path).expanduser()
        return (candidate / ONNX_MANIFEST_FILENAME).is_file()
    except OSError:
        return False


def default_dreamlite2_onnx_dir(
    variant: str = "mobile", precision: str = "int8"
) -> Path:
    """Return the default user-level directory for an exported DreamLite2 ONNX bundle."""
    from annolid.utils.model_assets import pretrained_models_dir

    norm_variant = (variant or "mobile").strip().lower()
    norm_precision = (precision or "int8").strip().lower()
    return pretrained_models_dir() / f"dreamlite2-{norm_variant}-onnx-{norm_precision}"


def is_complete_dreamlite2_onnx_dir(
    path: str | Path | None, *, variant: Optional[str] = None
) -> bool:
    """Return True when ``path`` is a runnable DreamLite2 ONNX bundle matching ``variant``."""
    if not is_dreamlite2_onnx_dir(path):
        return False
    assert path is not None
    candidate = Path(path).expanduser()
    try:
        manifest = json.loads(
            (candidate / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
    except (OSError, ValueError, TypeError):
        return False
    if not isinstance(manifest, dict):
        return False
    if variant is not None:
        manifest_variant = str(manifest.get("variant") or "").strip().lower()
        if manifest_variant and manifest_variant != str(variant).strip().lower():
            return False
    for required in (
        "vae_encoder.onnx",
        "vae_decoder.onnx",
        "transformer_down.onnx",
        "transformer_core.onnx",
    ):
        if not (candidate / required).is_file():
            return False
    if (candidate / "text_encoder.onnx").is_file():
        return True
    src_hint = manifest.get("source_bundle_dir")
    return bool(src_hint and (Path(str(src_hint)) / "text_encoder").is_dir())


def find_local_dreamlite2_onnx_dir(
    *,
    variant: Optional[str] = None,
    search_roots: Optional[List[Path]] = None,
) -> Optional[Path]:
    """Locate the best locally exported DreamLite2 ONNX bundle for ``variant``.

    Searches ``ANNOLID_DREAMLITE2_ONNX_DIR``, ``~/.annolid/models``,
    ``./output/models``, and the current working directory in priority order,
    preferring standalone bundles (with ``text_encoder.onnx``) and optimized
    profiles (``int8 > hybrid > fp16 > fp32``).
    """
    env_dir = (os.environ.get("ANNOLID_DREAMLITE2_ONNX_DIR") or "").strip()
    if env_dir and is_complete_dreamlite2_onnx_dir(env_dir, variant=variant):
        return Path(env_dir).expanduser().resolve()

    if search_roots is None:
        from annolid.utils.model_assets import pretrained_models_dir

        roots: List[Path] = [
            pretrained_models_dir(),
            Path.home() / ".annolid" / DEFAULT_ONNX_MODELS_DIRNAME,
            Path.cwd() / "output" / DEFAULT_ONNX_MODELS_DIRNAME,
            Path.cwd(),
        ]
    else:
        roots = list(search_roots)

    candidates: List[tuple[int, int, int, str, Path]] = []
    seen: set[Path] = set()
    for root_idx, root in enumerate(roots):
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir():
                    continue
                low = entry.name.lower()
                if "dreamlite" not in low and "onnx" not in low:
                    continue
                resolved = entry.resolve()
            except OSError:
                continue
            if resolved in seen:
                continue
            if not is_complete_dreamlite2_onnx_dir(resolved, variant=variant):
                continue
            seen.add(resolved)
            try:
                manifest = json.loads(
                    (resolved / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8")
                )
            except (OSError, ValueError, TypeError):
                manifest = {}
            has_text_enc = 0 if (resolved / "text_encoder.onnx").is_file() else 1
            prec = str(manifest.get("precision") or "fp32").strip().lower()
            prec_rank = _ONNX_PRECISION_PRIORITY.get(prec, 99)
            candidates.append(
                (root_idx, has_text_enc, prec_rank, resolved.name, resolved)
            )

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return candidates[0][4]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_plus_data_size_bytes(onnx_path: Path) -> int:
    total = onnx_path.stat().st_size if onnx_path.is_file() else 0
    data_path = onnx_path.with_name(f"{onnx_path.name}.data")
    if data_path.is_file():
        total += data_path.stat().st_size
    return total


def _remove_onnx_and_data(onnx_path: Path) -> None:
    for candidate in (
        onnx_path,
        onnx_path.with_name(f"{onnx_path.name}.data"),
    ):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def _estimate_model_byte_size(model: Any) -> int:
    """Safely estimate serialized ModelProto bytes without tripping protobuf's 2 GiB int32 limit."""
    dtype_bytes = {
        1: 4,  # FLOAT
        2: 1,  # UINT8
        3: 1,  # INT8
        4: 2,  # UINT16
        5: 2,  # INT16
        6: 4,  # INT32
        7: 8,  # INT64
        10: 2,  # FLOAT16
        11: 8,  # DOUBLE
        16: 2,  # BFLOAT16
    }
    total = 0
    for init in model.graph.initializer:
        raw_len = len(init.raw_data)
        if raw_len > 0:
            total += raw_len
        else:
            elems = 1
            for dim in init.dims:
                elems *= max(1, int(dim))
            total += elems * dtype_bytes.get(int(init.data_type), 4)
    # Add generous overhead for graph topology + small metadata
    return total + len(model.graph.node) * 512


def cleanup_onnx_work_artifacts(directory: Path) -> int:
    """Remove any leftover temporary ONNX export/save staging directories in ``directory``."""
    removed = 0
    if not directory.is_dir():
        return 0
    for item in list(directory.iterdir()):
        if not item.is_dir():
            continue
        name = item.name
        if (
            name.startswith(".dreamlite2_onnx_work_")
            or name.endswith("_save_")
            or ("_save_" in name and name.startswith("."))
        ):
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
    return removed


def _check_sufficient_disk_space(
    target_dir: Path, *, include_text_encoder: bool
) -> None:
    """Verify free disk headroom before exporting large DreamLite2 checkpoints."""
    min_gb = 6.0 if include_text_encoder else 2.5
    probe_dir = target_dir if target_dir.exists() else target_dir.parent
    try:
        usage = shutil.disk_usage(str(probe_dir))
    except OSError:
        return
    free_gb = usage.free / float(1024**3)
    if free_gb < min_gb:
        raise ImageEditingError(
            f"Insufficient free disk space at {probe_dir}: {free_gb:.2f} GiB available, "
            f"but DreamLite2 ONNX conversion needs at least {min_gb:.1f} GiB "
            f"({'with' if include_text_encoder else 'without'} Qwen3.5 text encoder). "
            "Free disk space or pass --skip-text-encoder."
        )


def _save_onnx_clean(model: Any, dst_path: Path) -> int:
    """Save an ONNX ModelProto atomically, using consolidated external data if >1.5 GiB."""
    import onnx

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    byte_size = _estimate_model_byte_size(model)
    use_external = byte_size >= _EXTERNAL_DATA_THRESHOLD_BYTES

    tmp_dir = Path(
        tempfile.mkdtemp(prefix=f".{dst_path.stem}_save_", dir=str(dst_path.parent))
    )
    tmp_onnx = tmp_dir / dst_path.name
    data_name = f"{dst_path.name}.data"
    tmp_data = tmp_dir / data_name
    dst_data = dst_path.with_name(data_name)

    try:
        if use_external:
            onnx.save_model(
                model,
                str(tmp_onnx),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=data_name,
                size_threshold=1024,
                convert_attribute=False,
            )
            os.replace(tmp_data, dst_data)
            os.replace(tmp_onnx, dst_path)
        else:
            onnx.save_model(model, str(tmp_onnx))
            os.replace(tmp_onnx, dst_path)
            try:
                dst_data.unlink(missing_ok=True)
            except OSError:
                pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return _file_plus_data_size_bytes(dst_path)


def _onnx_unit_lower_solve(ut_system, rhs):
    """Numerically stable ONNX-native unit lower-triangular solve ``(I + L) X = rhs``.

    Uses recursive 2x2 block inversion:
    ``[[A, 0], [C, D]]^{-1} = [[A^{-1}, 0], [-D^{-1} C A^{-1}, D^{-1}]]``
    in ``ceil(log2(C))`` batched steps (6 steps for ``C=64``). Unlike a Neumann
    power series ``(I-L)(I+L^2)...(I+L^{32})``—which suffers severe FP32
    catastrophic cancellation on full 64-token chunks—block inversion only
    multiplies well-conditioned sub-inverses and matches
    ``torch.linalg.solve_triangular`` to ~1e-4 across 24 Qwen3.5 layers with
    zero custom ONNX operators.
    """
    import torch
    import torch.nn.functional as F

    chunk_size = int(ut_system.shape[-1])
    lower = torch.tril(ut_system, diagonal=-1)
    pad_n = 1
    while pad_n < chunk_size:
        pad_n *= 2
    if pad_n > chunk_size:
        lower = F.pad(lower, (0, pad_n - chunk_size, 0, pad_n - chunk_size))

    # Base case m=1: every 1x1 diagonal block of unit lower-triangular (I + L) is [1].
    inv = torch.ones_like(lower[..., :, :1].unsqueeze(-1))
    m = 1
    while m < pad_n:
        n_blocks = pad_n // (2 * m)
        a_inv = inv[..., 0::2, :, :]
        d_inv = inv[..., 1::2, :, :]
        c_blocks = torch.stack(
            [
                lower[
                    ...,
                    (2 * b + 1) * m : (2 * b + 2) * m,
                    (2 * b) * m : (2 * b + 1) * m,
                ]
                for b in range(n_blocks)
            ],
            dim=-3,
        )
        lower_left = -(d_inv @ (c_blocks @ a_inv))
        zeros = torch.zeros_like(lower_left)
        top = torch.cat([a_inv, zeros], dim=-1)
        bottom = torch.cat([lower_left, d_inv], dim=-1)
        inv = torch.cat([top, bottom], dim=-2)
        m *= 2

    inv = inv.squeeze(-3)
    if pad_n > chunk_size:
        inv = inv[..., :chunk_size, :chunk_size]
    return inv @ rhs


@contextmanager
def _qwen3_5_onnx_export_patches():
    """Temporarily replace non-ONNX-exportable Qwen3.5 ops with algebraically exact equivalents."""
    import torch

    orig_solve = torch.linalg.solve_triangular
    orig_tensor_split = torch.tensor_split

    def _patched_solve(
        a,
        b,
        *,
        upper: bool = False,
        left: bool = True,
        unitriangular: bool = False,
        out=None,
    ):
        if not upper and left and unitriangular and out is None:
            return _onnx_unit_lower_solve(a, b)
        return orig_solve(
            a, b, upper=upper, left=left, unitriangular=unitriangular, out=out
        )

    def _patched_tensor_split(tensor, indices_or_sections, dim: int = 0):
        if isinstance(indices_or_sections, (list, tuple)) and (
            len(indices_or_sections) == 1
        ):
            idx = int(indices_or_sections[0])
            dim_size = int(tensor.shape[dim])
            idx = max(0, min(idx, dim_size))
            return (
                tensor.narrow(dim, 0, idx),
                tensor.narrow(dim, idx, dim_size - idx),
            )
        return orig_tensor_split(tensor, indices_or_sections, dim=dim)

    torch.linalg.solve_triangular = _patched_solve  # type: ignore[assignment]
    torch.tensor_split = _patched_tensor_split  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.linalg.solve_triangular = orig_solve  # type: ignore[assignment]
        torch.tensor_split = orig_tensor_split  # type: ignore[assignment]


def _torch_onnx_export_legacy(
    module,
    args: tuple,
    out_path: Path,
    *,
    opset: int,
    input_names: List[str],
    output_names: List[str],
    dynamic_axes: Dict[str, Dict[int, str]],
) -> None:
    """Export using the TorchScript ONNX exporter (zero onnxscript dependency)."""
    import inspect
    import torch

    export_kw: Dict[str, Any] = {
        "opset_version": int(opset),
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kw["dynamo"] = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.inference_mode():
            torch.onnx.export(module, args, str(out_path), **export_kw)


def _build_vae_wrappers(vae_mod: Any):
    """Build ONNX export wrappers for TAEF2 encoder and decoder."""
    import torch
    import torch.nn as nn

    class _VaeEncoderWrapper(nn.Module):
        def __init__(self, vae):
            super().__init__()
            self.encoder = vae.taesd.encoder
            self.shift = float(vae.config.get("shift_factor", 0.0) or 0.0)
            self.scale = float(vae.config.get("scaling_factor", 1.0) or 1.0)

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            x_in = pixel_values * 0.5 + 0.5
            latent = self.encoder(x_in)
            return (latent - self.shift) * self.scale

    class _VaeDecoderWrapper(nn.Module):
        def __init__(self, vae):
            super().__init__()
            self.decoder = vae.taesd.decoder
            self.shift = float(vae.config.get("shift_factor", 0.0) or 0.0)
            self.scale = float(vae.config.get("scaling_factor", 1.0) or 1.0)

        def forward(self, latent: torch.Tensor) -> torch.Tensor:
            z = latent / self.scale + self.shift
            return (self.decoder(z) * 2.0 - 1.0).clamp(-1.0, 1.0)

    return _VaeEncoderWrapper(vae_mod).eval(), _VaeDecoderWrapper(vae_mod).eval()


def _build_transformer_wrappers(tr_mod: Any):
    """Build ONNX export wrappers for DreamLite2 U-DiT Down wing and Core."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _TransformerDownWrapper(nn.Module):
        def __init__(self, tr):
            super().__init__()
            self.tr = tr

        def forward(
            self, hidden_states: torch.Tensor, timestep: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            h = self.tr.dl2_patch_embed(hidden_states)
            film_t = self.tr.dl2_time_mlp[0](timestep)
            film_t = self.tr.dl2_time_mlp[1:](film_t.to(dtype=h.dtype))

            skips_l0: list[torch.Tensor] = []
            for blk in self.tr.dl2_down_blocks_L0:
                h = blk(h, film_t)
                skips_l0.append(h)

            h = self.tr.dl2_downsample0(h)

            skips_l1: list[torch.Tensor] = []
            for blk in self.tr.dl2_down_blocks_L1:
                h = blk(h, film_t)
                skips_l1.append(h)

            h = self.tr.dl2_downsample1(h)
            middle_tokens = h.flatten(2).transpose(1, 2)
            return (middle_tokens, film_t, *skips_l0, *skips_l1)

    class _TransformerCoreWrapper(nn.Module):
        def __init__(self, tr):
            super().__init__()
            self.tr = tr
            self.n_l0 = len(tr.dl2_up_blocks_L0)
            self.n_l1 = len(tr.dl2_up_blocks_L1)
            self.caption_channels = int(tr.config.caption_channels)

        def forward(
            self,
            packed_tokens: torch.Tensor,
            film_t: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            encoder_attention_mask: torch.Tensor,
            timestep: torch.Tensor,
            rope_cos: torch.Tensor,
            rope_sin: torch.Tensor,
            *skips: torch.Tensor,
        ) -> torch.Tensor:
            batch_size = packed_tokens.shape[0]
            skips_l0 = skips[: self.n_l0]
            skips_l1 = skips[self.n_l0 : self.n_l0 + self.n_l1]

            h0 = skips_l0[0].shape[2]
            w0 = skips_l0[0].shape[3]
            mid_h = h0 // 4
            mid_w = w0 // 4
            target_tokens = mid_h * mid_w

            enc_mask = (1.0 - encoder_attention_mask.to(packed_tokens.dtype)) * -10000.0
            enc_mask = enc_mask.unsqueeze(1)

            timestep_proj, _ = self.tr.time_embed(
                timestep, batch_size=batch_size, hidden_dtype=packed_tokens.dtype
            )
            enc = F.layer_norm(
                encoder_hidden_states,
                (self.caption_channels,),
                eps=1e-6,
            )
            enc = self.tr.caption_projection(enc).view(
                batch_size, -1, self.tr.inner_dim
            )
            enc = self.tr.caption_norm(enc)

            rope = (rope_cos, rope_sin) if self.tr.use_rope else None
            hidden_states = packed_tokens

            if self.tr.full_attention_layer_indices:
                interleaved = dict(
                    zip(
                        self.tr.full_attention_layer_indices,
                        self.tr.full_attention_blocks_interleaved,
                    )
                )
                for idx, blk in enumerate(self.tr.transformer_blocks):
                    if idx in interleaved:
                        hidden_states = interleaved[idx](
                            hidden_states,
                            None,
                            enc,
                            enc_mask,
                            timestep_proj,
                            mid_h,
                            mid_w,
                            rope,
                        )
                    hidden_states = blk(
                        hidden_states,
                        None,
                        enc,
                        enc_mask,
                        timestep_proj,
                        mid_h,
                        mid_w,
                        rope,
                    )
            else:
                for blk in self.tr.full_attention_blocks_before:
                    hidden_states = blk(
                        hidden_states,
                        None,
                        enc,
                        enc_mask,
                        timestep_proj,
                        mid_h,
                        mid_w,
                        rope,
                    )
                for blk in self.tr.transformer_blocks:
                    hidden_states = blk(
                        hidden_states,
                        None,
                        enc,
                        enc_mask,
                        timestep_proj,
                        mid_h,
                        mid_w,
                        rope,
                    )
                for blk in self.tr.full_attention_blocks_after:
                    hidden_states = blk(
                        hidden_states,
                        None,
                        enc,
                        enc_mask,
                        timestep_proj,
                        mid_h,
                        mid_w,
                        rope,
                    )

            hidden_states = hidden_states[:, :target_tokens]
            h = hidden_states.transpose(1, 2).reshape(
                batch_size, self.tr.inner_dim, mid_h, mid_w
            )
            h = self.tr.dl2_upsample1(h)
            for blk, fuse, skip in zip(
                self.tr.dl2_up_blocks_L1,
                self.tr.dl2_skip_fuse_L1,
                reversed(skips_l1),
            ):
                h = blk(fuse(torch.cat([h, skip], dim=1)), film_t)

            h = self.tr.dl2_upsample0(h)
            for blk, fuse, skip in zip(
                self.tr.dl2_up_blocks_L0,
                self.tr.dl2_skip_fuse_L0,
                reversed(skips_l0),
            ):
                h = blk(fuse(torch.cat([h, skip], dim=1)), film_t)

            return self.tr.dl2_unpatch(h)

    return _TransformerDownWrapper(tr_mod).eval(), _TransformerCoreWrapper(
        tr_mod
    ).eval()


def _build_text_encoder_wrapper(text_encoder_mod: Any):
    """Build ONNX export wrapper for the Qwen3.5 text backbone."""
    import torch
    import torch.nn as nn

    class _QwenTextEncoderWrapper(nn.Module):
        def __init__(self, text_enc):
            super().__init__()
            backbone = getattr(text_enc, "model", None)
            lm = getattr(backbone, "language_model", None) if backbone else None
            self.lm = lm if lm is not None else backbone
            self._is_lm = lm is not None

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor
        ) -> torch.Tensor:
            if self._is_lm:
                return self.lm(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state
            return self.lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=None,
                image_grid_thw=None,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )[0]

    return _QwenTextEncoderWrapper(text_encoder_mod).eval()


def _compress_large_embeddings_fp16(
    model: Any, *, min_elements: int = 1_000_000
) -> int:
    """Store huge Gather embedding tables (e.g. Qwen3.5 248K vocab) in FP16 + Cast->FP32.

    Halves disk size (~1.0 GiB -> ~508 MiB) with negligible (<5e-4) embedding error
    while keeping downstream graph inputs and math in FP32/INT8. Uses O(N) index
    updates to avoid multi-GB protobuf byte comparisons.
    """
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    init_index_map = {init.name: idx for idx, init in enumerate(graph.initializer)}
    converted = 0
    new_nodes: List[Any] = []

    for node in list(graph.node):
        new_nodes.append(node)
        if node.op_type != "Gather" or not node.input:
            continue
        weight_name = node.input[0]
        init_idx = init_index_map.get(weight_name)
        if init_idx is None:
            continue
        init = graph.initializer[init_idx]
        if init.data_type != TensorProto.FLOAT:
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < min_elements:
            continue

        fp16_arr = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
        fp16_name = f"{weight_name}__fp16"
        fp16_init = numpy_helper.from_array(fp16_arr, name=fp16_name)
        graph.initializer[init_idx].CopyFrom(fp16_init)
        init_index_map[fp16_name] = init_idx
        del init_index_map[weight_name]

        orig_out = node.output[0]
        gather_fp16_out = f"{orig_out}__fp16"
        node.input[0] = fp16_name
        node.output[0] = gather_fp16_out

        cast_node = helper.make_node(
            "Cast",
            inputs=[gather_fp16_out],
            outputs=[orig_out],
            to=TensorProto.FLOAT,
            name=f"{node.name or 'Gather'}_cast_fp32",
        )
        new_nodes.append(cast_node)
        converted += 1

    if converted > 0:
        del graph.node[:]
        graph.node.extend(new_nodes)

    return converted


def convert_onnx_to_safe_fp16(
    src_path: Path,
    dst_path: Path,
    *,
    keep_io_fp32: bool = True,
    delete_source: bool = False,
) -> int:
    """Convert an ONNX model to numerically-safe mixed-precision FP16.

    Converts MatMul/Gemm/Conv/Gather weight initializers to FP16 with FP32
    boundary casts in O(N), preserving FP32 accumulations in normalization,
    softmax, division, exp, cumsum, and linear attention.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path), load_external_data=True)
    if delete_source and src_path.resolve() != dst_path.resolve():
        _remove_onnx_and_data(src_path)
    graph = model.graph

    consumers: Dict[str, list[Any]] = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    safe_weight_ops = frozenset({"MatMul", "Gemm", "Conv", "Gather"})
    cast_nodes: List[Any] = []

    for init_idx in range(len(graph.initializer)):
        init = graph.initializer[init_idx]
        if init.data_type != TensorProto.FLOAT:
            continue
        used_by = consumers.get(init.name, [])
        if not used_by:
            continue
        if not all(n.op_type in safe_weight_ops for n in used_by):
            continue
        arr = numpy_helper.to_array(init)
        if arr.size < 256:
            continue
        if not np.all(np.isfinite(arr)):
            continue
        if float(np.max(np.abs(arr))) > 65000.0:
            continue

        orig_name = init.name
        fp16_name = f"{orig_name}__fp16"
        fp16_init = numpy_helper.from_array(
            np.clip(arr, -65504.0, 65504.0).astype(np.float16), name=fp16_name
        )
        graph.initializer[init_idx].CopyFrom(fp16_init)

        cast_nodes.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[orig_name],
                to=TensorProto.FLOAT,
                name=f"dequant_fp16_{init_idx}",
            )
        )

    if cast_nodes:
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

    if not keep_io_fp32:
        logger.debug(
            "keep_io_fp32=False requested; I/O remains FP32 for boundary safety"
        )
    logger.debug(
        "Converted %d weight initializers to FP16 in %s",
        len(cast_nodes),
        src_path.name,
    )
    return _save_onnx_clean(model, dst_path)


def quantize_onnx_weight_only_int8(
    src_path: Path,
    dst_path: Path,
    *,
    protect_leaf_heads: bool = True,
    compress_embeddings_fp16: bool = True,
    min_elements: int = 1024,
    delete_source: bool = False,
) -> int:
    """Apply weight-only per-channel symmetric INT8 (W8A32) quantization in memory.

    Quantizes 2-D ``MatMul`` and ``Gemm`` weight initializers to ``INT8`` with
    per-output-channel symmetric scales and inserts standard opset-13+
    ``DequantizeLinear(axis=...)`` nodes while keeping all activations in FP32.

    Unlike A8W8 dynamic activation quantization (which clips large LLM outlier
    channels in Qwen3.5 and degrades embedding cosine similarity to ~0.87),
    W8A32 achieves ~3x size reduction while retaining >0.996 valid-token cosine
    similarity on the real 24-layer Qwen3.5-0.8B text backbone.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path), load_external_data=True)
    if delete_source and src_path.resolve() != dst_path.resolve():
        _remove_onnx_and_data(src_path)

    if compress_embeddings_fp16:
        _compress_large_embeddings_fp16(model)

    graph = model.graph
    init_index_map = {init.name: idx for idx, init in enumerate(graph.initializer)}
    consumers: Dict[str, List[Any]] = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    def _gemm_trans_b(node: Any) -> int:
        for attr in node.attribute:
            if attr.name == "transB":
                return int(attr.i)
        return 0

    def _target_axis_for_node(node: Any) -> Optional[int]:
        if node.op_type == "MatMul":
            return 1
        if node.op_type == "Gemm":
            return 0 if _gemm_trans_b(node) == 1 else 1
        return None

    # Map weight initializer name -> dequantized tensor output name once created.
    dequant_out_map: Dict[str, str] = {}
    extra_inits: List[Any] = []
    new_nodes: List[Any] = []
    quantized_weights = 0

    for node in list(graph.node):
        axis = _target_axis_for_node(node)
        if axis is None or len(node.input) < 2:
            new_nodes.append(node)
            continue

        if protect_leaf_heads:
            low_name = (node.name or "").lower()
            if any(pat in low_name for pat in _INT8_PROTECTED_SUBSTRINGS):
                new_nodes.append(node)
                continue

        weight_name = node.input[1]
        if weight_name in dequant_out_map:
            node.input[1] = dequant_out_map[weight_name]
            new_nodes.append(node)
            continue

        init_idx = init_index_map.get(weight_name)
        if init_idx is None:
            new_nodes.append(node)
            continue

        used_by = consumers.get(weight_name, [])
        if not used_by or not all(
            _target_axis_for_node(c) == axis
            and len(c.input) >= 2
            and c.input[1] == weight_name
            for c in used_by
        ):
            new_nodes.append(node)
            continue

        init = graph.initializer[init_idx]
        if init.data_type != TensorProto.FLOAT or len(init.dims) != 2:
            new_nodes.append(node)
            continue

        arr = numpy_helper.to_array(init)
        if arr.size < min_elements or not np.all(np.isfinite(arr)):
            new_nodes.append(node)
            continue

        reduce_axis = 0 if axis == 1 else 1
        scale = np.max(np.abs(arr), axis=reduce_axis) / 127.0
        scale = np.maximum(scale, 1e-8).astype(np.float32)
        if axis == 1:
            q_arr = np.clip(np.round(arr / scale[None, :]), -127, 127).astype(np.int8)
        else:
            q_arr = np.clip(np.round(arr / scale[:, None]), -127, 127).astype(np.int8)
        zp_arr = np.zeros((int(arr.shape[axis]),), dtype=np.int8)

        q_name = f"{weight_name}__w8"
        s_name = f"{weight_name}__w8_scale"
        zp_name = f"{weight_name}__w8_zp"
        dq_out = f"{weight_name}__w8_dq"

        graph.initializer[init_idx].CopyFrom(
            numpy_helper.from_array(q_arr, name=q_name)
        )
        extra_inits.append(numpy_helper.from_array(scale, name=s_name))
        extra_inits.append(numpy_helper.from_array(zp_arr, name=zp_name))

        dq_node = helper.make_node(
            "DequantizeLinear",
            inputs=[q_name, s_name, zp_name],
            outputs=[dq_out],
            axis=int(axis),
            name=f"dequant_w8_{quantized_weights}",
        )
        new_nodes.append(dq_node)
        node.input[1] = dq_out
        new_nodes.append(node)
        dequant_out_map[weight_name] = dq_out
        quantized_weights += 1

    if quantized_weights > 0:
        graph.initializer.extend(extra_inits)
        del graph.node[:]
        graph.node.extend(new_nodes)

    logger.debug(
        "Weight-only W8A32 quantized %d linear layers in %s",
        quantized_weights,
        src_path.name,
    )
    return _save_onnx_clean(model, dst_path)


def quantize_onnx_component(
    src_path: Path,
    dst_path: Path,
    *,
    protect_leaf_heads: bool = True,
    compress_embeddings_fp16: bool = True,
    delete_source: bool = False,
) -> int:
    """Apply leaf-head-protected dynamic INT8 (QUInt8) quantization in memory.

    Uses ``ONNXQuantizer`` directly on the loaded ``ModelProto`` instead of
    ``quantize_dynamic``'s file-duplicating ``infer_shapes_path`` wrapper,
    avoiding >2 GiB protobuf crashes and redundant multi-GB temporary disk copies.
    """
    import onnx
    from onnxruntime.quantization import QuantType, QuantizationMode
    from onnxruntime.quantization.onnx_quantizer import ONNXQuantizer

    model = onnx.load(str(src_path), load_external_data=True)
    if delete_source and src_path.resolve() != dst_path.resolve():
        _remove_onnx_and_data(src_path)

    nodes_to_exclude: List[str] = []
    if protect_leaf_heads:
        for node in model.graph.node:
            low_name = (node.name or "").lower()
            if any(pat in low_name for pat in _INT8_PROTECTED_SUBSTRINGS):
                nodes_to_exclude.append(node.name)

    if compress_embeddings_fp16:
        _compress_large_embeddings_fp16(model)

    quantizer = ONNXQuantizer(
        model,
        per_channel=True,
        reduce_range=False,
        mode=QuantizationMode.IntegerOps,
        static=False,
        weight_qType=QuantType.QUInt8,
        activation_qType=QuantType.QUInt8,
        tensors_range=None,
        nodes_to_quantize=[],
        nodes_to_exclude=nodes_to_exclude,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    quantizer.quantize_model()
    return _save_onnx_clean(quantizer.model.model, dst_path)


def _copy_tokenizer_files(src_bundle_dir: Path, dst_dir: Path) -> None:
    src_tok = src_bundle_dir / "tokenizer"
    if not src_tok.is_dir():
        return
    dst_tok = dst_dir / "tokenizer"
    dst_tok.mkdir(parents=True, exist_ok=True)
    for item in src_tok.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_tok / item.name)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
    if denom < 1e-12:
        return 1.0 if float(np.max(np.abs(a_f - b_f))) < 1e-6 else 0.0
    return float(np.dot(a_f, b_f) / denom)


def _check_export_dependencies() -> None:
    missing: List[str] = []
    for mod in ("torch", "onnx", "onnxruntime", "diffusers", "transformers"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        raise ImageEditingError(
            "DreamLite2 ONNX export requires: "
            + ", ".join(missing)
            + ". Install with: uv pip install -e '.[gui,image_editing]' onnx onnxruntime"
        )


def _export_component_fp32(
    wrapper,
    dummy_args: tuple,
    work_dir: Path,
    filename: str,
    *,
    opset: int,
    input_names: List[str],
    output_names: List[str],
    dynamic_axes: Dict[str, Dict[int, str]],
) -> tuple[Path, int]:
    """Export one wrapper to a consolidated FP32 ONNX file without redundant copies."""
    import onnx

    raw_dir = work_dir / f"raw_{Path(filename).stem}"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_path = raw_dir / filename
    _torch_onnx_export_legacy(
        wrapper,
        dummy_args,
        raw_path,
        opset=opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    clean_path = work_dir / filename
    entries = list(raw_dir.iterdir())
    if len(entries) == 1 and entries[0] == raw_path:
        # Single self-contained ONNX file: move atomically in O(1) with zero extra disk usage.
        os.replace(raw_path, clean_path)
        shutil.rmtree(raw_dir, ignore_errors=True)
        return clean_path, _file_plus_data_size_bytes(clean_path)

    # Multi-shard external export (>2 GiB): load into RAM, immediately delete shards, then consolidate.
    loaded = onnx.load(str(raw_path), load_external_data=True)
    shutil.rmtree(raw_dir, ignore_errors=True)
    size_bytes = _save_onnx_clean(loaded, clean_path)
    del loaded
    return clean_path, size_bytes


def verify_dreamlite2_onnx_bundle(
    pipe: Any,
    onnx_dir: str | Path,
    *,
    text_seq_len: int = 300,
) -> Dict[str, Dict[str, Any]]:
    """Verify numerical parity between a PyTorch DreamLite2 pipeline and an exported ONNX bundle."""
    import onnxruntime as ort
    import torch

    out_dir = Path(onnx_dir).expanduser().resolve()
    manifest = json.loads(
        (out_dir / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    results: Dict[str, Dict[str, Any]] = {}

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def _metrics(ref: np.ndarray, got: np.ndarray) -> Dict[str, Any]:
        diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
        return {
            "finite": bool(np.all(np.isfinite(got))),
            "max_abs_diff": float(np.max(diff)),
            "mean_abs_diff": float(np.mean(diff)),
            "cosine_similarity": _cosine_similarity(ref, got),
            "output_shape": list(got.shape),
        }

    # 1. VAE encoder + decoder
    vae_enc_path = out_dir / "vae_encoder.onnx"
    vae_dec_path = out_dir / "vae_decoder.onnx"
    if (
        getattr(pipe, "vae", None) is not None
        and vae_enc_path.is_file()
        and vae_dec_path.is_file()
    ):
        rng = np.random.default_rng(1234)
        px_np = rng.uniform(-1.0, 1.0, size=(1, 3, 64, 64)).astype(np.float32)
        px_t = torch.from_numpy(px_np)
        shift = float(pipe.vae.config.get("shift_factor", 0.0) or 0.0)
        scale = float(pipe.vae.config.get("scaling_factor", 1.0) or 1.0)
        with torch.inference_mode():
            pt_lat = ((pipe.vae.encode(px_t).latent - shift) * scale).float().numpy()
            pt_dec = (
                pipe.vae.decode(
                    torch.from_numpy(pt_lat) / scale + shift, return_dict=False
                )[0]
                .float()
                .numpy()
            )
        s_enc = ort.InferenceSession(
            str(vae_enc_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        s_dec = ort.InferenceSession(
            str(vae_dec_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        ort_lat = s_enc.run(None, {"pixel_values": px_np})[0]
        ort_dec = s_dec.run(None, {"latent": pt_lat})[0]
        results["vae_encoder"] = _metrics(pt_lat, ort_lat)
        results["vae_decoder"] = _metrics(pt_dec, ort_dec)

    # 2. Transformer Down + Core (verify BOTH T2I AND Edit/Ref parity!)
    down_path = out_dir / "transformer_down.onnx"
    core_path = out_dir / "transformer_core.onnx"
    if (
        getattr(pipe, "transformer", None) is not None
        and down_path.is_file()
        and core_path.is_file()
    ):
        tr = pipe.transformer
        in_ch = int(tr.config.in_channels)
        cap_ch = int(tr.config.caption_channels)
        down_blocks = int(manifest["transformer"]["down_blocks"])
        up_blocks = int(manifest["transformer"]["up_blocks"])

        rng = np.random.default_rng(5678)
        lat_np = rng.standard_normal((1, in_ch, 12, 8)).astype(np.float32) * 0.2
        ref_np = rng.standard_normal((in_ch, 12, 8)).astype(np.float32) * 0.2
        enc_np = rng.standard_normal((1, 12, cap_ch)).astype(np.float32) * 0.2
        mask_np = np.ones((1, 12), dtype=np.int64)
        mask_np[0, 9:] = 0
        t_np = np.array([500.0], dtype=np.float32)

        s_down = ort.InferenceSession(
            str(down_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        s_core = ort.InferenceSession(
            str(core_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        down_out = s_down.run(None, {"hidden_states": lat_np, "timestep": t_np})
        tokens, film_t = down_out[0], down_out[1]
        skips_l0 = down_out[2 : 2 + down_blocks]
        skips_l1 = down_out[2 + down_blocks : 2 + down_blocks + down_blocks]

        with torch.inference_mode():
            pt_t2i = (
                tr(
                    hidden_states=torch.from_numpy(lat_np),
                    encoder_hidden_states=torch.from_numpy(enc_np),
                    encoder_attention_mask=torch.from_numpy(mask_np),
                    timestep=torch.from_numpy(t_np),
                    return_dict=False,
                )[0]
                .float()
                .numpy()
            )
            cos_t, sin_t = tr._get_rope(3, 2, "cpu", torch.float32)
            cos_t_np = cos_t.unsqueeze(0).numpy()
            sin_t_np = sin_t.unsqueeze(0).numpy()

        core_feed = {
            "packed_tokens": tokens,
            "film_t": film_t,
            "encoder_hidden_states": enc_np,
            "encoder_attention_mask": mask_np,
            "timestep": t_np,
            "rope_cos": cos_t_np,
            "rope_sin": sin_t_np,
        }
        for i in range(up_blocks):
            core_feed[f"skip_l0_{i}"] = skips_l0[i]
            core_feed[f"skip_l1_{i}"] = skips_l1[i]
        ort_t2i = s_core.run(None, core_feed)[0]
        results["transformer_t2i"] = _metrics(pt_t2i, ort_t2i)

        # Edit parity with 1 reference latent
        ref_pack = {
            "latents": [torch.from_numpy(ref_np)],
            "batch_idx": torch.tensor([0], dtype=torch.long),
            "slot_idx": torch.tensor([0], dtype=torch.long),
            "batch_size": 1,
            "num_ref": 1,
        }
        with torch.inference_mode():
            pt_edit = (
                tr(
                    hidden_states=torch.from_numpy(lat_np),
                    encoder_hidden_states=torch.from_numpy(enc_np),
                    encoder_attention_mask=torch.from_numpy(mask_np),
                    timestep=torch.from_numpy(t_np),
                    ref_latents=ref_pack,
                    return_dict=False,
                )[0]
                .float()
                .numpy()
            )
            cos_e, sin_e = tr._get_packed_edit_rope(
                1, 3, 2, [[(3, 2)]], "cpu", torch.float32
            )
        ref_tok = s_down.run(None, {"hidden_states": ref_np[None], "timestep": t_np})[0]
        core_edit_feed = dict(core_feed)
        core_edit_feed["packed_tokens"] = np.concatenate([tokens, ref_tok], axis=1)
        core_edit_feed["rope_cos"] = cos_e.numpy()
        core_edit_feed["rope_sin"] = sin_e.numpy()
        ort_edit = s_core.run(None, core_edit_feed)[0]
        results["transformer_edit"] = _metrics(pt_edit, ort_edit)

    # 3. Text encoder (if exported)
    text_enc_path = out_dir / "text_encoder.onnx"
    if text_enc_path.is_file() and getattr(pipe, "text_encoder", None) is not None:
        vocab = int(
            getattr(pipe.text_encoder.config.get_text_config(), "vocab_size", 100)
        )
        rng = np.random.default_rng(9012)
        ids_np = rng.integers(
            1, max(2, min(vocab, 1000)), size=(1, int(text_seq_len)), dtype=np.int64
        )
        msk_np = np.ones((1, int(text_seq_len)), dtype=np.int64)
        valid_len = min(120, int(text_seq_len) - 1)
        msk_np[0, valid_len:] = 0
        with torch.inference_mode():
            pt_text_out = (
                pipe.text_encoder.model(
                    input_ids=torch.from_numpy(ids_np),
                    attention_mask=torch.from_numpy(msk_np),
                    pixel_values=None,
                    image_grid_thw=None,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )[0]
                .float()
                .numpy()
            )
        sess_text = ort.InferenceSession(
            str(text_enc_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        ort_text_out = sess_text.run(
            None, {"input_ids": ids_np, "attention_mask": msk_np}
        )[0]
        # DreamLite2 discards padding tokens immediately via attention_mask.bool(),
        # so evaluate primary parity on the valid (unmasked) token embeddings.
        text_metrics = _metrics(
            pt_text_out[:, :valid_len, :], ort_text_out[:, :valid_len, :]
        )
        text_metrics["full_cosine_similarity"] = _cosine_similarity(
            pt_text_out, ort_text_out
        )
        text_metrics["output_shape"] = list(ort_text_out.shape)
        results["text_encoder"] = text_metrics

    return results


def benchmark_dreamlite2_onnx(
    pipe: Any,
    onnx_dir: str | Path,
    *,
    latent_size: tuple[int, int] = (32, 32),
    text_seq_len: int = 300,
    runs: int = 2,
) -> Dict[str, Any]:
    """Benchmark PyTorch FP32 CPU vs. exported ONNX Runtime per component."""
    import onnxruntime as ort
    import torch

    from .onnx_pipeline import create_ort_session

    out_dir = Path(onnx_dir).expanduser().resolve()
    manifest = json.loads(
        (out_dir / ONNX_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    bench: Dict[str, Any] = {}
    rng = np.random.default_rng(42)

    if (
        getattr(pipe, "transformer", None) is not None
        and (out_dir / "transformer_core.onnx").is_file()
    ):
        h_lat, w_lat = int(latent_size[0]), int(latent_size[1])
        in_ch = int(pipe.transformer.config.in_channels)
        cap_ch = int(pipe.transformer.config.caption_channels)
        down_blocks = int(manifest["transformer"]["down_blocks"])
        up_blocks = int(manifest["transformer"]["up_blocks"])

        lat_np = rng.standard_normal((1, in_ch, h_lat, w_lat)).astype(np.float32) * 0.2
        enc_np = rng.standard_normal((1, 48, cap_ch)).astype(np.float32) * 0.2
        mask_np = np.ones((1, 48), dtype=np.int64)
        t_np = np.array([500.0], dtype=np.float32)

        with torch.inference_mode():
            lat_t = torch.from_numpy(lat_np)
            enc_t = torch.from_numpy(enc_np)
            mask_t = torch.from_numpy(mask_np)
            t_t = torch.from_numpy(t_np)
            _ = pipe.transformer(
                hidden_states=lat_t,
                encoder_hidden_states=enc_t,
                encoder_attention_mask=mask_t,
                timestep=t_t,
                return_dict=False,
            )
            t0 = time.perf_counter()
            for _ in range(max(1, int(runs))):
                _ = pipe.transformer(
                    hidden_states=lat_t,
                    encoder_hidden_states=enc_t,
                    encoder_attention_mask=mask_t,
                    timestep=t_t,
                    return_dict=False,
                )
            pt_tr_ms = ((time.perf_counter() - t0) / max(1, int(runs))) * 1000.0

        s_down = create_ort_session(out_dir / "transformer_down.onnx", provider="cpu")
        s_core = create_ort_session(out_dir / "transformer_core.onnx", provider="cpu")
        mid_h, mid_w = h_lat // 4, w_lat // 4
        with torch.inference_mode():
            cos_t, sin_t = pipe.transformer._get_rope(
                mid_h, mid_w, "cpu", torch.float32
            )
        cos_np = cos_t.unsqueeze(0).numpy()
        sin_np = sin_t.unsqueeze(0).numpy()

        def _run_ort_tr():
            d_out = s_down.run(None, {"hidden_states": lat_np, "timestep": t_np})
            feed = {
                "packed_tokens": d_out[0],
                "film_t": d_out[1],
                "encoder_hidden_states": enc_np,
                "encoder_attention_mask": mask_np,
                "timestep": t_np,
                "rope_cos": cos_np,
                "rope_sin": sin_np,
            }
            for i in range(up_blocks):
                feed[f"skip_l0_{i}"] = d_out[2 + i]
                feed[f"skip_l1_{i}"] = d_out[2 + down_blocks + i]
            return s_core.run(None, feed)[0]

        _run_ort_tr()
        t0 = time.perf_counter()
        for _ in range(max(1, int(runs))):
            _run_ort_tr()
        ort_tr_ms = ((time.perf_counter() - t0) / max(1, int(runs))) * 1000.0

        bench.update(
            {
                "latent_size": [h_lat, w_lat],
                "transformer_step_pytorch_ms": round(pt_tr_ms, 2),
                "transformer_step_onnx_ms": round(ort_tr_ms, 2),
                "transformer_speedup_x": round(pt_tr_ms / max(ort_tr_ms, 1e-6), 2),
            }
        )

        vae_dec = out_dir / "vae_decoder.onnx"
        if getattr(pipe, "vae", None) is not None and vae_dec.is_file():
            s_dec = create_ort_session(vae_dec, provider="cpu")
            with torch.inference_mode():
                _ = pipe.vae.decode(lat_t, return_dict=False)
                t0 = time.perf_counter()
                for _ in range(max(1, int(runs))):
                    _ = pipe.vae.decode(lat_t, return_dict=False)
                pt_vae_ms = ((time.perf_counter() - t0) / max(1, int(runs))) * 1000.0
            s_dec.run(None, {"latent": lat_np})
            t0 = time.perf_counter()
            for _ in range(max(1, int(runs))):
                s_dec.run(None, {"latent": lat_np})
            ort_vae_ms = ((time.perf_counter() - t0) / max(1, int(runs))) * 1000.0
            bench["vae_decode_pytorch_ms"] = round(pt_vae_ms, 2)
            bench["vae_decode_onnx_ms"] = round(ort_vae_ms, 2)
            bench["vae_decode_speedup_x"] = round(pt_vae_ms / max(ort_vae_ms, 1e-6), 2)

    te_path = out_dir / "text_encoder.onnx"
    if getattr(pipe, "text_encoder", None) is not None and te_path.is_file():
        vocab = int(
            getattr(pipe.text_encoder.config.get_text_config(), "vocab_size", 100)
        )
        ids_np = rng.integers(
            1, max(2, min(vocab, 1000)), size=(1, int(text_seq_len)), dtype=np.int64
        )
        msk_np = np.ones((1, int(text_seq_len)), dtype=np.int64)
        msk_np[0, min(120, int(text_seq_len) - 1) :] = 0
        with torch.inference_mode():
            ids_t = torch.from_numpy(ids_np)
            msk_t = torch.from_numpy(msk_np)
            _ = pipe.text_encoder.model(
                input_ids=ids_t,
                attention_mask=msk_t,
                pixel_values=None,
                image_grid_thw=None,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
            t0 = time.perf_counter()
            for _ in range(max(1, int(runs))):
                _ = pipe.text_encoder.model(
                    input_ids=ids_t,
                    attention_mask=msk_t,
                    pixel_values=None,
                    image_grid_thw=None,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            pt_te_ms = ((time.perf_counter() - t0) / max(1, int(runs))) * 1000.0
        s_te = create_ort_session(te_path, provider="cpu")
        s_te.run(None, {"input_ids": ids_np, "attention_mask": msk_np})
        t0 = time.perf_counter()
        for _ in range(max(1, int(runs))):
            s_te.run(None, {"input_ids": ids_np, "attention_mask": msk_np})
        ort_te_ms = ((time.perf_counter() - t0) / max(1, int(runs))) * 1000.0
        bench["text_encoder_pytorch_ms"] = round(pt_te_ms, 2)
        bench["text_encoder_onnx_ms"] = round(ort_te_ms, 2)
        bench["text_encoder_speedup_x"] = round(pt_te_ms / max(ort_te_ms, 1e-6), 2)

    _ = ort.__version__
    return bench


def _export_vae_stage(
    *,
    pipeline: Any,
    src_bundle_dir: Optional[Path],
    work_dir: Path,
    out_dir: Path,
    opset: int,
    vae_mode: str,
    finalize_fn: Callable[[str, Path, int, Path, str], None],
    emit_fn: Callable[[str, int, int], None],
    check_cancel: Callable[[], None],
    total_steps: int,
) -> tuple[Any, Dict[str, Any]]:
    """Load TAEF2 VAE and export both encoder and decoder ONNX subgraphs."""
    import torch
    from .pipeline import _read_vae_config
    from .taef2 import load_taef2

    check_cancel()
    if pipeline is not None:
        vae_mod = pipeline.vae.to(device="cpu", dtype=torch.float32).eval()
    else:
        assert src_bundle_dir is not None
        vae_dir = src_bundle_dir / "vae"
        scale_f, shift_f, lat_ch = _read_vae_config(vae_dir)
        vae_mod = (
            load_taef2(
                str(vae_dir / "diffusion_pytorch_model.safetensors"),
                scaling_factor=scale_f,
                shift_factor=shift_f,
                latent_channels=lat_ch,
            )
            .to(device="cpu", dtype=torch.float32)
            .eval()
        )

    vae_meta = {
        "scaling_factor": float(vae_mod.config.get("scaling_factor", 1.137) or 1.137),
        "shift_factor": float(vae_mod.config.get("shift_factor", 0.0) or 0.0),
        "latent_channels": int(vae_mod.config.get("latent_channels", 32) or 32),
    }
    vae_enc_w, vae_dec_w = _build_vae_wrappers(vae_mod)

    emit_fn("Exporting TAEF2 VAE encoder…", 1, total_steps)
    dummy_px = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    fp32_enc, enc_bytes = _export_component_fp32(
        vae_enc_w,
        (dummy_px,),
        work_dir,
        "vae_encoder.onnx",
        opset=opset,
        input_names=["pixel_values"],
        output_names=["latent"],
        dynamic_axes={
            "pixel_values": {0: "batch", 2: "height", 3: "width"},
            "latent": {0: "batch", 2: "latent_h", 3: "latent_w"},
        },
    )
    finalize_fn(
        "vae_encoder", fp32_enc, enc_bytes, out_dir / "vae_encoder.onnx", vae_mode
    )

    check_cancel()
    emit_fn("Exporting TAEF2 VAE decoder…", 2, total_steps)
    dummy_lat_small = torch.randn(
        1, vae_meta["latent_channels"], 8, 8, dtype=torch.float32
    )
    fp32_dec, dec_bytes = _export_component_fp32(
        vae_dec_w,
        (dummy_lat_small,),
        work_dir,
        "vae_decoder.onnx",
        opset=opset,
        input_names=["latent"],
        output_names=["sample"],
        dynamic_axes={
            "latent": {0: "batch", 2: "latent_h", 3: "latent_w"},
            "sample": {0: "batch", 2: "height", 3: "width"},
        },
    )
    finalize_fn(
        "vae_decoder", fp32_dec, dec_bytes, out_dir / "vae_decoder.onnx", vae_mode
    )
    return vae_mod, vae_meta


def _export_transformer_stage(
    *,
    pipeline: Any,
    src_bundle_dir: Optional[Path],
    work_dir: Path,
    out_dir: Path,
    opset: int,
    tr_mode: str,
    finalize_fn: Callable[[str, Path, int, Path, str], None],
    emit_fn: Callable[[str, int, int], None],
    check_cancel: Callable[[], None],
    total_steps: int,
) -> tuple[Any, Dict[str, Any]]:
    """Load DreamLite2 Hybrid U-DiT and export Down wing + Core ONNX subgraphs."""
    import torch
    from .pipeline_common import load_model_config, load_transformer

    check_cancel()
    if pipeline is not None:
        tr = pipeline.transformer.to(device="cpu", dtype=torch.float32).eval()
    else:
        assert src_bundle_dir is not None
        tr_dir = src_bundle_dir / "transformer"
        tr_cfg, _ = load_model_config(tr_dir / "config.json")
        tr = load_transformer(
            tr_dir / "diffusion_pytorch_model.safetensors",
            tr_cfg,
            "cpu",
            torch.float32,
        )

    in_ch = int(tr.config.in_channels)
    cap_ch = int(tr.config.caption_channels)
    head_dim = int(tr.config.attention_head_dim)
    down_blocks = len(tr.dl2_down_blocks_L0)
    up_blocks = len(tr.dl2_up_blocks_L0)
    tr_meta = {
        "in_channels": in_ch,
        "out_channels": int(tr.config.out_channels or in_ch),
        "inner_dim": int(tr.inner_dim),
        "caption_channels": cap_ch,
        "attention_head_dim": head_dim,
        "down_blocks": down_blocks,
        "up_blocks": up_blocks,
        "use_rope": bool(tr.use_rope),
        "rope_theta": float(tr.rope_theta),
        "rope_axes_dim": (
            list(tr.rope_axes_dim) if tr.rope_axes_dim is not None else None
        ),
        "ref_t_scale": int(tr.ref_t_scale),
        "timestep_scale": float(tr.config.get("timestep_scale", 1.0) or 1.0),
    }
    tr_down_w, tr_core_w = _build_transformer_wrappers(tr)

    emit_fn(
        f"Exporting DreamLite2 Transformer Down wing ({tr_mode.upper()})…",
        3,
        total_steps,
    )
    dummy_lat = torch.randn(2, in_ch, 8, 8, dtype=torch.float32)
    dummy_t = torch.tensor([500.0, 250.0], dtype=torch.float32)
    down_out_names = (
        ["middle_tokens", "film_t"]
        + [f"skip_l0_{i}" for i in range(down_blocks)]
        + [f"skip_l1_{i}" for i in range(down_blocks)]
    )
    down_dyn: Dict[str, Dict[int, str]] = {
        "hidden_states": {0: "batch", 2: "latent_h", 3: "latent_w"},
        "timestep": {0: "batch"},
        "middle_tokens": {0: "batch", 1: "mid_tokens"},
        "film_t": {0: "batch"},
    }
    for i in range(down_blocks):
        down_dyn[f"skip_l0_{i}"] = {0: "batch", 2: "latent_h", 3: "latent_w"}
        down_dyn[f"skip_l1_{i}"] = {0: "batch", 2: "half_h", 3: "half_w"}

    fp32_down, down_bytes = _export_component_fp32(
        tr_down_w,
        (dummy_lat, dummy_t),
        work_dir,
        "transformer_down.onnx",
        opset=opset,
        input_names=["hidden_states", "timestep"],
        output_names=down_out_names,
        dynamic_axes=down_dyn,
    )
    finalize_fn(
        "transformer_down",
        fp32_down,
        down_bytes,
        out_dir / "transformer_down.onnx",
        tr_mode,
    )

    check_cancel()
    emit_fn(
        f"Exporting DreamLite2 Transformer Core ({tr_mode.upper()})…",
        4,
        total_steps,
    )
    with torch.inference_mode():
        d_tok, d_film, *d_skips = tr_down_w(dummy_lat, dummy_t)
        d_packed = torch.cat([d_tok, d_tok], dim=1)
    d_enc = torch.randn(2, 12, cap_ch, dtype=torch.float32)
    d_mask = torch.ones(2, 12, dtype=torch.long)
    d_mask[0, 8:] = 0
    d_cos = torch.ones(2, d_packed.shape[1], head_dim, dtype=torch.float32)
    d_sin = torch.zeros(2, d_packed.shape[1], head_dim, dtype=torch.float32)

    core_in_names = (
        [
            "packed_tokens",
            "film_t",
            "encoder_hidden_states",
            "encoder_attention_mask",
            "timestep",
            "rope_cos",
            "rope_sin",
        ]
        + [f"skip_l0_{i}" for i in range(up_blocks)]
        + [f"skip_l1_{i}" for i in range(up_blocks)]
    )
    core_dyn: Dict[str, Dict[int, str]] = {
        "packed_tokens": {0: "batch", 1: "total_tokens"},
        "film_t": {0: "batch"},
        "encoder_hidden_states": {0: "batch", 1: "text_len"},
        "encoder_attention_mask": {0: "batch", 1: "text_len"},
        "timestep": {0: "batch"},
        "rope_cos": {0: "batch", 1: "total_tokens"},
        "rope_sin": {0: "batch", 1: "total_tokens"},
        "sample": {0: "batch", 2: "latent_h", 3: "latent_w"},
    }
    for i in range(up_blocks):
        core_dyn[f"skip_l0_{i}"] = {0: "batch", 2: "latent_h", 3: "latent_w"}
        core_dyn[f"skip_l1_{i}"] = {0: "batch", 2: "half_h", 3: "half_w"}

    fp32_core, core_bytes = _export_component_fp32(
        tr_core_w,
        (d_packed, d_film, d_enc, d_mask, dummy_t, d_cos, d_sin, *d_skips),
        work_dir,
        "transformer_core.onnx",
        opset=opset,
        input_names=core_in_names,
        output_names=["sample"],
        dynamic_axes=core_dyn,
    )
    finalize_fn(
        "transformer_core",
        fp32_core,
        core_bytes,
        out_dir / "transformer_core.onnx",
        tr_mode,
    )
    return tr, tr_meta


def _prepare_tokenizer_and_scheduler_meta(
    *,
    pipeline: Any,
    src_bundle_dir: Optional[Path],
    out_dir: Path,
) -> tuple[int, Dict[str, Any]]:
    """Copy tokenizer artifacts and return ``(pad_token_id, scheduler_config)``."""
    from .pipeline_common import build_scheduler

    pad_token_id = 0
    if src_bundle_dir is not None:
        _copy_tokenizer_files(src_bundle_dir, out_dir)
        tok_cfg_path = src_bundle_dir / "tokenizer" / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            try:
                tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                if tcfg.get("pad_token_id") is not None:
                    pad_token_id = int(tcfg["pad_token_id"])
            except (OSError, ValueError, TypeError):
                logger.debug("Could not parse tokenizer_config.json", exc_info=True)
        if pad_token_id == 0:
            try:
                import transformers

                tmp_tok = transformers.AutoTokenizer.from_pretrained(
                    str(src_bundle_dir / "tokenizer"), local_files_only=True
                )
                if tmp_tok.pad_token_id is not None:
                    pad_token_id = int(tmp_tok.pad_token_id)
            except (ImportError, OSError, ValueError, RuntimeError):
                logger.debug(
                    "Could not resolve pad_token_id via AutoTokenizer", exc_info=True
                )
        sched = build_scheduler(
            src_bundle_dir / "scheduler"
            if (src_bundle_dir / "scheduler").is_dir()
            else None
        )
    else:
        tok_obj = getattr(pipeline, "tokenizer", None)
        if tok_obj is not None:
            tok_dir = out_dir / "tokenizer"
            tok_dir.mkdir(parents=True, exist_ok=True)
            save_tok = getattr(tok_obj, "save_pretrained", None)
            if callable(save_tok):
                save_tok(str(tok_dir))
            raw_pad = getattr(tok_obj, "pad_token_id", None)
            if raw_pad is None:
                raw_pad = getattr(tok_obj, "eos_token_id", 0)
            pad_token_id = int(raw_pad or 0)
        sched = getattr(pipeline, "scheduler", None) or build_scheduler()

    sched_cfg = dict(getattr(sched, "config", {}) or {})
    return pad_token_id, {
        "num_train_timesteps": int(sched_cfg.get("num_train_timesteps", 1000)),
        "shift": float(sched_cfg.get("shift", 3.0)),
        "use_dynamic_shifting": bool(sched_cfg.get("use_dynamic_shifting", True)),
        "base_image_seq_len": int(sched_cfg.get("base_image_seq_len", 256)),
        "max_image_seq_len": int(sched_cfg.get("max_image_seq_len", 4096)),
        "base_shift": float(sched_cfg.get("base_shift", 0.5)),
        "max_shift": float(sched_cfg.get("max_shift", 1.15)),
        "time_shift_type": str(sched_cfg.get("time_shift_type", "exponential")),
        "use_flow_sigmas": bool(sched_cfg.get("use_flow_sigmas", False)),
    }


def export_dreamlite2_to_onnx(
    config: DreamLite2OnnxExportConfig,
    *,
    pipeline: Any = None,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> DreamLite2OnnxExportReport:
    """Export and optimize a ByteDance/DreamLite2 checkpoint into a portable ONNX bundle.

    Loads and exports one component at a time (VAE → Transformer → optional Qwen3.5
    text encoder) to minimize peak RAM and temporary disk footprint.
    """
    _check_export_dependencies()
    from types import SimpleNamespace
    import torch
    from .pipeline_common import load_qwen

    started = time.perf_counter()
    out_dir = Path(config.output_dir).expanduser().resolve()
    out_dir_existed = out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    if pipeline is None:
        _check_sufficient_disk_space(
            out_dir, include_text_encoder=bool(config.include_text_encoder)
        )
    created_artifacts: List[Path] = []

    def _emit(msg: str, step: int, total: int) -> None:
        if progress_callback is not None:
            progress_callback(msg, step, total)

    def _check_cancel() -> None:
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX export cancelled.")

    total_steps = 6 if config.include_text_encoder else 5

    src_bundle_dir: Optional[Path] = None
    if pipeline is None:
        _check_cancel()
        _emit("Resolving DreamLite2 weights…", 0, total_steps)
        src_bundle_dir, spec = resolve_dreamlite2_model_dir(
            config.model_id,
            variant=config.variant,
            revision=config.revision,
            local_files_only=config.local_files_only,
            token=config.token,
        )
        variant_name = spec.name
        cfg_free = bool(spec.cfg_free)
        default_steps = int(spec.default_steps)
        default_guidance = float(spec.default_guidance_scale)
        default_text_cfg = float(spec.default_text_guidance_scale)
        default_image_cfg = float(spec.default_image_guidance_scale)
    else:
        variant_name = (
            config.variant
            if config.variant is not None
            else ("mobile" if getattr(pipeline, "cfg_free", False) else "base")
        )
        cfg_free = bool(getattr(pipeline, "cfg_free", variant_name == "mobile"))
        default_steps = int(
            getattr(
                pipeline,
                "default_num_inference_steps",
                4 if variant_name == "mobile" else 20,
            )
        )
        default_guidance = float(
            getattr(
                pipeline,
                "default_guidance_scale",
                1.0 if variant_name == "mobile" else 7.5,
            )
        )
        default_text_cfg = float(
            getattr(
                pipeline,
                "default_text_guidance_scale",
                1.0 if variant_name == "mobile" else 4.0,
            )
        )
        default_image_cfg = float(
            getattr(
                pipeline,
                "default_image_guidance_scale",
                1.0 if variant_name == "mobile" else 1.5,
            )
        )

    work_dir = Path(tempfile.mkdtemp(prefix=".dreamlite2_onnx_work_", dir=str(out_dir)))
    components_info: Dict[str, Dict[str, Any]] = {}
    parity_report: Dict[str, Dict[str, Any]] = {}
    bench_report: Dict[str, Any] = {}
    total_fp32_bytes = 0
    total_final_bytes = 0

    def _finalize_component(
        comp_name: str,
        fp32_path: Path,
        fp32_bytes: int,
        dst_path: Path,
        target_mode: str,
    ) -> None:
        nonlocal total_fp32_bytes, total_final_bytes
        total_fp32_bytes += fp32_bytes
        if target_mode == "fp32":
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(fp32_path, dst_path)
            fp32_data = fp32_path.with_name(f"{fp32_path.name}.data")
            dst_data = dst_path.with_name(f"{dst_path.name}.data")
            if fp32_data.is_file():
                os.replace(fp32_data, dst_data)
            else:
                try:
                    dst_data.unlink(missing_ok=True)
                except OSError:
                    pass
            final_bytes = _file_plus_data_size_bytes(dst_path)
        elif target_mode == "fp16":
            final_bytes = convert_onnx_to_safe_fp16(
                fp32_path, dst_path, delete_source=True
            )
        elif target_mode == "int8":
            if comp_name == "text_encoder":
                final_bytes = quantize_onnx_weight_only_int8(
                    fp32_path,
                    dst_path,
                    protect_leaf_heads=True,
                    compress_embeddings_fp16=bool(config.compress_text_embeddings_fp16),
                    delete_source=True,
                )
            else:
                final_bytes = quantize_onnx_component(
                    fp32_path,
                    dst_path,
                    protect_leaf_heads=True,
                    compress_embeddings_fp16=False,
                    delete_source=True,
                )
        else:
            raise ValueError(f"Unknown target component mode {target_mode!r}")

        total_final_bytes += final_bytes
        created_artifacts.append(dst_path)
        comp_meta: Dict[str, Any] = {
            "filename": dst_path.name,
            "has_external_data": dst_path.with_name(f"{dst_path.name}.data").is_file(),
            "precision": target_mode,
            "fp32_size_mb": round(fp32_bytes / (1024 * 1024), 2),
            "size_mb": round(final_bytes / (1024 * 1024), 2),
            "compression_ratio": round(fp32_bytes / max(final_bytes, 1), 2),
        }
        if target_mode == "int8":
            comp_meta["quantization_scheme"] = (
                "w8a32" if comp_name == "text_encoder" else "a8w8"
            )
        components_info[comp_name] = comp_meta
        _remove_onnx_and_data(fp32_path)

    vae_mode = (
        config.precision
        if (config.quantize_vae and config.precision in ("fp16", "int8"))
        else "fp32"
    )
    tr_mode = "fp16" if config.precision == "hybrid" else config.precision
    te_mode = "int8" if config.precision == "hybrid" else config.precision

    try:
        vae_mod, vae_meta = _export_vae_stage(
            pipeline=pipeline,
            src_bundle_dir=src_bundle_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            opset=config.opset,
            vae_mode=vae_mode,
            finalize_fn=_finalize_component,
            emit_fn=_emit,
            check_cancel=_check_cancel,
            total_steps=total_steps,
        )
        tr_mod, tr_meta = _export_transformer_stage(
            pipeline=pipeline,
            src_bundle_dir=src_bundle_dir,
            work_dir=work_dir,
            out_dir=out_dir,
            opset=config.opset,
            tr_mode=tr_mode,
            finalize_fn=_finalize_component,
            emit_fn=_emit,
            check_cancel=_check_cancel,
            total_steps=total_steps,
        )
        pad_token_id, sched_meta = _prepare_tokenizer_and_scheduler_meta(
            pipeline=pipeline, src_bundle_dir=src_bundle_dir, out_dir=out_dir
        )

        manifest_payload: Dict[str, Any] = {
            "manifest_version": ONNX_MANIFEST_VERSION,
            "created_at": _utc_now_iso(),
            "model_id": config.model_id,
            "variant": variant_name,
            "cfg_free": cfg_free,
            "default_num_inference_steps": default_steps,
            "default_guidance_scale": default_guidance,
            "default_text_guidance_scale": default_text_cfg,
            "default_image_guidance_scale": default_image_cfg,
            "precision": config.precision,
            "opset": int(config.opset),
            "text_seq_len": int(config.text_seq_len),
            "pad_token_id": int(pad_token_id),
            "source_bundle_dir": (
                str(src_bundle_dir)
                if (src_bundle_dir is not None and not config.include_text_encoder)
                else None
            ),
            "transformer": tr_meta,
            "vae": vae_meta,
            "scheduler": sched_meta,
            "components": components_info,
        }
        atomic_write_json(out_dir / ONNX_MANIFEST_FILENAME, manifest_payload, indent=2)

        partial_pipe = SimpleNamespace(
            vae=vae_mod, transformer=tr_mod, text_encoder=None
        )
        if config.verify:
            _check_cancel()
            _emit("Verifying VAE & Transformer ONNX parity…", 4, total_steps)
            parity_report.update(
                verify_dreamlite2_onnx_bundle(
                    partial_pipe, out_dir, text_seq_len=config.text_seq_len
                )
            )
        if config.benchmark:
            _check_cancel()
            _emit("Running PyTorch vs. ONNX speed probe…", 4, total_steps)
            bench_report = benchmark_dreamlite2_onnx(
                partial_pipe, out_dir, text_seq_len=config.text_seq_len
            )
        del partial_pipe
        if pipeline is None:
            del vae_mod, tr_mod
            gc.collect()

        if config.include_text_encoder:
            _check_cancel()
            _emit(
                f"Exporting Qwen3.5 text encoder ({te_mode.upper()})…",
                5,
                total_steps,
            )
            if pipeline is not None:
                te_mod = (
                    pipeline.text_encoder.to(device="cpu", dtype=torch.float32).eval()
                    if getattr(pipeline, "text_encoder", None) is not None
                    else None
                )
            else:
                assert src_bundle_dir is not None
                _, te_mod = load_qwen(
                    str(src_bundle_dir / "text_encoder"),
                    "cpu",
                    torch.float32,
                    local_files_only=True,
                    tokenizer_path=src_bundle_dir / "tokenizer",
                )

            if te_mod is not None:
                te_w = _build_text_encoder_wrapper(te_mod)
                d_ids = torch.randint(
                    1, 64, (2, int(config.text_seq_len)), dtype=torch.long
                )
                d_tmask = torch.ones(2, int(config.text_seq_len), dtype=torch.long)
                d_tmask[0, min(140, int(config.text_seq_len) - 1) :] = 0
                d_tmask[1, min(90, int(config.text_seq_len) - 1) :] = 0

                with _qwen3_5_onnx_export_patches():
                    fp32_te, te_bytes = _export_component_fp32(
                        te_w,
                        (d_ids, d_tmask),
                        work_dir,
                        "text_encoder.onnx",
                        opset=config.opset,
                        input_names=["input_ids", "attention_mask"],
                        output_names=["last_hidden_state"],
                        dynamic_axes={
                            "input_ids": {0: "batch"},
                            "attention_mask": {0: "batch"},
                            "last_hidden_state": {0: "batch"},
                        },
                    )
                del te_w
                _finalize_component(
                    "text_encoder",
                    fp32_te,
                    te_bytes,
                    out_dir / "text_encoder.onnx",
                    te_mode,
                )
                manifest_payload["components"] = components_info
                atomic_write_json(
                    out_dir / ONNX_MANIFEST_FILENAME, manifest_payload, indent=2
                )
                if config.verify:
                    _check_cancel()
                    _emit("Verifying Qwen3.5 ONNX parity…", total_steps, total_steps)
                    te_only_pipe = SimpleNamespace(
                        vae=None, transformer=None, text_encoder=te_mod
                    )
                    parity_report.update(
                        verify_dreamlite2_onnx_bundle(
                            te_only_pipe, out_dir, text_seq_len=config.text_seq_len
                        )
                    )
                if config.benchmark:
                    _check_cancel()
                    _emit(
                        "Benchmarking Qwen3.5 PyTorch vs. ONNX…",
                        total_steps,
                        total_steps,
                    )
                    te_only_pipe = SimpleNamespace(
                        vae=None, transformer=None, text_encoder=te_mod
                    )
                    bench_report.update(
                        benchmark_dreamlite2_onnx(
                            te_only_pipe, out_dir, text_seq_len=config.text_seq_len
                        )
                    )
                if pipeline is None:
                    del te_mod
                    gc.collect()
        else:
            # Remove any stale text_encoder artifacts left from a prior export in out_dir.
            _remove_onnx_and_data(out_dir / "text_encoder.onnx")

        elapsed = max(0.0, time.perf_counter() - started)
        report = DreamLite2OnnxExportReport(
            output_dir=str(out_dir),
            variant=variant_name,
            precision=config.precision,
            opset=int(config.opset),
            components=components_info,
            total_size_mb=round(total_final_bytes / (1024 * 1024), 2),
            fp32_size_mb=round(total_fp32_bytes / (1024 * 1024), 2),
            compression_ratio=round(total_fp32_bytes / max(total_final_bytes, 1), 2),
            parity=parity_report,
            benchmark=bench_report,
            elapsed_seconds=round(elapsed, 2),
        )
        atomic_write_json(out_dir / ONNX_REPORT_FILENAME, report.to_dict(), indent=2)
        _emit(
            f"Exported DreamLite2 ONNX ({config.precision}, {report.total_size_mb:.1f} MB)",
            total_steps,
            total_steps,
        )
        return report
    except Exception:
        # Roll back partial outputs so a cancelled/failed export never leaves a broken bundle.
        for artifact in created_artifacts:
            _remove_onnx_and_data(artifact)
        for meta_file in (
            out_dir / ONNX_MANIFEST_FILENAME,
            out_dir / ONNX_REPORT_FILENAME,
        ):
            try:
                meta_file.unlink(missing_ok=True)
            except OSError:
                pass
        if not out_dir_existed:
            shutil.rmtree(out_dir, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        cleanup_onnx_work_artifacts(out_dir)


__all__ = [
    "DreamLite2OnnxExportConfig",
    "DreamLite2OnnxExportReport",
    "ONNX_MANIFEST_FILENAME",
    "ONNX_REPORT_FILENAME",
    "OnnxPrecision",
    "VALID_ONNX_PRECISIONS",
    "benchmark_dreamlite2_onnx",
    "cleanup_onnx_work_artifacts",
    "convert_onnx_to_safe_fp16",
    "default_dreamlite2_onnx_dir",
    "export_dreamlite2_to_onnx",
    "find_local_dreamlite2_onnx_dir",
    "is_complete_dreamlite2_onnx_dir",
    "is_dreamlite2_onnx_dir",
    "quantize_onnx_component",
    "quantize_onnx_weight_only_int8",
    "verify_dreamlite2_onnx_bundle",
]
