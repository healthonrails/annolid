"""Pure ONNX Runtime inference pipeline for ByteDance/DreamLite2.

Runs T2I, instruction-guided Edit, Inpaint, and Multi-Reference Compose
entirely with ``onnxruntime``, ``numpy``, ``Pillow``, and ``tokenizers``—zero
PyTorch, Diffusers, or Transformers required at inference time when the bundle
includes ``text_encoder.onnx``.

Key runtime optimizations:
- ORT ``GraphOptimizationLevel.ORT_ENABLE_ALL`` + Apple Silicon P-core thread pinning
- Smart Execution Provider resolution (``CUDA`` / ``DirectML`` / ``CoreML`` / ``CPU``)
- Prompt embedding LRU cache (skips repeated Qwen3.5 passes across video frame ranges)
- Batched target + reference Down-wing execution when reference shapes match target
- Pure-NumPy 3D M-RoPE and ``FlowMatchEulerDiscreteScheduler``
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
import json
import logging
import math
import os
from pathlib import Path
import platform
import subprocess
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from annolid.image_editing.errors import BackendNotAvailableError, EditCancelledError

from .onnx_export import ONNX_MANIFEST_FILENAME

logger = logging.getLogger(__name__)

# Mirror prompt templates & constants without importing torch/diffusers!
QWEN_T2I_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
QWEN_DROP_INDEX = 34
QWEN_EDIT_TEXT_ONLY_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the key features of the input image (color, shape, size, "
    "texture, objects, background), then explain how the user's text "
    "instruction should alter or modify the image. Generate a new image "
    "that meets the user's requirements while maintaining consistency "
    "with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
QWEN_EDIT_DROP_INDEX = 64
TEXT_MAX_LENGTH = 300

VAE_SCALE_FACTOR = 8
TOKEN_DOWNSAMPLE_FACTOR = VAE_SCALE_FACTOR * 4

DEFAULT_IMAGE_BUCKETS: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (928, 1088),
    (832, 1184),
    (768, 1280),
    (704, 1408),
    (640, 1536),
    (608, 1696),
    (544, 1824),
    (512, 2048),
    (1088, 928),
    (1184, 832),
    (1280, 768),
    (1408, 704),
    (1536, 640),
    (1696, 608),
    (1824, 544),
    (2048, 512),
)

_MAX_PROMPT_CACHE = 16

CancelCheck = Callable[[], bool]
StepCallback = Callable[[int, int], None]


def _resolve_optimal_cpu_threads() -> int:
    """Pin ORT intra-op threads to physical P-cores on Apple Silicon (avoids E-core jitter)."""
    if platform.system() == "Darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            val = (proc.stdout or "").strip()
            if proc.returncode == 0 and val.isdigit() and int(val) > 0:
                return int(val)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
    cpu_cnt = os.cpu_count() or 4
    return max(1, min(cpu_cnt, 8))


def resolve_ort_providers(provider: str = "auto") -> List[str]:
    """Resolve an ordered ONNX Runtime Execution Provider list."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise BackendNotAvailableError(
            "ONNX DreamLite2 inference requires onnxruntime. "
            "Install with: pip install onnxruntime"
        ) from exc

    available = list(ort.get_available_providers())
    raw = (provider or "auto").strip().lower()

    if raw == "cpu":
        return ["CPUExecutionProvider"]
    if raw in ("cuda", "gpu"):
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if raw in ("coreml", "mps", "apple"):
        if "CoreMLExecutionProvider" in available:
            return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if raw in ("dml", "directml"):
        if "DmlExecutionProvider" in available:
            return ["DmlExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]
    if raw == "auto":
        # Prefer dedicated GPU EPs automatically; on macOS keep CPU P-core as
        # the safe default for dynamic/INT8 DiT graphs unless coreml is chosen.
        ordered: List[str] = []
        for ep in ("CUDAExecutionProvider", "DmlExecutionProvider"):
            if ep in available:
                ordered.append(ep)
        ordered.append("CPUExecutionProvider")
        return ordered

    # Allow passing an exact provider name (e.g. TensorrtExecutionProvider).
    for ep in available:
        if ep.lower() == raw:
            return (
                [ep, "CPUExecutionProvider"] if ep != "CPUExecutionProvider" else [ep]
            )
    raise ValueError(
        f"Unsupported ONNX provider {provider!r}. Choose from: auto, cpu, cuda, coreml, dml."
    )


class _ResilientOrtSession:
    """Thin InferenceSession wrapper with transparent CPU fallback on EP runtime errors."""

    def __init__(
        self,
        model_path: Path,
        *,
        sess_options: Any,
        providers: List[str],
    ) -> None:
        import onnxruntime as ort

        self._model_path = Path(model_path)
        self._sess_options = sess_options
        self._providers = list(providers)
        try:
            self._sess = ort.InferenceSession(
                str(self._model_path),
                sess_options=self._sess_options,
                providers=self._providers,
            )
        except Exception:
            if self._providers != ["CPUExecutionProvider"]:
                logger.warning(
                    "ORT providers %s failed loading %s; falling back to CPUExecutionProvider.",
                    self._providers,
                    self._model_path.name,
                    exc_info=True,
                )
                self._providers = ["CPUExecutionProvider"]
                self._sess = ort.InferenceSession(
                    str(self._model_path),
                    sess_options=self._sess_options,
                    providers=self._providers,
                )
            else:
                raise

    def get_providers(self) -> List[str]:
        return list(self._sess.get_providers())

    def get_inputs(self):
        return self._sess.get_inputs()

    def get_outputs(self):
        return self._sess.get_outputs()

    def run(self, output_names, input_feed, run_options=None):
        try:
            return self._sess.run(output_names, input_feed, run_options=run_options)
        except Exception:
            if self.get_providers() != ["CPUExecutionProvider"]:
                import onnxruntime as ort

                logger.warning(
                    "ORT execution on %s failed for %s; switching session to CPUExecutionProvider.",
                    self.get_providers(),
                    self._model_path.name,
                    exc_info=True,
                )
                self._providers = ["CPUExecutionProvider"]
                self._sess = ort.InferenceSession(
                    str(self._model_path),
                    sess_options=self._sess_options,
                    providers=self._providers,
                )
                return self._sess.run(output_names, input_feed, run_options=run_options)
            raise


def create_ort_session(
    model_path: str | Path,
    *,
    provider: str = "auto",
    intra_threads: Optional[int] = None,
) -> Any:
    """Create a tuned ONNX Runtime session with safe load-time and run-time CPU fallback."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    opts.intra_op_num_threads = (
        int(intra_threads)
        if intra_threads is not None and int(intra_threads) > 0
        else _resolve_optimal_cpu_threads()
    )
    opts.inter_op_num_threads = 1

    providers = resolve_ort_providers(provider)
    return _ResilientOrtSession(
        Path(model_path), sess_options=opts, providers=providers
    )


def _calculate_time_shift_mu(
    image_seq_len: int,
    base_image_seq_len: int = 256,
    max_image_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    slope = (max_shift - base_shift) / float(max_image_seq_len - base_image_seq_len)
    intercept = base_shift - slope * float(base_image_seq_len)
    return float(image_seq_len * slope + intercept)


def build_flow_match_schedule(
    *,
    num_steps: int,
    height: int,
    width: int,
    scheduler_config: Dict[str, Any],
    vae_scale_factor: int = VAE_SCALE_FACTOR,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy ``FlowMatchEulerDiscreteScheduler`` matching Diffusers identically.

    Returns ``(timesteps [num_steps], sigmas [num_steps + 1])`` in float32.
    """
    patchified_factor = int(vae_scale_factor) * 2
    if (
        patchified_factor <= 0
        or height % patchified_factor
        or width % patchified_factor
    ):
        raise ValueError(
            f"Sampling height and width must be divisible by {patchified_factor}: {height}x{width}"
        )
    image_seq_len = (height // patchified_factor) * (width // patchified_factor)
    num_train_timesteps = float(scheduler_config.get("num_train_timesteps", 1000))
    use_dynamic = bool(scheduler_config.get("use_dynamic_shifting", True))
    shift = float(scheduler_config.get("shift", 3.0))
    time_shift_type = str(scheduler_config.get("time_shift_type", "exponential"))
    use_flow_sigmas = bool(scheduler_config.get("use_flow_sigmas", False))

    if use_flow_sigmas:
        raw_sigmas = np.linspace(1.0, 0.0, int(num_steps) + 1, dtype=np.float64)[:-1]
    else:
        raw_sigmas = np.linspace(
            1.0, 1.0 / float(num_steps), int(num_steps), dtype=np.float64
        )

    if use_dynamic:
        mu = _calculate_time_shift_mu(
            image_seq_len,
            int(scheduler_config.get("base_image_seq_len", 256)),
            int(scheduler_config.get("max_image_seq_len", 4096)),
            float(scheduler_config.get("base_shift", 0.5)),
            float(scheduler_config.get("max_shift", 1.15)),
        )
        if time_shift_type == "exponential":
            e_mu = math.exp(mu)
            shifted = e_mu / (e_mu + (1.0 / raw_sigmas - 1.0))
        else:
            shifted = mu / (mu + (1.0 / raw_sigmas - 1.0))
    else:
        shifted = shift * raw_sigmas / (1.0 + (shift - 1.0) * raw_sigmas)

    timesteps = (shifted * num_train_timesteps).astype(np.float32)
    sigmas = np.concatenate([shifted, np.array([0.0], dtype=np.float64)]).astype(
        np.float32
    )
    return timesteps, sigmas


def _nearest_bucket(
    image_size: tuple[int, int],
    buckets: Sequence[tuple[int, int]],
) -> tuple[int, int]:
    width, height = image_size
    image_log_ratio = math.log(max(1, width) / max(1, height))
    return min(
        buckets,
        key=lambda bucket: abs(math.log(bucket[1] / bucket[0]) - image_log_ratio),
    )


def _select_image_buckets(
    task: str,
    reference_sizes: Sequence[tuple[int, int]],
    *,
    height: int | None = None,
    width: int | None = None,
) -> tuple[tuple[int, int], tuple[tuple[int, int], ...]]:
    task = str(task).strip().lower()
    if (height is None) != (width is None):
        raise ValueError("height and width must be provided together")
    if height is not None and width is not None:
        target = (int(height), int(width))
        if task != "t2i":
            target = _nearest_bucket((target[1], target[0]), DEFAULT_IMAGE_BUCKETS)
    elif task == "t2i":
        target = DEFAULT_IMAGE_BUCKETS[0]
    else:
        target = _nearest_bucket(reference_sizes[0], DEFAULT_IMAGE_BUCKETS)

    factor = TOKEN_DOWNSAMPLE_FACTOR
    if target[0] % factor or target[1] % factor:
        raise ValueError(f"Target bucket {target} must be divisible by {factor}")
    target_tokens = (target[0] // factor) * (target[1] // factor)
    if not reference_sizes:
        return target, ()
    compatible = tuple(
        bucket
        for bucket in DEFAULT_IMAGE_BUCKETS
        if bucket[0] % factor == 0
        and bucket[1] % factor == 0
        and (bucket[0] // factor) * (bucket[1] // factor) == target_tokens
    )
    return target, (
        target,
        *(_nearest_bucket(size, compatible) for size in reference_sizes[1:]),
    )


def _build_3d_mrope_np(
    height: int,
    width: int,
    *,
    t_index: int,
    head_dim: int,
    axes_dim: Optional[Sequence[int]],
    theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 3D M-RoPE table ``(cos [N, head_dim], sin [N, head_dim])``."""
    half = head_dim // 2
    if axes_dim is None:
        t_dim = half // 3
        rem = half - t_dim
        h_dim = rem // 2
        w_dim = rem - h_dim
        dims = (t_dim, h_dim, w_dim)
    else:
        dims = (int(axes_dim[0]), int(axes_dim[1]), int(axes_dim[2]))

    rows = np.arange(height, dtype=np.float32)
    cols = np.arange(width, dtype=np.float32)
    grid_h = np.repeat(rows, width)
    grid_w = np.tile(cols, height)
    grid_t = np.full(height * width, float(t_index), dtype=np.float32)

    def _axis(pos: np.ndarray, dim: int) -> np.ndarray:
        if dim == 0:
            return np.zeros((pos.shape[0], 0), dtype=np.float32)
        inv = 1.0 / (theta ** (np.arange(dim, dtype=np.float32) / float(dim)))
        return np.outer(pos, inv)

    angles = np.concatenate(
        [_axis(grid_t, dims[0]), _axis(grid_h, dims[1]), _axis(grid_w, dims[2])],
        axis=-1,
    )
    emb = np.concatenate([angles, angles], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _initial_latents_np(shape: tuple[int, int, int, int], seed: int) -> np.ndarray:
    """Match PyTorch's CPU Generator normal draw when torch is installed; pure NumPy otherwise."""
    try:
        import torch

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        return torch.randn(
            shape, generator=gen, device="cpu", dtype=torch.float32
        ).numpy()
    except ImportError:
        rng = np.random.Generator(np.random.PCG64(int(seed) & 0xFFFFFFFFFFFFFFFF))
        return rng.standard_normal(shape).astype(np.float32)


class _FastTokenizerAdapter:
    """Lightweight tokenizer using pure-Rust ``tokenizers`` (fallback to ``transformers``)."""

    def __init__(self, tokenizer_dir: Path, *, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)
        self._rust_tok = None
        self._hf_tok = None

        tok_json = tokenizer_dir / "tokenizer.json"
        if tok_json.is_file():
            try:
                import tokenizers

                self._rust_tok = tokenizers.Tokenizer.from_file(str(tok_json))
                return
            except Exception:
                logger.debug(
                    "Falling back to transformers.AutoTokenizer for %s",
                    tokenizer_dir,
                    exc_info=True,
                )

        try:
            import transformers

            self._hf_tok = transformers.AutoTokenizer.from_pretrained(
                str(tokenizer_dir), local_files_only=True
            )
            self._hf_tok.padding_side = "right"
            if self._hf_tok.pad_token_id is not None:
                self.pad_token_id = int(self._hf_tok.pad_token_id)
        except Exception as exc:
            raise BackendNotAvailableError(
                f"Could not load DreamLite2 tokenizer from {tokenizer_dir}: {exc}"
            ) from exc

    def encode_batch(
        self, texts: List[str], *, max_length: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._rust_tok is not None:
            self._rust_tok.enable_padding(
                direction="right",
                pad_id=self.pad_token_id,
                length=int(max_length),
            )
            self._rust_tok.enable_truncation(max_length=int(max_length))
            encoded = self._rust_tok.encode_batch(texts)
            ids = np.asarray([item.ids for item in encoded], dtype=np.int64)
            mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
            return ids, mask

        assert self._hf_tok is not None
        out = self._hf_tok(
            text=texts,
            padding="max_length",
            max_length=int(max_length),
            truncation=True,
            return_tensors="np",
        )
        return (
            np.asarray(out["input_ids"], dtype=np.int64),
            np.asarray(out["attention_mask"], dtype=np.int64),
        )


class DreamLite2OnnxPipeline:
    """High-speed ONNX Runtime DreamLite2 pipeline supporting T2I, Edit, Inpaint & Compose."""

    def __init__(
        self,
        onnx_dir: str | Path,
        *,
        provider: str = "auto",
        intra_threads: Optional[int] = None,
        fallback_text_encoder_dir: str | Path | None = None,
    ) -> None:
        self.onnx_dir = Path(onnx_dir).expanduser().resolve()
        manifest_path = self.onnx_dir / ONNX_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Missing {ONNX_MANIFEST_FILENAME} in ONNX bundle: {self.onnx_dir}"
            )
        self.manifest: Dict[str, Any] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        self.variant = str(self.manifest.get("variant", "mobile"))
        self.precision = str(self.manifest.get("precision", "int8"))
        self.cfg_free = bool(self.manifest.get("cfg_free", self.variant == "mobile"))
        self.default_num_inference_steps = int(
            self.manifest.get("default_num_inference_steps", 4 if self.cfg_free else 20)
        )
        self.default_guidance_scale = float(
            self.manifest.get("default_guidance_scale", 1.0 if self.cfg_free else 7.5)
        )
        self.default_text_guidance_scale = float(
            self.manifest.get(
                "default_text_guidance_scale", 1.0 if self.cfg_free else 4.0
            )
        )
        self.default_image_guidance_scale = float(
            self.manifest.get(
                "default_image_guidance_scale", 1.0 if self.cfg_free else 1.5
            )
        )
        self.text_seq_len = int(self.manifest.get("text_seq_len", TEXT_MAX_LENGTH))
        self.transformer_cfg: Dict[str, Any] = dict(
            self.manifest.get("transformer") or {}
        )
        self.vae_cfg: Dict[str, Any] = dict(self.manifest.get("vae") or {})
        self.scheduler_cfg: Dict[str, Any] = dict(self.manifest.get("scheduler") or {})
        self.provider = str(provider or "auto")
        self.intra_threads = intra_threads
        self._fallback_text_encoder_dir = (
            Path(fallback_text_encoder_dir).expanduser().resolve()
            if fallback_text_encoder_dir
            else None
        )

        tok_dir = self.onnx_dir / "tokenizer"
        if not tok_dir.is_dir():
            src_hint = self.manifest.get("source_bundle_dir")
            if src_hint and (Path(src_hint) / "tokenizer").is_dir():
                tok_dir = Path(src_hint) / "tokenizer"
        self.tokenizer = _FastTokenizerAdapter(
            tok_dir, pad_token_id=int(self.manifest.get("pad_token_id", 0))
        )

        self.vae_encoder = create_ort_session(
            self.onnx_dir / "vae_encoder.onnx",
            provider=self.provider,
            intra_threads=self.intra_threads,
        )
        self.vae_decoder = create_ort_session(
            self.onnx_dir / "vae_decoder.onnx",
            provider=self.provider,
            intra_threads=self.intra_threads,
        )
        self.transformer_down = create_ort_session(
            self.onnx_dir / "transformer_down.onnx",
            provider=self.provider,
            intra_threads=self.intra_threads,
        )
        self.transformer_core = create_ort_session(
            self.onnx_dir / "transformer_core.onnx",
            provider=self.provider,
            intra_threads=self.intra_threads,
        )

        self.text_encoder_ort = None
        self._pytorch_text_encoder = None
        te_onnx = self.onnx_dir / "text_encoder.onnx"
        if te_onnx.is_file():
            self.text_encoder_ort = create_ort_session(
                te_onnx,
                provider=self.provider,
                intra_threads=self.intra_threads,
            )

        self._rope_cache: Dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._prompt_cache: OrderedDict[tuple, tuple[np.ndarray, np.ndarray]] = (
            OrderedDict()
        )
        self.active_providers: List[str] = list(self.transformer_core.get_providers())
        self.device = (
            "cuda"
            if "CUDAExecutionProvider" in self.active_providers
            else (
                "coreml"
                if "CoreMLExecutionProvider" in self.active_providers
                else (
                    "dml" if "DmlExecutionProvider" in self.active_providers else "cpu"
                )
            )
        )
        self._ready = True

    @classmethod
    def from_pretrained(
        cls,
        onnx_dir: str | Path,
        *,
        provider: str = "auto",
        intra_threads: Optional[int] = None,
        **kwargs: Any,
    ) -> DreamLite2OnnxPipeline:
        return cls(
            onnx_dir,
            provider=provider,
            intra_threads=intra_threads,
            fallback_text_encoder_dir=kwargs.get("fallback_text_encoder_dir"),
        )

    def to(self, _device: str) -> DreamLite2OnnxPipeline:
        """No-op compatibility hook matching ``DreamLite2Pipeline.to()``."""
        return self

    def unload(self) -> None:
        """Release all ORT sessions and cached prompt/RoPE tables."""
        self.vae_encoder = None
        self.vae_decoder = None
        self.transformer_down = None
        self.transformer_core = None
        self.text_encoder_ort = None
        self._pytorch_text_encoder = None
        self._rope_cache.clear()
        self._prompt_cache.clear()
        self._ready = False

    def resolve_num_inference_steps(self, num_inference_steps: int | None) -> int:
        if num_inference_steps is None:
            return self.default_num_inference_steps
        return int(num_inference_steps)

    def _get_rope(
        self, height: int, width: int, t_index: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        key = (int(t_index), int(height), int(width))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        pair = _build_3d_mrope_np(
            height,
            width,
            t_index=t_index,
            head_dim=int(self.transformer_cfg.get("attention_head_dim", 32)),
            axes_dim=self.transformer_cfg.get("rope_axes_dim"),
            theta=float(self.transformer_cfg.get("rope_theta", 10000.0)),
        )
        self._rope_cache[key] = pair
        return pair

    def _get_packed_edit_rope(
        self,
        batch_size: int,
        mid_h: int,
        mid_w: int,
        ref_grids: List[tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray]:
        ref_t_scale = int(self.transformer_cfg.get("ref_t_scale", 10))
        t_cos, t_sin = self._get_rope(mid_h, mid_w, t_index=0)
        cos_parts = [t_cos]
        sin_parts = [t_sin]
        for slot_idx, (rh, rw) in enumerate(ref_grids):
            rc, rs = self._get_rope(rh, rw, t_index=ref_t_scale * (slot_idx + 1))
            cos_parts.append(rc)
            sin_parts.append(rs)
        single_cos = np.concatenate(cos_parts, axis=0)
        single_sin = np.concatenate(sin_parts, axis=0)
        return (
            np.broadcast_to(single_cos[None], (batch_size, *single_cos.shape)).copy(),
            np.broadcast_to(single_sin[None], (batch_size, *single_sin.shape)).copy(),
        )

    def _run_text_encoder_raw(
        self, input_ids: np.ndarray, attention_mask: np.ndarray
    ) -> np.ndarray:
        if self.text_encoder_ort is not None:
            return np.asarray(
                self.text_encoder_ort.run(
                    None,
                    {
                        "input_ids": input_ids.astype(np.int64),
                        "attention_mask": attention_mask.astype(np.int64),
                    },
                )[0],
                dtype=np.float32,
            )

        # Hybrid fallback if bundle was exported with --skip-text-encoder
        if self._pytorch_text_encoder is None:
            src_dir = self._fallback_text_encoder_dir
            if src_dir is None:
                hint = self.manifest.get("source_bundle_dir")
                if hint and (Path(hint) / "text_encoder").is_dir():
                    src_dir = Path(hint) / "text_encoder"
            if src_dir is None or not src_dir.is_dir():
                raise BackendNotAvailableError(
                    "This DreamLite2 ONNX bundle does not include text_encoder.onnx "
                    "and no fallback Qwen3.5 text_encoder directory was found. "
                    "Re-export with include_text_encoder=True."
                )
            import torch
            from .pipeline_common import load_qwen

            _, self._pytorch_text_encoder = load_qwen(
                str(src_dir),
                "cpu",
                torch.float32,
                local_files_only=True,
                tokenizer_path=self.onnx_dir / "tokenizer",
            )
        import torch

        with torch.inference_mode():
            out = self._pytorch_text_encoder.model(
                input_ids=torch.from_numpy(input_ids),
                attention_mask=torch.from_numpy(attention_mask),
                pixel_values=None,
                image_grid_thw=None,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )[0]
            return out.float().cpu().numpy()

    def _encode_prompts(
        self,
        prompts: List[str],
        *,
        template: str,
        drop_index: int,
        allow_empty: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        cache_key = (drop_index, allow_empty, tuple(prompts))
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            self._prompt_cache.move_to_end(cache_key)
            return cached[0].copy(), cached[1].copy()

        rendered = [template.format(p) for p in prompts]
        input_ids, attention_mask = self.tokenizer.encode_batch(
            rendered, max_length=self.text_seq_len
        )
        hidden = self._run_text_encoder_raw(input_ids, attention_mask)

        normalized: List[tuple[np.ndarray, bool]] = []
        hidden_dim = int(hidden.shape[-1])
        for b in range(len(prompts)):
            valid_mask = attention_mask[b].astype(bool)
            valid_tokens = hidden[b][valid_mask]
            trimmed = valid_tokens[int(drop_index) :]
            if trimmed.shape[0] == 0:
                if not allow_empty:
                    raise RuntimeError(
                        "A prompt became empty after dropping the Qwen prefix"
                    )
                normalized.append((np.zeros((1, hidden_dim), dtype=np.float32), True))
            else:
                normalized.append((trimmed.astype(np.float32), False))

        max_len = max(emb.shape[0] for emb, _ in normalized)
        embeds = np.zeros((len(normalized), max_len, hidden_dim), dtype=np.float32)
        masks = np.zeros((len(normalized), max_len), dtype=np.int64)
        for idx, (emb, is_empty) in enumerate(normalized):
            length = emb.shape[0]
            embeds[idx, :length] = emb
            if not is_empty:
                masks[idx, :length] = 1

        self._prompt_cache[cache_key] = (embeds, masks)
        while len(self._prompt_cache) > _MAX_PROMPT_CACHE:
            self._prompt_cache.popitem(last=False)
        return embeds.copy(), masks.copy()

    def _pad_condition(
        self, emb: np.ndarray, mask: np.ndarray, target_len: int
    ) -> tuple[np.ndarray, np.ndarray]:
        pad = int(target_len) - int(emb.shape[1])
        if pad <= 0:
            return emb, mask
        emb_pad = np.zeros((emb.shape[0], pad, emb.shape[2]), dtype=emb.dtype)
        mask_pad = np.zeros((mask.shape[0], pad), dtype=mask.dtype)
        return (
            np.concatenate([emb, emb_pad], axis=1),
            np.concatenate([mask, mask_pad], axis=1),
        )

    def _encode_reference_images(
        self,
        images: List[Image.Image],
        buckets: Sequence[tuple[int, int]],
    ) -> List[np.ndarray]:
        refs: List[np.ndarray] = []
        for image, (ref_h, ref_w) in zip(images, buckets):
            resized = image.convert("RGB").resize(
                (int(ref_w), int(ref_h)), Image.Resampling.LANCZOS
            )
            try:
                arr = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
                pixels = np.transpose(arr, (2, 0, 1))[None].astype(np.float32)
            finally:
                resized.close()
            latent = self.vae_encoder.run(None, {"pixel_values": pixels})[0]
            refs.append(np.asarray(latent[0], dtype=np.float32))
        return refs

    def _decode_latents(self, latents: np.ndarray) -> List[Image.Image]:
        decoded = np.asarray(
            self.vae_decoder.run(None, {"latent": latents.astype(np.float32)})[0],
            dtype=np.float32,
        )
        decoded = np.clip(decoded * 0.5 + 0.5, 0.0, 1.0)
        arrays = np.round(decoded * 255.0).astype(np.uint8)
        arrays = np.transpose(arrays, (0, 2, 3, 1))
        return [Image.fromarray(np.ascontiguousarray(arr)) for arr in arrays]

    def _run_transformer_step(
        self,
        *,
        latent_input: np.ndarray,
        encoder_hidden_states: np.ndarray,
        encoder_attention_mask: np.ndarray,
        timestep_vec: np.ndarray,
        references_by_branch: Optional[List[List[np.ndarray]]] = None,
    ) -> np.ndarray:
        """Run Down + Core ONNX graphs for either pure T2I or multi-reference Edit/Compose."""
        batch_size = int(latent_input.shape[0])
        h_lat, w_lat = int(latent_input.shape[2]), int(latent_input.shape[3])
        mid_h, mid_w = h_lat // 4, w_lat // 4
        down_blocks = int(self.transformer_cfg.get("down_blocks", 3))
        up_blocks = int(self.transformer_cfg.get("up_blocks", 3))

        if not references_by_branch:
            d_out = self.transformer_down.run(
                None,
                {
                    "hidden_states": latent_input.astype(np.float32),
                    "timestep": timestep_vec.astype(np.float32),
                },
            )
            packed_tokens = d_out[0]
            film_t = d_out[1]
            skips_l0 = d_out[2 : 2 + down_blocks]
            skips_l1 = d_out[2 + down_blocks : 2 + 2 * down_blocks]
            t_cos, t_sin = self._get_rope(mid_h, mid_w, t_index=0)
            rope_cos = np.broadcast_to(t_cos[None], (batch_size, *t_cos.shape)).copy()
            rope_sin = np.broadcast_to(t_sin[None], (batch_size, *t_sin.shape)).copy()
        else:
            num_ref = len(references_by_branch[0])
            all_same_as_target = all(
                ref.shape[1] == h_lat and ref.shape[2] == w_lat
                for branch_refs in references_by_branch
                for ref in branch_refs
            )
            if all_same_as_target:
                # Batched optimization: compute target + all references in ONE Down-wing pass!
                ref_batches = [
                    np.stack(
                        [references_by_branch[b][s] for b in range(batch_size)], axis=0
                    )
                    for s in range(num_ref)
                ]
                combined_in = np.concatenate([latent_input, *ref_batches], axis=0)
                combined_t = np.tile(timestep_vec, 1 + num_ref)
                d_out = self.transformer_down.run(
                    None,
                    {
                        "hidden_states": combined_in.astype(np.float32),
                        "timestep": combined_t.astype(np.float32),
                    },
                )
                all_tok = d_out[0]
                target_tok = all_tok[:batch_size]
                ref_tok_chunks = [
                    all_tok[(1 + s) * batch_size : (2 + s) * batch_size]
                    for s in range(num_ref)
                ]
                packed_tokens = np.concatenate([target_tok, *ref_tok_chunks], axis=1)
                film_t = d_out[1][:batch_size]
                skips_l0 = [s[:batch_size] for s in d_out[2 : 2 + down_blocks]]
                skips_l1 = [
                    s[:batch_size] for s in d_out[2 + down_blocks : 2 + 2 * down_blocks]
                ]
                ref_grids = [(mid_h, mid_w)] * num_ref
            else:
                d_out = self.transformer_down.run(
                    None,
                    {
                        "hidden_states": latent_input.astype(np.float32),
                        "timestep": timestep_vec.astype(np.float32),
                    },
                )
                target_tok = d_out[0]
                film_t = d_out[1]
                skips_l0 = d_out[2 : 2 + down_blocks]
                skips_l1 = d_out[2 + down_blocks : 2 + 2 * down_blocks]

                ref_tok_chunks = []
                ref_grids = []
                for slot_idx in range(num_ref):
                    slot_batch = np.stack(
                        [references_by_branch[b][slot_idx] for b in range(batch_size)],
                        axis=0,
                    )
                    rh = int(slot_batch.shape[2]) // 4
                    rw = int(slot_batch.shape[3]) // 4
                    ref_grids.append((rh, rw))
                    r_out = self.transformer_down.run(
                        None,
                        {
                            "hidden_states": slot_batch.astype(np.float32),
                            "timestep": timestep_vec.astype(np.float32),
                        },
                    )
                    ref_tok_chunks.append(r_out[0])
                packed_tokens = np.concatenate([target_tok, *ref_tok_chunks], axis=1)

            rope_cos, rope_sin = self._get_packed_edit_rope(
                batch_size, mid_h, mid_w, ref_grids
            )

        core_feed: Dict[str, Any] = {
            "packed_tokens": packed_tokens.astype(np.float32),
            "film_t": film_t.astype(np.float32),
            "encoder_hidden_states": encoder_hidden_states.astype(np.float32),
            "encoder_attention_mask": encoder_attention_mask.astype(np.int64),
            "timestep": timestep_vec.astype(np.float32),
            "rope_cos": rope_cos.astype(np.float32),
            "rope_sin": rope_sin.astype(np.float32),
        }
        for i in range(up_blocks):
            core_feed[f"skip_l0_{i}"] = skips_l0[i].astype(np.float32)
            core_feed[f"skip_l1_{i}"] = skips_l1[i].astype(np.float32)

        return np.asarray(
            self.transformer_core.run(None, core_feed)[0], dtype=np.float32
        )

    def __call__(
        self,
        *,
        prompt: str,
        generator: Any | None = None,
        seed: Optional[int] = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        output: str = "images",
        image: Any | None = None,
        reference_images: list[Any] | tuple[Any, ...] | None = None,
        negative_prompt: str = "",
        text_guidance_scale: float | None = None,
        image_guidance_scale: float | None = None,
        cancel_check: CancelCheck | None = None,
        step_callback: StepCallback | None = None,
    ) -> List[Image.Image]:
        steps = self.resolve_num_inference_steps(num_inference_steps)
        if self.cfg_free:
            resolved_guidance = 1.0
        elif guidance_scale is None:
            resolved_guidance = self.default_guidance_scale
        else:
            resolved_guidance = float(guidance_scale)

        if image is not None:
            refs = [image]
            refs.extend(list(reference_images or ()))
            return self.edit(
                prompt=prompt,
                images=refs,
                generator=generator,
                seed=seed,
                height=height,
                width=width,
                num_inference_steps=steps,
                text_guidance_scale=text_guidance_scale,
                image_guidance_scale=(
                    self.default_image_guidance_scale
                    if image_guidance_scale is None
                    else float(image_guidance_scale)
                ),
                negative_prompt=negative_prompt,
                output=output,
                cancel_check=cancel_check,
                step_callback=step_callback,
            )

        if reference_images:
            raise ValueError("reference_images requires a base image")
        if output != "images":
            raise ValueError("Only output='images' is supported")
        if not self._ready:
            raise RuntimeError("ONNX pipeline has been unloaded.")

        height = 1024 if height is None else int(height)
        width = 1024 if width is None else int(width)
        if height <= 0 or width <= 0 or height % 32 or width % 32:
            raise ValueError("height and width must be positive multiples of 32")
        if steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("prompt must not be empty")
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX generation cancelled.")

        resolved_seed = (
            int(seed)
            if seed is not None
            else (0 if generator is None else int(generator.initial_seed()))
        )
        prompt_embeds, prompt_mask = self._encode_prompts(
            [cleaned_prompt],
            template=QWEN_T2I_TEMPLATE,
            drop_index=QWEN_DROP_INDEX,
            allow_empty=False,
        )
        do_cfg = resolved_guidance > 1.0
        if do_cfg:
            neg_embeds, neg_mask = self._encode_prompts(
                [(negative_prompt or "").strip()],
                template=QWEN_T2I_TEMPLATE,
                drop_index=QWEN_DROP_INDEX,
                allow_empty=True,
            )
            target_len = max(neg_embeds.shape[1], prompt_embeds.shape[1])
            neg_embeds, neg_mask = self._pad_condition(neg_embeds, neg_mask, target_len)
            prompt_embeds, prompt_mask = self._pad_condition(
                prompt_embeds, prompt_mask, target_len
            )
            condition = np.concatenate([neg_embeds, prompt_embeds], axis=0)
            condition_mask = np.concatenate([neg_mask, prompt_mask], axis=0)
        else:
            condition = prompt_embeds
            condition_mask = prompt_mask

        in_ch = int(self.transformer_cfg.get("in_channels", 32))
        latents = _initial_latents_np(
            (1, in_ch, height // VAE_SCALE_FACTOR, width // VAE_SCALE_FACTOR),
            resolved_seed,
        )
        timesteps, sigmas = build_flow_match_schedule(
            num_steps=steps,
            height=height,
            width=width,
            scheduler_config=self.scheduler_cfg,
            vae_scale_factor=VAE_SCALE_FACTOR,
        )
        timestep_scale = float(self.transformer_cfg.get("timestep_scale", 1.0) or 1.0)
        total_steps = len(timesteps)

        for step_idx in range(total_steps):
            if cancel_check is not None and cancel_check():
                raise EditCancelledError("DreamLite2 ONNX generation cancelled.")
            latent_in = (
                np.concatenate([latents, latents], axis=0) if do_cfg else latents
            )
            t_vec = np.full(
                (latent_in.shape[0],),
                float(timesteps[step_idx]) * timestep_scale,
                dtype=np.float32,
            )
            pred = self._run_transformer_step(
                latent_input=latent_in,
                encoder_hidden_states=condition,
                encoder_attention_mask=condition_mask,
                timestep_vec=t_vec,
                references_by_branch=None,
            )
            if do_cfg:
                uncond, cond = np.split(pred, 2, axis=0)
                pred = uncond + resolved_guidance * (cond - uncond)
            dt = float(sigmas[step_idx + 1] - sigmas[step_idx])
            latents = latents + dt * pred
            if step_callback is not None:
                step_callback(step_idx + 1, total_steps)

        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX generation cancelled.")
        return self._decode_latents(latents)

    def edit(
        self,
        *,
        prompt: str,
        images: list[Any] | tuple[Any, ...],
        generator: Any | None = None,
        seed: Optional[int] = None,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        text_guidance_scale: float | None = None,
        image_guidance_scale: float = 1.5,
        negative_prompt: str = "",
        output: str = "images",
        cancel_check: CancelCheck | None = None,
        step_callback: StepCallback | None = None,
    ) -> List[Image.Image]:
        if not self._ready:
            raise RuntimeError("ONNX pipeline has been unloaded.")
        if output != "images":
            raise ValueError("Only output='images' is supported")
        steps = self.resolve_num_inference_steps(num_inference_steps)
        if steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        resolved_text_cfg = (
            self.default_text_guidance_scale
            if text_guidance_scale is None
            else float(text_guidance_scale)
        )
        resolved_image_cfg = float(image_guidance_scale)
        if resolved_text_cfg < 0 or resolved_image_cfg < 0:
            raise ValueError("Edit guidance scales must be non-negative")
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Edit prompt must not be empty")
        ordered_images = list(images)
        if not ordered_images:
            raise ValueError("Edit requires a base image")
        if any(not isinstance(item, Image.Image) for item in ordered_images):
            raise TypeError("Edit images must be PIL.Image.Image instances")
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX editing cancelled.")

        task = "edit" if len(ordered_images) == 1 else "compose"
        target_bucket, ref_buckets = _select_image_buckets(
            task,
            [item.size for item in ordered_images],
            height=height,
            width=width,
        )
        target_h, target_w = target_bucket
        expected_branches = 1 if self.cfg_free else 3
        prompt_list = (
            [cleaned_prompt]
            if self.cfg_free
            else [negative_prompt, negative_prompt, cleaned_prompt]
        )
        prompt_embeds, prompt_mask = self._encode_prompts(
            prompt_list,
            template=QWEN_EDIT_TEXT_ONLY_TEMPLATE,
            drop_index=QWEN_EDIT_DROP_INDEX,
            allow_empty=True,
        )
        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX editing cancelled.")

        ref_latents = self._encode_reference_images(ordered_images, ref_buckets)
        if expected_branches == 1:
            refs_by_branch = [ref_latents]
        else:
            zeros = [np.zeros_like(r) for r in ref_latents]
            refs_by_branch = [zeros, ref_latents, ref_latents]

        resolved_seed = (
            int(seed)
            if seed is not None
            else (0 if generator is None else int(generator.initial_seed()))
        )
        in_ch = int(self.transformer_cfg.get("in_channels", 32))
        latents = _initial_latents_np(
            (1, in_ch, target_h // VAE_SCALE_FACTOR, target_w // VAE_SCALE_FACTOR),
            resolved_seed,
        )
        timesteps, sigmas = build_flow_match_schedule(
            num_steps=steps,
            height=target_h,
            width=target_w,
            scheduler_config=self.scheduler_cfg,
            vae_scale_factor=VAE_SCALE_FACTOR,
        )
        timestep_scale = float(self.transformer_cfg.get("timestep_scale", 1.0) or 1.0)
        total_steps = len(timesteps)

        for step_idx in range(total_steps):
            if cancel_check is not None and cancel_check():
                raise EditCancelledError("DreamLite2 ONNX editing cancelled.")
            latent_in = np.repeat(latents, expected_branches, axis=0)
            t_vec = np.full(
                (expected_branches,),
                float(timesteps[step_idx]) * timestep_scale,
                dtype=np.float32,
            )
            pred = self._run_transformer_step(
                latent_input=latent_in,
                encoder_hidden_states=prompt_embeds,
                encoder_attention_mask=prompt_mask,
                timestep_vec=t_vec,
                references_by_branch=refs_by_branch,
            )
            if not self.cfg_free:
                uncond, img_only, txt_img = np.split(pred, 3, axis=0)
                pred = (
                    uncond
                    + resolved_text_cfg * (txt_img - img_only)
                    + resolved_image_cfg * (img_only - uncond)
                )
            dt = float(sigmas[step_idx + 1] - sigmas[step_idx])
            latents = latents + dt * pred
            if step_callback is not None:
                step_callback(step_idx + 1, total_steps)

        if cancel_check is not None and cancel_check():
            raise EditCancelledError("DreamLite2 ONNX editing cancelled.")
        return self._decode_latents(latents)


__all__ = [
    "DreamLite2OnnxPipeline",
    "build_flow_match_schedule",
    "create_ort_session",
    "resolve_ort_providers",
]
