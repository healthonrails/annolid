from dataclasses import dataclass
import importlib
import os
from pathlib import Path
import pickletools
import re
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Iterable, Optional, Tuple
import zipfile

from annolid.infrastructure.capabilities import ensure_capability
from annolid.utils.logger import logger
from annolid.yolo.catalog import parse_yolo_weight_spec

_OFFICIAL_ASSET_RE = re.compile(
    r"^(?:yolo(?:v?[3-9]|10|11|12|26|e[-_]?(?:v?[3-9]|11|26)?|[-_]?world(?:v2)?))"
    r"[a-z0-9._-]*\.pt$",
    re.IGNORECASE,
)

_EXPORT_DIR_SUFFIXES: Tuple[str, ...] = (
    "_openvino_model",
    "_ncnn_model",
    "_saved_model",
    "_paddle_model",
    "_imx_model",
    "_web_model",
    "_edgetpu_model",
)

_EXPORT_FILE_SUFFIXES = frozenset(
    {
        ".onnx",
        ".engine",
        ".torchscript",
        ".tflite",
        ".pb",
        ".mlmodel",
        ".mnn",
        ".rknn",
        ".om",
    }
)

_PICKLE_CHECKPOINT_SUFFIXES = frozenset({".pt", ".pth", ".ckpt", ".pkl", ".bin"})

_SAFE_PICKLE_BUILTINS = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "object",
        "range",
        "set",
        "slice",
        "str",
        "tuple",
    }
)

_SAFE_PICKLE_COLLECTIONS = frozenset({"OrderedDict", "defaultdict", "deque", "Counter"})
_SAFE_PICKLE_DATETIME = frozenset({"datetime", "date", "time", "timedelta", "timezone"})

_SAFE_ULTRALYTICS_TASK_MODELS = frozenset(
    {
        "BaseModel",
        "ClassificationModel",
        "DetectionModel",
        "Ensemble",
        "OBBModel",
        "PoseModel",
        "RTDETRDetectionModel",
        "SegmentationModel",
        "WorldModel",
        "YOLOEModel",
        "YOLOESegModel",
    }
)

_ALLOWED_YOLO_YAML_LAYERS = frozenset(
    {
        "A2C2f",
        "AConv",
        "ADown",
        "AIFI",
        "Attention",
        "BNContrastiveHead",
        "Bottleneck",
        "BottleneckCSP",
        "C1",
        "C2",
        "C2PSA",
        "C2f",
        "C2fAttn",
        "C2fCIB",
        "C2fPSA",
        "C3",
        "C3Ghost",
        "C3TR",
        "C3k2",
        "C3x",
        "CBAM",
        "CBFuse",
        "CBLinear",
        "CIB",
        "ChannelAttention",
        "Classify",
        "Concat",
        "ContrastiveHead",
        "Conv",
        "Conv2",
        "ConvTranspose",
        "DFL",
        "DWConv",
        "DWConvTranspose2d",
        "DeformableTransformerDecoder",
        "DeformableTransformerDecoderLayer",
        "Detect",
        "ELAN1",
        "Focus",
        "GhostBottleneck",
        "GhostConv",
        "HGBlock",
        "HGStem",
        "ImagePoolingAttn",
        "Index",
        "LRPCHead",
        "LayerNorm2d",
        "LightConv",
        "MLP",
        "MLPBlock",
        "MSDeformAttn",
        "MaxSigmoidAttnBlock",
        "OBB",
        "OBB26",
        "PSA",
        "Pose",
        "Pose26",
        "Proto",
        "RTDETRDecoder",
        "RepC3",
        "RepConv",
        "RepNCSPELAN4",
        "RepVGGDW",
        "ResNetLayer",
        "SCDown",
        "SPP",
        "SPPELAN",
        "SPPF",
        "Segment",
        "Segment26",
        "Silence",
        "SpatialAttention",
        "TorchVision",
        "TransformerBlock",
        "TransformerEncoderLayer",
        "TransformerLayer",
        "WorldDetect",
        "YOLOEDetect",
        "YOLOESegment",
        "YOLOESegment26",
        "v10Detect",
        # Common bare torch.nn aliases referenced in older YOLO YAMLs
        "AdaptiveAvgPool2d",
        "AvgPool2d",
        "BatchNorm2d",
        "Dropout",
        "Flatten",
        "Identity",
        "LeakyReLU",
        "Linear",
        "MaxPool2d",
        "ReLU",
        "Sequential",
        "SiLU",
        "Upsample",
    }
)

_SAFE_LEGACY_YOLOV5_CLASSES = _ALLOWED_YOLO_YAML_LAYERS | frozenset(
    {
        "AutoShape",
        "ClassificationModel",
        "Contract",
        "DetectionModel",
        "Detections",
        "Ensemble",
        "Expand",
        "Model",
        "SegmentationModel",
    }
)

_SAFE_TORCH_ROOT_NAMES = frozenset(
    {
        "BFloat16Storage",
        "BFloat16Tensor",
        "BoolStorage",
        "BoolTensor",
        "ByteStorage",
        "ByteTensor",
        "CharStorage",
        "CharTensor",
        "ComplexDoubleStorage",
        "ComplexFloatStorage",
        "DoubleStorage",
        "DoubleTensor",
        "FloatStorage",
        "FloatTensor",
        "HalfStorage",
        "HalfTensor",
        "IntStorage",
        "IntTensor",
        "LongStorage",
        "LongTensor",
        "ShortStorage",
        "ShortTensor",
        "Size",
        "Tensor",
        "UntypedStorage",
        "device",
        "dtype",
        "layout",
        "memory_format",
    }
)

_SAFE_NN_ATTR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_URL_SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*:/", re.IGNORECASE)
_WINDOWS_DRIVE_RE = re.compile(r"^[a-z]:[\\/]", re.IGNORECASE)


def _is_explicit_path_spec(weight_name: str) -> bool:
    raw = str(weight_name or "").strip()
    if not raw:
        return False
    if raw.startswith("~"):
        return True
    if "/" in raw or "\\" in raw:
        return True
    try:
        return Path(raw).is_absolute()
    except OSError:
        return False


def _looks_like_ultralytics_asset_weight(name: str) -> bool:
    name_clean = str(name or "").strip()
    name_lower = name_clean.lower()
    if not name_lower.endswith(".pt"):
        return False
    if name_lower in {"best.pt", "last.pt"}:
        return False
    if parse_yolo_weight_spec(name_clean) is not None:
        return True
    # Match canonical official pretrained names (yolo11n.pt, yolov8s-seg.pt,
    # yoloe-11s-seg-pf.pt, yolov8s-worldv2.pt, etc.) while excluding custom
    # user checkpoints like yolo_mouse_exp1.pt.
    if name_lower.startswith("yolo_") or name_lower.startswith("yolov_"):
        return False
    return bool(_OFFICIAL_ASSET_RE.match(name_clean))


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _maybe_cache_asset_weight(
    resolved_path: Path, *, explicit_path: bool = False
) -> Path:
    """
    For Ultralytics-provided bare asset weights, prefer (and atomically populate) Annolid's cache.

    Explicit user paths (e.g. ``/lab/exp1/yolo11n-seg.pt``) are never copied into or
    substituted from the global cache so fine-tuned checkpoints cannot be confused with
    official pretrained weights.
    """
    if explicit_path:
        return resolved_path
    try:
        if not resolved_path.is_file():
            return resolved_path
    except OSError:
        return resolved_path

    if not _looks_like_ultralytics_asset_weight(resolved_path.name):
        return resolved_path

    # Skip auto-promoting unverified files from ~/Downloads into the global cache.
    try:
        downloads_dir = (Path.home() / "Downloads").resolve()
        res_abs = resolved_path.resolve()
        if res_abs == downloads_dir or downloads_dir in res_abs.parents:
            return resolved_path
    except OSError:
        pass

    cache_target = get_ultralytics_weights_cache_dir() / resolved_path.name
    try:
        if resolved_path.resolve() == cache_target.resolve():
            return resolved_path
    except OSError:
        return resolved_path

    try:
        cache_target.parent.mkdir(parents=True, exist_ok=True)
        if cache_target.is_file():
            try:
                if cache_target.stat().st_size == resolved_path.stat().st_size:
                    return cache_target
            except OSError:
                return resolved_path
            # Never overwrite an existing different cached asset from a local file;
            # return the caller's resolved_path as-is.
            return resolved_path
        _atomic_copy_file(resolved_path, cache_target)
        logger.info("Cached YOLO weight %s -> %s", resolved_path, cache_target)
        return cache_target
    except OSError as exc:
        logger.debug("Failed to cache YOLO weight '%s': %s", resolved_path, exc)
        return resolved_path


def get_cache_root() -> Path:
    """Return the base cache directory (XDG_CACHE_HOME or ~/.cache)."""
    env_override = os.getenv("XDG_CACHE_HOME")
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".cache"


def get_ultralytics_weights_cache_dir() -> Path:
    """
    Return the directory where Annolid should cache Ultralytics YOLO weights.

    This prevents pretrained checkpoints (e.g. yolo11x-pose.pt) from being
    downloaded into the current working directory.
    """
    return get_cache_root() / "annolid" / "ultralytics" / "weights"


def _default_ultralytics_config_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Ultralytics"
    if os.name == "nt":
        appdata = os.getenv("APPDATA")
        if appdata:
            return Path(appdata) / "Ultralytics"
        return Path.home() / "AppData" / "Roaming" / "Ultralytics"
    xdg_cfg = os.getenv("XDG_CONFIG_HOME")
    if xdg_cfg:
        return Path(xdg_cfg).expanduser() / "Ultralytics"
    return Path.home() / ".config" / "Ultralytics"


def _is_dir_writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=str(path), prefix=".annolid_write_probe_"):
            pass
        return True
    except OSError:
        return False


def _user_temp_config_dir() -> Path:
    suffix = ""
    if hasattr(os, "getuid"):
        try:
            suffix = str(os.getuid())
        except OSError:
            suffix = ""
    if not suffix:
        raw_user = os.getenv("USER") or os.getenv("USERNAME") or "user"
        suffix = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_user) or "user"
    return Path(tempfile.gettempdir()) / f"annolid_ultralytics_config_{suffix}"


def ensure_writable_ultralytics_config_dir() -> Optional[Path]:
    """Ensure ``YOLO_CONFIG_DIR`` points to a writable directory before importing ultralytics.

    Prevents ``PermissionError`` crashes on read-only/sandboxed ``HOME`` directories,
    HPC nodes, and containers where ``~/Library/Application Support/Ultralytics`` or
    ``~/.config/Ultralytics`` cannot be created.
    """
    existing = os.environ.get("YOLO_CONFIG_DIR")
    if existing:
        existing_path = Path(existing).expanduser()
        if _is_dir_writable(existing_path):
            return existing_path

    default_dir = _default_ultralytics_config_dir()
    if not existing and _is_dir_writable(default_dir):
        return default_dir

    candidates = (
        get_cache_root() / "annolid" / "ultralytics" / "config",
        _user_temp_config_dir(),
    )
    for candidate in candidates:
        if _is_dir_writable(candidate):
            try:
                if os.name != "nt":
                    os.chmod(candidate, 0o700)
            except OSError:
                pass
            os.environ["YOLO_CONFIG_DIR"] = str(candidate)
            logger.debug("Using fallback YOLO_CONFIG_DIR=%s", candidate)
            return candidate
    return None


def configure_ultralytics_cache(weights_dir: Optional[Path] = None) -> Path:
    """
    Configure Ultralytics to download/load weights from a stable cache directory.

    Updates Ultralytics' in-memory SETTINGS dict for the current process without
    overwriting the user's persistent Ultralytics settings.json on disk.
    """
    ensure_writable_ultralytics_config_dir()
    target = (weights_dir or get_ultralytics_weights_cache_dir()).expanduser()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.debug("Unable to create Ultralytics cache dir '%s': %s", target, exc)
        return target

    try:
        from ultralytics.utils import SETTINGS  # type: ignore
    except Exception as exc:
        logger.debug("Ultralytics SETTINGS unavailable: %s", exc)
        return target

    resolved_str = str(target.resolve())
    # Mutate in-memory dict directly when possible so SettingsManager.__setitem__
    # does not persist process-local overrides to the user's global settings.json.
    if isinstance(SETTINGS, dict):
        dict.__setitem__(SETTINGS, "weights_dir", resolved_str)
    else:
        SETTINGS["weights_dir"] = resolved_str
    return target


def ensure_yolo_runtime() -> tuple[str, ...]:
    """Ensure the optional Ultralytics YOLO runtime is available."""
    return ensure_capability("yolo")


def import_ultralytics_symbol(
    symbol_name: str,
    *,
    module_name: str = "ultralytics",
    purpose: str = "YOLO",
) -> Any:
    """Import an Ultralytics symbol after running Annolid's YOLO capability check."""
    ensure_yolo_runtime()
    configure_ultralytics_cache()
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"{purpose} requires the optional YOLO runtime. "
            'Install it with `python -m pip install "annolid[yolo]"`.'
        ) from exc

    try:
        return getattr(module, symbol_name)
    except AttributeError as exc:
        raise RuntimeError(
            f"Installed Ultralytics runtime does not provide {module_name}.{symbol_name}."
        ) from exc


def ensure_ultralytics_asset_cached(asset_name: str) -> Path:
    """
    Ensure an Ultralytics GitHub asset is present inside Annolid's Ultralytics weights cache.

    Some Ultralytics components (notably YOLOE text encoders) call
    `attempt_download_asset("file.ext")` with a bare filename which otherwise downloads into the
    current working directory. Prefetching into `SETTINGS["weights_dir"]` ensures subsequent
    Ultralytics calls resolve the asset from the configured cache directory.
    """
    asset = str(asset_name or "").strip()
    if not asset:
        raise ValueError("asset_name must be non-empty")
    if (
        "/" in asset
        or "\\" in asset
        or ".." in Path(asset).parts
        or Path(asset).is_absolute()
    ):
        raise ValueError(f"Unsafe Ultralytics asset name: {asset_name!r}")

    weights_dir = configure_ultralytics_cache()
    target = (weights_dir / asset).expanduser()
    try:
        if target.is_file() and target.stat().st_size > 0:
            return target
    except OSError:
        pass

    try:
        ensure_yolo_runtime()
        from ultralytics.utils.downloads import attempt_download_asset  # type: ignore
    except Exception as exc:
        raise RuntimeError("Ultralytics is required to download YOLO assets.") from exc

    downloaded = Path(attempt_download_asset(str(target))).expanduser()
    try:
        if not downloaded.is_file() or downloaded.stat().st_size <= 0:
            raise FileNotFoundError(
                f"Ultralytics asset download did not produce a valid file: {downloaded}"
            )
    except OSError as exc:
        raise FileNotFoundError(
            f"Unable to verify downloaded Ultralytics asset {downloaded}: {exc}"
        ) from exc
    return downloaded


def is_exported_yolo_model(candidate: Path | str) -> bool:
    """Return True if *candidate* represents a non-PyTorch exported YOLO model."""
    p = Path(str(candidate))
    name_lower = p.name.lower()
    suffix_lower = p.suffix.lower()
    if suffix_lower == ".mlpackage":
        return True
    if suffix_lower in _EXPORT_FILE_SUFFIXES:
        return True
    return any(name_lower.endswith(sfx) for sfx in _EXPORT_DIR_SUFFIXES)


def _is_supported_model_path(candidate: Path) -> bool:
    """
    Determine whether the candidate path points to a supported YOLO weight or export.

    Accepts regular files (e.g., .pt, .engine, .onnx, .tflite, .torchscript) and
    directory-based exports (.mlpackage, *_openvino_model, *_ncnn_model, *_saved_model,
    *_paddle_model, *_imx_model).
    """
    try:
        if candidate.is_file():
            return candidate.stat().st_size > 0
        if candidate.is_dir():
            name_lower = candidate.name.lower()
            if candidate.suffix.lower() == ".mlpackage":
                return True
            if any(name_lower.endswith(sfx) for sfx in _EXPORT_DIR_SUFFIXES):
                return True
    except OSError:
        return False
    return False


def _is_blocked_pickle_global(mod: str, attr: str) -> bool:
    """Strict allowlist for globals permitted inside YOLO/PyTorch checkpoints."""
    if not mod or not attr:
        return True
    if attr.startswith("__") and attr.endswith("__"):
        return True

    if mod in {"builtins", "__builtin__"}:
        return attr not in _SAFE_PICKLE_BUILTINS
    if mod in {"copyreg", "copy_reg"}:
        return attr != "_reconstructor"
    if mod == "_codecs":
        return attr != "encode"
    if mod == "collections":
        return attr not in _SAFE_PICKLE_COLLECTIONS
    if mod == "argparse":
        return attr != "Namespace"
    if mod == "datetime":
        return attr not in _SAFE_PICKLE_DATETIME
    if mod == "fractions":
        return attr != "Fraction"
    if mod == "decimal":
        return attr != "Decimal"
    if mod in {"numpy", "numpy.core.multiarray", "numpy._core.multiarray"}:
        return attr not in {"_reconstruct", "scalar", "dtype", "ndarray"}
    if mod == "numpy.dtypes":
        return not _SAFE_NN_ATTR_RE.match(attr)

    if mod == "torch":
        return attr not in _SAFE_TORCH_ROOT_NAMES
    if mod == "torch._utils":
        return not attr.startswith("_rebuild_")
    if mod == "torch.storage":
        return attr not in {"_load_from_bytes", "TypedStorage", "UntypedStorage"}
    if mod.startswith(("torch.nn.", "torch.optim.")):
        return not _SAFE_NN_ATTR_RE.match(attr)
    if mod in {"torch.cuda.amp.grad_scaler", "torch.amp.grad_scaler"}:
        return attr != "GradScaler"
    if mod.startswith(("torchvision.models.", "torchvision.ops.")):
        return not _SAFE_NN_ATTR_RE.match(attr)
    if mod.startswith(("timm.models.", "timm.layers.", "einops.layers.torch.")):
        return not _SAFE_NN_ATTR_RE.match(attr)

    if mod.startswith("ultralytics.nn.modules"):
        return not _SAFE_NN_ATTR_RE.match(attr)
    if mod == "ultralytics.nn.tasks":
        return attr not in (_SAFE_ULTRALYTICS_TASK_MODELS | _ALLOWED_YOLO_YAML_LAYERS)
    if mod == "ultralytics.utils":
        return attr not in {"IterableSimpleNamespace", "SimpleNamespace"}
    if mod in {"models.yolo", "models.common", "models.experimental"}:
        return attr not in _SAFE_LEGACY_YOLOV5_CLASSES

    return True


_UNTRACKED_STACK_ITEM = object()
_DISALLOW_DIRECT_REDUCE_SENTINEL = object()
_STRING_PUSH_OPCODES = frozenset(
    {
        "SHORT_BINUNICODE",
        "BINUNICODE",
        "BINUNICODE8",
        "UNICODE",
        "SHORT_BINSTRING",
        "BINSTRING",
        "STRING",
    }
)
_NOOP_OR_META_OPCODES = frozenset({"PROTO", "FRAME", "STOP"})


def _is_disallow_direct_reduce_global(mod: str, attr: str) -> bool:
    """Model classes reconstructed via NEWOBJ/BUILD must not be called via REDUCE(__init__)."""
    return (
        mod == "ultralytics.nn.tasks" and attr in _SAFE_ULTRALYTICS_TASK_MODELS
    ) or (
        mod in {"models.yolo", "models.experimental"}
        and attr
        in {"Model", "DetectionModel", "SegmentationModel", "ClassificationModel"}
    )


def _scan_single_pickle_stream(
    stream: Any, *, fail_closed: bool
) -> Tuple[Optional[str], int]:
    """Scan one pickle stream for disallowed globals/opcodes using a stack+memo tracker.

    Returns ``(blocked_reason_or_None, opcode_count)``.
    """
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    mark = object()
    op_count = 0
    try:
        for opcode, arg, _pos in pickletools.genops(stream):
            op_count += 1
            name = opcode.name
            if name == "GLOBAL" and isinstance(arg, str):
                parts = arg.split(" ", 1)
                mod = parts[0] if parts else ""
                attr = parts[1] if len(parts) > 1 else ""
                if _is_blocked_pickle_global(mod, attr):
                    return f"{mod}.{attr}", op_count
                stack.append(
                    _DISALLOW_DIRECT_REDUCE_SENTINEL
                    if _is_disallow_direct_reduce_global(mod, attr)
                    else _UNTRACKED_STACK_ITEM
                )
            elif name == "INST":
                return f"INST({arg})", op_count
            elif name in {"OBJ", "EXT1", "EXT2", "EXT4"}:
                return f"opcode:{name}", op_count
            elif name == "STACK_GLOBAL":
                if len(stack) < 2:
                    return "STACK_GLOBAL(<underflow>)", op_count
                attr_val = stack.pop()
                mod_val = stack.pop()
                if not isinstance(mod_val, str) or not isinstance(attr_val, str):
                    return "STACK_GLOBAL(<dynamic>)", op_count
                if _is_blocked_pickle_global(mod_val, attr_val):
                    return f"{mod_val}.{attr_val}", op_count
                stack.append(
                    _DISALLOW_DIRECT_REDUCE_SENTINEL
                    if _is_disallow_direct_reduce_global(mod_val, attr_val)
                    else _UNTRACKED_STACK_ITEM
                )
            elif name in _STRING_PUSH_OPCODES and isinstance(arg, str):
                stack.append(arg)
            elif name == "MEMOIZE":
                memo[len(memo)] = stack[-1] if stack else _UNTRACKED_STACK_ITEM
            elif name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                try:
                    memo[int(arg)] = stack[-1] if stack else _UNTRACKED_STACK_ITEM
                except (TypeError, ValueError):
                    logger.debug("Invalid pickle PUT memo index: %r", arg)
            elif name in {"GET", "BINGET", "LONG_BINGET"}:
                try:
                    stack.append(memo.get(int(arg), _UNTRACKED_STACK_ITEM))
                except (TypeError, ValueError):
                    stack.append(_UNTRACKED_STACK_ITEM)
            elif name == "DUP":
                stack.append(stack[-1] if stack else _UNTRACKED_STACK_ITEM)
            elif name == "POP":
                if stack:
                    stack.pop()
            elif name == "READONLY_BUFFER":
                if stack:
                    stack[-1] = _UNTRACKED_STACK_ITEM
            elif name == "MARK":
                stack.append(mark)
            elif name == "POP_MARK":
                while stack and stack.pop() is not mark:
                    pass
            elif name in {
                "TUPLE",
                "LIST",
                "DICT",
                "FROZENSET",
            }:
                while stack and stack.pop() is not mark:
                    pass
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name == "TUPLE1":
                if stack:
                    stack.pop()
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name == "TUPLE2":
                for _ in range(min(2, len(stack))):
                    stack.pop()
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name == "TUPLE3":
                for _ in range(min(3, len(stack))):
                    stack.pop()
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name == "REDUCE":
                _args = stack.pop() if stack else _UNTRACKED_STACK_ITEM
                callable_obj = stack.pop() if stack else _UNTRACKED_STACK_ITEM
                if callable_obj is _DISALLOW_DIRECT_REDUCE_SENTINEL:
                    return "REDUCE(model_class_init)", op_count
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name in {"NEWOBJ", "BUILD", "BINPERSID"}:
                if name in {"NEWOBJ", "BUILD"}:
                    for _ in range(min(2, len(stack))):
                        stack.pop()
                elif stack:
                    stack.pop()
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name == "NEWOBJ_EX":
                for _ in range(min(3, len(stack))):
                    stack.pop()
                stack.append(_UNTRACKED_STACK_ITEM)
            elif name in {"APPEND", "ADDITEMS"}:
                if name == "APPEND" and stack:
                    stack.pop()
                elif name == "ADDITEMS":
                    while stack and stack.pop() is not mark:
                        pass
            elif name == "APPENDS":
                while stack and stack.pop() is not mark:
                    pass
            elif name == "SETITEM":
                for _ in range(min(2, len(stack))):
                    stack.pop()
            elif name == "SETITEMS":
                while stack and stack.pop() is not mark:
                    pass
            elif name in _NOOP_OR_META_OPCODES:
                continue
            else:
                stack.append(_UNTRACKED_STACK_ITEM)
    except Exception as exc:
        if fail_closed or op_count >= 2:
            return f"malformed_pickle({type(exc).__name__})", op_count
        return None, op_count
    return None, op_count


def _scan_pickle_bytes_for_blocked_globals(data: bytes) -> Optional[str]:
    """Inspect raw pickle bytes (including multi-stream legacy payloads)."""
    import io

    buf = io.BytesIO(data)
    is_pickle_header = len(data) >= 2 and data[0] == 0x80 and 2 <= data[1] <= 5
    blocked, _ = _scan_single_pickle_stream(buf, fail_closed=is_pickle_header)
    return blocked


def _is_safe_yolo_yaml_layer_name(module_name: Any) -> bool:
    if not isinstance(module_name, str):
        return False
    token = module_name.strip()
    if not token:
        return False
    if token.startswith("nn."):
        attr = token[3:]
        return bool(_SAFE_NN_ATTR_RE.match(attr)) and not attr.startswith("_")
    if token.startswith("torchvision.ops."):
        attr = token[len("torchvision.ops.") :]
        return bool(_SAFE_NN_ATTR_RE.match(attr)) and not attr.startswith("_")
    return token in _ALLOWED_YOLO_YAML_LAYERS


def _validate_yaml_model_config(path: Path) -> None:
    """Reject local YAML model specs with executable ``activation`` or unsafe layer targets."""
    import yaml

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ValueError(
            f"Could not read YOLO YAML model config {path}: {exc}"
        ) from exc

    # Mirror Ultralytics YAML.load tolerant decoding so control chars / invalid UTF-8
    # cannot cause Annolid to skip validation while Ultralytics still executes it.
    text = raw_bytes.decode("utf-8", errors="ignore")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    try:
        data = yaml.safe_load(text)
    except Exception as exc:
        raise ValueError(
            f"Refusing to load unparseable YOLO YAML model config {path}: {exc}"
        ) from exc

    def _check_nested_activation(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if str(k or "").strip().lower() == "activation" and v is not None:
                    raise ValueError(
                        f"Refusing to load YOLO YAML model config {path} containing "
                        "executable 'activation' field."
                    )
                _check_nested_activation(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _check_nested_activation(item)

    _check_nested_activation(data)

    if isinstance(data, dict):
        for section in ("backbone", "head"):
            layers = data.get(section)
            if layers is None:
                continue
            if not isinstance(layers, list):
                raise ValueError(
                    f"Refusing to load YOLO YAML model config {path}: invalid {section!r} section."
                )
            for layer in layers:
                if not isinstance(layer, list) or len(layer) < 3:
                    continue
                mod_name = layer[2]
                if not _is_safe_yolo_yaml_layer_name(mod_name):
                    raise ValueError(
                        f"Refusing to load YOLO YAML model config {path} with "
                        f"disallowed layer target {mod_name!r} in {section}."
                    )


def _ultralytics_rewritten_sibling_paths(path: Path) -> list[Path]:
    """Return sibling paths Ultralytics may silently substitute (unified scale YAML / yolov5u)."""
    siblings: list[Path] = []
    seen: set[str] = {str(path)}

    def _add(cand_str: str) -> None:
        if cand_str and cand_str not in seen:
            seen.add(cand_str)
            siblings.append(Path(cand_str))

    suffix_low = path.suffix.lower()
    if suffix_low in {".yaml", ".yml"}:
        unified_name = re.sub(r"(\d+)([nslmx])(.+)?$", r"\1\3", path.name)
        _add(str(path.with_name(unified_name)))
        if re.search(r"yolov[35][nslmx]6?u\.ya?ml$", path.name, re.IGNORECASE):
            _add(
                str(
                    path.with_name(re.sub(r"u(\.ya?ml)$", r"\1", path.name, flags=re.I))
                )
            )
    elif suffix_low == ".pt":
        if re.search(r"yolov[35][nslmx]6?\.pt$", path.name, re.IGNORECASE):
            _add(str(path.with_name(re.sub(r"(\.pt)$", r"u\1", path.name, flags=re.I))))
    return siblings


def _validate_local_checkpoint_file(path: Path) -> None:
    suffix_lower = path.suffix.lower()
    if suffix_lower in {".yaml", ".yml"}:
        _validate_yaml_model_config(path)
        return
    if suffix_lower not in _PICKLE_CHECKPOINT_SUFFIXES:
        return

    try:
        with path.open("rb") as fh:
            head4 = fh.read(4)
    except OSError:
        return

    is_pk_zip = head4 == b"PK\x03\x04"
    is_zip = zipfile.is_zipfile(path)
    if is_zip and not is_pk_zip:
        raise ValueError(
            f"Refusing to load polyglot ZIP YOLO checkpoint {path} "
            "(ZIP EOCD present without offset-0 PK header)."
        )

    if is_zip:
        try:
            with zipfile.ZipFile(path, "r") as zf:
                seen_pkl: set[str] = set()
                pkl_count = 0
                for info in zf.infolist():
                    if info.filename.endswith("data.pkl") or info.filename.endswith(
                        ".pkl"
                    ):
                        if info.filename in seen_pkl:
                            raise ValueError(
                                f"Refusing to load unsafe YOLO checkpoint {path}: "
                                f"duplicate ZIP pickle member {info.filename!r}"
                            )
                        seen_pkl.add(info.filename)
                        pkl_count += 1
                        with zf.open(info, "r") as fh:
                            blocked, _ = _scan_single_pickle_stream(
                                fh, fail_closed=True
                            )
                        if blocked is not None:
                            raise ValueError(
                                f"Refusing to load unsafe YOLO checkpoint {path}: "
                                f"blocked pickle global {blocked!r}"
                            )
                if pkl_count == 0:
                    raise ValueError(
                        f"Refusing to load ZIP YOLO checkpoint {path}: "
                        "archive contains no pickle payload."
                    )
        except ValueError:
            raise
        except (zipfile.BadZipFile, OSError) as exc:
            raise ValueError(
                f"Refusing to load malformed ZIP YOLO checkpoint {path}: {exc}"
            ) from exc
        return

    if tarfile.is_tarfile(path):
        try:
            with tarfile.open(path, "r:*") as tf:
                scanned_pickle = False
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    if member.name in {
                        "pickle",
                        "sys_info",
                        "storages",
                    } or member.name.endswith(".pkl"):
                        extracted = tf.extractfile(member)
                        if extracted is None:
                            continue
                        scanned_pickle = True
                        with extracted:
                            blocked, _ = _scan_single_pickle_stream(
                                extracted, fail_closed=True
                            )
                        if blocked is not None:
                            raise ValueError(
                                f"Refusing to load unsafe legacy TAR YOLO checkpoint {path}: "
                                f"blocked pickle global {blocked!r}"
                            )
                if not scanned_pickle:
                    raise ValueError(
                        f"Refusing to load legacy TAR YOLO checkpoint {path}: "
                        "no inspectable pickle member found."
                    )
        except ValueError:
            raise
        except (tarfile.TarError, OSError) as exc:
            raise ValueError(
                f"Refusing to load malformed TAR YOLO checkpoint {path}: {exc}"
            ) from exc
        return

    try:
        with path.open("rb") as fh:
            head = fh.read(2)
            fh.seek(0)
            is_pickle_header = len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5
            # Scan sequential pickle streams (legacy PyTorch .pt uses 5 streams).
            for stream_idx in range(16):
                pos_before = fh.tell()
                peek = fh.read(1)
                if not peek:
                    break
                fh.seek(pos_before)
                blocked, op_count = _scan_single_pickle_stream(
                    fh,
                    fail_closed=is_pickle_header or stream_idx > 0,
                )
                if blocked is not None:
                    raise ValueError(
                        f"Refusing to load unsafe YOLO checkpoint {path}: "
                        f"blocked pickle global {blocked!r}"
                    )
                if op_count == 0 or fh.tell() <= pos_before:
                    break
    except ValueError:
        raise
    except OSError:
        return


def validate_yolo_weight_source(
    weight_ref: Path | str,
    *,
    allow_remote_urls: bool = False,
) -> None:
    """Validate URL schemes, YAML model specs, and local PyTorch checkpoints."""
    raw = str(weight_ref or "").strip()
    if not raw:
        return
    # Ultralytics attempt_download_asset strips quotes before URL parsing.
    unquoted = raw.replace("'", "").replace('"', "").strip()
    lower = unquoted.lower()
    if _URL_SCHEME_RE.match(lower) and not _WINDOWS_DRIVE_RE.match(lower):
        if raw != unquoted:
            raise ValueError(
                f"Refusing to load YOLO weight with quoted URL syntax: {raw!r}"
            )
        if lower.startswith("https://") and allow_remote_urls:
            return
        if lower.startswith("https://"):
            raise ValueError(
                f"Refusing to load YOLO weight from remote URL without explicit opt-in: {raw!r}"
            )
        raise ValueError(
            f"Refusing to load YOLO weight from unsupported/insecure URL scheme: {raw!r}"
        )

    path = Path(raw).expanduser()
    candidates = [path, *_ultralytics_rewritten_sibling_paths(path)]
    for cand in candidates:
        try:
            if cand.is_file():
                _validate_local_checkpoint_file(cand)
        except OSError:
            continue


@dataclass(frozen=True)
class YOLOModelSpec:
    """Resolved configuration for loading a YOLO model."""

    weight_path: Path
    device: Any
    backend: str


def _normalize_weight_path(weight_name: str) -> Path:
    weight_path = Path(weight_name).expanduser()
    if weight_path.suffix == "" and not is_exported_yolo_model(weight_path):
        return weight_path.with_suffix(".pt")
    return weight_path


def _runtime_roots() -> tuple[Path, Path, Path]:
    module_root = Path(__file__).resolve().parent  # annolid/yolo
    annolid_root = module_root.parent  # annolid/
    project_root = annolid_root.parent  # repo root
    return module_root, annolid_root, project_root


def _default_weight_search_roots(*, official_asset: bool = False) -> tuple[Path, ...]:
    module_root, annolid_root, project_root = _runtime_roots()
    package_roots = tuple(
        annolid_root / subdir
        for subdir in ("realtime", "segmentation", "detector", "gui")
    )
    if official_asset:
        return (
            get_ultralytics_weights_cache_dir(),
            Path.home() / ".cache" / "ultralytics",
            module_root,
            annolid_root,
            project_root,
            Path.cwd(),
            *package_roots,
        )
    return (
        get_ultralytics_weights_cache_dir(),
        Path.home() / ".cache" / "ultralytics",
        module_root,
        annolid_root,
        project_root,
        Path.cwd(),
        Path.home() / "Downloads",
        *package_roots,
        project_root / "runs",
        annolid_root / "runs",
    )


def _dedupe_paths(paths: Iterable[Path]) -> Iterable[Path]:
    seen: set[Path] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        yield path


def _training_run_weight_paths(weight_name: str, weight_path: Path) -> Iterable[Path]:
    # Never substitute an old trained checkpoint when the caller asked for an
    # official Ultralytics pretrained asset (e.g. yolo11s-pose.pt) or an explicit path.
    if _is_explicit_path_spec(weight_name) or _looks_like_ultralytics_asset_weight(
        weight_path.name
    ):
        return
    if weight_path.name != "best.pt":
        return
    _, _, project_root = _runtime_roots()
    for rel_path in (
        "runs/pose/train/weights/best.pt",
        "runs/segment/train/weights/best.pt",
        "runs/detect/train/weights/best.pt",
    ):
        yield project_root / rel_path


def _candidate_weight_paths(
    weight_name: str, search_roots: Optional[Iterable[Path]] = None
) -> Iterable[Path]:
    """
    Yield candidate weight paths for a given model name.

    When *weight_name* is an explicit path (absolute or containing path separators),
    only that path is checked so missing explicit checkpoints fail loudly instead of
    silently substituting an unrelated checkpoint from another directory.
    """
    explicit = _is_explicit_path_spec(weight_name)
    raw_path = Path(weight_name).expanduser()
    weight_path = _normalize_weight_path(weight_name)

    if explicit:
        yield raw_path
        if weight_path != raw_path:
            yield weight_path
        return

    official_asset = _looks_like_ultralytics_asset_weight(weight_path.name)
    roots: list[Path] = []
    if search_roots:
        roots.extend(Path(root) for root in search_roots)
    roots.extend(_default_weight_search_roots(official_asset=official_asset))

    seen: set[Path] = set()
    if not official_asset:
        for direct in (raw_path, weight_path):
            if direct not in seen:
                seen.add(direct)
                yield direct

    for root in _dedupe_paths(roots):
        for candidate_rel in (raw_path, weight_path):
            candidate = (root / candidate_rel).resolve()
            if candidate in seen:
                continue
            seen.add(candidate)
            yield candidate

    for candidate in _training_run_weight_paths(weight_name, weight_path):
        if candidate not in seen:
            seen.add(candidate)
            yield candidate


def _ultralytics_asset_cache_target(weight_name: str) -> Optional[Path]:
    requested = str(weight_name or "").strip()
    if not requested:
        return None

    requested_path = Path(requested)
    requested_name = requested_path.name
    has_path_separators = ("/" in requested) or ("\\" in requested)
    is_remote = requested.lower().startswith(("http://", "https://"))
    candidate_name = requested_name if requested_path.suffix else f"{requested_name}.pt"
    looks_like_ultralytics_asset = _looks_like_ultralytics_asset_weight(candidate_name)
    if (
        is_remote
        or requested_path.is_absolute()
        or has_path_separators
        or not looks_like_ultralytics_asset
    ):
        return None

    return get_ultralytics_weights_cache_dir() / candidate_name


def resolve_weight_path(
    weight_name: str, search_roots: Optional[Iterable[Path]] = None
) -> Path:
    """
    Resolve a YOLO weight reference to an existing file or export directory if possible.

    Args:
        weight_name: Name or path provided by the user or registry.
        search_roots: Optional iterable of additional directories to search.

    Returns:
        Path: Existing model path if found; otherwise cache target (for bare official
        Ultralytics asset names) or the original path.
    """
    explicit = _is_explicit_path_spec(weight_name)
    for candidate in _candidate_weight_paths(weight_name, search_roots):
        if _is_supported_model_path(candidate):
            resolved = _maybe_cache_asset_weight(candidate, explicit_path=explicit)
            logger.info("YOLO weight resolved to %s", resolved)
            return resolved

    cache_target = _ultralytics_asset_cache_target(weight_name)
    if cache_target is not None:
        logger.info(
            "YOLO weight '%s' not found; will download to cache path %s",
            weight_name,
            cache_target,
        )
        return cache_target

    logger.info(
        "YOLO weight '%s' not found on disk; relying on Ultralytics resolution.",
        weight_name,
    )
    return Path(weight_name)


def ensure_mps_fallback_env() -> bool:
    """Enable PyTorch MPS CPU fallback on macOS unless explicitly overridden by user."""
    if sys.platform != "darwin":
        return False
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"


def _mps_is_available(torch_module: Any) -> bool:
    from annolid.utils.devices import is_mps_available

    try:
        return is_mps_available(torch_module)
    except Exception:
        return False


def resolve_yolo_device(requested: Optional[Any] = None) -> str:
    """Resolve an Ultralytics-compatible device token ('0', 'mps', 'cpu', etc.)."""
    raw = "" if requested is None else str(requested).strip()
    lowered = raw.lower()
    if lowered in {"cpu"}:
        return "cpu"
    if lowered in {"mps"}:
        ensure_mps_fallback_env()
        return "mps"
    if lowered in {"cuda", "gpu"}:
        return "0"
    if lowered.startswith("cuda:") and lowered.split(":", 1)[1].isdigit():
        return lowered.split(":", 1)[1]
    if raw and lowered not in {"auto", "best"}:
        return raw

    try:
        import torch
    except Exception:
        return "cpu"

    if torch.cuda.is_available():
        return "0"
    if _mps_is_available(torch):
        ensure_mps_fallback_env()
        return "mps"
    return "cpu"


def list_available_yolo_devices() -> list[tuple[str, str]]:
    """Return UI-friendly (label, value) device choices for YOLO training/inference."""
    options: list[tuple[str, str]] = [("Auto (recommended)", "")]
    try:
        import torch

        if torch.cuda.is_available():
            try:
                count = int(torch.cuda.device_count() or 1)
            except Exception:
                count = 1
            for idx in range(count):
                try:
                    name = torch.cuda.get_device_name(idx)
                    options.append((f"CUDA (GPU {idx}) — {name}", str(idx)))
                except Exception:
                    options.append((f"CUDA (GPU {idx})", str(idx)))
        if _mps_is_available(torch):
            options.append(("Apple MPS", "mps"))
    except (ImportError, RuntimeError, AttributeError, OSError, ValueError):
        logger.debug(
            "Failed to enumerate PyTorch accelerator devices for YOLO",
            exc_info=True,
        )
    options.append(("CPU", "cpu"))
    return options


def _should_use_sibling_tensorrt_engine(resolved: Path) -> Optional[Path]:
    engine_path = resolved.with_suffix(".engine")
    if not engine_path.is_file():
        return None
    if resolved.suffix.lower() == ".engine":
        return engine_path
    try:
        if resolved.is_file():
            # Avoid silently loading a stale TensorRT engine built before weights were retrained.
            if engine_path.stat().st_mtime < resolved.stat().st_mtime:
                logger.info(
                    "Ignoring stale TensorRT engine %s (older than %s)",
                    engine_path,
                    resolved,
                )
                return None
    except OSError:
        return None
    return engine_path


def select_backend(
    weight_name: str,
    search_roots: Optional[Iterable[Path]] = None,
    *,
    device: Optional[str] = None,
) -> YOLOModelSpec:
    """
    Detect available hardware and return the best backend for the provided model.

    The selection order follows TensorRT (if fresh engine exists + CUDA) -> CUDA -> Apple MPS -> CPU.
    """
    import torch

    resolved = resolve_weight_path(weight_name, search_roots=search_roots)

    # CoreML packages are tied to Apple devices and should bypass CUDA/TensorRT selection.
    if resolved.suffix.lower() == ".mlpackage":
        if not resolved.exists():
            raise FileNotFoundError(f"CoreML package '{resolved}' not found on disk.")
        logger.info("Using CoreML package for %s", resolved)
        return YOLOModelSpec(
            weight_path=resolved, device=torch.device("cpu"), backend="CoreML (CPU)"
        )

    # OpenVINO / NCNN / SavedModel / TFLite directory or non-PyTorch exports.
    if is_exported_yolo_model(resolved) and resolved.suffix.lower() not in {
        ".engine",
        ".onnx",
    }:
        if not resolved.exists():
            raise FileNotFoundError(f"Exported YOLO model '{resolved}' not found.")
        return YOLOModelSpec(
            weight_path=resolved,
            device=torch.device("cpu"),
            backend=f"Export ({resolved.suffix or resolved.name})",
        )

    requested = "" if device is None else str(device).strip().lower()
    prefer_cpu = requested == "cpu"
    prefer_mps = requested == "mps"
    prefer_cuda = (
        requested.startswith("cuda")
        or requested.isdigit()
        or requested == "gpu"
        or (
            "," in requested
            and all(tok.strip().isdigit() for tok in requested.split(","))
        )
    )

    is_explicit = _is_explicit_path_spec(weight_name)
    if is_explicit and not resolved.exists():
        raise FileNotFoundError(f"Explicit YOLO weight path does not exist: {resolved}")

    is_pt = resolved.suffix.lower() == ".pt"
    is_engine = resolved.suffix.lower() == ".engine"

    if is_engine:
        if prefer_cpu or prefer_mps:
            raise RuntimeError(
                f"TensorRT engine '{resolved}' requires CUDA and cannot run on device={device!r}."
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"TensorRT engine '{resolved}' requires an available CUDA GPU."
            )
        cuda_idx = "0"
        if requested.isdigit():
            cuda_idx = requested
        elif "," in requested:
            first = requested.split(",", 1)[0].strip()
            if first.isdigit():
                cuda_idx = first
        elif requested.startswith("cuda:") and requested.split(":", 1)[1].isdigit():
            cuda_idx = requested.split(":", 1)[1]
        torch_device = torch.device(f"cuda:{cuda_idx}")
        logger.info("Using TensorRT engine for %s", resolved)
        return YOLOModelSpec(
            weight_path=resolved, device=torch_device, backend="TensorRT (GPU)"
        )

    # TensorRT takes precedence when CUDA is used and a fresh engine exists alongside the weight.
    if not prefer_cpu and not prefer_mps and torch.cuda.is_available():
        cuda_idx = "0"
        if requested.isdigit():
            cuda_idx = requested
        elif "," in requested:
            first = requested.split(",", 1)[0].strip()
            if first.isdigit():
                cuda_idx = first
        elif requested.startswith("cuda:") and requested.split(":", 1)[1].isdigit():
            cuda_idx = requested.split(":", 1)[1]
        try:
            dev_count = int(torch.cuda.device_count() or 1)
            if int(cuda_idx) >= dev_count:
                logger.warning(
                    "Requested CUDA device %s out of range (count=%d); falling back to cuda:0.",
                    cuda_idx,
                    dev_count,
                )
                cuda_idx = "0"
        except Exception:
            cuda_idx = "0"
        torch_device = torch.device(f"cuda:{cuda_idx}")
        engine_path = _should_use_sibling_tensorrt_engine(resolved) if is_pt else None
        if engine_path is not None:
            logger.info("Using TensorRT engine for %s", engine_path)
            return YOLOModelSpec(
                weight_path=engine_path, device=torch_device, backend="TensorRT (GPU)"
            )

        if is_pt or resolved.exists():
            backend_name = (
                "ONNX (GPU)" if resolved.suffix.lower() == ".onnx" else "PyTorch (GPU)"
            )
            logger.info("Using %s backend on CUDA for %s", backend_name, resolved)
            return YOLOModelSpec(
                weight_path=resolved, device=torch_device, backend=backend_name
            )
        raise FileNotFoundError(
            f"CUDA available but weight '{resolved}' could not be located."
        )

    # Apple Silicon MPS acceleration
    if not prefer_cpu and not prefer_cuda and _mps_is_available(torch):
        ensure_mps_fallback_env()
        torch_device = torch.device("mps")
        if is_pt or resolved.exists():
            if resolved.suffix.lower() == ".onnx":
                return YOLOModelSpec(
                    weight_path=resolved,
                    device=torch.device("cpu"),
                    backend="ONNX (CPU)",
                )
            logger.info("Using PyTorch backend on Apple MPS for %s", resolved)
            return YOLOModelSpec(
                weight_path=resolved, device=torch_device, backend="PyTorch (MPS)"
            )
        raise FileNotFoundError(
            f"MPS available but weight '{resolved}' could not be located."
        )

    # CPU fallback
    torch_device = torch.device("cpu")
    if is_pt or resolved.exists():
        if not prefer_cpu:
            logger.warning(
                "No compatible GPU detected; running %s on CPU. Expect reduced performance.",
                resolved,
            )
        backend_name = (
            "ONNX (CPU)" if resolved.suffix.lower() == ".onnx" else "PyTorch (CPU)"
        )
        return YOLOModelSpec(
            weight_path=resolved, device=torch_device, backend=backend_name
        )

    raise FileNotFoundError(
        f"Unable to locate model weights for '{weight_name}'. Provide a valid path."
    )


def load_yolo_model(
    weight_name: str,
    search_roots: Optional[Iterable[Path]] = None,
    *,
    device: Optional[str] = None,
):
    """
    Load a YOLO model with automatic backend selection.

    Returns:
        tuple(model, YOLOModelSpec)
    """
    validate_yolo_weight_source(weight_name)
    configure_ultralytics_cache()
    spec = select_backend(weight_name, search_roots=search_roots, device=device)
    validate_yolo_weight_source(spec.weight_path)
    YOLO = import_ultralytics_symbol("YOLO", purpose="YOLO inference")

    model = YOLO(str(spec.weight_path))
    if spec.weight_path.suffix.lower() == ".pt" and "TensorRT" not in spec.backend:
        model.to(spec.device)
    return model, spec


def export_yolo_weights(
    weight_name: str,
    *,
    export_format: Optional[str] = None,
    imgsz: Optional[Any] = 640,
    half: bool = False,
    device: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Export YOLO weights to an Ultralytics-supported deployment format."""
    export_kwargs: dict[str, Any] = dict(kwargs)
    kw_format = export_kwargs.pop("format", None)
    if export_format is not None and kw_format is not None:
        if str(export_format).strip().lower() != str(kw_format).strip().lower():
            raise ValueError(
                f"Conflicting export formats: export_format={export_format!r} vs format={kw_format!r}"
            )
    resolved_format = (
        str(
            export_format if export_format is not None else (kw_format or "onnx")
        ).strip()
        or "onnx"
    )

    validate_yolo_weight_source(weight_name)
    configure_ultralytics_cache()
    resolved = resolve_weight_path(weight_name)
    validate_yolo_weight_source(resolved)
    YOLO = import_ultralytics_symbol("YOLO", purpose="YOLO export")
    model = YOLO(str(resolved))

    eff_device: Optional[str] = None
    if device is not None and str(device).strip():
        eff_device = resolve_yolo_device(device)

    fmt_lower = resolved_format.lower()
    _cuda_only_fp16_formats = {"onnx", "engine", "torchscript", "jit"}
    eff_half = bool(half)
    if eff_half and fmt_lower in _cuda_only_fp16_formats:
        check_dev = eff_device if eff_device is not None else resolve_yolo_device(None)
        if check_dev in {"cpu", "mps"} or check_dev.startswith("mps:"):
            logger.warning(
                "Disabling half=True for YOLO %s export on device=%r (FP16 requires CUDA).",
                fmt_lower,
                check_dev,
            )
            eff_half = False
        elif eff_device is None:
            # Ultralytics Exporter defaults device=None to CPU for ONNX/TorchScript;
            # pass resolved CUDA device explicitly when FP16 export is requested.
            eff_device = check_dev

    export_kwargs["format"] = resolved_format
    export_kwargs["half"] = eff_half
    if imgsz is not None:
        if isinstance(imgsz, (list, tuple)):
            export_kwargs["imgsz"] = [int(v) for v in imgsz]
        else:
            export_kwargs["imgsz"] = int(imgsz)
    else:
        export_kwargs.pop("imgsz", None)
    if eff_device is not None:
        export_kwargs["device"] = eff_device
    else:
        export_kwargs.pop("device", None)
    try:
        return model.export(**export_kwargs)
    finally:
        try:
            from annolid.utils.devices import clear_device_cache

            clear_device_cache()
        except Exception:
            logger.debug(
                "Device cache cleanup skipped after YOLO export", exc_info=True
            )
