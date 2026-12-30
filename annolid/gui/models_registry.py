from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path
from threading import RLock
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from annolid.utils.model_assets import (
    candidate_model_paths,
    model_downloads_dir,
    resolve_existing_model_path,
)
from annolid.features.dino_models import (
    DEFAULT_DINO_FEATURE_MODEL_ID,
    iter_dino_feature_models,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Declarative AI model descriptor for the GUI dropdown and prediction pipeline.

    Only ``display_name``, ``identifier``, and ``weight_file`` are required so
    existing positional callers remain 100% compatible. Optional metadata fields
    allow registering new AI models (including custom plugins) without editing
    dropdown, identity, or worker dispatch switch statements.
    """

    display_name: str
    identifier: str
    weight_file: str
    family: str = ""
    category: str = ""
    recommended: bool = False
    requires_seed_shapes: bool = True
    supports_video: bool = True
    supports_image: bool = False
    supports_pdf: bool = False
    capability_key: str = ""
    description: str = ""
    status_provider: Optional[Callable[["ModelConfig"], str]] = None
    task: str = ""


_MODEL_REGISTRY_LOCK = RLock()


def _describe_ocria_status(_model: ModelConfig) -> str:
    try:
        from annolid.core.models.adapters.ocria_nano_onnx import (
            inspect_ocria_model_dir,
        )

        info = inspect_ocria_model_dir(verify_checksums=False)
        if info.get("ready"):
            scripts = ", ".join(info.get("installed_scripts") or ()) or "latin"
            return f"Ready locally ({scripts}) in {info.get('model_dir')}"
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        logger.debug("Unable to inspect local OCRia-nano-1 model status", exc_info=True)
    return "Auto-downloads on first run (~13.3 MB multilingual ONNX, CPU)"


# List of built-in and dynamically registered model configurations
MODEL_REGISTRY: List[ModelConfig] = [
    ModelConfig("SAM_HQ", "sam_hq", "sam_hq.pt", family="sam", category="Segmentation"),
    ModelConfig(
        "EfficientVit_SAM",
        "efficientvit_sam",
        "efficientvit_sam.pt",
        family="sam",
        category="Segmentation",
    ),
    ModelConfig(
        "EfficientTAM_s",
        "efficienttam_s",
        "efficienttam_s.pt",
        family="efficienttam",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "EfficientTAM_ti",
        "efficienttam_ti",
        "efficienttam_ti.pt",
        family="efficienttam",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "Cutie",
        "Cutie",
        "Cutie.pt",
        family="cutie",
        category="Tracking and video segmentation",
        recommended=True,
    ),
    ModelConfig(
        "Cutie (SAM3 Body Parts)",
        "cutie_sam3_bodyparts",
        "cutie-sam3-bodyparts.pth",
        family="cutie",
        category="Tracking and video segmentation",
        recommended=True,
    ),
    ModelConfig(
        "Cutie (Original Base Mega)",
        "cutie_original",
        "cutie-base-mega.orig.pth",
        family="cutie",
        category="Tracking and video segmentation",
        recommended=True,
    ),
    ModelConfig(
        "CoTracker",
        "CoTracker",
        "CoTracker.pt",
        family="cotracker",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "CoWTracker",
        "CoWTracker",
        "facebook/cowtracker",
        family="cowtracker",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "TAPNext (ONNX)",
        "TAPNext",
        "downloads/tapnext.onnx",
        family="tapnext",
        category="Tracking and video segmentation",
        recommended=True,
    ),
    ModelConfig(
        "VideoMT ViT-S (ONNX)",
        "videomt",
        "downloads/videomt_yt_2019_vit_small_52.8.onnx",
        family="videomt",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "OCRia-nano-1 (ONNX OCR)",
        "ocria_nano_ocr",
        "OCRIA_NANO_ONNX",
        family="ocr",
        category="OCR and document / overlay reading",
        recommended=True,
        requires_seed_shapes=False,
        supports_video=True,
        supports_image=True,
        supports_pdf=True,
        capability_key="ocr",
        description=(
            "OCRia-nano-1 (ONNX CPU OCR) — zero-shot multilingual text detection "
            "and recognition across video frames, multi-page PDFs, and images "
            "(no seed frame or PyTorch required). Click Pred to OCR the video or "
            "PDF and auto-load per-frame/per-page results onto the canvas."
        ),
        status_provider=_describe_ocria_status,
    ),
    ModelConfig(
        "INSID3 Video (DINOv3)",
        "insid3_video",
        "INSID3_VIDEO_DINOV3",
        family="insid3",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "Instance Body Part Segmentation",
        "body_part_seg",
        "INSTANCE_BODY_PART_SEG",
        family="body_part_seg",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "3D Mouse Atlas Body Parts (ANTs SyN)",
        "body_part_mouse_3d_atlas",
        "MOUSE_3D_ATLAS_BODY_PARTS",
        family="body_part_seg",
        category="Tracking and video segmentation",
        description=(
            "Zero-shot ANTs-inspired 3D Mouse Atlas Rigid -> Articulated -> "
            "Symmetric Diffeomorphic (SyN) registration inside tracked Cutie/SAM/YOLO "
            "instance masks to estimate semantic mouse body parts (head, snout, ear, "
            "torso, tail) without manual part seeds."
        ),
    ),
    ModelConfig(
        "sam2_hiera_s",
        "sam2_hiera_s",
        "sam2_hiera_s.pt",
        family="sam2",
        category="Segmentation",
    ),
    ModelConfig(
        "sam2_hiera_l",
        "sam2_hiera_l",
        "sam2_hiera_l.pt",
        family="sam2",
        category="Segmentation",
    ),
    ModelConfig(
        "SAM3",
        "sam3",
        "sam3",
        family="sam3",
        category="Segmentation",
        recommended=True,
    ),
    ModelConfig(
        "YOLO11n",
        "yolo11n",
        "yolo11n-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        recommended=True,
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO11x",
        "yolo11x",
        "yolo11x-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO11n-pose",
        "yolo11n-pose",
        "yolo11n-pose.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO11x-pose",
        "yolo11x-pose",
        "yolo11x-pose.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "yoloe-11s-seg.pt",
        "yoloe-11s-seg.pt",
        "yoloe-11s-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "yoloe-11l-seg.pt",
        "yoloe-11l-seg.pt",
        "yoloe-11l-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    # YOLOE-26 (prompted: text + visual prompts)
    ModelConfig(
        "YOLOE-26s-seg (Prompted)",
        "yoloe-26s-seg",
        "yoloe-26s-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLOE-26m-seg (Prompted)",
        "yoloe-26m-seg",
        "yoloe-26m-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLOE-26l-seg (Prompted)",
        "yoloe-26l-seg",
        "yoloe-26l-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    # YOLOE-26 prompt-free (built-in vocabulary; do not provide prompts)
    ModelConfig(
        "YOLOE-26s-seg (Prompt-free)",
        "yoloe-26s-seg-pf",
        "yoloe-26s-seg-pf.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLOE-26m-seg (Prompt-free)",
        "yoloe-26m-seg-pf",
        "yoloe-26m-seg-pf.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLOE-26l-seg (Prompt-free)",
        "yoloe-26l-seg-pf",
        "yoloe-26l-seg-pf.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO26n-seg",
        "yolo26n-seg",
        "yolo26n-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO26x-seg",
        "yolo26x-seg",
        "yolo26x-seg.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO26n-pose",
        "yolo26n-pose",
        "yolo26n-pose.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "YOLO26x-pose",
        "yolo26x-pose",
        "yolo26x-pose.pt",
        family="yolo",
        category="YOLO / prompted detection",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "DINOv3 Keypoint Tracker",
        "dinov3_keypoint_tracker",
        "DINO_KEYPOINT_TRACKER",
        family="dino_keypoint",
        category="Tracking and video segmentation",
    ),
    ModelConfig(
        "Cutie + DINOv3 Keypoint Segmentation",
        "dino_kpseg_tracker",
        "DINO_KPSEG_TRACKER_DEFAULT",
        family="dino_kpseg_tracker",
        category="Tracking and video segmentation",
        recommended=True,
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "DINOv3 Keypoint Segmentation",
        "dino_kpseg",
        "DINO_KPSEG_DEFAULT",
        family="dino_kpseg",
        category="Tracking and video segmentation",
        recommended=True,
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "MediaPipe Pose",
        "mediapipe_pose",
        "mediapipe_pose",
        family="mediapipe",
        category="Pose and realtime",
        recommended=True,
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "MediaPipe Hands",
        "mediapipe_hands",
        "mediapipe_hands",
        family="mediapipe",
        category="Pose and realtime",
        requires_seed_shapes=False,
    ),
    ModelConfig(
        "MediaPipe Face",
        "mediapipe_face",
        "mediapipe_face",
        family="mediapipe",
        category="Pose and realtime",
        requires_seed_shapes=False,
    ),
]


# Registry for patch-similarity (DINO) backbones. These identifiers correspond
# to Hugging Face model IDs and may require gated access for DINOv3 checkpoints.
PATCH_SIMILARITY_MODELS = [
    ModelConfig(model.display_name, model.model_id, "")
    for model in iter_dino_feature_models()
]

PATCH_SIMILARITY_DEFAULT_MODEL = DEFAULT_DINO_FEATURE_MODEL_ID


MODEL_PATH_DEFAULTS: Dict[str, str] = {
    "dino_kpseg": "runs/dino_kpseg/train/weights/best.pt",
    "dino_kpseg_tracker": "runs/dino_kpseg/train/weights/best.pt",
    "videomt": "downloads/videomt_yt_2019_vit_small_52.8.onnx",
}


def _config_override_path(
    config: Optional[Dict[str, Any]], identifier: str
) -> Optional[str]:
    root_cfg = config if isinstance(config, dict) else {}
    ai_cfg = root_cfg.get("ai") if isinstance(root_cfg.get("ai"), dict) else {}
    path_cfg = (
        ai_cfg.get("model_path_defaults")
        if isinstance(ai_cfg.get("model_path_defaults"), dict)
        else {}
    )
    value = path_cfg.get(identifier)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _settings_override_path(settings: Any, identifier: str) -> Optional[str]:
    if settings is None:
        return None
    try:
        raw = settings.value(f"ai/model_paths/{identifier}", "")
    except Exception:
        return None
    text = str(raw or "").strip()
    return text or None


def resolve_model_weight_path(
    model: ModelConfig,
    *,
    config: Optional[Dict[str, Any]] = None,
    settings: Any = None,
) -> str:
    """Resolve runtime weight path for models with configurable local defaults."""
    identifier = str(model.identifier)
    settings_override = _settings_override_path(settings, identifier)
    config_override = _config_override_path(config, identifier)
    default_override = MODEL_PATH_DEFAULTS.get(identifier)

    override = settings_override or config_override or default_override
    if override:
        existing = resolve_existing_model_path(str(override))
        if existing is not None:
            return str(existing)

        # Respect explicit user/project overrides even when they are missing.
        # Auto-discovery fallback should only apply to built-in defaults.
        explicit_override = settings_override or config_override
        if not explicit_override and identifier in ("dino_kpseg", "dino_kpseg_tracker"):
            from annolid.utils.runs import find_latest_checkpoint

            latest = find_latest_checkpoint(
                task="dino_kpseg", model="train", filename="best.pt"
            )
            if latest is not None and latest.exists():
                return str(latest)

        return str(override)
    return str(model.weight_file)


_BUILTIN_RECOMMENDED_ORDER: Tuple[str, ...] = (
    "SegmentAnything (Edge)",
    "Cutie",
    "Cutie (SAM3 Body Parts)",
    "Cutie (Original Base Mega)",
    "SAM3",
    "Cutie + DINOv3 Keypoint Segmentation",
    "DINOv3 Keypoint Segmentation",
    "TAPNext (ONNX)",
    "OCRia-nano-1 (ONNX OCR)",
    "YOLO11n",
    "MediaPipe Pose",
)

_NON_YOLO_FAMILY_KEYWORDS: Tuple[str, ...] = (
    "sam",
    "dinov",
    "dino",
    "cotracker",
    "cowtracker",
    "tapnext",
    "cutie",
    "efficientvit",
    "mediapipe",
    "maskrcnn",
    "videomt",
    "insid3",
    "body_part",
    "ocria",
    "ocr",
)

_YOLO_WEIGHT_EXTENSIONS: Tuple[str, ...] = (
    ".pt",
    ".pth",
    ".onnx",
    ".engine",
    ".mlpackage",
    ".torchscript",
    ".tflite",
    ".pb",
    ".mlmodel",
    ".mnn",
    ".rknn",
    ".om",
)

_YOLO_EXPORT_DIR_SUFFIXES: Tuple[str, ...] = (
    "_openvino_model",
    "_ncnn_model",
    "_saved_model",
    "_paddle_model",
    "_imx_model",
    "_web_model",
    "_edgetpu_model",
)


def register_ai_model(
    config: ModelConfig,
    *,
    replace: bool = False,
    prepend: bool = False,
) -> ModelConfig:
    """Thread-safely register a ``ModelConfig`` in ``MODEL_REGISTRY``.

    Raises ``ValueError`` if required fields are empty or if an entry with the
    same case-insensitive ``identifier`` already exists and ``replace=False``.
    """
    display = str(config.display_name or "").strip()
    identifier = str(config.identifier or "").strip()
    weight_file = str(config.weight_file or "").strip()
    if not display:
        raise ValueError("ModelConfig.display_name must be non-empty.")
    if not identifier:
        raise ValueError("ModelConfig.identifier must be non-empty.")
    if not weight_file:
        raise ValueError("ModelConfig.weight_file must be non-empty.")

    key = identifier.lower()
    with _MODEL_REGISTRY_LOCK:
        existing_idx = next(
            (
                idx
                for idx, entry in enumerate(MODEL_REGISTRY)
                if str(entry.identifier or "").strip().lower() == key
            ),
            None,
        )
        if existing_idx is not None:
            if not replace:
                raise ValueError(
                    f"AI model identifier {identifier!r} is already registered."
                )
            if prepend:
                MODEL_REGISTRY.pop(existing_idx)
                MODEL_REGISTRY.insert(0, config)
            else:
                MODEL_REGISTRY[existing_idx] = config
        elif prepend:
            MODEL_REGISTRY.insert(0, config)
        else:
            MODEL_REGISTRY.append(config)
    return config


def unregister_ai_model(identifier: str) -> bool:
    """Thread-safely remove a model from ``MODEL_REGISTRY`` by identifier."""
    key = str(identifier or "").strip().lower()
    if not key:
        return False
    with _MODEL_REGISTRY_LOCK:
        for idx, entry in enumerate(MODEL_REGISTRY):
            if str(entry.identifier or "").strip().lower() == key:
                MODEL_REGISTRY.pop(idx)
                return True
    return False


def get_model_config_by_identifier(identifier: str) -> Optional[ModelConfig]:
    """Return the registered ``ModelConfig`` matching ``identifier`` (case-insensitive)."""
    key = str(identifier or "").strip().lower()
    if not key:
        return None
    with _MODEL_REGISTRY_LOCK:
        for entry in MODEL_REGISTRY:
            if str(entry.identifier or "").strip().lower() == key:
                return entry
    return None


def get_recommended_ai_model_names(
    *,
    include_legacy_point_prompt: bool = True,
) -> Tuple[str, ...]:
    """Return recommended AI dropdown model display names in stable priority order.

    Built-in recommended models preserve their canonical ordering, and any
    dynamically registered ``ModelConfig(..., recommended=True)`` entries are
    appended automatically.
    """
    with _MODEL_REGISTRY_LOCK:
        snapshot = list(MODEL_REGISTRY)

    recommended_by_name = {
        str(cfg.display_name).strip()
        for cfg in snapshot
        if bool(cfg.recommended) and str(cfg.display_name or "").strip()
    }
    ordered: List[str] = []
    seen = set()

    for name in _BUILTIN_RECOMMENDED_ORDER:
        if name == "SegmentAnything (Edge)":
            if include_legacy_point_prompt and name not in seen:
                ordered.append(name)
                seen.add(name)
            continue
        if name in recommended_by_name and name not in seen:
            ordered.append(name)
            seen.add(name)

    for cfg in snapshot:
        if not cfg.recommended:
            continue
        name = str(cfg.display_name or "").strip()
        if name and name not in seen:
            ordered.append(name)
            seen.add(name)

    return tuple(ordered)


def _leaf_lower(raw: str) -> str:
    text = str(raw or "").strip().lower()
    if not text:
        return ""
    if "/" in text or "\\" in text:
        return text.replace("\\", "/").rsplit("/", 1)[-1]
    return text


def infer_model_family(
    identifier: str,
    weight: str = "",
    *,
    config: Optional[ModelConfig] = None,
) -> str:
    """Resolve the canonical model family for a registered or custom checkpoint."""
    if config is not None:
        explicit = str(getattr(config, "family", "") or "").strip().lower()
        if explicit:
            return explicit

    ident = str(identifier or "").strip().lower()
    wt = str(weight or "").strip().lower()

    if ident:
        registered = get_model_config_by_identifier(ident)
        if registered is not None:
            reg_family = str(registered.family or "").strip().lower()
            if reg_family:
                return reg_family

    # Prefix / exact-identifier checks take precedence over path substrings.
    if ident.startswith("cutie_custom:"):
        return "cutie"

    ident_leaf = _leaf_lower(ident)
    wt_leaf = _leaf_lower(wt)
    leaf_key = f"{ident_leaf} {wt_leaf}"
    full_key = f"{ident} {wt}"
    norm_wt = wt.replace("\\", "/")
    norm_ident = ident.replace("\\", "/")

    # Explicit YOLO markers on filename/identifier or managed YOLO run paths win
    # even if an ancestor folder happens to contain "sam", "dino", or "ocr".
    if (
        "yolo" in ident_leaf
        or "yolo" in wt_leaf
        or "/yolo/" in norm_wt
        or "/yolo/" in norm_ident
    ):
        return "yolo"

    if (
        ident == "dino_kpseg_tracker"
        or "dino_kpseg_tracker" in full_key
        or "dinokpseg_tracker" in full_key
    ):
        return "dino_kpseg_tracker"
    if (
        ident == "dino_kpseg"
        or "dino_kpseg" in full_key
        or "dinokpseg" in full_key
        or "kpseg" in leaf_key
    ):
        return "dino_kpseg"
    if ident == "dinov3_keypoint_tracker" or wt == "dino_keypoint_tracker":
        return "dino_keypoint"
    if "insid3" in leaf_key or ident == "insid3_video":
        return "insid3"
    if "cutie" in leaf_key:
        return "cutie"
    if "body_part" in leaf_key or "body-part" in leaf_key:
        return "body_part_seg"
    if ident == "cotracker" or wt_leaf == "cotracker.pt" or "cotracker" in leaf_key:
        return "cotracker"
    if (
        ident == "cowtracker"
        or wt_leaf == "cowtracker.pt"
        or "cowtracker" in leaf_key
        or "facebook/cowtracker" in norm_wt
    ):
        return "cowtracker"
    if ident == "tapnext" or "tapnext" in leaf_key:
        return "tapnext"
    if ident == "videomt" or "videomt" in leaf_key:
        return "videomt"
    if "efficienttam" in leaf_key:
        return "efficienttam"
    if (
        ident in {"ocria_nano_ocr", "ocria_nano_1", "ocria_nano_onnx", "ocr"}
        or "ocria" in ident_leaf
        or "ocria" in wt_leaf
    ):
        return "ocr"
    if "mediapipe" in leaf_key:
        return "mediapipe"
    if ident == "sam3" or wt_leaf == "sam3":
        return "sam3"
    if ident_leaf.startswith("sam2") or wt_leaf.startswith("sam2"):
        return "sam2"
    if "sam" in leaf_key or "efficientvit" in leaf_key:
        return "sam"

    if (
        (
            wt_leaf.endswith(_YOLO_WEIGHT_EXTENSIONS)
            or wt_leaf.endswith(_YOLO_EXPORT_DIR_SUFFIXES)
        )
        and not any(kw in ident_leaf for kw in _NON_YOLO_FAMILY_KEYWORDS)
        and not any(kw in wt_leaf for kw in _NON_YOLO_FAMILY_KEYWORDS)
    ):
        return "yolo"

    return ""


def get_runtime_model_registry(
    *,
    config: Optional[Dict[str, Any]] = None,
    settings: Any = None,
) -> List[ModelConfig]:
    """Return model registry with runtime-resolved model paths."""
    with _MODEL_REGISTRY_LOCK:
        snapshot = list(MODEL_REGISTRY)
    resolved: List[ModelConfig] = []
    for model in snapshot:
        weight_path = resolve_model_weight_path(model, config=config, settings=settings)
        if weight_path != model.weight_file:
            resolved.append(replace(model, weight_file=weight_path))
        else:
            resolved.append(model)
    return resolved


def is_realtime_compatible_model(model: ModelConfig) -> bool:
    """Return True for models supported by ``annolid.realtime.perception``."""
    inferred = infer_model_family(
        model.identifier,
        model.weight_file,
        config=model,
    )
    return inferred in {"mediapipe", "yolo"}


def get_realtime_model_registry(
    *,
    config: Optional[Dict[str, Any]] = None,
    settings: Any = None,
) -> List[ModelConfig]:
    """Return only realtime-compatible model presets (YOLO/YOLOE and MediaPipe)."""
    return [
        model
        for model in get_runtime_model_registry(config=config, settings=settings)
        if is_realtime_compatible_model(model)
    ]


def validate_model_registry_entries(
    registry: Iterable[ModelConfig],
) -> Tuple[bool, List[str], List[str]]:
    """
    Validate schema and runtime integrity for model registry entries.

    Returns:
        (is_valid, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []
    seen_ids: Dict[str, str] = {}

    for entry in registry:
        display = str(entry.display_name or "").strip()
        identifier = str(entry.identifier or "").strip()
        weight_file = str(entry.weight_file or "").strip()

        if not display:
            errors.append("Model entry has empty display_name.")
        if not identifier:
            errors.append(f"Model '{display or '<unknown>'}' has empty identifier.")
        if not weight_file:
            errors.append(f"Model '{display or identifier}' has empty weight_file.")

        lowered = identifier.lower()
        if lowered:
            existing = seen_ids.get(lowered)
            if existing is not None:
                if existing == identifier:
                    errors.append(f"Duplicate model identifier: '{identifier}'.")
                else:
                    errors.append(
                        f"Duplicate model identifier (case-insensitive): '{identifier}' conflicts with '{existing}'."
                    )
            else:
                seen_ids[lowered] = identifier

        if identifier in MODEL_PATH_DEFAULTS:
            resolved = resolve_existing_model_path(weight_file)
            if resolved is None:
                preferred = candidate_model_paths(weight_file)[0]
                warnings.append(
                    f"Model '{display}' currently unavailable: expected local weights at '{preferred}'."
                )

    return len(errors) == 0, errors, warnings


def get_model_unavailable_reason(model: ModelConfig) -> Optional[str]:
    """
    Return user-facing availability reason for model entries that require local paths.
    """
    identifier = str(model.identifier)
    if identifier not in MODEL_PATH_DEFAULTS:
        return None
    resolved = resolve_existing_model_path(str(model.weight_file))
    if resolved is not None:
        return None
    preferred = candidate_model_paths(str(model.weight_file))[0]
    return f"Missing local weights: {preferred}"


CUTIE_MODEL_DESCRIPTIONS: Dict[str, str] = {
    "Cutie": (
        "Original Cutie VOS (default) — upstream dense 35.0M-parameter Cutie "
        "Base Mega checkpoint (134 MB) for general video object segmentation."
    ),
    "cutie_sam3_bodyparts": (
        "Improved Compact Cutie VOS — 15.8M parameters (-55%), 30 MB checkpoint, "
        "1.5x–2.7x faster, SAM 3.1 + DINOv3 distilled for multi-instance and "
        "coarse/fine anatomical body-part tracking."
    ),
    "cutie_original": (
        "Original Upstream Cutie Base Mega — explicitly pins the untouched "
        "35.0M-parameter dense checkpoint (134 MB) even when an override is set."
    ),
}


def inspect_pytorch_checkpoint_keys(
    path: Path,
    *,
    max_raw_bytes: int = 262_144,
    max_strings: int = 4096,
) -> frozenset[str]:
    """Safely extract string keys from a PyTorch ``.pth``/``.pt`` file without ``torch`` or unpickling.

    Inspects ``*/data.pkl`` inside PyTorch ZIP archives (or raw pickle streams for legacy
    checkpoints) via ``pickletools.genops``, which tokenizes opcodes as inert data without
    importing modules, instantiating classes, executing pickle gadgets, or reading tensors.
    """
    import io
    import pickletools
    import zipfile

    if not path.is_file():
        return frozenset()

    def _extract_strings(buf: bytes, *, max_streams: int = 6) -> set[str]:
        found: set[str] = set()
        stream = io.BytesIO(buf)
        for _ in range(max_streams):
            pos_before = stream.tell()
            if pos_before >= len(buf) or len(found) >= max_strings:
                break
            saw_stop = False
            try:
                for opcode, arg, _pos in pickletools.genops(stream):
                    if isinstance(arg, str) and arg:
                        found.add(arg)
                        if len(found) >= max_strings:
                            break
                    elif isinstance(arg, (bytes, bytearray)) and 0 < len(arg) <= 128:
                        try:
                            found.add(arg.decode("utf-8"))
                        except UnicodeDecodeError:
                            pass
                    if opcode.name == "STOP":
                        saw_stop = True
                        break
            except Exception:
                break
            if not saw_stop or stream.tell() <= pos_before:
                break
        return found

    try:
        if zipfile.is_zipfile(path):
            collected: set[str] = set()
            with zipfile.ZipFile(path, "r") as zf:
                pkl_names = [
                    name
                    for name in zf.namelist()
                    if name.endswith("data.pkl") or name.endswith(".pkl")
                ]
                for name in pkl_names[:4]:
                    with zf.open(name, "r") as entry:
                        collected.update(_extract_strings(entry.read(max_raw_bytes)))
                    if len(collected) >= max_strings:
                        break
            return frozenset(collected)

        with path.open("rb") as fh:
            prefix = fh.read(max_raw_bytes)
        return frozenset(_extract_strings(prefix))
    except OSError:
        return frozenset()


def is_cutie_checkpoint_file(path: Path) -> bool:
    """Return True when ``path`` is a compact or dense Cutie VOS ``.pth``/``.pt`` checkpoint."""
    if not path.is_file() or path.suffix.lower() not in {".pth", ".pt"}:
        return False
    lowered = path.name.lower()
    if "cutie" in lowered and "yolo" not in lowered and "kpseg" not in lowered:
        return True
    keys = inspect_pytorch_checkpoint_keys(path)
    if not keys:
        return False
    if "__annolid_cutie_format__" in keys:
        return True
    has_pix_enc = any(
        k.startswith("pixel_encoder.") or ".pixel_encoder." in k for k in keys
    )
    has_mask_or_obj = any(
        k.startswith(("mask_decoder.", "object_transformer."))
        or ".mask_decoder." in k
        or ".object_transformer." in k
        for k in keys
    )
    return has_pix_enc and has_mask_or_obj


def describe_cutie_checkpoint_status_fast(
    weights_spec: Optional[str] = None,
    *,
    weights_dir: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Inspect Cutie checkpoint availability using pure pathlib (no torch import)."""
    raw = str(weights_spec or "").strip()
    pkg_weights_dir = (
        Path(weights_dir).expanduser()
        if weights_dir is not None
        else Path(__file__).resolve().parents[1]
        / "segmentation"
        / "cutie_vos"
        / "weights"
    )
    dl_dir = model_downloads_dir()

    def _find_managed(fname: str) -> Optional[Path]:
        for cand in (pkg_weights_dir / fname, dl_dir / fname):
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
        return None

    if (
        not raw
        or raw.lower() == "cutie.pt"
        or raw in ("cutie-base-mega.pth", "cutie-base-mega.orig.pth")
    ):
        preferred = (
            "cutie-base-mega.orig.pth"
            if raw == "cutie-base-mega.orig.pth"
            else "cutie-base-mega.pth"
        )
        fallback = (
            "cutie-base-mega.pth"
            if preferred == "cutie-base-mega.orig.pth"
            else "cutie-base-mega.orig.pth"
        )
        found = _find_managed(preferred) or _find_managed(fallback)
        if found is not None:
            size_mb = found.stat().st_size / (1024.0 * 1024.0)
            return (
                True,
                f"Ready locally ({size_mb:.1f} MB — Original Upstream Base Mega, 35.0M params)",
            )
        return (
            True,
            "Auto-downloads on first run (~133.9 MB — Original Upstream Base Mega)",
        )

    if raw == "cutie-sam3-bodyparts.pth":
        found = _find_managed("cutie-sam3-bodyparts.pth")
        if found is not None:
            size_mb = found.stat().st_size / (1024.0 * 1024.0)
            if size_mb < 60.0:
                return (
                    True,
                    f"Ready locally ({size_mb:.1f} MB compact — SAM3 + DINOv3, 15.8M params)",
                )
            return (
                True,
                f"Ready locally ({size_mb:.1f} MB — auto-compresses to 30.3 MB on first load)",
            )
        return (
            True,
            "Auto-downloads on first run (~30.3 MB — Improved Compact SAM3 + DINOv3)",
        )

    cand = Path(raw).expanduser()
    if cand.is_file():
        size_mb = cand.stat().st_size / (1024.0 * 1024.0)
        return (True, f"Ready locally ({size_mb:.1f} MB — Custom: {cand.name})")
    if not cand.is_absolute():
        in_pkg = pkg_weights_dir / cand.name
        if in_pkg.is_file():
            size_mb = in_pkg.stat().st_size / (1024.0 * 1024.0)
            return (True, f"Ready locally ({size_mb:.1f} MB — Custom: {in_pkg.name})")
    resolved = resolve_existing_model_path(raw)
    if resolved is not None and resolved.is_file():
        size_mb = resolved.stat().st_size / (1024.0 * 1024.0)
        return (True, f"Ready locally ({size_mb:.1f} MB — Custom: {resolved.name})")
    return (False, f"Custom checkpoint not found: {raw}")


def get_model_description(model: ModelConfig) -> str:
    """Return a rich user-facing tooltip/description for ``model``."""
    identifier = str(model.identifier or "").strip()
    desc = str(getattr(model, "description", "") or "").strip()
    status = ""
    provider = getattr(model, "status_provider", None)
    if callable(provider):
        try:
            status = str(provider(model) or "").strip()
        except Exception:
            status = ""
    if desc:
        return f"{desc}\nStatus: {status}" if status else desc
    base_desc = CUTIE_MODEL_DESCRIPTIONS.get(identifier, "")
    if base_desc:
        _ok, cutie_status = describe_cutie_checkpoint_status_fast(model.weight_file)
        return f"{base_desc}\nStatus: {cutie_status}"
    if identifier.lower().startswith("cutie_custom:") or (
        "cutie" in identifier.lower() and "kpseg" not in identifier.lower()
    ):
        _ok, cutie_status = describe_cutie_checkpoint_status_fast(model.weight_file)
        return f"Custom Cutie VOS checkpoint ({model.weight_file}).\nStatus: {cutie_status}"
    if status:
        return f"Status: {status}"
    return ""
