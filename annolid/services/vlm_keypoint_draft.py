"""Zero-shot VLM keypoint drafting, confidence-guided review, and consensus service.

Implements the workflow and statistical methods of Kawakita (2026),
"Vision-language models as zero-shot annotators for animal pose estimation"
(arXiv:2612.13460v1) and its Keypoint Draft workflow inside Annolid's
framework-agnostic service layer.

This module intentionally avoids Qt and eager ML/SDK imports so annolid[gui]
and frozen desktop bundles stay lean.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from annolid.annotation.keypoint_visibility import (
    KeypointVisibility,
    normalize_visibility,
    set_visibility_flags,
    visibility_from_labelme_shape,
)
from annolid.annotation.pose_schema import (
    PoseSchema,
    get_pose_schema_preset,
)
from annolid.annotation.shape_identity import resolve_point_shape_identity
from annolid.services.vlm_keypoint_draft_eval import (
    apply_multi_model_consensus,
    build_review_queue,
    calibrate_disagreement_cutoff,
    compute_composite_uncertainty_scores,
    evaluate_vlm_draft_against_reference,
    export_keypoint_draft_dataset,
    mark_session_keypoint_verified,
    sync_session_with_labelme_dir,
)
from annolid.services.vlm_keypoint_draft_providers import (
    MODEL_PRICING_PER_1M_TOKENS,
    VLMCallable,
    call_vlm_for_keypoint_draft,
    estimate_request_cost_usd,
    load_user_pricing_overrides,
    lookup_model_pricing,
    lookup_model_pricing_with_source,
    summarize_draft_costs,
)
from annolid.services.vlm_keypoint_draft_types import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_CROP_PADDING_RATIO,
    DEFAULT_DISAGREEMENT_CUTOFF,
    DEFAULT_VLM_TIMEOUT_SECONDS,
    DisagreementCalibrationResult,
    DraftCostSummary,
    FrameKeypointDraft,
    InstanceKeypointDraft,
    KeypointDefinition,
    KeypointDraftConfig,
    KeypointDraftSession,
    ReviewQueueItem,
    SESSION_FILENAME,
    SUPPORTED_CONSENSUS_MODES,
    SUPPORTED_COORD_SCALES,
    SUPPORTED_IMAGE_SUFFIXES,
    SUPPORTED_OCCLUSION_POLICIES,
    SUPPORTED_VIDEO_SUFFIXES,
    TargetAnimalSpec,
    VLMCallUsage,
    VLMKeypointDraftCancelledError,
    VLMKeypointPrediction,
    VLMModelSpec,
    _NORM_1000_MODEL_HINTS,
    _check_cancelled,
    _utc_now_iso,
)
from annolid.utils.annotation_store import AnnotationStore, load_labelme_json
from annolid.utils.atomic_io import atomic_write_json
from annolid.utils.zone_shapes import is_zone_shape_payload
from annolid.version import __version__ as LABELME_VERSION

logger = logging.getLogger(__name__)


def read_image_dimensions(image_path: str | Path) -> Tuple[int, int]:
    """Return ``(width, height)`` for an image file without eager ML imports."""
    p = Path(image_path)
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found: {p}")

    # Fast pure-Python header parsers for PNG / BMP / GIF / JPEG.
    with p.open("rb") as fh:
        head = fh.read(32)
        if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24:
            w, h = struct.unpack(">II", head[16:24])
            if w > 0 and h > 0:
                return int(w), int(h)
        if head.startswith(b"BM") and len(head) >= 26:
            w, h = struct.unpack("<ii", head[18:26])
            if w > 0 and abs(h) > 0:
                return int(w), abs(int(h))
        if head.startswith((b"GIF87a", b"GIF89a")) and len(head) >= 10:
            w, h = struct.unpack("<HH", head[6:10])
            if w > 0 and h > 0:
                return int(w), int(h)
        if head.startswith(b"\xff\xd8"):
            fh.seek(2)
            while True:
                marker_prefix = fh.read(1)
                if not marker_prefix:
                    break
                if marker_prefix != b"\xff":
                    continue
                marker = fh.read(1)
                while marker == b"\xff":
                    marker = fh.read(1)
                if not marker:
                    break
                code = marker[0]
                if code in (0xD8, 0xD9, 0x01) or (0xD0 <= code <= 0xD7):
                    continue
                seg_len_raw = fh.read(2)
                if len(seg_len_raw) < 2:
                    break
                seg_len = struct.unpack(">H", seg_len_raw)[0]
                if seg_len < 2:
                    break
                if code in (
                    0xC0,
                    0xC1,
                    0xC2,
                    0xC3,
                    0xC5,
                    0xC6,
                    0xC7,
                    0xC9,
                    0xCA,
                    0xCB,
                    0xCD,
                    0xCE,
                    0xCF,
                ):
                    sof = fh.read(5)
                    if len(sof) == 5:
                        h, w = struct.unpack(">HH", sof[1:5])
                        if w > 0 and h > 0:
                            return int(w), int(h)
                    break
                fh.seek(seg_len - 2, os.SEEK_CUR)

    # Fallback to Pillow or OpenCV lazily.
    try:
        from PIL import Image  # type: ignore

        with Image.open(p) as img:
            return int(img.width), int(img.height)
    except (ImportError, OSError, ValueError) as exc:
        logger.debug("PIL image dimension fallback failed for %s: %s", p, exc)
    try:
        import cv2  # type: ignore

        arr = cv2.imread(str(p))
        if arr is not None and arr.ndim >= 2:
            return int(arr.shape[1]), int(arr.shape[0])
    except (ImportError, OSError, ValueError) as exc:
        logger.debug("OpenCV image dimension fallback failed for %s: %s", p, exc)
    raise ValueError(f"Unable to determine dimensions of image: {p}")


def crop_image_for_bbox(
    image_path: str | Path,
    bbox: Tuple[float, float, float, float],
    out_path: str | Path,
    *,
    padding_ratio: float = DEFAULT_CROP_PADDING_RATIO,
    upscale_factor: int = 1,
    enhance_clahe: bool = False,
    return_saved_size: bool = False,
) -> (
    Tuple[Path, Tuple[int, int, int, int]]
    | Tuple[Path, Tuple[int, int, int, int], Tuple[int, int]]
):
    """Crop ``image_path`` to padded full-bleed ``bbox`` and return ``(crop_path, (x0, y0, x1, y1))``.

    When ``return_saved_size=True``, returns ``(crop_path, (x0, y0, x1, y1), (saved_w, saved_h))``
    with the actual pixel dimensions of the written crop image (accounting for ``upscale_factor``).
    Keeps the crop strictly full-bleed (zero exterior pixel margins) so native 0-1000
    VLM grounding aligns 1:1 with the cropped image bounds. Optional ``upscale_factor``
    (e.g. ``2``) and ``enhance_clahe=True`` improve fine anatomical contrast on small
    or low-contrast subjects (e.g. albino mice on pale bedding).
    """
    img_w, img_h = read_image_dimensions(image_path)
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad = max(0.0, float(padding_ratio))
    px = bw * pad
    py = bh * pad
    cx0 = max(0, int(math.floor(x1 - px)))
    cy0 = max(0, int(math.floor(y1 - py)))
    cx1 = min(img_w, int(math.ceil(x2 + px)))
    cy1 = min(img_h, int(math.ceil(y2 + py)))
    if cx1 <= cx0:
        cx1 = min(img_w, cx0 + 1)
    if cy1 <= cy0:
        cy1 = min(img_h, cy0 + 1)

    scale = max(1, int(upscale_factor))
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _result(saved_w: int, saved_h: int):
        if return_saved_size:
            return (
                dst,
                (cx0, cy0, cx1, cy1),
                (max(1, int(saved_w)), max(1, int(saved_h))),
            )
        return dst, (cx0, cy0, cx1, cy1)

    # When CLAHE enhancement is requested, prefer OpenCV LAB luminance blending.
    if enhance_clahe:
        try:
            import cv2  # type: ignore

            arr = cv2.imread(str(image_path))
            if arr is not None:
                cropped_arr = arr[cy0:cy1, cx0:cx1]
                if scale > 1:
                    ch, cw = cropped_arr.shape[:2]
                    cropped_arr = cv2.resize(
                        cropped_arr,
                        (cw * scale, ch * scale),
                        interpolation=cv2.INTER_CUBIC,
                    )
                if cropped_arr.ndim == 3 and cropped_arr.shape[2] >= 3:
                    lab = cv2.cvtColor(cropped_arr[:, :, :3], cv2.COLOR_BGR2LAB)
                    l_ch, a_ch, b_ch = cv2.split(lab)
                    l_eq = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(
                        l_ch
                    )
                    eq_bgr = cv2.cvtColor(
                        cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR
                    )
                    cropped_arr = cv2.addWeighted(
                        eq_bgr, 0.55, cropped_arr[:, :, :3], 0.45, 0
                    )
                if cv2.imwrite(str(dst), cropped_arr):
                    saved_h, saved_w = cropped_arr.shape[:2]
                    return _result(saved_w, saved_h)
        except (ImportError, OSError, ValueError) as exc:
            logger.debug(
                "OpenCV CLAHE crop path unavailable for %s: %s", image_path, exc
            )

    try:
        from PIL import Image  # type: ignore

        with Image.open(image_path) as img:
            cropped = img.crop((cx0, cy0, cx1, cy1))
            if scale > 1:
                resample = getattr(
                    getattr(Image, "Resampling", Image), "BICUBIC", Image.BICUBIC
                )
                cropped = cropped.resize(
                    (cropped.width * scale, cropped.height * scale),
                    resample=resample,
                )
            saved_w, saved_h = cropped.width, cropped.height
            cropped.save(dst)
            return _result(saved_w, saved_h)
    except ImportError:
        pass

    try:
        import cv2  # type: ignore

        arr = cv2.imread(str(image_path))
        if arr is None:
            raise ValueError(f"Failed reading image via cv2: {image_path}")
        cropped_arr = arr[cy0:cy1, cx0:cx1]
        if scale > 1:
            ch, cw = cropped_arr.shape[:2]
            cropped_arr = cv2.resize(
                cropped_arr,
                (cw * scale, ch * scale),
                interpolation=cv2.INTER_CUBIC,
            )
        if not cv2.imwrite(str(dst), cropped_arr):
            raise RuntimeError(f"Failed writing cropped image: {dst}")
        saved_h, saved_w = cropped_arr.shape[:2]
        return _result(saved_w, saved_h)
    except ImportError as exc:
        raise RuntimeError(
            "Pillow or OpenCV is required for bounding-box cropping mode."
        ) from exc


def check_dorsal_chirality(
    predictions: Mapping[str, VLMKeypointPrediction],
) -> Tuple[Optional[bool], Optional[bool]]:
    """Audit anatomical left/right ear and hip chirality in a dorsal top-down view.

    Uses the ``tail_base -> nose`` heading vector ``f = (fx, fy)`` in standard image
    coordinates (x right, y down), where anatomical LEFT lies along ``(fy, -fx)``.
    Returns ``(ear_ok, hip_ok)`` where ``None`` indicates insufficient keypoints.
    """
    nose = predictions.get("nose")
    tail = predictions.get("tail_base")
    if (
        nose is None
        or tail is None
        or not nose.has_coords
        or not tail.has_coords
        or nose.x is None
        or nose.y is None
        or tail.x is None
        or tail.y is None
    ):
        return None, None
    fx = float(nose.x) - float(tail.x)
    fy = float(nose.y) - float(tail.y)
    if math.hypot(fx, fy) < 5.0:
        return None, None
    lx, ly = fy, -fx

    def _pair_ok(left_name: str, right_name: str) -> Optional[bool]:
        lp = predictions.get(left_name)
        rp = predictions.get(right_name)
        if (
            lp is None
            or rp is None
            or not lp.has_coords
            or not rp.has_coords
            or lp.x is None
            or lp.y is None
            or rp.x is None
            or rp.y is None
        ):
            return None
        return (
            (float(lp.x) - float(rp.x)) * lx + (float(lp.y) - float(rp.y)) * ly
        ) > 0.0

    return _pair_ok("left_ear", "right_ear"), _pair_ok("left_hip", "right_hip")


def fuse_multiscale_instance_drafts(
    global_preds: Mapping[str, VLMKeypointPrediction],
    local_preds: Mapping[str, VLMKeypointPrediction],
    *,
    crop_diagonal: float,
    global_weight: float = 0.45,
    local_weight: float = 0.55,
    disagreement_cutoff: float = DEFAULT_DISAGREEMENT_CUTOFF,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> Dict[str, VLMKeypointPrediction]:
    """Polarity-guarded, chirality-audited fusion of global full-frame + local zoomed predictions.

    When global and local views disagree in heading polarity (dot product < -0.3),
    retains the global orientation (preventing cropped tail-loss polarity flips) while
    lowering confidence and recording ``multiscale_disagreement`` for selective review.
    """
    diag = max(1.0, float(crop_diagonal))
    pol_flip = False
    g_nose, g_tail = global_preds.get("nose"), global_preds.get("tail_base")
    l_nose, l_tail = local_preds.get("nose"), local_preds.get("tail_base")
    if (
        g_nose is not None
        and g_tail is not None
        and l_nose is not None
        and l_tail is not None
        and g_nose.has_coords
        and g_tail.has_coords
        and l_nose.has_coords
        and l_tail.has_coords
    ):
        gvx = float(g_nose.x) - float(g_tail.x)  # type: ignore[arg-type]
        gvy = float(g_nose.y) - float(g_tail.y)  # type: ignore[arg-type]
        lvx = float(l_nose.x) - float(l_tail.x)  # type: ignore[arg-type]
        lvy = float(l_nose.y) - float(l_tail.y)  # type: ignore[arg-type]
        gn = math.hypot(gvx, gvy)
        ln = math.hypot(lvx, lvy)
        if gn >= 5.0 and ln >= 5.0:
            cos_sim = (gvx * lvx + gvy * lvy) / (gn * ln)
            pol_flip = cos_sim < -0.3

    ear_g, hip_g = check_dorsal_chirality(global_preds)
    ear_l, hip_l = check_dorsal_chirality(local_preds)

    fused: Dict[str, VLMKeypointPrediction] = {}
    all_names = list(dict.fromkeys([*global_preds.keys(), *local_preds.keys()]))
    for kp_name in all_names:
        gp = global_preds.get(kp_name)
        lp = local_preds.get(kp_name)
        use_g = gp is not None and gp.has_coords
        use_l = lp is not None and lp.has_coords

        ms_dis: Optional[float] = None
        if (
            use_g
            and use_l
            and gp is not None
            and lp is not None
            and gp.x is not None
            and gp.y is not None
            and lp.x is not None
            and lp.y is not None
        ):
            ms_dis = (
                math.hypot(float(gp.x) - float(lp.x), float(gp.y) - float(lp.y)) / diag
            )

        if pol_flip and use_g:
            use_l = False
        if (
            kp_name in {"left_ear", "right_ear"}
            and ear_g is not None
            and ear_l is not None
        ):
            if ear_g and not ear_l:
                use_l = False
            elif ear_l and not ear_g:
                use_g = False
        if (
            kp_name in {"left_hip", "right_hip"}
            and hip_g is not None
            and hip_l is not None
        ):
            if hip_g and not hip_l:
                use_l = False
            elif hip_l and not hip_g:
                use_g = False

        base_src = lp if (use_l and lp is not None) else gp
        if base_src is None:
            continue
        reasons = list(base_src.review_reasons)
        if use_g and use_l and gp is not None and lp is not None:
            wg = max(0.05, float(global_weight)) * max(
                0.15, float(gp.confidence if gp.confidence is not None else 0.5)
            )
            wl = max(0.05, float(local_weight)) * max(
                0.15, float(lp.confidence if lp.confidence is not None else 0.5)
            )
            fx = (wg * float(gp.x) + wl * float(lp.x)) / (wg + wl)  # type: ignore[arg-type]
            fy = (wg * float(gp.y) + wl * float(lp.y)) / (wg + wl)  # type: ignore[arg-type]
            confs = [c for c in (gp.confidence, lp.confidence) if c is not None]
            fconf = sum(confs) / float(len(confs)) if confs else None
        else:
            fx = base_src.x
            fy = base_src.y
            fconf = base_src.confidence
            if pol_flip and fconf is not None:
                fconf = min(float(fconf), 0.45)

        if pol_flip and "multiscale_polarity_flip" not in reasons:
            reasons.append("multiscale_polarity_flip")
        if (
            ms_dis is not None
            and disagreement_cutoff > 0.0
            and ms_dis > float(disagreement_cutoff)
            and "multiscale_disagreement" not in reasons
        ):
            reasons.append("multiscale_disagreement")
        if (
            fconf is not None
            and fconf < float(confidence_threshold)
            and "low_confidence" not in reasons
        ):
            reasons.append("low_confidence")

        fused[kp_name] = VLMKeypointPrediction(
            name=kp_name,
            x=fx,
            y=fy,
            confidence=fconf,
            visibility=base_src.visibility,
            status=base_src.status,
            notes=base_src.notes,
            needs_review=bool(reasons) and not base_src.manual_verified,
            review_reasons=reasons,
            manual_verified=base_src.manual_verified,
            disagreement_norm=base_src.disagreement_norm,
            multiscale_disagreement=ms_dis,
            verifier_distances_norm=dict(base_src.verifier_distances_norm),
            raw_x=base_src.raw_x,
            raw_y=base_src.raw_y,
        )
    return fused


def extract_target_bboxes_from_labelme_payload(
    payload: Mapping[str, Any],
    *,
    requested_instances: Optional[Sequence[str]] = None,
) -> List[TargetAnimalSpec]:
    """Extract target animal bounding boxes from existing non-point LabelMe shapes."""
    shapes = payload.get("shapes")
    if not isinstance(shapes, list):
        return []
    wanted = {
        str(name).strip().lower()
        for name in (requested_instances or ())
        if str(name).strip()
    }
    specs: List[TargetAnimalSpec] = []
    seen_keys: set[Tuple[str, Optional[int]]] = set()
    for shape in shapes:
        if not isinstance(shape, Mapping):
            continue
        if is_zone_shape_payload(shape):
            continue
        stype = str(shape.get("shape_type") or "").strip().lower()
        if stype not in {
            "polygon",
            "rectangle",
            "oriented_rectangle",
            "circle",
            "mask",
        }:
            continue
        label = str(shape.get("label") or "").strip()
        if not label:
            continue
        if wanted and label.lower() not in wanted:
            continue
        pts = shape.get("points")
        if not isinstance(pts, list) or not pts:
            continue
        xs: List[float] = []
        ys: List[float] = []
        for pt in pts:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                try:
                    fx, fy = float(pt[0]), float(pt[1])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fx) and math.isfinite(fy):
                    xs.append(fx)
                    ys.append(fy)
        if not xs or not ys:
            continue
        if stype == "circle" and len(xs) >= 2:
            r = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
            bbox = (xs[0] - r, ys[0] - r, xs[0] + r, ys[0] + r)
        else:
            bbox = (min(xs), min(ys), max(xs), max(ys))
        if bbox[2] - bbox[0] < 2.0 or bbox[3] - bbox[1] < 2.0:
            continue
        raw_gid = shape.get("group_id")
        gid = (
            int(raw_gid)
            if isinstance(raw_gid, int) and not isinstance(raw_gid, bool)
            else None
        )
        key = (label, gid)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        desc = str(shape.get("description") or "").strip()
        specs.append(
            TargetAnimalSpec(
                instance_label=label,
                description=desc
                or f"the animal labeled '{label}' inside this cropped region",
                group_id=gid,
                bbox=bbox,
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Coordinate scale resolution & prompt builder (Kawakita 2026)
# ---------------------------------------------------------------------------


def resolve_coord_scale(
    spec: VLMModelSpec,
    *,
    requested_scale: str = "auto",
    request_confidence: bool = True,
) -> str:
    """Resolve effective coordinate scale (``norm_1000`` or ``pixels``) for a model.

    Follows arXiv:2612.13460v1 Methods:
    - Explicit ``norm_1000`` or ``pixels`` is always honored.
    - Under ``auto``:
      * When calibrated confidence is requested, use ``norm_1000`` across all
        models (paper confidence study protocol).
      * Otherwise, use ``norm_1000`` for Gemini, Gemma, Qwen, and Antigravity
        CLI models, and ``pixels`` for OpenAI/Anthropic families.
    """
    choice = str(requested_scale or spec.coord_scale or "auto").strip().lower()
    if choice in {"norm_1000", "pixels"}:
        return choice
    if request_confidence:
        return "norm_1000"
    prov = str(spec.provider or "").strip().lower()
    mod = str(spec.model or "").strip().lower()
    if prov in {"gemini", "antigravity_cli"} or any(
        hint in mod for hint in _NORM_1000_MODEL_HINTS
    ):
        return "norm_1000"
    if prov in {"openai", "anthropic", "openai_codex", "codex_cli"}:
        return "pixels"
    return "norm_1000"


def build_keypoint_draft_prompt(
    *,
    keypoints: Sequence[KeypointDefinition],
    image_width: int,
    image_height: int,
    coord_scale: str = "norm_1000",
    occlusion_policy: str = "estimate_occluded",
    request_confidence: bool = True,
    target_animal: Optional[TargetAnimalSpec] = None,
    view_context: str = "",
    extra_instructions: str = "",
    is_cropped: bool = False,
) -> str:
    """Build a structured zero-shot keypoint annotation prompt (Kawakita 2026)."""
    if not keypoints:
        raise ValueError("At least one keypoint definition is required.")

    scale = str(coord_scale or "norm_1000").strip().lower()
    if scale not in {"norm_1000", "pixels"}:
        scale = "norm_1000"
    policy = str(occlusion_policy or "estimate_occluded").strip().lower()
    if policy not in SUPPORTED_OCCLUSION_POLICIES:
        policy = "estimate_occluded"

    lines: List[str] = [
        "You are an expert animal pose annotator. Locate each requested anatomical keypoint on the provided image.",
        "",
        f"Image dimensions: width={int(image_width)} px, height={int(image_height)} px.",
    ]

    if target_animal is not None:
        inst = str(target_animal.instance_label or "").strip()
        desc = str(target_animal.description or "").strip()
        if desc:
            lines.append(f"Target animal ({inst or 'subject'}): {desc}")
        elif inst and inst.lower() not in {"animal", "subject"}:
            lines.append(f"Target animal: {inst}")
    if is_cropped:
        lines.append(
            "Note: This image has been cropped around the target animal. Ignore any partial neighbouring animals near the borders."
        )
    if str(view_context or "").strip():
        lines.append(f"Camera / scene context: {str(view_context).strip()}")

    lines.append("")
    if scale == "norm_1000":
        lines.extend(
            [
                "Coordinate system (0-1000 normalized):",
                "- Report horizontal coordinate `x` in [0, 1000] (0 = left edge, 1000 = right edge).",
                "- Report vertical coordinate `y` in [0, 1000] (0 = top edge, 1000 = bottom edge).",
                '- Always use explicit keys `"x"` and `"y"` (do NOT swap x and y).',
            ]
        )
    else:
        lines.extend(
            [
                "Coordinate system (image pixels):",
                f"- Report horizontal pixel coordinate `x` in [0, {max(0, int(image_width) - 1)}] (0 = left edge).",
                f"- Report vertical pixel coordinate `y` in [0, {max(0, int(image_height) - 1)}] (0 = top edge).",
                '- Always use explicit keys `"x"` and `"y"` (do NOT swap x and y).',
            ]
        )

    lines.append("")
    lines.append("Occlusion & missing-landmark rules:")
    if policy == "estimate_occluded":
        lines.extend(
            [
                '- If a landmark is clearly visible, set `"status": "visible"` and provide `x`, `y`.',
                '- If a landmark is occluded by fur, body posture, or another animal, still give your best anatomical estimate for `x`, `y` and set `"status": "occluded"`.',
                '- Only set `x: null, y: null` with `"status": "out_of_frame"` if the landmark lies outside the image frame or the animal is absent.',
            ]
        )
    elif policy == "visible_or_out_of_frame":
        lines.extend(
            [
                '- If a landmark is visible, set `"status": "visible"` and provide `x`, `y`.',
                '- If a landmark is partly hidden within the frame, provide your best estimate and set `"status": "occluded"`.',
                '- If a landmark is outside the camera frame or mirror view, set `x: null, y: null` and `"status": "out_of_frame"`.',
            ]
        )
    else:  # visible_occluded_unknown (AP-10K style)
        lines.extend(
            [
                '- If a landmark is visible, set `"status": "visible"` and provide `x`, `y`.',
                '- If a joint is hidden but its location can be reliably inferred from the visible limb/anatomy, provide `x`, `y` and set `"status": "occluded"`.',
                '- If the visible anatomy does not support a reliable estimate (or the part is out of frame), set `x: null, y: null` and `"status": "unknown"`.',
            ]
        )

    if request_confidence:
        lines.extend(
            [
                "",
                "Confidence calibration:",
                '- For every predicted keypoint with coordinates, include `"confidence"` as a number from 0.0 to 1.0 estimating the probability that your placement falls within 10% of the animal\'s reference body length (PCK@10%) of an expert human annotation.',
                "- Assign lower confidence (e.g. < 0.70) when a landmark is occluded, blurred, lacks a sharp visual boundary (such as along the tail), or could be confused with a neighbouring animal.",
                '- For null/absent keypoints, set `"confidence": 0.0`.',
            ]
        )

    if str(extra_instructions or "").strip():
        lines.extend(
            ["", f"Additional instructions: {str(extra_instructions).strip()}"]
        )

    lines.extend(["", "Anatomical keypoints to locate:"])
    for idx, kp in enumerate(keypoints, start=1):
        lines.append(f"{idx}. `{kp.name}`: {kp.resolved_description()}")

    example_kp = keypoints[0].name
    if request_confidence:
        schema_example = (
            "{\n"
            '  "keypoints": {\n'
            f'    "{example_kp}": {{"x": 512.0, "y": 384.0, "status": "visible", "confidence": 0.92}}\n'
            "  }\n"
            "}"
        )
    else:
        schema_example = (
            "{\n"
            '  "keypoints": {\n'
            f'    "{example_kp}": {{"x": 512.0, "y": 384.0, "status": "visible"}}\n'
            "  }\n"
            "}"
        )

    lines.extend(
        [
            "",
            "Return ONLY a valid JSON object matching this exact structure (no markdown commentary outside the JSON):",
            schema_example,
        ]
    )
    return "\n".join(lines)


def compute_prompt_hash(prompt_text: str) -> str:
    return hashlib.sha256(str(prompt_text or "").encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Response parsing & coordinate conversion
# ---------------------------------------------------------------------------


def _normalize_key_lookup(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())


def _extract_json_object(
    raw_text: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    text = str(raw_text or "").strip()
    if not text:
        return None, "Empty model response."

    candidates: List[str] = [text]
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates.extend(c.strip() for c in fenced if c.strip())

    # Balanced outermost brace scan as fallback for prose-wrapped JSON.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed, None
        if isinstance(parsed, list):
            return {"keypoints": parsed}, None

    return None, "Could not parse a valid JSON object from VLM response."


def _parse_status_and_visibility(raw_status: Any, raw_vis: Any) -> Tuple[str, int]:
    status_str = (
        str(raw_status or "").strip().lower().replace("-", "_").replace(" ", "_")
    )
    if status_str in {"visible", "clear", "present", "ok", "2"}:
        return "visible", int(KeypointVisibility.VISIBLE)
    if status_str in {"occluded", "hidden", "inferred", "estimated", "partial", "1"}:
        return "occluded", int(KeypointVisibility.OCCLUDED)
    if status_str in {
        "out_of_frame",
        "outside_frame",
        "outside",
        "offscreen",
        "absent",
        "not_present",
    }:
        return "out_of_frame", int(KeypointVisibility.MISSING)
    if status_str in {"unknown", "missing", "none", "null", "unlabeled", "0"}:
        return "unknown", int(KeypointVisibility.MISSING)

    vis = normalize_visibility(raw_vis)
    if vis == int(KeypointVisibility.MISSING):
        return "unknown", int(KeypointVisibility.MISSING)
    if vis == int(KeypointVisibility.OCCLUDED):
        return "occluded", int(KeypointVisibility.OCCLUDED)
    return "visible", int(KeypointVisibility.VISIBLE)


def _parse_confidence_value(raw_val: Any) -> Optional[float]:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, str):
        cleaned = raw_val.strip().rstrip("%").strip()
        if not cleaned:
            return None
        try:
            val = float(cleaned)
        except ValueError:
            return None
        if raw_val.strip().endswith("%"):
            val /= 100.0
    else:
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            return None
    if not math.isfinite(val):
        return None
    if 1.0 < val <= 100.0:
        val /= 100.0
    if val < 0.0 or val > 1.0:
        return None
    return max(0.0, min(1.0, val))


def _convert_coord_to_pixels(
    raw_x: float,
    raw_y: float,
    *,
    image_width: int,
    image_height: int,
    coord_scale: str,
) -> Optional[Tuple[float, float]]:
    if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
        return None
    w = max(1, int(image_width))
    h = max(1, int(image_height))
    scale = str(coord_scale or "norm_1000").strip().lower()
    if scale == "norm_1000":
        # Reject clearly invalid coordinates outside a small boundary margin.
        if raw_x < -50.0 or raw_x > 1050.0 or raw_y < -50.0 or raw_y > 1050.0:
            return None
        px = (raw_x / 1000.0) * float(w)
        py = (raw_y / 1000.0) * float(h)
    else:
        margin_x = max(10.0, 0.1 * float(w))
        margin_y = max(10.0, 0.1 * float(h))
        if (
            raw_x < -margin_x
            or raw_x > float(w) + margin_x
            or raw_y < -margin_y
            or raw_y > float(h) + margin_y
        ):
            return None
        px = raw_x
        py = raw_y
    px = max(0.0, min(float(w - 1), px))
    py = max(0.0, min(float(h - 1), py))
    return px, py


def parse_vlm_keypoint_response(
    raw_text: str,
    *,
    keypoints: Sequence[KeypointDefinition],
    image_width: int,
    image_height: int,
    coord_scale: str = "norm_1000",
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    flag_occluded: bool = False,
) -> Tuple[Dict[str, VLMKeypointPrediction], List[str]]:
    """Parse structured JSON keypoint response and convert coordinates to pixels."""
    warnings: List[str] = []
    parsed, err = _extract_json_object(raw_text)
    if parsed is None:
        warnings.append(err or "Failed parsing JSON response.")
        missing = {
            kp.name: VLMKeypointPrediction(
                name=kp.name,
                x=None,
                y=None,
                confidence=0.0,
                visibility=int(KeypointVisibility.MISSING),
                status="missing",
                needs_review=True,
                review_reasons=["parse_error"],
            )
            for kp in keypoints
        }
        return missing, warnings

    # Unwrap common container keys: {"keypoints": {...}}, {"points": [...]}, or flat dict.
    kp_container: Any = parsed.get("keypoints")
    if kp_container is None:
        kp_container = parsed.get("landmarks") or parsed.get("points") or parsed

    entries_by_exact: Dict[str, Any] = {}
    entries_by_norm: Dict[str, Any] = {}
    if isinstance(kp_container, Mapping):
        for k, v in kp_container.items():
            ks = str(k).strip()
            entries_by_exact[ks] = v
            entries_by_norm[_normalize_key_lookup(ks)] = v
    elif isinstance(kp_container, list):
        for item in kp_container:
            if not isinstance(item, Mapping):
                continue
            ks = str(
                item.get("name") or item.get("label") or item.get("keypoint") or ""
            ).strip()
            if ks:
                entries_by_exact[ks] = item
                entries_by_norm[_normalize_key_lookup(ks)] = item

    predictions: Dict[str, VLMKeypointPrediction] = {}
    thr = max(0.0, min(1.0, float(confidence_threshold)))

    for kp in keypoints:
        entry = entries_by_exact.get(kp.name)
        if entry is None:
            entry = entries_by_norm.get(_normalize_key_lookup(kp.name))

        if entry is None:
            predictions[kp.name] = VLMKeypointPrediction(
                name=kp.name,
                x=None,
                y=None,
                confidence=0.0,
                visibility=int(KeypointVisibility.MISSING),
                status="missing",
                needs_review=True,
                review_reasons=["missing_prediction"],
            )
            continue

        raw_x: Optional[float] = None
        raw_y: Optional[float] = None
        conf: Optional[float] = None
        status = "visible"
        vis = int(KeypointVisibility.VISIBLE)
        notes = ""

        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            try:
                raw_x = float(entry[0]) if entry[0] is not None else None
                raw_y = float(entry[1]) if entry[1] is not None else None
            except (TypeError, ValueError):
                raw_x, raw_y = None, None
        elif isinstance(entry, Mapping):
            status, vis = _parse_status_and_visibility(
                entry.get("status") or entry.get("state"),
                entry.get("visibility"),
            )
            if entry.get("visible") is False and vis == int(KeypointVisibility.VISIBLE):
                status, vis = "occluded", int(KeypointVisibility.OCCLUDED)
            conf = _parse_confidence_value(
                entry.get("confidence")
                if entry.get("confidence") is not None
                else entry.get("score")
            )
            notes = str(entry.get("notes") or entry.get("reason") or "").strip()

            rx = entry.get("x")
            ry = entry.get("y")
            if rx is None and ry is None:
                pt = entry.get("point") or entry.get("coords") or entry.get("xy")
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    rx, ry = pt[0], pt[1]
            if rx is not None and ry is not None:
                try:
                    raw_x = float(rx)
                    raw_y = float(ry)
                except (TypeError, ValueError):
                    raw_x, raw_y = None, None

        reasons: List[str] = []
        px: Optional[float] = None
        py: Optional[float] = None

        if vis == int(KeypointVisibility.MISSING) or raw_x is None or raw_y is None:
            vis = int(KeypointVisibility.MISSING)
            if status not in {"unknown", "out_of_frame"}:
                status = "missing"
            if status == "missing":
                reasons.append("missing_prediction")
            elif status == "unknown":
                reasons.append("unknown_landmark")
        else:
            converted = _convert_coord_to_pixels(
                raw_x,
                raw_y,
                image_width=image_width,
                image_height=image_height,
                coord_scale=coord_scale,
            )
            if converted is None:
                warnings.append(
                    f"Out-of-range coordinates for {kp.name!r}: ({raw_x}, {raw_y}) under {coord_scale}."
                )
                vis = int(KeypointVisibility.MISSING)
                status = "missing"
                reasons.append("invalid_coordinates")
            else:
                px, py = converted
                if conf is not None and conf < thr:
                    reasons.append("low_confidence")
                if flag_occluded and vis == int(KeypointVisibility.OCCLUDED):
                    reasons.append("occluded")

        predictions[kp.name] = VLMKeypointPrediction(
            name=kp.name,
            x=px,
            y=py,
            confidence=conf,
            visibility=vis,
            status=status,
            notes=notes,
            needs_review=bool(reasons),
            review_reasons=reasons,
            manual_verified=False,
            raw_x=raw_x,
            raw_y=raw_y,
        )

    return predictions, warnings


# ---------------------------------------------------------------------------
# Manual-edit preservation & LabelMe payload merging (Kawakita 2026 Fig. 4c)
# ---------------------------------------------------------------------------


def is_shape_vlm_draft(shape: Mapping[str, Any] | object) -> bool:
    """Return True if a LabelMe dict or Canvas Shape originated as a VLM draft."""
    flags = (
        shape.get("flags")
        if isinstance(shape, Mapping)
        else getattr(shape, "flags", None)
    )
    if isinstance(flags, Mapping) and bool(flags.get("vlm_draft")):
        return True
    other = shape if isinstance(shape, Mapping) else getattr(shape, "other_data", None)
    if isinstance(other, Mapping) and str(other.get("vlm_model") or "").strip():
        return True
    return False


def is_shape_manually_verified(shape: Mapping[str, Any] | object) -> bool:
    """Return True if a point shape was hand-drawn or manually verified by a user."""
    flags = (
        shape.get("flags")
        if isinstance(shape, Mapping)
        else getattr(shape, "flags", None)
    )
    if isinstance(flags, Mapping):
        if bool(flags.get("vlm_manual_verified")):
            return True
        if bool(flags.get("vlm_draft")):
            return False
        if bool(flags.get("predicted")):
            return False
    return not is_shape_vlm_draft(shape)


def mark_shape_manually_verified(shape: Any) -> bool:
    """Mark a VLM-drafted shape dict or Canvas Shape as manually corrected/verified.

    Mirrors Keypoint Draft (arXiv:2612.13460v1 Fig. 4c): clears draft review
    flags and draft confidence so the manual adjustment is locked against
    future batch re-runs. Returns True if any metadata was updated.
    """
    if isinstance(shape, dict):
        if str(shape.get("shape_type") or "").strip().lower() != "point":
            return False
        flags = dict(shape.get("flags") or {})
        was_vlm = bool(flags.get("vlm_draft")) or bool(shape.get("vlm_model"))
        if not was_vlm:
            return False
        changed = False
        if not flags.get("vlm_manual_verified"):
            flags["vlm_manual_verified"] = True
            changed = True
        if flags.get("vlm_needs_review"):
            flags["vlm_needs_review"] = False
            changed = True
        if flags.get("predicted"):
            flags["predicted"] = False
            changed = True
        shape["flags"] = flags
        for key in ("score", "vlm_review_reason"):
            if key in shape:
                shape.pop(key, None)
                changed = True
        return changed

    # Canvas Shape object
    if str(getattr(shape, "shape_type", "") or "").strip().lower() != "point":
        return False
    flags = dict(getattr(shape, "flags", None) or {})
    other = dict(getattr(shape, "other_data", None) or {})
    was_vlm = bool(flags.get("vlm_draft")) or bool(other.get("vlm_model"))
    if not was_vlm:
        return False
    changed = False
    if not flags.get("vlm_manual_verified"):
        flags["vlm_manual_verified"] = True
        changed = True
    if flags.get("vlm_needs_review"):
        flags["vlm_needs_review"] = False
        changed = True
    if flags.get("predicted"):
        flags["predicted"] = False
        changed = True
    if "score" in other:
        other.pop("score", None)
        changed = True
    if "vlm_review_reason" in other:
        other.pop("vlm_review_reason", None)
        changed = True
    if changed:
        shape.flags = flags
        shape.other_data = other
    return changed


def build_vlm_labelme_point_shape(
    pred: VLMKeypointPrediction,
    *,
    instance_label: str = "animal",
    group_id: Optional[int] = None,
    primary_model: str = "",
    primary_provider: str = "",
    prompt_hash: str = "",
    prefix_with_instance: bool = False,
    instance_separator: str = "_",
) -> Optional[Dict[str, Any]]:
    """Build a LabelMe point shape dict from a ``VLMKeypointPrediction``."""
    if not pred.has_coords or pred.x is None or pred.y is None:
        return None

    kp_clean = str(pred.name or "").strip()
    inst_clean = str(instance_label or "").strip()
    sep = str(instance_separator or "_")
    if prefix_with_instance and inst_clean:
        label = f"{inst_clean}{sep}{kp_clean}"
    else:
        label = kp_clean

    flags: Dict[str, Any] = {
        "predicted": not pred.manual_verified,
        "vlm_draft": True,
        "vlm_needs_review": bool(pred.needs_review and not pred.manual_verified),
        "vlm_manual_verified": bool(pred.manual_verified),
    }
    set_visibility_flags(flags, int(pred.visibility))

    shape: Dict[str, Any] = {
        "label": label,
        "points": [[round(float(pred.x), 3), round(float(pred.y), 3)]],
        "group_id": int(group_id) if group_id is not None else None,
        "description": pred.notes or "",
        "shape_type": "point",
        "flags": flags,
        "mask": None,
    }
    if inst_clean:
        shape["instance_label"] = inst_clean
        shape["display_label"] = kp_clean
    if (
        not pred.manual_verified
        and pred.confidence is not None
        and math.isfinite(float(pred.confidence))
    ):
        shape["score"] = round(float(pred.confidence), 4)
        shape["vlm_confidence"] = round(float(pred.confidence), 4)
    if pred.disagreement_norm is not None and math.isfinite(
        float(pred.disagreement_norm)
    ):
        shape["vlm_disagreement_norm"] = round(float(pred.disagreement_norm), 6)
    if pred.review_reasons and not pred.manual_verified:
        shape["vlm_review_reason"] = ", ".join(pred.review_reasons)
    if primary_provider:
        shape["vlm_provider"] = str(primary_provider)
    if primary_model:
        shape["vlm_model"] = str(primary_model)
    if prompt_hash:
        shape["vlm_prompt_hash"] = str(prompt_hash)
    return shape


def merge_vlm_draft_into_labelme_payload(
    existing_payload: Optional[Mapping[str, Any]],
    frame_draft: FrameKeypointDraft,
    *,
    pose_schema: Optional[PoseSchema] = None,
    preserve_manual_edits: bool = True,
    redraft_flagged_only: bool = False,
    prefix_labels_with_instance: bool = False,
    instance_separator: str = "_",
    primary_provider: str = "",
) -> Tuple[Dict[str, Any], int]:
    """Merge ``frame_draft`` point shapes into an existing LabelMe payload.

    - Always preserves all non-point shapes (polygons, boxes, zones, masks).
    - When ``preserve_manual_edits=True``, never overwrites hand-drawn or
      manually verified keypoints.
    - When ``redraft_flagged_only=True``, also keeps already-accepted VLM
      drafts and only updates flagged or missing keypoints.
    Returns ``(merged_payload, preserved_manual_count)``.
    """
    base: Dict[str, Any] = (
        dict(existing_payload)
        if isinstance(existing_payload, Mapping)
        else {
            "version": LABELME_VERSION,
            "flags": {},
            "shapes": [],
            "imagePath": Path(frame_draft.image_path).name
            if frame_draft.image_path
            else "",
            "imageData": None,
            "imageHeight": int(frame_draft.image_height),
            "imageWidth": int(frame_draft.image_width),
        }
    )
    if not base.get("imagePath") and frame_draft.image_path:
        base["imagePath"] = Path(frame_draft.image_path).name
    if not base.get("imageWidth") and frame_draft.image_width:
        base["imageWidth"] = int(frame_draft.image_width)
    if not base.get("imageHeight") and frame_draft.image_height:
        base["imageHeight"] = int(frame_draft.image_height)
    base.setdefault("version", LABELME_VERSION)
    base.setdefault("flags", {})
    base.setdefault("imageData", None)

    payload_instance = str(base.get("instance_label") or "").strip()
    existing_shapes = list(base.get("shapes") or [])

    # Index incoming draft keypoints by (instance_lower, kp_lower).
    incoming_keys: set[Tuple[str, str]] = set()
    for inst in frame_draft.instances:
        inst_l = str(inst.instance_label or "").strip().lower()
        for kp_name in inst.keypoints:
            incoming_keys.add((inst_l, str(kp_name).strip().lower()))

    kept_shapes: List[Dict[str, Any]] = []
    manual_protected_keys: set[Tuple[str, str]] = set()
    kept_unflagged_keys: set[Tuple[str, str]] = set()
    preserved_shape_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    preserved_manual = 0

    for sh in existing_shapes:
        if not isinstance(sh, Mapping):
            continue
        sh_dict = dict(sh)
        if (
            is_zone_shape_payload(sh_dict)
            or str(sh_dict.get("shape_type") or "").strip().lower() != "point"
        ):
            kept_shapes.append(sh_dict)
            continue

        inst_name, kp_name, _gid = resolve_point_shape_identity(
            sh_dict,
            payload_instance=payload_instance,
            pose_schema=pose_schema,
        )
        key = (inst_name.strip().lower(), kp_name.strip().lower())
        # Fallback match when single-instance payload had empty/default instance label.
        matched_incoming = key in incoming_keys or (
            len(frame_draft.instances) == 1
            and any(k[1] == key[1] for k in incoming_keys)
        )
        if not matched_incoming:
            kept_shapes.append(sh_dict)
            continue

        sh_flags = (
            sh_dict.get("flags") if isinstance(sh_dict.get("flags"), Mapping) else {}
        )
        is_manual = is_shape_manually_verified(sh_dict)
        is_flagged = bool(sh_flags.get("vlm_needs_review", False))

        if preserve_manual_edits and is_manual:
            kept_shapes.append(sh_dict)
            manual_protected_keys.add(key)
            preserved_shape_by_key[key] = sh_dict
            if len(frame_draft.instances) == 1:
                inst0 = frame_draft.instances[0].instance_label.strip().lower()
                alias_key = (inst0, key[1])
                manual_protected_keys.add(alias_key)
                preserved_shape_by_key[alias_key] = sh_dict
            preserved_manual += 1
            continue

        if redraft_flagged_only and not is_flagged:
            kept_shapes.append(sh_dict)
            kept_unflagged_keys.add(key)
            preserved_shape_by_key[key] = sh_dict
            if len(frame_draft.instances) == 1:
                inst0 = frame_draft.instances[0].instance_label.strip().lower()
                alias_key = (inst0, key[1])
                kept_unflagged_keys.add(alias_key)
                preserved_shape_by_key[alias_key] = sh_dict
            continue

    def _sync_pred_from_preserved_shape(
        pred: VLMKeypointPrediction, sh_dict: Mapping[str, Any]
    ) -> None:
        pts = sh_dict.get("points")
        if isinstance(pts, list) and pts:
            pt0 = pts[0]
            if isinstance(pt0, (list, tuple)) and len(pt0) >= 2:
                try:
                    px, py = float(pt0[0]), float(pt0[1])
                except (TypeError, ValueError):
                    px, py = float("nan"), float("nan")
                if math.isfinite(px) and math.isfinite(py):
                    pred.x = px
                    pred.y = py
        vis = visibility_from_labelme_shape(sh_dict)
        if vis is not None:
            pred.visibility = int(vis)
            if int(vis) == int(KeypointVisibility.VISIBLE):
                pred.status = "visible"
            elif int(vis) == int(KeypointVisibility.OCCLUDED):
                pred.status = "occluded"
            elif pred.status not in {"unknown", "out_of_frame"}:
                pred.status = "missing"

    for inst in frame_draft.instances:
        inst_l = str(inst.instance_label or "").strip().lower()
        for kp_name, pred in inst.keypoints.items():
            key = (inst_l, str(kp_name).strip().lower())
            if key in manual_protected_keys:
                preserved_sh = preserved_shape_by_key.get(key)
                if preserved_sh is not None:
                    _sync_pred_from_preserved_shape(pred, preserved_sh)
                pred.manual_verified = True
                pred.needs_review = False
                pred.review_reasons = []
                continue
            if key in kept_unflagged_keys:
                preserved_sh = preserved_shape_by_key.get(key)
                if preserved_sh is not None:
                    _sync_pred_from_preserved_shape(pred, preserved_sh)
                pred.manual_verified = False
                pred.needs_review = False
                pred.review_reasons = []
                continue
            shape_dict = build_vlm_labelme_point_shape(
                pred,
                instance_label=inst.instance_label,
                group_id=inst.group_id,
                primary_model=inst.primary_model,
                primary_provider=primary_provider,
                prompt_hash=inst.prompt_hash,
                prefix_with_instance=prefix_labels_with_instance,
                instance_separator=instance_separator,
            )
            if shape_dict is not None:
                kept_shapes.append(shape_dict)

    base["shapes"] = kept_shapes
    if len(frame_draft.instances) == 1 and not base.get("instance_label"):
        inst_label = str(frame_draft.instances[0].instance_label or "").strip()
        if inst_label:
            base["instance_label"] = inst_label
    return base, preserved_manual


# ---------------------------------------------------------------------------
# Single-frame drafting & resumable batch runner
# ---------------------------------------------------------------------------


def draft_keypoints_for_image(
    image_path: str | Path,
    config: KeypointDraftConfig,
    *,
    frame_index: int = 0,
    existing_payload: Optional[Mapping[str, Any]] = None,
    settings: Optional[Mapping[str, Any]] = None,
    cancel_event: Optional[threading.Event] = None,
    vlm_callable: Optional[VLMCallable] = None,
) -> FrameKeypointDraft:
    """Run zero-shot VLM keypoint drafting (+ optional verifiers) on one image."""
    _check_cancelled(cancel_event)
    img_path = Path(image_path).expanduser().resolve()
    img_w, img_h = read_image_dimensions(img_path)

    targets = config.resolved_targets()
    if config.crop_from_shapes and isinstance(existing_payload, Mapping):
        requested_names = [t.instance_label for t in config.targets if t.instance_label]
        extracted = extract_target_bboxes_from_labelme_payload(
            existing_payload,
            requested_instances=requested_names or None,
        )
        if extracted:
            # Carry user-provided descriptions if matching instance labels exist.
            desc_map = {
                t.instance_label.strip().lower(): t.description
                for t in config.targets
                if t.description
            }
            targets = [
                TargetAnimalSpec(
                    instance_label=t.instance_label,
                    description=desc_map.get(
                        t.instance_label.strip().lower(), t.description
                    ),
                    group_id=t.group_id,
                    bbox=t.bbox,
                )
                for t in extracted
            ]

    instances_out: List[InstanceKeypointDraft] = []
    usages_out: List[VLMCallUsage] = []
    multi_animal = len(targets) > 1

    with tempfile.TemporaryDirectory(prefix="annolid_vlm_kp_") as tmp_dir:
        for idx, target in enumerate(targets):
            _check_cancelled(cancel_event)
            call_image_path = img_path
            call_w, call_h = img_w, img_h
            crop_offset = (0.0, 0.0)
            crop_scale = (1.0, 1.0)
            crop_bbox_used: Optional[Tuple[float, float, float, float]] = None

            if target.bbox is not None:
                crop_dst = Path(tmp_dir) / f"crop_{idx}.png"
                crop_path, (cx0, cy0, cx1, cy1), (saved_w, saved_h) = (
                    crop_image_for_bbox(
                        img_path,
                        target.bbox,
                        crop_dst,
                        padding_ratio=config.crop_padding_ratio,
                        upscale_factor=config.crop_upscale_factor,
                        enhance_clahe=config.crop_enhance_clahe,
                        return_saved_size=True,
                    )
                )
                call_image_path = crop_path
                orig_crop_w = max(1, cx1 - cx0)
                orig_crop_h = max(1, cy1 - cy0)
                call_w = max(1, int(saved_w))
                call_h = max(1, int(saved_h))
                crop_scale = (
                    float(call_w) / float(orig_crop_w),
                    float(call_h) / float(orig_crop_h),
                )
                crop_offset = (float(cx0), float(cy0))
                crop_bbox_used = (float(cx0), float(cy0), float(cx1), float(cy1))

            primary_scale = resolve_coord_scale(
                config.primary_model,
                requested_scale=config.coord_scale,
                request_confidence=config.request_confidence,
            )
            primary_prompt = build_keypoint_draft_prompt(
                keypoints=config.keypoints,
                image_width=call_w,
                image_height=call_h,
                coord_scale=primary_scale,
                occlusion_policy=config.occlusion_policy,
                request_confidence=config.request_confidence,
                target_animal=target,
                view_context=config.view_context,
                extra_instructions=config.extra_instructions,
                is_cropped=(crop_bbox_used is not None),
            )
            prompt_hash = compute_prompt_hash(primary_prompt)

            raw_text, usage = call_vlm_for_keypoint_draft(
                prompt=primary_prompt,
                image_path=call_image_path,
                model_spec=config.primary_model,
                settings=settings,
                timeout_s=config.timeout_s,
                cancel_event=cancel_event,
                vlm_callable=vlm_callable,
                pricing_overrides=config.pricing_overrides,
                image_width=call_w,
                image_height=call_h,
            )
            usages_out.append(usage)

            primary_preds, parse_warnings = parse_vlm_keypoint_response(
                raw_text,
                keypoints=config.keypoints,
                image_width=call_w,
                image_height=call_h,
                coord_scale=primary_scale,
                confidence_threshold=config.confidence_threshold,
                flag_occluded=config.flag_occluded,
            )

            # Optional secondary verifier models for disagreement flagging / consensus.
            verifier_preds_by_model: Dict[str, Dict[str, VLMKeypointPrediction]] = {}
            verifier_labels: List[str] = []
            for verifier in config.verifiers:
                _check_cancelled(cancel_event)
                v_label = verifier.label()
                verifier_labels.append(v_label)
                v_scale = resolve_coord_scale(
                    verifier,
                    requested_scale=config.coord_scale,
                    request_confidence=False,
                )
                v_prompt = build_keypoint_draft_prompt(
                    keypoints=config.keypoints,
                    image_width=call_w,
                    image_height=call_h,
                    coord_scale=v_scale,
                    occlusion_policy=config.occlusion_policy,
                    request_confidence=False,
                    target_animal=target,
                    view_context=config.view_context,
                    extra_instructions=config.extra_instructions,
                    is_cropped=(crop_bbox_used is not None),
                )
                try:
                    v_raw, v_usage = call_vlm_for_keypoint_draft(
                        prompt=v_prompt,
                        image_path=call_image_path,
                        model_spec=verifier,
                        settings=settings,
                        timeout_s=config.timeout_s,
                        cancel_event=cancel_event,
                        vlm_callable=vlm_callable,
                        pricing_overrides=config.pricing_overrides,
                        image_width=call_w,
                        image_height=call_h,
                    )
                    usages_out.append(v_usage)
                    v_preds, v_warns = parse_vlm_keypoint_response(
                        v_raw,
                        keypoints=config.keypoints,
                        image_width=call_w,
                        image_height=call_h,
                        coord_scale=v_scale,
                        confidence_threshold=config.confidence_threshold,
                        flag_occluded=False,
                    )
                    verifier_preds_by_model[v_label] = v_preds
                    parse_warnings.extend(f"[{v_label}] {w}" for w in v_warns)
                except VLMKeypointDraftCancelledError:
                    raise
                except Exception as exc:
                    parse_warnings.append(f"[{v_label}] verifier call failed: {exc}")
                    verifier_preds_by_model[v_label] = {}

            ref_diag = math.hypot(float(call_w), float(call_h))
            final_preds = apply_multi_model_consensus(
                primary_preds,
                verifier_preds_by_model,
                reference_diagonal=ref_diag,
                disagreement_cutoff=config.disagreement_cutoff,
                consensus_mode=config.consensus_mode,
            )

            # Project crop-space pixel coordinates back to full-frame pixels.
            if crop_bbox_used is not None:
                ox, oy = crop_offset
                sx, sy = crop_scale
                for pred in final_preds.values():
                    if pred.has_coords and pred.x is not None and pred.y is not None:
                        pred.x = max(
                            0.0, min(float(img_w - 1), float(pred.x) / sx + ox)
                        )
                        pred.y = max(
                            0.0, min(float(img_h - 1), float(pred.y) / sy + oy)
                        )

            # Optional Pass-2 mask-free local self-crop & polarity-guarded multi-scale fusion.
            if config.multiscale_fusion and crop_bbox_used is None:
                valid_xs = [
                    float(p.x)
                    for p in final_preds.values()
                    if p.has_coords and p.x is not None
                ]
                valid_ys = [
                    float(p.y)
                    for p in final_preds.values()
                    if p.has_coords and p.y is not None
                ]
                local_bbox = (
                    target.bbox
                    if target.bbox is not None
                    else (
                        (min(valid_xs), min(valid_ys), max(valid_xs), max(valid_ys))
                        if len(valid_xs) >= 2
                        else None
                    )
                )
                if local_bbox is not None:
                    ms_pad = max(0.35, float(config.crop_padding_ratio))
                    ms_crop_dst = Path(tmp_dir) / f"ms_crop_{idx}.png"
                    ms_crop_path, (mx0, my0, mx1, my1), (ms_saved_w, ms_saved_h) = (
                        crop_image_for_bbox(
                            img_path,
                            local_bbox,
                            ms_crop_dst,
                            padding_ratio=ms_pad,
                            upscale_factor=max(2, int(config.crop_upscale_factor)),
                            enhance_clahe=True,
                            return_saved_size=True,
                        )
                    )
                    orig_mw, orig_mh = max(1, mx1 - mx0), max(1, my1 - my0)
                    mw, mh = max(1, int(ms_saved_w)), max(1, int(ms_saved_h))
                    ms_sx = float(mw) / float(orig_mw)
                    ms_sy = float(mh) / float(orig_mh)
                    ms_prompt = build_keypoint_draft_prompt(
                        keypoints=config.keypoints,
                        image_width=mw,
                        image_height=mh,
                        coord_scale=primary_scale,
                        occlusion_policy=config.occlusion_policy,
                        request_confidence=config.request_confidence,
                        target_animal=target,
                        view_context=config.view_context,
                        extra_instructions=config.extra_instructions,
                        is_cropped=True,
                    )
                    ms_raw, ms_usage = call_vlm_for_keypoint_draft(
                        prompt=ms_prompt,
                        image_path=ms_crop_path,
                        model_spec=config.primary_model,
                        settings=settings,
                        timeout_s=config.timeout_s,
                        cancel_event=cancel_event,
                        vlm_callable=vlm_callable,
                        pricing_overrides=config.pricing_overrides,
                        image_width=mw,
                        image_height=mh,
                    )
                    usages_out.append(ms_usage)
                    ms_local_preds, ms_warns = parse_vlm_keypoint_response(
                        ms_raw,
                        keypoints=config.keypoints,
                        image_width=mw,
                        image_height=mh,
                        coord_scale=primary_scale,
                        confidence_threshold=config.confidence_threshold,
                        flag_occluded=config.flag_occluded,
                    )
                    parse_warnings.extend(f"[multiscale] {w}" for w in ms_warns)
                    for lp in ms_local_preds.values():
                        if lp.has_coords and lp.x is not None and lp.y is not None:
                            lp.x = max(
                                0.0, min(float(img_w - 1), float(lp.x) / ms_sx + mx0)
                            )
                            lp.y = max(
                                0.0, min(float(img_h - 1), float(lp.y) / ms_sy + my0)
                            )
                    final_preds = fuse_multiscale_instance_drafts(
                        final_preds,
                        ms_local_preds,
                        crop_diagonal=math.hypot(float(orig_mw), float(orig_mh)),
                        disagreement_cutoff=config.disagreement_cutoff,
                        confidence_threshold=config.confidence_threshold,
                    )
                    crop_bbox_used = (float(mx0), float(my0), float(mx1), float(my1))

            gid = target.group_id
            if gid is None and multi_animal:
                gid = idx

            instances_out.append(
                InstanceKeypointDraft(
                    instance_label=target.instance_label,
                    group_id=gid,
                    target_description=target.description,
                    crop_bbox=crop_bbox_used,
                    keypoints=final_preds,
                    primary_model=config.primary_model.model,
                    verifier_models=verifier_labels,
                    prompt_hash=prompt_hash,
                    raw_response=raw_text,
                    parse_warnings=parse_warnings,
                )
            )

    return FrameKeypointDraft(
        frame_index=int(frame_index),
        image_path=str(img_path),
        image_width=int(img_w),
        image_height=int(img_h),
        instances=instances_out,
        usages=usages_out,
        status="completed",
        updated_at=_utc_now_iso(),
    )


def _extract_frame_index_from_name(path: Path, fallback: int) -> int:
    matches = re.findall(r"(\d+)", path.stem)
    if matches:
        try:
            return int(matches[-1])
        except ValueError:
            pass
    return int(fallback)


def sample_video_frames_for_drafting(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    num_frames: int = 20,
    frame_indices: Optional[Sequence[int]] = None,
    min_frame_gap: int = 1,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> List[Tuple[int, Path]]:
    """Extract training frames from a video into ``out_dir`` for VLM keypoint drafting."""
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required to sample frames from a video file."
        ) from exc

    vpath = Path(video_path).expanduser().resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            raise ValueError(f"Video contains no readable frames: {vpath}")
        lo = max(0, int(start_frame))
        hi = (
            total_frames - 1
            if end_frame is None or int(end_frame) < 0
            else min(total_frames - 1, int(end_frame))
        )
        if hi < lo:
            raise ValueError(
                f"Invalid frame range [{lo}, {hi}] for {total_frames}-frame video."
            )

        if frame_indices:
            selected = sorted({int(i) for i in frame_indices if lo <= int(i) <= hi})
        else:
            count = max(1, int(num_frames))
            span = hi - lo + 1
            step = max(int(min_frame_gap), 1)
            max_by_gap = max(1, (span + step - 1) // step)
            effective_n = min(count, max_by_gap)
            if effective_n == 1:
                selected = [lo]
            else:
                selected = [
                    lo + int(round(i * (hi - lo) / float(effective_n - 1)))
                    for i in range(effective_n)
                ]
                selected = sorted(set(selected))

        out_root = Path(out_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        extracted: List[Tuple[int, Path]] = []
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", vpath.stem).strip("_") or "frame"

        for fidx in selected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            img_out = out_root / f"{stem}_{int(fidx):09d}.png"
            if not img_out.exists():
                cv2.imwrite(str(img_out), frame)
            extracted.append((int(fidx), img_out))
        return extracted
    finally:
        cap.release()


def discover_draft_images(
    source_path: str | Path,
    *,
    output_dir: Optional[str | Path] = None,
    sample_frames: int = 20,
    frame_indices: Optional[Sequence[int]] = None,
    min_frame_gap: int = 1,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
) -> List[Tuple[int, Path]]:
    """Resolve an image file, image folder, or video file into ``[(frame_idx, image_path)]``."""
    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input source not found: {src}")

    if src.is_file():
        suffix = src.suffix.lower()
        if suffix in SUPPORTED_IMAGE_SUFFIXES:
            return [(_extract_frame_index_from_name(src, 0), src)]
        if suffix in SUPPORTED_VIDEO_SUFFIXES:
            target_dir = (
                Path(output_dir).expanduser().resolve()
                if output_dir is not None
                else src.parent / f"{src.stem}_vlm_keypoint_draft"
            )
            return sample_video_frames_for_drafting(
                src,
                target_dir,
                num_frames=sample_frames,
                frame_indices=frame_indices,
                min_frame_gap=min_frame_gap,
                start_frame=start_frame,
                end_frame=end_frame,
            )
        raise ValueError(f"Unsupported input file type for keypoint drafting: {src}")

    images = sorted(
        p
        for p in src.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if frame_indices:
        wanted = set(int(i) for i in frame_indices)
        filtered: List[Tuple[int, Path]] = []
        for idx, img in enumerate(images):
            fidx = _extract_frame_index_from_name(img, idx)
            if fidx in wanted or idx in wanted:
                filtered.append((fidx, img))
        return filtered
    return [
        (_extract_frame_index_from_name(img, idx), img)
        for idx, img in enumerate(images)
    ]


def build_pose_schema_from_draft_config(
    config: KeypointDraftConfig,
    *,
    base_schema: Optional[PoseSchema] = None,
) -> PoseSchema:
    """Create or update a ``PoseSchema`` including plain-language keypoint descriptions."""
    kp_names = [kp.name for kp in config.keypoints if kp.name]
    descs = {kp.name: kp.resolved_description() for kp in config.keypoints if kp.name}
    instances = [
        t.instance_label for t in config.targets if str(t.instance_label or "").strip()
    ]
    if base_schema is not None:
        edges = list(base_schema.edges) or PoseSchema.infer_edges(
            kp_names, preset="auto"
        )
        sym = list(base_schema.symmetry_pairs) or PoseSchema.infer_symmetry_pairs(
            kp_names
        )
        merged_descs = dict(base_schema.keypoint_descriptions or {})
        merged_descs.update(descs)
        return PoseSchema(
            version=base_schema.version,
            keypoints=kp_names or list(base_schema.keypoints),
            edges=edges,
            symmetry_pairs=sym,
            flip_idx=base_schema.flip_idx,
            instances=instances or list(base_schema.instances),
            instance_separator=config.instance_separator
            or base_schema.instance_separator,
            sequencer=dict(base_schema.sequencer or {}),
            keypoint_descriptions=merged_descs,
        )

    return PoseSchema(
        version="1.0",
        keypoints=kp_names,
        edges=PoseSchema.infer_edges(kp_names, preset="auto"),
        symmetry_pairs=PoseSchema.infer_symmetry_pairs(kp_names),
        instances=instances,
        instance_separator=config.instance_separator or "_",
        keypoint_descriptions=descs,
    )


def run_vlm_keypoint_draft_batch(
    source_path: str | Path,
    config: KeypointDraftConfig,
    *,
    output_dir: Optional[str | Path] = None,
    resume: bool = True,
    pilot_limit: Optional[int] = None,
    sample_frames: int = 20,
    frame_indices: Optional[Sequence[int]] = None,
    min_frame_gap: int = 1,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    pose_schema: Optional[PoseSchema] = None,
    settings: Optional[Mapping[str, Any]] = None,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    vlm_callable: Optional[VLMCallable] = None,
) -> KeypointDraftSession:
    """Draft keypoints across an image, folder, or video with resumable atomic state.

    Saves LabelMe JSONs alongside each frame (or in ``output_dir``), writes
    ``pose_schema.json`` with plain-language keypoint descriptions, preserves
    manual edits across re-runs, and checkpoints ``vlm_keypoint_draft_session.json``
    after every frame so interrupted runs resume cleanly.
    """
    src = Path(source_path).expanduser().resolve()
    if output_dir is not None:
        out_root = Path(output_dir).expanduser().resolve()
    elif src.is_dir():
        out_root = src
    elif src.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES:
        out_root = src.parent
    else:
        out_root = src.parent / f"{src.stem}_vlm_keypoint_draft"
    out_root.mkdir(parents=True, exist_ok=True)

    items = discover_draft_images(
        src,
        output_dir=out_root,
        sample_frames=sample_frames,
        frame_indices=frame_indices,
        min_frame_gap=min_frame_gap,
        start_frame=start_frame,
        end_frame=end_frame,
    )
    if pilot_limit is not None and int(pilot_limit) > 0:
        items = items[: int(pilot_limit)]
    if not items:
        raise ValueError(f"No images found to annotate in {src}.")

    session_file = out_root / SESSION_FILENAME
    if resume and session_file.is_file():
        session = KeypointDraftSession.load(session_file)
        session.config = config
        session.output_dir = str(out_root)
        session.source_path = str(src)
    else:
        session = KeypointDraftSession(
            output_dir=str(out_root),
            source_path=str(src),
            config=config,
            created_at=_utc_now_iso(),
        )

    schema_obj = build_pose_schema_from_draft_config(config, base_schema=pose_schema)
    schema_path = schema_obj.save(out_root / "pose_schema.json")
    session.pose_schema_path = str(schema_path)

    # Pre-load any AnnotationStore (*_annotations.ndjson) frames so dual-storage
    # projects preserve existing manual seeds and polygons even without disk JSONs.
    ndjson_frames: Dict[int, Dict[str, Any]] = {}
    for store_path in sorted(out_root.glob("*_annotations.ndjson")):
        try:
            store = AnnotationStore(store_path)
            for sf_idx in store.iter_frames():
                rec = store.get_frame(sf_idx)
                if isinstance(rec, Mapping):
                    ndjson_frames[int(sf_idx)] = dict(rec)
        except Exception as exc:
            logger.warning("Could not read AnnotationStore %s: %s", store_path, exc)

    total = len(items)
    for idx, (fidx, img_path) in enumerate(items, start=1):
        _check_cancelled(cancel_event)
        frame_key = img_path.name

        # Skip already-completed frames during resume unless redrafting flagged items.
        prev = session.frames.get(frame_key)
        if (
            resume
            and prev is not None
            and prev.status == "completed"
            and not config.redraft_flagged_only
        ):
            if callable(progress_callback):
                progress_callback(
                    idx,
                    total,
                    {
                        "frame_index": fidx,
                        "image": img_path.name,
                        "skipped_resumed": True,
                        "cost_usd": session.cost_summary().total_cost_usd,
                    },
                )
            continue

        if (
            config.redraft_flagged_only
            and prev is not None
            and prev.status == "completed"
            and prev.flagged_count == 0
        ):
            if callable(progress_callback):
                progress_callback(
                    idx,
                    total,
                    {
                        "frame_index": fidx,
                        "image": img_path.name,
                        "skipped_no_flags": True,
                        "cost_usd": session.cost_summary().total_cost_usd,
                    },
                )
            continue

        json_path = out_root / f"{img_path.stem}.json"
        existing_payload: Optional[Dict[str, Any]] = None
        if json_path.is_file():
            try:
                loaded = load_labelme_json(json_path)
                if isinstance(loaded, dict):
                    existing_payload = loaded
            except Exception as exc:
                logger.warning(
                    "Could not read existing LabelMe JSON %s: %s", json_path, exc
                )
        elif int(fidx) in ndjson_frames:
            existing_payload = dict(ndjson_frames[int(fidx)])

        try:
            draft = draft_keypoints_for_image(
                img_path,
                config,
                frame_index=fidx,
                existing_payload=existing_payload,
                settings=settings,
                cancel_event=cancel_event,
                vlm_callable=vlm_callable,
            )
            draft.json_path = str(json_path)
            merged_payload, preserved_count = merge_vlm_draft_into_labelme_payload(
                existing_payload,
                draft,
                pose_schema=schema_obj,
                preserve_manual_edits=config.preserve_manual_edits,
                redraft_flagged_only=config.redraft_flagged_only,
                prefix_labels_with_instance=config.prefix_labels_with_instance,
                instance_separator=config.instance_separator,
                primary_provider=config.primary_model.provider,
            )
            # Ensure imagePath resolves cleanly relative to output_dir.
            if img_path.parent == out_root:
                merged_payload["imagePath"] = img_path.name
            else:
                try:
                    merged_payload["imagePath"] = os.path.relpath(img_path, out_root)
                except ValueError:
                    merged_payload["imagePath"] = str(img_path)

            atomic_write_json(json_path, merged_payload, indent=2)
            draft.preserved_manual_keypoints = int(preserved_count)
            session.frames[frame_key] = draft
        except VLMKeypointDraftCancelledError:
            session.save(session_file)
            raise
        except Exception as exc:
            session.frames[frame_key] = FrameKeypointDraft(
                frame_index=fidx,
                image_path=str(img_path),
                json_path=str(json_path),
                status="failed",
                error=str(exc),
                updated_at=_utc_now_iso(),
            )

        # Checkpoint atomically after every frame so crashes/cancels can resume cleanly.
        session.save(session_file)
        if callable(progress_callback):
            cur_frame = session.frames[frame_key]
            progress_callback(
                idx,
                total,
                {
                    "frame_index": fidx,
                    "image": img_path.name,
                    "status": cur_frame.status,
                    "flagged": cur_frame.flagged_count,
                    "valid": cur_frame.valid_count,
                    "cost_usd": session.cost_summary().total_cost_usd,
                },
            )

    return session


def load_keypoint_definitions_from_schema(
    schema_or_preset: PoseSchema | str | Path,
) -> Tuple[List[KeypointDefinition], PoseSchema]:
    """Build ``KeypointDefinition`` list from a ``PoseSchema``, file path, or preset name."""
    if isinstance(schema_or_preset, PoseSchema):
        schema = schema_or_preset
    else:
        raw = str(schema_or_preset or "").strip()
        p = Path(raw).expanduser()
        if p.is_file():
            schema = PoseSchema.load(p)
        else:
            schema = get_pose_schema_preset(raw)
    descs = schema.resolved_keypoint_descriptions()
    defs = [
        KeypointDefinition(name=kp, description=descs.get(kp, ""))
        for kp in schema.keypoints
        if str(kp).strip()
    ]
    return defs, schema


__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_CROP_PADDING_RATIO",
    "DEFAULT_DISAGREEMENT_CUTOFF",
    "DEFAULT_VLM_TIMEOUT_SECONDS",
    "DisagreementCalibrationResult",
    "DraftCostSummary",
    "FrameKeypointDraft",
    "InstanceKeypointDraft",
    "KeypointDefinition",
    "KeypointDraftConfig",
    "KeypointDraftSession",
    "MODEL_PRICING_PER_1M_TOKENS",
    "ReviewQueueItem",
    "SESSION_FILENAME",
    "SUPPORTED_CONSENSUS_MODES",
    "SUPPORTED_COORD_SCALES",
    "SUPPORTED_OCCLUSION_POLICIES",
    "TargetAnimalSpec",
    "VLMCallUsage",
    "VLMKeypointDraftCancelledError",
    "VLMKeypointPrediction",
    "VLMModelSpec",
    "apply_multi_model_consensus",
    "build_keypoint_draft_prompt",
    "build_pose_schema_from_draft_config",
    "build_review_queue",
    "build_vlm_labelme_point_shape",
    "calibrate_disagreement_cutoff",
    "call_vlm_for_keypoint_draft",
    "check_dorsal_chirality",
    "compute_composite_uncertainty_scores",
    "compute_prompt_hash",
    "crop_image_for_bbox",
    "discover_draft_images",
    "draft_keypoints_for_image",
    "estimate_request_cost_usd",
    "evaluate_vlm_draft_against_reference",
    "export_keypoint_draft_dataset",
    "extract_target_bboxes_from_labelme_payload",
    "fuse_multiscale_instance_drafts",
    "is_shape_manually_verified",
    "is_shape_vlm_draft",
    "load_keypoint_definitions_from_schema",
    "load_user_pricing_overrides",
    "lookup_model_pricing",
    "lookup_model_pricing_with_source",
    "mark_session_keypoint_verified",
    "mark_shape_manually_verified",
    "merge_vlm_draft_into_labelme_payload",
    "parse_vlm_keypoint_response",
    "read_image_dimensions",
    "resolve_coord_scale",
    "run_vlm_keypoint_draft_batch",
    "sample_video_frames_for_drafting",
    "summarize_draft_costs",
    "sync_session_with_labelme_dir",
]
