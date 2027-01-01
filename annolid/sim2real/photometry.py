from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .models import VideoEnvironmentProfile


def composite_foreground_onto_background(
    sim_bgr: np.ndarray,
    foreground_mask: np.ndarray,
    background_bgr: np.ndarray,
    *,
    feather_radius: int = 3,
    match_fg_lighting: bool = True,
) -> np.ndarray:
    """Alpha-composite rendered simulation subject(s) cleanly onto a real arena background.

    Preserves exact 2D spatial alignment of masks and keypoints while replacing the
    synthetic arena background with the user's actual recording environment.
    """
    h, w = sim_bgr.shape[:2]
    bg = background_bgr
    if bg.shape[0] != h or bg.shape[1] != w:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)

    fg_bool = np.asarray(foreground_mask, dtype=bool)
    if not np.any(fg_bool):
        return bg.copy()

    fg_bgr = sim_bgr.copy()
    if match_fg_lighting:
        # Gently nudge foreground luminance toward background scale without crushing contrast.
        bg_luma = float(np.mean(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)))
        sim_bg_mask = ~fg_bool
        if np.any(sim_bg_mask):
            sim_gray = cv2.cvtColor(sim_bgr, cv2.COLOR_BGR2GRAY)
            sim_bg_luma = max(15.0, float(np.mean(sim_gray[sim_bg_mask])))
            gain = float(np.clip(bg_luma / sim_bg_luma, 0.55, 1.55))
            blended_gain = 0.65 + 0.35 * gain
            fg_bgr = np.clip(
                fg_bgr.astype(np.float32) * blended_gain, 0.0, 255.0
            ).astype(np.uint8)

    alpha = fg_bool.astype(np.float32)
    k = max(1, int(feather_radius))
    if k % 2 == 0:
        k += 1
    if k >= 3:
        alpha = cv2.GaussianBlur(alpha, (k, k), 0.7)
        # Keep interior opaque so semi-transparent body edges don't bleed background through.
        eroded = cv2.erode(
            fg_bool.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        ).astype(bool)
        alpha[eroded] = 1.0

    # Add a subtle soft contact shadow beneath the foreground silhouette for realism.
    shadow_k = max(5, k * 2 + 1)
    shadow = cv2.GaussianBlur(fg_bool.astype(np.float32), (shadow_k, shadow_k), 2.0)
    shadow = np.clip(shadow * (1.0 - alpha), 0.0, 1.0)
    bg_shadowed = bg.astype(np.float32) * (1.0 - 0.22 * shadow[:, :, None])

    out = (
        alpha[:, :, None] * fg_bgr.astype(np.float32)
        + (1.0 - alpha[:, :, None]) * bg_shadowed
    )
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_video_codec_artifacts(
    bgr: np.ndarray,
    *,
    rng: np.random.Generator,
    quality_range: tuple[int, int] = (42, 78),
) -> np.ndarray:
    """Simulate real laboratory MP4/MJPEG compression artifacts without altering geometry."""
    q_lo = max(15, min(95, int(quality_range[0])))
    q_hi = max(q_lo, min(98, int(quality_range[1])))
    quality = int(rng.integers(q_lo, q_hi + 1))
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return bgr
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else bgr


_apply_video_codec_artifacts = apply_video_codec_artifacts


def apply_environment_photometry(
    bgr: np.ndarray,
    profile: VideoEnvironmentProfile,
    *,
    strength: float = 0.75,
    domain_randomization: float = 0.25,
    codec_artifact_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Match a rendered synthetic BGR image to an example video's photometric profile.

    Pure pixel-intensity transformation: geometry, masks, and keypoints remain exact.
    """
    alpha = (
        float(np.clip(strength, 0.0, 1.0)) if math.isfinite(float(strength)) else 0.0
    )
    dr = (
        float(np.clip(domain_randomization, 0.0, 1.0))
        if math.isfinite(float(domain_randomization))
        else 0.0
    )
    codec_prob = (
        float(np.clip(codec_artifact_prob, 0.0, 1.0))
        if math.isfinite(float(codec_artifact_prob))
        else 0.0
    )
    gen = rng if rng is not None else np.random.default_rng(0)
    out = bgr.copy()
    if alpha <= 1e-4 and dr <= 1e-4:
        if codec_prob > 0.0 and float(gen.random()) < codec_prob:
            out = apply_video_codec_artifacts(out, rng=gen)
        return out

    # 1. Reinhard Lab color/contrast transfer toward the real example video.
    if alpha > 1e-4 and len(profile.lab_mean) == 3 and len(profile.lab_std) == 3:
        tgt_mean = np.asarray(profile.lab_mean, dtype=np.float32)
        tgt_std_raw = np.asarray(profile.lab_std, dtype=np.float32)
        if np.all(np.isfinite(tgt_mean)) and np.all(np.isfinite(tgt_std_raw)):
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
            src_mean = lab.reshape(-1, 3).mean(axis=0)
            src_std = np.maximum(lab.reshape(-1, 3).std(axis=0), 4.0)
            tgt_std = np.maximum(tgt_std_raw, 4.0)

            if dr > 0.0:
                tgt_mean = tgt_mean + gen.normal(0.0, 10.0 * dr, size=3).astype(
                    np.float32
                )
                tgt_std = tgt_std * (
                    1.0 + gen.uniform(-0.18 * dr, 0.18 * dr, size=3)
                ).astype(np.float32)

            scale = np.clip(tgt_std / src_std, 0.45, 2.2)
            matched_lab = (lab - src_mean) * scale + tgt_mean
            blended_lab = (1.0 - alpha) * lab + alpha * matched_lab
            blended_lab = np.clip(blended_lab, 0.0, 255.0).astype(np.uint8)
            out = cv2.cvtColor(blended_lab, cv2.COLOR_LAB2BGR)

    # 2. Match monochrome / IR desaturation if the example recording is grayscale.
    if profile.is_grayscale and alpha > 0.15:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        desat_w = min(1.0, alpha * 1.15)
        out = cv2.addWeighted(gray_bgr, desat_w, out, 1.0 - desat_w, 0.0)

    # 3. Match radial vignette dropoff.
    raw_vig = float(profile.vignette_strength)
    vig = max(0.0, min(1.0, raw_vig)) * alpha if math.isfinite(raw_vig) else 0.0
    if vig > 0.04:
        h, w = out.shape[:2]
        r2 = _get_radial_r2_grid(h, w)
        gain = np.clip(1.0 - vig * 0.75 * r2, 0.35, 1.0)
        out = np.clip(out.astype(np.float32) * gain[:, :, None], 0.0, 255.0).astype(
            np.uint8
        )

    # 4. Mild optical defocus matching.
    raw_blur = float(profile.estimated_blur_sigma)
    blur_sigma = (
        max(0.0, min(8.0, raw_blur)) * alpha if math.isfinite(raw_blur) else 0.0
    )
    if dr > 0.0:
        blur_sigma = max(
            0.0, min(8.0, blur_sigma + float(gen.uniform(-0.2, 0.35)) * dr)
        )
    if blur_sigma >= 0.35:
        k = max(3, int(round(blur_sigma * 3.0)) | 1)
        out = cv2.GaussianBlur(out, (k, k), blur_sigma)

    # 5. Sensor noise matching.
    raw_noise = float(profile.estimated_noise_sigma)
    noise_sigma = (
        max(0.0, min(20.0, raw_noise)) * alpha if math.isfinite(raw_noise) else 0.0
    )
    if dr > 0.0:
        noise_sigma = max(
            0.0, min(20.0, noise_sigma + float(gen.uniform(0.0, 3.0)) * dr)
        )
    if noise_sigma >= 0.8:
        noise = gen.normal(0.0, min(14.0, noise_sigma), size=out.shape).astype(
            np.float32
        )
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    if codec_prob > 0.0 and float(gen.random()) < codec_prob:
        out = apply_video_codec_artifacts(out, rng=gen)

    return out


_RADIAL_R2_CACHE: dict[tuple[int, int], np.ndarray] = {}
_BG_IMAGE_CACHE: dict[str, tuple[int, np.ndarray]] = {}
_BG_IMAGE_CACHE_MAX = 16


def _get_radial_r2_grid(h: int, w: int) -> np.ndarray:
    key = (int(h), int(w))
    cached = _RADIAL_R2_CACHE.get(key)
    if cached is not None:
        return cached
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ny = (yy - 0.5 * h) / max(1.0, 0.5 * h)
    nx = (xx - 0.5 * w) / max(1.0, 0.5 * w)
    r2 = (np.clip(nx * nx + ny * ny, 0.0, 2.0) / 2.0).astype(np.float32)
    if len(_RADIAL_R2_CACHE) >= 16:
        _RADIAL_R2_CACHE.pop(next(iter(_RADIAL_R2_CACHE)), None)
    _RADIAL_R2_CACHE[key] = r2
    return r2


def _read_cached_background_image(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    try:
        mtime_ns = int(path.stat().st_mtime_ns)
    except OSError:
        return None
    key = str(path.resolve())
    cached = _BG_IMAGE_CACHE.get(key)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if len(_BG_IMAGE_CACHE) >= _BG_IMAGE_CACHE_MAX:
        _BG_IMAGE_CACHE.pop(next(iter(_BG_IMAGE_CACHE)), None)
    _BG_IMAGE_CACHE[key] = (mtime_ns, img)
    return img


def load_reference_background(
    profile: Optional[VideoEnvironmentProfile],
) -> Optional[np.ndarray]:
    if profile is None or not profile.reference_background_path:
        return None
    return _read_cached_background_image(Path(profile.reference_background_path))


def load_reference_backgrounds(
    profile: Optional[VideoEnvironmentProfile],
) -> list[np.ndarray]:
    """Load all per-video reference backgrounds available in ``profile``."""
    if profile is None:
        return []
    candidates: list[str] = []
    for raw in list(profile.reference_backgrounds or []):
        if raw and raw not in candidates:
            candidates.append(str(raw))
    if (
        profile.reference_background_path
        and profile.reference_background_path not in candidates
    ):
        candidates.append(str(profile.reference_background_path))
    loaded: list[np.ndarray] = []
    for raw in candidates:
        p = Path(raw)
        if p.is_file():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None:
                loaded.append(img)
    return loaded


def select_video_photometry_profile(
    profile: Optional[VideoEnvironmentProfile],
    frame_index: int,
) -> tuple[Optional[VideoEnvironmentProfile], Optional[np.ndarray]]:
    """Select a per-video photometric profile & reference background for multi-video domain matching.

    When multiple user videos were sampled, cycling across each video's own
    photometric stats and clean median background avoids artificially blending
    unrelated recordings together.
    """
    if profile is None:
        return None, None
    per_vid = list(profile.per_video_profiles or [])
    if not per_vid:
        return profile, load_reference_background(profile)

    entry = per_vid[int(frame_index) % len(per_vid)]
    merged = profile.to_dict()
    for key in (
        "is_grayscale",
        "mean_luminance",
        "std_luminance",
        "mean_saturation",
        "lab_mean",
        "lab_std",
        "rgb_mean",
        "rgb_std",
        "sharpness_laplacian_var",
        "estimated_blur_sigma",
        "estimated_noise_sigma",
        "vignette_strength",
        "reference_background_path",
    ):
        if key in entry and entry[key] is not None:
            merged[key] = entry[key]
    sub_profile = VideoEnvironmentProfile.from_dict(merged)
    bg = load_reference_background(sub_profile)
    if bg is None:
        bg = load_reference_background(profile)
    return sub_profile, bg


def match_foreground_and_composite(
    sim_bgr: np.ndarray,
    foreground_mask: np.ndarray,
    background_bgr: np.ndarray,
    profile: Optional[VideoEnvironmentProfile],
    *,
    match_photometry: bool = True,
    strength: float = 0.75,
    domain_randomization: float = 0.25,
    feather_radius: int = 3,
    codec_artifact_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Match rendered 3D foreground to the real recording's optics before compositing onto real background.

    Unlike running global photometry after compositing (which double-blurs,
    double-noises, and double-vignettes an already-real background), this applies
    Lab color/contrast, IR desaturation, blur, and sensor noise strictly to the
    rendered 3D subject, composites it cleanly onto ``background_bgr`` with a soft
    contact shadow, and applies only light global exposure randomization if requested.
    """
    gen = rng if rng is not None else np.random.default_rng(0)
    fg_src = sim_bgr
    if match_photometry and profile is not None:
        # Match subject photometry/blur/noise without adding vignette to the foreground crop.
        fg_profile = VideoEnvironmentProfile.from_dict(profile.to_dict())
        fg_profile.vignette_strength = 0.0
        fg_src = apply_environment_photometry(
            sim_bgr,
            fg_profile,
            strength=strength,
            domain_randomization=domain_randomization,
            rng=gen,
        )

    composited = composite_foreground_onto_background(
        fg_src,
        foreground_mask,
        background_bgr,
        feather_radius=feather_radius,
        match_fg_lighting=True,
    )

    dr = float(np.clip(domain_randomization, 0.0, 1.0))
    if dr > 0.02:
        gain = float(1.0 + gen.uniform(-0.08 * dr, 0.08 * dr))
        bias = float(gen.uniform(-6.0 * dr, 6.0 * dr))
        composited = np.clip(
            composited.astype(np.float32) * gain + bias, 0.0, 255.0
        ).astype(np.uint8)
    codec_prob = (
        float(np.clip(codec_artifact_prob, 0.0, 1.0))
        if math.isfinite(float(codec_artifact_prob))
        else 0.0
    )
    if codec_prob > 0.0 and float(gen.random()) < codec_prob:
        composited = apply_video_codec_artifacts(composited, rng=gen)
    return composited
