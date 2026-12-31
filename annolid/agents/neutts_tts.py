"""NeuTTS (https://github.com/neuphonic/neutts) local TTS & voice-cloning backend.

Supports all official Neuphonic NeuTTS model families lazily without eager ML
or audio imports, with on-demand package auto-installation, 9-language automatic
detection, selectable built-in & downloadable sample voices, and ``.mtv`` /
``.pt`` voice caching.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from annolid.agents.neutts_catalog import (
    BACKBONE_SAMPLE_VOICES,
    DEFAULT_CODEC_REPO,
    DEFAULT_DEVICE,
    DEFAULT_EMOTION,
    DEFAULT_MODEL,
    DEFAULT_SPEAKER,
    EXPRESSIVE_EMOTIONS,
    EXPRESSIVE_SPEAKERS,
    EXPRESSIVE_VOICE_CATALOG,
    LANGUAGE_NAMES,
    MINI_DEFAULT_SPEAKERS,
    MINI_SUPPORTED_LANGUAGES,
    MINI_VOICE_CATALOG,
    NEUTTS_INSTALL_HINT,
    NEUTTS_REPO_URL,
    NEUTTS_SAMPLES_BASE_URL,
    SAMPLE_RATE,
    SUGGESTED_CODECS,
    SUGGESTED_DEVICES,
    SUGGESTED_MODELS,
    NeuTTSVoiceInfo,
    classify_model_family,
    default_speaker_for_language,
    detect_neutts_language,
    discover_installed_voices,
    get_available_codecs,
    get_available_devices,
    get_available_emotions,
    get_available_models,
    get_available_speakers,
    normalize_neutts_language,
    required_capability_for_model,
    resolve_neutts_language_and_speaker,
    speaker_language,
)
from annolid.utils.atomic_io import atomic_write_bytes, atomic_write_text
from annolid.utils.logger import logger

_MAX_REF_TEXT_BYTES = 64 * 1024
_MAX_SAMPLE_AUDIO_BYTES = 15 * 1024 * 1024
_MAX_MINI_CLONE_SECONDS = 18.0
_MAX_INTERNAL_PAUSE_SECONDS = 1.4
_COLLAPSED_PAUSE_SECONDS = 0.35
_SAMPLE_VOICE_IDS: frozenset[str] = frozenset(v.id for v in BACKBONE_SAMPLE_VOICES)

_MODEL_CACHE: Dict[Tuple[str, str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()

_VOICE_CACHE: Dict[Tuple[Any, ...], Any] = {}
_VOICE_LOCK = threading.Lock()

_ASR_CACHE: Dict[str, Tuple[Any, Any]] = {}
_ASR_LOCK = threading.Lock()

_GENERATION_LOCK = threading.Lock()
_LAST_ERROR_LOCAL = threading.local()


def _set_last_error(message: str) -> None:
    _LAST_ERROR_LOCAL.message = str(message or "").strip()


def get_last_neutts_error() -> str:
    """Return the most recent NeuTTS error message on the current thread."""
    return str(getattr(_LAST_ERROR_LOCAL, "message", "") or "").strip()


def clear_caches() -> None:
    """Clear cached NeuTTS model instances and encoded voice references."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()
    with _VOICE_LOCK:
        _VOICE_CACHE.clear()
    with _ASR_LOCK:
        _ASR_CACHE.clear()
    _set_last_error("")


def _neutts_voice_cache_dir() -> Path:
    from annolid.utils.tts_settings import settings_dir_path

    return settings_dir_path() / "neutts_voices"


def get_voice_catalog(
    model: str = DEFAULT_MODEL,
    *,
    language: str = "",
) -> List[NeuTTSVoiceInfo]:
    """Return selectable voices for ``model`` with local readiness metadata."""
    return discover_installed_voices(
        model=model,
        language=language,
        voice_cache_dir=_neutts_voice_cache_dir(),
    )


def is_neutts_installed(model: str = DEFAULT_MODEL) -> bool:
    """Return True if the required ``neutts`` runtime packages for ``model`` are importable."""
    has_pkg = (
        importlib.util.find_spec("neutts") is not None
        or importlib.util.find_spec("neuttsair") is not None
    )
    if not has_pkg:
        return False
    if required_capability_for_model(model) == "neutts_gguf":
        return importlib.util.find_spec("llama_cpp") is not None
    return True


def ensure_neutts_package(
    *,
    model: str = DEFAULT_MODEL,
    auto_install: bool = True,
    reason: str = "",
) -> bool:
    """Ensure the ``neutts`` package (and GGUF extra if needed) is installed."""
    if is_neutts_installed(model):
        return True
    if not auto_install:
        return False

    cap_name = required_capability_for_model(model)
    try:
        from annolid.infrastructure.capabilities import (
            RuntimeInstallCancelledError,
            check_capability,
            ensure_capability,
        )

        if check_capability(cap_name).available:
            return True
        ensure_capability(
            cap_name,
            reason=reason or f"NeuTTS ({model})",
            auto_install=True,
        )
        importlib.invalidate_caches()
        return is_neutts_installed(model) or check_capability(cap_name).available
    except RuntimeInstallCancelledError:
        logger.info("NeuTTS package installation was cancelled by the user.")
        return False
    except Exception as exc:
        logger.warning(
            "Unable to auto-install NeuTTS (%s). Install manually via '%s' (see %s): %s",
            cap_name,
            NEUTTS_INSTALL_HINT,
            NEUTTS_REPO_URL,
            exc,
        )
        return False


def _resolve_device(device: str) -> str:
    """Normalize device preference, honoring explicit ``'cpu'`` requests."""
    choice = str(device or DEFAULT_DEVICE).strip().lower() or DEFAULT_DEVICE
    if choice in {"cpu", "cuda", "mps"}:
        return choice
    if choice != "auto":
        return choice
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception as exc:
        logger.debug("Unable to probe torch accelerator for NeuTTS: %s", exc)
    return "cpu"


def _filter_supported_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter ``kwargs`` to parameters accepted by ``fn`` across NeuTTS versions."""
    if not kwargs:
        return {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {k: v for k, v in kwargs.items() if v is not None}

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in kwargs.items() if v is not None}

    return {k: v for k, v in kwargs.items() if k in params and v is not None}


def _read_bounded_text_file(path: Path) -> str:
    try:
        if not path.is_file():
            return ""
        raw = path.read_bytes()[:_MAX_REF_TEXT_BYTES]
        return raw.decode("utf-8", errors="replace").strip()
    except OSError as exc:
        logger.debug("Unable to read NeuTTS transcript file %s: %s", path, exc)
        return ""


def _transcript_cache_path(audio_path: Path) -> Path:
    try:
        resolved = audio_path.expanduser().resolve()
        mtime_ns = int(resolved.stat().st_mtime_ns)
    except OSError:
        resolved = audio_path
        mtime_ns = 0
    digest = hashlib.sha256(
        f"{resolved}|{mtime_ns}".encode("utf-8", errors="ignore")
    ).hexdigest()[:20]
    return _neutts_voice_cache_dir() / "transcripts" / f"{digest}.txt"


def lookup_cached_reference_transcript(ref_audio_path: str) -> str:
    """Return sidecar ``.txt`` or previously cached auto-transcript for ``ref_audio_path``."""
    raw = str(ref_audio_path or "").strip()
    if not raw:
        return ""
    try:
        audio_path = Path(raw).expanduser()
    except OSError:
        return ""
    sidecar = audio_path.with_suffix(".txt")
    if sidecar.is_file():
        txt = _read_bounded_text_file(sidecar)
        if txt:
            return txt
    cache_file = _transcript_cache_path(audio_path)
    if cache_file.is_file():
        return _read_bounded_text_file(cache_file)
    return ""


def _resolve_ref_text(ref_text: str, ref_audio_path: str) -> str:
    """Resolve reference transcript from inline text, a transcript file, sidecar ``.txt``, or cache."""
    text = str(ref_text or "").strip()
    if text:
        try:
            candidate = Path(text).expanduser()
            if candidate.suffix.lower() in {".txt", ".md"} and candidate.is_file():
                loaded = _read_bounded_text_file(candidate)
                if loaded:
                    return loaded
        except OSError:
            pass
        return text

    return lookup_cached_reference_transcript(ref_audio_path)


def _load_reference_audio_mono(audio_path: Path) -> Optional[Tuple[np.ndarray, int]]:
    """Decode a local audio file into contiguous mono float32 samples + sample rate."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
        if mono.size > 0 and int(sr) > 0:
            return mono, int(sr)
    except Exception as exc:
        logger.debug(
            "soundfile decode failed for NeuTTS reference %s: %s", audio_path, exc
        )

    try:
        import librosa  # type: ignore[import-not-found]

        mono, sr = librosa.load(str(audio_path), sr=None, mono=True)
        arr = np.ascontiguousarray(np.asarray(mono, dtype=np.float32).reshape(-1))
        if arr.size > 0 and int(sr) > 0:
            return arr, int(sr)
    except Exception as exc:
        logger.debug(
            "librosa decode failed for NeuTTS reference %s: %s", audio_path, exc
        )

    if audio_path.suffix.lower() == ".wav":
        try:
            import wave

            with wave.open(str(audio_path), "rb") as wf:
                sr = int(wf.getframerate())
                n_channels = int(wf.getnchannels())
                sampwidth = int(wf.getsampwidth())
                raw_bytes = wf.readframes(wf.getnframes())
            if sampwidth == 2 and raw_bytes and sr > 0:
                arr = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0
                if n_channels > 1:
                    arr = arr.reshape(-1, n_channels).mean(axis=1)
                return np.ascontiguousarray(arr, dtype=np.float32), sr
        except Exception as exc:
            logger.debug(
                "wave decode failed for NeuTTS reference %s: %s", audio_path, exc
            )
    return None


def _prepare_reference_audio_for_cloning(
    mono: np.ndarray,
    sample_rate: int,
    *,
    max_duration_s: Optional[float] = None,
) -> Tuple[np.ndarray, int, bool]:
    """Trim leading/trailing silence and collapse long pauses (>1.4s) for NeuTTS cloning.

    Returns ``(processed_mono, sample_rate, was_modified)``.
    """
    arr = np.ascontiguousarray(np.asarray(mono, dtype=np.float32).reshape(-1))
    sr = max(1, int(sample_rate))
    if arr.size == 0:
        return arr, sr, False

    win = max(1, int(round(sr * 0.025)))  # 25 ms windows
    n_win = arr.size // win
    if n_win < 4:
        return arr, sr, False

    frames = arr[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms <= 1e-6:
        return arr, sr, False

    thresh = max(0.004, peak_rms * 0.05)
    active = rms > thresh
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        return arr, sr, False

    pad_wins = 4  # 100 ms edge padding
    start_w = max(0, int(active_idx[0]) - pad_wins)
    end_w = min(n_win, int(active_idx[-1]) + pad_wins + 1)

    max_pause_wins = max(1, int(round(_MAX_INTERNAL_PAUSE_SECONDS / 0.025)))
    keep_pause_wins = max(1, int(round(_COLLAPSED_PAUSE_SECONDS / 0.025)))

    chunks: list[np.ndarray] = []
    modified = start_w > 0 or end_w < n_win
    w_idx = start_w
    while w_idx < end_w:
        if active[w_idx]:
            run_end = w_idx + 1
            while run_end < end_w and active[run_end]:
                run_end += 1
            chunks.append(arr[w_idx * win : run_end * win])
            w_idx = run_end
        else:
            run_end = w_idx + 1
            while run_end < end_w and not active[run_end]:
                run_end += 1
            gap_wins = run_end - w_idx
            if gap_wins > max_pause_wins:
                modified = True
                half = keep_pause_wins // 2
                chunks.append(arr[w_idx * win : (w_idx + half) * win])
                chunks.append(
                    arr[(run_end - (keep_pause_wins - half)) * win : run_end * win]
                )
            else:
                chunks.append(arr[w_idx * win : run_end * win])
            w_idx = run_end

    out = np.concatenate(chunks) if chunks else arr
    if max_duration_s is not None and max_duration_s > 0:
        max_samples = int(round(sr * float(max_duration_s)))
        if out.size > max_samples:
            out = out[:max_samples]
            modified = True

    return np.ascontiguousarray(out, dtype=np.float32), sr, modified


def _resample_to_16k(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000 or mono.size == 0:
        return np.ascontiguousarray(mono, dtype=np.float32)
    try:
        import librosa  # type: ignore[import-not-found]

        return np.ascontiguousarray(
            librosa.resample(mono, orig_sr=sample_rate, target_sr=16000),
            dtype=np.float32,
        )
    except Exception as exc:
        logger.debug("librosa 16k resample failed for NeuTTS reference: %s", exc)
    try:
        from scipy.signal import resample

        target_len = max(1, int(round(mono.size * 16000.0 / float(sample_rate))))
        return np.ascontiguousarray(resample(mono, target_len), dtype=np.float32)
    except Exception:
        # Pure-numpy linear interpolation fallback.
        target_len = max(1, int(round(mono.size * 16000.0 / float(sample_rate))))
        x_old = np.linspace(0.0, 1.0, mono.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        return np.ascontiguousarray(np.interp(x_new, x_old, mono), dtype=np.float32)


def _transcribe_with_transformers_whisper(
    mono_16k: np.ndarray,
    *,
    model_id: str = "openai/whisper-tiny",
) -> str:
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    with _ASR_LOCK:
        cached = _ASR_CACHE.get(model_id)
        if cached is None:
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id)
            model.eval()
            cached = (processor, model)
            _ASR_CACHE[model_id] = cached
        processor, model = cached

        inputs = processor(mono_16k, sampling_rate=16000, return_tensors="pt")
        gen_kwargs: Dict[str, Any] = {}
        if getattr(model, "generation_config", None) is not None:
            # Clear deprecated forced_decoder_ids if present so Whisper auto-detects language.
            if getattr(model.generation_config, "forced_decoder_ids", None) is not None:
                model.generation_config.forced_decoder_ids = None
        with torch.inference_mode():
            pred_ids = model.generate(inputs["input_features"], **gen_kwargs)
        decoded = processor.batch_decode(
            pred_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return str(decoded[0] if decoded else "").strip()


def transcribe_reference_audio(
    ref_audio_path: str,
    *,
    audio_samples: Optional[np.ndarray] = None,
    sample_rate: Optional[int] = None,
    use_cache: bool = True,
) -> str:
    """Automatically transcribe a voice-cloning reference audio clip locally.

    Tries (1) sidecar/cached transcript, (2) ``moonshine_onnx``, (3) ``faster_whisper``
    or ``whisper``, and (4) ``transformers`` ``openai/whisper-tiny`` (multilingual).
    Caches successful transcripts atomically under ``~/.annolid/neutts_voices/transcripts/``.
    """
    src = Path(str(ref_audio_path or "").strip()).expanduser()
    if not src.is_file():
        return ""

    if use_cache:
        cached = lookup_cached_reference_transcript(str(src))
        if cached:
            return cached

    # 1. moonshine_onnx (if installed)
    if importlib.util.find_spec("moonshine_onnx") is not None:
        try:
            from annolid.agents.speech_recognition import transcribe_audio

            out = transcribe_audio(str(src))
            text = (
                " ".join(out).strip()
                if isinstance(out, list)
                else str(out or "").strip()
            )
            if text:
                if use_cache:
                    cache_file = _transcript_cache_path(src)
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_text(cache_file, text + "\n")
                return text
        except Exception as exc:
            logger.debug("moonshine_onnx reference transcription failed: %s", exc)

    # 2. faster_whisper (if installed)
    if importlib.util.find_spec("faster_whisper") is not None:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            with _ASR_LOCK:
                fw = WhisperModel("tiny", device="cpu", compute_type="int8")
                segments, _info = fw.transcribe(str(src))
                text = " ".join(seg.text.strip() for seg in segments).strip()
            if text:
                if use_cache:
                    cache_file = _transcript_cache_path(src)
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_text(cache_file, text + "\n")
                return text
        except Exception as exc:
            logger.debug("faster_whisper reference transcription failed: %s", exc)

    # 3. transformers openai/whisper-tiny (already available when torch + transformers installed)
    if (
        importlib.util.find_spec("transformers") is not None
        and importlib.util.find_spec("torch") is not None
    ):
        try:
            if audio_samples is not None and sample_rate:
                mono, sr = np.asarray(audio_samples, dtype=np.float32), int(sample_rate)
            else:
                loaded = _load_reference_audio_mono(src)
                if loaded is None:
                    return ""
                mono, sr = loaded
            mono_16k = _resample_to_16k(mono, sr)
            text = _transcribe_with_transformers_whisper(mono_16k)
            if text:
                if use_cache:
                    cache_file = _transcript_cache_path(src)
                    cache_file.parent.mkdir(parents=True, exist_ok=True)
                    atomic_write_text(cache_file, text + "\n")
                return text
        except Exception as exc:
            logger.warning(
                "Auto-transcription of NeuTTS reference audio '%s' failed: %s",
                src.name,
                exc,
            )

    return ""


def _import_neutts_classes() -> Dict[str, Any]:
    """Lazily import NeuTTS classes from ``neutts`` (with legacy ``neuttsair`` fallback)."""
    classes: Dict[str, Any] = {}
    try:
        import neutts as neutts_mod  # type: ignore[import-not-found]

        for attr in ("NeuTTSMini", "NeuTTS2E", "NeuTTS", "NeuTTSAir"):
            cls = getattr(neutts_mod, attr, None)
            if cls is not None:
                classes[attr] = cls
    except ImportError:
        pass

    if "NeuTTS" not in classes and "NeuTTSAir" not in classes:
        try:
            from neuttsair.neutts import NeuTTSAir  # type: ignore[import-not-found]

            classes["NeuTTSAir"] = NeuTTSAir
        except ImportError:
            pass

    return classes


def _format_hf_auth_hint(exc: Exception, model: str) -> str:
    msg = str(exc or "")
    low = msg.lower()
    if any(
        token in low
        for token in (
            "gated",
            "401",
            "403",
            "unauthorized",
            "access to model",
            "hf_token",
        )
    ):
        return (
            f"NeuTTS model '{model}' requires Hugging Face access. "
            "Accept the model terms at https://huggingface.co/neuphonic and sign in "
            "with `hf auth login` or set `HF_TOKEN`."
        )
    return msg


def _load_model(
    *,
    model: str = DEFAULT_MODEL,
    codec_repo: str = DEFAULT_CODEC_REPO,
    device: str = DEFAULT_DEVICE,
    auto_install: bool = True,
) -> Tuple[Optional[Any], str]:
    """Lazily instantiate and cache the requested NeuTTS engine."""
    model_str = str(model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    family = classify_model_family(model_str)
    codec_str = str(codec_repo or DEFAULT_CODEC_REPO).strip() or DEFAULT_CODEC_REPO
    resolved_device = _resolve_device(device)
    cache_key = (
        family,
        model_str,
        codec_str if family == "backbone" else "",
        resolved_device,
    )

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached, family

        classes = _import_neutts_classes()
        if not classes and auto_install:
            if ensure_neutts_package(model=model_str, auto_install=True):
                classes = _import_neutts_classes()

        if not classes:
            msg = (
                f"NeuTTS is not installed. Install it via '{NEUTTS_INSTALL_HINT}' "
                f"(see {NEUTTS_REPO_URL})."
            )
            _set_last_error(msg)
            logger.warning(msg)
            return None, family

        try:
            if family == "mini":
                cls = classes.get("NeuTTSMini")
                if cls is None:
                    msg = (
                        "Installed neutts package does not expose NeuTTSMini; "
                        f"upgrade via '{NEUTTS_INSTALL_HINT}' or select a NeuTTS Air/Nano model."
                    )
                    _set_last_error(msg)
                    logger.warning(msg)
                    return None, family
                init_kwargs = _filter_supported_kwargs(
                    cls.__init__, {"telemetry": False}
                )
                instance = cls(**init_kwargs)
            elif family == "2e":
                cls = classes.get("NeuTTS2E")
                if cls is None:
                    msg = (
                        "Installed neutts package does not expose NeuTTS2E; "
                        f"upgrade via '{NEUTTS_INSTALL_HINT}'."
                    )
                    _set_last_error(msg)
                    logger.warning(msg)
                    return None, family
                raw_kwargs: Dict[str, Any] = {"telemetry": False}
                if "/" in model_str:
                    raw_kwargs["backbone_repo"] = model_str
                if resolved_device:
                    raw_kwargs["backbone_device"] = resolved_device
                init_kwargs = _filter_supported_kwargs(cls.__init__, raw_kwargs)
                instance = cls(**init_kwargs)
            else:
                cls = classes.get("NeuTTS") or classes.get("NeuTTSAir")
                if cls is None:
                    msg = (
                        "Installed neutts package does not expose NeuTTS/NeuTTSAir; "
                        f"install or upgrade via '{NEUTTS_INSTALL_HINT}'."
                    )
                    _set_last_error(msg)
                    logger.warning(msg)
                    return None, family
                raw_kwargs = {
                    "backbone_repo": model_str,
                    "backbone_device": resolved_device,
                    "codec_repo": codec_str,
                    "codec_device": resolved_device,
                }
                init_kwargs = _filter_supported_kwargs(cls.__init__, raw_kwargs)
                instance = cls(**init_kwargs)
        except Exception as exc:
            hint = _format_hf_auth_hint(exc, model_str)
            _set_last_error(f"Failed to initialize NeuTTS ({model_str}): {hint}")
            logger.warning("Failed to initialize NeuTTS (%s): %s", model_str, hint)
            return None, family

        _MODEL_CACHE[cache_key] = instance
        return instance, family


def download_backbone_sample_voice(
    voice_id: str,
    *,
    samples_dir: Optional[Path] = None,
    force: bool = False,
) -> Tuple[Path, str]:
    """Download an official Neuphonic sample voice ``(.wav + .txt)`` into the local cache."""
    clean_id = str(voice_id or "").strip().lower()
    if clean_id not in _SAMPLE_VOICE_IDS:
        raise ValueError(
            f"Unknown NeuTTS sample voice {voice_id!r}. "
            f"Available samples: {', '.join(sorted(_SAMPLE_VOICE_IDS))}."
        )

    dest_dir = (
        Path(samples_dir)
        if samples_dir is not None
        else (_neutts_voice_cache_dir() / "samples")
    )
    wav_path = dest_dir / f"{clean_id}.wav"
    txt_path = dest_dir / f"{clean_id}.txt"

    if not force and wav_path.is_file() and txt_path.is_file():
        return wav_path, _read_bounded_text_file(txt_path)

    from annolid.utils.safe_http import read_bounded, safe_urlopen

    wav_url = f"{NEUTTS_SAMPLES_BASE_URL}/{clean_id}.wav"
    txt_url = f"{NEUTTS_SAMPLES_BASE_URL}/{clean_id}.txt"

    with safe_urlopen(
        wav_url,
        timeout=30.0,
        allowed_schemes=("https",),
        allowed_hosts=("raw.githubusercontent.com",),
    ) as resp:
        wav_bytes = read_bounded(
            resp, _MAX_SAMPLE_AUDIO_BYTES, label=f"NeuTTS sample '{clean_id}.wav'"
        )
    if not wav_bytes:
        raise RuntimeError(f"Downloaded empty sample audio for '{clean_id}'.")

    with safe_urlopen(
        txt_url,
        timeout=20.0,
        allowed_schemes=("https",),
        allowed_hosts=("raw.githubusercontent.com",),
    ) as resp:
        txt_bytes = read_bounded(
            resp, _MAX_REF_TEXT_BYTES, label=f"NeuTTS transcript '{clean_id}.txt'"
        )
    transcript = txt_bytes.decode("utf-8", errors="replace").strip()

    dest_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(wav_path, wav_bytes)
    atomic_write_text(txt_path, transcript + "\n")
    return wav_path, transcript


def _maybe_ensure_mini_language_assets(tts: Any, lang: Optional[str]) -> None:
    """Invoke optional language asset downloaders (e.g. Japanese Open JTalk) when exposed."""
    if lang != "ja":
        return
    for method_name in ("download_japanese", "ensure_japanese", "setup_japanese"):
        fn = getattr(tts, method_name, None)
        if callable(fn):
            try:
                fn()
                return
            except Exception as exc:
                logger.debug("NeuTTS %s() skipped: %s", method_name, exc)


def download_neutts_voice(
    voice_id: str = "",
    *,
    model: str = DEFAULT_MODEL,
    language: str = "",
    codec_repo: str = DEFAULT_CODEC_REPO,
    device: str = DEFAULT_DEVICE,
    auto_install: bool = True,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Ensure ``neutts`` is installed and download/prepare the model and requested voice.

    Returns a structured status dictionary suitable for GUI, CLI, and Python callers.
    """

    def _emit(msg: str) -> None:
        if callable(progress_callback):
            progress_callback(msg)

    model_str = str(model or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    family = classify_model_family(model_str)
    lang_code = normalize_neutts_language(language) or (
        speaker_language(voice_id, model=model_str) or "en"
    )
    chosen_voice = str(voice_id or "").strip().lower()
    if chosen_voice == "auto":
        chosen_voice = ""

    if not is_neutts_installed(model_str):
        if not auto_install:
            raise RuntimeError(
                f"NeuTTS package is not installed. Install via '{NEUTTS_INSTALL_HINT}'."
            )
        _emit(
            f"Installing NeuTTS runtime package ({required_capability_for_model(model_str)})…"
        )
        if not ensure_neutts_package(
            model=model_str,
            auto_install=True,
            reason=f"NeuTTS ({model_str})",
        ):
            raise RuntimeError(
                f"Could not install NeuTTS automatically. Run `{NEUTTS_INSTALL_HINT}`."
            )

    ref_audio_path = ""
    ref_text = ""

    if family == "backbone":
        sample_id = chosen_voice or default_speaker_for_language(
            lang_code, model=model_str
        )
        if sample_id in _SAMPLE_VOICE_IDS:
            _emit(f"Downloading NeuTTS sample voice '{sample_id}'…")
            wav_path, transcript = download_backbone_sample_voice(sample_id)
            ref_audio_path = str(wav_path)
            ref_text = transcript
            chosen_voice = sample_id

    _emit(f"Downloading / preparing NeuTTS model '{model_str}'…")
    tts, family = _load_model(
        model=model_str,
        codec_repo=codec_repo,
        device=device,
        auto_install=False,
    )
    if tts is None:
        raise RuntimeError(
            f"NeuTTS model '{model_str}' failed to initialize. "
            "If this is a gated Hugging Face model, accept terms at "
            "https://huggingface.co/neuphonic and run `hf auth login`."
        )

    if family == "mini":
        if not chosen_voice:
            chosen_voice = default_speaker_for_language(lang_code, model=model_str)
        _maybe_ensure_mini_language_assets(tts, lang_code)
    elif family == "2e":
        if chosen_voice not in EXPRESSIVE_SPEAKERS:
            chosen_voice = EXPRESSIVE_SPEAKERS[0]
        lang_code = "en"
    elif ref_audio_path:
        _emit(f"Encoding reference voice '{Path(ref_audio_path).name}'…")
        _encode_backbone_reference(tts, model_id=id(tts), ref_audio_path=ref_audio_path)

    catalog = get_voice_catalog(model=model_str)
    ready_msg = f"NeuTTS ({model_str}) ready — voice '{chosen_voice or 'default'}' ({LANGUAGE_NAMES.get(lang_code, lang_code)})."
    _emit(ready_msg)
    return {
        "ok": True,
        "model": model_str,
        "family": family,
        "voice": chosen_voice,
        "language": lang_code,
        "ref_audio_path": ref_audio_path,
        "ref_text": ref_text,
        "available_voices": [v.to_dict() for v in catalog],
        "message": ready_msg,
    }


def _register_mini_voice(
    tts: Any,
    *,
    model_id: int,
    ref_audio_path: str,
    ref_text: str,
    lang: Optional[str],
    prepared_audio: Optional[Tuple[np.ndarray, int]] = None,
) -> Optional[str]:
    """Register (and cache as ``.mtv``) a custom cloned voice on ``NeuTTSMini``."""
    src = Path(ref_audio_path).expanduser()
    if not src.is_file():
        msg = f"NeuTTS reference voice file not found: {src}"
        _set_last_error(msg)
        logger.warning(msg)
        return None
    resolved = src.resolve()
    try:
        mtime_ns = int(resolved.stat().st_mtime_ns)
    except OSError:
        mtime_ns = 0

    transcript = _resolve_ref_text(ref_text, str(resolved))
    if not transcript and resolved.suffix.lower() != ".mtv":
        msg = (
            f"NeuTTS voice cloning requires the reference transcript for '{resolved.name}'. "
            f"Enter Ref text, add a sidecar '{resolved.with_suffix('.txt').name}', "
            "or click Auto-Transcribe."
        )
        _set_last_error(msg)
        logger.warning(msg)
        return None

    # Always use the reference recording's own language for voice creation so
    # cross-lingual cloning (e.g. Chinese voice speaking English) succeeds cleanly.
    if transcript:
        ref_lang, _conf = detect_neutts_language(transcript, fallback_lang=lang or "en")
    else:
        ref_lang = normalize_neutts_language(lang or "en") or "en"

    digest = hashlib.sha256(
        f"{resolved}|{mtime_ns}|{transcript}|{ref_lang}".encode(
            "utf-8", errors="ignore"
        )
    ).hexdigest()[:16]
    voice_name = f"annolid_clone_{digest}"
    cache_key = ("mini", model_id, voice_name)

    with _VOICE_LOCK:
        if cache_key in _VOICE_CACHE:
            return voice_name

        add_voice = getattr(tts, "add_voice", None)
        if not callable(add_voice):
            msg = "Installed NeuTTSMini instance does not support add_voice()."
            _set_last_error(msg)
            logger.warning(msg)
            return None

        if resolved.suffix.lower() == ".mtv":
            extra = _filter_supported_kwargs(add_voice, {"language": ref_lang})
            add_voice(voice_name, str(resolved), transcript, **extra)
        else:
            cache_dir = _neutts_voice_cache_dir()
            mtv_path = cache_dir / f"{voice_name}.mtv"
            if mtv_path.is_file():
                extra = _filter_supported_kwargs(add_voice, {"language": ref_lang})
                add_voice(voice_name, str(mtv_path), transcript, **extra)
            else:
                cache_dir.mkdir(parents=True, exist_ok=True)
                audio_input: Any = str(resolved)
                cleaned_pair: Optional[Tuple[np.ndarray, int]] = prepared_audio
                if cleaned_pair is not None:
                    audio_input = cleaned_pair
                elif resolved.suffix.lower() not in {".wav", ".flac", ".ogg"}:
                    decoded = _load_reference_audio_mono(resolved)
                    if decoded is not None:
                        c_mono, c_sr, _mod = _prepare_reference_audio_for_cloning(
                            decoded[0], decoded[1]
                        )
                        audio_input = (c_mono, c_sr)
                extra = _filter_supported_kwargs(
                    add_voice,
                    {"save_as": str(mtv_path), "language": ref_lang},
                )
                try:
                    add_voice(voice_name, audio_input, transcript, **extra)
                except ValueError as first_err:
                    # Retry once with silence-trimmed & pause-collapsed mono audio
                    # when NeuTTS rejects a clip for long pauses or non-standard format.
                    err_low = str(first_err).lower()
                    if isinstance(audio_input, str) and (
                        "pause" in err_low
                        or "long" in err_low
                        or "second" in err_low
                        or "short" in err_low
                    ):
                        decoded = _load_reference_audio_mono(resolved)
                        if decoded is not None:
                            c_mono, c_sr, was_mod = (
                                _prepare_reference_audio_for_cloning(
                                    decoded[0],
                                    decoded[1],
                                    max_duration_s=_MAX_MINI_CLONE_SECONDS,
                                )
                            )
                            if was_mod and c_mono.size > 0:
                                add_voice(
                                    voice_name, (c_mono, c_sr), transcript, **extra
                                )
                            else:
                                raise
                        else:
                            raise
                    else:
                        raise

        _VOICE_CACHE[cache_key] = voice_name
        return voice_name


def _encode_backbone_reference(
    tts: Any,
    *,
    model_id: int,
    ref_audio_path: str,
) -> Optional[Any]:
    """Encode a reference audio file or load pre-encoded ``.pt`` codes for NeuTTS Air/Nano."""
    src = Path(ref_audio_path).expanduser()
    if not src.is_file():
        logger.warning("NeuTTS reference voice file not found: %s", src)
        return None
    resolved = src.resolve()
    try:
        mtime_ns = int(resolved.stat().st_mtime_ns)
    except OSError:
        mtime_ns = 0

    cache_key = ("backbone", model_id, str(resolved), mtime_ns)
    with _VOICE_LOCK:
        if cache_key in _VOICE_CACHE:
            return _VOICE_CACHE[cache_key]

        if resolved.suffix.lower() == ".pt":
            from annolid.utils.safe_torch_load import safe_torch_load

            codes = safe_torch_load(resolved, map_location="cpu")
        else:
            encode_fn = getattr(tts, "encode_reference", None)
            if not callable(encode_fn):
                logger.warning(
                    "NeuTTS codec does not support encode_reference(); supply a pre-encoded .pt file "
                    "or use codec_repo='neuphonic/neucodec'."
                )
                return None
            codes = encode_fn(str(resolved))

        _VOICE_CACHE[cache_key] = codes
        return codes


def _to_mono_float32(audio: Any) -> np.ndarray:
    if audio is None:
        return np.zeros(0, dtype=np.float32)
    detach = getattr(audio, "detach", None)
    if callable(detach):
        audio = detach().cpu().numpy()
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr)


def _write_audio_output(
    output_path: str, samples: np.ndarray, sample_rate: int
) -> None:
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        sf.write(str(output_path), samples, int(sample_rate))
    except ImportError:
        from annolid.services.voice_service import write_wav_file

        write_wav_file(output_path, samples, int(sample_rate))


def text_to_speech(
    text: str,
    *,
    model: str = DEFAULT_MODEL,
    speaker: str = DEFAULT_SPEAKER,
    emotion: str = DEFAULT_EMOTION,
    ref_audio_path: str = "",
    ref_text: str = "",
    codec_repo: str = DEFAULT_CODEC_REPO,
    device: str = DEFAULT_DEVICE,
    lang: str = "en-us",
    auto_detect_language: bool = True,
    auto_install: bool = True,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    output_path: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, int]]:
    """Synthesize speech locally via Neuphonic NeuTTS.

    Automatically detects the utterance language (when ``auto_detect_language=True``),
    matches a native stock voice when appropriate, and auto-installs the ``neutts``
    package on demand when ``auto_install=True``.
    """
    from annolid.agents.pocket_tts import _clean_text_for_tts

    _set_last_error("")
    cleaned = _clean_text_for_tts(text)
    if not cleaned:
        return None

    family = classify_model_family(model)
    ref_audio = str(ref_audio_path or "").strip()
    emotion_val = str(emotion or DEFAULT_EMOTION).strip().lower() or DEFAULT_EMOTION

    resolved_lang, resolved_speaker, _was_detected = (
        resolve_neutts_language_and_speaker(
            cleaned,
            model=model,
            lang=lang,
            speaker=speaker,
            auto_detect_language=auto_detect_language,
            has_custom_ref=bool(ref_audio),
        )
    )

    # For Air/Nano backbones, allow selecting a cached/downloadable official sample voice by name.
    if (
        family == "backbone"
        and not ref_audio
        and resolved_speaker.lower() in _SAMPLE_VOICE_IDS
    ):
        sample_id = resolved_speaker.lower()
        sample_dir = _neutts_voice_cache_dir() / "samples"
        local_wav = sample_dir / f"{sample_id}.wav"
        local_txt = sample_dir / f"{sample_id}.txt"
        if local_wav.is_file() and local_txt.is_file():
            ref_audio = str(local_wav)
            if not str(ref_text or "").strip():
                ref_text = _read_bounded_text_file(local_txt)
        elif auto_install:
            try:
                wav_p, sample_txt = download_backbone_sample_voice(sample_id)
                ref_audio = str(wav_p)
                if not str(ref_text or "").strip():
                    ref_text = sample_txt
            except Exception as exc:
                logger.warning(
                    "Failed downloading NeuTTS sample voice '%s': %s", sample_id, exc
                )

    # Validate required reference inputs (and auto-transcribe missing Ref text)
    # before loading heavyweight model weights.
    resolved_transcript = ""
    prepared_mini_audio: Optional[Tuple[np.ndarray, int]] = None
    if family == "backbone":
        if not ref_audio:
            msg = (
                f"NeuTTS backbone model '{model}' requires a reference audio (.wav), "
                f"pre-encoded codes (.pt), or a sample voice ({', '.join(sorted(_SAMPLE_VOICE_IDS))})."
            )
            _set_last_error(msg)
            logger.warning(msg)
            return None
        src_path = Path(ref_audio).expanduser()
        if not src_path.is_file():
            msg = f"NeuTTS reference voice file not found: {ref_audio}"
            _set_last_error(msg)
            logger.warning(msg)
            return None
        resolved_transcript = _resolve_ref_text(ref_text, ref_audio)
        if not resolved_transcript and src_path.suffix.lower() != ".pt":
            resolved_transcript = transcribe_reference_audio(ref_audio)
        if not resolved_transcript:
            msg = (
                f"NeuTTS backbone model '{model}' requires the reference transcript "
                f"(enter Ref text or add a sidecar '{src_path.with_suffix('.txt').name}')."
            )
            _set_last_error(msg)
            logger.warning(msg)
            return None
    elif family == "mini" and ref_audio:
        src_path = Path(ref_audio).expanduser()
        if not src_path.is_file():
            msg = f"NeuTTS reference voice file not found: {src_path}"
            _set_last_error(msg)
            logger.warning(msg)
            return None
        resolved_transcript = _resolve_ref_text(ref_text, str(src_path))
        if not resolved_transcript and src_path.suffix.lower() != ".mtv":
            decoded = _load_reference_audio_mono(src_path)
            if decoded is not None:
                c_mono, c_sr, was_mod = _prepare_reference_audio_for_cloning(
                    decoded[0], decoded[1], max_duration_s=_MAX_MINI_CLONE_SECONDS
                )
                if was_mod:
                    prepared_mini_audio = (c_mono, c_sr)
                resolved_transcript = transcribe_reference_audio(
                    str(src_path),
                    audio_samples=c_mono,
                    sample_rate=c_sr,
                )
            else:
                resolved_transcript = transcribe_reference_audio(str(src_path))
        if not resolved_transcript and src_path.suffix.lower() != ".mtv":
            msg = (
                f"NeuTTS voice cloning requires the verbatim transcript of '{src_path.name}'. "
                f"Enter Ref text, add a sidecar '{src_path.with_suffix('.txt').name}', "
                "or click Auto-Transcribe."
            )
            _set_last_error(msg)
            logger.warning(msg)
            return None

    tts, family = _load_model(
        model=model,
        codec_repo=codec_repo,
        device=device,
        auto_install=auto_install,
    )
    if tts is None:
        return None

    try:
        with _GENERATION_LOCK:
            if family == "mini":
                _maybe_ensure_mini_language_assets(tts, resolved_lang)
                active_speaker = resolved_speaker or None
                if ref_audio:
                    cloned_name = _register_mini_voice(
                        tts,
                        model_id=id(tts),
                        ref_audio_path=ref_audio,
                        ref_text=resolved_transcript,
                        lang=resolved_lang,
                        prepared_audio=prepared_mini_audio,
                    )
                    if cloned_name is None:
                        return None
                    active_speaker = cloned_name
                infer_kwargs = _filter_supported_kwargs(
                    tts.infer,
                    {
                        "speaker": active_speaker,
                        "language": resolved_lang,
                        "temperature": temperature,
                        "top_k": top_k,
                    },
                )
                wav = tts.infer(cleaned, **infer_kwargs)
            elif family == "2e":
                chosen_speaker = resolved_speaker or EXPRESSIVE_SPEAKERS[0]
                infer_kwargs = _filter_supported_kwargs(
                    tts.infer,
                    {
                        "speaker": chosen_speaker,
                        "emotion": emotion_val,
                        "temperature": temperature,
                        "top_k": top_k,
                    },
                )
                wav = tts.infer(cleaned, **infer_kwargs)
            else:
                ref_codes = _encode_backbone_reference(
                    tts,
                    model_id=id(tts),
                    ref_audio_path=ref_audio,
                )
                if ref_codes is None:
                    return None
                infer_kwargs = _filter_supported_kwargs(
                    tts.infer,
                    {
                        "temperature": temperature,
                        "top_k": top_k,
                    },
                )
                wav = tts.infer(cleaned, ref_codes, resolved_transcript, **infer_kwargs)
    except Exception as exc:
        hint = _format_hf_auth_hint(exc, model)
        _set_last_error(hint)
        logger.warning("NeuTTS synthesis failed (%s): %s", model, hint)
        return None

    samples = _to_mono_float32(wav)
    if samples.size == 0:
        return None
    sample_rate = int(getattr(tts, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)

    if output_path:
        try:
            _write_audio_output(output_path, samples, sample_rate)
        except Exception as exc:
            logger.warning("Failed writing NeuTTS output WAV %s: %s", output_path, exc)

    return samples, sample_rate


def prewarm(
    *,
    model: str = DEFAULT_MODEL,
    ref_audio_path: str = "",
    ref_text: str = "",
    codec_repo: str = DEFAULT_CODEC_REPO,
    device: str = DEFAULT_DEVICE,
    lang: str = "en-us",
    auto_install: bool = False,
) -> bool:
    """Best-effort warmup to reduce time-to-first-audio for NeuTTS."""
    try:
        tts, family = _load_model(
            model=model,
            codec_repo=codec_repo,
            device=device,
            auto_install=auto_install,
        )
        if tts is None:
            return False
        ref_audio = str(ref_audio_path or "").strip()
        if ref_audio and Path(ref_audio).expanduser().is_file():
            if family == "mini":
                transcript = _resolve_ref_text(ref_text, ref_audio)
                if transcript or Path(ref_audio).suffix.lower() == ".mtv":
                    _register_mini_voice(
                        tts,
                        model_id=id(tts),
                        ref_audio_path=ref_audio,
                        ref_text=transcript,
                        lang=normalize_neutts_language(lang),
                    )
            elif family == "backbone":
                _encode_backbone_reference(
                    tts,
                    model_id=id(tts),
                    ref_audio_path=ref_audio,
                )
        return True
    except Exception as exc:
        logger.warning("NeuTTS prewarm failed: %s", exc)
        return False


__all__ = [
    "BACKBONE_SAMPLE_VOICES",
    "DEFAULT_CODEC_REPO",
    "DEFAULT_DEVICE",
    "DEFAULT_EMOTION",
    "DEFAULT_MODEL",
    "DEFAULT_SPEAKER",
    "EXPRESSIVE_EMOTIONS",
    "EXPRESSIVE_SPEAKERS",
    "EXPRESSIVE_VOICE_CATALOG",
    "LANGUAGE_NAMES",
    "MINI_DEFAULT_SPEAKERS",
    "MINI_SUPPORTED_LANGUAGES",
    "MINI_VOICE_CATALOG",
    "NEUTTS_INSTALL_HINT",
    "NEUTTS_REPO_URL",
    "NEUTTS_SAMPLES_BASE_URL",
    "SAMPLE_RATE",
    "SUGGESTED_CODECS",
    "SUGGESTED_DEVICES",
    "SUGGESTED_MODELS",
    "NeuTTSVoiceInfo",
    "classify_model_family",
    "clear_caches",
    "default_speaker_for_language",
    "detect_neutts_language",
    "discover_installed_voices",
    "download_backbone_sample_voice",
    "download_neutts_voice",
    "ensure_neutts_package",
    "get_available_codecs",
    "get_available_devices",
    "get_available_emotions",
    "get_available_models",
    "get_available_speakers",
    "get_last_neutts_error",
    "get_voice_catalog",
    "is_neutts_installed",
    "lookup_cached_reference_transcript",
    "normalize_neutts_language",
    "prewarm",
    "required_capability_for_model",
    "resolve_neutts_language_and_speaker",
    "speaker_language",
    "text_to_speech",
    "transcribe_reference_audio",
]
