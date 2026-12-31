from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Union
import zipfile

from annolid.agents.neutts_tts import (
    DEFAULT_CODEC_REPO as NEUTTS_DEFAULT_CODEC_REPO,
    DEFAULT_DEVICE as NEUTTS_DEFAULT_DEVICE,
    DEFAULT_EMOTION as NEUTTS_DEFAULT_EMOTION,
    DEFAULT_MODEL as NEUTTS_DEFAULT_MODEL,
)
from annolid.agents.pocket_tts import DEFAULT_VOICE as POCKET_DEFAULT_VOICE
from annolid.utils.atomic_io import atomic_write_bytes, atomic_write_json

_SETTINGS_DIR = Path.home() / ".annolid"
_SETTINGS_FILE = _SETTINGS_DIR / "tts_settings.json"
_INITIAL_SETTINGS_DIR = _SETTINGS_DIR
_INITIAL_SETTINGS_FILE = _SETTINGS_FILE

VOICE_BUNDLE_SCHEMA_VERSION = 1
_MAX_IMPORT_JSON_BYTES = 1 * 1024 * 1024
_MAX_IMPORT_PROMPT_BYTES = 50 * 1024 * 1024
_MAX_IMPORT_TOTAL_BYTES = 100 * 1024 * 1024
_ALLOWED_PROMPT_EXTENSIONS = frozenset(
    {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".mtv"}
)
_REMOTE_VOICE_PREFIXES = ("http://", "https://", "hf://", "ftp://")

_DEFAULT_SETTINGS: Dict[str, Any] = {
    "engine": "kokoro",
    "voice": "af_sarah",
    "speed": 1.0,
    "lang": "en-us",
    "pocket_voice": POCKET_DEFAULT_VOICE,
    "pocket_prompt_path": "",
    "pocket_speed": 1.0,
    "neutts_model": NEUTTS_DEFAULT_MODEL,
    "neutts_speaker": "",
    "neutts_emotion": NEUTTS_DEFAULT_EMOTION,
    "neutts_ref_audio_path": "",
    "neutts_ref_text": "",
    "neutts_codec_repo": NEUTTS_DEFAULT_CODEC_REPO,
    "neutts_device": NEUTTS_DEFAULT_DEVICE,
    "neutts_speed": 1.0,
    "neutts_auto_detect_language": True,
}

VOICE_SETTINGS_KEYS: tuple[str, ...] = tuple(_DEFAULT_SETTINGS.keys())
_PROMPT_PATH_KEYS: tuple[str, ...] = ("pocket_prompt_path", "neutts_ref_audio_path")


def _normalise_settings(settings: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in _DEFAULT_SETTINGS.items():
        settings.setdefault(key, value)
    return settings


def _slugify_profile_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("._-")
    return slug[:64] or "voice_profile"


def _sanitize_filename(name: str, *, default_stem: str = "prompt") -> str:
    base = Path(str(name or "").replace("\\", "/")).name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base).stem).strip("._-")
    suffix = Path(base).suffix.lower()
    if suffix not in _ALLOWED_PROMPT_EXTENSIONS:
        suffix = ".wav"
    return f"{stem[:48] or default_stem}{suffix}"


def _is_remote_voice_spec(value: str) -> bool:
    return str(value or "").strip().lower().startswith(_REMOTE_VOICE_PREFIXES)


def settings_dir_path() -> Path:
    """Return the Annolid settings directory, honoring runtime HOME and test overrides."""
    if _SETTINGS_DIR != _INITIAL_SETTINGS_DIR:
        return Path(_SETTINGS_DIR)
    if _SETTINGS_FILE != _INITIAL_SETTINGS_FILE:
        return Path(_SETTINGS_FILE).parent
    return Path.home() / ".annolid"


def settings_file_path() -> Path:
    """Return the path to Annolid's persisted TTS settings JSON file."""
    if _SETTINGS_FILE != _INITIAL_SETTINGS_FILE:
        return Path(_SETTINGS_FILE)
    if _SETTINGS_DIR != _INITIAL_SETTINGS_DIR:
        return Path(_SETTINGS_DIR) / "tts_settings.json"
    return Path.home() / ".annolid" / "tts_settings.json"


def voice_profiles_path() -> Path:
    """Return the path to the persisted named voice profiles store."""
    return settings_dir_path() / "voice_profiles.json"


def voice_prompts_dir() -> Path:
    """Return the directory used to store recorded and imported voice prompts."""
    return settings_dir_path() / "voice_prompts"


def load_tts_settings() -> Dict[str, Any]:
    """Load TTS settings from disk, falling back to defaults."""
    settings_path = settings_file_path()
    try:
        if not settings_path.exists():
            return deepcopy(_DEFAULT_SETTINGS)
        with settings_path.open("r", encoding="utf-8") as fh:
            persisted = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return deepcopy(_DEFAULT_SETTINGS)

    merged = deepcopy(_DEFAULT_SETTINGS)
    if isinstance(persisted, dict):
        merged.update(persisted)
    return _normalise_settings(merged)


def save_tts_settings(settings: Mapping[str, Any]) -> None:
    """Persist (and atomically merge) TTS settings to disk."""
    merged = load_tts_settings()
    if isinstance(settings, Mapping):
        merged.update(dict(settings))
    merged = _normalise_settings(merged)
    settings_path = settings_file_path()
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(settings_path, merged, indent=2)


def default_tts_settings() -> Dict[str, Any]:
    """Return a copy of the default TTS settings."""
    return deepcopy(_DEFAULT_SETTINGS)


def extract_voice_settings(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a clean normalized dict containing all canonical TTS settings keys."""
    merged = default_tts_settings()
    for key in VOICE_SETTINGS_KEYS:
        if key in raw and raw[key] is not None:
            merged[key] = raw[key]
    merged["engine"] = (
        str(merged.get("engine", "kokoro") or "kokoro").strip().lower() or "kokoro"
    )
    merged["voice"] = str(merged.get("voice", "af_sarah") or "af_sarah").strip()
    merged["lang"] = str(merged.get("lang", "en-us") or "en-us").strip()
    try:
        merged["speed"] = float(merged.get("speed", 1.0))
    except (TypeError, ValueError):
        merged["speed"] = 1.0
    merged["pocket_voice"] = (
        str(
            merged.get("pocket_voice", POCKET_DEFAULT_VOICE) or POCKET_DEFAULT_VOICE
        ).strip()
        or POCKET_DEFAULT_VOICE
    )
    merged["pocket_prompt_path"] = str(
        merged.get("pocket_prompt_path", "") or ""
    ).strip()
    try:
        merged["pocket_speed"] = float(merged.get("pocket_speed", 1.0))
    except (TypeError, ValueError):
        merged["pocket_speed"] = 1.0
    merged["neutts_model"] = (
        str(
            merged.get("neutts_model", NEUTTS_DEFAULT_MODEL) or NEUTTS_DEFAULT_MODEL
        ).strip()
        or NEUTTS_DEFAULT_MODEL
    )
    merged["neutts_speaker"] = str(merged.get("neutts_speaker", "") or "").strip()
    merged["neutts_emotion"] = (
        str(
            merged.get("neutts_emotion", NEUTTS_DEFAULT_EMOTION)
            or NEUTTS_DEFAULT_EMOTION
        )
        .strip()
        .lower()
        or NEUTTS_DEFAULT_EMOTION
    )
    merged["neutts_ref_audio_path"] = str(
        merged.get("neutts_ref_audio_path", "") or ""
    ).strip()
    merged["neutts_ref_text"] = str(merged.get("neutts_ref_text", "") or "").strip()
    merged["neutts_codec_repo"] = (
        str(
            merged.get("neutts_codec_repo", NEUTTS_DEFAULT_CODEC_REPO)
            or NEUTTS_DEFAULT_CODEC_REPO
        ).strip()
        or NEUTTS_DEFAULT_CODEC_REPO
    )
    merged["neutts_device"] = (
        str(merged.get("neutts_device", NEUTTS_DEFAULT_DEVICE) or NEUTTS_DEFAULT_DEVICE)
        .strip()
        .lower()
        or NEUTTS_DEFAULT_DEVICE
    )
    try:
        merged["neutts_speed"] = float(merged.get("neutts_speed", 1.0))
    except (TypeError, ValueError):
        merged["neutts_speed"] = 1.0
    merged["neutts_auto_detect_language"] = bool(
        merged.get("neutts_auto_detect_language", True)
    )
    return merged


def get_tts_settings_snapshot(
    overrides: Optional[Mapping[str, Any]] = None,
    *,
    profile: Optional[str] = None,
) -> Dict[str, Any]:
    """Return a normalized TTS settings snapshot shared by PDF, Chat, Web, Caption, and CLI.

    If ``profile`` is supplied, starts from that saved voice profile (raising ``KeyError``
    if it does not exist). Otherwise starts from the active persisted settings in
    ``~/.annolid/tts_settings.json``. Any keys in ``overrides`` take final precedence.
    """
    if profile:
        prof = get_voice_profile(profile)
        if prof is None:
            raise KeyError(f"Unknown voice profile: {profile!r}")
        base: Dict[str, Any] = dict(prof.get("settings") or {})
    else:
        base = load_tts_settings()

    if overrides:
        for key, value in overrides.items():
            if value is not None:
                base[key] = value
    return extract_voice_settings(base)


def validate_prompt_paths(settings: Mapping[str, Any]) -> List[str]:
    """Return human-readable warnings if configured local prompt files are missing."""
    warnings: List[str] = []
    engine = str(settings.get("engine", "auto") or "auto").strip().lower()
    if engine in {"pocket", "auto"}:
        pocket_prompt = str(settings.get("pocket_prompt_path", "") or "").strip()
        if (
            pocket_prompt
            and not _is_remote_voice_spec(pocket_prompt)
            and not Path(pocket_prompt).expanduser().is_file()
        ):
            warnings.append(
                f"Pocket prompt file not found ({pocket_prompt}); will fall back to "
                f"built-in voice '{settings.get('pocket_voice', POCKET_DEFAULT_VOICE)}'."
            )
    if engine in {"neutts", "auto"}:
        nt_ref = str(settings.get("neutts_ref_audio_path", "") or "").strip()
        if (
            nt_ref
            and not _is_remote_voice_spec(nt_ref)
            and not Path(nt_ref).expanduser().is_file()
        ):
            warnings.append(f"NeuTTS reference voice file not found ({nt_ref}).")
    return warnings


def describe_tts_settings(settings: Mapping[str, Any]) -> str:
    """Return a concise one-line human description of a TTS settings configuration."""
    snap = extract_voice_settings(settings)
    engine = str(snap["engine"]).lower()
    if engine == "pocket":
        prompt = str(snap["pocket_prompt_path"])
        if prompt:
            prompt_name = prompt if _is_remote_voice_spec(prompt) else Path(prompt).name
            source = f"prompt: {prompt_name}"
        else:
            source = f"voice: {snap['pocket_voice']}"
        return f"Pocket (Kyutai) · {source} · {snap['pocket_speed']:.2f}×"
    if engine == "kokoro":
        return f"Kokoro · {snap['voice']} ({snap['lang']}) · {snap['speed']:.2f}×"
    if engine == "neutts":
        model = str(snap["neutts_model"])
        ref_audio = str(snap["neutts_ref_audio_path"])
        speaker = str(snap["neutts_speaker"])
        if ref_audio:
            source = f"clone: {Path(ref_audio).name}"
        elif speaker:
            source = f"speaker: {speaker}"
        else:
            source = "auto voice"
        lang_tag = (
            "auto-lang"
            if bool(snap.get("neutts_auto_detect_language", True))
            else str(snap["lang"])
        )
        return f"NeuTTS ({model}) · {source} ({lang_tag}) · {snap['neutts_speed']:.2f}×"
    if engine == "gtts":
        return f"gTTS · {snap['lang']}"
    return f"Auto · Kokoro ({snap['voice']}) → Pocket ({snap['pocket_voice']}) → NeuTTS ({snap['neutts_model']})"


# ---------------------------------------------------------------------------
# Named Voice Profiles & Portable Sharing Bundles
# ---------------------------------------------------------------------------


def _load_profiles_doc() -> Dict[str, Any]:
    path = voice_profiles_path()
    try:
        if not path.exists():
            return {"schema_version": VOICE_BUNDLE_SCHEMA_VERSION, "profiles": {}}
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"schema_version": VOICE_BUNDLE_SCHEMA_VERSION, "profiles": {}}
    if not isinstance(data, dict):
        return {"schema_version": VOICE_BUNDLE_SCHEMA_VERSION, "profiles": {}}
    profiles = data.get("profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    return {
        "schema_version": int(
            data.get("schema_version", VOICE_BUNDLE_SCHEMA_VERSION)
            or VOICE_BUNDLE_SCHEMA_VERSION
        ),
        "profiles": profiles,
    }


def _save_profiles_doc(doc: Mapping[str, Any]) -> None:
    path = voice_profiles_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, dict(doc), indent=2)


def list_voice_profiles() -> Dict[str, Dict[str, Any]]:
    """Return all saved named voice profiles sorted by name."""
    doc = _load_profiles_doc()
    raw_profiles = doc.get("profiles") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for name in sorted(raw_profiles.keys(), key=lambda s: str(s).lower()):
        entry = raw_profiles[name]
        if not isinstance(entry, Mapping):
            continue
        settings_raw = entry.get("settings")
        if not isinstance(settings_raw, Mapping):
            continue
        out[str(name)] = {
            "name": str(name),
            "description": str(entry.get("description", "") or "").strip(),
            "updated_at": str(entry.get("updated_at", "") or "").strip(),
            "settings": extract_voice_settings(settings_raw),
        }
    return out


def get_voice_profile(name: str) -> Optional[Dict[str, Any]]:
    """Fetch a single saved voice profile by exact name (case-insensitive fallback)."""
    key = str(name or "").strip()
    if not key:
        return None
    profiles = list_voice_profiles()
    if key in profiles:
        return deepcopy(profiles[key])
    low = key.lower()
    for prof_name, entry in profiles.items():
        if prof_name.lower() == low:
            return deepcopy(entry)
    return None


def save_voice_profile(
    name: str,
    settings: Optional[Mapping[str, Any]] = None,
    *,
    description: str = "",
) -> Dict[str, Any]:
    """Save or update a named voice profile in ``~/.annolid/voice_profiles.json``."""
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Voice profile name must not be empty.")
    resolved = extract_voice_settings(
        settings if settings is not None else load_tts_settings()
    )
    entry = {
        "name": clean_name,
        "description": str(description or "").strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": resolved,
    }
    doc = _load_profiles_doc()
    profiles = dict(doc.get("profiles") or {})
    profiles[clean_name] = entry
    doc["profiles"] = profiles
    _save_profiles_doc(doc)
    return deepcopy(entry)


def delete_voice_profile(name: str) -> bool:
    """Delete a saved named voice profile. Returns True if removed."""
    key = str(name or "").strip()
    if not key:
        return False
    doc = _load_profiles_doc()
    profiles = dict(doc.get("profiles") or {})
    if key not in profiles:
        return False
    del profiles[key]
    doc["profiles"] = profiles
    _save_profiles_doc(doc)
    return True


def apply_voice_profile(name: str) -> Dict[str, Any]:
    """Activate a saved voice profile as Annolid's current TTS settings."""
    prof = get_voice_profile(name)
    if prof is None:
        raise KeyError(f"Unknown voice profile: {name!r}")
    settings = dict(prof["settings"])
    settings["active_profile"] = prof["name"]
    save_tts_settings(settings)
    return extract_voice_settings(settings)


def export_voice_profile_bundle(
    profile_or_settings: Union[str, Mapping[str, Any]],
    output_path: Union[str, Path],
    *,
    name: str = "",
    description: str = "",
    include_prompt_audio: bool = True,
) -> Path:
    """Export a shareable voice profile as a portable ``.zip`` bundle or ``.json`` file.

    When exporting to ``.zip`` with ``include_prompt_audio=True`` (recommended), any
    existing local voice prompt audio file (e.g. Pocket WAV or NeuTTS WAV/MTV)
    is copied into ``prompts/`` inside the archive and referenced via a portable
    relative path so zero machine-local paths are leaked.
    """
    if isinstance(profile_or_settings, str):
        prof = get_voice_profile(profile_or_settings)
        if prof is None:
            raise KeyError(f"Unknown voice profile: {profile_or_settings!r}")
        prof_name = name.strip() or prof["name"]
        prof_desc = description.strip() or prof.get("description", "")
        raw_settings = dict(prof["settings"])
    else:
        prof_name = name.strip() or "shared_voice"
        prof_desc = description.strip()
        raw_settings = extract_voice_settings(profile_or_settings)

    portable_settings = extract_voice_settings(raw_settings)
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    as_zip = target.suffix.lower() == ".zip"

    bundled_prompts: list[tuple[str, Path]] = []
    for key in _PROMPT_PATH_KEYS:
        val = str(portable_settings.get(key, "") or "").strip()
        if not val or _is_remote_voice_spec(val):
            continue
        src = Path(val).expanduser()
        if (
            as_zip
            and include_prompt_audio
            and src.is_file()
            and src.suffix.lower() in _ALLOWED_PROMPT_EXTENSIONS
        ):
            rel_name = f"prompts/{key}_{_sanitize_filename(src.name, default_stem=key)}"
            bundled_prompts.append((rel_name, src))
            portable_settings[key] = rel_name
        else:
            # Never leak machine-local absolute paths or non-audio files into shared bundles.
            portable_settings[key] = ""

    payload = {
        "schema_version": VOICE_BUNDLE_SCHEMA_VERSION,
        "format": "annolid_voice_profile",
        "name": prof_name,
        "description": prof_desc,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": portable_settings,
        "bundled_prompts": [rel for rel, _ in bundled_prompts],
    }

    if not as_zip:
        atomic_write_json(target, payload, indent=2)
        return target

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            with zipfile.ZipFile(fh, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(
                    "voice_profile.json",
                    json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                )
                for rel_name, src_path in bundled_prompts:
                    zf.write(src_path, arcname=rel_name)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def _validate_safe_zip_member(
    info: zipfile.ZipInfo, *, max_bytes: int
) -> PurePosixPath:
    """Reject traversal, absolute paths, symlinks, and oversized zip members."""
    mode = (info.external_attr >> 16) & 0o170000
    if stat.S_ISLNK(mode):
        raise ValueError(f"Refusing symlink member in voice bundle: {info.filename!r}")
    if info.file_size > max_bytes:
        raise ValueError(
            f"Voice bundle member {info.filename!r} exceeds size limit ({info.file_size} > {max_bytes} bytes)."
        )
    raw = str(info.filename or "").replace("\\", "/")
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"Refusing absolute path in voice bundle: {info.filename!r}")
    rel = PurePosixPath(raw)
    if any(part in ("..", "") for part in rel.parts):
        raise ValueError(f"Refusing unsafe path in voice bundle: {info.filename!r}")
    return rel


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_bytes: int,
    remaining_total: int,
) -> bytes:
    """Stream-read a zip member enforcing actual uncompressed per-member and total caps."""
    chunks: list[bytes] = []
    read_so_far = 0
    effective_cap = min(int(max_bytes), int(remaining_total))
    with zf.open(info, "r") as stream:
        while True:
            chunk = stream.read(64 * 1024)
            if not chunk:
                break
            read_so_far += len(chunk)
            if read_so_far > effective_cap:
                raise ValueError(
                    f"Voice bundle member {info.filename!r} exceeds size limit "
                    f"({read_so_far} > {effective_cap} bytes)."
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _profile_prompt_subdir_name(profile_name: str) -> str:
    slug = _slugify_profile_name(profile_name)
    digest = hashlib.sha256(profile_name.strip().lower().encode("utf-8")).hexdigest()[
        :8
    ]
    return f"{slug}_{digest}"


def import_voice_profile_bundle(
    bundle_path: Union[str, Path],
    *,
    profile_name: Optional[str] = None,
    activate: bool = False,
) -> Dict[str, Any]:
    """Import a shared ``.zip`` or ``.json`` voice profile bundle into Annolid.

    Safely validates archive members against path traversal, symlinks, and excessive
    uncompressed size, extracts any bundled prompt audio files into
    ``~/.annolid/voice_prompts/<profile_slug>/``, saves the profile, and optionally
    activates it as Annolid's active TTS configuration.
    """
    src = Path(bundle_path).expanduser()
    if not src.is_file():
        raise FileNotFoundError(f"Voice profile bundle not found: {src}")

    extracted_prompts: Dict[str, Path] = {}
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, mode="r") as zf:
            infos = {info.filename: info for info in zf.infolist()}
            if "voice_profile.json" not in infos:
                raise ValueError(
                    "Voice bundle archive is missing 'voice_profile.json'."
                )
            remaining_total = _MAX_IMPORT_TOTAL_BYTES
            meta_info = infos["voice_profile.json"]
            _validate_safe_zip_member(meta_info, max_bytes=_MAX_IMPORT_JSON_BYTES)
            meta_bytes = _read_zip_member_bounded(
                zf,
                meta_info,
                max_bytes=_MAX_IMPORT_JSON_BYTES,
                remaining_total=remaining_total,
            )
            remaining_total -= len(meta_bytes)
            payload = json.loads(meta_bytes.decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(
                payload.get("settings"), dict
            ):
                raise ValueError("Invalid voice_profile.json payload in bundle.")

            final_name = (
                str(profile_name or "").strip()
                or str(payload.get("name", "") or "").strip()
                or src.stem
            )
            dest_prompt_dir = voice_prompts_dir() / _profile_prompt_subdir_name(
                final_name
            )

            # Validate and buffer all members before writing anything to disk.
            staged_prompts: list[tuple[str, Path, bytes]] = []
            dest_root_resolved = dest_prompt_dir.resolve()
            for info in zf.infolist():
                if info.is_dir() or info.filename == "voice_profile.json":
                    continue
                rel = _validate_safe_zip_member(
                    info, max_bytes=_MAX_IMPORT_PROMPT_BYTES
                )
                if len(rel.parts) != 2 or rel.parts[0] != "prompts":
                    continue
                safe_fname = _sanitize_filename(rel.name)
                if Path(rel.name).suffix.lower() not in _ALLOWED_PROMPT_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported audio prompt extension in bundle: {info.filename!r}"
                    )
                dest_file = (dest_root_resolved / safe_fname).resolve()
                if dest_root_resolved not in dest_file.parents:
                    raise ValueError(
                        f"Refusing unsafe prompt extraction target: {dest_file}"
                    )
                prompt_bytes = _read_zip_member_bounded(
                    zf,
                    info,
                    max_bytes=_MAX_IMPORT_PROMPT_BYTES,
                    remaining_total=remaining_total,
                )
                remaining_total -= len(prompt_bytes)
                staged_prompts.append((str(rel), dest_file, prompt_bytes))

            if staged_prompts:
                dest_prompt_dir.mkdir(parents=True, exist_ok=True)
                for rel_str, dest_file, prompt_bytes in staged_prompts:
                    atomic_write_bytes(dest_file, prompt_bytes)
                    extracted_prompts[rel_str] = dest_file
    else:
        if src.stat().st_size > _MAX_IMPORT_JSON_BYTES:
            raise ValueError("Voice profile JSON exceeds 1 MB safety limit.")
        payload = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Invalid voice profile JSON file.")
        if "settings" not in payload and any(k in payload for k in VOICE_SETTINGS_KEYS):
            payload = {"name": src.stem, "description": "", "settings": payload}
        if not isinstance(payload.get("settings"), dict):
            raise ValueError("Voice profile JSON is missing a 'settings' object.")
        final_name = (
            str(profile_name or "").strip()
            or str(payload.get("name", "") or "").strip()
            or src.stem
        )

    settings = extract_voice_settings(payload["settings"])
    for key in _PROMPT_PATH_KEYS:
        val = str(settings.get(key, "") or "").strip()
        if not val or _is_remote_voice_spec(val):
            continue
        norm_key = val.replace("\\", "/")
        if norm_key in extracted_prompts:
            settings[key] = str(extracted_prompts[norm_key])
        else:
            # Never accept arbitrary host filesystem paths from untrusted imported bundles.
            settings[key] = ""

    saved = save_voice_profile(
        final_name,
        settings,
        description=str(payload.get("description", "") or "").strip(),
    )
    if activate:
        apply_voice_profile(saved["name"])
    return saved
