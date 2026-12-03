import os
import os.path as osp
from pathlib import Path
import re

import yaml

from annolid.utils.atomic_io import atomic_write_text
from annolid.utils.logger import logger


here = osp.dirname(osp.abspath(__file__))

_CONFIG_PATH_SUFFIXES = (".yaml", ".yml", ".json", ".labelmerc")
_WIN_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _default_user_config_path() -> Path:
    return Path(osp.expanduser("~")) / ".labelmerc"


def _is_default_user_config_path(value) -> bool:
    if isinstance(value, os.PathLike):
        raw = os.fspath(value)
    elif isinstance(value, str):
        if not value.strip() or "\n" in value or "\r" in value:
            return False
        raw = value
    else:
        return False
    try:
        candidate = Path(raw).expanduser()
        default_path = _default_user_config_path()
        return (
            candidate == default_path or candidate.resolve() == default_path.resolve()
        )
    except OSError:
        return False


def _looks_like_filesystem_path(text: str) -> bool:
    """Return True when a single-line config string looks like a filesystem path."""
    if not text or "\n" in text or "\r" in text:
        return False
    stripped = text.strip()
    if not stripped:
        return False
    if (
        stripped.startswith(("/", "~/", "~\\", "./", "../", ".\\", "..\\", "\\\\"))
        or stripped == "~"
        or bool(_WIN_DRIVE_PATH_RE.match(stripped))
    ):
        return True
    lower = stripped.lower()
    has_sep = "/" in stripped or "\\" in stripped
    ends_with_cfg_suffix = (
        lower.endswith(_CONFIG_PATH_SUFFIXES) or Path(stripped).name == ".labelmerc"
    )
    if has_sep and ends_with_cfg_suffix:
        return True
    if not has_sep and ": " not in stripped and ends_with_cfg_suffix:
        return True
    return False


def update_dict(target_dict, new_dict, validate_item=None):
    for key, value in new_dict.items():
        if validate_item:
            validate_item(key, value)
        if key not in target_dict:
            logger.warning("Skipping unexpected key in config: {}".format(key))
            continue
        if isinstance(target_dict[key], dict) and isinstance(value, dict):
            update_dict(target_dict[key], value, validate_item=validate_item)
        else:
            target_dict[key] = value


def _normalize_legacy_top_level_keys(config_dict):
    """Handle legacy / deprecated config keys without emitting warnings.

    - ``keep_prev_brightness_contrast`` used to control both brightness and
      contrast retention; now we have two dedicated flags.  When present, we
      map its boolean value onto ``keep_prev_brightness`` and
      ``keep_prev_contrast`` if they are not already set.
    - ``custom_models`` was historically used for custom AI model weights,
      which are now stored via QSettings.  We simply drop this key to avoid
      spurious warnings while keeping newer storage as the source of truth.
    - ``reject_implausible_masks`` was briefly accepted as a top-level SAM3
      option. Move it into the ``sam3`` section.
    """
    if not isinstance(config_dict, dict):
        return config_dict

    cfg = dict(config_dict)

    # Backwards-compat: map combined flag onto the newer, separate keys.
    if "keep_prev_brightness_contrast" in cfg:
        legacy_value = cfg.pop("keep_prev_brightness_contrast")
        legacy_bool = bool(legacy_value)
        cfg.setdefault("keep_prev_brightness", legacy_bool)
        cfg.setdefault("keep_prev_contrast", legacy_bool)

    # Legacy custom model list (now handled via QSettings in the GUI).
    cfg.pop("custom_models", None)

    if "reject_implausible_masks" in cfg:
        reject_implausible_masks = cfg.pop("reject_implausible_masks")
        sam3_cfg = cfg.get("sam3")
        if not isinstance(sam3_cfg, dict):
            sam3_cfg = {}
        else:
            sam3_cfg = dict(sam3_cfg)
        sam3_cfg.setdefault("reject_implausible_masks", reject_implausible_masks)
        cfg["sam3"] = sam3_cfg

    return cfg


def _coerce_ai_default_if_unknown(config):
    """Ensure ``config['ai']['default']`` refers to a known AI model.

    Older configurations (or mismatched labelme versions) may reference a
    default model name that is not present in ``labelme.ai.MODELS``.  That
    causes noisy warnings like \"Default AI model is not found\" during startup.
    We silently fall back to a valid model name if available.
    """
    labelme_models = []
    registry_names = []
    try:
        from annolid.utils.annotation_compat import AI_MODELS as labelme_models
    except (ImportError, AttributeError, RuntimeError, OSError):
        # If model registry is unavailable, we cannot validate; keep config as-is.
        logger.debug(
            "Unable to load annotation_compat AI_MODELS for config validation",
            exc_info=True,
        )

    try:
        from annolid.gui.models_registry import MODEL_REGISTRY

        registry_names = [cfg.display_name for cfg in MODEL_REGISTRY]
    except Exception:
        registry_names = []

    if not isinstance(config, dict):
        return config

    ai_section = config.get("ai") or {}
    default_name = ai_section.get("default")
    if not default_name:
        return config

    available_names = {getattr(m, "name", str(m)) for m in labelme_models}
    available_names.update(registry_names)
    if default_name in available_names:
        return config

    # Prefer a stable, widely-available default; fall back to the first model.
    preferred_order = [
        "Cutie",
        "EfficientSam (speed)",
        "SegmentAnything (balanced)",
        "SegmentAnything (speed)",
    ]
    fallback_name = None
    for candidate in preferred_order:
        if candidate in available_names:
            fallback_name = candidate
            break

    if fallback_name is None and available_names:
        # Deterministic but arbitrary choice.
        fallback_name = sorted(available_names)[0]

    if fallback_name:
        ai_section["default"] = fallback_name
        config["ai"] = ai_section

    return config


def _migrate_ai_default(config, config_from_yaml=None, config_from_args=None):
    """Migrate legacy AI defaults to the new preferred default.

    If a user config file was created with the old default, update it in-memory
    so the GUI reflects the new default on launch. CLI overrides still win.
    """
    if not isinstance(config, dict):
        return config

    # Respect explicit CLI overrides.
    if isinstance(config_from_args, dict):
        ai_args = config_from_args.get("ai") or {}
        if isinstance(ai_args, dict) and ai_args.get("default"):
            return config

    legacy_defaults = {
        # Older releases shipped different defaults; migrate them to Cutie.
        "EfficientSam (speed)",
        "Sam2 (balanced)",
        "SAM2 (balanced)",
    }
    new_default = "Cutie"

    ai_section = config.get("ai") or {}
    current_default = ai_section.get("default")

    # Only migrate when the user config still has a legacy default value.
    if current_default in legacy_defaults:
        ai_section["default"] = new_default
        config["ai"] = ai_section
    return config


def _shortcut_tokens(value) -> set[str]:
    if not value:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {str(item).strip().lower() for item in value if str(item or "").strip()}
    token = str(value).strip().lower()
    return {token} if token else set()


def _migrate_conflicting_shortcuts(config, config_from_args=None):
    """De-conflict legacy ``toggle_auto_save`` when it collides with ``open_prev``.

    Older ``~/.labelmerc`` files mapped both ``open_prev`` and ``toggle_auto_save``
    to ``Ctrl+Shift+A``, causing Qt ambiguous-shortcut errors where neither fired.
    Unless ``shortcuts.toggle_auto_save`` was explicitly overridden via CLI/args,
    migrate the conflicting shortcut to ``Ctrl+Alt+S``.
    """
    if not isinstance(config, dict):
        return config

    if isinstance(config_from_args, dict):
        arg_shortcuts = config_from_args.get("shortcuts")
        if isinstance(arg_shortcuts, dict) and arg_shortcuts.get("toggle_auto_save"):
            return config

    shortcuts = config.get("shortcuts")
    if not isinstance(shortcuts, dict):
        return config

    prev_tokens = _shortcut_tokens(shortcuts.get("open_prev"))
    auto_tokens = _shortcut_tokens(shortcuts.get("toggle_auto_save"))
    if prev_tokens and auto_tokens and not prev_tokens.isdisjoint(auto_tokens):
        old_val = shortcuts.get("toggle_auto_save")
        shortcuts["toggle_auto_save"] = "Ctrl+Alt+S"
        config["shortcuts"] = shortcuts
        logger.info(
            "Migrated conflicting shortcut 'toggle_auto_save' from %r "
            "(conflicts with 'open_prev') to 'Ctrl+Alt+S'.",
            old_val,
        )
    return config


# -----------------------------------------------------------------------------


def get_default_config(*, save_user_config: bool = True):
    config_file = osp.join(here, "default_config.yaml")
    default_text = Path(config_file).read_text(encoding="utf-8")
    config = yaml.safe_load(default_text) or {}

    if save_user_config:
        # Save default config to ~/.labelmerc atomically on first run.
        user_config_file = osp.join(osp.expanduser("~"), ".labelmerc")
        if not osp.exists(user_config_file):
            try:
                atomic_write_text(user_config_file, default_text, encoding="utf-8")
            except Exception:
                logger.warning("Failed to save config: {}".format(user_config_file))

    return config


def validate_config_item(key, value):
    if key == "validate_label" and value not in [None, "exact"]:
        raise ValueError(
            "Unexpected value for config key 'validate_label': {}".format(value)
        )
    if key == "shape_color" and value not in [None, "auto", "manual"]:
        raise ValueError(
            "Unexpected value for config key 'shape_color': {}".format(value)
        )
    if key == "labels" and value is not None:
        if not isinstance(value, (list, tuple)):
            raise ValueError(
                "Expected list of labels for config key 'labels': {}".format(value)
            )
        try:
            has_duplicates = len(value) != len(set(value))
        except TypeError as exc:
            raise ValueError(
                "Invalid unhashable entries for config key 'labels': {}".format(value)
            ) from exc
        if has_duplicates:
            raise ValueError(
                "Duplicates are detected for config key 'labels': {}".format(value)
            )


def _load_yaml_config_source(config_file_or_yaml):
    """Load a YAML mapping from a file path, PathLike, or inline YAML string."""
    if isinstance(config_file_or_yaml, dict):
        return config_file_or_yaml

    if isinstance(config_file_or_yaml, os.PathLike):
        cfg_path = Path(config_file_or_yaml).expanduser()
        logger.info("Loading config file from: {}".format(cfg_path))
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if loaded is None:
            return {}
        if not isinstance(loaded, dict):
            raise ValueError(
                "Expected mapping in config file '{}', got {}".format(
                    cfg_path, type(loaded).__name__
                )
            )
        return loaded

    if isinstance(config_file_or_yaml, str):
        candidate_text = config_file_or_yaml.strip()
        if not candidate_text:
            return {}
        if "\n" not in config_file_or_yaml and "\r" not in config_file_or_yaml:
            candidate_path = Path(config_file_or_yaml).expanduser()
            try:
                is_file = candidate_path.is_file()
            except OSError:
                is_file = False
            if is_file:
                logger.info("Loading config file from: {}".format(candidate_path))
                loaded = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))
                if loaded is None:
                    return {}
                if not isinstance(loaded, dict):
                    raise ValueError(
                        "Expected mapping in config file '{}', got {}".format(
                            candidate_path, type(loaded).__name__
                        )
                    )
                return loaded
            if _looks_like_filesystem_path(config_file_or_yaml):
                try:
                    if candidate_path.is_dir():
                        raise IsADirectoryError(
                            "Expected config file, got directory: {}".format(
                                candidate_path
                            )
                        )
                except OSError:
                    pass
                raise FileNotFoundError(
                    "Config file not found: {}".format(candidate_path)
                )

        parsed = yaml.safe_load(config_file_or_yaml)
        if parsed is None:
            return {}
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, str):
            cfg_path = Path(parsed).expanduser()
            logger.info("Loading config file from: {}".format(cfg_path))
            with open(cfg_path, encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
            if loaded is None:
                return {}
            if not isinstance(loaded, dict):
                raise ValueError(
                    "Expected mapping in config file '{}', got {}".format(
                        cfg_path, type(loaded).__name__
                    )
                )
            return loaded
        raise ValueError(
            "Expected YAML mapping or config path, got {}".format(type(parsed).__name__)
        )

    parsed = yaml.safe_load(config_file_or_yaml)
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError(
            "Expected YAML mapping in config source, got {}".format(
                type(parsed).__name__
            )
        )
    return parsed


def get_config(
    config_file_or_yaml=None, config_from_args=None, *, save_user_config=None
):
    # 1. default config
    if save_user_config is None:
        save_user_config = config_file_or_yaml is None or _is_default_user_config_path(
            config_file_or_yaml
        )
    config = get_default_config(save_user_config=bool(save_user_config))
    config_from_yaml = None

    # 2. specified as file or yaml
    if config_file_or_yaml is not None:
        config_from_yaml = _load_yaml_config_source(config_file_or_yaml)
        config_from_yaml = _normalize_legacy_top_level_keys(config_from_yaml)
        update_dict(config, config_from_yaml, validate_item=validate_config_item)

    # 3. command line argument or specified config file
    if config_from_args is not None:
        # CLI shouldn't normally carry legacy keys, but normalize defensively.
        config_from_args = _normalize_legacy_top_level_keys(config_from_args)
        update_dict(config, config_from_args, validate_item=validate_config_item)

    config = _migrate_ai_default(config, config_from_yaml, config_from_args)
    config = _coerce_ai_default_if_unknown(config)
    config = _migrate_conflicting_shortcuts(config, config_from_args=config_from_args)
    return config
