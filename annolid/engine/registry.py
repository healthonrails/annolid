from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import logging
import pkgutil
import sys
from abc import ABC
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Type

logger = logging.getLogger(__name__)


class ModelPluginBase(ABC):
    """Base class for train/predict wrappers.

    Plugins must be import-light: avoid importing heavy optional deps at module import time.
    Prefer importing inside `train()` / `predict()`.
    """

    name: str
    description: str = ""
    required_capabilities: tuple[str, ...] = ()
    train_required_capabilities: tuple[str, ...] = ()
    predict_required_capabilities: tuple[str, ...] = ()
    train_help_sections: tuple[tuple[str, tuple[str, ...]], ...] = ()
    predict_help_sections: tuple[tuple[str, tuple[str, ...]], ...] = ()
    train_examples: tuple[str, ...] = ()
    predict_examples: tuple[str, ...] = ()

    def add_train_args(self, parser: argparse.ArgumentParser) -> None:
        raise NotImplementedError

    def add_predict_args(self, parser: argparse.ArgumentParser) -> None:
        raise NotImplementedError

    def train(self, args: argparse.Namespace) -> int:
        raise NotImplementedError

    def predict(self, args: argparse.Namespace) -> int:
        raise NotImplementedError

    def get_help_sections(self, mode: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
        label = str(mode or "").strip().lower()
        if label == "train":
            return tuple(self.train_help_sections)
        if label == "predict":
            return tuple(self.predict_help_sections)
        return ()

    def get_required_capabilities(self, mode: str) -> tuple[str, ...]:
        label = str(mode or "").strip().lower()
        mode_caps = (
            self.train_required_capabilities
            if label == "train"
            else self.predict_required_capabilities
            if label == "predict"
            else ()
        )
        seen: list[str] = []
        for item in (*self.required_capabilities, *mode_caps):
            key = str(item or "").strip()
            if key and key not in seen:
                seen.append(key)
        return tuple(seen)

    @classmethod
    def declared_capabilities(cls) -> tuple[str, ...]:
        seen: list[str] = []
        for item in (
            *cls.required_capabilities,
            *cls.train_required_capabilities,
            *cls.predict_required_capabilities,
        ):
            key = str(item or "").strip()
            if key and key not in seen:
                seen.append(key)
        return tuple(seen)

    @classmethod
    def supports_train(cls) -> bool:
        return (
            cls.add_train_args is not ModelPluginBase.add_train_args
            and cls.train is not ModelPluginBase.train
        )

    @classmethod
    def supports_predict(cls) -> bool:
        return (
            cls.add_predict_args is not ModelPluginBase.add_predict_args
            and cls.predict is not ModelPluginBase.predict
        )


@dataclass(frozen=True)
class ModelInfo:
    name: str
    description: str
    supports_train: bool
    supports_predict: bool
    required_capabilities: tuple[str, ...] = ()


_REGISTRY: Dict[str, Type[ModelPluginBase]] = {}
_BUILTINS_LOADED = False
_ENTRY_POINTS_LOADED = False
_LOAD_FAILURES: Dict[str, str] = {}
_ENTRY_POINT_GROUP = "annolid.model_plugins"


def register_model(plugin_cls: Type[ModelPluginBase]) -> Type[ModelPluginBase]:
    name = str(getattr(plugin_cls, "name", "") or "").strip()
    if not name:
        raise ValueError(f"Plugin {plugin_cls!r} must define a non-empty .name")
    if name in _REGISTRY and _REGISTRY[name] is not plugin_cls:
        raise ValueError(f"Duplicate model plugin name: {name!r}")
    _REGISTRY[name] = plugin_cls
    return plugin_cls


def _iter_builtin_modules() -> Iterable[str]:
    # Auto-discover `annolid.engine.models.*` modules.
    try:
        import annolid.engine.models as models_pkg
    except Exception:
        return []
    for mod in pkgutil.iter_modules(models_pkg.__path__, models_pkg.__name__ + "."):
        yield mod.name


def _iter_model_plugin_entry_points() -> Iterable[Any]:
    try:
        entry_points = importlib.metadata.entry_points()
    except Exception:
        return ()
    if hasattr(entry_points, "select"):
        return entry_points.select(group=_ENTRY_POINT_GROUP)
    group_items = getattr(entry_points, "get", lambda *_args, **_kwargs: ())(
        _ENTRY_POINT_GROUP, ()
    )
    return tuple(group_items)


def load_entry_point_models() -> List[str]:
    """Load third-party model plugins registered via Python entry points."""
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return []
    _ENTRY_POINTS_LOADED = True

    failed: List[str] = []
    for entry_point in _iter_model_plugin_entry_points():
        label = f"{_ENTRY_POINT_GROUP}:{getattr(entry_point, 'name', '<unknown>')}"
        try:
            loaded = entry_point.load()
            if not isinstance(loaded, type) or not issubclass(loaded, ModelPluginBase):
                raise TypeError(
                    "Entry point must resolve to a ModelPluginBase subclass"
                )
            register_model(loaded)
        except Exception as exc:
            failed.append(label)
            _LOAD_FAILURES[label] = f"{exc.__class__.__name__}: {exc}"
    return failed


def load_builtin_models() -> List[str]:
    """Import built-in plugin modules and return those that failed to import."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return []
    _BUILTINS_LOADED = True

    failed: List[str] = []
    for module_name in _iter_builtin_modules():
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failed.append(module_name)
            _LOAD_FAILURES[module_name] = f"{exc.__class__.__name__}: {exc}"
    return failed


def get_load_failures() -> Dict[str, str]:
    load_builtin_models()
    load_entry_point_models()
    return dict(_LOAD_FAILURES)


def list_models(*, load_builtins: bool = True) -> List[ModelInfo]:
    if load_builtins:
        load_builtin_models()
        load_entry_point_models()
    out: List[ModelInfo] = []
    for name, cls in sorted(_REGISTRY.items(), key=lambda kv: kv[0]):
        declared_fn = getattr(cls, "declared_capabilities", None)
        caps = tuple(declared_fn()) if callable(declared_fn) else ()
        out.append(
            ModelInfo(
                name=name,
                description=str(getattr(cls, "description", "") or ""),
                supports_train=bool(cls.supports_train()),
                supports_predict=bool(cls.supports_predict()),
                required_capabilities=caps,
            )
        )
    return out


def get_model(name: str, *, load_builtins: bool = True) -> ModelPluginBase:
    key = str(name or "").strip()
    if load_builtins and key not in _REGISTRY:
        # Fast path: import only the likely matching module for the requested
        # plugin name (e.g. "image-edit" -> "annolid.engine.models.image_edit")
        # so lightweight CLI subcommands avoid importing all heavy model stacks.
        candidate_module = key.replace("-", "_")
        if candidate_module:
            module_name = f"annolid.engine.models.{candidate_module}"
            try:
                importlib.import_module(module_name)
                if key not in _REGISTRY and module_name in sys.modules:
                    importlib.reload(sys.modules[module_name])
            except (
                AttributeError,
                ImportError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                # Fall back to global builtin import below.
                logger.debug(
                    "Fast-path import of %s failed; falling back to full model discovery",
                    module_name,
                    exc_info=True,
                )
    if load_builtins and key not in _REGISTRY:
        load_builtin_models()
        load_entry_point_models()
    if key not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys())) or "(none)"
        raise KeyError(f"Unknown model {key!r}. Available: {available}")
    return _REGISTRY[key]()
