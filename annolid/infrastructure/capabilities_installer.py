"""Hardware probing, install planning, and streaming runtime installers for Annolid capabilities."""

from __future__ import annotations

import functools
import importlib
from importlib import metadata as importlib_metadata
import logging
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import site
import subprocess
import sys
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Mapping

if TYPE_CHECKING:
    from annolid.infrastructure.capabilities import (
        CapabilityStatus,
        OutputCallback,
        RuntimeDependency,
        SpecFinder,
    )

__all__ = [
    "_build_smart_install_plan",
    "_execute_frozen_user_runtime_install",
    "_find_matching_host_python",
    "_find_uv_binary",
    "_frozen_bundled_constraints",
    "_guard_installable",
    "_install_command",
    "_installed_pyside6_version",
    "_pin_abi_sensitive_specs",
    "_probe_nvidia_smi",
    "_run_streaming_command",
    "activate_user_runtime_site",
    "can_install_in_frozen_user_runtime",
    "detect_accelerator_summary",
    "install_capability_stream",
    "install_profile_stream",
]

logger = logging.getLogger(__name__)

_STDLIB_SHUTIL = shutil
_STDLIB_SUBPROCESS = subprocess
_STDLIB_IMPORTLIB_METADATA = importlib_metadata


class _NamespaceProxy:
    """Read-only attribute view over a registered module namespace dict."""

    def __init__(self, namespace: Mapping[str, Any]) -> None:
        self._namespace = namespace

    def __getattr__(self, name: str) -> Any:
        try:
            return self._namespace[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __dir__(self) -> list[str]:
        return sorted(self._namespace.keys())

    def __repr__(self) -> str:
        mod_name = self._namespace.get("__name__", "<namespace>")
        return f"<_NamespaceProxy {mod_name!r}>"


_capabilities_proxy: _NamespaceProxy | None = None


def _register_capabilities_namespace(
    namespace: Mapping[str, Any] | None,
) -> None:
    """Register the parent capabilities module namespace for lookup."""
    global _capabilities_proxy
    _capabilities_proxy = _NamespaceProxy(namespace) if namespace is not None else None


def _capabilities_module(*, load: bool = True) -> Any:
    if _capabilities_proxy is not None:
        return _capabilities_proxy
    if load:
        return importlib.import_module("annolid.infrastructure.capabilities")
    return None


def _resolve_shutil() -> Any:
    if shutil is not _STDLIB_SHUTIL:
        return shutil
    mod = _capabilities_module(load=False)
    if mod is not None and hasattr(mod, "shutil"):
        return mod.shutil
    return shutil


def _resolve_subprocess() -> Any:
    if subprocess is not _STDLIB_SUBPROCESS:
        return subprocess
    mod = _capabilities_module(load=False)
    if mod is not None and hasattr(mod, "subprocess"):
        return mod.subprocess
    return subprocess


def _resolve_importlib_metadata() -> Any:
    if importlib_metadata is not _STDLIB_IMPORTLIB_METADATA:
        return importlib_metadata
    mod = _capabilities_module(load=False)
    if mod is not None and hasattr(mod, "importlib_metadata"):
        return mod.importlib_metadata
    return importlib_metadata


def _resolve_hook(name: str, local_fn: Any, orig_fn: Any) -> Any:
    """Prefer a local monkeypatch on this module, else any monkeypatch on capabilities."""
    if local_fn is not orig_fn:
        return local_fn
    mod = _capabilities_module(load=False)
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return local_fn


@functools.lru_cache(maxsize=1)
def _probe_nvidia_smi() -> tuple[bool, str | None, bool, str | None]:
    shutil_mod = _resolve_shutil()
    subprocess_mod = _resolve_subprocess()
    nvidia_smi = shutil_mod.which("nvidia-smi")
    if not nvidia_smi:
        return (False, None, False, None)
    try:
        listed = subprocess_mod.run(
            [nvidia_smi, "-L"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        gpu_line = (
            next(
                (
                    line.strip()
                    for line in (listed.stdout or "").splitlines()
                    if line.strip()
                ),
                "",
            )
            if listed.returncode == 0
            else ""
        )
        if not gpu_line:
            return (False, None, False, None)

        header = subprocess_mod.run(
            [nvidia_smi],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.5,
        )
        match = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", header.stdout or "")
        cuda_version = match.group(1) if match else None
        cuda_major = int(cuda_version.split(".", 1)[0]) if cuda_version else 0
        return (True, cuda_version, cuda_major >= 12, gpu_line)
    except Exception as exc:
        logger.debug("nvidia-smi probe failed: %s", exc)
        return (False, None, False, None)


def activate_user_runtime_site(site_dir: Path | None = None) -> Path | None:
    """Attach the user-space runtime site-packages at the end of ``sys.path``.

    Keeping ``site_dir`` after bundled paths guarantees frozen core libraries
    (``annolid``, ``numpy``, ``cv2``, ``PySide6-Essentials``) are never shadowed,
    while extending ``PySide6.__path__`` so ``PySide6-Addons`` and
    ``PySide6-WebEngine`` modules resolve.
    """
    caps = _capabilities_module(load=True)
    if not caps.frozen_user_runtime_enabled():
        return None
    target = (site_dir or caps.user_runtime_site_dir()).expanduser()
    if not target.is_dir():
        return None
    resolved_str = str(target.resolve())
    if resolved_str not in sys.path and str(target) not in sys.path:
        site.addsitedir(resolved_str)
    if "PySide6" in sys.modules:
        pyside_addon_dir = target / "PySide6"
        if pyside_addon_dir.is_dir():
            pyside_mod = sys.modules["PySide6"]
            mod_path = getattr(pyside_mod, "__path__", None)
            addon_str = str(pyside_addon_dir.resolve())
            if isinstance(mod_path, list) and addon_str not in mod_path:
                mod_path.append(addon_str)
            try:
                from annolid.infrastructure.runtime import (
                    configure_qtwebengine_resource_paths,
                )

                configure_qtwebengine_resource_paths()
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.debug(
                    "Unable to configure QtWebEngine resource paths for %s: %s",
                    target,
                    exc,
                )
    importlib.invalidate_caches()
    return target


def _find_uv_binary() -> str | None:
    shutil_mod = _resolve_shutil()
    found = shutil_mod.which("uv")
    if found:
        return found
    if not getattr(sys, "frozen", False):
        return None
    # macOS/Linux desktop bundles launched from Finder/Desktop often omit user/Homebrew PATHs.
    exe_name = "uv.exe" if sys.platform == "win32" else "uv"
    extra_dirs = [
        Path.home() / ".local" / "bin",
        Path.home() / ".cargo" / "bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
    ]
    for directory in extra_dirs:
        cand = directory / exe_name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


@functools.lru_cache(maxsize=1)
def _find_matching_host_python() -> str | None:
    """Locate a host CPython matching ``sys.version_info[:2]`` with working ``pip``."""
    shutil_mod = _resolve_shutil()
    subprocess_mod = _resolve_subprocess()
    maj, min_ = sys.version_info.major, sys.version_info.minor
    names = (
        [f"python{maj}.{min_}.exe", "python.exe"]
        if sys.platform == "win32"
        else [f"python{maj}.{min_}", f"python{maj}", "python3"]
    )
    candidates: list[str] = []
    for name in names:
        hit = shutil_mod.which(name)
        if hit and hit not in candidates:
            candidates.append(hit)
    if sys.platform != "win32":
        for prefix in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"):
            cand = Path(prefix) / f"python{maj}.{min_}"
            if (
                cand.is_file()
                and os.access(cand, os.X_OK)
                and str(cand) not in candidates
            ):
                candidates.append(str(cand))

    frozen_exe = str(Path(sys.executable).resolve())
    expected = f"{maj}.{min_}"
    for cand in candidates:
        try:
            if str(Path(cand).resolve()) == frozen_exe:
                continue
            probe = subprocess_mod.run(
                [
                    cand,
                    "-c",
                    "import pip, sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if probe.returncode == 0 and (probe.stdout or "").strip() == expected:
                return cand
        except Exception as exc:
            logger.debug("Host Python probe failed for %s: %s", cand, exc)
            continue
    return None


def can_install_in_frozen_user_runtime(
    wheelhouse: str | os.PathLike[str] | None = None,
) -> tuple[bool, str]:
    """Return ``(available, backend)`` for installing into user-space from a frozen app."""
    caps = _capabilities_module(load=True)
    if (
        not caps.frozen_user_runtime_enabled()
        or not caps._auto_install_optional_deps_enabled()
    ):
        return (False, "disabled")
    try:
        wh = caps.resolve_wheelhouse_dir(wheelhouse)
    except RuntimeError:
        wh = None
    find_uv_fn = _resolve_hook("_find_uv_binary", _find_uv_binary, _ORIG_FIND_UV_BINARY)
    find_host_py_fn = _resolve_hook(
        "_find_matching_host_python",
        _find_matching_host_python,
        _ORIG_FIND_MATCHING_HOST_PYTHON,
    )
    if find_uv_fn():
        return (True, "uv")
    if find_host_py_fn():
        return (True, "host-python")
    if wh is not None and caps._dir_has_wheels(wh):
        return (True, "wheelhouse")
    return (False, "none")


def detect_accelerator_summary() -> dict[str, object]:
    """Return a lightweight, dependency-free hardware and Python runtime summary."""
    caps = _capabilities_module(load=True)
    can_frozen_fn = _resolve_hook(
        "can_install_in_frozen_user_runtime",
        can_install_in_frozen_user_runtime,
        _ORIG_CAN_INSTALL_IN_FROZEN_USER_RUNTIME,
    )
    probe_nvidia_fn = _resolve_hook(
        "_probe_nvidia_smi",
        _probe_nvidia_smi,
        _ORIG_PROBE_NVIDIA_SMI,
    )

    apple_silicon = sys.platform == "darwin" and platform.machine().lower() in {
        "arm64",
        "aarch64",
    }
    is_frozen = bool(getattr(sys, "frozen", False))
    try:
        wh_dir = caps.resolve_wheelhouse_dir()
    except RuntimeError:
        wh_dir = None
    if is_frozen:
        can_frozen, frozen_backend = can_frozen_fn(wh_dir)
        writable = can_frozen
    else:
        frozen_backend = "venv"
        writable = caps._auto_install_optional_deps_enabled()

    base_info: dict[str, object] = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "frozen": is_frozen,
        "writable": writable,
        "user_runtime_dir": str(caps.user_runtime_site_dir()),
        "user_runtime_backend": frozen_backend,
        "wheelhouse_dir": str(wh_dir) if wh_dir is not None else None,
        "offline_mode": caps.is_offline_mode(),
        "platform": sys.platform,
        "arch": platform.machine(),
        "apple_silicon": apple_silicon,
    }
    if caps._no_gpu_requested():
        return {
            **base_info,
            "accelerator": "cpu",
            "gpu_disabled_by_env": True,
            "has_nvidia_gpu": False,
            "cuda_version": None,
            "has_cuda12": False,
            "gpu_name": None,
        }
    has_nvidia, cuda_version, has_cuda12, gpu_name = probe_nvidia_fn()
    if has_nvidia:
        accelerator = "cuda-12" if has_cuda12 else "cuda"
    elif apple_silicon:
        accelerator = "apple-silicon"
    else:
        accelerator = "cpu"
    return {
        **base_info,
        "accelerator": accelerator,
        "gpu_disabled_by_env": False,
        "has_nvidia_gpu": has_nvidia,
        "cuda_version": cuda_version,
        "has_cuda12": has_cuda12,
        "gpu_name": gpu_name,
    }


def _installed_pyside6_version() -> str | None:
    meta_mod = _resolve_importlib_metadata()
    if "PySide6" in sys.modules:
        mod_ver = getattr(sys.modules["PySide6"], "__version__", None)
        if isinstance(mod_ver, str) and mod_ver.strip():
            return mod_ver.strip()
    for dist_name in ("PySide6-Essentials", "PySide6"):
        try:
            ver = meta_mod.version(dist_name)
            if ver:
                return ver.strip()
        except importlib_metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


def _parse_version_major_minor(version_str: str) -> tuple[int, int] | None:
    match = re.match(r"^\s*(\d+)\.(\d+)", str(version_str or ""))
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _pin_abi_sensitive_specs(package_specs: tuple[str, ...]) -> tuple[str, ...]:
    """Pin ABI-coupled Qt add-on wheels to the active PySide6-Essentials version."""
    pyside_ver_fn = _resolve_hook(
        "_installed_pyside6_version",
        _installed_pyside6_version,
        _ORIG_INSTALLED_PYSIDE6_VERSION,
    )
    pyside_ver = pyside_ver_fn()
    if not pyside_ver:
        return package_specs
    major_minor = _parse_version_major_minor(pyside_ver)
    resolved: list[str] = []

    def _append_unique(item: str) -> None:
        if item not in resolved:
            resolved.append(item)

    for spec in package_specs:
        lower = spec.lower()
        if lower.startswith("pyside6-addons"):
            _append_unique(f"PySide6-Addons=={pyside_ver}")
        elif lower.startswith("pyside6-webengine"):
            # PySide6 6.12+ split QtWebEngine into PySide6-WebEngine using
            # 4-part versions (e.g. 6.12.1.140 matching PySide6 6.12.1).
            # Earlier PySide6 releases ship QtWebEngine inside PySide6-Addons.
            if major_minor is None or major_minor >= (6, 12):
                _append_unique(f"PySide6-WebEngine=={pyside_ver}.*")
            else:
                _append_unique(f"PySide6-Addons=={pyside_ver}")
        else:
            resolved.append(spec)
    return tuple(resolved)


def _frozen_bundled_constraints() -> list[str]:
    """Pin core ABI-sensitive packages already shipped inside a frozen bundle."""
    meta_mod = _resolve_importlib_metadata()
    pyside_ver_fn = _resolve_hook(
        "_installed_pyside6_version",
        _installed_pyside6_version,
        _ORIG_INSTALLED_PYSIDE6_VERSION,
    )
    pins: list[str] = []
    pyside_ver = pyside_ver_fn()
    if pyside_ver:
        pins.append(f"PySide6-Essentials=={pyside_ver}")
        pins.append(f"shiboken6=={pyside_ver}")
    for dist_name, mod_name in (("numpy", "numpy"), ("Pillow", "PIL")):
        ver: str | None = None
        if mod_name in sys.modules:
            mod_ver = getattr(sys.modules[mod_name], "__version__", None)
            if isinstance(mod_ver, str) and mod_ver.strip():
                ver = mod_ver.strip()
        if not ver:
            try:
                ver = meta_mod.version(dist_name).strip()
            except Exception:
                ver = None
        if ver:
            pins.append(f"{dist_name}=={ver}")
    return pins


def _install_command(
    package_specs: tuple[str, ...],
    *,
    index_url: str | None = None,
    extra_index_url: str | None = None,
    wheelhouse_dir: Path | None = None,
    offline: bool = False,
    target_site_dir: Path | None = None,
    constraints_file: Path | None = None,
) -> list[str]:
    find_uv_fn = _resolve_hook("_find_uv_binary", _find_uv_binary, _ORIG_FIND_UV_BINARY)
    find_host_py_fn = _resolve_hook(
        "_find_matching_host_python",
        _find_matching_host_python,
        _ORIG_FIND_MATCHING_HOST_PYTHON,
    )

    is_frozen = bool(getattr(sys, "frozen", False))
    uv_cmd = find_uv_fn()
    if target_site_dir is not None:
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}"
        if uv_cmd:
            cmd = [
                uv_cmd,
                "pip",
                "install",
                "--target",
                str(target_site_dir),
                "--python-version",
                py_ver,
                "--only-binary",
                ":all:",
            ]
        else:
            host_py = sys.executable if not is_frozen else find_host_py_fn()
            if not host_py:
                raise RuntimeError(
                    "No external 'uv' or matching host Python interpreter found for --target install."
                )
            cmd = [
                host_py,
                "-m",
                "pip",
                "install",
                "--target",
                str(target_site_dir),
                "--upgrade",
                "--only-binary=:all:",
            ]
        if constraints_file is not None:
            cmd.extend(["-c", str(constraints_file)])
    else:
        if uv_cmd:
            cmd = [uv_cmd, "pip", "install", "--python", sys.executable]
        else:
            cmd = [sys.executable, "-m", "pip", "install"]

    if offline:
        cmd.append("--no-index")
        if wheelhouse_dir is not None:
            cmd.extend(["--find-links", str(wheelhouse_dir)])
    else:
        if wheelhouse_dir is not None:
            cmd.extend(["--find-links", str(wheelhouse_dir)])
        if index_url:
            cmd.extend(["--index-url", index_url])
        if extra_index_url:
            cmd.extend(["--extra-index-url", extra_index_url])
            if uv_cmd:
                cmd.extend(["--index-strategy", "unsafe-best-match"])

    cmd.extend(package_specs)
    return cmd


def _build_smart_install_plan(
    missing: tuple[RuntimeDependency, ...],
    *,
    wheelhouse: str | os.PathLike[str] | None = None,
    offline: bool | None = None,
    target_site_dir: Path | None = None,
    constraints_file: Path | None = None,
) -> tuple[tuple[str, ...], list[tuple[list[str], list[str] | None]]]:
    """Build primary (and optional fallback) install commands for real environments.

    Returns ``(effective_specs, steps)`` where each step is
    ``(primary_cmd, optional_fallback_cmd)``.
    """
    caps = _capabilities_module(load=True)
    pin_fn = _resolve_hook(
        "_pin_abi_sensitive_specs",
        _pin_abi_sensitive_specs,
        _ORIG_PIN_ABI_SENSITIVE_SPECS,
    )
    detect_accel_fn = _resolve_hook(
        "detect_accelerator_summary",
        detect_accelerator_summary,
        _ORIG_DETECT_ACCELERATOR_SUMMARY,
    )
    install_cmd_fn = _resolve_hook(
        "_install_command", _install_command, _ORIG_INSTALL_COMMAND
    )

    raw_specs = tuple(dep.package_spec for dep in missing)
    pinned_specs = pin_fn(raw_specs)
    wh_dir = caps.resolve_wheelhouse_dir(wheelhouse)
    offline_active = caps.is_offline_mode(offline)
    if offline_active and wh_dir is None:
        raise RuntimeError(
            f"Offline mode is enabled ({caps.OFFLINE_ENV}=1 or --offline), "
            f"but no offline wheelhouse directory was provided via --wheelhouse or {caps.WHEELHOUSE_ENV}."
        )

    accel = detect_accel_fn()
    torch_index_override = (os.environ.get(caps.TORCH_INDEX_URL_ENV) or "").strip()

    if offline_active:
        effective_offline: list[str] = []
        for spec in pinned_specs:
            if (
                (
                    spec.lower().startswith("onnxruntime>=")
                    or spec.lower() == "onnxruntime"
                )
                and wh_dir is not None
                and sys.platform in {"linux", "win32"}
                and accel["has_nvidia_gpu"]
                and accel["has_cuda12"]
                and any(wh_dir.glob("onnxruntime_gpu-*.whl"))
            ):
                effective_offline.append(
                    spec.replace("onnxruntime", "onnxruntime-gpu", 1)
                )
            else:
                effective_offline.append(spec)
        eff_tuple = tuple(effective_offline)
        cmd = install_cmd_fn(
            eff_tuple,
            wheelhouse_dir=wh_dir,
            offline=True,
            target_site_dir=target_site_dir,
            constraints_file=constraints_file,
        )
        return eff_tuple, [(cmd, None)]

    torch_specs: list[str] = []
    onnx_specs: list[str] = []
    other_specs: list[str] = []
    for spec in pinned_specs:
        lower = spec.lower()
        if lower.startswith(("torch>=", "torch==", "torchvision>=", "torchvision==")):
            torch_specs.append(spec)
        elif lower.startswith("onnxruntime>=") or lower == "onnxruntime":
            onnx_specs.append(spec)
        else:
            other_specs.append(spec)

    steps: list[tuple[list[str], list[str] | None]] = []
    effective_specs: list[str] = []

    def _fallback_for(specs_tuple: tuple[str, ...]) -> list[str] | None:
        if wh_dir is not None:
            return install_cmd_fn(
                specs_tuple,
                wheelhouse_dir=wh_dir,
                offline=True,
                target_site_dir=target_site_dir,
                constraints_file=constraints_file,
            )
        return None

    if torch_specs:
        effective_specs.extend(torch_specs)
        target_index: str | None = None
        if torch_index_override:
            target_index = torch_index_override
        elif sys.platform.startswith("linux") and not accel["has_nvidia_gpu"]:
            target_index = caps.PYTORCH_CPU_INDEX_URL
        elif (
            sys.platform in {"linux", "win32"}
            and accel["has_nvidia_gpu"]
            and accel["has_cuda12"]
        ):
            target_index = caps.PYTORCH_CUDA12_INDEX_URL

        t_tuple = tuple(torch_specs)
        if target_index:
            steps.append(
                (
                    install_cmd_fn(
                        t_tuple,
                        index_url=target_index,
                        wheelhouse_dir=wh_dir,
                        target_site_dir=target_site_dir,
                        constraints_file=constraints_file,
                    ),
                    _fallback_for(t_tuple)
                    or install_cmd_fn(
                        t_tuple,
                        wheelhouse_dir=wh_dir,
                        target_site_dir=target_site_dir,
                        constraints_file=constraints_file,
                    ),
                )
            )
        else:
            steps.append(
                (
                    install_cmd_fn(
                        t_tuple,
                        wheelhouse_dir=wh_dir,
                        target_site_dir=target_site_dir,
                        constraints_file=constraints_file,
                    ),
                    _fallback_for(t_tuple),
                )
            )

    if onnx_specs:
        o_tuple = tuple(onnx_specs)
        if (
            sys.platform in {"linux", "win32"}
            and accel["has_nvidia_gpu"]
            and accel["has_cuda12"]
        ):
            gpu_specs = tuple(
                spec.replace("onnxruntime", "onnxruntime-gpu", 1) for spec in onnx_specs
            )
            effective_specs.extend(gpu_specs)
            steps.append(
                (
                    install_cmd_fn(
                        gpu_specs,
                        extra_index_url=caps.ONNXRUNTIME_CUDA12_EXTRA_INDEX_URL,
                        wheelhouse_dir=wh_dir,
                        target_site_dir=target_site_dir,
                        constraints_file=constraints_file,
                    ),
                    _fallback_for(o_tuple)
                    or install_cmd_fn(
                        o_tuple,
                        wheelhouse_dir=wh_dir,
                        target_site_dir=target_site_dir,
                        constraints_file=constraints_file,
                    ),
                )
            )
        else:
            effective_specs.extend(onnx_specs)
            steps.append(
                (
                    install_cmd_fn(
                        o_tuple,
                        wheelhouse_dir=wh_dir,
                        target_site_dir=target_site_dir,
                        constraints_file=constraints_file,
                    ),
                    _fallback_for(o_tuple),
                )
            )

    if other_specs:
        rest_tuple = tuple(other_specs)
        effective_specs.extend(other_specs)
        steps.append(
            (
                install_cmd_fn(
                    rest_tuple,
                    wheelhouse_dir=wh_dir,
                    target_site_dir=target_site_dir,
                    constraints_file=constraints_file,
                ),
                _fallback_for(rest_tuple),
            )
        )

    return tuple(effective_specs), steps


def _run_streaming_command(
    command: list[str],
    *,
    on_output: OutputCallback | None = None,
    cancel_event: threading.Event | None = None,
    capability_name: str,
) -> tuple[int, str]:
    caps = _capabilities_module(load=True)
    subprocess_mod = _resolve_subprocess()
    subproc_err_cls = getattr(
        subprocess_mod, "SubprocessError", subprocess.SubprocessError
    )
    terminate_errors: tuple[type[BaseException], ...] = (
        (OSError, subprocess.SubprocessError)
        if subproc_err_cls is subprocess.SubprocessError
        else (OSError, subprocess.SubprocessError, subproc_err_cls)
    )

    if cancel_event is not None and cancel_event.is_set():
        raise caps.RuntimeInstallCancelledError(
            f"Installation of '{capability_name}' was cancelled."
        )

    if on_output is not None:
        on_output("$ " + " ".join(command))

    proc = subprocess_mod.Popen(
        command,
        stdout=subprocess_mod.PIPE,
        stderr=subprocess_mod.STDOUT,
        text=True,
        bufsize=1,
    )
    output_lines: list[str] = []
    line_queue: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        stream = proc.stdout
        if stream is None:
            line_queue.put(None)
            return
        try:
            for raw_line in iter(stream.readline, ""):
                line_queue.put(raw_line)
        finally:
            try:
                stream.close()
            except (OSError, ValueError) as exc:
                logger.debug(
                    "Failed to close installer output stream for %s: %s",
                    capability_name,
                    exc,
                )
            line_queue.put(None)

    reader_thread = threading.Thread(
        target=_reader,
        name=f"annolid-cap-install-{capability_name}",
        daemon=True,
    )
    reader_thread.start()

    eof = False
    while not eof:
        if cancel_event is not None and cancel_event.is_set():
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except terminate_errors as exc:
                logger.debug(
                    "Graceful termination of '%s' installer failed (%s); forcing kill.",
                    capability_name,
                    exc,
                )
                try:
                    proc.kill()
                except OSError as kill_exc:
                    logger.debug(
                        "Failed to kill cancelled '%s' installer process: %s",
                        capability_name,
                        kill_exc,
                    )
            raise caps.RuntimeInstallCancelledError(
                f"Installation of '{capability_name}' was cancelled."
            )
        try:
            item = line_queue.get(timeout=0.1)
        except queue.Empty:
            if proc.poll() is not None and not reader_thread.is_alive():
                break
            continue
        if item is None:
            eof = True
            break
        cleaned = item.rstrip("\r\n")
        output_lines.append(cleaned)
        if on_output is not None:
            on_output(cleaned)

    returncode = proc.wait()
    reader_thread.join(timeout=1.0)
    return returncode, "\n".join(output_lines)


def _guard_installable(
    key: str,
    *,
    auto_install: bool | None = None,
    find_spec: SpecFinder | None = None,
    allow_frozen_user_runtime: bool = False,
) -> CapabilityStatus:
    caps = _capabilities_module(load=True)
    status = caps.check_capability(key, find_spec=find_spec)
    should_install = (
        caps._auto_install_optional_deps_enabled()
        if auto_install is None
        else bool(auto_install)
    )
    is_frozen = bool(getattr(sys, "frozen", False))
    frozen_allowed = is_frozen and caps._frozen_install_opted_in(
        allow_frozen_user_runtime
    )
    if not should_install or (is_frozen and not frozen_allowed):
        message = caps.capability_message(status)
        if is_frozen:
            message += (
                ". Frozen desktop bundles are read-only; install this feature via "
                "Settings -> Runtime & Optional Packages (isolated ~/.annolid/runtime), "
                f"set {caps.FROZEN_USER_RUNTIME_ENV}=1 / {caps.WHEELHOUSE_ENV}=<dir>, "
                "or run Annolid from a Python environment."
            )
        raise RuntimeError(message)
    return status


def _execute_frozen_user_runtime_install(
    missing: tuple[RuntimeDependency, ...],
    *,
    key: str,
    status: CapabilityStatus,
    wheelhouse: str | os.PathLike[str] | None = None,
    offline: bool | None = None,
    on_output: OutputCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, ...]:
    caps = _capabilities_module(load=True)
    pin_fn = _resolve_hook(
        "_pin_abi_sensitive_specs",
        _pin_abi_sensitive_specs,
        _ORIG_PIN_ABI_SENSITIVE_SPECS,
    )
    find_uv_fn = _resolve_hook("_find_uv_binary", _find_uv_binary, _ORIG_FIND_UV_BINARY)
    find_host_py_fn = _resolve_hook(
        "_find_matching_host_python",
        _find_matching_host_python,
        _ORIG_FIND_MATCHING_HOST_PYTHON,
    )
    constraints_fn = _resolve_hook(
        "_frozen_bundled_constraints",
        _frozen_bundled_constraints,
        _ORIG_FROZEN_BUNDLED_CONSTRAINTS,
    )
    plan_fn = _resolve_hook(
        "_build_smart_install_plan",
        _build_smart_install_plan,
        _ORIG_BUILD_SMART_INSTALL_PLAN,
    )
    stream_cmd_fn = _resolve_hook(
        "_run_streaming_command",
        _run_streaming_command,
        _ORIG_RUN_STREAMING_COMMAND,
    )
    activate_fn = _resolve_hook(
        "activate_user_runtime_site",
        activate_user_runtime_site,
        _ORIG_ACTIVATE_USER_RUNTIME_SITE,
    )

    site_dir = caps.user_runtime_site_dir()
    site_dir.mkdir(parents=True, exist_ok=True)
    wh_dir = caps.resolve_wheelhouse_dir(wheelhouse)
    if wh_dir is not None and (wh_dir / caps.WHEELHOUSE_MANIFEST_NAME).is_file():
        caps.verify_wheelhouse_bundle(wh_dir)

    pinned_specs = pin_fn(tuple(dep.package_spec for dep in missing))
    has_external_tool = bool(find_uv_fn() or find_host_py_fn())

    if not has_external_tool:
        if wh_dir is None:
            raise RuntimeError(
                caps.capability_message(status)
                + ". Frozen desktop bundles are read-only and no external 'uv', "
                f"matching Python {sys.version_info.major}.{sys.version_info.minor}, "
                f"or offline wheelhouse ({caps.WHEELHOUSE_ENV}) was found for user-space runtime install."
            )
        return caps._install_wheels_from_wheelhouse_pure_python(
            pinned_specs,
            wheelhouse_dir=wh_dir,
            target_site_dir=site_dir,
            on_output=on_output,
            cancel_event=cancel_event,
            capability_name=key,
        )

    pins = constraints_fn()
    tmp_constraints: Path | None = None
    try:
        if pins:
            fd, tmp_name = tempfile.mkstemp(prefix="annolid-frozen-", suffix=".txt")
            os.close(fd)
            tmp_constraints = Path(tmp_name)
            tmp_constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")

        effective_specs, steps = plan_fn(
            missing,
            wheelhouse=wh_dir,
            offline=offline,
            target_site_dir=site_dir,
            constraints_file=tmp_constraints,
        )
        for primary_cmd, fallback_cmd in steps:
            rc, combined_output = stream_cmd_fn(
                primary_cmd,
                on_output=on_output,
                cancel_event=cancel_event,
                capability_name=key,
            )
            if rc != 0 and fallback_cmd is not None:
                if on_output is not None:
                    on_output("Primary index failed; retrying with fallback source...")
                rc, combined_output = stream_cmd_fn(
                    fallback_cmd,
                    on_output=on_output,
                    cancel_event=cancel_event,
                    capability_name=key,
                )
            if rc != 0:
                tail = "\n".join(combined_output.splitlines()[-40:]).strip()
                detail = f"\n\npip output:\n{tail}" if tail else ""
                raise RuntimeError(caps.capability_message(status) + detail)
    finally:
        if tmp_constraints is not None:
            tmp_constraints.unlink(missing_ok=True)

    activate_fn(site_dir)
    return effective_specs


def install_capability_stream(
    name: str,
    *,
    auto_install: bool | None = None,
    wheelhouse: str | os.PathLike[str] | None = None,
    offline: bool | None = None,
    allow_frozen_user_runtime: bool = False,
    on_output: OutputCallback | None = None,
    cancel_event: threading.Event | None = None,
    find_spec: SpecFinder | None = None,
) -> tuple[str, ...]:
    """Install missing packages for ``name`` with live line streaming and cancellation."""
    caps = _capabilities_module(load=True)
    activate_fn = _resolve_hook(
        "activate_user_runtime_site",
        activate_user_runtime_site,
        _ORIG_ACTIVATE_USER_RUNTIME_SITE,
    )
    guard_fn = _resolve_hook(
        "_guard_installable", _guard_installable, _ORIG_GUARD_INSTALLABLE
    )
    frozen_exec_fn = _resolve_hook(
        "_execute_frozen_user_runtime_install",
        _execute_frozen_user_runtime_install,
        _ORIG_EXECUTE_FROZEN_USER_RUNTIME_INSTALL,
    )
    plan_fn = _resolve_hook(
        "_build_smart_install_plan",
        _build_smart_install_plan,
        _ORIG_BUILD_SMART_INSTALL_PLAN,
    )
    stream_cmd_fn = _resolve_hook(
        "_run_streaming_command",
        _run_streaming_command,
        _ORIG_RUN_STREAMING_COMMAND,
    )

    key = name.strip().lower()
    if key not in caps.CAPABILITIES:
        known = ", ".join(caps.list_capabilities())
        raise KeyError(
            f"Unknown runtime capability '{name}'. Known capabilities: {known}"
        )
    capability = caps.CAPABILITIES[key]

    with caps._capability_lock(key):
        if getattr(sys, "frozen", False):
            activate_fn()
        missing = caps._missing_dependencies(capability, find_spec=find_spec)
        if not missing:
            return ()

        status = guard_fn(
            key,
            auto_install=auto_install,
            find_spec=find_spec,
            allow_frozen_user_runtime=allow_frozen_user_runtime,
        )

        if getattr(sys, "frozen", False):
            effective_specs = frozen_exec_fn(
                missing,
                key=key,
                status=status,
                wheelhouse=wheelhouse,
                offline=offline,
                on_output=on_output,
                cancel_event=cancel_event,
            )
        else:
            wh_dir = caps.resolve_wheelhouse_dir(wheelhouse)
            if (
                wh_dir is not None
                and (wh_dir / caps.WHEELHOUSE_MANIFEST_NAME).is_file()
            ):
                caps.verify_wheelhouse_bundle(wh_dir)
            effective_specs, steps = plan_fn(
                missing,
                wheelhouse=wh_dir,
                offline=offline,
            )

            for primary_cmd, fallback_cmd in steps:
                rc, combined_output = stream_cmd_fn(
                    primary_cmd,
                    on_output=on_output,
                    cancel_event=cancel_event,
                    capability_name=key,
                )
                if rc != 0 and fallback_cmd is not None:
                    if on_output is not None:
                        on_output(
                            "Primary accelerator wheel index failed; retrying with fallback source..."
                        )
                    rc, combined_output = stream_cmd_fn(
                        fallback_cmd,
                        on_output=on_output,
                        cancel_event=cancel_event,
                        capability_name=key,
                    )
                if rc != 0:
                    tail = "\n".join(combined_output.splitlines()[-40:]).strip()
                    detail = f"\n\npip output:\n{tail}" if tail else ""
                    raise RuntimeError(caps.capability_message(status) + detail)

        importlib.invalidate_caches()
        still_missing = caps._missing_dependencies(capability, find_spec=find_spec)
        if still_missing:
            refreshed = caps.check_capability(key, find_spec=find_spec)
            raise RuntimeError(caps.capability_message(refreshed))

        return effective_specs


def install_profile_stream(
    profile_name: str,
    *,
    wheelhouse: str | os.PathLike[str] | None = None,
    offline: bool | None = None,
    allow_frozen_user_runtime: bool = False,
    on_output: OutputCallback | None = None,
    cancel_event: threading.Event | None = None,
    find_spec: SpecFinder | None = None,
) -> tuple[str, ...]:
    """Install all capabilities belonging to a named install profile."""
    caps = _capabilities_module(load=True)
    install_cap_fn = _resolve_hook(
        "install_capability_stream",
        install_capability_stream,
        _ORIG_INSTALL_CAPABILITY_STREAM,
    )

    key = profile_name.strip().lower()
    if key not in caps.INSTALL_PROFILES:
        known = ", ".join(sorted(caps.INSTALL_PROFILES))
        raise KeyError(f"Unknown install profile '{profile_name}'. Known: {known}")
    profile_caps = tuple(caps.INSTALL_PROFILES[key]["capabilities"])
    installed: list[str] = []
    for cap_name in profile_caps:
        specs = install_cap_fn(
            str(cap_name),
            auto_install=True,
            wheelhouse=wheelhouse,
            offline=offline,
            allow_frozen_user_runtime=allow_frozen_user_runtime,
            on_output=on_output,
            cancel_event=cancel_event,
            find_spec=find_spec,
        )
        for spec in specs:
            if spec not in installed:
                installed.append(spec)
    return tuple(installed)


_ORIG_PROBE_NVIDIA_SMI = _probe_nvidia_smi
_ORIG_ACTIVATE_USER_RUNTIME_SITE = activate_user_runtime_site
_ORIG_FIND_UV_BINARY = _find_uv_binary
_ORIG_FIND_MATCHING_HOST_PYTHON = _find_matching_host_python
_ORIG_CAN_INSTALL_IN_FROZEN_USER_RUNTIME = can_install_in_frozen_user_runtime
_ORIG_DETECT_ACCELERATOR_SUMMARY = detect_accelerator_summary
_ORIG_INSTALLED_PYSIDE6_VERSION = _installed_pyside6_version
_ORIG_PIN_ABI_SENSITIVE_SPECS = _pin_abi_sensitive_specs
_ORIG_FROZEN_BUNDLED_CONSTRAINTS = _frozen_bundled_constraints
_ORIG_INSTALL_COMMAND = _install_command
_ORIG_BUILD_SMART_INSTALL_PLAN = _build_smart_install_plan
_ORIG_RUN_STREAMING_COMMAND = _run_streaming_command
_ORIG_GUARD_INSTALLABLE = _guard_installable
_ORIG_EXECUTE_FROZEN_USER_RUNTIME_INSTALL = _execute_frozen_user_runtime_install
_ORIG_INSTALL_CAPABILITY_STREAM = install_capability_stream
