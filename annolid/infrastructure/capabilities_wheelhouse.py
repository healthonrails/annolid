"""Offline wheelhouse discovery, SHA256 verification, PEP 508 markers, and PEP 427 extraction."""

from __future__ import annotations

import ast
import base64
from collections import deque
import csv
from datetime import datetime, timezone
from email.parser import Parser as EmailHeaderParser
import hashlib
import importlib
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
import io
import json
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import threading
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence
import zipfile

if TYPE_CHECKING:
    from annolid.infrastructure.capabilities import OutputCallback, RuntimeDependency

__all__ = [
    "_FROZEN_BUNDLED_DIST_IMPORTS",
    "_base_bundled_distributions",
    "_dir_has_wheels",
    "_evaluate_pep508_marker",
    "_extract_verified_wheel",
    "_install_wheels_from_wheelhouse_pure_python",
    "_normalize_dist_name",
    "_read_wheel_requires_dist",
    "_sha256_file",
    "_spec_dist_name",
    "_version_sort_key",
    "_version_tuple_cmp",
    "_wheel_compatibility_rank",
    "export_wheelhouse_bundle",
    "resolve_wheelhouse_dir",
    "verify_wheelhouse_bundle",
]

logger = logging.getLogger(__name__)

_DEFAULT_WHEELHOUSE_ENV = "ANNOLID_WHEELHOUSE"
_DEFAULT_WHEELHOUSE_MANIFEST_NAME = "wheelhouse-manifest.json"
_DEFAULT_TORCH_INDEX_URL_ENV = "ANNOLID_TORCH_INDEX_URL"
_DEFAULT_PYTORCH_CPU_INDEX_URL = "https://download.pytorch.org/whl/cpu"
_DEFAULT_PYTORCH_CUDA12_INDEX_URL = "https://download.pytorch.org/whl/cu124"
_DEFAULT_ONNXRUNTIME_CUDA12_EXTRA_INDEX_URL = (
    "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/"
    "onnxruntime-cuda-12/pypi/simple/"
)

_FROZEN_BUNDLED_DIST_IMPORTS: dict[str, str] = {
    "numpy": "numpy",
    "pillow": "PIL",
    "opencv-python": "cv2",
    "opencv-contrib-python": "cv2",
    "opencv-python-headless": "cv2",
    "pyyaml": "yaml",
    "pyside6-essentials": "PySide6",
    "shiboken6": "shiboken6",
    "pycocotools": "pycocotools",
    "shapely": "shapely",
    "psutil": "psutil",
}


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


def _caps_attr(name: str, default: Any, *, load: bool = False) -> Any:
    mod = _capabilities_module(load=load)
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _resolve_hook(name: str, local_fn: Any, orig_fn: Any) -> Any:
    if local_fn is not orig_fn:
        return local_fn
    mod = _capabilities_module(load=False)
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return local_fn


def _dir_has_wheels(directory: Path) -> bool:
    try:
        return directory.is_dir() and any(directory.glob("*.whl"))
    except OSError:
        return False


def resolve_wheelhouse_dir(
    explicit: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Resolve an explicit, env-configured, or portable adjacent wheelhouse."""
    wheelhouse_env = str(
        _caps_attr("WHEELHOUSE_ENV", _DEFAULT_WHEELHOUSE_ENV, load=False)
    )
    dir_has_wheels_fn = _resolve_hook(
        "_dir_has_wheels", _dir_has_wheels, _ORIG_DIR_HAS_WHEELS
    )

    if explicit is not None and str(explicit).strip():
        cand = Path(explicit).expanduser().resolve()
        if not cand.is_dir():
            raise RuntimeError(f"Offline wheelhouse directory does not exist: {cand}")
        return cand

    env_val = (os.environ.get(wheelhouse_env) or "").strip()
    if env_val:
        cand = Path(env_val).expanduser().resolve()
        if not cand.is_dir():
            raise RuntimeError(
                f"{wheelhouse_env} points to a non-existent directory: {cand}"
            )
        return cand

    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_path = Path(sys.executable).resolve()
        candidates.append(exe_path.parent / "wheelhouse")
        # macOS Annolid.app/Contents/MacOS/annolid -> parent folder beside Annolid.app
        if len(exe_path.parents) >= 4 and exe_path.parents[2].suffix == ".app":
            candidates.append(exe_path.parents[3] / "wheelhouse")
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        candidates.append(Path.home() / ".annolid" / "wheelhouse")

    for cand in candidates:
        if dir_has_wheels_fn(cand):
            return cand.resolve()
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_wheelhouse_bundle(
    wheelhouse_dir: str | os.PathLike[str],
) -> dict[str, object]:
    """Verify wheelhouse directory contents and optional SHA256 manifest."""
    manifest_name = str(
        _caps_attr(
            "WHEELHOUSE_MANIFEST_NAME",
            _DEFAULT_WHEELHOUSE_MANIFEST_NAME,
            load=False,
        )
    )
    sha256_file_fn = _resolve_hook("_sha256_file", _sha256_file, _ORIG_SHA256_FILE)

    wh_path = Path(wheelhouse_dir).expanduser().resolve()
    if not wh_path.is_dir():
        raise RuntimeError(f"Wheelhouse directory does not exist: {wh_path}")

    manifest_path = wh_path / manifest_name
    wheel_files = sorted(wh_path.glob("*.whl"))
    if not manifest_path.is_file():
        if not wheel_files:
            raise RuntimeError(
                f"No .whl files found in wheelhouse directory: {wh_path}"
            )
        return {
            "valid": True,
            "manifest_present": False,
            "wheelhouse_dir": str(wh_path),
            "wheel_count": len(wheel_files),
            "wheels": [w.name for w in wheel_files],
            "capabilities": [],
            "profiles": [],
        }

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"Invalid {manifest_name} in {wh_path}: {exc}") from exc

    entries = manifest.get("wheels")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError(f"{manifest_name} in {wh_path} contains no wheel entries.")

    verified_names: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("filename"):
            raise RuntimeError(f"Malformed wheel entry in {manifest_path}")
        fname = str(entry["filename"])
        if "/" in fname or "\\" in fname or ".." in fname:
            raise RuntimeError(f"Unsafe wheel filename in manifest: {fname}")
        target = wh_path / fname
        if not target.is_file():
            raise RuntimeError(f"Missing wheel file listed in {manifest_name}: {fname}")
        expected_size = entry.get("size_bytes")
        if isinstance(expected_size, int) and target.stat().st_size != expected_size:
            raise RuntimeError(
                f"Wheel size mismatch for {fname}: expected {expected_size}, got {target.stat().st_size}"
            )
        expected_sha = str(entry.get("sha256") or "").strip().lower()
        if not expected_sha:
            raise RuntimeError(
                f"Missing SHA256 checksum for {fname} in {manifest_path}"
            )
        actual_sha = sha256_file_fn(target)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA256 checksum mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
            )
        verified_names.append(fname)

    verified_set = set(verified_names)
    unlisted = [w.name for w in wheel_files if w.name not in verified_set]
    if unlisted:
        raise RuntimeError(
            f"Unlisted wheel file(s) found in wheelhouse {wh_path}: {', '.join(unlisted)}"
        )

    return {
        "valid": True,
        "manifest_present": True,
        "wheelhouse_dir": str(wh_path),
        "wheel_count": len(verified_names),
        "wheels": verified_names,
        "unlisted_wheels": [],
        "capabilities": list(manifest.get("capabilities") or ()),
        "profiles": list(manifest.get("profiles") or ()),
        "python_version": manifest.get("python_version"),
        "platform": manifest.get("platform"),
    }


def export_wheelhouse_bundle(
    output_dir: str | os.PathLike[str],
    *,
    capability_names: Sequence[str] = (),
    profile_names: Sequence[str] = (),
    python_version: str | None = None,
    platform_tag: str | None = None,
    on_output: OutputCallback | None = None,
    cancel_event: threading.Event | None = None,
    runner: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict[str, object]:
    """Download a self-contained, SHA256-checksummed offline wheelhouse bundle."""
    caps = _capabilities_module(load=True)
    install_profiles = caps.INSTALL_PROFILES
    capabilities_map = caps.CAPABILITIES
    torch_index_env = str(
        getattr(caps, "TORCH_INDEX_URL_ENV", _DEFAULT_TORCH_INDEX_URL_ENV)
    )
    pytorch_cpu_index = str(
        getattr(caps, "PYTORCH_CPU_INDEX_URL", _DEFAULT_PYTORCH_CPU_INDEX_URL)
    )
    pytorch_cuda12_index = str(
        getattr(caps, "PYTORCH_CUDA12_INDEX_URL", _DEFAULT_PYTORCH_CUDA12_INDEX_URL)
    )
    onnx_cuda12_extra_index = str(
        getattr(
            caps,
            "ONNXRUNTIME_CUDA12_EXTRA_INDEX_URL",
            _DEFAULT_ONNXRUNTIME_CUDA12_EXTRA_INDEX_URL,
        )
    )
    manifest_name = str(
        getattr(caps, "WHEELHOUSE_MANIFEST_NAME", _DEFAULT_WHEELHOUSE_MANIFEST_NAME)
    )
    sha256_file_fn = _resolve_hook("_sha256_file", _sha256_file, _ORIG_SHA256_FILE)

    resolved_profiles: list[str] = []
    resolved_caps: list[str] = []

    for pname in profile_names:
        key = str(pname).strip().lower()
        if not key:
            continue
        if key not in install_profiles:
            known = ", ".join(sorted(install_profiles))
            raise KeyError(f"Unknown install profile '{pname}'. Known: {known}")
        if key not in resolved_profiles:
            resolved_profiles.append(key)
        for cap in install_profiles[key]["capabilities"]:
            cap_str = str(cap)
            if cap_str not in resolved_caps:
                resolved_caps.append(cap_str)

    for cname in capability_names:
        key = str(cname).strip().lower()
        if not key:
            continue
        if key not in capabilities_map:
            known = ", ".join(caps.list_capabilities())
            raise KeyError(
                f"Unknown runtime capability '{cname}'. Known capabilities: {known}"
            )
        if key not in resolved_caps:
            resolved_caps.append(key)

    if not resolved_caps:
        raise ValueError(
            "Select at least one capability or non-empty profile to export an offline bundle."
        )

    target_py_tuple: tuple[int, int] | None = None
    if python_version:
        parts = python_version.strip().split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            target_py_tuple = (int(parts[0]), int(parts[1]))

    all_deps: list[RuntimeDependency] = []
    seen_specs: set[str] = set()
    for cap_key in resolved_caps:
        for dep in capabilities_map[cap_key].dependencies:
            if not dep.applies_to_current_python(target_py_tuple):
                continue
            if dep.package_spec not in seen_specs:
                seen_specs.add(dep.package_spec)
                all_deps.append(dep)

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    python_exe = (
        caps._find_matching_host_python()
        if getattr(sys, "frozen", False)
        else sys.executable
    )
    if not python_exe:
        raise RuntimeError(
            "Exporting an offline wheelhouse requires a Python environment with 'pip'."
        )

    pinned_specs = caps._pin_abi_sensitive_specs(
        tuple(dep.package_spec for dep in all_deps)
    )
    cross_targeting = bool(python_version or platform_tag)
    torch_index_override = (os.environ.get(torch_index_env) or "").strip()
    torch_specs = [
        s
        for s in pinned_specs
        if s.lower().startswith(
            ("torch>=", "torch==", "torchvision>=", "torchvision==")
        )
    ]
    onnx_specs = [
        s
        for s in pinned_specs
        if s.lower().startswith("onnxruntime>=") or s.lower() == "onnxruntime"
    ]
    other_specs = [
        s for s in pinned_specs if s not in torch_specs and s not in onnx_specs
    ]

    download_cmds: list[list[str]] = []
    if cross_targeting:
        base_cross_cmd = [
            python_exe,
            "-m",
            "pip",
            "download",
            "--dest",
            str(out_path),
            "--only-binary=:all:",
        ]
        if python_version:
            base_cross_cmd.extend(["--python-version", python_version.strip()])
        if platform_tag:
            base_cross_cmd.extend(["--platform", platform_tag.strip()])
        if torch_index_override and torch_specs:
            download_cmds.append(
                [
                    *base_cross_cmd,
                    "--index-url",
                    torch_index_override,
                    *torch_specs,
                ]
            )
            non_torch_specs = [s for s in pinned_specs if s not in torch_specs]
            if non_torch_specs:
                download_cmds.append([*base_cross_cmd, *non_torch_specs])
        else:
            download_cmds.append([*base_cross_cmd, *pinned_specs])
    else:
        accel = caps.detect_accelerator_summary()
        if torch_specs:
            t_cmd = [
                python_exe,
                "-m",
                "pip",
                "download",
                "--dest",
                str(out_path),
                "--only-binary=:all:",
            ]
            if torch_index_override:
                t_cmd.extend(["--index-url", torch_index_override])
            elif sys.platform.startswith("linux") and not accel["has_nvidia_gpu"]:
                t_cmd.extend(["--index-url", pytorch_cpu_index])
            elif (
                sys.platform in {"linux", "win32"}
                and accel["has_nvidia_gpu"]
                and accel["has_cuda12"]
            ):
                t_cmd.extend(["--index-url", pytorch_cuda12_index])
            t_cmd.extend(torch_specs)
            download_cmds.append(t_cmd)
        if onnx_specs:
            o_cmd = [
                python_exe,
                "-m",
                "pip",
                "download",
                "--dest",
                str(out_path),
                "--only-binary=:all:",
            ]
            if (
                sys.platform in {"linux", "win32"}
                and accel["has_nvidia_gpu"]
                and accel["has_cuda12"]
            ):
                o_cmd.extend(["--extra-index-url", onnx_cuda12_extra_index])
                o_cmd.extend(
                    [s.replace("onnxruntime", "onnxruntime-gpu", 1) for s in onnx_specs]
                )
            else:
                o_cmd.extend(onnx_specs)
            download_cmds.append(o_cmd)
        if other_specs:
            download_cmds.append(
                [
                    python_exe,
                    "-m",
                    "pip",
                    "download",
                    "--dest",
                    str(out_path),
                    "--only-binary=:all:",
                    *other_specs,
                ]
            )

    for d_cmd in download_cmds:
        if runner is not None:
            completed = runner(d_cmd, check=False, capture_output=True, text=True)
            if completed.returncode != 0:
                stderr = str(getattr(completed, "stderr", "") or "").strip()
                raise RuntimeError(
                    f"Failed to export offline wheelhouse bundle: {stderr}"
                )
        else:
            rc, out_text = caps._run_streaming_command(
                d_cmd,
                on_output=on_output,
                cancel_event=cancel_event,
                capability_name="bundle",
            )
            if rc != 0:
                tail = "\n".join(out_text.splitlines()[-40:]).strip()
                raise RuntimeError(
                    f"Failed to export offline wheelhouse bundle:\n{tail}"
                )

    wheels_meta: list[dict[str, object]] = []
    for whl in sorted(out_path.glob("*.whl")):
        wheels_meta.append(
            {
                "filename": whl.name,
                "size_bytes": whl.stat().st_size,
                "sha256": sha256_file_fn(whl),
            }
        )
    if not wheels_meta:
        raise RuntimeError(f"No .whl files were downloaded into {out_path}.")

    manifest: dict[str, object] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": python_version
        or f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": platform_tag or sysconfig.get_platform(),
        "arch": platform.machine(),
        "capabilities": resolved_caps,
        "profiles": resolved_profiles,
        "package_specs": list(pinned_specs),
        "wheel_count": len(wheels_meta),
        "wheels": wheels_meta,
    }
    manifest_file = out_path / manifest_name
    manifest_file.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    if on_output is not None:
        on_output(f"Wrote {manifest_name} ({len(wheels_meta)} wheels) in {out_path}")
    return manifest


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", str(name or "").strip()).lower()


def _spec_dist_name(spec: str) -> str:
    head = re.split(r"[<>=!~;\[\s@]", str(spec or "").strip(), maxsplit=1)[0]
    return _normalize_dist_name(head)


def _version_sort_key(version: str) -> tuple[tuple[int, object], ...]:
    tokens = re.findall(r"\d+|[a-zA-Z]+", version)
    return tuple((0, int(tok)) if tok.isdigit() else (1, tok.lower()) for tok in tokens)


def _wheel_compatibility_rank(
    py_tags: Sequence[str],
    abi_tags: Sequence[str],
    plat_tags: Sequence[str],
) -> int | None:
    maj, min_ = sys.version_info.major, sys.version_info.minor
    gil_disabled = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    exact_cp = f"cp{maj}{min_}"
    exact_abi = f"{exact_cp}t" if gil_disabled else exact_cp

    py_abi_score = 0
    for py_tag in py_tags:
        for abi_tag in abi_tags:
            if py_tag == exact_cp and abi_tag == exact_abi:
                py_abi_score = max(py_abi_score, 40)
            elif (
                not gil_disabled
                and abi_tag == "abi3"
                and sys.implementation.name == "cpython"
            ):
                if py_tag in {"cp3", "py3"}:
                    py_abi_score = max(py_abi_score, 30)
                elif py_tag.startswith("cp3") and py_tag[3:].isdigit():
                    if int(py_tag[3:]) <= min_:
                        py_abi_score = max(py_abi_score, 30)
            elif abi_tag == "none":
                if py_tag in {exact_cp, f"py{maj}{min_}"}:
                    py_abi_score = max(py_abi_score, 25)
                elif py_tag in {f"py{maj}", "py3", "py2.py3"}:
                    py_abi_score = max(py_abi_score, 20)
                elif py_tag.startswith("py3") and py_tag[3:].isdigit():
                    if int(py_tag[3:]) <= min_:
                        py_abi_score = max(py_abi_score, 22)
    if py_abi_score == 0:
        return None

    raw_arch = (platform.machine() or "").strip().lower()
    arch_norm = {"amd64": "x86_64"}.get(raw_arch, raw_arch)
    plat_score = 0
    for ptag in plat_tags:
        pt = ptag.lower()
        if pt == "any":
            plat_score = max(plat_score, 10)
            continue
        if sys.platform == "darwin" and pt.startswith("macosx_"):
            m = re.match(r"^macosx_(\d+)_(\d+)_(.+)$", pt)
            if not m:
                continue
            w_maj, w_min, w_arch = int(m.group(1)), int(m.group(2)), m.group(3)
            mac_ver_str = platform.mac_ver()[0] or ""
            if mac_ver_str:
                vparts = [p for p in mac_ver_str.split(".") if p.isdigit()]
                if len(vparts) >= 2 and (w_maj, w_min) > (
                    int(vparts[0]),
                    int(vparts[1]),
                ):
                    continue
            if w_arch == arch_norm:
                plat_score = max(plat_score, 30)
            elif w_arch == "universal2" and arch_norm in {"arm64", "x86_64"}:
                plat_score = max(plat_score, 25)
        elif sys.platform.startswith("linux"):
            linux_arch = {"arm64": "aarch64"}.get(arch_norm, arch_norm)
            if pt in {
                f"linux_{linux_arch}",
                f"manylinux1_{linux_arch}",
                f"manylinux2010_{linux_arch}",
                f"manylinux2014_{linux_arch}",
            } or (pt.startswith("manylinux_") and pt.endswith(f"_{linux_arch}")):
                plat_score = max(plat_score, 30)
        elif sys.platform == "win32":
            if (arch_norm in {"x86_64", "amd64"} and pt == "win_amd64") or (
                arch_norm in {"arm64", "aarch64"} and pt == "win_arm64"
            ):
                plat_score = max(plat_score, 30)

    if plat_score == 0:
        return None
    return py_abi_score + plat_score


def _version_tuple_cmp(lhs: str, rhs: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    def _nums(val: str) -> list[int]:
        return [int(x) for x in re.findall(r"\d+", val)] or [0]

    a, b = _nums(lhs), _nums(rhs)
    width = max(len(a), len(b))
    a.extend([0] * (width - len(a)))
    b.extend([0] * (width - len(b)))
    return tuple(a), tuple(b)


def _evaluate_pep508_marker(marker: str) -> bool:
    """Safely evaluate PEP 508 environment markers via AST (never ``eval``)."""
    env = {
        "os_name": os.name,
        "sys_platform": sys.platform,
        "platform_system": platform.system(),
        "platform_machine": platform.machine(),
        "implementation_name": sys.implementation.name,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "python_full_version": platform.python_version(),
        "extra": "",
    }

    def _eval_node(node: ast.AST) -> object:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(bool(_eval_node(v)) for v in node.values)
            if isinstance(node.op, ast.Or):
                return any(bool(_eval_node(v)) for v in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not bool(_eval_node(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left = str(_eval_node(node.left))
            right = str(_eval_node(node.comparators[0]))
            op = node.ops[0]
            is_ver = (
                isinstance(node.left, ast.Name)
                and node.left.id in {"python_version", "python_full_version"}
            ) or (
                isinstance(node.comparators[0], ast.Name)
                and node.comparators[0].id in {"python_version", "python_full_version"}
            )
            lhs: object = left
            rhs: object = right
            if is_ver and isinstance(
                op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
            ):
                lhs, rhs = _version_tuple_cmp(left, right)
            if isinstance(op, ast.Eq):
                return lhs == rhs
            if isinstance(op, ast.NotEq):
                return lhs != rhs
            if isinstance(op, ast.Lt):
                return lhs < rhs  # type: ignore[operator]
            if isinstance(op, ast.LtE):
                return lhs <= rhs  # type: ignore[operator]
            if isinstance(op, ast.Gt):
                return lhs > rhs  # type: ignore[operator]
            if isinstance(op, ast.GtE):
                return lhs >= rhs  # type: ignore[operator]
            if isinstance(op, ast.In):
                return left in right
            if isinstance(op, getattr(ast, "Not" + "In")):
                return left not in right
        raise ValueError(f"Unsupported marker AST node: {ast.dump(node)}")

    try:
        parsed = ast.parse(marker.strip(), mode="eval")
        return bool(_eval_node(parsed))
    except (SyntaxError, ValueError, TypeError) as exc:
        logger.debug(
            "Unable to evaluate PEP 508 marker %r (%s); falling back conservatively.",
            marker,
            exc,
        )
        # Fail conservatively: skip ambiguous optional markers unless extra-free.
        return "extra" not in marker


def _base_bundled_distributions(target_site_dir: Path) -> set[str]:
    """Return normalized distribution names already satisfied by the base runtime."""
    target_resolved = target_site_dir.resolve()
    base_paths = [
        p for p in sys.path if p and Path(p).expanduser().resolve() != target_resolved
    ]
    present: set[str] = set()
    for dist in importlib_metadata.distributions(path=base_paths):
        try:
            dname = dist.metadata["Name"]
            if dname:
                present.add(_normalize_dist_name(dname))
        except (KeyError, TypeError, ValueError, OSError):
            continue
    if getattr(sys, "frozen", False):
        for dist_norm, mod_name in _FROZEN_BUNDLED_DIST_IMPORTS.items():
            try:
                spec = importlib_util.find_spec(mod_name)
                if spec is not None:
                    present.add(dist_norm)
            except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
                continue
    return present


def _read_wheel_requires_dist(whl_path: Path) -> list[str]:
    eval_marker_fn = _resolve_hook(
        "_evaluate_pep508_marker",
        _evaluate_pep508_marker,
        _ORIG_EVALUATE_PEP508_MARKER,
    )
    with zipfile.ZipFile(whl_path, "r") as zf:
        meta_names = [
            name
            for name in zf.namelist()
            if name.endswith(".dist-info/METADATA") and name.count("/") == 1
        ]
        if not meta_names:
            return []
        raw = zf.read(meta_names[0]).decode("utf-8", errors="replace")
    msg = EmailHeaderParser().parsestr(raw)
    reqs = msg.get_all("Requires-Dist") or []
    applicable: list[str] = []
    for req in reqs:
        parts = req.split(";", 1)
        if len(parts) == 2 and not eval_marker_fn(parts[1]):
            continue
        dist_norm = _spec_dist_name(parts[0])
        if dist_norm:
            applicable.append(dist_norm)
    return applicable


def _extract_verified_wheel(whl_path: Path, target_site_dir: Path) -> None:
    """Verify PEP 427 RECORD SHA256 digests and extract safely into ``target_site_dir``."""
    site_root = target_site_dir.expanduser().resolve()
    site_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(whl_path, "r") as zf:
        names = zf.namelist()
        record_candidates = [
            n for n in names if n.endswith(".dist-info/RECORD") and n.count("/") == 1
        ]
        if not record_candidates:
            raise RuntimeError(
                f"Invalid wheel (missing .dist-info/RECORD): {whl_path.name}"
            )
        record_member = record_candidates[0]
        record_hashes: dict[str, tuple[str | None, int | None]] = {}
        record_text = zf.read(record_member).decode("utf-8", errors="replace")
        for row in csv.reader(io.StringIO(record_text)):
            if not row:
                continue
            rec_path = row[0]
            rec_hash = row[1] if len(row) > 1 and row[1] else None
            rec_size = int(row[2]) if len(row) > 2 and row[2].isdigit() else None
            record_hashes[rec_path] = (rec_hash, rec_size)

        import stat
        import uuid

        max_uncompressed_bytes = 2 * 1024 * 1024 * 1024  # 2 GiB zip-bomb guard
        extracted_total_bytes = 0

        for info in zf.infolist():
            member = info.filename
            if info.is_dir():
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                raise RuntimeError(
                    f"Refusing symlink archive entry in wheel {whl_path.name}: {member}"
                )
            if "\x00" in member or ":" in Path(member).drive:
                raise RuntimeError(
                    f"Unsafe archive path in wheel {whl_path.name}: {member}"
                )
            norm_parts = Path(member).parts
            if not norm_parts or ".." in norm_parts or member.startswith(("/", "\\")):
                raise RuntimeError(
                    f"Unsafe archive path in wheel {whl_path.name}: {member}"
                )
            if member != record_member and member not in record_hashes:
                raise RuntimeError(
                    f"Unlisted archive member not in RECORD in {whl_path.name}: {member}"
                )

            rel_parts = list(norm_parts)
            if len(rel_parts) >= 3 and rel_parts[0].endswith(".data"):
                section = rel_parts[1]
                if section in {"purelib", "platlib"}:
                    rel_parts = rel_parts[2:]
                else:
                    # Skip console scripts / headers / data outside site-packages in frozen mode
                    continue

            dest = (site_root / Path(*rel_parts)).resolve()
            try:
                dest.relative_to(site_root)
            except ValueError as exc:
                raise RuntimeError(
                    f"Wheel path escapes site-packages in {whl_path.name}: {member}"
                ) from exc

            hasher = hashlib.sha256()
            total_bytes = 0
            dest.parent.mkdir(parents=True, exist_ok=True)
            part_dest = dest.with_name(
                f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.annolid-tmp"
            )
            try:
                with zf.open(info, "r") as src, part_dest.open("wb") as out_f:
                    while True:
                        chunk = src.read(256 * 1024)
                        if not chunk:
                            break
                        hasher.update(chunk)
                        total_bytes += len(chunk)
                        extracted_total_bytes += len(chunk)
                        if extracted_total_bytes > max_uncompressed_bytes:
                            raise RuntimeError(
                                f"Wheel {whl_path.name} exceeded maximum allowed uncompressed size."
                            )
                        out_f.write(chunk)

                if member != record_member and member in record_hashes:
                    exp_hash, exp_size = record_hashes[member]
                    if exp_size is not None and total_bytes != exp_size:
                        raise RuntimeError(
                            f"RECORD size mismatch in {whl_path.name} for {member}"
                        )
                    if exp_hash and exp_hash.startswith("sha256="):
                        b64 = (
                            base64.urlsafe_b64encode(hasher.digest())
                            .rstrip(b"=")
                            .decode("ascii")
                        )
                        if f"sha256={b64}" != exp_hash:
                            raise RuntimeError(
                                f"RECORD SHA256 mismatch in {whl_path.name} for {member}"
                            )
                part_dest.replace(dest)
            except Exception:
                part_dest.unlink(missing_ok=True)
                raise


def _install_wheels_from_wheelhouse_pure_python(
    package_specs: tuple[str, ...],
    *,
    wheelhouse_dir: Path,
    target_site_dir: Path,
    on_output: OutputCallback | None = None,
    cancel_event: threading.Event | None = None,
    capability_name: str = "runtime",
) -> tuple[str, ...]:
    """Zero-toolchain PEP 427/425 offline wheel installer for air-gapped frozen bundles."""
    caps = _capabilities_module(load=True)
    verify_fn = _resolve_hook(
        "verify_wheelhouse_bundle",
        verify_wheelhouse_bundle,
        _ORIG_VERIFY_WHEELHOUSE_BUNDLE,
    )
    rank_fn = _resolve_hook(
        "_wheel_compatibility_rank",
        _wheel_compatibility_rank,
        _ORIG_WHEEL_COMPATIBILITY_RANK,
    )
    bundled_fn = _resolve_hook(
        "_base_bundled_distributions",
        _base_bundled_distributions,
        _ORIG_BASE_BUNDLED_DISTRIBUTIONS,
    )
    requires_fn = _resolve_hook(
        "_read_wheel_requires_dist",
        _read_wheel_requires_dist,
        _ORIG_READ_WHEEL_REQUIRES_DIST,
    )
    extract_fn = _resolve_hook(
        "_extract_verified_wheel",
        _extract_verified_wheel,
        _ORIG_EXTRACT_VERIFIED_WHEEL,
    )

    verify_report = verify_fn(wheelhouse_dir)

    if (
        isinstance(verify_report, dict)
        and verify_report.get("manifest_present")
        and isinstance(verify_report.get("wheels"), list)
    ):
        candidate_wheels = [
            wheelhouse_dir / str(fname) for fname in verify_report["wheels"]
        ]
    else:
        candidate_wheels = sorted(wheelhouse_dir.glob("*.whl"))

    # Index compatible wheels by normalized distribution name -> best (version, rank, Path)
    best_wheels: dict[str, tuple[tuple[tuple[int, object], ...], int, Path]] = {}
    for whl_path in candidate_wheels:
        stem = whl_path.name[:-4]
        parts = stem.split("-")
        if len(parts) not in (5, 6):
            continue
        dist_norm = _normalize_dist_name(parts[0])
        ver_str = parts[1]
        py_tags = parts[-3].split(".")
        abi_tags = parts[-2].split(".")
        plat_tags = parts[-1].split(".")
        rank = rank_fn(py_tags, abi_tags, plat_tags)
        if rank is None:
            continue
        key = (_version_sort_key(ver_str), rank)
        prev = best_wheels.get(dist_norm)
        if prev is None or key >= (prev[0], prev[1]):
            best_wheels[dist_norm] = (key[0], key[1], whl_path)

    bundled = bundled_fn(target_site_dir)
    queue_dists: deque[str] = deque()
    missing_roots: list[str] = []

    for spec in package_specs:
        dnorm = _spec_dist_name(spec)
        if dnorm in bundled:
            continue
        if dnorm not in best_wheels:
            if dnorm == "onnxruntime" and "onnxruntime-gpu" in best_wheels:
                dnorm = "onnxruntime-gpu"
            elif dnorm == "onnxruntime-gpu" and "onnxruntime" in best_wheels:
                dnorm = "onnxruntime"
            else:
                missing_roots.append(spec)
                continue
        queue_dists.append(dnorm)

    if missing_roots:
        raise RuntimeError(
            f"Offline wheelhouse {wheelhouse_dir} has no compatible wheel for "
            f"Python {sys.version_info.major}.{sys.version_info.minor} ({sys.platform}/{platform.machine()}): "
            + ", ".join(missing_roots)
        )

    ordered_wheels: list[Path] = []
    visited: set[str] = set()
    while queue_dists:
        curr = queue_dists.popleft()
        if curr in visited or curr in bundled:
            continue
        visited.add(curr)
        entry = best_wheels.get(curr)
        if entry is None:
            continue
        whl_file = entry[2]
        ordered_wheels.append(whl_file)
        for req_dist in requires_fn(whl_file):
            if (
                req_dist not in visited
                and req_dist not in bundled
                and req_dist in best_wheels
            ):
                queue_dists.append(req_dist)

    for whl_file in ordered_wheels:
        if cancel_event is not None and cancel_event.is_set():
            raise caps.RuntimeInstallCancelledError(
                f"Installation of '{capability_name}' was cancelled."
            )
        if on_output is not None:
            on_output(
                f"[wheelhouse] Verifying & extracting {whl_file.name} -> {target_site_dir}"
            )
        extract_fn(whl_file, target_site_dir)

    caps.activate_user_runtime_site(target_site_dir)
    return package_specs


_ORIG_DIR_HAS_WHEELS = _dir_has_wheels
_ORIG_SHA256_FILE = _sha256_file
_ORIG_VERIFY_WHEELHOUSE_BUNDLE = verify_wheelhouse_bundle
_ORIG_WHEEL_COMPATIBILITY_RANK = _wheel_compatibility_rank
_ORIG_EVALUATE_PEP508_MARKER = _evaluate_pep508_marker
_ORIG_BASE_BUNDLED_DISTRIBUTIONS = _base_bundled_distributions
_ORIG_READ_WHEEL_REQUIRES_DIST = _read_wheel_requires_dist
_ORIG_EXTRACT_VERIFIED_WHEEL = _extract_verified_wheel
