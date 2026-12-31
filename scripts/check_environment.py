#!/usr/bin/env python3
"""Verify Annolid environment manifests and live runtime environments.

Supports three modes:
- ``repo``: static checks for ``pyproject.toml``, ``annolid/version.py``,
  ``requirements.txt``, ``annolid/infrastructure/capabilities.py``,
  Conda ``environment*.yml`` files, docs requirement files, and Python 3.10
  syntax/stdlib compatibility across non-vendored ``annolid/`` sources.
- ``runtime``: live checks for the active Python environment (interpreter
  version, installed package metadata, core/GUI imports, optional lean-install
  isolation, ``uv pip check`` / ``pip check``, CLI/GUI smoke tests, FFmpeg).
- ``all``: runs both ``repo`` and ``runtime`` checks.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import platform
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from annolid.infrastructure.environment_check import (  # noqa: E402
    EnvironmentCheckItem,
    EnvironmentCheckReport,
    format_environment_report,
    run_runtime_environment_checks,
)

VENDORED_PREFIXES: tuple[str, ...] = (
    "annolid/detector/countgd",
    "annolid/detector/yolov5",
    "annolid/segmentation/SAM",
    "annolid/segmentation/cutie_vos",
    "annolid/segmentation/yolact",
    "annolid/segmentation/MEDIAR",
    "annolid/depth/video_depth_anything",
    "annolid/tracker/cowtracker/cowtracker/thirdparty",
)

HEAVY_OPTIONAL_PACKAGES: frozenset[str] = frozenset(
    {
        "anthropic",
        "diffusers",
        "gdown",
        "h5py",
        "lancedb",
        "librosa",
        "matplotlib",
        "numba",
        "onnxruntime",
        "openai",
        "scikit-image",
        "scikit-learn",
        "scipy",
        "sounddevice",
        "tensorboard",
        "torch",
        "torchvision",
        "transformers",
        "ultralytics",
    }
)

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[a-zA-Z0-9.-]+)?$")
_PKG_SPEC_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?(.*)$")
_CONDA_SPEC_RE = re.compile(
    r"^\s*(?:[A-Za-z0-9_.-]+::)?([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$"
)
_FLOOR_VERSION_RE = re.compile(r">=\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_PY311_ONLY_STDLIB_IMPORTS: dict[str, set[str]] = {
    "tomllib": set(),
    "datetime": {"UTC"},
    "enum": {"StrEnum"},
    "typing": {"Self"},
}
_PY311_IMPORT_TOKENS: tuple[str, ...] = ("tomllib", "UTC", "StrEnum", "Self")


def _normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _load_toml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Reading pyproject.toml on Python 3.10 requires `tomli` "
                "(Python 3.11+ includes `tomllib` in the standard library)."
            ) from exc
    data = tomllib.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected TOML mapping in {path}")
    return data


def _parse_req_name_and_constraint(raw: str) -> tuple[str, str]:
    base = raw.split(";", 1)[0].strip()
    match = _PKG_SPEC_RE.match(base)
    if not match:
        return "", ""
    return _normalize_name(match.group(1)), match.group(2).strip()


def _parse_version_floor(constraint: str) -> tuple[int, int, int] | None:
    match = _FLOOR_VERSION_RE.search(constraint)
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    patch = int(match.group(3) or 0)
    return (major, minor, patch)


def _read_version_py(repo_root: Path) -> str | None:
    version_path = repo_root / "annolid" / "version.py"
    if not version_path.is_file():
        return None
    tree = ast.parse(
        version_path.read_text(encoding="utf-8"), filename=str(version_path)
    )
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__version__":
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ):
                        return node.value.value.strip()
    return None


def check_pyproject_metadata(repo_root: Path) -> EnvironmentCheckItem:
    """Validate pyproject.toml version sync, lean base deps, and duplicate hygiene."""
    pyproject_path = repo_root / "pyproject.toml"
    if not pyproject_path.is_file():
        return EnvironmentCheckItem(
            name="pyproject_metadata",
            status="fail",
            summary="Missing pyproject.toml at repository root.",
            details={"path": str(pyproject_path)},
        )

    try:
        data = _load_toml(pyproject_path)
    except Exception as exc:
        return EnvironmentCheckItem(
            name="pyproject_metadata",
            status="fail",
            summary=f"Failed to parse pyproject.toml: {exc}",
            details={"path": str(pyproject_path)},
        )

    project = data.get("project") or {}
    issues: list[str] = []

    if project.get("name") != "annolid":
        issues.append(f"project.name is {project.get('name')!r}, expected 'annolid'")

    version = str(project.get("version") or "").strip()
    if not _SEMVER_RE.match(version):
        issues.append(f"project.version is not valid semver: {version!r}")

    source_version = _read_version_py(repo_root)
    if source_version != version:
        issues.append(
            f"annolid/version.py (__version__={source_version!r}) != "
            f"pyproject.toml (version={version!r})"
        )

    requires_python = str(project.get("requires-python") or "").strip()
    if requires_python != ">=3.10":
        issues.append(
            f"project.requires-python is {requires_python!r}, expected '>=3.10'"
        )

    base_deps = list(project.get("dependencies") or ())
    seen_base: set[str] = set()
    for raw_dep in base_deps:
        pkg_name, _ = _parse_req_name_and_constraint(str(raw_dep))
        if not pkg_name:
            issues.append(f"Unparseable base dependency: {raw_dep!r}")
            continue
        if pkg_name in seen_base:
            issues.append(f"Duplicate base dependency: {pkg_name}")
        seen_base.add(pkg_name)
        if pkg_name in HEAVY_OPTIONAL_PACKAGES:
            issues.append(
                f"Heavy optional package {pkg_name!r} leaked into base dependencies"
            )

    extras = project.get("optional-dependencies") or {}
    for extra_name, reqs in sorted(extras.items()):
        seen_extra: set[str] = set()
        for raw_dep in reqs:
            pkg_name, _ = _parse_req_name_and_constraint(str(raw_dep))
            if not pkg_name:
                issues.append(
                    f"Unparseable dependency in extra [{extra_name}]: {raw_dep!r}"
                )
                continue
            if pkg_name in seen_extra:
                issues.append(
                    f"Duplicate dependency {pkg_name!r} in extra [{extra_name}]"
                )
            seen_extra.add(pkg_name)

    details = {
        "version": version,
        "requires_python": requires_python,
        "base_dependencies": len(base_deps),
        "optional_extras": len(extras),
        "issues": issues,
    }
    if issues:
        return EnvironmentCheckItem(
            name="pyproject_metadata",
            status="fail",
            summary=f"pyproject.toml metadata check found {len(issues)} issue(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="pyproject_metadata",
        status="pass",
        summary=(
            f"pyproject.toml v{version} verified ({len(base_deps)} base deps, "
            f"{len(extras)} optional extras, lean base preserved)."
        ),
        details=details,
    )


def check_requirements_txt_sync(repo_root: Path) -> EnvironmentCheckItem:
    """Verify requirements.txt stays in sync with pyproject.toml base + gui dependencies."""
    pyproject_path = repo_root / "pyproject.toml"
    req_path = repo_root / "requirements.txt"
    issues: list[str] = []

    if not req_path.is_file():
        return EnvironmentCheckItem(
            name="requirements_txt_sync",
            status="fail",
            summary="Missing root requirements.txt.",
            details={"path": str(req_path)},
        )

    try:
        data = _load_toml(pyproject_path)
    except Exception as exc:
        return EnvironmentCheckItem(
            name="requirements_txt_sync",
            status="fail",
            summary=f"Unable to read pyproject.toml: {exc}",
        )

    project = data.get("project") or {}
    expected = {
        str(item).strip()
        for item in (
            list(project.get("dependencies") or ())
            + list((project.get("optional-dependencies") or {}).get("gui") or ())
        )
        if str(item).strip()
    }
    actual = {
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    missing = sorted(expected - actual, key=str.lower)
    extra = sorted(actual - expected, key=str.lower)
    if missing:
        issues.append(f"requirements.txt missing pyproject base+gui dep(s): {missing}")
    if extra:
        issues.append(f"requirements.txt has unexpected extra dep(s): {extra}")

    for aux_rel in ("book/requirements.txt", "docs/requirements_mkdocs.txt"):
        aux_path = repo_root / aux_rel
        if not aux_path.is_file():
            issues.append(f"Missing auxiliary requirements file: {aux_rel}")
            continue
        lines = [
            line.strip()
            for line in aux_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if not lines:
            issues.append(f"Auxiliary requirements file is empty: {aux_rel}")

    details = {
        "expected_count": len(expected),
        "actual_count": len(actual),
        "missing": missing,
        "extra": extra,
        "issues": issues,
    }
    if issues:
        return EnvironmentCheckItem(
            name="requirements_txt_sync",
            status="fail",
            summary=f"Requirements synchronization found {len(issues)} issue(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="requirements_txt_sync",
        status="pass",
        summary=(
            f"requirements.txt matches pyproject.toml base+gui ({len(actual)} packages) "
            "and docs/book requirements files are present."
        ),
        details=details,
    )


def check_capabilities_sync(repo_root: Path) -> EnvironmentCheckItem:
    """Verify annolid/infrastructure/capabilities.py stays aligned with pyproject.toml."""
    from annolid.infrastructure.capabilities import CAPABILITIES, INSTALL_PROFILES

    try:
        data = _load_toml(repo_root / "pyproject.toml")
    except Exception as exc:
        return EnvironmentCheckItem(
            name="capabilities_sync",
            status="fail",
            summary=f"Unable to read pyproject.toml: {exc}",
        )

    project = data.get("project") or {}
    base_map = dict(
        _parse_req_name_and_constraint(str(spec))
        for spec in (project.get("dependencies") or ())
    )
    extras_raw = project.get("optional-dependencies") or {}
    extras_map: dict[str, dict[str, str]] = {
        extra_name: dict(_parse_req_name_and_constraint(str(spec)) for spec in reqs)
        for extra_name, reqs in extras_raw.items()
    }

    issues: list[str] = []
    extra_ref_re = re.compile(r"^annolid\[([A-Za-z0-9_-]+)\]$")

    for cap_name, capability in sorted(CAPABILITIES.items()):
        for pkg_spec in capability.package_specs:
            match = extra_ref_re.match(pkg_spec.strip())
            if not match:
                continue
            extra_name = match.group(1)
            if extra_name not in extras_map:
                issues.append(
                    f"Capability {cap_name!r} references undefined extra [{extra_name}]"
                )
                continue
            extra_pkgs = extras_map[extra_name]
            cap_dep_names: set[str] = set()
            for dep in capability.dependencies:
                dep_name, dep_ver = _parse_req_name_and_constraint(dep.package_spec)
                cap_dep_names.add(dep_name)
                if dep_name in extra_pkgs:
                    if extra_pkgs[dep_name] != dep_ver:
                        issues.append(
                            f"Capability {cap_name!r} ({dep_name}) constraint {dep_ver!r} "
                            f"!= pyproject extra [{extra_name}] {extra_pkgs[dep_name]!r}"
                        )
                elif dep_name in base_map:
                    if base_map[dep_name] != dep_ver:
                        issues.append(
                            f"Capability {cap_name!r} ({dep_name}) constraint {dep_ver!r} "
                            f"!= pyproject base {base_map[dep_name]!r}"
                        )
                else:
                    issues.append(
                        f"Capability {cap_name!r} lists {dep.package_spec!r} which is "
                        f"absent from pyproject extra [{extra_name}] and base deps"
                    )
            for extra_pkg_name in sorted(extra_pkgs):
                if (
                    extra_pkg_name not in cap_dep_names
                    and extra_pkg_name not in base_map
                ):
                    issues.append(
                        f"pyproject extra [{extra_name}] lists {extra_pkg_name!r} which is "
                        f"absent from capability {cap_name!r}"
                    )

    for profile_name, meta in sorted(INSTALL_PROFILES.items()):
        for cap in meta.get("capabilities", ()):  # type: ignore[union-attr]
            if str(cap) not in CAPABILITIES:
                issues.append(
                    f"Profile {profile_name!r} references unknown capability {cap!r}"
                )
        for extra_name in meta.get("extras", ()):  # type: ignore[union-attr]
            if str(extra_name) not in extras_map:
                issues.append(
                    f"Profile {profile_name!r} references undefined extra [{extra_name}]"
                )

    details = {
        "capabilities_checked": len(CAPABILITIES),
        "profiles_checked": len(INSTALL_PROFILES),
        "issues": issues,
    }
    if issues:
        return EnvironmentCheckItem(
            name="capabilities_sync",
            status="fail",
            summary=f"Capability/profile sync check found {len(issues)} issue(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="capabilities_sync",
        status="pass",
        summary=(
            f"All {len(CAPABILITIES)} capabilities and {len(INSTALL_PROFILES)} "
            "install profiles match pyproject.toml."
        ),
        details=details,
    )


def check_conda_environment_manifests(repo_root: Path) -> EnvironmentCheckItem:
    """Validate Conda environment*.yml files for schema, channels, Python >=3.10, and pyproject alignment."""
    try:
        import yaml
    except ImportError:
        return EnvironmentCheckItem(
            name="conda_environment_manifests",
            status="fail",
            summary="PyYAML is required to validate Conda environment*.yml files.",
        )

    env_files = sorted(repo_root.glob("environment*.yml"))
    if not env_files:
        return EnvironmentCheckItem(
            name="conda_environment_manifests",
            status="warn",
            summary="No environment*.yml files found in repository root.",
            details={"files": []},
        )

    valid_extras: set[str] | None = None
    pyproject_path = repo_root / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            pyproject_data = _load_toml(pyproject_path)
            extras_tbl = (pyproject_data.get("project") or {}).get(
                "optional-dependencies"
            ) or {}
            if isinstance(extras_tbl, dict):
                valid_extras = {str(key).strip() for key in extras_tbl}
        except Exception:
            valid_extras = None

    min_floors: dict[str, tuple[int, int, int]] = {
        "numpy": (1, 24, 0),
        "pillow": (9, 3, 0),
        "torch": (2, 5, 0),
        "pytorch": (2, 5, 0),
        "torchvision": (0, 20, 0),
    }
    editable_local_re = re.compile(r"^-e\s+\.(?:\[([^\]]*)\])?$")

    issues: list[str] = []
    checked_files: list[str] = []

    for env_path in env_files:
        rel_name = env_path.name
        checked_files.append(rel_name)
        if re.search(r"(?<!\d)3\.[0-9](?!\d)", rel_name):
            issues.append(
                f"{rel_name}: obsolete Python <3.10 version embedded in filename"
            )

        try:
            data = yaml.safe_load(env_path.read_text(encoding="utf-8"))
        except Exception as exc:
            issues.append(f"{rel_name}: invalid YAML ({exc})")
            continue

        if not isinstance(data, dict):
            issues.append(f"{rel_name}: top-level YAML must be a mapping")
            continue

        name_val = data.get("name")
        if not isinstance(name_val, str) or not name_val.strip():
            issues.append(f"{rel_name}: missing non-empty 'name'")

        channels = data.get("channels")
        if not isinstance(channels, list) or not channels:
            issues.append(f"{rel_name}: missing non-empty 'channels' list")
        else:
            norm_channels = [
                str(ch).strip().lower() for ch in channels if str(ch).strip()
            ]
            if "pytorch" in norm_channels:
                issues.append(
                    f"{rel_name}: retired 'pytorch' Conda channel should be removed (install PyTorch via pip extras)"
                )
            if "defaults" in norm_channels:
                issues.append(
                    f"{rel_name}: avoid Anaconda 'defaults' channel; use 'conda-forge' with 'nodefaults'"
                )
            if "conda-forge" not in norm_channels:
                issues.append(f"{rel_name}: channels should include 'conda-forge'")
            if "nodefaults" not in norm_channels:
                issues.append(
                    f"{rel_name}: channels should include 'nodefaults' to avoid mixing Anaconda defaults"
                )

        dependencies = data.get("dependencies")
        if not isinstance(dependencies, list) or not dependencies:
            issues.append(f"{rel_name}: missing non-empty 'dependencies' list")
            continue

        conda_specs: list[str] = []
        pip_specs: list[str] = []
        for entry in dependencies:
            if isinstance(entry, str):
                conda_specs.append(entry.strip())
            elif isinstance(entry, dict) and "pip" in entry:
                pip_list = entry.get("pip")
                if not isinstance(pip_list, list):
                    issues.append(
                        f"{rel_name}: 'pip' dependency section must be a list"
                    )
                else:
                    pip_specs.extend(
                        str(item).strip() for item in pip_list if str(item).strip()
                    )
            else:
                issues.append(f"{rel_name}: unexpected dependency entry {entry!r}")

        python_specs = [
            spec
            for spec in conda_specs
            if _CONDA_SPEC_RE.match(spec)
            and _normalize_name(_CONDA_SPEC_RE.match(spec).group(1)) == "python"  # type: ignore[union-attr]
        ]
        if not python_specs:
            issues.append(f"{rel_name}: missing python dependency specification")
        else:
            for py_spec in python_specs:
                if re.search(r"python\s*==\s*3\.10\b", py_spec):
                    issues.append(
                        f"{rel_name}: avoid exact pin {py_spec!r} (use 'python>=3.10')"
                    )
                if re.search(r"python\s*(?:==|<=|=)\s*3\.[0-9]\b", py_spec):
                    issues.append(
                        f"{rel_name}: unsupported legacy Python pin {py_spec!r}"
                    )
                floor = _parse_version_floor(py_spec)
                if floor is not None and floor < (3, 10, 0):
                    issues.append(f"{rel_name}: Python floor below 3.10 in {py_spec!r}")

        for spec in conda_specs:
            if spec.lower().startswith("pytorch::"):
                issues.append(
                    f"{rel_name}: retired 'pytorch::' channel spec {spec!r}; install PyTorch via pip extras"
                )
            match = _CONDA_SPEC_RE.match(spec)
            if not match:
                continue
            pkg_name = _normalize_name(match.group(1))
            constraint = match.group(2).strip()
            if pkg_name in {"pyqt", "pyqtwebengine"}:
                issues.append(
                    f"{rel_name}: legacy Qt package {spec!r} should be installed via pip extra '.[gui]'"
                )
            if pkg_name == "pyside6":
                issues.append(
                    f"{rel_name}: avoid Conda {spec!r} (clashes with pip PySide6-Essentials from '.[gui]')"
                )
            if pkg_name in {"opencv", "py-opencv"}:
                issues.append(
                    f"{rel_name}: avoid Conda {spec!r} (clashes with pip opencv-contrib-python from pyproject.toml)"
                )
            if pkg_name == "cudatoolkit":
                issues.append(
                    f"{rel_name}: retired {spec!r} is incompatible with PyTorch >=2.5 (CUDA 12 wheels bundle runtime libs)"
                )
            if pkg_name == "bash":
                issues.append(
                    f"{rel_name}: avoid Conda {spec!r} (breaks Windows solves and shadows host shell)"
                )
            if "no_gpu" in rel_name.lower() and pkg_name in {
                "cudatoolkit",
                "cudnn",
                "pytorch-cuda",
            }:
                issues.append(
                    f"{rel_name}: CPU-only manifest should not include GPU package {spec!r}"
                )
            if pkg_name in min_floors:
                floor = _parse_version_floor(constraint)
                if floor is not None and floor < min_floors[pkg_name]:
                    req_str = ".".join(str(x) for x in min_floors[pkg_name])
                    issues.append(
                        f"{rel_name}: {spec!r} undercuts pyproject minimum >={req_str}"
                    )

        has_annolid_install = False
        for pip_spec in pip_specs:
            if pip_spec == "e ." or pip_spec.startswith("e ."):
                issues.append(f"{rel_name}: malformed editable pip spec {pip_spec!r}")
                continue
            if re.match(r"^-e\s+['\"]", pip_spec):
                issues.append(
                    f"{rel_name}: avoid shell quotes in Conda pip spec {pip_spec!r} (use '-e .[gui]')"
                )
                continue
            if pip_spec.startswith(("-r ", "--requirement ")):
                req_rel = pip_spec.split(None, 1)[1].strip()
                if not (repo_root / req_rel).is_file():
                    issues.append(
                        f"{rel_name}: referenced requirements file does not exist: {req_rel!r}"
                    )
                continue
            if pip_spec.startswith("--"):
                continue
            if "python_version" in pip_spec and (
                "3.7" in pip_spec or "3.8" in pip_spec
            ):
                issues.append(
                    f"{rel_name}: obsolete Python <3.10 marker in pip spec {pip_spec!r}"
                )
            editable_match = editable_local_re.match(pip_spec)
            if editable_match:
                has_annolid_install = True
                raw_extras = editable_match.group(1) or ""
                if valid_extras is not None and raw_extras.strip():
                    for extra in (
                        part.strip() for part in raw_extras.split(",") if part.strip()
                    ):
                        if extra not in valid_extras:
                            issues.append(
                                f"{rel_name}: editable pip spec references undefined extra [{extra}]"
                            )
                continue
            if (
                _normalize_name(_parse_req_name_and_constraint(pip_spec)[0])
                == "annolid"
            ):
                has_annolid_install = True
                continue
            pkg_name, constraint = _parse_req_name_and_constraint(pip_spec)
            if pkg_name in min_floors:
                floor = _parse_version_floor(constraint)
                if floor is not None and floor < min_floors[pkg_name]:
                    req_str = ".".join(str(x) for x in min_floors[pkg_name])
                    issues.append(
                        f"{rel_name}: pip spec {pip_spec!r} undercuts pyproject minimum >={req_str}"
                    )
            if pkg_name == "jupyter-book" and "==0.12.1" in constraint.replace(" ", ""):
                issues.append(
                    f"{rel_name}: legacy pin {pip_spec!r} conflicts with book/requirements.txt ('jupyter-book<2')"
                )

        if not has_annolid_install:
            issues.append(
                f"{rel_name}: pip section must install Annolid (e.g. '-e .[gui]')"
            )

    details = {"files": checked_files, "issues": issues}
    if issues:
        return EnvironmentCheckItem(
            name="conda_environment_manifests",
            status="fail",
            summary=f"Conda manifest check found {len(issues)} issue(s) across {len(checked_files)} file(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="conda_environment_manifests",
        status="pass",
        summary=f"Validated {len(checked_files)} Conda environment manifest(s).",
        details=details,
    )


def _extract_version_tuple(node: ast.AST) -> tuple[int, ...] | None:
    if isinstance(node, ast.Tuple):
        vals: list[int] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                vals.append(elt.value)
            else:
                return None
        return tuple(vals) if vals else None
    return None


def _is_version_info_expr(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "version_info") or (
        isinstance(node, ast.Attribute) and node.attr == "version_info"
    )


def _is_type_checking_expr(node: ast.AST) -> bool:
    return (isinstance(node, ast.Name) and node.id == "TYPE_CHECKING") or (
        isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"
    )


def _py311_if_branch_guards(test: ast.AST) -> tuple[bool, bool]:
    """Return ``(body_guarded, orelse_guarded)`` for an ``if`` condition."""
    if _is_type_checking_expr(test):
        return (True, False)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        body_g, orelse_g = _py311_if_branch_guards(test.operand)
        return (orelse_g, body_g)
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and len(test.comparators) == 1
    ):
        op = test.ops[0]
        left = test.left
        right = test.comparators[0]
        if _is_version_info_expr(left):
            ver = _extract_version_tuple(right)
            if ver is not None:
                if (isinstance(op, ast.GtE) and ver >= (3, 11)) or (
                    isinstance(op, ast.Gt) and ver >= (3, 10)
                ):
                    return (True, False)
                if (isinstance(op, ast.Lt) and ver >= (3, 11)) or (
                    isinstance(op, ast.LtE) and ver >= (3, 10)
                ):
                    return (False, True)
        elif _is_version_info_expr(right):
            ver = _extract_version_tuple(left)
            if ver is not None:
                if (isinstance(op, ast.LtE) and ver >= (3, 11)) or (
                    isinstance(op, ast.Lt) and ver >= (3, 10)
                ):
                    return (True, False)
                if (isinstance(op, ast.Gt) and ver >= (3, 11)) or (
                    isinstance(op, ast.GtE) and ver >= (3, 10)
                ):
                    return (False, True)
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        if any(_py311_if_branch_guards(v)[0] for v in test.values):
            return (True, False)
    return (False, False)


def _is_py311_version_or_typecheck_guard(test: ast.AST) -> bool:
    """Return True only when an ``if`` test guards its body for Python 3.11+ or TYPE_CHECKING."""
    return _py311_if_branch_guards(test)[0]


def _is_import_error_try_guard(node: ast.Try) -> bool:
    """Return True when a Try block catches ImportError/ModuleNotFoundError."""
    for handler in node.handlers:
        exc_type = handler.type
        if exc_type is None:
            return True
        for child in ast.walk(exc_type):
            if isinstance(child, ast.Name) and child.id in {
                "ImportError",
                "ModuleNotFoundError",
                "Exception",
            }:
                return True
            if isinstance(child, ast.Attribute) and child.attr in {
                "ImportError",
                "ModuleNotFoundError",
                "Exception",
            }:
                return True
    return False


def _find_unguarded_py311_imports(tree: ast.AST) -> list[str]:
    """Detect unconditional Python 3.11+ stdlib imports not wrapped in version/ImportError guards."""
    findings: list[str] = []

    def _visit(node: ast.AST, guarded: bool) -> None:
        if isinstance(node, ast.Try):
            body_guarded = guarded or _is_import_error_try_guard(node)
            for stmt in node.body:
                _visit(stmt, body_guarded)
            for handler in node.handlers:
                _visit(handler, guarded)
            for stmt in node.orelse:
                _visit(stmt, guarded)
            for stmt in node.finalbody:
                _visit(stmt, guarded)
            return
        if isinstance(node, ast.If):
            test_body_guarded, test_orelse_guarded = _py311_if_branch_guards(node.test)
            body_guarded = guarded or test_body_guarded
            orelse_guarded = guarded or test_orelse_guarded
            _visit(node.test, guarded)
            for stmt in node.body:
                _visit(stmt, body_guarded)
            for stmt in node.orelse:
                _visit(stmt, orelse_guarded)
            return
        if not guarded:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root == "tomllib":
                        findings.append(
                            f"line {node.lineno}: unguarded `import {alias.name}`"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                restricted = _PY311_ONLY_STDLIB_IMPORTS.get(root)
                if restricted is not None:
                    if not restricted:
                        findings.append(
                            f"line {node.lineno}: unguarded `from {node.module} import ...`"
                        )
                    else:
                        for alias in node.names:
                            if alias.name in restricted:
                                findings.append(
                                    f"line {node.lineno}: unguarded `from {node.module} import {alias.name}`"
                                )
        for child in ast.iter_child_nodes(node):
            _visit(child, guarded)

    _visit(tree, False)
    return findings


def check_python_min_syntax(repo_root: Path) -> EnvironmentCheckItem:
    """Parse all non-vendored annolid/*.py files against Python 3.10 grammar."""
    annolid_dir = repo_root / "annolid"
    if not annolid_dir.is_dir():
        return EnvironmentCheckItem(
            name="python_min_syntax",
            status="fail",
            summary="Missing annolid/ package directory.",
        )

    issues: list[str] = []
    checked = 0
    for py_path in sorted(annolid_dir.rglob("*.py")):
        rel = py_path.relative_to(repo_root).as_posix()
        if any(
            rel == prefix or rel.startswith(prefix + "/")
            for prefix in VENDORED_PREFIXES
        ):
            continue
        checked += 1
        source = py_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(source, filename=rel, feature_version=(3, 10))
        except SyntaxError as exc:
            issues.append(f"{rel}:{exc.lineno}: Python 3.10 syntax error: {exc.msg}")
            continue
        if any(token in source for token in _PY311_IMPORT_TOKENS):
            for finding in _find_unguarded_py311_imports(tree):
                issues.append(f"{rel}: {finding}")

    details = {"checked_files": checked, "issues": issues}
    if issues:
        return EnvironmentCheckItem(
            name="python_min_syntax",
            status="fail",
            summary=f"Python 3.10 compatibility check found {len(issues)} issue(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="python_min_syntax",
        status="pass",
        summary=f"Verified Python 3.10 syntax & stdlib compatibility across {checked} source file(s).",
        details=details,
    )


def check_docker_manifests(repo_root: Path) -> EnvironmentCheckItem:
    """Validate Docker build manifests for security hygiene and dependency alignment."""
    dockerfile_path = repo_root / "docker" / "Dockerfile"
    dockerignore_path = repo_root / ".dockerignore"
    compose_path = repo_root / "docker" / "compose.yaml"
    entrypoint_path = repo_root / "docker" / "entrypoint.sh"
    issues: list[str] = []

    if not dockerfile_path.is_file():
        issues.append("Missing docker/Dockerfile.")
    else:
        content = dockerfile_path.read_text(encoding="utf-8")
        if "NOPASSWD:ALL" in content:
            issues.append(
                "docker/Dockerfile must not grant passwordless sudo (NOPASSWD:ALL)."
            )
        if re.search(r"\bpython3-pyqt5\b|\bpyqt5\b", content, re.IGNORECASE):
            issues.append(
                "docker/Dockerfile references legacy PyQt5 instead of PySide6 (`annolid[gui]`)."
            )
        if "numpy==1.24.4" in content:
            issues.append(
                "docker/Dockerfile contains obsolete exact pin 'numpy==1.24.4'."
            )
        if re.search(r"pytorch/pytorch:2\.[0-4]\.", content):
            issues.append(
                "docker/Dockerfile references PyTorch <2.5 which undercuts pyproject.toml (torch>=2.5.0)."
            )
        if re.search(r"git\s+clone\b[^\n]*annolid\.git", content):
            issues.append(
                "docker/Dockerfile clones annolid.git instead of building from local COPY context."
            )
        if re.search(r"^\s*LABEL\s+maintainer\s+", content, re.MULTILINE):
            issues.append(
                "docker/Dockerfile uses deprecated `LABEL maintainer` instead of OCI image labels."
            )
        if re.search(r"^\s*ENV\s+LANG\s+[^\n=]+$", content, re.MULTILINE):
            issues.append(
                "docker/Dockerfile uses legacy `ENV KEY VALUE` syntax instead of `ENV KEY=VALUE`."
            )
        if "/lib/python3.11/site-packages/cv2/qt/plugins" in content:
            issues.append(
                "docker/Dockerfile hardcodes a Python 3.11 site-packages path for cv2 Qt plugins."
            )
        user_lines = re.findall(r"^\s*USER\s+(\S+)", content, re.MULTILINE)
        if not user_lines or all(u.lower() in {"root", "0"} for u in user_lines):
            issues.append("docker/Dockerfile must switch to a non-root USER.")

    if not dockerignore_path.is_file():
        issues.append("Missing repository-root .dockerignore.")
    else:
        ignore_entries = {
            line.strip()
            for line in dockerignore_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for required_entry in (
            ".git",
            ".venv",
            ".env",
            "**/*.pt",
            "**/*.pth",
            "**/*.onnx",
        ):
            if required_entry not in ignore_entries:
                issues.append(
                    f".dockerignore should exclude {required_entry!r} from build contexts."
                )

    if not entrypoint_path.is_file():
        issues.append("Missing docker/entrypoint.sh.")
    else:
        first_line = entrypoint_path.read_text(encoding="utf-8").splitlines()[:1]
        if not first_line or not first_line[0].startswith("#!"):
            issues.append("docker/entrypoint.sh must begin with a shebang line.")

    if not compose_path.is_file():
        issues.append("Missing docker/compose.yaml.")
    else:
        try:
            import yaml

            compose_data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
            if not isinstance(compose_data, dict) or not isinstance(
                compose_data.get("services"), dict
            ):
                issues.append(
                    "docker/compose.yaml must define a top-level 'services' mapping."
                )
            elif "version" in compose_data:
                issues.append(
                    "docker/compose.yaml should omit the obsolete top-level 'version' key."
                )
        except ImportError:
            issues.append("PyYAML is required to validate docker/compose.yaml.")
        except Exception as exc:
            issues.append(f"docker/compose.yaml: invalid YAML ({exc})")

    details = {
        "files": [
            "docker/Dockerfile",
            ".dockerignore",
            "docker/compose.yaml",
            "docker/entrypoint.sh",
        ],
        "issues": issues,
    }
    if issues:
        return EnvironmentCheckItem(
            name="docker_manifests",
            status="fail",
            summary=f"Docker manifest check found {len(issues)} issue(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="docker_manifests",
        status="pass",
        summary="Validated Docker build manifests (Dockerfile, .dockerignore, compose.yaml, entrypoint.sh).",
        details=details,
    )


def check_toolchain_sync(repo_root: Path) -> EnvironmentCheckItem:
    """Verify shared developer toolchain pins stay aligned across CI, pre-commit, and Conda."""
    issues: list[str] = []
    ruff_versions: dict[str, str] = {}

    precommit_path = repo_root / ".pre-commit-config.yaml"
    if precommit_path.is_file():
        precommit_text = precommit_path.read_text(encoding="utf-8")
        match = re.search(
            r"ruff-pre-commit[\s\S]{0,120}?rev:\s*v?([0-9]+\.[0-9]+\.[0-9]+)",
            precommit_text,
        )
        if match:
            ruff_versions[".pre-commit-config.yaml"] = match.group(1)

    ci_path = repo_root / ".github" / "workflows" / "CI.yml"
    if ci_path.is_file():
        ci_text = ci_path.read_text(encoding="utf-8")
        match = re.search(r"ruff==([0-9]+\.[0-9]+\.[0-9]+)", ci_text)
        if match:
            ruff_versions[".github/workflows/CI.yml"] = match.group(1)

    dev_env_path = repo_root / "environment_dev.yml"
    if dev_env_path.is_file():
        dev_env_text = dev_env_path.read_text(encoding="utf-8")
        match = re.search(r"ruff==([0-9]+\.[0-9]+\.[0-9]+)", dev_env_text)
        if match:
            ruff_versions["environment_dev.yml"] = match.group(1)

    unique_ruff = sorted(set(ruff_versions.values()))
    if len(unique_ruff) > 1:
        summary_map = ", ".join(
            f"{src}={ver}" for src, ver in sorted(ruff_versions.items())
        )
        issues.append(f"Mismatched ruff version pins: {summary_map}")

    manifest_path = repo_root / "MANIFEST.in"
    if manifest_path.is_file():
        manifest_text = manifest_path.read_text(encoding="utf-8")
        if "include environment.yml" not in manifest_text:
            issues.append("MANIFEST.in should include environment.yml.")
        elif not (repo_root / "environment.yml").is_file():
            issues.append("MANIFEST.in includes environment.yml, which is missing.")

    details = {"ruff_versions": ruff_versions, "issues": issues}
    if issues:
        return EnvironmentCheckItem(
            name="toolchain_sync",
            status="fail",
            summary=f"Toolchain sync check found {len(issues)} issue(s).",
            details=details,
        )
    ver_note = f"ruff=={unique_ruff[0]}" if unique_ruff else "no ruff pins found"
    return EnvironmentCheckItem(
        name="toolchain_sync",
        status="pass",
        summary=f"Toolchain pins synchronized ({ver_note}) and MANIFEST.in environment.yml verified.",
        details=details,
    )


def check_config_manifests(repo_root: Path) -> EnvironmentCheckItem:
    """Validate bundled YAML/JSON config templates under annolid/configs/."""
    try:
        import yaml
    except ImportError:
        return EnvironmentCheckItem(
            name="config_manifests",
            status="fail",
            summary="PyYAML is required to validate annolid/configs/ manifests.",
        )

    configs_dir = repo_root / "annolid" / "configs"
    if not configs_dir.is_dir():
        return EnvironmentCheckItem(
            name="config_manifests",
            status="fail",
            summary="Missing annolid/configs/ directory.",
            details={"path": str(configs_dir)},
        )

    issues: list[str] = []
    checked_files: list[str] = []
    local_path_re = re.compile(
        r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|[A-Za-z]:\\Users\\)"
    )

    default_cfg_path = configs_dir / "default_config.yaml"
    if not default_cfg_path.is_file():
        issues.append("Missing annolid/configs/default_config.yaml.")

    for cfg_path in sorted(configs_dir.rglob("*")):
        if not cfg_path.is_file() or cfg_path.suffix.lower() not in {
            ".yaml",
            ".yml",
            ".json",
        }:
            continue
        rel = cfg_path.relative_to(repo_root).as_posix()
        checked_files.append(rel)
        try:
            raw_text = cfg_path.read_text(encoding="utf-8")
        except Exception as exc:
            issues.append(f"{rel}: failed to read UTF-8 text ({exc})")
            continue

        if local_path_re.search(raw_text):
            issues.append(f"{rel}: contains machine-local absolute user path")

        try:
            parsed = (
                json.loads(raw_text)
                if cfg_path.suffix.lower() == ".json"
                else yaml.safe_load(raw_text)
            )
        except Exception as exc:
            issues.append(f"{rel}: invalid syntax ({exc})")
            continue

        if cfg_path == default_cfg_path:
            if not isinstance(parsed, dict):
                issues.append(f"{rel}: expected top-level YAML mapping")
            else:
                if parsed.get("validate_label") not in (None, "exact"):
                    issues.append(
                        f"{rel}: unexpected validate_label={parsed.get('validate_label')!r}"
                    )
                if parsed.get("shape_color") not in (None, "auto", "manual"):
                    issues.append(
                        f"{rel}: unexpected shape_color={parsed.get('shape_color')!r}"
                    )
                labels = parsed.get("labels")
                if labels is not None and (
                    not isinstance(labels, list) or len(labels) != len(set(labels))
                ):
                    issues.append(f"{rel}: labels must be null or a unique list")
                ai_cfg = parsed.get("ai")
                if (
                    not isinstance(ai_cfg, dict)
                    or not str(ai_cfg.get("default") or "").strip()
                ):
                    issues.append(f"{rel}: missing non-empty ai.default")
                shortcuts = parsed.get("shortcuts")
                if isinstance(shortcuts, dict):

                    def _tokens(val: Any) -> set[str]:
                        if not val:
                            return set()
                        if isinstance(val, (list, tuple, set)):
                            return {
                                str(x).strip().lower()
                                for x in val
                                if str(x or "").strip()
                            }
                        tok = str(val).strip().lower()
                        return {tok} if tok else set()

                    prev_t = _tokens(shortcuts.get("open_prev"))
                    auto_t = _tokens(shortcuts.get("toggle_auto_save"))
                    if prev_t and auto_t and not prev_t.isdisjoint(auto_t):
                        issues.append(
                            f"{rel}: shortcuts.open_prev conflicts with shortcuts.toggle_auto_save"
                        )

        if cfg_path.parent == configs_dir / "runs" and cfg_path.suffix.lower() in {
            ".yaml",
            ".yml",
        }:
            if not isinstance(parsed, dict):
                issues.append(f"{rel}: run-config template must be a YAML mapping")
            else:
                if not str(parsed.get("model") or "").strip():
                    issues.append(f"{rel}: run-config template missing 'model' key")
                if not any(
                    isinstance(parsed.get(section), dict)
                    for section in ("train", "predict", "models", "hydra")
                ):
                    issues.append(
                        f"{rel}: run-config template missing train/predict/models/hydra section"
                    )

    details = {"files": checked_files, "issues": issues}
    if issues:
        return EnvironmentCheckItem(
            name="config_manifests",
            status="fail",
            summary=f"Config manifest check found {len(issues)} issue(s) across {len(checked_files)} file(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="config_manifests",
        status="pass",
        summary=f"Validated {len(checked_files)} bundled config manifest(s) under annolid/configs/.",
        details=details,
    )


def run_repo_environment_checks(repo_root: Path) -> EnvironmentCheckReport:
    """Run all static repository environment manifest checks."""
    checks = (
        check_pyproject_metadata(repo_root),
        check_requirements_txt_sync(repo_root),
        check_capabilities_sync(repo_root),
        check_conda_environment_manifests(repo_root),
        check_config_manifests(repo_root),
        check_docker_manifests(repo_root),
        check_toolchain_sync(repo_root),
        check_python_min_syntax(repo_root),
    )
    ok = all(item.status != "fail" for item in checks)
    env_summary = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": sys.platform,
        "arch": platform.machine(),
        "repo_root": str(repo_root),
    }
    return EnvironmentCheckReport(
        ok=ok,
        mode="repo",
        environment=env_summary,
        checks=checks,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Annolid repository manifest and runtime environment checks."
    )
    parser.add_argument(
        "--mode",
        choices=("repo", "runtime", "all"),
        default="all",
        help="Check scope: 'repo' (static manifests), 'runtime' (active venv), or 'all'.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory for static checks.",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Skip Qt/GUI binding and import checks during runtime checks.",
    )
    parser.add_argument(
        "--expect-lean",
        action="store_true",
        help="Assert heavy optional ML/viewer packages are absent in a lean .[gui] install.",
    )
    parser.add_argument(
        "--strict-pip-check",
        action="store_true",
        help="Run `uv pip check` / `pip check` across the entire Python environment.",
    )
    parser.add_argument(
        "--skip-cli-smoke",
        action="store_true",
        help="Skip subprocess smoke checks for `annolid` and `annolid-run`.",
    )
    parser.add_argument(
        "--gui-smoke",
        action="store_true",
        help="Boot the Annolid GUI headlessly under QT_QPA_PLATFORM=offscreen.",
    )
    parser.add_argument(
        "--require-ffmpeg",
        action="store_true",
        help="Fail instead of warning when no FFmpeg binary is detected.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.expanduser().resolve()
    all_checks: list[EnvironmentCheckItem] = []
    env_summary: dict[str, Any] = {}

    if args.mode in {"repo", "all"}:
        repo_report = run_repo_environment_checks(repo_root)
        env_summary.update(repo_report.environment)
        all_checks.extend(repo_report.checks)

    if args.mode in {"runtime", "all"}:
        runtime_report = run_runtime_environment_checks(
            require_gui=not bool(args.no_gui),
            expect_lean=bool(args.expect_lean),
            strict_pip_check=bool(args.strict_pip_check),
            skip_cli_smoke=bool(args.skip_cli_smoke),
            gui_smoke=bool(args.gui_smoke),
            require_ffmpeg=bool(args.require_ffmpeg),
        )
        env_summary.update(runtime_report.environment)
        all_checks.extend(runtime_report.checks)

    combined = EnvironmentCheckReport(
        ok=all(item.status != "fail" for item in all_checks),
        mode=args.mode,
        environment=env_summary,
        checks=tuple(all_checks),
    )

    if args.json:
        print(json.dumps(combined.to_dict(), indent=2))
    else:
        print(format_environment_report(combined))
    return 0 if combined.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
