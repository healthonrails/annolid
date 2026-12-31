"""Runtime environment diagnostics and verification helpers for Annolid."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
from importlib import metadata as importlib_metadata
from importlib import util as importlib_util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from typing import Any, Callable, Sequence

MIN_PYTHON_VERSION: tuple[int, int] = (3, 10)

CORE_IMPORT_MODULES: tuple[str, ...] = (
    "numpy",
    "cv2",
    "yaml",
    "PIL",
    "shapely",
    "jsonschema",
    "pycocotools",
    "psutil",
    "annolid.version",
    "annolid.main",
    "annolid.engine.cli",
    "annolid.gui.launcher",
    "annolid.infrastructure.capabilities",
    "annolid.infrastructure.runtime",
)

GUI_IMPORT_MODULES: tuple[str, ...] = (
    "qtpy",
    "PySide6.QtCore",
    "PySide6.QtWidgets",
    "annolid.gui.app",
    "annolid.gui.window_base",
)

LEAN_ENTRYPOINTS: tuple[str, ...] = (
    "annolid.core.agent.tools",
    "annolid.colab.service",
    "annolid.sim2real",
    "annolid.services.training_monitor_cli",
    "annolid.gui.widgets.audio",
    "annolid.gui.widgets.ai_chat_widget",
    "annolid.annotation.polygons",
)

LEAN_DISALLOWED_OPTIONAL_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "torchaudio",
    "ultralytics",
    "matplotlib",
    "scipy",
    "sklearn",
    "skimage",
    "h5py",
    "gdown",
    "tensorboard",
    "openai",
    "anthropic",
    "lancedb",
    "pyarrow",
    "tantivy",
    "fitz",
    "pymupdf",
    "pyvips",
    "openslide",
    "ffpyplayer",
    "onnxruntime",
    "transformers",
    "diffusers",
    "accelerate",
    "safetensors",
    "sounddevice",
    "librosa",
    "numba",
    "pocket_tts",
    "neutts",
    "PySide6.QtWebEngineWidgets",
)

QT_BINDING_DISTS: tuple[str, ...] = (
    "PySide6-Essentials",
    "PySide6",
    "PyQt6",
    "PyQt5",
)

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


@dataclass(frozen=True)
class EnvironmentCheckItem:
    """Single deterministic check result."""

    name: str
    status: str  # "pass" | "warn" | "fail" | "skip"
    summary: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class EnvironmentCheckReport:
    """Aggregated environment verification report."""

    ok: bool
    mode: str
    environment: dict[str, Any]
    checks: tuple[EnvironmentCheckItem, ...]

    def to_dict(self) -> dict[str, Any]:
        counts = {
            "pass": sum(1 for item in self.checks if item.status == "pass"),
            "warn": sum(1 for item in self.checks if item.status == "warn"),
            "fail": sum(1 for item in self.checks if item.status == "fail"),
            "skip": sum(1 for item in self.checks if item.status == "skip"),
        }
        return {
            "ok": self.ok,
            "mode": self.mode,
            "counts": counts,
            "environment": dict(self.environment),
            "checks": [item.to_dict() for item in self.checks],
        }


def _normalize_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def _find_spec_safe(module_name: str) -> object | None:
    try:
        return importlib_util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None


def _isolated_subprocess_env(temp_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["HOME"] = str(temp_home)
    env["USERPROFILE"] = str(temp_home)
    env["XDG_CONFIG_HOME"] = str(temp_home / ".config")
    env["XDG_DATA_HOME"] = str(temp_home / ".local" / "share")
    env["XDG_CACHE_HOME"] = str(temp_home / ".cache")
    env["APPDATA"] = str(temp_home / "AppData" / "Roaming")
    env["LOCALAPPDATA"] = str(temp_home / "AppData" / "Local")
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["MPLBACKEND"] = "Agg"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def check_python_version(
    *,
    version_info: tuple[int, int, int] | None = None,
    min_version: tuple[int, int] = MIN_PYTHON_VERSION,
) -> EnvironmentCheckItem:
    """Verify the active Python interpreter satisfies Annolid's minimum version."""
    actual = (
        version_info
        if version_info is not None
        else (
            sys.version_info.major,
            sys.version_info.minor,
            sys.version_info.micro,
        )
    )
    actual_str = ".".join(str(part) for part in actual)
    min_str = ".".join(str(part) for part in min_version)
    if (actual[0], actual[1]) >= min_version:
        return EnvironmentCheckItem(
            name="python_version",
            status="pass",
            summary=f"Python {actual_str} satisfies >={min_str}.",
            details={"actual": actual_str, "minimum": min_str},
        )
    return EnvironmentCheckItem(
        name="python_version",
        status="fail",
        summary=f"Python {actual_str} is below required minimum >={min_str}.",
        details={"actual": actual_str, "minimum": min_str},
    )


def _evaluate_requirement_string(
    raw_requirement: str,
    *,
    installed_versions: dict[str, str],
) -> tuple[str | None, str | None]:
    """Return ``(missing_or_conflict_reason, pkg_name)`` for a base requirement."""
    try:
        from packaging.requirements import Requirement
        from packaging.version import InvalidVersion, Version

        req = Requirement(raw_requirement)
        if req.marker is not None:
            # Skip optional-extra requirements; only evaluate base environment markers.
            marker_str = str(req.marker)
            if "extra ==" in marker_str or "extra==" in marker_str:
                return None, None
            if not req.marker.evaluate():
                return None, None
        norm = _normalize_dist_name(req.name)
        installed = installed_versions.get(norm)
        if installed is None:
            return f"missing required package: {raw_requirement}", req.name
        if req.specifier:
            try:
                if not req.specifier.contains(Version(installed), prereleases=True):
                    return (
                        f"version mismatch for {req.name}: installed {installed}, "
                        f"requires {req.specifier}",
                        req.name,
                    )
            except InvalidVersion:
                return None, req.name
        return None, req.name
    except ImportError:
        # Pure-stdlib fallback when `packaging` is not installed.
        base_part, sep, marker_part = raw_requirement.partition(";")
        if sep and "extra" in marker_part:
            return None, None
        match = _REQ_NAME_RE.match(base_part)
        if not match:
            return None, None
        pkg_name = match.group(1)
        norm = _normalize_dist_name(pkg_name)
        if norm not in installed_versions:
            return f"missing required package: {raw_requirement}", pkg_name
        return None, pkg_name


def check_package_metadata(*, require_gui: bool = True) -> EnvironmentCheckItem:
    """Verify installed `annolid` metadata, version sync, and base requirements."""
    from annolid.version import __version__ as source_version

    try:
        dist = importlib_metadata.distribution("annolid")
    except importlib_metadata.PackageNotFoundError:
        return EnvironmentCheckItem(
            name="package_metadata",
            status="fail",
            summary="Distribution metadata for 'annolid' is not installed.",
            details={
                "source_version": source_version,
                "hint": 'Install with: python -m pip install -e ".[gui]"',
            },
        )

    installed_version = str(dist.version or "").strip()
    issues: list[str] = []
    if installed_version != source_version:
        issues.append(
            f"installed metadata version ({installed_version}) != "
            f"annolid.version.__version__ ({source_version})"
        )

    installed_versions: dict[str, str] = {}
    for item in importlib_metadata.distributions():
        raw_name = item.metadata.get("Name")
        if raw_name:
            installed_versions[_normalize_dist_name(raw_name)] = str(item.version or "")

    checked_base: list[str] = []
    for raw_req in dist.requires or ():
        problem, pkg_name = _evaluate_requirement_string(
            raw_req,
            installed_versions=installed_versions,
        )
        if pkg_name:
            checked_base.append(pkg_name)
        if problem:
            issues.append(problem)

    detected_qt: list[str] = [
        qt_name
        for qt_name in QT_BINDING_DISTS
        if _normalize_dist_name(qt_name) in installed_versions
    ]
    if require_gui and not detected_qt:
        issues.append(
            "no Qt binding distribution detected "
            '(install GUI extra with: python -m pip install "annolid[gui]")'
        )

    details = {
        "installed_version": installed_version,
        "source_version": source_version,
        "checked_base_requirements": len(checked_base),
        "detected_qt_bindings": detected_qt,
        "issues": issues,
    }
    if issues:
        return EnvironmentCheckItem(
            name="package_metadata",
            status="fail",
            summary=f"Package metadata check found {len(issues)} issue(s).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="package_metadata",
        status="pass",
        summary=(
            f"annolid {installed_version} metadata and "
            f"{len(checked_base)} base requirement(s) verified."
        ),
        details=details,
    )


def check_core_imports(
    *,
    check_gui: bool = True,
    importer: Callable[[str], Any] | None = None,
) -> EnvironmentCheckItem:
    """Verify core and optional GUI modules import cleanly."""
    import_fn = importer or importlib.import_module
    targets = list(CORE_IMPORT_MODULES)
    if check_gui:
        targets.extend(GUI_IMPORT_MODULES)

    failures: dict[str, str] = {}
    for module_name in targets:
        try:
            import_fn(module_name)
        except Exception as exc:
            failures[module_name] = f"{type(exc).__name__}: {exc}"

    if failures:
        failed_list = ", ".join(sorted(failures))
        return EnvironmentCheckItem(
            name="core_imports",
            status="fail",
            summary=f"Failed to import {len(failures)} module(s): {failed_list}",
            details={"checked": len(targets), "failures": failures},
        )
    scope = "core/GUI" if check_gui else "core"
    return EnvironmentCheckItem(
        name="core_imports",
        status="pass",
        summary=f"Imported all {len(targets)} {scope} module(s) cleanly.",
        details={"checked": len(targets), "gui_checked": check_gui},
    )


def check_lean_boundary(
    *,
    find_spec: Callable[[str], object | None] | None = None,
    importer: Callable[[str], Any] | None = None,
) -> EnvironmentCheckItem:
    """Verify a lean `annolid[gui]` install excludes heavy optional packages and imports cleanly."""
    finder = find_spec or _find_spec_safe
    import_fn = importer or importlib.import_module

    unexpected = [
        mod for mod in LEAN_DISALLOWED_OPTIONAL_MODULES if finder(mod) is not None
    ]
    entrypoint_failures: dict[str, str] = {}
    for mod in LEAN_ENTRYPOINTS:
        try:
            import_fn(mod)
        except Exception as exc:
            entrypoint_failures[mod] = f"{type(exc).__name__}: {exc}"

    details = {
        "unexpected_optional_modules": unexpected,
        "entrypoint_failures": entrypoint_failures,
        "checked_optional_modules": len(LEAN_DISALLOWED_OPTIONAL_MODULES),
        "checked_entrypoints": len(LEAN_ENTRYPOINTS),
    }
    if unexpected or entrypoint_failures:
        parts: list[str] = []
        if unexpected:
            parts.append(f"unexpected optional module(s): {', '.join(unexpected)}")
        if entrypoint_failures:
            parts.append(
                f"lean entrypoint import error(s): {', '.join(sorted(entrypoint_failures))}"
            )
        return EnvironmentCheckItem(
            name="lean_boundary",
            status="fail",
            summary="; ".join(parts),
            details=details,
        )
    return EnvironmentCheckItem(
        name="lean_boundary",
        status="pass",
        summary=(
            f"Lean install verified: 0/{len(LEAN_DISALLOWED_OPTIONAL_MODULES)} "
            f"heavy optional packages present; {len(LEAN_ENTRYPOINTS)} entrypoints imported."
        ),
        details=details,
    )


def check_pip_consistency(
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    uv_binary: str | None = None,
) -> EnvironmentCheckItem:
    """Check installed environment dependency consistency via `uv pip check` or `pip check`."""
    from annolid.infrastructure.capabilities import _find_uv_binary

    resolved_uv = uv_binary if uv_binary is not None else _find_uv_binary()
    if resolved_uv:
        cmd = [resolved_uv, "pip", "check", "--python", sys.executable]
        tool_name = "uv pip check"
    elif _find_spec_safe("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "check"]
        tool_name = "pip check"
    else:
        return EnvironmentCheckItem(
            name="pip_consistency",
            status="fail",
            summary="Neither `uv` nor `pip` is available to verify installed dependency consistency.",
            details={"python_executable": sys.executable},
        )

    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except Exception as exc:
        return EnvironmentCheckItem(
            name="pip_consistency",
            status="fail",
            summary=f"{tool_name} failed to execute: {exc}",
            details={"command": cmd},
        )

    combined = "\n".join(
        line
        for line in ((proc.stdout or "").strip(), (proc.stderr or "").strip())
        if line
    )
    if proc.returncode == 0:
        return EnvironmentCheckItem(
            name="pip_consistency",
            status="pass",
            summary=f"{tool_name} passed with no broken dependency requirements.",
            details={"command": cmd, "output": combined},
        )
    lines = [line for line in combined.splitlines() if line.strip()]
    return EnvironmentCheckItem(
        name="pip_consistency",
        status="fail",
        summary=f"{tool_name} reported {len(lines) or 1} dependency issue(s).",
        details={"command": cmd, "returncode": proc.returncode, "output": combined},
    )


def _find_console_script(name: str) -> str | None:
    search_dirs: list[Path] = []
    # Preserve symlinked venv directory (do NOT resolve sys.executable).
    exe_dir = Path(sys.executable).parent
    search_dirs.append(exe_dir)
    scripts_path = sysconfig.get_path("scripts")
    if scripts_path:
        scripts_dir = Path(scripts_path)
        if scripts_dir not in search_dirs:
            search_dirs.append(scripts_dir)

    for directory in search_dirs:
        for candidate in (directory / name, directory / f"{name}.exe"):
            if candidate.is_file():
                return str(candidate)
    return shutil.which(name)


def check_cli_entrypoints(
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    timeout_seconds: int = 60,
) -> EnvironmentCheckItem:
    """Verify `annolid` and `annolid-run` CLI entrypoints execute cleanly."""
    from annolid.version import __version__ as expected_version

    scripts_found = {
        "annolid": _find_console_script("annolid"),
        "annolid-run": _find_console_script("annolid-run"),
    }
    missing_scripts = [name for name, path in scripts_found.items() if not path]

    commands: Sequence[tuple[str, list[str]]] = (
        (
            "annolid --version",
            [sys.executable, "-m", "annolid.gui.launcher", "--version"],
        ),
        ("annolid --help", [sys.executable, "-m", "annolid.gui.launcher", "--help"]),
        ("annolid-run --help", [sys.executable, "-m", "annolid.engine.cli", "--help"]),
        (
            "annolid-run runtime status --json",
            [sys.executable, "-m", "annolid.engine.cli", "runtime", "status", "--json"],
        ),
        (
            "annolid-run list-models",
            [sys.executable, "-m", "annolid.engine.cli", "list-models"],
        ),
    )

    failures: list[str] = []
    if missing_scripts:
        failures.append(f"missing console script(s): {', '.join(missing_scripts)}")

    results_summary: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="annolid-env-cli-") as tmp_dir:
        env = _isolated_subprocess_env(Path(tmp_dir))
        for label, cmd in commands:
            try:
                proc = runner(
                    cmd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_seconds,
                    check=False,
                )
            except Exception as exc:
                failures.append(f"{label}: {exc}")
                results_summary[label] = {"returncode": -1, "error": str(exc)}
                continue

            results_summary[label] = {"returncode": proc.returncode}
            if proc.returncode != 0:
                stderr_tail = (
                    (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
                )
                failures.append(
                    f"{label} exited with {proc.returncode}: {' | '.join(stderr_tail)}"
                )
                continue

            if label == "annolid --version":
                reported = (proc.stdout or "").strip()
                results_summary[label]["version"] = reported
                if reported != expected_version:
                    failures.append(
                        f"annolid --version returned {reported!r}, expected {expected_version!r}"
                    )
            elif label == "annolid-run runtime status --json":
                try:
                    payload = json.loads(proc.stdout or "")
                    if not isinstance(payload, dict) or "capabilities" not in payload:
                        failures.append(
                            "annolid-run runtime status --json missing 'capabilities' key"
                        )
                except json.JSONDecodeError as exc:
                    failures.append(
                        f"annolid-run runtime status --json returned invalid JSON: {exc}"
                    )
            elif label == "annolid-run list-models":
                try:
                    payload = json.loads(proc.stdout or "")
                    if not isinstance(payload, list) or not payload:
                        failures.append(
                            "annolid-run list-models returned empty or non-list JSON"
                        )
                    else:
                        results_summary[label]["model_count"] = len(payload)
                except json.JSONDecodeError as exc:
                    failures.append(
                        f"annolid-run list-models returned invalid JSON: {exc}"
                    )

    details = {
        "console_scripts": scripts_found,
        "commands": results_summary,
        "failures": failures,
    }
    if failures:
        return EnvironmentCheckItem(
            name="cli_entrypoints",
            status="fail",
            summary=f"CLI entrypoint smoke check failed ({len(failures)} issue(s)).",
            details=details,
        )
    return EnvironmentCheckItem(
        name="cli_entrypoints",
        status="pass",
        summary=f"Verified {len(commands)} CLI command(s) and console entrypoints.",
        details=details,
    )


def check_gui_smoke(
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    exit_ms: int = 250,
    timeout_seconds: int = 60,
) -> EnvironmentCheckItem:
    """Boot the Annolid GUI headlessly under Qt offscreen and verify clean exit."""
    cmd = [sys.executable, "-m", "annolid.gui.launcher"]
    with tempfile.TemporaryDirectory(prefix="annolid-env-gui-") as tmp_dir:
        env = _isolated_subprocess_env(Path(tmp_dir))
        env["ANNOLID_SMOKE_TEST_EXIT_MS"] = str(max(50, int(exit_ms)))
        try:
            proc = runner(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except Exception as exc:
            return EnvironmentCheckItem(
                name="gui_smoke",
                status="fail",
                summary=f"Headless GUI smoke launch failed to execute: {exc}",
                details={"command": cmd},
            )

    if proc.returncode == 0:
        return EnvironmentCheckItem(
            name="gui_smoke",
            status="pass",
            summary="Headless Annolid GUI booted and exited cleanly under QT_QPA_PLATFORM=offscreen.",
            details={"command": cmd, "returncode": proc.returncode},
        )
    stderr_tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-10:]
    return EnvironmentCheckItem(
        name="gui_smoke",
        status="fail",
        summary=f"Headless GUI smoke launch exited with code {proc.returncode}.",
        details={
            "command": cmd,
            "returncode": proc.returncode,
            "output_tail": stderr_tail,
        },
    )


def check_external_tools(*, require_ffmpeg: bool = False) -> EnvironmentCheckItem:
    """Probe FFmpeg and optional Docker availability from the host environment."""
    from annolid.infrastructure.docker_runtime import probe_docker_runtime

    system_ffmpeg = shutil.which("ffmpeg")
    bundled_ffmpeg: str | None = None
    try:
        import imageio_ffmpeg

        candidate = imageio_ffmpeg.get_ffmpeg_exe()
        if candidate and Path(candidate).is_file():
            bundled_ffmpeg = str(candidate)
    except Exception:
        bundled_ffmpeg = None

    docker_status = probe_docker_runtime(timeout_s=2.0)

    details = {
        "system_ffmpeg": system_ffmpeg,
        "imageio_ffmpeg": bundled_ffmpeg,
        "docker": docker_status.to_dict(),
    }
    docker_note = (
        f"Docker {docker_status.server_version or 'daemon'} available"
        if docker_status.available
        else f"Docker sandbox unavailable ({docker_status.reason})"
    )
    if system_ffmpeg or bundled_ffmpeg:
        source = "system PATH" if system_ffmpeg else "imageio-ffmpeg"
        return EnvironmentCheckItem(
            name="external_tools",
            status="pass",
            summary=f"FFmpeg available via {source}; {docker_note}.",
            details=details,
        )
    return EnvironmentCheckItem(
        name="external_tools",
        status="fail" if require_ffmpeg else "warn",
        summary=f"FFmpeg binary not detected on PATH or via imageio-ffmpeg; {docker_note}.",
        details=details,
    )


def run_runtime_environment_checks(
    *,
    require_gui: bool = True,
    expect_lean: bool = False,
    strict_pip_check: bool = False,
    skip_cli_smoke: bool = False,
    gui_smoke: bool = False,
    require_ffmpeg: bool = False,
) -> EnvironmentCheckReport:
    """Execute runtime environment verification checks and return a structured report."""
    from annolid.infrastructure.capabilities import detect_accelerator_summary

    env_summary = detect_accelerator_summary()
    checks: list[EnvironmentCheckItem] = [
        check_python_version(),
        check_package_metadata(require_gui=require_gui),
        check_core_imports(check_gui=require_gui),
    ]
    if expect_lean:
        checks.append(check_lean_boundary())
    if strict_pip_check:
        checks.append(check_pip_consistency())
    if not skip_cli_smoke:
        checks.append(check_cli_entrypoints())
    if gui_smoke:
        checks.append(check_gui_smoke())
    checks.append(check_external_tools(require_ffmpeg=require_ffmpeg))

    ok = all(item.status != "fail" for item in checks)
    return EnvironmentCheckReport(
        ok=ok,
        mode="runtime",
        environment=env_summary,
        checks=tuple(checks),
    )


def format_environment_report(report: EnvironmentCheckReport) -> str:
    """Render a concise human-readable text summary of an environment report."""
    env = report.environment
    py_ver = env.get("python_version", "unknown")
    plat = env.get("platform", sys.platform)
    arch = env.get("arch", "unknown")
    accel = env.get("accelerator")
    header_meta = f"Python {py_ver} | platform={plat} | arch={arch}"
    if accel:
        header_meta += f" | accelerator={accel}"
    lines = [
        f"Annolid Environment Check ({report.mode})",
        header_meta,
        "-" * 72,
    ]
    for item in report.checks:
        badge = item.status.upper()
        lines.append(f"[{badge:<4}] {item.name}: {item.summary}")
        if item.status == "fail":
            issues = item.details.get("issues") or item.details.get("failures")
            if isinstance(issues, list):
                for issue in issues[:10]:
                    lines.append(f"       - {issue}")
            elif isinstance(issues, dict):
                for key, val in list(issues.items())[:10]:
                    lines.append(f"       - {key}: {val}")
            output_tail = item.details.get("output_tail")
            if isinstance(output_tail, list) and output_tail:
                for tail_line in output_tail[-5:]:
                    lines.append(f"       | {tail_line}")
            raw_output = item.details.get("output")
            if isinstance(raw_output, str) and raw_output.strip():
                for out_line in raw_output.strip().splitlines()[:10]:
                    lines.append(f"       | {out_line}")
    lines.append("-" * 72)
    verdict = "PASSED" if report.ok else "FAILED"
    lines.append(f"Result: {verdict}")
    return "\n".join(lines)
