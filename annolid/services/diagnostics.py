"""Secret-redacted diagnostics, runtime audit, and support bundle generation.

Uses only stdlib + lightweight metadata inspection so it works cleanly in lean
and frozen Annolid installations without importing PyTorch, Qt, or Pandas.
"""

from __future__ import annotations

from datetime import datetime, timezone
import faulthandler
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional
import zipfile

from annolid.utils.log_paths import resolve_annolid_logs_root
from annolid.version import get_version

__all__ = [
    "collect_diagnostics_report",
    "enable_crash_faulthandler",
    "export_diagnostics_bundle",
    "format_diagnostics_summary",
    "redact_secrets_in_object",
    "redact_secrets_in_text",
]

_SECRET_KEY_MARKERS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "passwd",
    "private_key",
    "credential",
    "authorization",
    "cookie",
    "session_key",
    "signing_key",
    "client_secret",
    "refresh_token",
    "access_token",
)

_SECRET_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?i)\b(?:sk-(?:ant-|proj-|svcacct-|or-)?|xai-|nvapi-|gsk_)[A-Za-z0-9_-]{12,}\b"
        ),
        "[REDACTED_API_KEY]",
    ),
    (
        re.compile(
            r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{20,})\b"
        ),
        "[REDACTED_GH_TOKEN]",
    ),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b"), "[REDACTED_TOKEN]"),
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED_TOKEN]"),
    (
        re.compile(r"(?i)(https?://[^/\s:@]+:)([^/\s@]+)(@)"),
        r"\1[REDACTED_PASS]\3",
    ),
    (
        re.compile(
            r"(?i)([?&](?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|token|key|secret|password|auth)=)([^&#\s]+)"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|SIGNING_KEY))\s*=\s*([^\s'\"#]+)"
        ),
        r"\1=[REDACTED]",
    ),
)

_INSPECTED_DISTRIBUTIONS: tuple[str, ...] = (
    "annolid",
    "numpy",
    "opencv-contrib-python",
    "opencv-python",
    "PySide6-Essentials",
    "PySide6-Addons",
    "PySide6-WebEngine",
    "PySide6",
    "qtpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "matplotlib",
    "torch",
    "torchvision",
    "onnxruntime",
    "onnxruntime-gpu",
    "ultralytics",
    "transformers",
    "shapely",
    "pycocotools",
    "pynwb",
    "mujoco",
)

_FAULTHANDLER_FH: Any = None


def _looks_like_secret_key(key: str) -> bool:
    low = str(key or "").strip().lower().replace("-", "_")
    return any(marker in low for marker in _SECRET_KEY_MARKERS)


def redact_secrets_in_text(text: str) -> str:
    """Scrub common API keys, bearer tokens, basic-auth URLs, and env assignments."""
    cleaned = str(text or "")
    for pat, repl in _SECRET_TEXT_PATTERNS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def redact_secrets_in_object(obj: Any) -> Any:
    """Recursively redact secret-looking keys and token strings inside JSON-like objects."""
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _looks_like_secret_key(key_str):
                out[key_str] = "[REDACTED]" if v not in (None, "") else v
            else:
                out[key_str] = redact_secrets_in_object(v)
        return out
    if isinstance(obj, list):
        return [redact_secrets_in_object(item) for item in obj]
    if isinstance(obj, tuple):
        return [redact_secrets_in_object(item) for item in obj]
    if isinstance(obj, str):
        return redact_secrets_in_text(obj)
    return obj


def _collect_installed_packages() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for dist_name in _INSPECTED_DISTRIBUTIONS:
        try:
            versions[dist_name] = metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            versions[dist_name] = None
    return versions


def _collect_redacted_config(config_path: Path) -> Optional[Dict[str, Any]]:
    if not config_path.is_file():
        return None
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return redact_secrets_in_object(raw)
    except Exception as exc:
        return {"_read_error": str(exc)}


def _collect_recent_log_tails(
    logs_root: Path, *, max_files: int = 3, max_lines: int = 200
) -> List[Dict[str, Any]]:
    if not logs_root.is_dir():
        return []
    candidates = sorted(
        (p for p in logs_root.rglob("*.log") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[: max(1, int(max_files))]
    out: List[Dict[str, Any]] = []
    limit = max(1, int(max_lines))
    for log_file in candidates:
        try:
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = [redact_secrets_in_text(ln) for ln in lines[-limit:]]
            out.append(
                {
                    "file": log_file.name,
                    "line_count": len(lines),
                    "tail": tail,
                }
            )
        except OSError as exc:
            out.append({"file": log_file.name, "error": str(exc), "tail": []})
    return out


def collect_diagnostics_report(
    *,
    include_logs: bool = True,
    max_log_lines: int = 200,
    config_root: Optional[Path] = None,
    logs_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Collect a secret-redacted runtime & configuration diagnostics report."""
    annolid_dir = (
        Path(config_root).expanduser()
        if config_root is not None
        else Path.home() / ".annolid"
    )
    resolved_logs = (
        Path(logs_root).expanduser()
        if logs_root is not None
        else resolve_annolid_logs_root()
    )

    cap_summary: Dict[str, Any] = {}
    try:
        from annolid.infrastructure.capabilities import (
            check_capability,
            list_capabilities,
        )

        for name in list_capabilities():
            st = check_capability(name)
            cap_summary[name] = {
                "available": bool(getattr(st, "available", False)),
                "missing": list(getattr(st, "missing_imports", ()) or ()),
            }
    except Exception as exc:
        cap_summary = {"_error": str(exc)}

    safe_env = {
        k: redact_secrets_in_text(os.environ.get(k, ""))
        for k in (
            "QT_API",
            "QT_QPA_PLATFORM",
            "MPLBACKEND",
            "ANNOLID_PRODUCTION_MODE",
            "ANNOLID_DISABLE_BOT_AUTOSTART",
            "ANNOLID_LOG_TO_FILE",
            "CUDA_VISIBLE_DEVICES",
        )
        if k in os.environ
    }

    report: Dict[str, Any] = {
        "schema": "annolid_diagnostics/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "annolid_version": str(get_version() or "0.0.0"),
        "python": {
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "executable_name": Path(sys.executable).name,
            "frozen": bool(getattr(sys, "frozen", False)),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "packages": _collect_installed_packages(),
        "capabilities": cap_summary,
        "environment": safe_env,
        "configs": {
            "llm_settings": _collect_redacted_config(annolid_dir / "llm_settings.json"),
            "agent_config": _collect_redacted_config(annolid_dir / "config.json"),
        },
        "recent_logs": (
            _collect_recent_log_tails(resolved_logs, max_lines=max_log_lines)
            if include_logs
            else []
        ),
    }
    return report


def format_diagnostics_summary(report: Mapping[str, Any]) -> str:
    """Format a human-readable diagnostics summary suitable for terminal or bug reports."""
    py = report.get("python") or {}
    plat = report.get("platform") or {}
    pkgs = report.get("packages") or {}
    caps = report.get("capabilities") or {}
    avail_caps = sorted(
        k for k, v in caps.items() if isinstance(v, Mapping) and v.get("available")
    )
    missing_caps = sorted(
        k for k, v in caps.items() if isinstance(v, Mapping) and not v.get("available")
    )
    installed_pkgs = [f"{k}=={v}" for k, v in sorted(pkgs.items()) if v]
    lines = [
        f"Annolid Diagnostics Report (v{report.get('annolid_version', 'unknown')})",
        f"Generated: {report.get('generated_at_utc', '')}",
        f"Python: {py.get('version', '?')} ({py.get('implementation', '?')}, frozen={py.get('frozen', False)})",
        f"Platform: {plat.get('system', '?')} {plat.get('release', '')} ({plat.get('machine', '?')}, CPUs={plat.get('cpu_count', '?')})",
        f"Installed key packages ({len(installed_pkgs)}): {', '.join(installed_pkgs)}",
        f"Available capabilities ({len(avail_caps)}): {', '.join(avail_caps)}",
        f"Unavailable capabilities ({len(missing_caps)}): {', '.join(missing_caps)}",
    ]
    return "\n".join(lines) + "\n"


def export_diagnostics_bundle(
    output_zip: str | Path,
    *,
    include_logs: bool = True,
    max_log_lines: int = 200,
    config_root: Optional[Path] = None,
    logs_root: Optional[Path] = None,
) -> Path:
    """Atomically write a redacted ZIP support bundle for bug reports."""
    dst = Path(output_zip).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    report = collect_diagnostics_report(
        include_logs=include_logs,
        max_log_lines=max_log_lines,
        config_root=config_root,
        logs_root=logs_root,
    )
    summary_text = format_diagnostics_summary(report)
    log_sections: List[str] = []
    for item in report.get("recent_logs") or ():
        fname = item.get("file", "unknown.log")
        log_sections.append(f"=== {fname} ===")
        log_sections.extend(item.get("tail") or ())
        log_sections.append("")

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "diagnostics_report.json",
                json.dumps(report, indent=2, sort_keys=True),
            )
            zf.writestr("summary.txt", summary_text)
            if log_sections:
                zf.writestr("recent_logs.txt", "\n".join(log_sections))
        if os.name != "nt":
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        os.replace(tmp_path, dst)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return dst


def enable_crash_faulthandler(log_dir: Optional[Path] = None) -> Optional[Path]:
    """Enable Python's native crash traceback handler (SIGSEGV/SIGABRT/SIGFPE)."""
    global _FAULTHANDLER_FH
    try:
        target_dir = (
            Path(log_dir).expanduser()
            if log_dir is not None
            else resolve_annolid_logs_root() / "crashes"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        crash_file = target_dir / f"annolid_crash_{stamp}.log"
        fh = crash_file.open("a", encoding="utf-8")
        if _FAULTHANDLER_FH is not None:
            try:
                _FAULTHANDLER_FH.close()
            except OSError:
                pass
        _FAULTHANDLER_FH = fh
        faulthandler.enable(file=fh, all_threads=True)
        return crash_file
    except OSError:
        return None
