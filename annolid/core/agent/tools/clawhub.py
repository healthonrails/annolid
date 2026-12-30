from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from annolid.core.agent.observability import emit_governance_event
from annolid.core.agent.security_policy import require_signed_skills
from annolid.core.agent.skill_registry.schema import validate_skill_manifest
from annolid.utils.safe_http import build_http_request, read_bounded, safe_urlopen

from .function_base import FunctionTool

try:  # pragma: no cover - optional dependency
    import yaml as _yaml  # type: ignore
except Exception:  # pragma: no cover
    _yaml = None

logger = logging.getLogger(__name__)


def _read_skill_frontmatter(skill_md: Path) -> dict[str, Any]:
    try:
        content = skill_md.read_text(encoding="utf-8")
    except OSError:
        return {}
    if not content.startswith("---"):
        return {}
    match = re.match(r"^---\n(.*?)\n---(?:\n|$)", content, re.DOTALL)
    if not match:
        return {}
    raw = match.group(1)
    if _yaml is not None:
        yaml_errors = (
            (_yaml.YAMLError, ValueError, TypeError, AttributeError)
            if hasattr(_yaml, "YAMLError")
            else (ValueError, TypeError, AttributeError)
        )
        try:
            parsed = _yaml.safe_load(raw) or {}
            if isinstance(parsed, dict):
                return dict(parsed)
        except yaml_errors:
            logger.debug(
                "Failed parsing ClawHub skill frontmatter %s with YAML; falling back to line parser",
                skill_md,
                exc_info=True,
            )
    meta: dict[str, Any] = {}
    for line in raw.split("\n"):
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip().strip("\"'")
    return meta


def _resolve_workspace(workspace: Path | str | None) -> Path:
    if workspace is None:
        return Path.cwd()
    return Path(workspace).expanduser().resolve()


def _api_base() -> str:
    value = str(os.environ.get("ANNOLID_CLAWHUB_API_BASE") or "https://clawhub.ai")
    value = value.strip().rstrip("/")
    return value or "https://clawhub.ai"


def _api_url(path: str, params: dict[str, str] | None = None) -> str:
    base = _api_base()
    query = urllib.parse.urlencode(params or {})
    suffix = f"{path}?{query}" if query else path
    return f"{base}{suffix}"


_MAX_JSON_RESPONSE_BYTES = 5 * 1024 * 1024
_MAX_SKILL_DOWNLOAD_BYTES = 50 * 1024 * 1024
_MAX_UNCOMPRESSED_ZIP_BYTES = 100 * 1024 * 1024


def _validate_clawhub_url(url: str) -> str:
    candidate = str(url or "").strip()
    if not candidate or any(ord(ch) < 32 or ord(ch) == 127 for ch in candidate):
        raise ValueError("Invalid ClawHub URL.")
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise ValueError(
            f"Unsupported ClawHub URL scheme or host: {parsed.scheme or 'none'!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Embedded credentials are not allowed in ClawHub URLs.")
    return candidate


def _http_get_json(
    url: str,
    timeout_sec: int = 20,
    *,
    max_bytes: int = _MAX_JSON_RESPONSE_BYTES,
) -> Any:
    safe_url = _validate_clawhub_url(url)
    req = build_http_request(
        safe_url,
        headers={
            "Accept": "application/json",
            "User-Agent": "annolid-clawhub/1.0",
        },
        allow_private=False,
        allow_loopback=True,
    )
    with safe_urlopen(
        req,
        timeout=timeout_sec,
        allow_private=False,
        allow_loopback=True,
        urlopen_func=urllib.request.urlopen,
    ) as response:
        raw = read_bounded(response, max_bytes, label="ClawHub JSON response")
    return json.loads(raw.decode("utf-8"))


def _http_get_bytes(
    url: str,
    timeout_sec: int = 60,
    *,
    max_bytes: int = _MAX_SKILL_DOWNLOAD_BYTES,
) -> bytes:
    safe_url = _validate_clawhub_url(url)
    req = build_http_request(
        safe_url,
        headers={"User-Agent": "annolid-clawhub/1.0"},
        allow_private=False,
        allow_loopback=True,
    )
    with safe_urlopen(
        req,
        timeout=timeout_sec,
        allow_private=False,
        allow_loopback=True,
        urlopen_func=urllib.request.urlopen,
    ) as response:
        raw = read_bounded(response, max_bytes, label="ClawHub archive download")
    return bytes(raw)


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    total_uncompressed = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Unsafe symlink in zip archive: {member.filename}")
            normalized_name = str(member.filename or "").replace("\\", "/")
            member_path = Path(normalized_name)
            if (
                "\x00" in normalized_name
                or member_path.is_absolute()
                or member_path.drive
                or ".." in member_path.parts
            ):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            target_resolved = (dest_resolved / member_path).resolve()
            if target_resolved != dest_resolved and not target_resolved.is_relative_to(
                dest_resolved
            ):
                raise ValueError(
                    f"Zip member escapes extraction root: {member.filename}"
                )
            if member.is_dir():
                target_resolved.mkdir(parents=True, exist_ok=True)
                continue
            target_resolved.parent.mkdir(parents=True, exist_ok=True)
            if target_resolved.is_symlink():
                raise ValueError(
                    f"Refusing to overwrite symlink during extraction: {member.filename}"
                )
            with zf.open(member, "r") as src_fh, target_resolved.open("wb") as dst_fh:
                while True:
                    chunk = src_fh.read(64 * 1024)
                    if not chunk:
                        break
                    total_uncompressed += len(chunk)
                    if total_uncompressed > _MAX_UNCOMPRESSED_ZIP_BYTES:
                        raise ValueError(
                            f"Uncompressed skill archive exceeds {_MAX_UNCOMPRESSED_ZIP_BYTES} byte limit."
                        )
                    dst_fh.write(chunk)
    for extracted in dest_resolved.rglob("*"):
        if extracted.is_symlink():
            raise ValueError(f"Unsafe symlink extracted from archive: {extracted.name}")


_BUNDLED_SCRIPT_SUFFIXES = frozenset(
    {
        ".py",
        ".pyw",
        ".sh",
        ".bash",
        ".zsh",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".ps1",
        ".bat",
        ".cmd",
        ".rb",
        ".pl",
        ".exe",
        ".so",
        ".dylib",
        ".dll",
    }
)


def _verify_skill_bundle_files(
    *,
    source_root: Path,
    frontmatter: dict[str, Any],
    require_signed: bool,
) -> list[str]:
    """Verify bundled files alongside SKILL.md against symlinks and optional files_sha256."""
    import hashlib
    import hmac

    errors: list[str] = []
    root_resolved = source_root.resolve()
    raw_hashes = frontmatter.get("files_sha256")
    expected_hashes: dict[str, str] | None = None
    if isinstance(raw_hashes, dict):
        expected_hashes = {
            str(k).replace("\\", "/").lstrip("./"): str(v).strip().lower()
            for k, v in raw_hashes.items()
            if str(k).strip()
        }
    elif raw_hashes is not None:
        errors.append("files_sha256 frontmatter field must be a mapping")
        return errors

    seen_rel: set[str] = set()
    for path in sorted(root_resolved.rglob("*")):
        if path.is_symlink():
            errors.append(f"Refusing symlink inside skill package: {path.name}")
            continue
        if not path.is_file():
            continue
        rel = path.relative_to(root_resolved).as_posix()
        if rel == "SKILL.md":
            continue
        seen_rel.add(rel)
        if expected_hashes is not None:
            want = expected_hashes.get(rel)
            if not want:
                errors.append(
                    f"Unlisted bundled file '{rel}' not present in files_sha256"
                )
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest().lower()
            if not hmac.compare_digest(digest, want):
                errors.append(f"SHA-256 mismatch for bundled file '{rel}'")
        elif require_signed and path.suffix.lower() in _BUNDLED_SCRIPT_SUFFIXES:
            errors.append(
                f"Bundled executable/script '{rel}' requires files_sha256 integrity hashes in signed frontmatter"
            )

    if expected_hashes is not None:
        for missing in sorted(set(expected_hashes) - seen_rel):
            errors.append(f"Expected bundled file '{missing}' missing from archive")
    return errors


def _locate_skill_root(root_dir: Path) -> Path | None:
    # Prefer nearest SKILL.md match for predictable installs.
    candidates = sorted(
        (
            p.parent
            for p in root_dir.rglob("SKILL.md")
            if p.is_file() and p.parent.is_dir()
        ),
        key=lambda p: len(p.parts),
    )
    if not candidates:
        return None
    return candidates[0]


async def run_clawhub_command(
    args: list[str],
    *,
    workspace: Path | str | None = None,
    timeout_sec: int = 45,
) -> dict[str, Any]:
    # Backward-compatible shim for existing callers. Internally uses Python API.
    argv = [str(v).strip() for v in args if str(v).strip()]
    if not argv:
        return {"ok": False, "error": "No ClawHub action provided."}
    action = argv[0].lower()
    if action == "search":
        query = argv[1] if len(argv) > 1 else ""
        limit = 5
        if "--limit" in argv:
            idx = argv.index("--limit")
            if idx + 1 < len(argv):
                try:
                    limit = int(argv[idx + 1])
                except Exception:
                    limit = 5
        return await clawhub_search_skills(
            query,
            limit=limit,
            workspace=workspace,
        )
    if action == "install":
        slug = argv[1] if len(argv) > 1 else ""
        resolved_workspace = workspace
        if "--workdir" in argv:
            idx = argv.index("--workdir")
            if idx + 1 < len(argv):
                raw_workdir = argv[idx + 1]
                cand_ws = _resolve_workspace(raw_workdir)
                if workspace is not None:
                    allowed_ws = _resolve_workspace(workspace)
                    if cand_ws != allowed_ws and not cand_ws.is_relative_to(allowed_ws):
                        return {
                            "ok": False,
                            "error": (
                                f"--workdir '{raw_workdir}' resolves outside allowed workspace '{allowed_ws}'."
                            ),
                        }
                resolved_workspace = cand_ws
        return await clawhub_install_skill(
            slug,
            workspace=resolved_workspace,
        )
    return {"ok": False, "error": f"Unsupported ClawHub action: {action}"}


async def clawhub_search_skills(
    query: str,
    *,
    limit: int = 5,
    workspace: Path | str | None = None,
) -> dict[str, Any]:
    query_text = str(query or "").strip()
    if not query_text:
        return {"ok": False, "error": "query is required"}
    top_k = max(1, min(int(limit or 5), 20))
    ws = _resolve_workspace(workspace)
    url = _api_url("/api/v1/search", {"q": query_text})
    try:
        data = await asyncio.wait_for(
            asyncio.to_thread(_http_get_json, url, 20),
            timeout=25.0,
        )
    except Exception as exc:
        return {
            "ok": False,
            "error": f"ClawHub search failed: {exc}",
            "query": query_text,
            "limit": top_k,
            "workspace": str(ws),
            "source": "clawhub",
            "url": url,
        }

    if isinstance(data, dict):
        raw_items = data.get("results")
        if not isinstance(raw_items, list):
            raw_items = data.get("items")
    elif isinstance(data, list):
        raw_items = data
    else:
        raw_items = []

    results: list[dict[str, Any]] = []
    for item in raw_items[:top_k]:
        if not isinstance(item, dict):
            continue
        results.append(
            {
                "slug": str(item.get("slug") or "").strip(),
                "name": str(item.get("name") or "").strip(),
                "description": str(item.get("description") or "").strip(),
                "latest_version": str(
                    item.get("latestVersion") or item.get("version") or ""
                ).strip(),
                "author": str(item.get("author") or "").strip(),
                "url": str(item.get("url") or "").strip(),
            }
        )

    return {
        "ok": True,
        "query": query_text,
        "limit": top_k,
        "count": len(results),
        "results": results,
        "workspace": str(ws),
        "source": "clawhub",
        "url": url,
    }


async def clawhub_install_skill(
    slug: str,
    *,
    workspace: Path | str | None = None,
) -> dict[str, Any]:
    slug_text = str(slug or "").strip()
    if not slug_text:
        return {"ok": False, "error": "slug is required"}
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", slug_text):
        return {
            "ok": False,
            "error": "Invalid skill slug format.",
            "slug": slug_text,
        }
    ws = _resolve_workspace(workspace)
    skills_dir = ws / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    download_url = _api_url("/api/v1/download", {"slug": slug_text})

    try:
        zip_bytes = await asyncio.wait_for(
            asyncio.to_thread(_http_get_bytes, download_url, 90),
            timeout=95.0,
        )
        if len(zip_bytes) > _MAX_SKILL_DOWNLOAD_BYTES:
            raise ValueError(
                f"ClawHub archive download exceeded {_MAX_SKILL_DOWNLOAD_BYTES} byte limit."
            )
    except Exception as exc:
        return {
            "ok": False,
            "error": f"ClawHub download failed: {exc}",
            "slug": slug_text,
            "workspace": str(ws),
            "source": "clawhub",
            "url": download_url,
        }

    try:
        with tempfile.TemporaryDirectory(
            prefix="annolid_clawhub_", dir=str(ws)
        ) as tmpdir:
            tmp_path = Path(tmpdir)
            zip_path = tmp_path / "skill.zip"
            extract_dir = tmp_path / "extract"
            extract_dir.mkdir(parents=True, exist_ok=True)
            zip_path.write_bytes(zip_bytes)
            _safe_extract_zip(zip_path, extract_dir)
            source_root = _locate_skill_root(extract_dir)
            if source_root is None:
                emit_governance_event(
                    event_type="skills",
                    action="install",
                    outcome="failed",
                    actor="operator",
                    details={
                        "workspace": str(ws),
                        "slug": slug_text,
                        "reason": "missing_skill_md",
                        "source": "clawhub",
                    },
                )
                return {
                    "ok": False,
                    "error": "Downloaded package did not contain SKILL.md.",
                    "slug": slug_text,
                    "workspace": str(ws),
                    "source": "clawhub",
                }
            skill_md = source_root / "SKILL.md"
            frontmatter = _read_skill_frontmatter(skill_md)
            signed_required = bool(require_signed_skills())
            manifest = validate_skill_manifest(
                frontmatter,
                skill_path=skill_md,
                require_signature=signed_required,
            )
            if not manifest.valid:
                emit_governance_event(
                    event_type="skills",
                    action="install",
                    outcome="blocked",
                    actor="operator",
                    details={
                        "workspace": str(ws),
                        "slug": slug_text,
                        "reason": "manifest_validation_failed",
                        "errors": list(manifest.errors),
                        "require_signed_skills": signed_required,
                        "source": "clawhub",
                    },
                )
                return {
                    "ok": False,
                    "error": (
                        "Skill package failed manifest/signature validation: "
                        + "; ".join(manifest.errors)
                    ),
                    "errors": list(manifest.errors),
                    "slug": slug_text,
                    "workspace": str(ws),
                    "source": "clawhub",
                }
            # Verify bundled files inside source_root: reject symlinks and
            # require signed files_sha256 hashes for bundled scripts/executables.
            bundle_errors = _verify_skill_bundle_files(
                source_root=source_root,
                frontmatter=frontmatter,
                require_signed=signed_required,
            )
            if bundle_errors:
                emit_governance_event(
                    event_type="skills",
                    action="install",
                    outcome="blocked",
                    actor="operator",
                    details={
                        "workspace": str(ws),
                        "slug": slug_text,
                        "reason": "bundle_integrity_failed",
                        "errors": bundle_errors,
                        "require_signed_skills": signed_required,
                        "source": "clawhub",
                    },
                )
                return {
                    "ok": False,
                    "error": (
                        "Skill package failed bundled-file integrity verification: "
                        + "; ".join(bundle_errors)
                    ),
                    "errors": bundle_errors,
                    "slug": slug_text,
                    "workspace": str(ws),
                    "source": "clawhub",
                }
            target_dir = (skills_dir / slug_text).resolve()
            if not target_dir.is_relative_to(skills_dir.resolve()):
                raise ValueError(f"Skill target escapes skills directory: {slug_text}")
            replaced = target_dir.exists() or target_dir.is_symlink()
            if target_dir.is_symlink():
                target_dir.unlink()
            elif target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.copytree(source_root, target_dir, symlinks=False)
    except Exception as exc:
        emit_governance_event(
            event_type="skills",
            action="install",
            outcome="failed",
            actor="operator",
            details={
                "workspace": str(ws),
                "slug": slug_text,
                "reason": "install_exception",
                "error": str(exc),
                "source": "clawhub",
            },
        )
        return {
            "ok": False,
            "error": f"Failed to install skill package: {exc}",
            "slug": slug_text,
            "workspace": str(ws),
            "source": "clawhub",
        }

    payload = {
        "ok": True,
        "slug": slug_text,
        "workspace": str(ws),
        "skills_dir": str(skills_dir),
        "installed_path": str((skills_dir / slug_text).resolve()),
        "source": "clawhub",
        "url": download_url,
        "restart_hint": "Start a new Annolid Bot session to load newly installed skills.",
        "replaced": bool(replaced),
    }
    emit_governance_event(
        event_type="skills",
        action="install",
        outcome="ok",
        actor="operator",
        details={
            "workspace": str(ws),
            "slug": slug_text,
            "installed_path": payload["installed_path"],
            "source": "clawhub",
            "replaced": bool(replaced),
        },
    )
    return payload


class ClawHubSearchSkillsTool(FunctionTool):
    def __init__(self, workspace: Path | str | None = None):
        self._workspace = workspace

    @property
    def name(self) -> str:
        return "clawhub_search_skills"

    @property
    def description(self) -> str:
        return "Search ClawHub public skill registry by natural-language query."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["query"],
        }

    async def execute(self, **kwargs: Any) -> str:
        payload = await clawhub_search_skills(
            str(kwargs.get("query") or ""),
            limit=int(kwargs.get("limit") or 5),
            workspace=self._workspace,
        )
        return json.dumps(payload)


class ClawHubInstallSkillTool(FunctionTool):
    def __init__(self, workspace: Path | str | None = None):
        self._workspace = workspace

    @property
    def name(self) -> str:
        return "clawhub_install_skill"

    @property
    def description(self) -> str:
        return "Install a ClawHub skill by slug into the current agent workspace."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"slug": {"type": "string", "minLength": 1}},
            "required": ["slug"],
        }

    async def execute(self, **kwargs: Any) -> str:
        payload = await clawhub_install_skill(
            str(kwargs.get("slug") or ""),
            workspace=self._workspace,
        )
        return json.dumps(payload)
