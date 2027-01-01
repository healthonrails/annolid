"""Pure helpers for WebViewerWidget: console filtering, URL/PDF classification,
local markdown rendering, and context-menu payload sanitization.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import html
import logging
import mimetypes
import os
import re
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from qtpy import QtCore

from annolid.utils.safe_http import (
    build_http_request,
    is_blocked_internal_hostname,
    is_blocked_ip,
    normalize_ip,
    parse_ip_literal,
    read_bounded,
    safe_urlopen,
)

logger = logging.getLogger(__name__)

try:
    import markdown as _markdown  # type: ignore
except Exception:
    _markdown = None

_MAX_CONTEXT_MENU_TEXT_CHARS = 8192
_MAX_CONTEXT_MENU_IMAGE_URL_CHARS = 4096
_MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS = 2_000_000
_MAX_CONTEXT_MENU_IMAGE_BYTES = 15 * 1024 * 1024
_MAX_CONTEXT_MENU_IMAGE_PIXELS = 2048 * 2048
_LOCAL_MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdown", ".mkdn"}
_SAFE_EXTERNAL_FILE_SUFFIXES = frozenset(
    {
        ".html",
        ".htm",
        ".md",
        ".markdown",
        ".pdf",
        ".txt",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".svg",
    }
)
_CLOUD_METADATA_HOSTS = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "fd00:ec2::254",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
    }
)
_CHROMIUM_PDF_EXTENSION_HOST = "mhjfbmdgcfjbbpaeojofohoefgiehjai"
_UNSAFE_HTML_TAGS = frozenset(
    {
        "script",
        "iframe",
        "frame",
        "frameset",
        "object",
        "embed",
        "applet",
        "form",
        "meta",
        "base",
        "link",
        "style",
        "svg",
        "math",
        "foreignobject",
    }
)
_URL_BEARING_HTML_ATTRS = frozenset(
    {"href", "src", "action", "xlink:href", "poster", "background"}
)
_UNSAFE_URL_SCHEMES_RE = re.compile(
    r"^(?:javascript|vbscript|data:text/html|data:application/xhtml|data:image/svg\+xml)",
    re.IGNORECASE,
)
_PMC_HOST = "pmc.ncbi.nlm.nih.gov"
_ARXIV_HOSTS = frozenset({"arxiv.org", "www.arxiv.org", "export.arxiv.org"})
_THIRD_PARTY_AD_ANALYTICS_DOMAINS = {
    "connect.facebook.net",
    "doubleclick.net",
    "securepubads.g.doubleclick.net",
    "www.googletagservices.com",
}


def _console_source_domain(source_id: str) -> str:
    raw = str(source_id or "").strip()
    if not raw:
        return "unknown"
    try:
        host = str(urllib.parse.urlparse(raw).netloc or "").strip().lower()
    except Exception:
        host = ""
    return host or "unknown"


def _is_third_party_ad_or_analytics_source(source_id: str) -> bool:
    domain = _console_source_domain(source_id)
    return any(
        domain == known_domain or domain.endswith(f".{known_domain}")
        for known_domain in _THIRD_PARTY_AD_ANALYTICS_DOMAINS
    )


def _is_ignorable_js_console_message(message: str, source_id: str = "") -> bool:
    value = str(message or "").strip().lower()
    if not value:
        return True
    noisy_exact = {
        "error",
        "[object object]",
    }
    if value in noisy_exact:
        return True
    noisy_markers = (
        "unrecognized feature: 'attribution-reporting'",
        "unrecognized feature: 'browsing-topics'",
        "deprecated api for given entry type",
        "window.webkitstorageinfo is deprecated",
        "three.webglprogram: gl.getprograminfolog() warning",
        "crossmark script out of date",
        "failed to find a valid digest in the 'integrity' attribute for resource",
        "uncaught referenceerror: solvesimplechallenge is not defined",
        "uncaught typeerror: cannot read property 'style' of undefined",
        "atom change detected, updating - store value:",
        "rangeerror: value longoffset out of range for intl.datetimeformat options property timezonename",
        "was preloaded using link preload but not used within a few seconds from the window's load event",
        # QtWebEngine CSP warnings about external site CSP headers (not our code)
        "the source list for content security policy directive",
        "contains an invalid source",
        # Common external page JavaScript errors that are not actionable
        "uncaught referenceerror: _d is not defined",
        # CORS errors for external site fonts - these are external site issues, not actionable
        "access to font at",
        "has been blocked by cors policy",
        "no 'access-control-allow-origin' header is present on the requested resource",
    )
    if any(marker in value for marker in noisy_markers):
        return True

    # External ad and analytics libraries frequently log policy/deprecation
    # advisories for the site being viewed. They are not actionable for Annolid.
    if _is_third_party_ad_or_analytics_source(source_id):
        third_party_ad_markers = (
            "[meta pixel]",
            "removed parameters from custom data due to potential violations",
            "pubadsservice.settargeting is deprecated",
            "googletag.setconfig({targeting:",
        )
        if any(marker in value for marker in third_party_ad_markers):
            return True

    # Weather.com frequently logs third-party analytics/geolocation/react noise that
    # is non-actionable for Annolid and can overwhelm logs.
    domain = _console_source_domain(source_id)
    if domain == "weather.com" or domain.endswith(".weather.com"):
        weather_patterns = (
            r"identity value for 'email' is falsy",
            r"for 'enrolled-in-experiment'.*schemaversion.*must be a string, number, boolean, or null",
            r"position latitude and/or longitude must both be of type number",
            r"for 'page-viewed'.*must be a string, number, boolean, or null",
            r"for 'module-viewed'.*must be a string, number, boolean, or null",
            r"google accounts sdk is not available",
            r"minified react error #\d+",
            r"geolocation failed in saga: error: geolocation request timed out",
        )
        for pattern in weather_patterns:
            if re.search(pattern, value):
                return True

    return False


def _format_suppressed_console_summary(
    counters: Dict[str, int], *, top_n: int = 3
) -> str:
    if not counters:
        return ""
    items = sorted(counters.items(), key=lambda pair: (-pair[1], pair[0]))
    shown = items[: max(1, int(top_n))]
    return ", ".join(f"{domain}={count}" for domain, count in shown)


def _clamp_text(value: object, *, max_chars: int) -> str:
    text = str(value or "").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _sanitize_image_data_url(value: object) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    if len(raw) > _MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS:
        return ""
    if not raw.lower().startswith("data:image/"):
        return ""
    return raw


def _sanitize_context_menu_image_src(value: object) -> str:
    raw = _clamp_text(value, max_chars=_MAX_CONTEXT_MENU_IMAGE_URL_CHARS)
    if not raw:
        return ""
    if raw.startswith("data:"):
        return raw if _sanitize_image_data_url(raw) else ""
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return ""
    if str(parsed.scheme or "").strip().lower() not in {"http", "https"}:
        return ""
    return raw


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    value = str(data_url or "").strip()
    if not value.startswith("data:"):
        return b"", ""
    match = re.match(r"^data:([^;,]+)?(?:;charset=[^;,]+)?(;base64)?,", value)
    if not match:
        return b"", ""
    mime = str(match.group(1) or "application/octet-stream").strip().lower()
    is_base64 = bool(match.group(2))
    body = value[match.end() :]
    try:
        if is_base64:
            return base64.b64decode(body, validate=False), mime
        return urllib.parse.unquote_to_bytes(body), mime
    except (ValueError, binascii.Error):
        return b"", ""


def _mime_to_suffix(mime: str) -> str:
    value = str(mime or "").strip().lower()
    if value in {"image/jpg", "image/jpeg"}:
        return ".jpg"
    if value == "image/png":
        return ".png"
    if value == "image/webp":
        return ".webp"
    if value == "image/gif":
        return ".gif"
    guessed = mimetypes.guess_extension(value or "")
    return guessed if guessed else ".png"


def _extract_single_word(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    word_chars = (
        r"A-Za-z"
        r"À-ÖØ-öø-ÿ"
        r"Ā-ſ"
        r"Ḁ-ỿ"
        r"\u4e00-\u9fff"
        r"\u3400-\u4dbf"
    )
    cleaned = re.sub(rf"[^{word_chars}'\u2019-]+", " ", raw)
    tokens = [tok for tok in cleaned.strip().split() if tok]
    if len(tokens) != 1:
        return ""
    return tokens[0].strip("'\u2019-").lower()


def _is_exact_pmc_host(parsed: urllib.parse.ParseResult) -> bool:
    if str(parsed.scheme or "").strip().lower() not in {"http", "https"}:
        return False
    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    return hostname == _PMC_HOST


def _is_exact_arxiv_host(parsed: urllib.parse.ParseResult) -> bool:
    if str(parsed.scheme or "").strip().lower() not in {"http", "https"}:
        return False
    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    return hostname in _ARXIV_HOSTS


def _is_pdf_url(url: str) -> bool:
    """Check if the URL points directly to a PDF file.

    ArXiv ``/pdf/`` URLs render via their own viewer and are handled natively
    by the Chromium PDF plugin, so they are *not* flagged here.
    """
    raw = str(url or "").strip()
    url_lower = raw.lower()
    if not url_lower:
        return False
    parsed = urllib.parse.urlparse(raw)
    if _is_exact_arxiv_host(parsed) and str(parsed.path or "").lower().startswith(
        "/pdf/"
    ):
        return False
    return url_lower.endswith(".pdf") or ".pdf?" in url_lower or ".pdf#" in url_lower


def _is_saveable_pdf_url(url: str) -> bool:
    """Check if a URL should expose the Save PDF workflow."""
    raw = str(url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlparse(raw)
    path = str(parsed.path or "").strip().lower()
    return (
        _is_pdf_url(raw)
        or (_is_exact_arxiv_host(parsed) and path.startswith("/pdf/"))
        or (_is_exact_pmc_host(parsed) and "/pdf/" in path)
    )


def _resolve_pdf_download_url(url: str) -> str:
    text = str(url or "").strip()
    if not text:
        return text
    parsed = urllib.parse.urlparse(text)
    path = str(parsed.path or "").strip()

    if _is_exact_pmc_host(parsed):
        article_match = re.search(
            r"^/articles/(PMC\d+)(?:/)?$",
            path,
            re.IGNORECASE,
        )
        if article_match:
            pmcid = str(article_match.group(1) or "").strip().upper()
            return urllib.parse.urlunparse(
                (
                    parsed.scheme or "https",
                    parsed.netloc,
                    f"/articles/{pmcid}/pdf/",
                    "",
                    "",
                    "",
                )
            )
        return text

    if not _is_exact_arxiv_host(parsed):
        return text

    abs_match = re.search(
        r"^/abs/(\d{4}\.\d{4,5}(?:v\d+)?)$",
        path,
        re.IGNORECASE,
    )
    if abs_match:
        arxiv_id = str(abs_match.group(1) or "").strip()
        return urllib.parse.urlunparse(
            (
                parsed.scheme or "https",
                parsed.netloc,
                f"/pdf/{arxiv_id}.pdf",
                "",
                "",
                "",
            )
        )

    pdf_match = re.search(
        r"^/pdf/(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?$",
        path,
        re.IGNORECASE,
    )
    if pdf_match:
        arxiv_id = str(pdf_match.group(1) or "").strip()
        return urllib.parse.urlunparse(
            (
                parsed.scheme or "https",
                parsed.netloc,
                f"/pdf/{arxiv_id}.pdf",
                "",
                "",
                "",
            )
        )
    return text


def _resolve_omnibox_input(text: str) -> str:
    """Resolve address-bar input into a URL, local file path, or search URL."""
    value = str(text or "").strip()
    if not value:
        return ""
    if _resolve_existing_local_file(value) is not None:
        return value
    lowered = value.lower()
    if "://" in value or lowered == "about:blank":
        return value
    has_whitespace = any(ch.isspace() for ch in value)
    host_prefix = value.split("/", 1)[0].split(":", 1)[0].lower()
    if has_whitespace or ("." not in host_prefix and host_prefix != "localhost"):
        return f"https://duckduckgo.com/?q={urllib.parse.quote_plus(value)}"
    return value


def _is_local_markdown_path(path: Path) -> bool:
    try:
        return path.is_file() and path.suffix.lower() in _LOCAL_MARKDOWN_SUFFIXES
    except Exception:
        return False


def _resolve_case_insensitive_local_file(path: Path) -> Optional[Path]:
    """Resolve an absolute file path using a case-insensitive walk on macOS."""
    if sys.platform != "darwin":
        return None
    try:
        candidate = path.expanduser()
        parts = candidate.parts
        if not parts or parts[0] != "/":
            return None
        cursor = Path("/")
        for part in parts[1:]:
            exact = cursor / part
            if exact.exists():
                cursor = exact
                continue
            if not cursor.exists() or not cursor.is_dir():
                return None
            lowered = part.lower()
            matched = None
            for child in cursor.iterdir():
                if child.name.lower() == lowered:
                    matched = child
                    break
            if matched is None:
                return None
            cursor = matched
        if cursor.exists() and cursor.is_file():
            return cursor.resolve()
    except Exception:
        return None
    return None


def _resolve_existing_local_file(value: str) -> Optional[Path]:
    text = str(value or "").strip()
    if not text or "\x00" in text:
        return None
    try:
        direct = Path(text).expanduser()
        if direct.exists() and direct.is_file():
            return direct.resolve()
    except (OSError, ValueError):
        direct = None
    if direct is not None:
        resolved_direct = _resolve_case_insensitive_local_file(direct)
        if resolved_direct is not None:
            return resolved_direct
    parsed = QtCore.QUrl(text)
    if parsed.isValid() and parsed.scheme().lower() == "file":
        local_text = str(parsed.toLocalFile() or "").strip()
        if local_text and "\x00" not in local_text:
            try:
                candidate = Path(local_text).expanduser()
                if candidate.exists() and candidate.is_file():
                    return candidate.resolve()
            except (OSError, ValueError):
                candidate = None
            if candidate is not None:
                resolved_candidate = _resolve_case_insensitive_local_file(candidate)
                if resolved_candidate is not None:
                    return resolved_candidate
    return None


def _is_cloud_metadata_host(hostname: str) -> bool:
    normalized = str(hostname or "").strip().lower().rstrip(".")
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if not normalized:
        return False
    if normalized in _CLOUD_METADATA_HOSTS:
        return True
    addr = parse_ip_literal(normalized)
    if addr is not None:
        return str(normalize_ip(addr)) in _CLOUD_METADATA_HOSTS
    return False


def _is_public_http_origin(url: str) -> bool:
    raw = str(url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlparse(raw)
    scheme = str(parsed.scheme or "").strip().lower()
    if scheme not in {"http", "https"}:
        return False
    host = str(parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if is_blocked_internal_hostname(host, allow_loopback=False):
        return False
    addr = parse_ip_literal(host)
    if addr is not None and is_blocked_ip(addr, allow_loopback=False):
        return False
    return True


def _should_allow_webengine_navigation(
    target_url: str,
    *,
    current_url: str = "",
    is_user_typed: bool = False,
    is_main_frame: bool = True,
) -> bool:
    """Decide whether an embedded QtWebEngine navigation request should proceed."""
    raw = str(target_url or "").strip()
    if not raw:
        return False
    lowered = raw.lower()
    if lowered == "about:blank" or lowered.startswith("about:blank#"):
        return True

    parsed = urllib.parse.urlparse(raw)
    scheme = str(parsed.scheme or "").strip().lower()
    if scheme == "blob":
        return True
    if scheme == "data":
        return lowered.startswith("data:image/") or lowered.startswith(
            "data:application/pdf"
        )
    if scheme == "chrome-extension":
        host = str(parsed.hostname or "").strip().lower()
        return (not is_main_frame) and host == _CHROMIUM_PDF_EXTENSION_HOST
    if scheme == "file":
        current_scheme = str(
            urllib.parse.urlparse(str(current_url or "").strip()).scheme or ""
        ).lower()
        if current_scheme in {"http", "https"} and not is_user_typed:
            return False
        return True
    if scheme not in {"http", "https"}:
        return False

    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False
    if _is_cloud_metadata_host(hostname):
        return False

    is_internal_target = is_blocked_internal_hostname(hostname, allow_loopback=False)
    if is_internal_target and not is_user_typed and _is_public_http_origin(current_url):
        return False
    return True


def _should_allow_webengine_request(
    target_url: str,
    *,
    first_party_url: str = "",
) -> bool:
    """Decide whether an embedded QtWebEngine subresource/network request may proceed.

    Blocks cloud metadata endpoints unconditionally and blocks public web pages
    from initiating subresource requests (fetch/XHR/img/script/iframe) to
    private, internal, loopback, or local ``file://`` targets.
    """
    raw = str(target_url or "").strip()
    if not raw:
        return False
    lowered = raw.lower()
    if lowered == "about:blank" or lowered.startswith("about:blank#"):
        return True

    parsed = urllib.parse.urlparse(raw)
    scheme = str(parsed.scheme or "").strip().lower()
    if scheme in {"blob", "data", "chrome-extension", "devtools"}:
        return True
    if scheme == "file":
        if _is_public_http_origin(first_party_url):
            return False
        return True
    if scheme not in {"http", "https", "ws", "wss"}:
        return False

    hostname = str(parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        return False
    if _is_cloud_metadata_host(hostname):
        return False

    if is_blocked_internal_hostname(
        hostname, allow_loopback=False
    ) and _is_public_http_origin(first_party_url):
        return False
    return True


def _is_safe_external_browser_url(
    url: str,
    *,
    allow_local_docs: bool = False,
) -> bool:
    """Return True if ``url`` is safe to hand off to the OS browser/opener."""
    raw = str(url or "").strip()
    if not raw or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return False
    parsed = urllib.parse.urlparse(raw)
    scheme = str(parsed.scheme or "").strip().lower()
    if scheme in {"http", "https"}:
        hostname = str(parsed.hostname or "").strip()
        return bool(hostname)
    if allow_local_docs and scheme == "file":
        local_text = ""
        with contextlib.suppress(Exception):
            local_text = str(QtCore.QUrl(raw).toLocalFile() or "").strip()
        if not local_text:
            local_text = urllib.parse.unquote(str(parsed.path or "").strip())
        if not local_text:
            return False
        candidate = Path(local_text)
        if candidate.suffix.lower() not in _SAFE_EXTERNAL_FILE_SUFFIXES:
            return False
        if candidate.exists() and candidate.is_dir():
            return False
        return True
    return False


def _build_unique_output_path(
    output_dir: Path,
    stem: str,
    suffix: str,
    *,
    default_stem: str = "download",
) -> Path:
    """Return a non-colliding file path inside ``output_dir`` with UUID fallback."""
    safe_stem = "".join(
        ch if (ch.isalnum() or ch in {"-", "_"}) else "_"
        for ch in str(stem or default_stem)
    ).strip("._")
    if not safe_stem:
        safe_stem = default_stem
    norm_suffix = str(suffix or "").strip()
    if norm_suffix and not norm_suffix.startswith("."):
        norm_suffix = f".{norm_suffix}"
    path = output_dir / f"{safe_stem}{norm_suffix}"
    if not path.exists():
        return path
    for idx in range(2, 1000):
        candidate = output_dir / f"{safe_stem}_{idx}{norm_suffix}"
        if not candidate.exists():
            return candidate
    return output_dir / f"{safe_stem}_{uuid.uuid4().hex[:8]}{norm_suffix}"


def _prune_stale_web_images(
    directory: Path,
    *,
    prefix: str = "annolid_web_image_",
    max_age_seconds: float = 86400.0,
    max_entries: int = 64,
) -> None:
    if max_age_seconds <= 0:
        return
    cutoff = time.time() - float(max_age_seconds)
    try:
        entries = list(directory.iterdir())
    except OSError:
        return
    checked = 0
    for entry in entries:
        if checked >= max_entries:
            break
        if not entry.name.startswith(prefix):
            continue
        checked += 1
        with contextlib.suppress(OSError):
            if entry.is_file() and entry.stat().st_mtime < cutoff:
                entry.unlink()


def _fetch_remote_context_image(
    image_src: str,
    *,
    urlopen_func: Optional[Callable[..., Any]] = None,
) -> tuple[str, str]:
    """Fetch a remote context-menu image safely and persist it privately (0600)."""
    src = str(image_src or "").strip()
    if not src:
        return "", "No image found at the clicked location."
    try:
        parsed = urllib.parse.urlparse(src)
    except Exception:
        return "", "Selected image URL is invalid."
    scheme = str(parsed.scheme or "").strip().lower()
    if scheme not in {"http", "https"}:
        return "", f"Unsupported image URL scheme: {scheme or 'unknown'}"

    try:
        req = build_http_request(
            src,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                )
            },
            allow_private=False,
        )
        with safe_urlopen(
            req,
            timeout=30,
            allow_private=False,
            urlopen_func=urlopen_func or urllib.request.urlopen,
        ) as response:
            content_type = (
                str(response.headers.get("content-type") or "")
                .split(";", 1)[0]
                .strip()
                .lower()
            )
            raw = read_bounded(
                response,
                _MAX_CONTEXT_MENU_IMAGE_BYTES,
                label="Selected image",
            )
        if not raw:
            return "", "Selected image URL returned no data."
        if content_type and not content_type.startswith("image/"):
            return "", "Selected URL did not return an image."
        return _write_private_web_image(raw, content_type)
    except ValueError as exc:
        return "", str(exc)
    except Exception as exc:
        return "", f"Failed to fetch selected image: {exc}"


def _write_private_web_image(
    raw: bytes,
    mime: str,
    *,
    base_dir: Optional[Path] = None,
    max_age_seconds: float = 86400.0,
) -> tuple[str, str]:
    """Persist context-menu image bytes under a private user directory (0600)."""
    target_dir: Optional[Path] = None
    if base_dir is not None:
        target_dir = Path(base_dir).expanduser()
    else:
        try:
            from annolid.infrastructure.agent_workspace import (
                get_agent_workspace_path,
            )

            target_dir = get_agent_workspace_path() / "screenshots" / "web"
        except Exception:
            target_dir = None

    if target_dir is not None:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(target_dir, 0o700)
            _prune_stale_web_images(target_dir, max_age_seconds=max_age_seconds)
        except OSError:
            target_dir = None

    mkstemp_kwargs: dict[str, object] = {
        "prefix": "annolid_web_image_",
        "suffix": _mime_to_suffix(mime),
    }
    if target_dir is not None:
        mkstemp_kwargs["dir"] = str(target_dir)

    fd, path = tempfile.mkstemp(**mkstemp_kwargs)  # type: ignore[arg-type]
    try:
        with contextlib.suppress(OSError):
            os.chmod(path, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        return path, ""
    except Exception as exc:
        with contextlib.suppress(OSError):
            os.remove(path)
        return "", f"Failed to save selected image: {exc}"


def _sanitize_rendered_markdown_html(rendered_html: str) -> str:
    """Strip active script/embed elements and dangerous attributes from rendered HTML."""
    raw = str(rendered_html or "")
    if not raw.strip():
        return raw
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        BeautifulSoup = None  # type: ignore[assignment]

    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in list(soup.find_all(_UNSAFE_HTML_TAGS)):
            tag.decompose()
        for tag in soup.find_all(True):
            for attr_name in list(tag.attrs.keys()):
                lowered_name = str(attr_name or "").strip().lower()
                if lowered_name.startswith("on") or lowered_name in {
                    "srcdoc",
                    "formaction",
                }:
                    del tag.attrs[attr_name]
                    continue
                if lowered_name in _URL_BEARING_HTML_ATTRS:
                    raw_val = tag.attrs.get(attr_name)
                    if isinstance(raw_val, list):
                        val_text = " ".join(str(item) for item in raw_val)
                    else:
                        val_text = str(raw_val or "")
                    compact = re.sub(r"[\x00-\x20]+", "", val_text).strip()
                    if _UNSAFE_URL_SCHEMES_RE.match(compact):
                        del tag.attrs[attr_name]
        return str(soup)

    # Regex fallback if BeautifulSoup is unavailable in a minimal install.
    cleaned = re.sub(
        r"<(script|iframe|frame|frameset|object|embed|applet|form|style)\b[^>]*>.*?</\1>",
        "",
        raw,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"<(?:script|iframe|frame|frameset|object|embed|applet|form|meta|base|link|style)\b[^>]*/?>",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"""\s+on[a-z0-9_-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"""(\s+(?:href|src|action|xlink:href)\s*=\s*)(["'])\s*(?:javascript|vbscript|data:text/html)[^"']*\2""",
        r"\1\2#\2",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned


def _render_markdown_document(text: str) -> tuple[str, str]:
    raw_text = str(text or "").strip()
    if not raw_text:
        return "<p><em>Empty document.</em></p>", ""
    if _markdown is not None:
        try:
            markdown_engine = _markdown.Markdown(
                extensions=["extra", "sane_lists", "tables", "fenced_code", "toc"],
                output_format="html5",
            )
            rendered = markdown_engine.convert(raw_text)
            toc_html = str(getattr(markdown_engine, "toc", "") or "").strip()
            if rendered:
                return (
                    _sanitize_rendered_markdown_html(rendered),
                    _sanitize_rendered_markdown_html(toc_html),
                )
        except (
            ImportError,
            ValueError,
            TypeError,
            AttributeError,
            RuntimeError,
            KeyError,
            LookupError,
        ):
            logger.debug(
                "Markdown rendering failed; falling back to plain preformatted HTML",
                exc_info=True,
            )
    return f'<pre class="annolid-markdown-plain">{html.escape(raw_text)}</pre>', ""


def _build_local_markdown_view_html(*, source_path: Path, markdown_text: str) -> str:
    resolved = Path(source_path).expanduser().resolve()
    title = html.escape(resolved.name or "Markdown", quote=True)
    path_text = html.escape(str(resolved), quote=True)
    modified_text = "unknown"
    with contextlib.suppress(Exception):
        modified_text = time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(resolved.stat().st_mtime),
        )
    base_url = QtCore.QUrl.fromLocalFile(str(resolved.parent))
    if not base_url.path().endswith("/"):
        base_url.setPath(base_url.path() + "/")
    base_href = html.escape(base_url.toString(), quote=True)
    modified_escaped = html.escape(modified_text, quote=True)
    body_html, toc_html = _render_markdown_document(markdown_text)
    toc_fallback = (
        '<p class="annolid-markdown-toc-empty">No section headings found.</p>'
    )
    toc_inner_html = toc_html or toc_fallback
    return f"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src file: data: https: http:; style-src 'unsafe-inline'; font-src data:;" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <base href="{base_href}" />
  <title>{title}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #f4f6f8;
      --bg-top: #f8fafc;
      --panel: #ffffff;
      --panel-strong: #fbfcfd;
      --text: #1f2937;
      --muted: #5b6472;
      --border: #d7dce3;
      --accent: #2563eb;
      --toc-link: #0f172a;
      --toc-hover-bg: #eff6ff;
      --quote-text: #374151;
      --table-head-bg: #f8fafc;
      --table-zebra-bg: #fbfdff;
      --img-border: #e5e7eb;
      --code-bg: #eef2f7;
      --shadow: 0 20px 60px rgba(15, 23, 42, 0.08);
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0f172a;
        --bg-top: #111827;
        --panel: #1e293b;
        --panel-strong: #172033;
        --text: #e2e8f0;
        --muted: #94a3b8;
        --border: #334155;
        --accent: #60a5fa;
        --toc-link: #e2e8f0;
        --toc-hover-bg: rgba(96, 165, 250, 0.14);
        --quote-text: #cbd5e1;
        --table-head-bg: #0f172a;
        --table-zebra-bg: rgba(255, 255, 255, 0.03);
        --img-border: #334155;
        --code-bg: #0f172a;
        --shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
      }}
    }}
    html, body {{
      margin: 0;
      min-height: 100%;
      background:
        radial-gradient(circle at top right, rgba(37, 99, 235, 0.08), transparent 28%),
        linear-gradient(180deg, var(--bg-top) 0%, var(--bg) 100%);
      color: var(--text);
      font-family: "Avenir Next", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
      line-height: 1.6;
    }}
    .annolid-markdown-shell {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 32px 24px 72px;
      display: grid;
      grid-template-columns: minmax(0, 250px) minmax(0, 1fr);
      gap: 20px;
      align-items: start;
    }}
    .annolid-markdown-header {{
      background: linear-gradient(180deg, var(--panel) 0%, var(--panel-strong) 100%);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: var(--shadow);
      padding: 18px 20px;
      margin-bottom: 12px;
      grid-column: 1 / -1;
    }}
    .annolid-markdown-title {{
      font-size: 22px;
      font-weight: 700;
      margin: 0 0 6px;
      letter-spacing: -0.01em;
      font-family: "Georgia", "Iowan Old Style", "Times New Roman", serif;
    }}
    .annolid-markdown-path {{
      font-size: 12px;
      color: var(--muted);
      word-break: break-all;
    }}
    .annolid-markdown-meta {{
      margin-top: 8px;
      color: var(--muted);
      font-size: 12px;
    }}
    .annolid-markdown-toc {{
      position: sticky;
      top: 14px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      box-shadow: var(--shadow);
      padding: 14px 14px 10px;
    }}
    .annolid-markdown-toc-title {{
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin-bottom: 10px;
      font-weight: 700;
    }}
    .annolid-markdown-toc-empty {{
      color: var(--muted);
      font-size: 13px;
      margin: 0;
    }}
    .annolid-markdown-toc .toc {{
      font-size: 13px;
    }}
    .annolid-markdown-toc .toc > ul {{
      list-style: none;
      padding: 0;
      margin: 0;
      display: grid;
      gap: 6px;
    }}
    .annolid-markdown-toc .toc > ul > li {{
      margin: 0;
      padding: 0;
    }}
    .annolid-markdown-toc .toc ul ul {{
      padding-left: 12px;
      margin-top: 6px;
      display: grid;
      gap: 6px;
    }}
    .annolid-markdown-toc .toc a {{
      color: var(--toc-link);
      text-decoration: none;
      border-radius: 8px;
      padding: 4px 6px;
      display: inline-block;
      line-height: 1.35;
    }}
    .annolid-markdown-toc .toc a:hover {{
      background: var(--toc-hover-bg);
      color: var(--accent);
    }}
    .annolid-markdown-body {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: var(--shadow);
      padding: 28px 30px;
      overflow-wrap: anywhere;
      min-width: 0;
    }}
    .annolid-markdown-body h1,
    .annolid-markdown-body h2,
    .annolid-markdown-body h3,
    .annolid-markdown-body h4,
    .annolid-markdown-body h5,
    .annolid-markdown-body h6 {{
      line-height: 1.25;
      margin-top: 1.4em;
      margin-bottom: 0.6em;
      letter-spacing: -0.02em;
    }}
    .annolid-markdown-body h1 {{
      font-size: 2.1em;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.35em;
    }}
    .annolid-markdown-body h2 {{
      font-size: 1.6em;
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.25em;
    }}
    .annolid-markdown-body p,
    .annolid-markdown-body ul,
    .annolid-markdown-body ol,
    .annolid-markdown-body blockquote,
    .annolid-markdown-body pre,
    .annolid-markdown-body table {{
      margin-top: 0;
      margin-bottom: 1em;
    }}
    .annolid-markdown-body a {{
      color: var(--accent);
      text-decoration: none;
    }}
    .annolid-markdown-body a:hover {{
      text-decoration: underline;
    }}
    .annolid-markdown-body blockquote {{
      border-left: 4px solid rgba(37, 99, 235, 0.35);
      background: rgba(37, 99, 235, 0.05);
      padding: 0.75em 1em;
      border-radius: 10px;
      color: var(--quote-text);
    }}
    .annolid-markdown-body code {{
      background: var(--code-bg);
      padding: 0.15em 0.35em;
      border-radius: 6px;
      font-size: 0.94em;
    }}
    .annolid-markdown-body pre {{
      background: #0f172a;
      color: #e2e8f0;
      padding: 1em 1.1em;
      border-radius: 12px;
      overflow: auto;
    }}
    .annolid-markdown-body pre code {{
      background: transparent;
      padding: 0;
      color: inherit;
    }}
    .annolid-markdown-body table {{
      border-collapse: collapse;
      display: block;
      overflow: auto;
      max-width: 100%;
    }}
    .annolid-markdown-body th,
    .annolid-markdown-body td {{
      border: 1px solid var(--border);
      padding: 0.45em 0.7em;
      vertical-align: top;
    }}
    .annolid-markdown-body th {{
      background: var(--table-head-bg);
      font-weight: 700;
    }}
    .annolid-markdown-body tr:nth-child(even) td {{
      background: var(--table-zebra-bg);
    }}
    .annolid-markdown-body img {{
      max-width: 100%;
      height: auto;
      border-radius: 8px;
      border: 1px solid var(--img-border);
    }}
    .annolid-markdown-plain {{
      white-space: pre-wrap;
      word-break: break-word;
    }}
    @media (max-width: 960px) {{
      .annolid-markdown-shell {{
        grid-template-columns: minmax(0, 1fr);
      }}
      .annolid-markdown-toc {{
        position: static;
      }}
      .annolid-markdown-body {{
        padding: 22px 18px;
      }}
      .annolid-markdown-title {{
        font-size: 20px;
      }}
    }}
  </style>
</head>
<body>
  <main class="annolid-markdown-shell">
    <header class="annolid-markdown-header">
      <h1 class="annolid-markdown-title">{title}</h1>
      <div class="annolid-markdown-path">{path_text}</div>
      <div class="annolid-markdown-meta">Last modified: {modified_escaped}</div>
    </header>
    <aside class="annolid-markdown-toc" id="annolid-markdown-toc">
      <div class="annolid-markdown-toc-title">On This Page</div>
      {toc_inner_html}
    </aside>
    <article class="annolid-markdown-body">
      {body_html}
    </article>
  </main>
</body>
</html>
    """.strip()


__all__ = [
    "_LOCAL_MARKDOWN_SUFFIXES",
    "_MAX_CONTEXT_MENU_IMAGE_BYTES",
    "_MAX_CONTEXT_MENU_IMAGE_DATA_URL_CHARS",
    "_MAX_CONTEXT_MENU_IMAGE_PIXELS",
    "_MAX_CONTEXT_MENU_IMAGE_URL_CHARS",
    "_MAX_CONTEXT_MENU_TEXT_CHARS",
    "_THIRD_PARTY_AD_ANALYTICS_DOMAINS",
    "_build_local_markdown_view_html",
    "_build_unique_output_path",
    "_clamp_text",
    "_console_source_domain",
    "_decode_data_url",
    "_extract_single_word",
    "_fetch_remote_context_image",
    "_format_suppressed_console_summary",
    "_is_exact_arxiv_host",
    "_is_exact_pmc_host",
    "_is_ignorable_js_console_message",
    "_is_local_markdown_path",
    "_is_pdf_url",
    "_is_safe_external_browser_url",
    "_is_saveable_pdf_url",
    "_is_third_party_ad_or_analytics_source",
    "_mime_to_suffix",
    "_prune_stale_web_images",
    "_render_markdown_document",
    "_resolve_case_insensitive_local_file",
    "_resolve_existing_local_file",
    "_resolve_omnibox_input",
    "_resolve_pdf_download_url",
    "_sanitize_context_menu_image_src",
    "_sanitize_image_data_url",
    "_sanitize_rendered_markdown_html",
    "_should_allow_webengine_navigation",
    "_should_allow_webengine_request",
    "_write_private_web_image",
]
