"""Service helpers for generating and authorizing media files for Annolid Bot."""

from __future__ import annotations

from datetime import datetime
import importlib.util
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
from typing import Any, Dict, Mapping, Optional, Sequence

from annolid.infrastructure.agent_workspace import get_agent_workspace_path
from annolid.utils.llm_settings import has_provider_api_key, load_llm_settings

_IMAGE_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify_prompt(prompt: str, max_len: int = 36) -> str:
    cleaned = _SLUG_RE.sub("_", str(prompt or "").strip().lower()).strip("_")
    return (cleaned[:max_len].strip("_")) or "generated"


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def resolve_authorized_image_path(
    raw_path: str,
    *,
    workspace: Optional[Path | str] = None,
    allowed_read_roots: Sequence[str | Path] = (),
) -> tuple[Optional[Path], str]:
    """Resolve and validate a local image path against workspace and allowed read roots."""
    text = str(raw_path or "").strip()
    if not text:
        return None, "Image path is required."
    ws = Path(workspace or get_agent_workspace_path()).expanduser().resolve()
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = ws / candidate
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        return None, f"Invalid image path: {exc}"

    roots: list[Path] = [ws, Path(tempfile.gettempdir()).resolve()]
    home = Path.home()
    for candidate in (
        home / ".gemini" / "antigravity-cli" / "brain",
        home / ".gemini" / "antigravity" / "brain",
    ):
        try:
            expanded = candidate.expanduser()
            if expanded.exists():
                roots.append(expanded.resolve())
        except OSError:
            continue
    for root in allowed_read_roots or ():
        root_text = str(root or "").strip()
        if root_text:
            roots.append(Path(root_text).expanduser().resolve())
    if not any(_is_within_root(resolved, root) for root in roots):
        return (
            None,
            f"Image path '{resolved}' is outside workspace and allowed read roots.",
        )
    if not resolved.exists() or not resolved.is_file():
        return None, f"Image file not found: {resolved}"
    if resolved.suffix.lower() not in _IMAGE_EXTENSIONS:
        return (
            None,
            f"Unsupported image extension '{resolved.suffix}' for {resolved.name}.",
        )
    return resolved, ""


def _resolve_output_image_path(
    *,
    prompt: str,
    workspace: Path,
    output_path: str = "",
) -> Path:
    gen_dir = (workspace / "generated_media").resolve()
    gen_dir.mkdir(parents=True, exist_ok=True)
    raw_out = str(output_path or "").strip()
    if raw_out:
        candidate = Path(raw_out).expanduser()
        if not candidate.is_absolute():
            candidate = workspace / candidate
        resolved = candidate.resolve()
        if not _is_within_root(resolved, workspace):
            raise ValueError(
                f"output_path must stay inside workspace ({workspace}), got: {resolved}"
            )
        if resolved.suffix.lower() not in _IMAGE_EXTENSIONS:
            resolved = resolved.with_suffix(".png")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return resolved

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    slug = _slugify_prompt(prompt)
    candidate = gen_dir / f"{slug}_{stamp}.png"
    counter = 1
    while candidate.exists():
        candidate = gen_dir / f"{slug}_{stamp}_{counter}.png"
        counter += 1
    return candidate


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _detect_available_image_providers(settings: Mapping[str, Any]) -> list[str]:
    available: list[str] = []
    cfg = dict(settings or {})
    if has_provider_api_key(
        cfg, "gemini", include_agent_vault=True
    ) and _module_available("google.genai"):
        available.append("gemini")
    if has_provider_api_key(
        cfg, "openai", include_agent_vault=True
    ) and _module_available("openai"):
        available.append("openai")
    if _module_available("torch") and _module_available("diffusers"):
        available.append("dreamlite2")
    return available


def _resolve_image_provider(
    requested: str,
    *,
    active_provider: str,
    settings: Mapping[str, Any],
) -> tuple[str, list[str]]:
    norm = str(requested or "auto").strip().lower() or "auto"
    available = _detect_available_image_providers(settings)
    if norm in {"gemini", "openai", "dreamlite2"}:
        return norm, available

    cfg = dict(settings or {})
    active = str(active_provider or "").strip().lower()
    # Prefer a provider that has BOTH an API key and its SDK installed.
    if active in available:
        return active, available
    for candidate in ("gemini", "openai"):
        if candidate in available:
            return candidate, available
    # Fall back to configured key even if SDK check could not detect a mocked module.
    if active in {"gemini", "openai"} and has_provider_api_key(
        cfg, active, include_agent_vault=True
    ):
        return active, available
    for candidate in ("gemini", "openai"):
        if has_provider_api_key(cfg, candidate, include_agent_vault=True):
            return candidate, available
    if "dreamlite2" in available:
        return "dreamlite2", available
    return "", available


def _atomic_persist_generated_file(
    src_path: Path,
    dest_path: Path,
    *,
    allow_suffix_align: bool,
) -> Path:
    final_dest = dest_path
    if allow_suffix_align:
        src_ext = src_path.suffix.lower()
        if src_ext in _IMAGE_EXTENSIONS and src_ext != final_dest.suffix.lower():
            final_dest = final_dest.with_suffix(src_ext)
            counter = 1
            while final_dest.exists():
                final_dest = final_dest.with_name(
                    f"{dest_path.stem}_{counter}{src_ext}"
                )
                counter += 1
    final_dest.parent.mkdir(parents=True, exist_ok=True)
    fd, staging_name = tempfile.mkstemp(
        prefix=".annolid_img_",
        suffix=final_dest.suffix or ".png",
        dir=str(final_dest.parent),
    )
    os.close(fd)
    staging_path = Path(staging_name)
    try:
        shutil.copyfile(str(src_path), str(staging_path))
        os.replace(str(staging_path), str(final_dest))
    except Exception:
        try:
            staging_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        if src_path.resolve() != final_dest.resolve():
            try:
                src_path.unlink(missing_ok=True)
            except OSError:
                pass
    return final_dest


def _generate_with_dreamlite2(
    *,
    prompt: str,
    dest_path: Path,
    model: str = "",
) -> str:
    try:
        from annolid.image_editing.dreamlite2 import DreamLite2MobilePipeline
    except Exception as exc:
        raise RuntimeError(
            "Local DreamLite2 image generation is unavailable in this environment "
            f"({exc}). Configure a Gemini or OpenAI API key in AI Model Settings, "
            "or install DreamLite2 dependencies."
        ) from exc

    repo_id = str(model or "").strip() or "ByteDance/DreamLite2"
    pipe = DreamLite2MobilePipeline.from_pretrained(repo_id)
    result = pipe(prompt=prompt)
    images = getattr(result, "images", None) or []
    if not images:
        raise RuntimeError("DreamLite2 did not return an image.")
    images[0].save(str(dest_path))
    return f"Generated with DreamLite2 ({repo_id})."


def generate_chat_image(
    *,
    prompt: str,
    provider: str = "auto",
    active_provider: str = "",
    model: str = "",
    settings: Optional[Mapping[str, Any]] = None,
    workspace: Optional[Path | str] = None,
    output_path: str = "",
    cancel_event: Optional[threading.Event] = None,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate an image via Gemini, OpenAI, or local DreamLite2 and persist it to workspace."""
    clean_prompt = str(prompt or "").strip()
    if not clean_prompt:
        return {"ok": False, "error": "Image generation prompt cannot be empty."}

    effective_settings = dict(settings or load_llm_settings())
    ws = Path(workspace or get_agent_workspace_path()).expanduser().resolve()
    try:
        dest_path = _resolve_output_image_path(
            prompt=clean_prompt,
            workspace=ws,
            output_path=output_path,
        )
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    chosen, available_providers = _resolve_image_provider(
        provider,
        active_provider=active_provider,
        settings=effective_settings,
    )
    if not chosen:
        return {
            "ok": False,
            "provider": "auto",
            "available_providers": available_providers,
            "error": (
                "No image generation backend is configured or installed. "
                "Add a Gemini (`google-genai`) or OpenAI (`openai`) API key in "
                "AI Model Settings, or install local DreamLite2 (`torch` + `diffusers`)."
            ),
        }
    used_model = str(model or "").strip()
    allow_suffix_align = not bool(str(output_path or "").strip())

    try:
        if chosen == "gemini":
            from annolid.services.caption_service import generate_image_with_gemini

            used_model = used_model or "gemini-2.5-flash-image"
            tmp_path, summary = generate_image_with_gemini(
                prompt=clean_prompt,
                model=used_model,
                settings=effective_settings,
                cancel_event=cancel_event,
                timeout_s=timeout_s,
            )
            dest_path = _atomic_persist_generated_file(
                Path(tmp_path),
                dest_path,
                allow_suffix_align=allow_suffix_align,
            )
        elif chosen == "openai":
            from annolid.services.caption_service import generate_image_with_openai

            used_model = used_model or "gpt-image-1"
            tmp_path, summary = generate_image_with_openai(
                prompt=clean_prompt,
                model=used_model,
                settings=effective_settings,
                cancel_event=cancel_event,
                timeout_s=timeout_s,
            )
            dest_path = _atomic_persist_generated_file(
                Path(tmp_path),
                dest_path,
                allow_suffix_align=allow_suffix_align,
            )
        elif chosen == "dreamlite2":
            used_model = used_model or "ByteDance/DreamLite2"
            summary = _generate_with_dreamlite2(
                prompt=clean_prompt,
                dest_path=dest_path,
                model=used_model,
            )
        else:
            return {
                "ok": False,
                "error": f"Unsupported image generation provider: '{chosen}'.",
            }
    except Exception as exc:
        return {
            "ok": False,
            "provider": chosen,
            "model": used_model,
            "available_providers": available_providers,
            "error": str(exc),
        }

    return {
        "ok": True,
        "image_path": str(dest_path),
        "media_kind": "image",
        "provider": chosen,
        "model": used_model,
        "summary": str(summary or "").strip(),
    }


def extract_chat_generated_media(
    tool_runs: Sequence[Any],
    *,
    final_text: str = "",
    workspace: Optional[Path | str] = None,
    allowed_read_roots: Sequence[str | Path] = (),
    exclude_paths: Sequence[str | Path] = (),
    extra_media_paths: Sequence[str | Path] = (),
    turn_started_at: Optional[float] = None,
    max_items: int = 8,
) -> list[Dict[str, Any]]:
    from annolid.core.agent.gui_backend.media_artifacts import (
        extract_generated_media_from_tool_runs,
    )

    return extract_generated_media_from_tool_runs(
        tool_runs,
        final_text=final_text,
        workspace=workspace,
        allowed_read_roots=allowed_read_roots,
        exclude_paths=exclude_paths,
        extra_media_paths=extra_media_paths,
        turn_started_at=turn_started_at,
        max_items=max_items,
    )


def select_chat_primary_canvas_media(
    items: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    from annolid.core.agent.gui_backend.media_artifacts import (
        select_primary_media_for_canvas,
    )

    return select_primary_media_for_canvas(items)


__all__ = [
    "extract_chat_generated_media",
    "generate_chat_image",
    "resolve_authorized_image_path",
    "select_chat_primary_canvas_media",
]
