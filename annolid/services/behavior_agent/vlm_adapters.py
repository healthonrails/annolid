"""Policy-aware multimodal VLM adapters for paradigm discovery, boundary refinement,
and morphological state consolidation.

Connects Annolid's configured ``LLMChatAdapter`` / ``resolve_llm_config`` stack
into the injectable callback interfaces of :mod:`visual_paradigm`,
:mod:`boundary_refinement`, and :mod:`morphology_state_discovery` while enforcing:
- Zero eager provider/ML imports (lean ``annolid[gui]`` safe).
- Privacy-policy enforcement (blocks non-local providers when ``privacy_sensitive``).
- Automatic temporary-file cleanup and strict JSON parsing with safe fallbacks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from annolid.domain.behavior_agent import BehaviorSegment
from annolid.services.behavior_agent.boundary_refinement import VLMBoundaryCallable
from annolid.services.behavior_agent.model_policy import (
    BehaviorModelPolicy,
    resolve_behavior_model_policy,
)
from annolid.services.behavior_agent.visual_paradigm import (
    VLMParadigmCallable,
    build_paradigm_contact_sheet,
)
from annolid.services.morphology_state_discovery import VLMMorphologyConsolidator

logger = logging.getLogger(__name__)

LOCAL_ONLY_PROVIDERS = frozenset({"ollama", "vllm", "lmstudio", "local"})
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def _enforce_privacy_policy(
    *,
    provider: str | None,
    policy: BehaviorModelPolicy | None,
) -> None:
    if policy is None or not policy.privacy_sensitive:
        return
    resolved_provider = str(provider or "").strip().lower()
    if not resolved_provider:
        from annolid.utils.llm_settings import resolve_llm_config

        cfg = resolve_llm_config(persist=False)
        resolved_provider = str(cfg.provider or "").strip().lower()
    if resolved_provider not in LOCAL_ONLY_PROVIDERS:
        raise PermissionError(
            f"Privacy-sensitive policy '{policy.name}' blocks hosted VLM provider "
            f"{resolved_provider!r}; configure a local provider ({sorted(LOCAL_ONLY_PROVIDERS)})."
        )


def _save_rgb_array_png(image_rgb: np.ndarray, out_path: Path) -> Path:
    """Save an RGB uint8 array to PNG cleanly using PIL (or OpenCV fallback)."""
    arr = np.asarray(image_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = np.clip(arr[..., :3], 0, 255).astype(np.uint8)
    try:
        from PIL import Image

        Image.fromarray(arr, mode="RGB").save(out_path, format="PNG")
        return out_path
    except Exception as exc:
        import cv2

        bgr = arr[..., ::-1]
        if not cv2.imwrite(str(out_path), bgr):
            raise RuntimeError(
                f"Failed to encode contact sheet PNG: {out_path}"
            ) from exc
        return out_path


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    text = str(raw_text or "").strip()
    if not text:
        return None
    candidates = [*_JSON_FENCE_RE.findall(text), text]
    for cand in candidates:
        stripped = cand.strip()
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            lo = stripped.find("{")
            hi = stripped.rfind("}")
            if lo != -1 and hi > lo:
                try:
                    parsed = json.loads(stripped[lo : hi + 1])
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    continue
    return None


def _invoke_chat_adapter(
    *,
    prompt: str,
    system_prompt: str,
    image_rgb: np.ndarray | None = None,
    provider: str | None = None,
    model: str | None = None,
    profile: str | None = None,
    max_tokens: int = 512,
    adapter_factory: Callable[..., Any] | None = None,
) -> str:
    from annolid.core.models.base import ModelRequest

    if adapter_factory is not None:
        adapter = adapter_factory(profile=profile, provider=provider, model=model)
    else:
        from annolid.core.models.adapters.llm_chat import LLMChatAdapter

        adapter = LLMChatAdapter(profile=profile, provider=provider, model=model)

    with tempfile.TemporaryDirectory(prefix="annolid_vlm_") as tmp_dir:
        image_path_str = ""
        task = "chat"
        if image_rgb is not None:
            png_path = _save_rgb_array_png(image_rgb, Path(tmp_dir) / "sheet.png")
            image_path_str = str(png_path)
            task = "caption"

        request = ModelRequest(
            task=task,
            text=prompt,
            image_path=image_path_str or None,
            params={
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "system_prompt": system_prompt,
                "use_annolid_bot_system": False,
            },
        )
        try:
            response = adapter.predict(request)
        finally:
            close_fn = getattr(adapter, "close", None)
            if callable(close_fn):
                close_fn()

        if isinstance(response, str):
            return response
        if isinstance(response, Mapping):
            return str(response.get("text") or response.get("output") or "")
        return str(
            getattr(response, "text", None) or getattr(response, "output", "") or ""
        )


def build_video_boundary_frame_loader(
    video_path: str | Path,
    *,
    tile_width: int = 224,
) -> Callable[[list[int]], np.ndarray | None]:
    """Build a lazy video frame-strip loader for uncertainty-gated boundary checks."""
    resolved = Path(video_path).expanduser().resolve()

    def _load(frame_indices: list[int]) -> np.ndarray | None:
        if not frame_indices or not resolved.is_file():
            return None
        try:
            from annolid.core.media.video import CV2Video

            reader = CV2Video(resolved)
            try:
                fps = float(reader.get_fps() or 0.0)
                total = int(reader.total_frames() or 0)
                frames: list[np.ndarray] = []
                valid_ids: list[int] = []
                for fid in frame_indices:
                    idx = int(fid)
                    if idx < 0 or (total > 0 and idx >= total):
                        continue
                    arr = reader.load_frame(idx)
                    if arr is not None:
                        frames.append(np.asarray(arr))
                        valid_ids.append(idx)
                if not frames:
                    return None
                return build_paradigm_contact_sheet(
                    frames,
                    frame_indices=valid_ids,
                    fps=fps,
                    tile_width=tile_width,
                )
            finally:
                reader.release()
        except Exception as exc:
            logger.debug("Boundary filmstrip load failed for %s: %s", resolved, exc)
            return None

    return _load


def build_configured_paradigm_vlm_callable(
    *,
    provider: str | None = None,
    model: str | None = None,
    profile: str | None = None,
    policy: BehaviorModelPolicy | str | None = None,
    adapter_factory: Callable[..., Any] | None = None,
) -> VLMParadigmCallable:
    """Create a policy-checked VLM callback for contact-sheet paradigm discovery."""
    resolved_policy = (
        resolve_behavior_model_policy(policy) if isinstance(policy, str) else policy
    )
    _enforce_privacy_policy(provider=provider, policy=resolved_policy)

    def _call(contact_sheet: Any, prompt: str) -> str:
        return _invoke_chat_adapter(
            prompt=prompt,
            system_prompt=(
                "You are an expert computational ethology perception router. "
                "Return strictly valid JSON with no surrounding commentary."
            ),
            image_rgb=np.asarray(contact_sheet) if contact_sheet is not None else None,
            provider=provider,
            model=model,
            profile=profile,
            max_tokens=768,
            adapter_factory=adapter_factory,
        )

    return _call


def build_configured_boundary_vlm_callable(
    *,
    provider: str | None = None,
    model: str | None = None,
    profile: str | None = None,
    policy: BehaviorModelPolicy | str | None = None,
    adapter_factory: Callable[..., Any] | None = None,
) -> VLMBoundaryCallable:
    """Create a policy-checked VLM callback for uncertain bout onset/offset refinement."""
    resolved_policy = (
        resolve_behavior_model_policy(policy) if isinstance(policy, str) else policy
    )
    _enforce_privacy_policy(provider=provider, policy=resolved_policy)

    def _call(
        seg: BehaviorSegment,
        boundary_type: str,
        window_frames: list[int],
        grid: np.ndarray | None,
    ) -> dict[str, Any] | None:
        prompt = (
            f"Inspect the chronological transition frames for behavior '{seg.label}' "
            f"(segment_id={seg.segment_id}, boundary={boundary_type}).\n"
            f"Candidate frame indices shown: {window_frames}.\n"
            "Return ONLY valid JSON: "
            '{"refined_frame": <int within candidate range>, "rationale": "<1 sentence>"}.'
        )
        raw = _invoke_chat_adapter(
            prompt=prompt,
            system_prompt=(
                "You refine behavioral bout onset and offset frames from visual evidence. "
                "Return strictly valid JSON."
            ),
            image_rgb=grid,
            provider=provider,
            model=model,
            profile=profile,
            max_tokens=256,
            adapter_factory=adapter_factory,
        )
        return _parse_json_object(raw)

    return _call


def build_configured_morphology_vlm_consolidator(
    *,
    provider: str | None = None,
    model: str | None = None,
    profile: str | None = None,
    policy: BehaviorModelPolicy | str | None = None,
    adapter_factory: Callable[..., Any] | None = None,
) -> VLMMorphologyConsolidator:
    """Create a policy-checked single-call consolidator for morphological states."""
    resolved_policy = (
        resolve_behavior_model_policy(policy) if isinstance(policy, str) else policy
    )
    _enforce_privacy_policy(provider=provider, policy=resolved_policy)

    def _consolidate(
        entity_id: str,
        states: Sequence[dict[str, Any]],
    ) -> Mapping[int | str, str]:
        compact = [
            {
                "state_id": s.get("state_id"),
                "physics_label": s.get("label"),
                "frame_count": s.get("frame_count"),
                "medoid_frame": s.get("medoid_frame"),
                "physical_deltas": s.get("physical_deltas"),
            }
            for s in states
        ]
        prompt = (
            f"Review discovered morphological states for tracked entity '{entity_id}':\n"
            f"{json.dumps(compact, indent=2)}\n"
            "Assign a concise snake_case semantic label to each state_id. "
            "Use the same label for two state_ids ONLY if their physical deltas indicate "
            "the same morphological state.\n"
            'Return ONLY valid JSON mapping string state_id -> label, e.g. {"0": "compact_normal", "1": "indented_edge"}.'
        )
        raw = _invoke_chat_adapter(
            prompt=prompt,
            system_prompt=(
                "You name and consolidate morphological shape-dynamics states strictly "
                "from quantitative descriptors. Return strictly valid JSON."
            ),
            image_rgb=None,
            provider=provider,
            model=model,
            profile=profile,
            max_tokens=384,
            adapter_factory=adapter_factory,
        )
        parsed = _parse_json_object(raw)
        if not parsed:
            return {}
        return {str(k): str(v).strip() for k, v in parsed.items() if str(v).strip()}

    return _consolidate


__all__ = [
    "LOCAL_ONLY_PROVIDERS",
    "build_configured_boundary_vlm_callable",
    "build_configured_morphology_vlm_consolidator",
    "build_configured_paradigm_vlm_callable",
    "build_video_boundary_frame_loader",
]
