"""Provider-configured standalone video behavior analysis agent."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Sequence

from PIL import Image

from annolid.behavior.describe_timeline import sample_uniform_frame_indices
from annolid.behavior.segment_labeling import infer_behavior_subject_term
from annolid.core.media.video import CV2Video
from annolid.core.models.adapters.llm_chat import LLMChatAdapter
from annolid.core.models.base import ModelRequest
from annolid.utils.llm_settings import (
    ensure_provider_env,
    resolve_llm_config,
)

logger = logging.getLogger(__name__)

LEGACY_PROFILE_NAME = "behavior_agent"
SYSTEM_PROMPT = """
Task: Video Behavior Analysis

You will be provided with a video depicting animal behavior. Your goal is to describe the video and classify the behaviors observed with sufficient detail to ensure accurate behavior identification. Use the behavior list provided below to identify and rank the top 5 behaviors most confidently observed.

Behavior List
    •   A. Approach
    •   B. Nose-to-Nose Sniffing
    •   C. Stimulus Mouse Sniffing FP Mouse
    •   D. Nose-to-Flank Sniffing
    •   E. Nose-to-Anogenital Sniffing
    •   F. Withdrawal
    •   G. FP Mouse Sniffing Excretions
    •   H. Rearing
    •   I. Grooming
    •   J. FP Mouse Mounting Stimulus Mouse
    •   K. FP Mouse Sniffing Environment / Objects
    •   L. FP Mouse Tail Rattling
    •   M. Others

Instructions
    1.  Analyze the Video:
Examine the video to identify the most dominant and relevant behaviors.
    2.  Rank Behaviors:
Rank the top 5 observed behaviors by confidence (most likely) and relevance (most descriptive). Use the behavior list above.
    3.  Justify Observations (Optional):
If clarity is required, provide a 1-2 sentence explanation for each selected behavior to support your ranking.

Output Format

1. <Behavior Code> (<Behavior Description>): <Optional Justification>
2. <Behavior Code> (<Behavior Description>): <Optional Justification>
...

Example Output

1. B (Nose-to-Nose Sniffing): Direct nose-to-nose interaction is visible.
2. A (Approach): The FP mouse approaches the stimulus mouse.
3. D (Nose-to-Flank Sniffing): Flank sniffing observed.
4. F (Withdrawal): The FP mouse retreats after interaction.
5. M (Others): General movement across the enclosure.

Important Notes for Classification
    •   Use context clues (e.g., proximity, positioning, and movement) to distinguish between similar behaviors.
    •   Pay close attention to visible body parts such as head, nose, limbs/paws, torso, and tail.
    •   If multiple behaviors occur simultaneously, prioritize based on relevance to overall interaction.
"""

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional dependency
    load_dotenv = None

DEFAULT_GEMINI_VIDEO_POLL_INTERVAL_S = 2.0
DEFAULT_GEMINI_VIDEO_PROCESSING_TIMEOUT_S = 600.0


def _load_runtime_dotenv() -> None:
    """Load local `.env` values lazily at runtime instead of module import time."""
    if load_dotenv is not None:
        load_dotenv()


def _gemini_file_state_name(video_file: Any) -> str:
    state = getattr(video_file, "state", None)
    if state is None:
        return ""
    name = getattr(state, "name", None)
    if name is not None:
        return str(name).strip().upper()
    text = str(state).strip().upper()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text


def _wait_for_gemini_video_file(
    video_file: Any,
    *,
    fetch_file: Callable[[str], Any],
    timeout_s: float = DEFAULT_GEMINI_VIDEO_PROCESSING_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_GEMINI_VIDEO_POLL_INTERVAL_S,
) -> Any:
    """Poll Gemini uploaded video state until ready, failing fast on FAILED or timeout."""
    max_wait = max(0.0, float(timeout_s))
    interval = max(0.0, float(poll_interval_s))
    deadline = time.monotonic() + max_wait
    while True:
        state_name = _gemini_file_state_name(video_file)
        if state_name == "FAILED":
            error_detail = getattr(video_file, "error", None)
            suffix = f": {error_detail}" if error_detail else ""
            file_label = getattr(video_file, "name", None) or "uploaded video"
            raise RuntimeError(
                f"Gemini video processing failed for {file_label}{suffix}"
            )
        if state_name != "PROCESSING":
            return video_file
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out waiting for Gemini video processing after {max_wait:.1f}s."
            )
        sleep_s = min(interval, remaining)
        if sleep_s > 0:
            time.sleep(sleep_s)
        video_file = fetch_file(video_file.name)


@dataclass(frozen=True)
class AgentRunResult:
    """Simple response wrapper aligned with the previous `result.content` usage."""

    content: str


class BehaviorVideoAgent:
    """Provider-configured behavior agent for video analysis."""

    def __init__(
        self,
        provider: str,
        model_name: str,
        system_prompt: str,
        *,
        llm_profile: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._provider = str(provider).strip().lower()
        self._model_name = model_name
        self._system_prompt = system_prompt
        self._llm_profile = (
            str(llm_profile).strip()
            if llm_profile is not None and str(llm_profile).strip()
            else None
        )
        self._api_key = api_key
        self._model = None
        self._genai_client = None
        self._chat_adapter = None

        if self._provider == "gemini":
            if not api_key:
                _load_runtime_dotenv()
            try:
                from google import genai as modern_genai  # type: ignore

                client_kwargs = {"api_key": api_key} if api_key else {}
                self._genai_client = modern_genai.Client(**client_kwargs)
            except ImportError:
                try:
                    import google.generativeai as legacy_genai  # type: ignore
                except ImportError as exc:
                    raise ImportError(
                        "Gemini requires either 'google-genai' or 'google-generativeai'."
                    ) from exc
                if api_key:
                    legacy_genai.configure(api_key=api_key)
                self._model = legacy_genai.GenerativeModel(
                    model_name=model_name, system_instruction=system_prompt
                )
        else:
            self._chat_adapter = LLMChatAdapter(
                profile=self._llm_profile,
                provider=self._provider,
                model=self._model_name,
            )

    def run(self, prompt: str, videos: Sequence[Any]) -> AgentRunResult:
        if not videos:
            raise ValueError("At least one uploaded video is required.")
        if self._genai_client is not None:
            from google.genai import types  # type: ignore

            cfg = (
                types.GenerateContentConfig(system_instruction=self._system_prompt)
                if hasattr(types, "GenerateContentConfig")
                else {"system_instruction": self._system_prompt}
            )
            response = self._genai_client.models.generate_content(
                model=self._model_name,
                contents=[prompt, *videos],
                config=cfg,
            )
            return AgentRunResult(content=str(getattr(response, "text", "") or ""))
        if self._model is None:
            raise RuntimeError("BehaviorVideoAgent is not initialized.")

        response = self._model.generate_content([prompt, *videos])
        text = getattr(response, "text", "") or ""
        return AgentRunResult(content=text)

    def _sample_frame_indices(self, total_frames: int, max_frames: int) -> list[int]:
        if total_frames <= 0:
            return []
        return sample_uniform_frame_indices(
            0, total_frames - 1, max(1, int(max_frames))
        )

    def run_from_video_path(
        self,
        video_path: str,
        user_prompt: str,
        *,
        max_frames: int = 8,
        subject_term: str = "",
        processing_timeout_s: float = DEFAULT_GEMINI_VIDEO_PROCESSING_TIMEOUT_S,
        poll_interval_s: float = DEFAULT_GEMINI_VIDEO_POLL_INTERVAL_S,
    ) -> AgentRunResult:
        if self._provider == "gemini":
            prompt = (
                "First analyze this video and then answer the following question using "
                f"the video analysis: {user_prompt}\n\n"
                "Provide a comprehensive response focusing on observable, actionable facts."
            )
            if self._genai_client is not None:
                logger.info(
                    "Uploading video to Gemini via google-genai: %s", video_path
                )
                video_file = self._genai_client.files.upload(file=video_path)
                video_file = _wait_for_gemini_video_file(
                    video_file,
                    fetch_file=lambda name: self._genai_client.files.get(name=name),
                    timeout_s=processing_timeout_s,
                    poll_interval_s=poll_interval_s,
                )
                return self.run(prompt, videos=[video_file])

            try:
                from google.generativeai import get_file, upload_file  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "The 'google-genai' or 'google-generativeai' package is required for Gemini video analysis."
                ) from exc

            logger.info("Uploading video to Gemini: %s", video_path)
            video_file = upload_file(video_path)
            video_file = _wait_for_gemini_video_file(
                video_file,
                fetch_file=get_file,
                timeout_s=processing_timeout_s,
                poll_interval_s=poll_interval_s,
            )
            return self.run(prompt, videos=[video_file])

        if self._chat_adapter is None:
            raise RuntimeError("BehaviorVideoAgent is not initialized.")

        resolved_subject = infer_behavior_subject_term(
            video_path,
            explicit_subject_term=subject_term,
            context_text=user_prompt,
        )
        video = CV2Video(video_path)
        frame_notes: list[str] = []
        try:
            fps = max(1.0, float(video.get_fps() or 0.0))
            frame_indices = self._sample_frame_indices(
                video.total_frames(), max_frames=max(1, int(max_frames or 8))
            )
            caption_prompt = (
                f"Describe observable {resolved_subject} positions, posture, "
                "interactions, and behavior cues in this frame."
            )

            with TemporaryDirectory(prefix="annolid_behavior_frames_") as tmp_dir:
                for idx in frame_indices:
                    try:
                        frame_rgb = video.load_frame(idx)
                    except Exception:
                        continue

                    frame_path = Path(tmp_dir) / f"frame_{idx:08d}.png"
                    Image.fromarray(frame_rgb).save(frame_path)
                    ts = idx / fps if fps > 0 else 0.0

                    try:
                        response = self._chat_adapter.predict(
                            ModelRequest(
                                task="caption",
                                text=caption_prompt,
                                image_path=str(frame_path),
                                params={"temperature": 0.1, "max_tokens": 180},
                            )
                        )
                        caption_text = (response.text or "").strip()
                    except Exception as exc:
                        caption_text = f"(caption failed: {exc})"

                    frame_notes.append(f"- t={ts:.2f}s frame={idx}: {caption_text}")
        finally:
            video.release()

        if not frame_notes:
            raise RuntimeError("Unable to extract usable frames for behavior analysis.")

        final_prompt = (
            "You are given frame-level observations sampled in chronological order.\n"
            "Use them to infer likely behaviors over the full video and answer the request.\n\n"
            f"User request: {user_prompt}\n\n"
            "Frame observations:\n" + "\n".join(frame_notes)
        )

        response = self._chat_adapter.predict(
            ModelRequest(
                task="chat",
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": final_prompt},
                ],
                params={"temperature": 0.1},
            )
        )
        return AgentRunResult(content=(response.text or "").strip())


def _resolve_behavior_video_llm_config(
    *,
    use_annolid_bot: bool = True,
    profile: str | None = None,
    provider: str | None = None,
    model: str | None = None,
):
    """
    Resolve the LLM config for behavior-video analysis.

    Default behavior follows the active Annolid Bot settings by using the
    global/default provider+model resolution. Legacy profile-based behavior can
    still be requested explicitly for backward-compatible tests or scripts.
    """
    resolved_profile = (
        None
        if bool(use_annolid_bot)
        else str(profile or LEGACY_PROFILE_NAME).strip() or LEGACY_PROFILE_NAME
    )
    return resolve_llm_config(
        profile=resolved_profile,
        provider=provider,
        model=model,
    )


def initialize_agent(
    *,
    use_annolid_bot: bool = True,
    profile: str | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> BehaviorVideoAgent:
    """Initialize and return the configured video behavior analysis agent."""
    _load_runtime_dotenv()
    config = _resolve_behavior_video_llm_config(
        use_annolid_bot=use_annolid_bot,
        profile=profile,
        provider=provider,
        model=model,
    )
    ensure_provider_env(config)

    return BehaviorVideoAgent(
        provider=config.provider,
        model_name=config.model,
        system_prompt=SYSTEM_PROMPT,
        llm_profile=config.profile,
        api_key=getattr(config, "api_key", None),
    )


def process_video_with_agent(video_path, user_prompt, agent):
    """
    Analyze a video and perform research based on the user's prompt.

    Args:
        video_path (str): Path to the video file.
        user_prompt (str): The question or prompt for the agent.
        agent (BehaviorVideoAgent): The initialized video behavior agent.

    Returns:
        str: The response from the agent.
    """
    try:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        result = agent.run_from_video_path(
            video_path=video_path, user_prompt=user_prompt
        )
        return result.content

    except Exception as e:
        return f"An error occurred: {str(e)}"
