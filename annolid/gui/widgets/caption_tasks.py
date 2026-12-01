"""Cancellable background QRunnable tasks for CaptionWidget."""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional, Tuple

from qtpy import QtCore
from qtpy.QtCore import QRunnable

from annolid.services.caption_service import (
    CaptionCancelledError,
    DEFAULT_DESCRIBE_PROMPT,
    describe_image_with_provider,
    generate_image_with_gemini,
    generate_image_with_openai,
    improve_caption_with_provider,
)

logger = logging.getLogger(__name__)


def _invoke_slot(widget: Any, slot_name: str, *args: Tuple[Any, Any]) -> bool:
    """Safely invoke a Qt slot on ``widget`` via QueuedConnection."""
    if widget is None:
        return False
    try:
        q_args = [QtCore.Q_ARG(arg_type, value) for arg_type, value in args]
        QtCore.QMetaObject.invokeMethod(
            widget,
            slot_name,
            QtCore.Qt.QueuedConnection,
            *q_args,
        )
        return True
    except RuntimeError:
        # Widget C++ object has already been deleted.
        return False
    except Exception:
        logger.debug(
            "Failed invoking slot %s on caption widget.", slot_name, exc_info=True
        )
        return False


class _CancellableCaptionTask(QRunnable):
    """Base runnable with cooperative cancellation for caption background work."""

    def __init__(self, cancel_event: Optional[threading.Event] = None) -> None:
        super().__init__()
        self.cancel_event: threading.Event = cancel_event or threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()


class GeminiImageGenerationTask(_CancellableCaptionTask):
    """Generate an image using Gemini models in a background task."""

    def __init__(
        self,
        prompt: str,
        widget: Any,
        model: str,
        settings: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__(cancel_event=cancel_event)
        self.prompt = prompt
        self.widget = widget
        self.model = model
        self.settings = settings or {}

    def run(self) -> None:
        try:
            image_path, summary = generate_image_with_gemini(
                prompt=self.prompt,
                model=self.model,
                settings=self.settings,
                cancel_event=self.cancel_event,
            )
            _invoke_slot(
                self.widget,
                "on_image_generation_success",
                (str, image_path),
                (str, summary),
            )
        except CaptionCancelledError:
            _invoke_slot(
                self.widget,
                "on_image_generation_failed",
                (str, "Image generation cancelled."),
            )
        except Exception as exc:
            _invoke_slot(
                self.widget,
                "on_image_generation_failed",
                (str, str(exc)),
            )


class OpenAIImageGenerationTask(_CancellableCaptionTask):
    """Generate an image using OpenAI Responses or Images API."""

    def __init__(
        self,
        prompt: str,
        widget: Any,
        model: str,
        settings: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__(cancel_event=cancel_event)
        self.prompt = prompt
        self.widget = widget
        self.model = model
        self.settings = settings or {}

    def run(self) -> None:
        try:
            image_path, summary = generate_image_with_openai(
                prompt=self.prompt,
                model=self.model,
                settings=self.settings,
                cancel_event=self.cancel_event,
            )
            _invoke_slot(
                self.widget,
                "on_image_generation_success",
                (str, image_path),
                (str, summary),
            )
        except CaptionCancelledError:
            _invoke_slot(
                self.widget,
                "on_image_generation_failed",
                (str, "Image generation cancelled."),
            )
        except Exception as exc:
            _invoke_slot(
                self.widget,
                "on_image_generation_failed",
                (str, str(exc)),
            )


class ImproveCaptionTask(_CancellableCaptionTask):
    """Improve or rewrite a caption across any configured LLM provider."""

    def __init__(
        self,
        image_path: Optional[str],
        current_caption: str,
        widget: Any,
        model: str = "llama3.2-vision:latest",
        provider: str = "ollama",
        settings: Optional[Dict[str, Any]] = None,
        instruction: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
        run_id: Optional[int] = None,
    ) -> None:
        super().__init__(cancel_event=cancel_event)
        self.image_path = image_path
        self.current_caption = current_caption
        self.widget = widget
        self.model = model
        self.provider = provider
        self.settings = settings or {}
        self.instruction = instruction
        self.run_id = run_id

    def run(self) -> None:
        has_run_slot = self.run_id is not None and hasattr(
            self.widget, "_on_improve_finished_for_run"
        )
        try:
            improved_caption = improve_caption_with_provider(
                current_caption=self.current_caption,
                image_path=self.image_path,
                instruction=self.instruction,
                provider=self.provider,
                model=self.model,
                settings=self.settings,
                cancel_event=self.cancel_event,
            )
            if has_run_slot:
                _invoke_slot(
                    self.widget,
                    "_on_improve_finished_for_run",
                    (int, int(self.run_id)),
                    (str, improved_caption),
                    (bool, False),
                )
            else:
                _invoke_slot(
                    self.widget,
                    "update_improve_status",
                    (str, improved_caption),
                    (bool, False),
                )
        except CaptionCancelledError:
            if self.run_id is not None and hasattr(
                self.widget, "_on_improve_cancelled_for_run"
            ):
                _invoke_slot(
                    self.widget,
                    "_on_improve_cancelled_for_run",
                    (int, int(self.run_id)),
                )
            else:
                _invoke_slot(
                    self.widget,
                    "on_improve_cancelled",
                )
        except Exception as exc:
            err_msg = f"Error improving caption: {exc}"
            if has_run_slot:
                _invoke_slot(
                    self.widget,
                    "_on_improve_finished_for_run",
                    (int, int(self.run_id)),
                    (str, err_msg),
                    (bool, True),
                )
            else:
                _invoke_slot(
                    self.widget,
                    "update_improve_status",
                    (str, err_msg),
                    (bool, True),
                )


class DescribeImageTask(_CancellableCaptionTask):
    """Describe an image in the background across any configured provider."""

    def __init__(
        self,
        image_path: str,
        widget: Any,
        prompt: str = DEFAULT_DESCRIBE_PROMPT,
        model: str = "llama3.2-vision:latest",
        provider: str = "ollama",
        settings: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        run_id: Optional[int] = None,
    ) -> None:
        super().__init__(cancel_event=cancel_event)
        self.image_path = image_path
        self.widget = widget
        self.prompt = prompt
        self.model = model
        self.provider = provider
        self.settings = settings or {}
        self.run_id = run_id

    def run(self) -> None:
        has_run_chunk = self.run_id is not None and hasattr(
            self.widget, "_on_describe_stream_chunk_for_run"
        )
        has_run_finish = self.run_id is not None and hasattr(
            self.widget, "_on_describe_finished_for_run"
        )
        try:

            def _on_chunk(chunk: str) -> None:
                if self.is_cancelled():
                    return
                if has_run_chunk:
                    _invoke_slot(
                        self.widget,
                        "_on_describe_stream_chunk_for_run",
                        (int, int(self.run_id)),
                        (str, chunk),
                    )
                else:
                    _invoke_slot(
                        self.widget,
                        "append_description_stream_chunk",
                        (str, chunk),
                    )

            description = describe_image_with_provider(
                image_path=self.image_path,
                prompt=self.prompt,
                provider=self.provider,
                model=self.model,
                settings=self.settings,
                on_chunk=_on_chunk,
                cancel_event=self.cancel_event,
            )
            if has_run_finish:
                _invoke_slot(
                    self.widget,
                    "_on_describe_finished_for_run",
                    (int, int(self.run_id)),
                    (str, description),
                    (bool, False),
                )
            else:
                _invoke_slot(
                    self.widget,
                    "update_description_status",
                    (str, description),
                    (bool, False),
                )
        except CaptionCancelledError:
            if self.run_id is not None and hasattr(
                self.widget, "_on_describe_cancelled_for_run"
            ):
                _invoke_slot(
                    self.widget,
                    "_on_describe_cancelled_for_run",
                    (int, int(self.run_id)),
                )
            else:
                _invoke_slot(
                    self.widget,
                    "on_description_cancelled",
                )
        except Exception as exc:
            error_message = (
                f"Failed to describe image: {exc}. "
                "Make sure an image is visible and your provider is reachable."
            )
            if has_run_finish:
                _invoke_slot(
                    self.widget,
                    "_on_describe_finished_for_run",
                    (int, int(self.run_id)),
                    (str, error_message),
                    (bool, True),
                )
            else:
                _invoke_slot(
                    self.widget,
                    "update_description_status",
                    (str, error_message),
                    (bool, True),
                )


class ReadCaptionTask(_CancellableCaptionTask):
    """Read caption text aloud in sentence-aware chunks with cancellation."""

    def __init__(
        self,
        widget: Any,
        text: str,
        tts_settings: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__(cancel_event=cancel_event)
        self.widget = widget
        self.text = text
        self.tts_settings = tts_settings

    def run(self) -> None:
        self.widget.read_caption(
            self.text,
            self.tts_settings,
            cancel_event=self.cancel_event,
        )


__all__ = [
    "DescribeImageTask",
    "GeminiImageGenerationTask",
    "ImproveCaptionTask",
    "OpenAIImageGenerationTask",
    "ReadCaptionTask",
]
