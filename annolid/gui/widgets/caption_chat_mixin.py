"""Chat streaming, snapshot sharing, and image-generation mixin for CaptionWidget."""

from __future__ import annotations

import logging
import os
import tempfile
import uuid
from typing import Any, List, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.caption_tasks import (
    GeminiImageGenerationTask,
    OpenAIImageGenerationTask,
)

logger = logging.getLogger(__name__)


class CaptionChatMixin:
    """Mixin handling widget snapshots, AI chat streaming, and image generation."""

    def _cleanup_canvas_snapshots(self) -> None:
        stale_paths = list(self._canvas_snapshot_paths)
        self._canvas_snapshot_paths.clear()
        for snapshot_path in stale_paths:
            try:
                if snapshot_path and os.path.exists(snapshot_path):
                    os.remove(snapshot_path)
            except OSError:
                pass

    def _snapshot_widget_to_tempfile(
        self, widget: Optional[QtWidgets.QWidget], prefix: str
    ) -> Optional[str]:
        if widget is None:
            return None
        try:
            pixmap = widget.grab()
        except Exception:
            return None
        if pixmap is None or pixmap.isNull():
            return None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=prefix, suffix=".png")
            os.close(fd)
            if not pixmap.save(tmp_path, "PNG"):
                os.remove(tmp_path)
                return None
            self._canvas_snapshot_paths.append(tmp_path)
            return tmp_path
        except Exception as exc:
            logger.warning("Failed to capture widget snapshot: %s", exc)
            return None

    def _has_canvas_content(self) -> bool:
        canvas = getattr(self, "canvas_widget", None)
        if canvas is None:
            host = getattr(self, "host_window_widget", None)
            canvas = getattr(host, "canvas", None)
        if canvas is None:
            return False
        if hasattr(canvas, "pixmap"):
            pixmap = getattr(canvas, "pixmap", None)
            if pixmap is not None and hasattr(pixmap, "isNull"):
                if not pixmap.isNull():
                    return True
                return bool(getattr(canvas, "shapes", None))
            return bool(getattr(canvas, "shapes", None))
        return True

    def _snapshot_canvas_to_tempfile(self) -> Optional[str]:
        if not self._has_canvas_content():
            return None
        return self._snapshot_widget_to_tempfile(self.canvas_widget, "annolid_canvas_")

    def _snapshot_window_to_tempfile(self) -> Optional[str]:
        host = self.host_window_widget or self.window()
        return self._snapshot_widget_to_tempfile(host, "annolid_window_")

    def _update_shared_image_label(self, image_path: Optional[str]) -> None:
        if not hasattr(self, "shared_image_label"):
            return
        if image_path and os.path.exists(image_path):
            self.shared_image_label.setText(f"Image: {os.path.basename(image_path)}")
            self.shared_image_label.setToolTip(str(image_path))
        else:
            self.shared_image_label.setText("Image: none")
            self.shared_image_label.setToolTip("")

    def _share_canvas_now(self) -> None:
        image_path = self._snapshot_canvas_to_tempfile()
        if image_path:
            self.set_image_path(image_path)
            self.append_to_chat_history(
                f"Canvas snapshot attached: `{os.path.basename(image_path)}`",
                is_user=False,
                header_label="System",
            )
        else:
            self.show_status(
                "Unable to capture canvas snapshot.", level="error", auto_clear_ms=4000
            )

    def _share_window_now(self) -> None:
        image_path = self._snapshot_window_to_tempfile()
        if image_path:
            self.set_image_path(image_path)
            self.append_to_chat_history(
                f"Annolid window snapshot attached: `{os.path.basename(image_path)}`",
                is_user=False,
                header_label="System",
            )
        else:
            self.show_status(
                "Unable to capture Annolid window snapshot.",
                level="error",
                auto_clear_ms=4000,
            )

    def _prepare_chat_image(self) -> Optional[str]:
        use_window = bool(
            getattr(self, "attach_window_checkbox", None)
            and self.attach_window_checkbox.isChecked()
        )
        use_canvas = bool(
            getattr(self, "attach_canvas_checkbox", None)
            and self.attach_canvas_checkbox.isChecked()
        )
        image_path: Optional[str] = None
        if use_window:
            image_path = self._snapshot_window_to_tempfile()
        elif use_canvas:
            image_path = self._snapshot_canvas_to_tempfile()

        if image_path:
            self.set_image_path(image_path)
            return image_path
        if use_canvas and not use_window and getattr(self, "image_path", ""):
            self.image_path = ""
            self._update_shared_image_label("")
        return None

    def _resolve_image_for_description(self) -> Optional[str]:
        stored_path = self.get_image_path()
        if stored_path and os.path.exists(stored_path):
            return stored_path
        return self._snapshot_canvas_to_tempfile()

    # ------------------------------------------------------------ AI chat
    def chat_with_model(self) -> None:
        """Initiate a chat or image-generation request without overwriting the caption."""
        self._refresh_runtime_llm_settings()
        raw_prompt = (self.prompt_text_edit.text() or "").strip()
        if not raw_prompt:
            self.show_status("Type a prompt before sending.", auto_clear_ms=2000)
            return
        if not self._ensure_provider_ready():
            return

        if self._should_generate_image(raw_prompt):
            cleaned_prompt = self._sanitize_image_prompt(raw_prompt)
            provider_label = self.provider_labels.get(self.selected_provider, "AI")

            if self.selected_provider == "gemini":
                if not self._has_gemini_api_key():
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Gemini API key required",
                        "Add a Gemini API key in the AI Model Settings dialog.",
                    )
                    self.chat_button.setEnabled(True)
                    return
                model = self._determine_image_model()
                task: Any = GeminiImageGenerationTask(
                    cleaned_prompt,
                    self,
                    model,
                    settings=self.llm_settings,
                )
            elif self.selected_provider == "openai":
                if not self._has_openai_api_key():
                    QtWidgets.QMessageBox.warning(
                        self,
                        "OpenAI API key required",
                        "Add an OpenAI API key in the AI Model Settings dialog.",
                    )
                    self.chat_button.setEnabled(True)
                    return
                model = self._determine_openai_image_model()
                task = OpenAIImageGenerationTask(
                    prompt=cleaned_prompt,
                    widget=self,
                    model=model,
                    settings=self.llm_settings,
                )
            else:
                self.chat_button.setEnabled(True)
                QtWidgets.QMessageBox.information(
                    self,
                    "Image generation unavailable",
                    "Select a Gemini or OpenAI model that supports image generation.",
                )
                return

            self.append_to_chat_history(raw_prompt, is_user=True)
            self.append_to_chat_history(
                f"{provider_label} is generating an image…",
                is_user=False,
                header_label=provider_label,
            )
            self.chat_button.setEnabled(False)
            self.is_streaming_chat = False
            self._active_image_task = task
            self.show_status(
                f"Generating image with {provider_label}…", level="busy", busy=True
            )
            self.thread_pool.start(task)
            self.prompt_text_edit.clear()
            return

        # Text / multimodal chat path (isolated in Chat view — never overwrites caption)
        chat_image_path = self._prepare_chat_image()
        self.append_to_chat_history(raw_prompt, is_user=True)
        provider_label = self.provider_labels.get(self.selected_provider, "AI")
        self.current_ai_span_id = f"ai-response-{uuid.uuid4().hex}"
        self.append_to_chat_history(
            "",
            is_user=False,
            message_id=self.current_ai_span_id,
            header_label=provider_label,
        )

        self.chat_button.setEnabled(False)
        self.is_streaming_chat = True
        self.show_status(
            f"Chatting with {provider_label} ({self.selected_model})…",
            level="busy",
            busy=True,
        )

        from annolid.gui.widgets.ai_chat_backend import StreamingChatTask

        chat_task = StreamingChatTask(
            prompt=raw_prompt,
            image_path=chat_image_path or self.image_path,
            widget=self,
            model=self.selected_model,
            provider=self.selected_provider,
            settings=self.llm_settings,
        )
        self._active_chat_task = chat_task
        self.thread_pool.start(chat_task)
        self.prompt_text_edit.clear()

    @QtCore.Slot(str, str)
    def on_image_generation_success(self, image_path: str, message: str) -> None:
        self._active_image_task = None
        self.chat_button.setEnabled(True)
        self.is_streaming_chat = False
        self.clear_status()
        note = message.strip() if message else ""
        header = self.provider_labels.get(self.selected_provider, "AI")
        self.append_to_chat_history(
            note or f"Generated an image: `{os.path.basename(image_path)}`",
            is_user=False,
            header_label=header,
        )
        self.imageGenerated.emit(image_path)

    @QtCore.Slot(str)
    def on_image_generation_failed(self, error_message: str) -> None:
        self._active_image_task = None
        self.chat_button.setEnabled(True)
        self.is_streaming_chat = False
        self.show_status(
            f"Image generation failed: {error_message}",
            level="error",
            auto_clear_ms=6000,
        )
        self.append_to_chat_history(
            f"Image generation failed: {error_message}",
            is_user=False,
            header_label=self.provider_labels.get(self.selected_provider, "AI"),
        )

    def _ensure_chat_mode(self) -> None:
        if self._view_mode != "chat":
            self.set_view_mode("chat")

    def _render_chat_messages(self) -> None:
        fragments: List[str] = []
        for entry in self._chat_entries:
            classes = ["chat-bubble", "user" if entry["is_user"] else "model"]
            label = self.escape_html(entry["header"])
            body_html = entry["body_html"] or "&nbsp;"
            data_attr = f' data-stream-id="{entry["id"]}"' if entry.get("id") else ""
            fragments.append(
                f'<div class="{" ".join(classes)}">'
                f'<div class="chat-label">{label}</div>'
                f'<div class="chat-body"{data_attr}>{body_html}</div>'
                "</div>"
            )
        html_doc = (
            '<div class="chat-log" data-chat-log="true">'
            + "".join(fragments)
            + "</div>"
        )
        self._apply_editor_style()
        self.chat_view.setHtml(html_doc)
        scrollbar = self.chat_view.verticalScrollBar()
        if scrollbar is not None:
            scrollbar.setValue(scrollbar.maximum())

    def _flush_chat_render(self) -> None:
        span_id = self.current_ai_span_id
        if span_id and span_id in self._message_buffers:
            rendered = self._rich_text_from_markdown(self._message_buffers[span_id])
            updated = False
            for entry in self._chat_entries:
                if entry.get("id") == span_id:
                    entry["body_html"] = rendered
                    updated = True
                    break
            if not updated:
                header = self.provider_labels.get(self.selected_provider, "AI")
                self._chat_entries.append(
                    {
                        "id": span_id,
                        "is_user": False,
                        "header": header,
                        "body_html": rendered,
                    }
                )
        self._render_chat_messages()

    def append_to_chat_history(
        self,
        message: str,
        is_user: bool = False,
        message_id: Optional[str] = None,
        header_label: Optional[str] = None,
    ) -> None:
        """Append a chat bubble to the isolated chat view."""
        self._ensure_chat_mode()
        header_text = header_label or ("You" if is_user else "AI")
        rendered_message = self._rich_text_from_markdown(message or "")

        entry = {
            "id": message_id if not is_user else None,
            "is_user": is_user,
            "header": header_text,
            "body_html": rendered_message,
        }
        if message_id and not is_user:
            self._message_buffers[message_id] = message or ""
        elif not is_user and header_text != "System" and (message or "").strip():
            self._last_assistant_reply = (message or "").strip()
            self.use_reply_as_caption_button.setEnabled(True)

        self._chat_entries.append(entry)
        self._render_chat_messages()

    @QtCore.Slot(str)
    def stream_chat_chunk(self, chunk: Optional[str]) -> None:
        """Buffer streamed chat chunks and render on a coalesced cadence."""
        if not chunk:
            return
        span_id = self.current_ai_span_id
        if not span_id:
            self.append_to_chat_history(chunk, is_user=False)
            return
        self._message_buffers[span_id] = self._message_buffers.get(span_id, "") + chunk
        if not self._chat_render_timer.isActive():
            self._chat_render_timer.start()

    @QtCore.Slot(str, bool)
    def update_chat_response(self, message: str, is_error: bool) -> None:
        """Finalize a streaming chat response and flush rendered HTML."""
        self._chat_render_timer.stop()
        span_id = self.current_ai_span_id
        if is_error:
            error_note = f"\nError: {message}" if message else "\nError."
            if span_id:
                self._message_buffers[span_id] = (
                    self._message_buffers.get(span_id, "") + error_note
                )
            else:
                self.append_to_chat_history(error_note.strip(), is_user=False)
            self.show_status(
                str(message or "Chat request failed."),
                level="error",
                auto_clear_ms=6000,
            )
        elif message:
            if span_id:
                self._message_buffers[span_id] = (
                    self._message_buffers.get(span_id, "") + message
                )
            else:
                self.append_to_chat_history(message, is_user=False)

        if span_id:
            final_text = self._message_buffers.get(span_id, "").strip()
            self._flush_chat_render()
            self._message_buffers.pop(span_id, None)
            for entry in self._chat_entries:
                if entry.get("id") == span_id:
                    entry["id"] = None
                    break
            if final_text and not is_error:
                self._last_assistant_reply = final_text
                self.use_reply_as_caption_button.setEnabled(True)

        self._active_chat_task = None
        self.chat_button.setEnabled(True)
        self.is_streaming_chat = False
        self.current_ai_span_id = None
        if not is_error:
            self.clear_status()

    def clear_chat_history(self) -> None:
        self._chat_entries.clear()
        self._message_buffers.clear()
        self._last_assistant_reply = ""
        self.use_reply_as_caption_button.setEnabled(False)
        self.chat_view.clear()

    def _use_last_reply_as_caption(self) -> None:
        reply = self._last_assistant_reply.strip()
        if not reply:
            return
        self.set_view_mode("caption")
        self.set_caption(reply, mark_dirty=True)
        self.show_status(
            "Applied assistant reply as caption (Ctrl+Z to undo).",
            auto_clear_ms=3000,
        )
