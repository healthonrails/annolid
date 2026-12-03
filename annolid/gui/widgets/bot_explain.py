from __future__ import annotations

import logging
from typing import Tuple

from qtpy import QtWidgets

logger = logging.getLogger(__name__)


_MAX_EXPLAIN_CHARS = 4000


def _resolve_chat_widget(owner: QtWidgets.QWidget):
    host = owner.window() if owner is not None else None
    if host is None:
        return None, "Unable to locate host window."

    open_bot = getattr(host, "open_annolid_bot_dock", None)
    if callable(open_bot):
        try:
            open_bot()
        except (
            RuntimeError,
            AttributeError,
            TypeError,
            ValueError,
            ImportError,
            OSError,
        ):
            logger.debug(
                "Failed to open Annolid Bot dock via host helper",
                exc_info=True,
            )

    manager = getattr(host, "ai_chat_manager", None)
    if manager is None:
        return None, "Annolid Bot is unavailable in this session."
    widget = getattr(manager, "ai_chat_widget", None)
    if widget is None and hasattr(manager, "show_chat_dock"):
        try:
            manager.show_chat_dock()
        except (RuntimeError, AttributeError, TypeError, ValueError):
            logger.debug(
                "Failed to show Annolid Bot chat dock",
                exc_info=True,
            )
        widget = getattr(manager, "ai_chat_widget", None)
    if widget is None:
        return None, "Unable to open Annolid Bot."
    return widget, ""


def explain_selection_with_annolid_bot(
    owner: QtWidgets.QWidget,
    selected_text: str,
    *,
    source_hint: str = "",
) -> Tuple[bool, str]:
    text = " ".join(str(selected_text or "").split()).strip()
    if not text:
        return False, "No selected text to explain."
    if len(text) > _MAX_EXPLAIN_CHARS:
        text = text[:_MAX_EXPLAIN_CHARS].rstrip() + "…"

    widget, err = _resolve_chat_widget(owner)
    if widget is None:
        return False, err or "Unable to open Annolid Bot."
    if bool(getattr(widget, "is_streaming_chat", False)):
        return False, "Annolid Bot is currently responding. Please try again."
    prompt_input = getattr(widget, "prompt_text_edit", None)
    send_chat = getattr(widget, "chat_with_model", None)
    if prompt_input is None or not callable(send_chat):
        return False, "Annolid Bot input is unavailable."

    prefix = "Please explain the following selected text"
    if source_hint:
        prefix += f" (source: {source_hint})"
    prompt = f"{prefix} in clear, concise terms:\n\n{text}"

    try:
        prompt_input.setPlainText(prompt)
        prompt_input.setFocus()
        send_chat()
    except Exception as exc:
        return False, f"Failed to send prompt to Annolid Bot: {exc}"
    return True, "Sent selected text to Annolid Bot for explanation."


def explain_image_with_annolid_bot(
    owner: QtWidgets.QWidget,
    image_path: str,
    *,
    source_hint: str = "",
    image_url: str = "",
) -> Tuple[bool, str]:
    path = str(image_path or "").strip()
    if not path:
        return False, "No image selected to explain."

    widget, err = _resolve_chat_widget(owner)
    if widget is None:
        return False, err or "Unable to open Annolid Bot."
    if bool(getattr(widget, "is_streaming_chat", False)):
        return False, "Annolid Bot is currently responding. Please try again."
    prompt_input = getattr(widget, "prompt_text_edit", None)
    send_chat = getattr(widget, "chat_with_model", None)
    set_image_path = getattr(widget, "set_image_path", None)
    register_temp_image = getattr(widget, "register_managed_temp_image", None)
    set_chat_mode = getattr(widget, "set_next_chat_mode", None)
    if prompt_input is None or not callable(send_chat) or not callable(set_image_path):
        return False, "Annolid Bot input is unavailable."

    source_note = ""
    if source_hint:
        source_note = f" from: {source_hint}"
    if image_url:
        source_note += f"\nImage URL: {image_url}"
    prompt = (
        "Please describe this attached web image in clear, concise terms. "
        "Include key objects and relevant context."
        f"{source_note}"
    )

    try:
        try:
            set_image_path(path, explicit=True)
        except TypeError:
            set_image_path(path)
        if callable(register_temp_image):
            register_temp_image(path)
        if callable(set_chat_mode):
            set_chat_mode("vision_describe")
        prompt_input.setPlainText(prompt)
        prompt_input.setFocus()
        send_chat()
    except Exception as exc:
        if callable(set_chat_mode):
            try:
                set_chat_mode("default")
            except (RuntimeError, AttributeError, TypeError, ValueError):
                logger.debug(
                    "Failed to reset Annolid Bot chat mode to default after error",
                    exc_info=True,
                )
        return False, f"Failed to send image to Annolid Bot: {exc}"
    return True, "Sent selected image to Annolid Bot for description."


def save_pdf_with_annolid_bot(
    owner: QtWidgets.QWidget,
    pdf_url: str,
) -> Tuple[bool, str]:
    url = str(pdf_url or "").strip()
    if not url:
        return False, "No PDF URL provided."

    widget, err = _resolve_chat_widget(owner)
    if widget is None:
        return False, err or "Unable to open Annolid Bot."
    if bool(getattr(widget, "is_streaming_chat", False)):
        return False, "Annolid Bot is currently responding. Please try again."

    prompt_input = getattr(widget, "prompt_text_edit", None)
    send_chat = getattr(widget, "chat_with_model", None)
    if prompt_input is None or not callable(send_chat):
        return False, "Annolid Bot input is unavailable."

    prompt = f"Please download and save the following PDF to my library, and then open it in the PDF viewer: {url}"

    try:
        prompt_input.setPlainText(prompt)
        prompt_input.setFocus()
        send_chat()
    except Exception as exc:
        return False, f"Failed to send request to Annolid Bot: {exc}"
    return True, "Requested Annolid Bot to save the PDF."
