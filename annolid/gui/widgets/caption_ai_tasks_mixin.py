"""Describe-image and improve-caption streaming task mixin for CaptionWidget."""

from __future__ import annotations

import sys
from typing import Any, Optional

from qtpy import QtCore, QtWidgets

from annolid.gui.widgets.caption_tasks import DescribeImageTask, ImproveCaptionTask
from annolid.services.caption_service import (
    compute_caption_stats,
    sanitize_caption_text,
)


def _resolve_caption_attr(name: str, default: Any) -> Any:
    caption_mod = sys.modules.get("annolid.gui.widgets.caption")
    if caption_mod is not None and hasattr(caption_mod, name):
        return getattr(caption_mod, name)
    return default


class CaptionAiTasksMixin:
    """Mixin managing AI image-description and caption-improvement workflows."""

    # ------------------------------------------------------------ describe image
    @QtCore.Slot()
    def begin_description_stream(self, intro_text: str = "") -> None:
        """Prepare UI state for an incoming streaming description."""
        self._description_buffer = ""
        self._describe_render_timer.stop()
        if intro_text:
            self.show_status(intro_text, level="busy", busy=True)

    @QtCore.Slot(str)
    def append_description_stream_chunk(self, chunk: str) -> None:
        """Buffer streamed description chunks and paint on a throttled cadence."""
        if not chunk or self._active_describe_task is None:
            return
        self._description_buffer += chunk
        if not self._describe_render_timer.isActive():
            self._describe_render_timer.start()

    def _set_editor_preview_text_silent(self, text: str) -> None:
        """Update text_edit visually during streaming without polluting canvas caption."""
        cleaned = sanitize_caption_text(text)
        self._is_programmatic_update = True
        try:
            self.text_edit.blockSignals(True)
            self.text_edit.setPlainText(cleaned)
        finally:
            self.text_edit.blockSignals(False)
            self._is_programmatic_update = False
        stats = compute_caption_stats(cleaned)
        word_unit = "word" if stats.words == 1 else "words"
        char_unit = "char" if stats.chars == 1 else "chars"
        self.stats_label.setText(
            f"{stats.words} {word_unit} · {stats.chars} {char_unit}"
        )

    def _flush_description_stream(self) -> None:
        if self._description_buffer and self._active_describe_task is not None:
            self._set_editor_preview_text_silent(self._description_buffer)

    @QtCore.Slot(int, str)
    def _on_describe_stream_chunk_for_run(self, run_id: int, chunk: str) -> None:
        if self._active_describe_run_id != run_id:
            return
        self.append_description_stream_chunk(chunk)

    @QtCore.Slot(int, str, bool)
    def _on_describe_finished_for_run(
        self, run_id: int, message: str, is_error: bool
    ) -> None:
        if self._active_describe_run_id != run_id:
            return
        if (
            self._describe_target_image
            and self.image_path
            and self._describe_target_image != self.image_path
            and self._describe_target_image not in self._canvas_snapshot_paths
            and self.image_path not in self._canvas_snapshot_paths
        ):
            self._active_describe_task = None
            self._active_describe_run_id = None
            self.describe_button.setEnabled(True)
            self.describe_label.setText("Describe")
            self.show_status(
                "Discarded stale image description because the active image changed.",
                auto_clear_ms=3000,
            )
            return
        self.update_description_status(message, is_error)

    @QtCore.Slot(int)
    def _on_describe_cancelled_for_run(self, run_id: int) -> None:
        if self._active_describe_run_id != run_id:
            return
        self.on_description_cancelled()

    def on_describe_clicked(self) -> None:
        """Describe the current image or canvas using ANY configured AI provider."""
        if self._active_describe_task is not None:
            return

        self._refresh_runtime_llm_settings()
        if not self._ensure_provider_ready():
            return

        if not (self.selected_model or "").strip():
            self.show_status(
                "Select a vision-capable model before describing the image.",
                level="error",
                auto_clear_ms=4000,
            )
            return

        image_path = self._resolve_image_for_description()
        if not image_path:
            self.show_status(
                "No image available for description. Load an image or draw on the canvas first.",
                level="error",
                auto_clear_ms=4000,
            )
            return

        self._describe_run_id += 1
        run_id = self._describe_run_id
        self._active_describe_run_id = run_id
        self._describe_target_image = self.image_path or image_path
        self._caption_before_describe = self.get_caption()
        self.set_view_mode("caption")
        self.describe_button.setEnabled(False)
        self.describe_label.setText("Describing…")

        provider_label = self.provider_labels.get(
            self.selected_provider, self.selected_provider
        )
        self.begin_description_stream(
            f"Describing image with {provider_label} ({self.selected_model})…"
        )

        describe_task_cls = _resolve_caption_attr(
            "DescribeImageTask", DescribeImageTask
        )
        task = describe_task_cls(
            image_path=image_path,
            widget=self,
            model=self.selected_model,
            provider=self.selected_provider,
            settings=self.llm_settings,
            run_id=run_id,
        )
        self._active_describe_task = task
        self.thread_pool.start(task)

    @QtCore.Slot(str, bool)
    def update_description_status(self, message: str, is_error: bool) -> None:
        """Finalize an image description without wiping captions on errors."""
        self._describe_render_timer.stop()
        self._active_describe_task = None
        self._active_describe_run_id = None
        self.describe_button.setEnabled(True)
        self.describe_label.setText("Describe")

        if is_error:
            # Restore original caption silently so errors never destroy user data.
            if self._description_buffer:
                self._set_editor_preview_text_silent(self._caption_before_describe)
                self._update_stats_label()
            self._description_buffer = ""
            self.show_status(message, level="error", auto_clear_ms=7000)
            return

        # Restore pre-stream text silently first so Ctrl+Z reverts cleanly to pre-Describe text.
        if (
            self._description_buffer
            and self._caption_before_describe != self.get_caption()
        ):
            self._set_editor_preview_text_silent(self._caption_before_describe)
        self.set_caption(message, mark_dirty=True)
        self._description_buffer = message
        self.show_status(
            "Image described (Ctrl+Z to undo).", level="info", auto_clear_ms=3000
        )

    @QtCore.Slot()
    def on_description_cancelled(self) -> None:
        self._describe_render_timer.stop()
        self._active_describe_task = None
        self._active_describe_run_id = None
        self.describe_button.setEnabled(True)
        self.describe_label.setText("Describe")
        if self._description_buffer:
            self._set_editor_preview_text_silent(self._caption_before_describe)
            self._update_stats_label()
        self._description_buffer = ""
        self.show_status("Image description cancelled.", auto_clear_ms=2500)

    # ------------------------------------------------------------ improve caption
    def _show_improve_context_menu(self, pos: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        actions = [
            ("Refine & Replace (Default)", "refine", False),
            ("Make Concise", "concise", False),
            ("Make More Detailed", "detailed", False),
            ("Fix Grammar & Spelling", "grammar", False),
            None,
            ("Refine & Append Comparison", "refine", True),
        ]
        for item in actions:
            if item is None:
                menu.addSeparator()
                continue
            label, preset, append_mode = item
            act = menu.addAction(label)
            act.triggered.connect(
                lambda _checked=False,
                p=preset,
                a=append_mode: self.improve_caption_async(
                    instruction=p,
                    append_mode=a,
                )
            )
        menu.exec_(self.improve_button.mapToGlobal(pos))

    @QtCore.Slot(int, str, bool)
    def _on_improve_finished_for_run(
        self, run_id: int, message: str, is_error: bool
    ) -> None:
        if self._active_improve_run_id != run_id:
            return
        if (
            self._improve_target_image
            and self.image_path
            and self._improve_target_image != self.image_path
            and self._improve_target_image not in self._canvas_snapshot_paths
            and self.image_path not in self._canvas_snapshot_paths
        ):
            self._active_improve_task = None
            self._active_improve_run_id = None
            self.improve_button.setEnabled(True)
            self.improve_label.setText("Improve")
            self.show_status(
                "Discarded stale caption improvement because the active image changed.",
                auto_clear_ms=3000,
            )
            return
        self.update_improve_status(message, is_error)

    @QtCore.Slot(int)
    def _on_improve_cancelled_for_run(self, run_id: int) -> None:
        if self._active_improve_run_id != run_id:
            return
        self.on_improve_cancelled()

    def improve_caption_async(
        self,
        _checked: bool = False,
        *,
        instruction: Optional[str] = None,
        append_mode: bool = False,
    ) -> None:
        """Improve the current caption using ANY configured provider (with optional image)."""
        if self._active_improve_task is not None:
            return

        current_caption = self.get_caption().strip()
        if not current_caption:
            self.show_status(
                "Caption is empty — write or describe a caption first.",
                auto_clear_ms=2500,
            )
            return

        self._refresh_runtime_llm_settings()
        if not self._ensure_provider_ready():
            return

        if not (self.selected_model or "").strip():
            self.show_status(
                "Select a model before improving the caption.",
                level="error",
                auto_clear_ms=4000,
            )
            return

        self._improve_run_id += 1
        run_id = self._improve_run_id
        self._active_improve_run_id = run_id
        self._improve_target_image = self.image_path
        self._improve_append_mode = bool(append_mode)

        image_path = self._resolve_image_for_description()
        self.improve_label.setText("Improving…")
        self.improve_button.setEnabled(False)
        provider_label = self.provider_labels.get(
            self.selected_provider, self.selected_provider
        )
        self.show_status(
            f"Improving caption with {provider_label} ({self.selected_model})…",
            level="busy",
            busy=True,
        )

        improve_task_cls = _resolve_caption_attr(
            "ImproveCaptionTask", ImproveCaptionTask
        )
        task = improve_task_cls(
            image_path=image_path,
            current_caption=current_caption,
            widget=self,
            model=self.selected_model,
            provider=self.selected_provider,
            settings=self.llm_settings,
            instruction=instruction,
            run_id=run_id,
        )
        self._active_improve_task = task
        self.thread_pool.start(task)

    @QtCore.Slot(str, bool)
    def update_improve_status(self, message: str, is_error: bool) -> None:
        """Apply improved caption cleanly (Undo-able) or show a non-destructive error."""
        self._active_improve_task = None
        self._active_improve_run_id = None
        append_mode = self._improve_append_mode
        self._improve_append_mode = False
        self.improve_button.setEnabled(True)
        self.improve_label.setText("Improve")

        if is_error:
            self.show_status(message, level="error", auto_clear_ms=7000)
            return

        cleaned = sanitize_caption_text(message).strip()
        if cleaned:
            self.set_view_mode("caption")
            if append_mode:
                existing = self.get_caption().strip()
                final_text = (
                    f"{existing}\n\nImproved Version:\n{cleaned}"
                    if existing
                    else cleaned
                )
            else:
                final_text = cleaned
            self.set_caption(final_text, mark_dirty=True)
            self.show_status(
                "Caption improved (Ctrl+Z to undo).",
                level="info",
                auto_clear_ms=3500,
            )
        else:
            self.show_status(
                "Model returned an empty improved caption.",
                level="error",
                auto_clear_ms=4000,
            )

    @QtCore.Slot()
    def on_improve_cancelled(self) -> None:
        self._active_improve_task = None
        self._active_improve_run_id = None
        self._improve_append_mode = False
        self.improve_button.setEnabled(True)
        self.improve_label.setText("Improve")
        self.show_status("Caption improvement cancelled.", auto_clear_ms=2500)
