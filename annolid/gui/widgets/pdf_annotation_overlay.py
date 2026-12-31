"""Annotation, highlighting, dictionary, bookmark, note, and reading-anchor mixin for PdfViewerWidget."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Optional, Sequence

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.widgets.bot_explain import explain_selection_with_annolid_bot
from annolid.gui.widgets.dictionary_lookup import DictionaryLookupTask
from annolid.gui.widgets.pdf_user_state import (
    MAX_READING_LOG_ENTRIES,
    build_keyword_highlight_state_update,
    build_note_entry,
    build_reading_stopped_update,
    deep_merge_pdf_state,
    delete_pdf_state,
    extract_keyword_highlight_state,
    extract_stopped_reading_anchor,
    merge_incoming_pdf_user_state,
    normalize_reading_log_event,
    prepend_pdf_note,
    save_pdf_state,
    toggle_page_bookmark,
)
from annolid.gui.widgets.pdf_web_bridge import _js_literal
from annolid.gui.widgets.webengine_lifecycle import run_javascript_json
from annolid.services.pdf_parsing import extract_pdf_outline
from annolid.services.speech_highlighting import (
    active_schedule_index_at_ms,
    allocate_weighted_durations_ms,
    build_word_timing_schedule,
    downsample_weighted_units,
    extract_auto_keywords,
    extract_word_tokens,
    find_keyword_spans,
    group_web_spans_into_sentences,
    normalize_speech_text,
    parse_keywords,
    split_text_into_sentence_ranges,
)
from annolid.utils.logger import logger


def extract_single_word(text: str) -> str:
    """Return the single alphabetic word in ``text``, or an empty string."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    tokens = re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", cleaned)
    if len(tokens) != 1:
        return ""
    return tokens[0]


def parse_speech_segments_json(raw: str) -> list[tuple[int, int]]:
    """Decode JSON-serialized ``[[start_ms, end_ms], ...]`` speech segments."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except Exception:
        return []
    if not isinstance(parsed, list):
        return []
    segments: list[tuple[int, int]] = []
    for entry in parsed:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            try:
                start_ms = int(entry[0])
                end_ms = int(entry[1])
            except Exception:
                continue
            if end_ms > start_ms >= 0:
                segments.append((start_ms, end_ms))
    return segments


def effective_keywords_for_text(
    text: str,
    *,
    keywords: Sequence[str],
    enabled: bool = True,
    auto_keywords: bool = False,
) -> list[str]:
    """Compute active highlight keywords for ``text`` combining manual and auto terms."""
    if not enabled:
        return []
    terms = list(keywords or ())
    if auto_keywords:
        seen = {term.casefold() for term in terms}
        for auto_term in extract_auto_keywords(text, max_keywords=4):
            if auto_term.casefold() not in seen:
                seen.add(auto_term.casefold())
                terms.append(auto_term)
    return terms


def make_text_extra_selection(
    document: QtGui.QTextDocument,
    start: int,
    end: int,
    color: QtGui.QColor,
    *,
    underline_color: Optional[QtGui.QColor] = None,
    bold: bool = False,
) -> QtWidgets.QTextEdit.ExtraSelection:
    """Build a styled ``QTextEdit.ExtraSelection`` for fallback text highlighting."""
    cursor = QtGui.QTextCursor(document)
    cursor.setPosition(start)
    cursor.setPosition(end, QtGui.QTextCursor.KeepAnchor)
    selection = QtWidgets.QTextEdit.ExtraSelection()
    selection.cursor = cursor
    fmt = QtGui.QTextCharFormat()
    fmt.setBackground(QtGui.QBrush(color))
    if underline_color is not None:
        fmt.setFontUnderline(True)
        fmt.setUnderlineColor(underline_color)
    if bold:
        fmt.setFontWeight(QtGui.QFont.Bold)
    selection.format = fmt
    return selection


class PdfAnnotationOverlayMixin:
    """Highlight, selection, dictionary, bookmark, note, and reading-anchor helpers."""

    # ---- Keyword highlighting controls ------------------------------------
    def highlight_keywords(self) -> list[str]:
        return list(getattr(self, "_highlight_keywords", []) or [])

    def keyword_highlighting_enabled(self) -> bool:
        return bool(getattr(self, "_keyword_highlighting_enabled", True))

    def auto_keyword_highlighting_enabled(self) -> bool:
        return bool(getattr(self, "_auto_keyword_highlighting_enabled", False))

    def set_highlight_keywords(
        self, keywords: Sequence[str] | str, *, persist: bool = True
    ) -> None:
        parsed = parse_keywords(keywords)
        self._highlight_keywords = parsed
        self._apply_keyword_config_to_web()
        self._refresh_text_keyword_highlights()
        if persist and self._pdf_path is not None:
            self._persist_keyword_highlight_state()
        self._emit_keyword_config_changed()

    def set_keyword_highlighting_enabled(
        self, enabled: bool, *, persist: bool = True
    ) -> None:
        self._keyword_highlighting_enabled = bool(enabled)
        self._apply_keyword_config_to_web()
        self._refresh_text_keyword_highlights()
        if persist and self._pdf_path is not None:
            self._persist_keyword_highlight_state()
        self._emit_keyword_config_changed()

    def set_auto_keyword_highlighting_enabled(
        self, enabled: bool, *, persist: bool = True
    ) -> None:
        self._auto_keyword_highlighting_enabled = bool(enabled)
        self._apply_keyword_config_to_web()
        self._refresh_text_keyword_highlights()
        if persist and self._pdf_path is not None:
            self._persist_keyword_highlight_state()
        self._emit_keyword_config_changed()

    def _emit_keyword_config_changed(self) -> None:
        try:
            self.keyword_config_changed.emit(
                list(self._highlight_keywords),
                bool(self._keyword_highlighting_enabled),
                bool(self._auto_keyword_highlighting_enabled),
            )
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting keyword_config_changed: %s", exc)

    def _persist_keyword_highlight_state(self) -> None:
        self._schedule_pdf_user_state_save(
            build_keyword_highlight_state_update(
                self._highlight_keywords,
                enabled=self._keyword_highlighting_enabled,
                auto_keywords=self._auto_keyword_highlighting_enabled,
            )
        )

    def _restore_keyword_highlight_state(self) -> None:
        (
            self._highlight_keywords,
            self._keyword_highlighting_enabled,
            self._auto_keyword_highlighting_enabled,
        ) = extract_keyword_highlight_state(
            self._pdf_user_state,
            current_keywords=self._highlight_keywords,
            current_enabled=self._keyword_highlighting_enabled,
            current_auto=self._auto_keyword_highlighting_enabled,
        )
        self._emit_keyword_config_changed()

    def _apply_keyword_config_to_web(self) -> None:
        if self._web_view is None or not self._pdfjs_active:
            return
        payload = _js_literal(
            {
                "keywords": list(getattr(self, "_highlight_keywords", []) or []),
                "enabled": bool(getattr(self, "_keyword_highlighting_enabled", True)),
                "autoKeywords": bool(
                    getattr(self, "_auto_keyword_highlighting_enabled", False)
                ),
            }
        )
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidSetKeywordHighlightConfig && "
                f"window.__annolidSetKeywordHighlightConfig({payload});"
            )
        except Exception as exc:
            logger.debug("Failed applying keyword highlight config to PDF.js: %s", exc)

    def _effective_keywords_for_text(self, text: str) -> list[str]:
        return effective_keywords_for_text(
            text,
            keywords=list(getattr(self, "_highlight_keywords", []) or []),
            enabled=bool(getattr(self, "_keyword_highlighting_enabled", True)),
            auto_keywords=bool(
                getattr(self, "_auto_keyword_highlighting_enabled", False)
            ),
        )

    def _apply_idle_text_keyword_highlights(self) -> None:
        """Render persistent user keyword highlights in fallback text_view when idle."""
        if self._speaking and self._highlight_mode == "text-sentence":
            return
        if not hasattr(self, "text_view") or self.text_view is None:
            return
        try:
            if not bool(getattr(self, "_keyword_highlighting_enabled", True)):
                self.text_view.setExtraSelections([])
                return
            keywords = list(getattr(self, "_highlight_keywords", []) or [])
            if not keywords:
                self.text_view.setExtraSelections([])
                return
            plain = self.text_view.toPlainText() or ""
            matches = find_keyword_spans(plain, keywords)
            doc = self.text_view.document()
            selections = [
                self._make_text_extra_selection(
                    doc,
                    m.start,
                    m.end,
                    QtGui.QColor(0, 188, 212, 65),
                    underline_color=QtGui.QColor(0, 131, 143),
                )
                for m in matches
            ]
            self.text_view.setExtraSelections(selections)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed applying idle text keyword highlights: %s", exc)

    def _refresh_text_keyword_highlights(self) -> None:
        if self._speaking and self._highlight_mode == "text-sentence":
            sentence = self._active_text_sentence_span
            if sentence is not None:
                self._recompute_active_text_keywords(sentence)
                active_word: Optional[tuple[int, int]] = None
                is_kw = False
                if (
                    0
                    <= self._word_highlight_active_idx
                    < len(self._word_highlight_schedule)
                ):
                    item = self._word_highlight_schedule[
                        self._word_highlight_active_idx
                    ]
                    if isinstance(item.unit, tuple) and len(item.unit) == 2:
                        active_word = item.unit
                        is_kw = any(
                            ks < active_word[1] and ke > active_word[0]
                            for ks, ke in self._active_text_keyword_spans
                        )
                self._set_text_tts_highlight(
                    sentence,
                    active_word,
                    keyword_spans=self._active_text_keyword_spans,
                    active_word_is_keyword=is_kw,
                )
            return
        self._apply_idle_text_keyword_highlights()

    # ---- Selection, dictionary lookup, notes, and bot explanation ----------
    def _update_selection_cache(self, text: str) -> None:
        self._selection_cache = text
        self._selection_cache_time = time.monotonic()

    def _clear_selection_cache(self) -> None:
        self._selection_cache = ""
        self._selection_cache_time = 0.0

    def _extract_text_sentence_spans(
        self, cursor: QtGui.QTextCursor
    ) -> tuple[list[tuple[int, int]], list[str]]:
        selected_raw = cursor.selectedText()
        if not selected_raw:
            return [], []
        base = cursor.selectionStart()
        normalized_for_split = selected_raw.replace("\u2029", "\n")
        ranges = split_text_into_sentence_ranges(normalized_for_split)
        spans: list[tuple[int, int]] = []
        chunks: list[str] = []
        for rel_start, rel_end in ranges:
            start = base + rel_start
            end = base + rel_end
            if start >= end:
                continue
            cleaned = normalize_speech_text(normalized_for_split[rel_start:rel_end])
            if not cleaned:
                continue
            spans.append((start, end))
            chunks.append(cleaned)
        return spans, chunks

    def _group_web_spans_into_sentences(
        self, texts: list[str], indices: list[int]
    ) -> tuple[list[list[int]], list[str]]:
        groups, sentences, _ = group_web_spans_into_sentences(texts, indices)
        return groups, sentences

    def _has_selection(self) -> bool:
        text_view = getattr(self, "text_view", None)
        if text_view is None:
            return False
        cursor = text_view.textCursor()
        return bool(cursor and cursor.hasSelection())

    def _selected_text(self) -> str:
        text_view = getattr(self, "text_view", None)
        if text_view is None:
            return ""
        cursor = text_view.textCursor()
        if not cursor or not cursor.hasSelection():
            return ""
        return cursor.selectedText().replace("\u2029", "\n").strip()

    def _extract_single_word(self, text: str) -> str:
        return extract_single_word(text)

    def _request_dictionary_lookup(
        self,
        selected_text: str,
        *,
        global_pos: Optional[QtCore.QPoint] = None,
        save_to_notes: bool = False,
    ) -> None:
        word = self._extract_single_word(selected_text)
        if not word:
            QtWidgets.QToolTip.showText(
                QtGui.QCursor.pos(),
                "Select a single word to look it up.",
                self,
            )
            return
        self._capture_dictionary_note_anchor(
            global_pos=global_pos,
            done=lambda anchor: self._start_dictionary_lookup(
                word,
                global_pos=global_pos,
                save_to_notes=save_to_notes,
                note_anchor=anchor,
            ),
        )

    def _capture_dictionary_note_anchor(
        self,
        *,
        global_pos: Optional[QtCore.QPoint] = None,
        done: Optional[object] = None,
    ) -> None:
        callback = done if callable(done) else None
        if callback is None:
            return
        page_num = int(self._current_page) + 1
        offset_frac = 0.0

        if (
            self._use_web_engine
            and self._web_view is not None
            and self._web_container is not None
            and self._stack.currentWidget() is self._web_container
        ):
            try:
                self._dictionary_popup_pos = global_pos

                def handle(payload: object) -> None:
                    anchor = {
                        "pageNum": float(page_num),
                        "offsetFrac": float(offset_frac),
                    }
                    if isinstance(payload, dict):
                        try:
                            pn = int(payload.get("pageNum") or page_num)
                            frac = float(payload.get("offsetFrac") or 0.0)
                            anchor = {"pageNum": float(pn), "offsetFrac": float(frac)}
                        except (TypeError, ValueError) as exc:
                            logger.debug(
                                "Invalid anchor payload from PDF.js dictionary lookup: %s",
                                exc,
                            )
                    callback(anchor)

                run_javascript_json(
                    self._web_view.page(),
                    """(() => {
  try {
    const st = (window.__annolidExportUserState && window.__annolidExportUserState()) || (window.__annolidUserState || {});
    const reading = (st && st.reading) ? st.reading : {};
    return { pageNum: reading.pageNum || 1, offsetFrac: reading.offsetFrac || 0 };
  } catch (e) { return null; }
})()""",
                    handle,
                )
                return
            except Exception as exc:
                logger.debug(
                    "Failed querying PDF.js anchor for dictionary lookup: %s", exc
                )

        try:
            if self.text_view is not None:
                sb = self.text_view.verticalScrollBar()
                maximum = float(sb.maximum() or 0)
                if maximum > 0:
                    offset_frac = float(sb.value()) / maximum
        except Exception:
            offset_frac = 0.0
        callback({"pageNum": float(page_num), "offsetFrac": float(offset_frac)})

    def _start_dictionary_lookup(
        self,
        word: str,
        *,
        global_pos: Optional[QtCore.QPoint] = None,
        save_to_notes: bool = False,
        note_anchor: Optional[dict[str, float]] = None,
    ) -> None:
        self._dictionary_lookup_id = uuid.uuid4().hex
        self._dictionary_popup_pos = global_pos
        self._dictionary_save_to_notes = bool(save_to_notes)
        self._dictionary_note_anchor = (
            dict(note_anchor) if isinstance(note_anchor, dict) else None
        )
        QtWidgets.QToolTip.showText(
            QtGui.QCursor.pos(),
            f"Looking up “{word}”…",
            self,
        )
        self._thread_pool.start(
            DictionaryLookupTask(
                widget=self,
                request_id=self._dictionary_lookup_id,
                word=word,
            )
        )

    @QtCore.Slot(str, str, str, str)
    def _on_dictionary_lookup_finished(  # pragma: no cover - UI glue
        self,
        request_id: str,
        word: str,
        html: str,
        error: str,
    ) -> None:
        if request_id != self._dictionary_lookup_id:
            return
        note_id: str = ""
        if self._dictionary_save_to_notes and not error:
            note_id = self._save_dictionary_lookup_to_notes(
                word, html=html, anchor=self._dictionary_note_anchor
            )
        self._show_dictionary_popup(
            word,
            html=html,
            error=error,
            global_pos=self._dictionary_popup_pos,
            saved_note_id=note_id,
            note_anchor=self._dictionary_note_anchor,
        )

    def _html_to_plain_text(self, html: str) -> str:
        doc = QtGui.QTextDocument()
        try:
            doc.setHtml(html or "")
        except Exception:
            return (html or "").strip()
        return doc.toPlainText().strip()

    def _save_dictionary_lookup_to_notes(
        self, word: str, *, html: str, anchor: Optional[dict[str, float]] = None
    ) -> str:
        if self._pdf_path is None:
            QtWidgets.QToolTip.showText(
                QtGui.QCursor.pos(),
                "Open a PDF first to save notes.",
                self,
            )
            return ""
        definition_text = self._html_to_plain_text(html)
        if not definition_text:
            return ""
        page_num = int(self._current_page) + 1
        offset_frac = 0.0
        if isinstance(anchor, dict):
            try:
                page_num = int(anchor.get("pageNum") or page_num)
            except (TypeError, ValueError) as exc:
                logger.debug("Invalid dictionary anchor pageNum: %s", exc)
            try:
                offset_frac = float(anchor.get("offsetFrac") or 0.0)
            except (TypeError, ValueError):
                offset_frac = 0.0
        note_entry = build_note_entry(
            page_num=page_num,
            text=f"{word}\n\n{definition_text}".strip(),
            snippet=str(word),
            offset_frac=offset_frac,
            max_snippet_len=400,
            max_text_len=6000,
        )
        note_id = str(note_entry["id"])
        notes = prepend_pdf_note(self._pdf_user_state, note_entry)
        self._schedule_pdf_user_state_save({"notes": notes})
        self._append_reading_log_event(
            {
                "type": "note_add",
                "label": "Dictionary note added",
                "noteId": note_id,
                "pageNum": page_num,
                "snippet": str(word)[:120],
            }
        )
        self._push_user_state_to_web()
        self._open_notes_and_select_web(note_id)
        QtWidgets.QToolTip.showText(
            QtGui.QCursor.pos(),
            "Saved to notes.",
            self,
        )
        return note_id

    def _show_dictionary_popup(
        self,
        word: str,
        *,
        html: str = "",
        error: str = "",
        global_pos: Optional[QtCore.QPoint] = None,
        saved_note_id: str = "",
        note_anchor: Optional[dict[str, float]] = None,
    ) -> None:
        if self._active_dictionary_dialog is not None:
            try:
                self._active_dictionary_dialog.close()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed closing previous dictionary dialog: %s", exc)
            self._active_dictionary_dialog = None

        dialog = QtWidgets.QDialog(self)
        dialog.setAttribute(QtCore.Qt.WA_DeleteOnClose, True)
        dialog.setWindowTitle(f"Dictionary: {word}")
        dialog.setModal(False)
        dialog.resize(520, 420)

        layout = QtWidgets.QVBoxLayout(dialog)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        view = QtWidgets.QTextBrowser(dialog)
        view.setOpenExternalLinks(True)
        if error:
            view.setPlainText(str(error))
        else:
            view.setHtml(html or "")
        layout.addWidget(view, 1)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Close, parent=dialog
        )
        save_btn = buttons.addButton(
            "Save to Notes", QtWidgets.QDialogButtonBox.ActionRole
        )
        save_btn.setEnabled(
            bool(html)
            and not bool(error)
            and not bool(saved_note_id)
            and self._pdf_path is not None
        )

        def handle_save() -> None:
            note_id = self._save_dictionary_lookup_to_notes(
                word, html=html, anchor=note_anchor
            )
            if note_id:
                try:
                    save_btn.setEnabled(False)
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed disabling dictionary save button: %s", exc)

        save_btn.clicked.connect(handle_save)
        buttons.rejected.connect(dialog.close)
        buttons.accepted.connect(dialog.close)
        layout.addWidget(buttons, 0)

        anchor = global_pos if global_pos is not None else QtGui.QCursor.pos()
        try:
            dialog.move(anchor + QtCore.QPoint(12, 12))
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed positioning dictionary popup dialog: %s", exc)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        self._active_dictionary_dialog = dialog

    def _request_bot_explanation(self, selected_text: str) -> None:
        source_hint = ""
        if self._pdf_path is not None:
            try:
                source_hint = (
                    f"{self._pdf_path.name} page {int(self._current_page) + 1}"
                )
            except Exception:
                source_hint = str(self._pdf_path)
        ok, message = explain_selection_with_annolid_bot(
            self,
            selected_text,
            source_hint=source_hint,
        )
        if message:
            QtWidgets.QToolTip.showText(
                QtGui.QCursor.pos(),
                message if ok else f"Explain failed: {message}",
                self,
            )

    def _request_speak_selection(self) -> None:
        text_view = getattr(self, "text_view", None)
        if text_view is None:
            return
        text = self._selected_text()
        if not text:
            return
        cursor = text_view.textCursor()
        if cursor and cursor.hasSelection():
            self._selection_anchor_start = cursor.selectionStart()
            self._selection_anchor_end = cursor.selectionEnd()
            self._highlight_mode = "text-sentence"
            self._text_sentence_spans, chunks = self._extract_text_sentence_spans(
                cursor
            )
        else:
            chunks = None
            self._highlight_mode = "text"
        self._speak_text(text, chunks=chunks)

    # ---- Speech highlight scheduling & overlay rendering -------------------
    @staticmethod
    def _parse_speech_segments_json(raw: str) -> list[tuple[int, int]]:
        return parse_speech_segments_json(raw)

    @QtCore.Slot(int, int, int, str)
    def _on_speak_chunk_aligned(
        self,
        session_id: int,
        index: int,
        duration_ms: int,
        speech_segments_json: str,
    ) -> None:
        if session_id != int(getattr(self, "_speak_session_id", 0) or 0):
            return
        if not self._speaking:
            return
        speech_segments = self._parse_speech_segments_json(speech_segments_json)
        if self._highlight_mode == "web-sentence":
            self._highlight_web_sentence_chunk(
                index, duration_ms=duration_ms, speech_segments=speech_segments
            )
            return
        self._on_speak_chunk(index)
        if duration_ms > 0:
            self._on_speak_chunk_timing(
                index, duration_ms, speech_segments=speech_segments
            )

    @QtCore.Slot(int, int, int)
    def _on_speak_chunk_for_session(
        self, session_id: int, index: int, duration_ms: int
    ) -> None:
        self._on_speak_chunk_aligned(session_id, index, duration_ms, "")

    @QtCore.Slot(int, str)
    def _on_speak_error(self, session_id: int, message: str) -> None:
        if session_id != int(getattr(self, "_speak_session_id", 0) or 0):
            return
        detail = str(message or "").strip()
        if not detail:
            return
        try:
            QtWidgets.QToolTip.showText(
                QtGui.QCursor.pos(),
                f"Speech playback error: {detail}",
                self,
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed showing speech playback error tooltip: %s", exc)

    @QtCore.Slot(int)
    def _on_speak_finished_for_session(self, session_id: int) -> None:
        if session_id != int(getattr(self, "_speak_session_id", 0) or 0):
            return
        self._on_speak_finished()

    @QtCore.Slot()
    def _on_speak_finished(self) -> None:
        self._speaking = False
        self._active_speak_token = None
        self._clear_highlight()
        if self._reader_pending_restart is not None:
            pending = self._reader_pending_restart
            self._reader_pending_restart = None
            self._start_reader_from_local_index(pending)
            return
        if self._reader_state in {"reading", "paused"}:
            if self._reader_stop_requested:
                self._reset_reader_state()
                return
            if self._reader_pause_requested:
                self._reader_state = "paused"
                self._reader_pause_requested = False
                try:
                    self.reader_state_changed.emit(
                        self._reader_state,
                        self._reader_current_index,
                        self._reader_total,
                    )
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed emitting reader_state_changed on speak finished: %s",
                        exc,
                    )
                sync_fn = getattr(self, "_sync_reader_state_to_web", None)
                if callable(sync_fn):
                    sync_fn(
                        self._reader_state,
                        self._reader_current_index,
                        self._reader_total,
                    )
                return
            self._reset_reader_state()

    def _highlight_web_sentence_chunk(
        self,
        index: int,
        *,
        duration_ms: int = 0,
        speech_segments: Optional[Sequence[tuple[int, int]]] = None,
    ) -> None:
        self._stop_word_highlight(clear_web_highlight=False)
        global_idx = self._reader_chunk_base + index
        span_indices: list[int] = []
        if 0 <= global_idx < len(self._web_sentence_span_groups):
            span_indices = self._web_sentence_span_groups[global_idx] or []
        span_slices: list[dict[str, int]] = []
        if 0 <= global_idx < len(self._web_sentence_span_slices):
            span_slices = self._web_sentence_span_slices[global_idx] or []
        page_num = (
            self._reader_pages[global_idx]
            if 0 <= global_idx < len(self._reader_pages)
            else 0
        )
        next_page = (
            self._reader_pages[global_idx + 1]
            if 0 <= global_idx + 1 < len(self._reader_pages)
            else 0
        )
        sentence_text = (
            self._reader_queue[global_idx]
            if 0 <= global_idx < len(self._reader_queue)
            else ""
        )
        serialized_segments = [
            [int(s), int(e)] for s, e in (speech_segments or ()) if int(e) > int(s) >= 0
        ]
        if self._web_view is not None:
            try:
                if page_num > 0:
                    self._web_view.page().runJavaScript(
                        "window.__annolidEnsureRenderedThrough && "
                        f"window.__annolidEnsureRenderedThrough({int(page_num)});"
                    )
                payload = _js_literal(
                    {
                        "spanIndices": span_indices,
                        "spanSlices": span_slices,
                        "pageNum": int(page_num),
                        "sentenceText": sentence_text,
                        "durationMs": max(0, int(duration_ms)),
                        "speechSegments": serialized_segments,
                        "keywords": list(
                            getattr(self, "_highlight_keywords", []) or []
                        ),
                        "highlightKeywords": bool(
                            getattr(self, "_keyword_highlighting_enabled", True)
                        ),
                        "autoKeywords": bool(
                            getattr(self, "_auto_keyword_highlighting_enabled", False)
                        ),
                        "sessionId": int(getattr(self, "_speak_session_id", 0) or 0),
                    }
                )
                self._web_view.page().runJavaScript(
                    "window.__annolidStartSpeechHighlight && "
                    f"window.__annolidStartSpeechHighlight({payload});"
                )
                if next_page and next_page != page_num:
                    self._web_view.page().runJavaScript(
                        "window.__annolidEnsureRenderedThrough && "
                        f"window.__annolidEnsureRenderedThrough({int(next_page)});"
                    )
            except Exception as exc:
                logger.debug("Failed highlighting web sentence chunk: %s", exc)
        if self._reader_total > 0:
            self._reader_current_index = self._reader_queue_offset + global_idx
            self._reader_current_sentence = sentence_text
            try:
                self.reader_state_changed.emit(
                    self._reader_state,
                    self._reader_current_index,
                    self._reader_total,
                )
            except (AttributeError, RuntimeError, TypeError) as exc:
                logger.debug(
                    "Failed emitting reader_state_changed after web sentence chunk: %s",
                    exc,
                )
            sig = getattr(self, "reader_sentence_changed", None)
            if sig is not None:
                try:
                    sig.emit(sentence_text)
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed emitting reader_sentence_changed: %s",
                        exc,
                    )

    @QtCore.Slot(int)
    def _on_speak_chunk(self, index: int) -> None:
        if self._highlight_mode == "text-sentence":
            self._stop_word_highlight()
            if 0 <= index < len(self._text_sentence_spans):
                start, end = self._text_sentence_spans[index]
                self._active_text_sentence_span = (start, end)
                self._recompute_active_text_keywords((start, end))
                self._set_text_tts_highlight(
                    (start, end),
                    None,
                    keyword_spans=self._active_text_keyword_spans,
                )
                self._scroll_text_to_position(start)
            return
        if self._highlight_mode == "web-sentence":
            self._highlight_web_sentence_chunk(index, duration_ms=0)
            return
        if self._highlight_mode == "web-paragraph":
            self._stop_word_highlight()
            local_index = self._reader_chunk_base + index
            if 0 <= local_index < len(self._reader_queue):
                self._reader_current_index = self._reader_queue_offset + local_index
                try:
                    self.reader_state_changed.emit(
                        self._reader_state,
                        self._reader_current_index,
                        self._reader_total,
                    )
                except (AttributeError, RuntimeError, TypeError) as exc:
                    logger.debug(
                        "Failed emitting reader_state_changed on speak chunk: %s", exc
                    )
                if local_index < len(self._reader_pages):
                    page_num = self._reader_pages[local_index]
                    if page_num > 0:
                        self._scroll_pdfjs_to_page(page_num)
                spans = (
                    self._reader_spans[local_index]
                    if local_index < len(self._reader_spans)
                    else []
                )
                if self._web_view is not None:
                    try:
                        if spans:
                            self._web_view.page().runJavaScript(
                                "window.__annolidHighlightParagraphIndices && "
                                f"window.__annolidHighlightParagraphIndices({spans})"
                            )
                        else:
                            page_num = (
                                self._reader_pages[local_index]
                                if local_index < len(self._reader_pages)
                                else 0
                            )
                            if page_num <= 0:
                                return
                            text = self._reader_queue[local_index]
                            self._web_view.page().runJavaScript(
                                "window.__annolidHighlightParagraphByText && "
                                f"window.__annolidHighlightParagraphByText({int(page_num)}, {_js_literal(text)})"
                            )
                    except Exception as exc:
                        logger.debug(
                            "Failed highlighting web paragraph during speech chunk: %s",
                            exc,
                        )
            return

    def _recompute_active_text_keywords(self, sentence_span: tuple[int, int]) -> None:
        start, end = sentence_span
        if start >= end or not hasattr(self, "text_view") or self.text_view is None:
            self._active_text_keyword_spans = []
            return
        try:
            doc = self.text_view.document()
            cursor = QtGui.QTextCursor(doc)
            cursor.setPosition(start)
            cursor.setPosition(end, QtGui.QTextCursor.KeepAnchor)
            segment = cursor.selectedText().replace("\u2029", "\n")
        except Exception:
            self._active_text_keyword_spans = []
            return
        keywords = self._effective_keywords_for_text(segment)
        if not keywords:
            self._active_text_keyword_spans = []
            return
        matches = find_keyword_spans(segment, keywords)
        self._active_text_keyword_spans = [
            (start + m.start, start + m.end) for m in matches
        ]

    @QtCore.Slot(int, int)
    def _on_speak_chunk_timing(
        self,
        index: int,
        duration_ms: int,
        *,
        speech_segments: Optional[Sequence[tuple[int, int]]] = None,
    ) -> None:
        if duration_ms <= 0:
            return
        if self._highlight_mode == "text-sentence":
            if not (0 <= index < len(self._text_sentence_spans)):
                return
            self._stop_word_highlight(clear_text_selections=False)
            start, end = self._text_sentence_spans[index]
            self._active_text_sentence_span = (start, end)
            self._recompute_active_text_keywords((start, end))
            doc = self.text_view.document()
            cursor = QtGui.QTextCursor(doc)
            cursor.setPosition(start)
            cursor.setPosition(end, QtGui.QTextCursor.KeepAnchor)
            segment = cursor.selectedText().replace("\u2029", "\n")
            keywords = self._effective_keywords_for_text(segment)
            tokens = extract_word_tokens(segment, base_offset=start, keywords=keywords)
            if not tokens:
                return
            schedule = build_word_timing_schedule(
                [(tok.start, tok.end) for tok in tokens],
                [tok.weight for tok in tokens],
                duration_ms,
                keyword_flags=[tok.is_keyword for tok in tokens],
                min_interval_ms=45,
                speech_segments=speech_segments,
                pause_strengths=[tok.pause_strength for tok in tokens],
            )
            if not schedule:
                return
            self._word_highlight_schedule = schedule
            self._word_highlight_units = [item.unit for item in schedule]
            self._word_highlight_durations_ms = [item.duration_ms for item in schedule]
            self._word_highlight_index = 0
            self._word_highlight_started_at = time.monotonic()
            # If audio starts with meaningful leading silence (>40ms), keep the sentence
            # and keywords highlighted and defer active-word spotlight until voice onset.
            if schedule[0].start_ms > 40:
                self._word_highlight_active_idx = -1
                self._set_text_tts_highlight(
                    (start, end),
                    None,
                    keyword_spans=self._active_text_keyword_spans,
                )
            else:
                self._word_highlight_active_idx = 0
                self._apply_word_highlight_unit(
                    schedule[0].unit, is_keyword=schedule[0].is_keyword
                )
            if len(schedule) > 1 or schedule[0].start_ms > 40:
                timer = QtCore.QTimer(self)
                timer.setSingleShot(False)
                timer.setInterval(30)
                timer.timeout.connect(self._advance_word_highlight)
                self._word_highlight_timer = timer
                timer.start()
            return
        if self._highlight_mode == "web-sentence":
            self._highlight_web_sentence_chunk(
                index, duration_ms=duration_ms, speech_segments=speech_segments
            )
            return
        if self._highlight_mode == "web-paragraph":
            return

    def _start_highlight(self) -> None:
        if self._highlight_mode == "text":
            self._apply_text_highlight()
        elif self._highlight_mode == "web":
            self._apply_web_highlight()

    def _apply_text_highlight(self) -> None:
        text_view = getattr(self, "text_view", None)
        if (
            text_view is None
            or self._selection_anchor_start is None
            or self._selection_anchor_end is None
        ):
            return
        cursor = text_view.textCursor()
        cursor.setPosition(self._selection_anchor_start)
        cursor.setPosition(self._selection_anchor_end, QtGui.QTextCursor.KeepAnchor)
        text_view.setTextCursor(cursor)

    def _apply_web_highlight(self) -> None:
        if self._web_view is None:
            return
        try:
            self._web_view.page().runJavaScript(
                "window.__annolidHighlightSelection && window.__annolidHighlightSelection()"
            )
        except Exception as exc:
            logger.debug("Failed highlighting web selection: %s", exc)

    def _clear_highlight(self) -> None:
        self._stop_word_highlight()
        if self._web_view is not None and self._highlight_mode in {
            "web",
            "web-sentence",
            "web-paragraph",
        }:
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidClearHighlight && window.__annolidClearHighlight()"
                )
            except Exception as exc:
                logger.debug("Failed clearing web speech highlight: %s", exc)
        self._highlight_mode = None
        self._text_sentence_spans = []
        self._web_sentence_span_groups = []
        self._web_sentence_span_slices = []
        self._web_selected_span_text = {}
        self._active_text_sentence_span = None
        self._active_text_keyword_spans = []
        self._apply_idle_text_keyword_highlights()

    def _stop_word_highlight(
        self,
        *,
        clear_text_selections: bool = True,
        clear_web_highlight: bool = True,
    ) -> None:
        timer = self._word_highlight_timer
        if timer is not None:
            try:
                timer.stop()
                timer.deleteLater()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping word highlight timer: %s", exc)
        self._word_highlight_timer = None
        self._word_highlight_units = []
        self._word_highlight_durations_ms = []
        self._word_highlight_schedule = []
        self._word_highlight_index = 0
        self._word_highlight_active_idx = -1
        self._word_highlight_started_at = 0.0
        if clear_text_selections:
            text_view = getattr(self, "text_view", None)
            if text_view is not None:
                try:
                    text_view.setExtraSelections([])
                except (AttributeError, RuntimeError) as exc:
                    logger.debug("Failed clearing text extra selections: %s", exc)
        if (
            clear_web_highlight
            and self._web_view is not None
            and self._highlight_mode
            in {
                "web",
                "web-sentence",
                "web-paragraph",
            }
        ):
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidClearWordHighlight && window.__annolidClearWordHighlight()"
                )
            except Exception as exc:
                logger.debug("Failed clearing web word highlight: %s", exc)

    def _advance_word_highlight(self) -> None:
        timer = self._word_highlight_timer
        if timer is None:
            return
        if self._word_highlight_schedule:
            elapsed_ms = (time.monotonic() - self._word_highlight_started_at) * 1000.0
            first_start = self._word_highlight_schedule[0].start_ms
            if first_start > 40 and elapsed_ms < first_start:
                return
            active_idx = active_schedule_index_at_ms(
                self._word_highlight_schedule, elapsed_ms
            )
            if active_idx < 0:
                try:
                    timer.stop()
                    timer.deleteLater()
                except (AttributeError, RuntimeError) as exc:
                    logger.debug(
                        "Failed stopping completed word highlight timer: %s", exc
                    )
                self._word_highlight_timer = None
                return
            if active_idx != self._word_highlight_active_idx:
                self._word_highlight_active_idx = active_idx
                self._word_highlight_index = active_idx
                item = self._word_highlight_schedule[active_idx]
                self._apply_word_highlight_unit(item.unit, is_keyword=item.is_keyword)
            return
        self._word_highlight_index += 1
        if self._word_highlight_index >= len(self._word_highlight_units):
            try:
                timer.stop()
                timer.deleteLater()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Failed stopping finished word highlight timer: %s", exc)
            self._word_highlight_timer = None
            return
        unit = self._word_highlight_units[self._word_highlight_index]
        self._apply_word_highlight_unit(unit)
        if self._word_highlight_index < len(self._word_highlight_durations_ms):
            timer.setInterval(
                max(
                    1,
                    int(self._word_highlight_durations_ms[self._word_highlight_index]),
                )
            )

    def _apply_word_highlight_unit(
        self, unit: object, *, is_keyword: bool = False
    ) -> None:
        if self._highlight_mode == "text-sentence":
            sentence = self._active_text_sentence_span
            if sentence is None:
                return
            if not (isinstance(unit, tuple) and len(unit) == 2):
                return
            word_start, word_end = unit
            self._set_text_tts_highlight(
                sentence,
                (word_start, word_end),
                keyword_spans=self._active_text_keyword_spans,
                active_word_is_keyword=is_keyword,
            )
            self._scroll_text_to_position(word_start)
            return
        if self._highlight_mode == "web-sentence":
            if self._web_view is None:
                return
            if not isinstance(unit, int):
                return
            try:
                self._web_view.page().runJavaScript(
                    "window.__annolidHighlightWordIndex && "
                    f"window.__annolidHighlightWordIndex({unit})"
                )
            except Exception as exc:
                logger.debug("Failed highlighting web word index %s: %s", unit, exc)

    def _scroll_text_to_position(self, position: int) -> None:
        text_view = getattr(self, "text_view", None)
        if text_view is None:
            return
        try:
            cursor = text_view.textCursor()
            cursor.setPosition(position)
            text_view.setTextCursor(cursor)
            text_view.ensureCursorVisible()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed scrolling text view to %s: %s", position, exc)

    def _set_text_tts_highlight(
        self,
        sentence_span: Optional[tuple[int, int]],
        word_span: Optional[tuple[int, int]],
        *,
        keyword_spans: Sequence[tuple[int, int]] = (),
        active_word_is_keyword: bool = False,
    ) -> None:
        text_view = getattr(self, "text_view", None)
        if text_view is None:
            return
        try:
            doc = text_view.document()
            selections: list[QtWidgets.QTextEdit.ExtraSelection] = []
            # 0) Page-level persistent user keyword highlights
            if bool(getattr(self, "_keyword_highlighting_enabled", True)):
                user_keywords = list(getattr(self, "_highlight_keywords", []) or [])
                if user_keywords:
                    plain = self.text_view.toPlainText() or ""
                    for m in find_keyword_spans(plain, user_keywords):
                        selections.append(
                            self._make_text_extra_selection(
                                doc,
                                m.start,
                                m.end,
                                QtGui.QColor(0, 188, 212, 55),
                                underline_color=QtGui.QColor(0, 131, 143),
                            )
                        )
            # 1) Active spoken sentence (soft yellow)
            if sentence_span is not None:
                selections.append(
                    self._make_text_extra_selection(
                        doc,
                        sentence_span[0],
                        sentence_span[1],
                        QtGui.QColor(255, 214, 79, 80),
                    )
                )
            # 2) Matched keywords in active sentence (vivid teal + underline)
            for kw_start, kw_end in keyword_spans or ():
                selections.append(
                    self._make_text_extra_selection(
                        doc,
                        kw_start,
                        kw_end,
                        QtGui.QColor(38, 198, 218, 115),
                        underline_color=QtGui.QColor(0, 131, 143),
                    )
                )
            # 3) Currently spoken word (amber, or high-contrast coral spotlight on keywords)
            if word_span is not None:
                if active_word_is_keyword:
                    selections.append(
                        self._make_text_extra_selection(
                            doc,
                            word_span[0],
                            word_span[1],
                            QtGui.QColor(255, 87, 34, 185),
                            underline_color=QtGui.QColor(216, 48, 0),
                            bold=True,
                        )
                    )
                else:
                    selections.append(
                        self._make_text_extra_selection(
                            doc,
                            word_span[0],
                            word_span[1],
                            QtGui.QColor(255, 145, 0, 155),
                        )
                    )
            self.text_view.setExtraSelections(selections)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("Failed applying text TTS highlights: %s", exc)

    @staticmethod
    def _make_text_extra_selection(
        document: QtGui.QTextDocument,
        start: int,
        end: int,
        color: QtGui.QColor,
        *,
        underline_color: Optional[QtGui.QColor] = None,
        bold: bool = False,
    ) -> QtWidgets.QTextEdit.ExtraSelection:
        return make_text_extra_selection(
            document,
            start,
            end,
            color,
            underline_color=underline_color,
            bold=bold,
        )

    def _split_text_range_into_words(
        self, start: int, end: int
    ) -> list[tuple[int, int]]:
        text_view = getattr(self, "text_view", None)
        if start >= end or text_view is None:
            return []
        doc = text_view.document()
        cursor = QtGui.QTextCursor(doc)
        cursor.setPosition(start)
        cursor.setPosition(end, QtGui.QTextCursor.KeepAnchor)
        segment = cursor.selectedText()
        if not segment:
            return []
        tokens = extract_word_tokens(segment, base_offset=start)
        return [(tok.start, tok.end) for tok in tokens]

    def _build_weighted_timing(
        self, units: list[object], weights: list[int], total_ms: int
    ) -> tuple[list[object], list[int]]:
        schedule = build_word_timing_schedule(
            units, [float(w) for w in weights], total_ms, min_interval_ms=60
        )
        return [s.unit for s in schedule], [s.duration_ms for s in schedule]

    @staticmethod
    def _downsample_units(
        units: list[object], weights: list[int], target_len: int
    ) -> tuple[list[object], list[int]]:
        sampled_units, sampled_weights, _ = downsample_weighted_units(
            units, [float(w) for w in weights], target_len
        )
        return sampled_units, [max(1, int(round(w))) for w in sampled_weights]

    @staticmethod
    def _allocate_weighted_durations_ms(total_ms: int, weights: list[int]) -> list[int]:
        return allocate_weighted_durations_ms(total_ms, [float(w) for w in weights])

    # ---- Bookmarks -----------------------------------------------------------
    def _load_bookmarks_from_path(self, path: Path) -> None:
        """Load document outlines; only used for the embed plugin path."""
        bookmarks = extract_pdf_outline(path)
        self._bookmarks = bookmarks
        try:
            self.bookmarks_changed.emit(bookmarks)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting bookmarks_changed on load: %s", exc)

    def _clear_bookmarks(self) -> None:
        self._bookmarks = []
        try:
            self.bookmarks_changed.emit([])
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting bookmarks_changed on clear: %s", exc)

    def bookmarks(self) -> list[dict[str, object]]:
        return list(self._bookmarks)

    # ---- Persistent reader state (progress, marks, notes, reading log) -------
    @staticmethod
    def _deep_merge_state(
        dst: dict[str, object], src: dict[str, object]
    ) -> dict[str, object]:
        return deep_merge_pdf_state(dst, src)

    def _schedule_pdf_user_state_save(
        self, update: dict[str, object], *, replace: bool = False
    ) -> None:
        if self._pdf_path is None:
            return
        if replace:
            self._pdf_user_state = dict(update or {})
        else:
            base = (
                self._pdf_user_state if isinstance(self._pdf_user_state, dict) else {}
            )
            self._pdf_user_state = self._deep_merge_state(
                dict(base), dict(update or {})
            )
        # Debounce writes to disk.
        self._pdf_user_state_pending = (
            self._pdf_user_state if isinstance(self._pdf_user_state, dict) else {}
        )
        try:
            self._pdf_user_state_timer.start(800)
        except Exception:
            self._flush_pdf_user_state_to_disk()

    def _flush_pdf_user_state_to_disk(self) -> None:
        if self._pdf_path is None:
            return
        pending = (
            self._pdf_user_state_pending
            if isinstance(self._pdf_user_state_pending, dict)
            else None
        )
        if not pending:
            return
        try:
            save_pdf_state(self._pdf_path, pending)
        except Exception as exc:
            logger.debug("Failed saving PDF user state to disk: %s", exc)
        self._pdf_user_state_pending = None

    def _append_reading_log_event(self, event: dict[str, object]) -> None:
        if self._pdf_path is None:
            return
        try:
            default_page_num = int(self._current_page) + 1
        except (TypeError, ValueError):
            default_page_num = 0
        payload = normalize_reading_log_event(event, default_page_num=default_page_num)

        self._reading_log.insert(0, payload)
        self._reading_log = self._reading_log[:MAX_READING_LOG_ENTRIES]
        self._schedule_pdf_user_state_save({"log": list(self._reading_log)})
        try:
            self.reading_log_event.emit(payload)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.debug("Failed emitting reading_log_event: %s", exc)

    def _log_reader_stop_event(
        self,
        *,
        kind: str = "reader_stop",
        label: str = "Reader stopped",
    ) -> None:
        """Log a reader stop/pause event and persist a resume anchor."""
        # Debounce: stop() + on_speak_finished can happen close together.
        now = time.time()
        if (now - float(self._last_reader_stop_log_ts or 0.0)) < 0.4:
            return
        self._last_reader_stop_log_ts = now

        page_num = int(self._current_page) + 1
        snippet = ""
        try:
            local_index = int(self._reader_current_index - self._reader_queue_offset)
            if 0 <= local_index < len(self._reader_queue):
                snippet = str(self._reader_queue[local_index] or "").strip()[:160]
            if 0 <= local_index < len(self._reader_pages):
                maybe_page = int(self._reader_pages[local_index] or 0)
                if maybe_page > 0:
                    page_num = maybe_page
        except (IndexError, TypeError, ValueError) as exc:
            logger.debug("Failed resolving reader stop snippet/page: %s", exc)

        def finalize(offset_frac: float) -> None:
            stopped_update = build_reading_stopped_update(
                page_num=page_num,
                offset_frac=offset_frac,
                snippet=snippet,
                now=now,
            )
            stopped = stopped_update["readingStopped"]
            offset_frac_clamped = (
                float(stopped.get("offsetFrac", 0.0))
                if isinstance(stopped, dict)
                else 0.0
            )
            self._schedule_pdf_user_state_save(stopped_update)
            self._append_reading_log_event(
                {
                    "type": kind,
                    "label": label,
                    "pageNum": int(page_num),
                    "offsetFrac": offset_frac_clamped,
                    "snippet": snippet,
                }
            )

        if self._web_view is not None and self._pdfjs_active:
            try:
                run_javascript_json(
                    self._web_view.page(),
                    "window.__annolidExportUserState && window.__annolidExportUserState()",
                    lambda payload: finalize(
                        float(
                            (
                                (payload or {})
                                .get("reading", {})
                                .get("offsetFrac", 0.0)
                                if isinstance(payload, dict)
                                else 0.0
                            )
                        )
                    ),
                )
                return
            except Exception as exc:
                logger.debug(
                    "Failed querying PDF.js reading offset on reader stop: %s", exc
                )
        finalize(0.0)

    def reading_log(self) -> list[dict[str, object]]:
        return list(self._reading_log)

    def clear_reading_log(self) -> None:
        self._reading_log = []
        self._schedule_pdf_user_state_save({"log": []})

    def _record_stop_event(self) -> None:
        # Best-effort: ask PDF.js for current anchor; fallback to current page.
        if self._web_view is not None and self._pdfjs_active:

            def _after(payload: object) -> None:
                event: dict[str, object] = {
                    "type": "stop",
                    "label": "Last stop",
                }
                if isinstance(payload, dict):
                    reading = payload.get("reading")
                    if isinstance(reading, dict):
                        try:
                            event["pageNum"] = int(reading.get("pageNum", 0) or 0)
                        except (TypeError, ValueError) as exc:
                            logger.debug(
                                "Invalid pageNum in PDF.js stop state: %s", exc
                            )
                        try:
                            event["offsetFrac"] = float(
                                reading.get("offsetFrac", 0.0) or 0.0
                            )
                        except (TypeError, ValueError) as exc:
                            logger.debug(
                                "Invalid offsetFrac in PDF.js stop state: %s", exc
                            )
                self._append_reading_log_event(event)

            try:
                run_javascript_json(
                    self._web_view.page(),
                    "window.__annolidExportUserState && window.__annolidExportUserState()",
                    _after,
                )
                return
            except Exception as exc:
                logger.debug("Failed exporting PDF.js stop anchor: %s", exc)
        self._append_reading_log_event({"type": "stop", "label": "Last stop"})

    def record_stop_event(self) -> None:
        self._record_stop_event()

    def go_to_anchor(self, page_num: int, offset_frac: float = 0.0) -> None:
        """Jump to a page/position in PDF.js."""
        page_num = int(page_num)
        offset_frac = float(offset_frac or 0.0)
        offset_frac = max(0.0, min(1.0, offset_frac))
        if self._web_view is not None and self._pdfjs_active:
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidScrollToAnchor && window.__annolidScrollToAnchor({page_num}, {offset_frac});"
                )
            except Exception as exc:
                logger.debug(
                    "Failed scrolling PDF.js to anchor (%s, %s): %s",
                    page_num,
                    offset_frac,
                    exc,
                )

    def activate_log_entry(self, entry: dict[str, object]) -> None:
        """Activate a reading log entry (jump + optional UI focus)."""
        try:
            page_num = int(entry.get("pageNum") or 0)
        except (TypeError, ValueError):
            page_num = 0
        try:
            offset = float(entry.get("offsetFrac") or 0.0)
        except (TypeError, ValueError):
            offset = 0.0
        if page_num <= 0:
            page_num = int(self._current_page) + 1
        self.go_to_anchor(page_num, offset)

        if self._web_view is None or not self._pdfjs_active:
            return
        note_id = entry.get("noteId") or entry.get("id")
        event_type = str(entry.get("type") or "")
        if event_type.startswith("note_") and note_id:
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidOpenNotesAndSelect && window.__annolidOpenNotesAndSelect({json.dumps(str(note_id))});"
                )
            except Exception as exc:
                logger.debug(
                    "Failed opening note %s from reading log entry: %s", note_id, exc
                )
        if event_type in {"resume", "dblclick_read"}:
            # Ensure reader is enabled, then start reading from the stored anchor.
            try:
                if not self._reader_enabled:
                    self.set_reader_enabled(True)
            except Exception as exc:
                logger.debug("Failed enabling reader for log resume entry: %s", exc)
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidStartReaderAtAnchor && window.__annolidStartReaderAtAnchor({page_num}, {offset});"
                )
            except Exception as exc:
                logger.debug("Failed starting reader at log anchor: %s", exc)
        if event_type in {"reader_stop", "reader_pause"}:
            # Resume from the last reader-stopped anchor if available.
            page_num2, offset2 = extract_stopped_reading_anchor(
                self._pdf_user_state,
                fallback_page_num=page_num,
                fallback_offset=offset,
            )
            try:
                if not self._reader_enabled:
                    self.set_reader_enabled(True)
            except Exception as exc:
                logger.debug("Failed enabling reader for reader_stop entry: %s", exc)
            try:
                self._web_view.page().runJavaScript(
                    f"window.__annolidStartReaderAtAnchor && window.__annolidStartReaderAtAnchor({page_num2}, {offset2});"
                )
            except Exception as exc:
                logger.debug("Failed starting reader at reader_stop anchor: %s", exc)

    def _get_pdf_user_state(self, pdf_key: str) -> object:
        if not pdf_key or pdf_key != (self._pdf_key or ""):
            return {}
        return self._pdf_user_state if isinstance(self._pdf_user_state, dict) else {}

    def _handle_pdf_user_state_save(self, payload: object) -> None:
        if self._pdf_path is None:
            return
        merged_result = merge_incoming_pdf_user_state(
            payload,
            expected_pdf_key=self._pdf_key or "",
            existing_state=self._pdf_user_state,
            reading_log=self._reading_log,
            log_limit=MAX_READING_LOG_ENTRIES,
        )
        if merged_result is None:
            return
        merged, next_log = merged_result
        self._reading_log = next_log
        self._schedule_pdf_user_state_save(dict(merged), replace=True)

    def _handle_pdf_log_event(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        self._append_reading_log_event(dict(payload))

    def _clear_pdf_user_state(self, pdf_key: str) -> None:
        if not pdf_key or str(pdf_key) != (self._pdf_key or ""):
            return
        if self._pdf_path is None:
            return
        try:
            delete_pdf_state(self._pdf_path)
        except Exception as exc:
            logger.debug(
                "Failed deleting PDF user state for %s: %s", self._pdf_path, exc
            )
        self._pdf_user_state = {}
        self._pdf_user_state_pending = None

    def _toggle_fallback_bookmark(self) -> None:
        if self._pdf_path is None:
            return
        page_num = int(self._current_page) + 1
        bookmarks, added = toggle_page_bookmark(self._pdf_user_state, page_num)
        if added:
            self._append_reading_log_event(
                {"type": "bookmark_add", "label": "Bookmark added", "pageNum": page_num}
            )
        else:
            self._append_reading_log_event(
                {
                    "type": "bookmark_remove",
                    "label": "Bookmark removed",
                    "pageNum": page_num,
                }
            )
        self._schedule_pdf_user_state_save({"bookmarks": bookmarks})

    def _add_fallback_note(self) -> None:
        if self._pdf_path is None:
            return
        page_num = int(self._current_page) + 1
        text_view = getattr(self, "text_view", None)
        try:
            selected = text_view.textCursor().selectedText() if text_view else ""
            snippet = (selected or "").replace("\u2029", "\n").strip()
        except (AttributeError, RuntimeError):
            snippet = ""
        comment, ok = QtWidgets.QInputDialog.getMultiLineText(
            self,
            self.tr("Add Note"),
            self.tr("Comment"),
            "",
        )
        if not ok:
            return
        comment = (comment or "").strip()
        if not comment and not snippet:
            return

        note_entry = build_note_entry(
            page_num=page_num,
            text=comment,
            snippet=snippet,
            offset_frac=0.0,
            max_snippet_len=400,
        )
        note_id = str(note_entry["id"])
        notes = prepend_pdf_note(self._pdf_user_state, note_entry)
        self._schedule_pdf_user_state_save({"notes": notes})
        self._append_reading_log_event(
            {
                "type": "note_add",
                "label": "Note added",
                "noteId": note_id,
                "pageNum": page_num,
                "snippet": snippet[:120],
            }
        )


__all__ = [
    "PdfAnnotationOverlayMixin",
    "effective_keywords_for_text",
    "extract_single_word",
    "make_text_extra_selection",
    "parse_speech_segments_json",
]
