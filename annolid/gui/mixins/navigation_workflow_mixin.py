from __future__ import annotations

from qtpy import QtCore, QtWidgets
from qtpy.QtCore import Qt

from annolid.annotation.timestamps import convert_frame_number_to_time
from annolid.utils.logger import logger


class NavigationWorkflowMixin:
    """Frame and file navigation helpers."""

    def _set_seekbar_value_without_signal(self, value: int) -> None:
        seekbar = getattr(self, "seekbar", None)
        if seekbar is None:
            return
        target = int(value)
        val_fn = getattr(seekbar, "value", None)
        if callable(val_fn):
            try:
                if int(val_fn()) == target:
                    return
            except Exception:
                pass
        try:
            with QtCore.QSignalBlocker(seekbar):
                seekbar.setValue(target)
        except Exception:
            try:
                previous = seekbar.blockSignals(True)
                seekbar.setValue(target)
                seekbar.blockSignals(previous)
            except Exception:
                seekbar.setValue(target)

    def _using_large_image_page_navigation(self) -> bool:
        return bool(
            hasattr(self, "_has_large_image_page_navigation")
            and self._has_large_image_page_navigation()
        )

    def jump_to_frame(self):
        """Jump to the specified frame number."""
        raw_input_text = ""
        try:
            frame_jump_input = getattr(self, "frameJumpInput", None)
            if frame_jump_input is not None:
                input_frame_number = int(frame_jump_input.value())
                raw_input_text = str(input_frame_number)
            else:
                raw_input_text = str(self.seekbar.input_value.text())
                input_frame_number = int(raw_input_text)
            if (
                hasattr(self, "_has_large_image_page_navigation")
                and self._has_large_image_page_navigation()
            ):
                page_count = int(
                    self._largeImagePageCount()
                    if hasattr(self, "_largeImagePageCount")
                    else getattr(self, "num_frames", 0) or 0
                )
                if 0 <= input_frame_number < page_count:
                    self.setLargeImagePageNumber(input_frame_number)
                else:
                    QtWidgets.QMessageBox.warning(
                        self,
                        "Invalid TIFF Page",
                        f"{input_frame_number} is out of range.",
                    )
            elif 0 <= input_frame_number < self.num_frames:
                self.set_frame_number(input_frame_number)
            else:
                logger.info(f"Frame number {input_frame_number} is out of range.")
                QtWidgets.QMessageBox.warning(
                    self,
                    "Invalid Frame Number",
                    f"{input_frame_number} is out of range.",
                )
        except ValueError:
            logger.info(f"Invalid input: {raw_input_text} is not a valid frame number.")
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Input",
                f"'{raw_input_text}' is not a valid frame number.",
            )
        except Exception as e:
            logger.error(f"Error while jumping to frame: {e}")

    def tooltip_callable(self, val):
        if (
            self.behavior_controller.highlighted_mark is not None
            and self.frame_number == val
        ):
            return f"Frame:{val},Time:{convert_frame_number_to_time(val)}"
        queue_widget = getattr(self, "frame_selection_queue_widget", None)
        if queue_widget is not None:
            try:
                tip = queue_widget.tooltip_for_frame(int(val))
                if tip:
                    return tip
            except Exception:
                pass
        return ""

    def openNextImg(self, _value=False, load=True):
        keep_prev = self._config["keep_prev"]
        if QtWidgets.QApplication.keyboardModifiers() == (
            Qt.ControlModifier | Qt.ShiftModifier
        ):
            self._config["keep_prev"] = True

        try:
            if self._using_large_image_page_navigation():
                if not self.mayContinue():
                    return
                page_count = int(
                    self._largeImagePageCount()
                    if hasattr(self, "_largeImagePageCount")
                    else getattr(self, "num_frames", 0) or 0
                )
                if page_count <= 0:
                    return
                current_page = max(
                    0,
                    int(
                        self._largeImageCurrentPage()
                        if hasattr(self, "_largeImageCurrentPage")
                        else getattr(self, "frame_number", 0) or 0
                    ),
                )
                if current_page >= page_count - 1:
                    if getattr(self, "isPlaying", False):
                        self.stopPlaying()
                        if hasattr(self, "_set_play_button_state"):
                            self._set_play_button_state(False)
                    self._update_frame_display_and_emit_update()
                    return
                self.setLargeImagePageNumber(current_page + 1)
                self._update_frame_display_and_emit_update()
                return

            self._set_active_view("canvas")

            if not self.mayContinue():
                return

            if self.video_loader is not None:
                last_frame = max(0, int(self.num_frames) - 1)
                current_frame = int(self.frame_number or 0)
                if current_frame >= last_frame:
                    if getattr(self, "isPlaying", False):
                        self.frame_number = last_frame
                        self.togglePlay()
                        self._update_frame_display_and_emit_update()
                        return
                    target_frame = 0
                else:
                    step = max(1, int(self.step_size or 1))
                    clock = (
                        getattr(self, "_playback_clock", None)
                        if (getattr(self, "isPlaying", False) and step == 1)
                        else None
                    )
                    if clock is not None and getattr(clock, "active", False):
                        target_frame = clock.next_frame(
                            current_frame,
                            last_frame=last_frame,
                            current_pts_ms=getattr(
                                self, "current_frame_time_stamp", None
                            ),
                        )
                        if target_frame is None:
                            return
                    else:
                        target_frame = min(last_frame, current_frame + step)
                self._suppress_audio_seek = True
                try:
                    self.set_frame_number(target_frame)
                finally:
                    self._suppress_audio_seek = False
                if not bool(
                    getattr(self, "_uniq_label_selection_connected", False)
                ) and hasattr(self, "uniqLabelList"):
                    try:
                        self.uniqLabelList.itemSelectionChanged.connect(
                            self.handle_uniq_label_list_selection_change
                        )
                        self._uniq_label_selection_connected = True
                    except Exception:
                        pass

            else:
                visible_files = self._checked_file_paths()
                if len(visible_files) <= 0:
                    self._update_frame_display_and_emit_update()
                    return

                filename = None
                if self.filename is None or self.filename not in visible_files:
                    filename = visible_files[0]
                else:
                    currIndex = visible_files.index(self.filename)
                    if currIndex + 1 < len(visible_files):
                        filename = visible_files[currIndex + 1]
                    else:
                        filename = visible_files[-1]
                self.filename = filename

                if self.filename and load:
                    self.loadFile(self.filename)
                    self._set_current_file_item(self.filename)
                    if self.caption_widget is not None:
                        self.caption_widget.set_image_path(self.filename)

            self._update_frame_display_and_emit_update()
        finally:
            self._config["keep_prev"] = keep_prev

    def openPrevImg(self, _value=False):
        keep_prev = self._config["keep_prev"]
        if QtWidgets.QApplication.keyboardModifiers() == (
            Qt.ControlModifier | Qt.ShiftModifier
        ):
            self._config["keep_prev"] = True

        try:
            if self._using_large_image_page_navigation():
                if not self.mayContinue():
                    return
                page_count = int(
                    self._largeImagePageCount()
                    if hasattr(self, "_largeImagePageCount")
                    else getattr(self, "num_frames", 0) or 0
                )
                if page_count <= 0:
                    return
                prev_page = max(
                    0,
                    int(
                        self._largeImageCurrentPage()
                        if hasattr(self, "_largeImageCurrentPage")
                        else getattr(self, "frame_number", 0) or 0
                    )
                    - 1,
                )
                self.setLargeImagePageNumber(prev_page)
                self._update_frame_display_and_emit_update()
                return

            self._set_active_view("canvas")

            if not self.mayContinue():
                return

            if self.video_loader is not None:
                step = max(1, int(self.step_size or 1))
                target_frame = max(0, int(self.frame_number or 0) - step)
                self.set_frame_number(target_frame)

            else:
                visible_files = self._checked_file_paths()
                if len(visible_files) <= 0:
                    return
                if self.filename is None or self.filename not in visible_files:
                    filename = visible_files[0]
                    self.loadFile(filename)
                    self._set_current_file_item(filename)
                    if self.caption_widget is not None:
                        self.caption_widget.set_image_path(self.filename)
                    self._update_frame_display_and_emit_update()
                    return

                currIndex = visible_files.index(self.filename)
                if currIndex - 1 >= 0:
                    filename = visible_files[currIndex - 1]
                    if filename:
                        self.loadFile(filename)
                        self._set_current_file_item(filename)
                        if self.caption_widget is not None:
                            self.caption_widget.set_image_path(self.filename)

            self._update_frame_display_and_emit_update()
        finally:
            self._config["keep_prev"] = keep_prev

    def _emit_live_frame_update(self):
        if (
            self.filename
            and self.frame_number is not None
            and hasattr(self, "_time_stamp")
        ):
            self.live_annolid_frame_updated.emit(
                self.frame_number, self._time_stamp or ""
            )
