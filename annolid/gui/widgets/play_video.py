import logging
import math
import sys
import threading
import time
import cv2
import numpy as np
from qtpy import QtCore, QtGui
from qtpy.QtWidgets import QWidget, QPushButton, QGroupBox
from qtpy.QtWidgets import QApplication
from qtpy.QtWidgets import QLabel, QVBoxLayout, QHBoxLayout
from qtpy.QtGui import QPixmap
from qtpy.QtCore import QThread, Signal, Slot

logger = logging.getLogger(__name__)


class VideoPlayerThread(QThread):
    """
    Use OpenCV to read video frames at native FPS and feed them back to the GUI thread.
    """

    pixmap_updated_signal = Signal(np.ndarray)

    def __init__(self, video_url=None, *, pace_to_fps: bool = True):
        super().__init__()
        self.video_url = video_url
        self.run_flag = True
        self.back_flag = False
        self.pause_flag = False
        self.pace_to_fps = bool(pace_to_fps)
        self._track_backpressure = False
        self._backpressure_lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._in_flight_frames = 0
        self._max_in_flight_frames = 2
        self.cap = cv2.VideoCapture(self.video_url)
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video: {self.video_url}")
        raw_count = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frame_count = max(0, int(raw_count) if raw_count is not None else 0)
        raw_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 30.0
        self.frame_interval = 1.0 / self.fps
        self.frame_idx = 0

    def enable_backpressure(self, max_in_flight: int = 2) -> None:
        with self._backpressure_lock:
            self._track_backpressure = True
            self._max_in_flight_frames = max(1, int(max_in_flight))
            self._in_flight_frames = 0

    def mark_frame_consumed(self) -> None:
        with self._backpressure_lock:
            self._in_flight_frames = max(0, self._in_flight_frames - 1)

    def _interruptible_sleep(self, duration_s: float) -> None:
        deadline = time.perf_counter() + max(0.0, float(duration_s))
        while self.run_flag and not self.back_flag:
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break
            time.sleep(min(0.02, remaining))

    def run(self):
        try:
            next_frame_deadline = time.perf_counter()
            while self.run_flag and self.cap is not None and self.cap.isOpened():
                if self.back_flag:
                    # Jump back 10 frames from the last displayed frame, clamped to 0.
                    target = max(self.frame_idx - 10, 0)
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    self.frame_idx = target
                    self.back_flag = False
                    next_frame_deadline = time.perf_counter()

                if self.pause_flag:
                    time.sleep(0.02)
                    next_frame_deadline = time.perf_counter()
                    continue

                if self._track_backpressure:
                    with self._backpressure_lock:
                        congested = self._in_flight_frames >= self._max_in_flight_frames
                    if congested:
                        time.sleep(0.005)
                        continue

                ret, frame = self.cap.read()
                if not ret or frame is None:
                    break

                pos_after = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
                self.frame_idx = (
                    max(0, pos_after - 1) if pos_after > 0 else self.frame_idx
                )

                rgb_img = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if self._track_backpressure:
                    with self._backpressure_lock:
                        self._in_flight_frames += 1
                self.pixmap_updated_signal.emit(rgb_img)

                if self.pace_to_fps and self.frame_interval > 0.0:
                    next_frame_deadline += self.frame_interval
                    now = time.perf_counter()
                    sleep_for = next_frame_deadline - now
                    if sleep_for > 0.0:
                        self._interruptible_sleep(sleep_for)
                    elif sleep_for < -self.frame_interval * 2.0:
                        # Reset pacing clock after decode stalls to avoid burst catch-up.
                        next_frame_deadline = now

                while self.pause_flag and self.run_flag and not self.back_flag:
                    time.sleep(0.02)
                    next_frame_deadline = time.perf_counter()

            if not self.run_flag:
                return
        finally:
            self._release()

    def stop(self, timeout_ms: int = 2000) -> bool:
        self.run_flag = False
        self.pause_flag = False
        self.back_flag = False
        if QtCore.QThread.currentThread() is self:
            return False
        if self.isRunning():
            exited = bool(self.wait(max(0, int(timeout_ms))))
            if not exited:
                # Never call cap.release() concurrently while cap.read() is still
                # executing in the worker thread; let run()'s finally block release it.
                logger.warning(
                    "VideoPlayerThread did not exit within %dms; deferring capture release to worker exit.",
                    int(timeout_ms),
                )
                return False
        self._release()
        return True

    def _release(self):
        with self._cap_lock:
            cap = getattr(self, "cap", None)
            if cap is None:
                return
            self.cap = None
        try:
            if cap.isOpened():
                cap.release()
        except (cv2.error, RuntimeError, OSError, AttributeError):
            logger.debug(
                "Failed to release VideoCapture during VideoPlayerThread teardown",
                exc_info=True,
            )


class VideoPlayerWindow(QWidget):
    def __init__(self, video_url=None):
        super().__init__()
        self.setWindowTitle("Annolid Video Player")
        self.video_url = video_url
        assert self.video_url is not None
        # Use a label that holds the image
        self.image_label = QLabel(self)

        self.group_btn = QGroupBox(self)
        self.back_btn = QPushButton(self)
        self.back_btn.setText("Back 10 frames")
        self.back_btn.pressed.connect(self.on_back_btn_pressed)

        self.play_btn = QPushButton(self)
        self.play_btn.setText("Play")
        self.play_btn.pressed.connect(self.on_play_btn_pressed)

        self.pause_btn = QPushButton(self)
        self.pause_btn.setText("Pause")
        self.pause_btn.pressed.connect(self.on_pause_btn_pressed)

        vbox = QVBoxLayout()
        hbox = QHBoxLayout()
        vbox.addWidget(self.image_label)
        hbox.addWidget(self.back_btn)
        hbox.addWidget(self.play_btn)
        hbox.addWidget(self.pause_btn)
        self.group_btn.setLayout(hbox)
        vbox.addWidget(self.group_btn)

        self.setLayout(vbox)
        self.thread = VideoPlayerThread(self.video_url)
        self.thread.enable_backpressure(max_in_flight=2)
        self.thread.pixmap_updated_signal.connect(
            self.update_image, QtCore.Qt.QueuedConnection
        )
        self.thread.start()

    def rgb_to_qt(self, rgb_image):
        """Convert an RGB uint8 image to a QPixmap safely."""
        arr = np.ascontiguousarray(rgb_image, dtype=np.uint8)
        h, w, _ = arr.shape
        img_qt = QtGui.QImage(
            arr.data, w, h, arr.strides[0], QtGui.QImage.Format_RGB888
        )
        return QPixmap.fromImage(img_qt)

    @Slot(np.ndarray)
    def update_image(self, rgb_img):
        """Update the image_label with a new RGB image."""
        try:
            qt_img = self.rgb_to_qt(rgb_img)
            self.image_label.setPixmap(qt_img)
        finally:
            self.thread.mark_frame_consumed()

    def on_back_btn_pressed(self):
        self.thread.back_flag = True

    def on_pause_btn_pressed(self):
        self.thread.pause_flag = True
        self.thread.back_flag = False

    def on_play_btn_pressed(self):
        self.thread.pause_flag = False
        self.thread.back_flag = False

    def closeEvent(self, event):
        self.thread.stop()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    vp = VideoPlayerWindow("my_video.mkv")
    vp.show()
    sys.exit(app.exec_())
