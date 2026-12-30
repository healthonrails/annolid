from pathlib import Path
import os
from typing import Optional
from qtpy.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QGridLayout,
    QHeaderView,
    QComboBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QFileDialog,
    QTableWidgetItem,
    QProgressBar,
    QMessageBox,
    QAbstractItemView,
    QTextEdit,
)
from qtpy.QtCore import Signal, Qt, Slot
from annolid.data.videos import extract_frames_from_video
from annolid.gui.qt_compat import configure_compact_combo
from annolid.gui.workers import (
    FrameExtractorWorker,
    ProcessVideosWorker,
    TrackAllWorker,
)
from annolid.infrastructure import AnnotationStore
from annolid.infrastructure.filesystem import find_most_recent_file
from annolid.utils.logger import logger


class VideoManagerWidget(QWidget):
    video_selected = Signal(str)
    close_video_requested = Signal()
    output_folder_ready = Signal(str)
    json_saved = Signal(str, str)
    track_all_worker_created = Signal(TrackAllWorker)

    def __init__(self, parent=None):
        super().__init__(parent)

        # Layouts
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(6, 6, 6, 6)
        self.main_layout.setSpacing(6)
        self.button_layout = QGridLayout()
        self.button_layout.setContentsMargins(0, 0, 0, 0)
        self.button_layout.setHorizontalSpacing(4)
        self.button_layout.setVerticalSpacing(4)

        # Set to track imported videos
        self.imported_videos = set()

        # Import Button
        self.import_button = QPushButton("Import…")
        self.import_button.setToolTip("Import a folder of video files")
        self.import_button.clicked.connect(self.import_videos)

        # Track All Button (replaces Batch Predict)
        self.track_all_button = QPushButton("Track All")
        self.track_all_button.setToolTip(
            "Batch propagate labeled segments across all imported videos"
        )
        self.track_all_button.clicked.connect(self.track_all_videos)

        self.stop_track_button = QPushButton("Stop")
        self.stop_track_button.setToolTip("Stop active batch tracking")
        self.stop_track_button.clicked.connect(self.stop_tracking)
        self.stop_track_button.setVisible(False)

        # Extract Frames Button
        self.extract_frames_button = QPushButton("Extract")
        self.extract_frames_button.setToolTip(
            "Extract frames from imported videos for annotation"
        )
        self.extract_frames_button.clicked.connect(self.extract_frames)

        # Cutie checkpoint selector for batch Track All
        self.cutie_model_combo = QComboBox()
        self.cutie_model_combo.addItem(
            "Cutie: Follow Toolbar (default: Original)",
            "__toolbar__",
        )
        self.cutie_model_combo.addItem(
            "Cutie: Original Base Mega (134 MB)",
            "cutie-base-mega.orig.pth",
        )
        self.cutie_model_combo.addItem(
            "Cutie: Improved SAM3 + DINOv3 (30 MB)",
            "cutie-sam3-bodyparts.pth",
        )
        configure_compact_combo(
            self.cutie_model_combo,
            min_chars=6,
            popup_min_width=300,
        )
        self.cutie_model_combo.setToolTip(
            "Choose whether Track All uses the toolbar Cutie selection (default: "
            "Original Cutie Base Mega, 134 MB), explicitly pins Original Cutie, or "
            "uses the improved compact SAM3 + DINOv3 checkpoint (30 MB)."
        )

        # Process All Videos Button
        self.process_all_button = QPushButton("Analyze")
        self.process_all_button.setToolTip("Run batch analysis on all imported videos")
        self.process_all_button.clicked.connect(self.process_all_videos)

        # Clear All Button
        self.clear_all_button = QPushButton("Clear")
        self.clear_all_button.setToolTip("Clear all videos from the table")
        self.clear_all_button.clicked.connect(self.clear_all_content)

        for btn in (
            self.import_button,
            self.track_all_button,
            self.stop_track_button,
            self.extract_frames_button,
            self.process_all_button,
            self.clear_all_button,
        ):
            btn.setMinimumWidth(48)
            btn.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        # Row 0: primary video actions
        self.button_layout.addWidget(self.import_button, 0, 0)
        self.button_layout.addWidget(self.track_all_button, 0, 1)
        self.button_layout.addWidget(self.extract_frames_button, 0, 2)
        self.button_layout.addWidget(self.stop_track_button, 0, 3)

        # Row 1: compact Cutie selector + secondary actions
        self.button_layout.addWidget(self.cutie_model_combo, 1, 0, 1, 2)
        self.button_layout.addWidget(self.process_all_button, 1, 2)
        self.button_layout.addWidget(self.clear_all_button, 1, 3)
        self.button_layout.setColumnStretch(0, 1)
        self.button_layout.setColumnStretch(1, 1)

        self.main_layout.addLayout(self.button_layout)

        # Video Table with compact dock-friendly columns (Path stored in col 1 & tooltip)
        self.video_table = QTableWidget(0, 6)
        self.video_table.setHorizontalHeaderLabels(
            ["Video", "Path", "Load", "Close", "Del", "Labeled"]
        )
        self.video_table.verticalHeader().setVisible(False)
        self.video_table.setAlternatingRowColors(True)
        self.video_table.setShowGrid(False)
        self.video_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.video_table.setColumnHidden(1, True)
        header = self.video_table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        for col_idx in (2, 3, 4, 5):
            header.setSectionResizeMode(col_idx, QHeaderView.ResizeToContents)

        # Progress Bar
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setVisible(False)

        # Chat-Like Display
        self.chat_display = QTextEdit(self)
        self.chat_display.setReadOnly(True)
        self.chat_display.setStyleSheet("""
            QTextEdit {
                background-color: #f8f9fa;
                color: #343a40;
                border: none;
                font-family: 'Arial', sans-serif;
                font-size: 14px;
                padding: 10px;
                border-radius: 8px;
            }
        """)
        self.chat_display.setVisible(False)  # Initially hidden

        # Add widgets to layout
        self.main_layout.addWidget(self.video_table)
        self.main_layout.addWidget(self.progress_bar)
        self.main_layout.addWidget(self.chat_display)

    def import_videos(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Video Folder")
        if not folder_path:
            return

        video_extensions = {
            ".mp4",
            ".avi",
            ".mov",
            ".mkv",
            ".mpg",
            ".mpeg",
            ".m4v",
            ".webm",
            ".wmv",
        }
        video_files = sorted(
            os.path.join(root, file)
            for root, _, files in os.walk(folder_path)
            for file in files
            if os.path.splitext(file)[1].lower() in video_extensions
        )

        for video in video_files:
            if video not in self.imported_videos:
                self.add_video_to_table(video)

    def check_json_exists(self, video_path):
        """Check if a JSON label file exists for the video's first frame."""
        output_folder = Path(video_path).with_suffix("")  # e.g., video_name/
        json_file = find_most_recent_file(output_folder, ".json")
        if json_file and Path(json_file).exists():
            return "Yes"

        store = AnnotationStore.for_frame_path(
            output_folder / f"{output_folder.name}_000000000.json"
        )
        if store.store_path.exists() and next(store.iter_frames(), None) is not None:
            return "Yes"

        return "No"

    def add_video_to_table(self, video_path):
        # Add the video to the imported videos set
        self.imported_videos.add(video_path)
        # Get video name
        video_name = os.path.basename(video_path)

        # Create a new row
        row_position = self.video_table.rowCount()
        self.video_table.insertRow(row_position)

        # Add Name (with full path tooltip) and hidden Path item
        name_item = QTableWidgetItem(video_name)
        name_item.setToolTip(video_path)
        self.video_table.setItem(row_position, 0, name_item)
        self.video_table.setItem(row_position, 1, QTableWidgetItem(video_path))

        # Add Load Button
        load_button = QPushButton("Load")
        # Use a partial to pass video_path, row determination will be dynamic
        load_button.clicked.connect(
            lambda checked=False, vp=video_path: self.load_video_and_response(vp)
        )  # Pass video_path
        self.video_table.setCellWidget(row_position, 2, load_button)

        # Add Close Button
        close_button = QPushButton("Close")
        # For close, knowing the row index might not be as critical if it just emits a global close
        close_button.clicked.connect(
            lambda checked=False,
            r=row_position: self.close_video_and_clear_by_sender_or_row(r)
        )
        self.video_table.setCellWidget(row_position, 3, close_button)

        # Add Delete Button
        delete_button = QPushButton("Delete")
        # Connect to a new slot that dynamically finds the row
        delete_button.clicked.connect(self._handle_delete_button_clicked)
        # Store video_path on the button itself for easy retrieval
        delete_button.setProperty("video_path", video_path)
        self.video_table.setCellWidget(row_position, 4, delete_button)

        # Add JSON Labeled Status
        json_status = self.check_json_exists(video_path)
        json_item = QTableWidgetItem(json_status)
        json_item.setFlags(json_item.flags() & ~Qt.ItemIsEditable)
        self.video_table.setItem(row_position, 5, json_item)

    @Slot()
    def _handle_delete_button_clicked(self):
        button = self.sender()  # Get the button that was clicked
        if button:
            # Find the row of this button
            for row in range(self.video_table.rowCount()):
                # Check if cellWidget in column 4 (Delete button column) is our button
                if self.video_table.cellWidget(row, 4) == button:
                    video_path_to_delete = button.property(
                        "video_path"
                    )  # Retrieve stored path
                    # Now call the original delete_video logic with the correct current row
                    self.delete_video(row, video_path_to_delete)
                    break  # Found and processed, exit loop

    def close_video_and_clear_by_sender_or_row(self, fallback_row=None):
        button = self.sender()
        row_closed = -1
        video_name_closed = "Unknown"

        if button:
            for row in range(self.video_table.rowCount()):
                # Assuming close is in col 3
                if self.video_table.cellWidget(row, 3) == button:
                    row_closed = row
                    item = self.video_table.item(row, 0)  # Get name item
                    if item:
                        video_name_closed = item.text()
                    break
        elif fallback_row is not None:
            row_closed = fallback_row
            item = self.video_table.item(fallback_row, 0)
            if item:
                video_name_closed = item.text()

        self.close_video_requested.emit()
        self.chat_display.clear()
        self.chat_display.setVisible(False)
        if row_closed != -1:
            QMessageBox.information(
                self,
                "Video Closed",
                f"Video '{video_name_closed}' (formerly at row {row_closed + 1}) interface closed.",
            )
        else:
            QMessageBox.information(self, "Video Closed", "Video interface closed.")

    def load_video_and_response(self, video_path):
        response_file = Path(video_path).with_suffix(".txt")

        # Check if response file exists
        if response_file.exists():
            try:
                # Read response content
                with open(response_file, "r", encoding="utf-8") as file:
                    content = file.read()

                # Emit signal to load the video (or pass to a player widget)
                self.video_selected.emit(video_path)

                # Display the response content in the chat-like display area
                self.chat_display.setVisible(True)
                self.chat_display.clear()
                self.chat_display.append(
                    f"<b>Response for:</b> {os.path.basename(video_path)}<br><br>"
                )
                self.chat_display.append(content.replace("\n", "<br>"))

            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load response: {e}")
        else:
            self.video_selected.emit(video_path)

    def _resolve_selected_cutie_weights_path(self) -> Optional[str]:
        """Resolve the Cutie checkpoint path for batch Track All."""
        selected = str(self.cutie_model_combo.currentData() or "").strip()
        if selected and selected != "__toolbar__":
            return selected

        seen_ids: set[int] = set()
        for host in (self.parent(), self.window()):
            if host is None or id(host) in seen_ids:
                continue
            seen_ids.add(id(host))

            resolve_identity = getattr(host, "_resolve_model_identity", None)
            is_cutie_fn = getattr(host, "_is_cutie_tracking_model", None)
            resolve_weights = getattr(
                host, "_resolve_effective_cutie_weights_path", None
            )
            ai_combo = getattr(host, "_selectAiModelComboBox", None) or getattr(
                host, "aiModelComboBox", None
            )
            if callable(resolve_identity) and ai_combo is not None:
                selected_text = str(ai_combo.currentText() or "").strip()
                identifier, model_weight = resolve_identity(selected_text)
                if callable(is_cutie_fn) and is_cutie_fn(identifier):
                    if callable(resolve_weights):
                        return resolve_weights(model_weight)
                    cleaned = str(model_weight or "").strip()
                    if cleaned and cleaned != "Cutie.pt":
                        return cleaned

            override = str(getattr(host, "cutie_weights_override", "") or "").strip()
            if override:
                return override
        return None

    def track_all_videos(self):
        """Initiate Track All for all imported videos with JSON label files."""
        if not self.imported_videos:
            QMessageBox.warning(
                self, "No Videos", "Please import videos before tracking."
            )
            return

        # Get all video paths
        video_paths = [
            self.video_table.item(row, 1).text()
            for row in range(self.video_table.rowCount())
        ]

        worker_config = {}
        host = self.parent()
        if host is not None:
            use_cpu_only = bool(getattr(host, "use_cpu_only", False))
            if use_cpu_only:
                worker_config["use_cpu_only"] = True
            of_source = getattr(host, "optical_flow_manager", None)
            if of_source is not None:
                from annolid.motion.optical_flow import optical_flow_settings_from

                worker_config.update(
                    optical_flow_settings_from(of_source, use_cpu_only=use_cpu_only)
                )
        resolved_cutie_weights = self._resolve_selected_cutie_weights_path()
        if resolved_cutie_weights:
            worker_config["model_weights_path"] = resolved_cutie_weights

        # Initialize worker
        self.worker = TrackAllWorker(
            video_paths=video_paths,
            config=worker_config,
            parent=self,
        )
        self.track_all_worker_created.emit(self.worker)  # Emit the worker instance
        self.worker.progress.connect(self.update_track_progress)
        self.worker.finished.connect(self.on_track_all_complete)
        self.worker.error.connect(self.show_error)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.chat_display.setVisible(True)
        self.stop_track_button.setVisible(True)
        self.worker.start()

    def stop_tracking(self):
        """Stop the Track All worker."""
        if hasattr(self, "worker") and self.worker.isRunning():
            self.worker.stop()
            # Also tell AnnolidWindow to finalize progress for the video that was interrupted
            current_video = getattr(self.worker, "current_processing_video_path", None)
            if (
                self.parent()
                and hasattr(self.parent(), "_handle_track_all_video_finished")
                and current_video
            ):
                self.parent()._handle_track_all_video_finished(current_video)
        self.stop_track_button.setVisible(False)
        self.progress_bar.setVisible(False)

    def update_track_progress(self, percentage, message):
        """Update progress bar and chat display."""
        self.progress_bar.setValue(percentage)
        self.chat_display.append(f"<b>{message}</b><br>")
        self.chat_display.ensureCursorVisible()

    def on_track_all_complete(self, message):
        """Handle completion of Track All."""
        QMessageBox.information(self, "Track All Complete", message)
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)
        self.update_json_status()  # Refresh JSON Labeled column
        for video_path in self.imported_videos:
            output_folder = Path(video_path).with_suffix("")
            self.output_folder_ready.emit(str(output_folder))

    def show_error(self, error_message):
        """Display error message in chat display and as a warning."""
        self.chat_display.append(f"<b>Error:</b> {error_message}<br>")
        QMessageBox.warning(self, "Error", error_message)

    def delete_video(self, row, video_path):
        if (
            QMessageBox.question(
                self,
                "Delete Video",
                "Are you sure you want to delete this video from the list?",
                QMessageBox.Yes | QMessageBox.No,
            )
            == QMessageBox.Yes
        ):
            self.imported_videos.discard(video_path)
            self.video_table.removeRow(row)

    def display_latest_response(self):
        # Get selected video
        selected_row = self.video_table.currentRow()
        if selected_row == -1:
            QMessageBox.warning(self, "No Selection", "Please select a video.")
            return

        video_path = self.video_table.item(selected_row, 1).text()
        response_file = Path(video_path).with_suffix(".txt")

        if not response_file.exists():
            QMessageBox.warning(
                self, "File Not Found", "No response file found for the selected video."
            )
            return

        # Display response content
        try:
            with open(response_file, "r", encoding="utf-8") as file:
                content = file.read()

            self.chat_display.setVisible(True)
            self.chat_display.clear()
            self.chat_display.append(
                f"<b>Response for:</b> {response_file.name}<br><br>"
            )
            self.chat_display.append(content.replace("\n", "<br>"))

        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load response: {e}")

    def update_progress(self, value):
        """
        Update the progress bar or log progress.
        """
        self.progress_bar.setValue(value)

    def clear_all_content(self):
        """
        Clear all imported videos, reset the table, and clear the chat display.
        """
        # Emit the close video signal
        self.close_video_requested.emit()
        # Clear imported videos set
        self.imported_videos.clear()

        # Clear the video table
        self.video_table.setRowCount(0)

        # Clear chat display
        self.chat_display.clear()
        self.chat_display.setVisible(False)

        # Optionally, notify the user
        QMessageBox.information(
            self, "Clear All", "All videos and results have been cleared."
        )

    def update_json_status(self):
        """Update the JSON Labeled column for all videos in the table."""
        for row in range(self.video_table.rowCount()):
            video_path = self.video_table.item(row, 1).text()
            json_status = self.check_json_exists(video_path)
            json_item = QTableWidgetItem(json_status)
            json_item.setFlags(json_item.flags() & ~Qt.ItemIsEditable)
            self.video_table.setItem(row, 5, json_item)

    @Slot(str, str)
    def update_json_column(self, video_path, json_filename):
        """
        Update the 'JSON Labeled' column for the given video when a JSON is saved.

        Args:
            video_path (str): Path to the video file.
            json_filename (str): Path to the saved JSON file.
        """
        try:
            json_filename = Path(json_filename)
            # Validate JSON file
            if not json_filename.exists() or json_filename.suffix != ".json":
                logger.warning(f"Invalid JSON file: {json_filename}")
                return

            # Find the row for the video_path
            for row in range(self.video_table.rowCount()):
                if self.video_table.item(row, 1).text() == video_path:
                    # Update JSON Labeled column to "Yes"
                    json_item = QTableWidgetItem("Yes")
                    json_item.setFlags(json_item.flags() & ~Qt.ItemIsEditable)
                    self.video_table.setItem(row, 5, json_item)
                    logger.debug(f"Updated JSON Labeled to 'Yes' for {video_path}")
                    break
            else:
                logger.warning(f"Video not found in table: {video_path}")

        except Exception as e:
            logger.error(
                f"Failed to update JSON Labeled for {video_path}: {str(e)}",
                exc_info=True,
            )

    def on_extraction_complete(self, output_folder):
        if output_folder:
            QMessageBox.information(
                self, "Extraction Complete", "Frame extraction finished successfully!"
            )
            self.output_folder_ready.emit(output_folder)
        else:
            QMessageBox.information(
                self,
                "Selection Complete",
                "Saved frame selection queues beside each video (no PNGs extracted). "
                "Open any video to start labeling from its Label Queue.",
            )
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

    def on_processing_complete(self, message):
        """
        Handle completion of video processing.
        """
        QMessageBox.information(self, "Processing Complete", message)
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(False)

    def extract_frames(self):
        if not self.imported_videos:
            QMessageBox.warning(
                self, "No Videos", "Please import videos before extracting frames."
            )
            return

        existing_worker = getattr(self, "worker", None)
        if existing_worker is not None and existing_worker.isRunning():
            QMessageBox.information(
                self,
                "Extraction Running",
                "Batch frame selection/extraction is already running. Please wait for it to finish.",
            )
            return

        from annolid.gui.widgets.extract_frame_dialog import ExtractFrameDialog

        sample_video = next(iter(sorted(self.imported_videos)), None)
        dlg = ExtractFrameDialog(
            sample_video,
            self,
            default_extract_images=True,
        )
        dlg.setWindowTitle(
            f"Batch Select / Extract Frames ({len(self.imported_videos)} video(s))"
        )
        dlg._set_frame_count(20)
        if dlg.exec_() != dlg.Accepted:
            return
        cfg = dlg.build_config()

        output_folder = ""
        if cfg.extract_images:
            output_folder = dlg.out_dir or QFileDialog.getExistingDirectory(
                self, "Select Output Folder"
            )
            if not output_folder:
                return

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.worker = FrameExtractorWorker(
            sorted(self.imported_videos),
            output_folder,
            num_frames=cfg.num_frames,
            algo=cfg.algo,
            task=cfg.task,
            feature_backend=cfg.feature_backend,
            extract_images=cfg.extract_images,
            selection_config=cfg,
        )
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_extraction_complete)
        self.worker.error.connect(self.show_error)
        self.worker.start()

    def run_frame_extraction(self, output_folder):
        try:
            total_videos = len(self.imported_videos)
            for idx, video_path in enumerate(self.imported_videos, start=1):
                # Extract frames for the current video
                extract_frames_from_video(video_path, output_folder, num_frames=5)

                # Update progress bar
                progress = int((idx / total_videos) * 100)
                self.progress_bar.setValue(progress)

            self.progress_bar.setValue(100)
            QMessageBox.information(self, "Success", "Frame extraction completed.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"An error occurred: {e}")
        finally:
            self.progress_bar.setVisible(False)

    def process_all_videos(self):
        if not self.imported_videos:
            QMessageBox.warning(
                self, "No Videos", "Please import videos before processing."
            )
            return

        # Initialize behavior agent
        try:
            from annolid.services.inference import initialize_behavior_video_agent

            agent = initialize_behavior_video_agent()
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to initialize agent: {str(e)}")
            return

        # Create and start the worker
        self.worker = ProcessVideosWorker(self.imported_videos, agent)
        self.worker.progress.connect(self.update_progress)
        self.worker.finished.connect(self.on_processing_complete)
        self.worker.error.connect(self.show_error)

        # Show progress bar
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)

        # Start the worker thread
        self.worker.start()
