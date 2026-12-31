"""Tab and UI layout builder mixin for ``PoseWorkbenchWidget``."""

from __future__ import annotations


from qtpy import QtCore, QtWidgets


__all__ = ["PoseWorkbenchTabsMixin"]


class PoseWorkbenchTabsMixin:
    """Construct the seven workbench tabs and shared canvas display controls."""

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Shared Canvas Display Controls bar (live SLEAP/DLC canvas visualization settings).
        canvas_box = QtWidgets.QGroupBox("Canvas Pose Display Controls")
        canvas_vbox = QtWidgets.QVBoxLayout(canvas_box)
        canvas_vbox.setSpacing(6)
        canvas_row = QtWidgets.QHBoxLayout()
        canvas_row.setSpacing(8)
        canvas_row.addWidget(QtWidgets.QLabel("Color mode:"))
        self.canvas_color_combo = QtWidgets.QComboBox()
        self.canvas_color_combo.addItem("By Instance (Animal)", "instance")
        self.canvas_color_combo.addItem("By Bodypart (DLC)", "bodypart")
        self.canvas_color_combo.addItem("By Confidence (Score)", "confidence")
        self.canvas_color_combo.currentIndexChanged.connect(
            self._apply_canvas_display_settings
        )
        canvas_row.addWidget(self.canvas_color_combo)

        canvas_row.addWidget(QtWidgets.QLabel("Canvas p-cutoff:"))
        self.canvas_pcutoff_spin = QtWidgets.QDoubleSpinBox()
        self.canvas_pcutoff_spin.setRange(0.0, 1.0)
        self.canvas_pcutoff_spin.setSingleStep(0.05)
        self.canvas_pcutoff_spin.setDecimals(2)
        self.canvas_pcutoff_spin.setValue(0.0)
        self.canvas_pcutoff_spin.setToolTip(
            "Hide predicted keypoints below this confidence score on the canvas (0.00 = show all)"
        )
        self.canvas_pcutoff_spin.valueChanged.connect(
            self._apply_canvas_display_settings
        )
        canvas_row.addWidget(self.canvas_pcutoff_spin)

        self.canvas_show_labels_cb = QtWidgets.QCheckBox(
            "Show keypoint labels on canvas"
        )
        self.canvas_show_labels_cb.setChecked(False)
        self.canvas_show_labels_cb.toggled.connect(self._apply_canvas_display_settings)
        canvas_row.addWidget(self.canvas_show_labels_cb)
        canvas_row.addStretch(1)
        canvas_vbox.addLayout(canvas_row)

        canvas_row2 = QtWidgets.QHBoxLayout()
        canvas_row2.setSpacing(8)
        self.canvas_show_occluded_cb = QtWidgets.QCheckBox("Show occluded (Shift+V)")
        self.canvas_show_occluded_cb.setChecked(True)
        self.canvas_show_occluded_cb.setToolTip(
            "Show or hide occluded pose keypoints on the canvas"
        )
        self.canvas_show_occluded_cb.toggled.connect(
            self._apply_canvas_display_settings
        )
        canvas_row2.addWidget(self.canvas_show_occluded_cb)

        canvas_row2.addWidget(QtWidgets.QLabel("Focus:"))
        self.canvas_focus_combo = QtWidgets.QComboBox()
        self.canvas_focus_combo.addItem("Manual", "manual")
        self.canvas_focus_combo.addItem("Only selected instance", "selected_only")
        self.canvas_focus_combo.addItem(
            "All visible + selected occluded", "all_visible_selected_occluded"
        )
        self.canvas_focus_combo.setToolTip(
            "Transient instance focus mode (resets to Manual on launch)"
        )
        self.canvas_focus_combo.currentIndexChanged.connect(
            self._apply_canvas_display_settings
        )
        canvas_row2.addWidget(self.canvas_focus_combo)

        self.canvas_trails_cb = QtWidgets.QCheckBox("Live trails")
        self.canvas_trails_cb.setChecked(False)
        self.canvas_trails_cb.toggled.connect(self._apply_canvas_display_settings)
        canvas_row2.addWidget(self.canvas_trails_cb)

        self.canvas_trail_len_spin = QtWidgets.QSpinBox()
        self.canvas_trail_len_spin.setRange(2, 120)
        self.canvas_trail_len_spin.setValue(15)
        self.canvas_trail_len_spin.setSuffix(" f")
        self.canvas_trail_len_spin.setToolTip("Live motion trail window (frames)")
        self.canvas_trail_len_spin.valueChanged.connect(
            self._apply_canvas_display_settings
        )
        canvas_row2.addWidget(self.canvas_trail_len_spin)

        self.canvas_trail_node_combo = QtWidgets.QComboBox()
        self.canvas_trail_node_combo.addItem("Centroid", "centroid")
        self.canvas_trail_node_combo.addItem("All keypoints", "all")
        self.canvas_trail_node_combo.currentIndexChanged.connect(
            self._apply_canvas_display_settings
        )
        canvas_row2.addWidget(self.canvas_trail_node_combo)
        canvas_row2.addStretch(1)
        canvas_vbox.addLayout(canvas_row2)
        root.addWidget(canvas_box)

        # Shared PoseSchema selector
        schema_row = QtWidgets.QHBoxLayout()
        schema_row.addWidget(QtWidgets.QLabel("Pose Schema (optional):"))
        self.pose_schema_edit = QtWidgets.QLineEdit()
        self.pose_schema_edit.setPlaceholderText(
            "Auto-discovered pose_schema.json / .yaml"
        )
        schema_btn = QtWidgets.QPushButton("Browse…")
        schema_btn.clicked.connect(
            lambda: self._browse_file(
                self.pose_schema_edit,
                "Select Pose Schema",
                "Pose Schema (*.json *.yaml *.yml);;All Files (*)",
            )
        )
        schema_row.addWidget(self.pose_schema_edit, 1)
        schema_row.addWidget(schema_btn)
        self.open_fastpose_studio_btn = QtWidgets.QPushButton("FastPose Studio…")
        self.open_fastpose_studio_btn.setToolTip(
            "Open FastPose Studio to train models, run ONNX/INT8 inference, benchmark, and generate unified results reports"
        )
        self.open_fastpose_studio_btn.clicked.connect(self._open_fastpose_studio)
        schema_row.addWidget(self.open_fastpose_studio_btn)
        self.open_vlm_kp_draft_btn = QtWidgets.QPushButton("VLM Keypoint Draft…")
        self.open_vlm_kp_draft_btn.setToolTip(
            "Open VLM Keypoint Draft Studio to draft anatomical keypoints zero-shot from plain-language descriptions with confidence-guided selective review"
        )
        self.open_vlm_kp_draft_btn.clicked.connect(self._open_vlm_keypoint_draft_studio)
        schema_row.addWidget(self.open_vlm_kp_draft_btn)
        self.open_kpms_studio_btn = QtWidgets.QPushButton("Keypoint-MoSeq…")
        self.open_kpms_studio_btn.setToolTip(
            "Open Keypoint-MoSeq Studio for unsupervised behavioral syllable discovery, trajectory plots, dendrograms, and cohort stats"
        )
        self.open_kpms_studio_btn.clicked.connect(self._open_keypoint_moseq_studio)
        schema_row.addWidget(self.open_kpms_studio_btn)
        root.addLayout(schema_row)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_eval_tab(), "1. Evaluate Pose")
        self.tabs.addTab(self._build_filter_tab(), "2. Filter && Clean")
        self.tabs.addTab(self._build_outliers_tab(), "3. Active Learning Outliers")
        self.tabs.addTab(self._build_kinematics_tab(), "4. Pose Kinematics")
        self.tabs.addTab(
            self._build_video_and_swap_tab(), "5. Labeled Video && Swap IDs"
        )
        self.tabs.addTab(self._build_qc_tab(), "6. Label QC")
        self.tabs.addTab(self._build_cutie_pose_id_tab(), "7. Cutie Mask -> Pose ID")
        root.addWidget(self.tabs, 1)

        status_row = QtWidgets.QHBoxLayout()
        self.status_label = QtWidgets.QLabel("Ready.")
        self.status_label.setWordWrap(True)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(160)
        self.progress_bar.setVisible(False)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.progress_bar)
        root.addLayout(status_row)

    def _build_path_row(
        self,
        label: str,
        placeholder: str,
        *,
        allow_dir: bool = True,
        save_mode: bool = False,
        file_filter: str = "All Files (*)",
    ) -> tuple[QtWidgets.QHBoxLayout, QtWidgets.QLineEdit]:
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel(label))
        edit = QtWidgets.QLineEdit()
        edit.setPlaceholderText(placeholder)
        row.addWidget(edit, 1)
        if save_mode:
            btn = QtWidgets.QPushButton("Save As…")
            btn.clicked.connect(
                lambda: self._browse_save_file(edit, f"Select {label}", file_filter)
            )
            row.addWidget(btn)
        else:
            btn_file = QtWidgets.QPushButton("File…")
            btn_file.clicked.connect(
                lambda: self._browse_file(edit, f"Select {label}", file_filter)
            )
            row.addWidget(btn_file)
            if allow_dir:
                btn_dir = QtWidgets.QPushButton("Folder…")
                btn_dir.clicked.connect(
                    lambda: self._browse_dir(edit, f"Select {label}")
                )
                row.addWidget(btn_dir)
        return row, edit

    def _build_eval_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(6)

        r_gt, self.eval_gt_edit = self._build_path_row(
            "Ground Truth:",
            "LabelMe folder, SLEAP .slp/.h5, DLC CSV/H5/project, or COCO JSON",
        )
        r_pr, self.eval_pred_edit = self._build_path_row(
            "Predictions:",
            "Predicted LabelMe folder, SLEAP, DLC CSV/H5, COCO JSON, or tracking CSV",
        )
        layout.addLayout(r_gt)
        layout.addLayout(r_pr)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("p-cutoff:"))
        self.eval_pcutoff_spin = QtWidgets.QDoubleSpinBox()
        self.eval_pcutoff_spin.setRange(0.0, 1.0)
        self.eval_pcutoff_spin.setSingleStep(0.05)
        self.eval_pcutoff_spin.setValue(0.60)
        opts.addWidget(self.eval_pcutoff_spin)

        opts.addWidget(QtWidgets.QLabel("OKS sigma:"))
        self.eval_sigma_spin = QtWidgets.QDoubleSpinBox()
        self.eval_sigma_spin.setRange(0.005, 0.5)
        self.eval_sigma_spin.setSingleStep(0.01)
        self.eval_sigma_spin.setDecimals(3)
        self.eval_sigma_spin.setValue(0.05)
        opts.addWidget(self.eval_sigma_spin)

        self.eval_run_btn = QtWidgets.QPushButton("Run Evaluation")
        self.eval_run_btn.clicked.connect(self._run_eval)
        self.eval_export_btn = QtWidgets.QPushButton("Export HTML/CSV/JSON Report…")
        self.eval_export_btn.setEnabled(False)
        self.eval_export_btn.clicked.connect(self._export_eval_report)
        opts.addStretch(1)
        opts.addWidget(self.eval_run_btn)
        opts.addWidget(self.eval_export_btn)
        layout.addLayout(opts)

        self.eval_summary_label = QtWidgets.QLabel(
            "Run evaluation to inspect RMSE, p50/p90/p95, PCK, OKS mAP, and L/R swap rate."
        )
        self.eval_summary_label.setWordWrap(True)
        layout.addWidget(self.eval_summary_label)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.eval_kp_table = QtWidgets.QTableWidget(0, 8)
        self.eval_kp_table.setHorizontalHeaderLabels(
            [
                "Keypoint",
                "Matched",
                "Recall",
                "RMSE (px)",
                "RMSE@pcut",
                "p50",
                "p90",
                "p95",
            ]
        )
        self.eval_kp_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.eval_kp_table.horizontalHeader().setStretchLastSection(True)
        splitter.addWidget(self.eval_kp_table)

        self.eval_worst_table = QtWidgets.QTableWidget(0, 6)
        self.eval_worst_table.setHorizontalHeaderLabels(
            [
                "Frame",
                "Image",
                "Matched Inst",
                "Missing KPs",
                "Mean Err (px)",
                "L/R Swaps",
            ]
        )
        self.eval_worst_table.setEditTriggers(
            QtWidgets.QAbstractItemView.NoEditTriggers
        )
        self.eval_worst_table.horizontalHeader().setStretchLastSection(True)
        self.eval_worst_table.setToolTip(
            "Double-click any row to seek the main canvas to that frame"
        )
        self.eval_worst_table.cellDoubleClicked.connect(
            lambda row, _col: self._emit_jump_from_table(self.eval_worst_table, row)
        )
        splitter.addWidget(self.eval_worst_table)
        layout.addWidget(splitter, 1)
        return page

    def _build_filter_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(6)

        r_src, self.filter_src_edit = self._build_path_row(
            "Input Pose:", "LabelMe folder, SLEAP .slp/.h5, or DLC CSV/H5"
        )
        r_out, self.filter_out_edit = self._build_path_row(
            "Output Path:", "Optional output folder/file (default: <source>_filtered)"
        )
        layout.addLayout(r_src)
        layout.addLayout(r_out)

        grid = QtWidgets.QGridLayout()
        grid.addWidget(QtWidgets.QLabel("Smoothing filter:"), 0, 0)
        self.filter_method_combo = QtWidgets.QComboBox()
        for label, key in (
            ("Savitzky-Golay (zero-phase)", "savgol"),
            ("Median (spike removal)", "median"),
            ("One-Euro (adaptive)", "one_euro"),
            ("Moving Average", "moving_average"),
            ("None (clean/interpolate only)", "none"),
        ):
            self.filter_method_combo.addItem(label, key)
        grid.addWidget(self.filter_method_combo, 0, 1)

        grid.addWidget(QtWidgets.QLabel("Window (odd frames):"), 0, 2)
        self.filter_window_spin = QtWidgets.QSpinBox()
        self.filter_window_spin.setRange(3, 51)
        self.filter_window_spin.setSingleStep(2)
        self.filter_window_spin.setValue(5)
        grid.addWidget(self.filter_window_spin, 0, 3)

        grid.addWidget(QtWidgets.QLabel("Gap interpolation:"), 1, 0)
        self.filter_interp_combo = QtWidgets.QComboBox()
        for label, key in (
            ("Linear", "linear"),
            ("Cubic Spline", "cubic"),
            ("Nearest", "nearest"),
            ("None", "none"),
        ):
            self.filter_interp_combo.addItem(label, key)
        grid.addWidget(self.filter_interp_combo, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Max gap (frames):"), 1, 2)
        self.filter_max_gap_spin = QtWidgets.QSpinBox()
        self.filter_max_gap_spin.setRange(0, 300)
        self.filter_max_gap_spin.setValue(5)
        grid.addWidget(self.filter_max_gap_spin, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Min confidence (p-cutoff):"), 2, 0)
        self.filter_min_conf_spin = QtWidgets.QDoubleSpinBox()
        self.filter_min_conf_spin.setRange(0.0, 1.0)
        self.filter_min_conf_spin.setSingleStep(0.05)
        self.filter_min_conf_spin.setValue(0.0)
        self.filter_min_conf_spin.setSpecialValueText("Disabled (0.00)")
        grid.addWidget(self.filter_min_conf_spin, 2, 1)

        grid.addWidget(QtWidgets.QLabel("Max jump (px/frame):"), 2, 2)
        self.filter_max_jump_spin = QtWidgets.QDoubleSpinBox()
        self.filter_max_jump_spin.setRange(0.0, 2000.0)
        self.filter_max_jump_spin.setSingleStep(5.0)
        self.filter_max_jump_spin.setValue(0.0)
        self.filter_max_jump_spin.setSpecialValueText("Disabled (0)")
        grid.addWidget(self.filter_max_jump_spin, 2, 3)

        self.filter_bone_cb = QtWidgets.QCheckBox(
            "Mask anatomical bone-length outliers (stretch/collapse)"
        )
        self.filter_bone_cb.setChecked(True)
        grid.addWidget(self.filter_bone_cb, 3, 0, 1, 2)

        self.filter_run_btn = QtWidgets.QPushButton("Run Pose Filtering")
        self.filter_run_btn.clicked.connect(self._run_filter)
        grid.addWidget(self.filter_run_btn, 3, 3)
        layout.addLayout(grid)

        self.filter_log_text = QtWidgets.QPlainTextEdit()
        self.filter_log_text.setReadOnly(True)
        self.filter_log_text.setPlaceholderText(
            "Filter report summary will appear here (non-point polygons and zones are always preserved)."
        )
        layout.addWidget(self.filter_log_text, 1)
        return page

    def _build_outliers_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(6)

        r_src, self.out_src_edit = self._build_path_row(
            "Pose Predictions:", "LabelMe folder, SLEAP, DLC CSV/H5, or tracking CSV"
        )
        r_vid, self.out_vid_edit = self._build_path_row(
            "Source Video:",
            "Video file to extract outlier frames from",
            allow_dir=False,
            file_filter="Videos (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        r_dst, self.out_dst_edit = self._build_path_row(
            "Output Folder:", "Folder for outlier PNGs + editable LabelMe JSONs"
        )
        layout.addLayout(r_src)
        layout.addLayout(r_vid)
        layout.addLayout(r_dst)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("Frames:"))
        self.out_num_spin = QtWidgets.QSpinBox()
        self.out_num_spin.setRange(1, 500)
        self.out_num_spin.setValue(20)
        opts.addWidget(self.out_num_spin)

        opts.addWidget(QtWidgets.QLabel("Min gap:"))
        self.out_gap_spin = QtWidgets.QSpinBox()
        self.out_gap_spin.setRange(0, 1000)
        self.out_gap_spin.setValue(10)
        opts.addWidget(self.out_gap_spin)

        opts.addWidget(QtWidgets.QLabel("Min conf:"))
        self.out_conf_spin = QtWidgets.QDoubleSpinBox()
        self.out_conf_spin.setRange(0.0, 1.0)
        self.out_conf_spin.setSingleStep(0.05)
        self.out_conf_spin.setValue(0.60)
        opts.addWidget(self.out_conf_spin)

        self.out_queue_only_cb = QtWidgets.QCheckBox("Queue in video (no extraction)")
        self.out_queue_only_cb.setToolTip(
            "Send selected outlier frames directly to the Label Queue without writing PNG/JSON copies"
        )
        self.out_queue_only_cb.toggled.connect(self._on_outlier_queue_mode_toggled)
        opts.addWidget(self.out_queue_only_cb)

        self.out_run_btn = QtWidgets.QPushButton("Extract Outlier Frames")
        self.out_run_btn.clicked.connect(self._run_outliers)
        self.out_open_btn = QtWidgets.QPushButton("Open Output Folder")
        self.out_open_btn.setEnabled(False)
        self.out_open_btn.clicked.connect(self._open_outlier_output)
        opts.addStretch(1)
        opts.addWidget(self.out_run_btn)
        opts.addWidget(self.out_open_btn)
        layout.addLayout(opts)

        self.out_table = QtWidgets.QTableWidget(0, 6)
        self.out_table.setHorizontalHeaderLabels(
            ["Frame", "Score", "Low Conf", "Jumps", "Bone Outliers", "Reasons"]
        )
        self.out_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.out_table.horizontalHeader().setStretchLastSection(True)
        self.out_table.setToolTip(
            "Double-click any row to seek the main canvas to that frame"
        )
        self.out_table.cellDoubleClicked.connect(
            lambda row, _col: self._emit_jump_from_table(self.out_table, row)
        )
        layout.addWidget(self.out_table, 1)
        return page

    def _build_kinematics_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(6)

        r_src, self.kin_src_edit = self._build_path_row(
            "Pose Source:", "LabelMe folder, SLEAP, DLC CSV/H5, or COCO JSON"
        )
        layout.addLayout(r_src)

        opts = QtWidgets.QHBoxLayout()
        opts.addWidget(QtWidgets.QLabel("FPS:"))
        self.kin_fps_spin = QtWidgets.QDoubleSpinBox()
        self.kin_fps_spin.setRange(0.1, 1000.0)
        self.kin_fps_spin.setValue(30.0)
        opts.addWidget(self.kin_fps_spin)

        opts.addWidget(QtWidgets.QLabel("px/cm:"))
        self.kin_ppc_spin = QtWidgets.QDoubleSpinBox()
        self.kin_ppc_spin.setRange(0.0, 5000.0)
        self.kin_ppc_spin.setValue(0.0)
        self.kin_ppc_spin.setSpecialValueText("Pixels only")
        opts.addWidget(self.kin_ppc_spin)

        opts.addWidget(QtWidgets.QLabel("Min conf:"))
        self.kin_conf_spin = QtWidgets.QDoubleSpinBox()
        self.kin_conf_spin.setRange(0.0, 1.0)
        self.kin_conf_spin.setSingleStep(0.05)
        self.kin_conf_spin.setValue(0.0)
        self.kin_conf_spin.setSpecialValueText("All")
        opts.addWidget(self.kin_conf_spin)

        self.kin_run_btn = QtWidgets.QPushButton("Analyze Pose Kinematics")
        self.kin_run_btn.clicked.connect(self._run_kinematics)
        self.kin_export_btn = QtWidgets.QPushButton("Export CSV / Egocentric Bundle…")
        self.kin_export_btn.setEnabled(False)
        self.kin_export_btn.clicked.connect(self._export_kinematics_bundle)
        opts.addStretch(1)
        opts.addWidget(self.kin_run_btn)
        opts.addWidget(self.kin_export_btn)
        layout.addLayout(opts)

        subtabs = QtWidgets.QTabWidget()
        self.kin_kp_table = QtWidgets.QTableWidget(0, 6)
        self.kin_kp_table.setHorizontalHeaderLabels(
            [
                "Instance",
                "Keypoint",
                "Frames",
                "Mean Speed (px/s)",
                "p95 Speed",
                "Distance (px)",
            ]
        )
        self.kin_kp_table.horizontalHeader().setStretchLastSection(True)
        subtabs.addTab(self.kin_kp_table, "Keypoint Speeds")

        self.kin_bone_table = QtWidgets.QTableWidget(0, 5)
        self.kin_bone_table.setHorizontalHeaderLabels(
            ["Instance", "Bone", "Count", "Median (px)", "Std (px)"]
        )
        self.kin_bone_table.horizontalHeader().setStretchLastSection(True)
        subtabs.addTab(self.kin_bone_table, "Bone Lengths")

        self.kin_angle_table = QtWidgets.QTableWidget(0, 6)
        self.kin_angle_table.setHorizontalHeaderLabels(
            ["Instance", "Joint", "Count", "Mean (deg)", "Std (deg)", "AngVel (deg/s)"]
        )
        self.kin_angle_table.horizontalHeader().setStretchLastSection(True)
        subtabs.addTab(self.kin_angle_table, "Joint Angles")

        self.kin_dyadic_table = QtWidgets.QTableWidget(0, 6)
        self.kin_dyadic_table.setHorizontalHeaderLabels(
            [
                "Animal A",
                "KP A",
                "Animal B",
                "KP B",
                "Mean Dist (px)",
                "Close Contact (s)",
            ]
        )
        self.kin_dyadic_table.horizontalHeader().setStretchLastSection(True)
        subtabs.addTab(self.kin_dyadic_table, "Dyadic Pairs")
        layout.addWidget(subtabs, 1)
        return page

    def _build_video_and_swap_tab(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(8)

        # Section 1: Render Labeled Skeleton Video
        vid_box = QtWidgets.QGroupBox("Render Labeled Skeleton Video")
        vl = QtWidgets.QVBoxLayout(vid_box)
        r_v, self.ren_vid_edit = self._build_path_row(
            "Source Video:",
            "Input video (.mp4 / .avi / .mov)",
            allow_dir=False,
            file_filter="Videos (*.mp4 *.avi *.mov *.mkv);;All Files (*)",
        )
        r_p, self.ren_pose_edit = self._build_path_row(
            "Pose Source:", "LabelMe folder, SLEAP, DLC CSV/H5, or tracking CSV"
        )
        r_o, self.ren_out_edit = self._build_path_row(
            "Output Video:",
            "labeled_pose.mp4",
            save_mode=True,
            file_filter="MP4 Video (*.mp4);;AVI Video (*.avi)",
        )
        vl.addLayout(r_v)
        vl.addLayout(r_p)
        vl.addLayout(r_o)

        vopts = QtWidgets.QHBoxLayout()
        vopts.addWidget(QtWidgets.QLabel("Color:"))
        self.ren_color_combo = QtWidgets.QComboBox()
        self.ren_color_combo.addItem("Instance", "instance")
        self.ren_color_combo.addItem("Bodypart", "bodypart")
        self.ren_color_combo.addItem("Confidence", "confidence")
        vopts.addWidget(self.ren_color_combo)

        vopts.addWidget(QtWidgets.QLabel("p-cutoff:"))
        self.ren_conf_spin = QtWidgets.QDoubleSpinBox()
        self.ren_conf_spin.setRange(0.0, 1.0)
        self.ren_conf_spin.setSingleStep(0.05)
        self.ren_conf_spin.setValue(0.0)
        vopts.addWidget(self.ren_conf_spin)

        vopts.addWidget(QtWidgets.QLabel("Trail frames:"))
        self.ren_trail_spin = QtWidgets.QSpinBox()
        self.ren_trail_spin.setRange(0, 120)
        self.ren_trail_spin.setValue(10)
        vopts.addWidget(self.ren_trail_spin)

        self.ren_labels_cb = QtWidgets.QCheckBox("KP labels")
        vopts.addWidget(self.ren_labels_cb)
        self.ren_run_btn = QtWidgets.QPushButton("Render Labeled Video")
        self.ren_run_btn.clicked.connect(self._run_render_video)
        vopts.addStretch(1)
        vopts.addWidget(self.ren_run_btn)
        vl.addLayout(vopts)

        vopts2 = QtWidgets.QHBoxLayout()
        vopts2.addWidget(QtWidgets.QLabel("Trail node:"))
        self.ren_trail_node_combo = QtWidgets.QComboBox()
        self.ren_trail_node_combo.setEditable(True)
        self.ren_trail_node_combo.addItem("All keypoints", "all")
        self.ren_trail_node_combo.addItem("Centroid", "centroid")
        self.ren_trail_node_combo.setToolTip(
            "Select 'All keypoints', 'Centroid', or type a specific keypoint name"
        )
        vopts2.addWidget(self.ren_trail_node_combo)

        vopts2.addWidget(QtWidgets.QLabel("Trail opacity:"))
        self.ren_trail_alpha_spin = QtWidgets.QDoubleSpinBox()
        self.ren_trail_alpha_spin.setRange(0.05, 1.0)
        self.ren_trail_alpha_spin.setSingleStep(0.05)
        self.ren_trail_alpha_spin.setDecimals(2)
        self.ren_trail_alpha_spin.setValue(0.75)
        vopts2.addWidget(self.ren_trail_alpha_spin)

        self.ren_trail_fade_cb = QtWidgets.QCheckBox("Fade trail")
        self.ren_trail_fade_cb.setChecked(True)
        vopts2.addWidget(self.ren_trail_fade_cb)

        vopts2.addWidget(QtWidgets.QLabel("Start:"))
        self.ren_start_spin = QtWidgets.QSpinBox()
        self.ren_start_spin.setRange(0, 10_000_000)
        self.ren_start_spin.setValue(0)
        vopts2.addWidget(self.ren_start_spin)

        vopts2.addWidget(QtWidgets.QLabel("End (-1=end):"))
        self.ren_end_spin = QtWidgets.QSpinBox()
        self.ren_end_spin.setRange(-1, 10_000_000)
        self.ren_end_spin.setValue(-1)
        vopts2.addWidget(self.ren_end_spin)

        self.ren_include_unlabeled_cb = QtWidgets.QCheckBox("Include unlabeled frames")
        self.ren_include_unlabeled_cb.setChecked(True)
        vopts2.addWidget(self.ren_include_unlabeled_cb)
        vopts2.addStretch(1)
        vl.addLayout(vopts2)
        layout.addWidget(vid_box)

        # Section 2: Swap Pose Identities From Frame t Forward
        swap_box = QtWidgets.QGroupBox(
            "Swap Pose Instances From Frame Forward (Multi-Animal Proofreading)"
        )
        sl = QtWidgets.QVBoxLayout(swap_box)
        r_sd, self.swap_dir_edit = self._build_path_row(
            "LabelMe Folder:",
            "Directory containing frame JSONs or AnnotationStore",
        )
        sl.addLayout(r_sd)

        sopts = QtWidgets.QHBoxLayout()
        sopts.addWidget(QtWidgets.QLabel("Start frame:"))
        self.swap_start_spin = QtWidgets.QSpinBox()
        self.swap_start_spin.setRange(0, 10_000_000)
        sopts.addWidget(self.swap_start_spin)

        sopts.addWidget(QtWidgets.QLabel("End frame (-1=end):"))
        self.swap_end_spin = QtWidgets.QSpinBox()
        self.swap_end_spin.setRange(-1, 10_000_000)
        self.swap_end_spin.setValue(-1)
        sopts.addWidget(self.swap_end_spin)

        sopts.addWidget(QtWidgets.QLabel("Instance A:"))
        self.swap_a_edit = QtWidgets.QLineEdit()
        self.swap_a_edit.setPlaceholderText("e.g. mouse_1")
        sopts.addWidget(self.swap_a_edit)

        sopts.addWidget(QtWidgets.QLabel("Instance B:"))
        self.swap_b_edit = QtWidgets.QLineEdit()
        self.swap_b_edit.setPlaceholderText("e.g. mouse_2")
        sopts.addWidget(self.swap_b_edit)
        sl.addLayout(sopts)

        sbtns = QtWidgets.QHBoxLayout()
        self.swap_preview_btn = QtWidgets.QPushButton("Preview Swap (Dry Run)")
        self.swap_preview_btn.clicked.connect(lambda: self._run_swap(dry_run=True))
        self.swap_apply_btn = QtWidgets.QPushButton("Apply Swap Forward")
        self.swap_apply_btn.clicked.connect(lambda: self._run_swap(dry_run=False))
        sbtns.addStretch(1)
        sbtns.addWidget(self.swap_preview_btn)
        sbtns.addWidget(self.swap_apply_btn)
        sl.addLayout(sbtns)
        layout.addWidget(swap_box)

        self.video_swap_log = QtWidgets.QPlainTextEdit()
        self.video_swap_log.setReadOnly(True)
        layout.addWidget(self.video_swap_log, 1)
        return page

    def _build_qc_tab(self) -> QtWidgets.QWidget:
        from annolid.postprocessing.pose_label_qc import DETECTOR_HELP, ISSUE_LABELS

        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setSpacing(6)

        r_src, self.qc_src_edit = self._build_path_row(
            "Pose Source:",
            "LabelMe folder, SLEAP .slp/.h5, DLC CSV/H5, COCO JSON, or tracking CSV",
        )
        layout.addLayout(r_src)

        cfg_box = QtWidgets.QGroupBox("Detector Settings")
        cfg_v = QtWidgets.QVBoxLayout(cfg_box)
        cfg_v.setSpacing(4)

        scope_row = QtWidgets.QHBoxLayout()
        self.qc_user_only_cb = QtWidgets.QCheckBox("User-labeled instances only")
        self.qc_user_only_cb.setChecked(True)
        self.qc_user_only_cb.setToolTip(
            "Inspect only manual user-labeled instances by default; uncheck to also check predictions"
        )
        scope_row.addWidget(self.qc_user_only_cb)

        self.qc_exclude_occluded_cb = QtWidgets.QCheckBox(
            "Exclude occluded keypoints from geometry"
        )
        self.qc_exclude_occluded_cb.setChecked(True)
        self.qc_exclude_occluded_cb.setToolTip(
            "Ignore occluded keypoint coordinates in bone, extent, flip, and chain checks"
        )
        scope_row.addWidget(self.qc_exclude_occluded_cb)
        scope_row.addStretch(1)

        self.qc_defaults_btn = QtWidgets.QPushButton("Restore Defaults")
        self.qc_defaults_btn.clicked.connect(self._reset_qc_defaults)
        scope_row.addWidget(self.qc_defaults_btn)
        cfg_v.addLayout(scope_row)

        det_grid = QtWidgets.QGridLayout()
        self.qc_detector_cbs: dict[str, QtWidgets.QCheckBox] = {}
        detector_specs = (
            ("lr_flip", True),
            ("chimera", True),
            ("duplicate_split", True),
            ("bone_outlier", True),
            ("pose_extent", True),
            ("chain_order", False),
            ("negative_conflict", True),
        )
        for idx, (key, default_on) in enumerate(detector_specs):
            cb = QtWidgets.QCheckBox(ISSUE_LABELS.get(key, key))
            cb.setChecked(default_on)
            cb.setToolTip(DETECTOR_HELP.get(key, ""))
            self.qc_detector_cbs[key] = cb
            det_grid.addWidget(cb, idx // 4, idx % 4)
        cfg_v.addLayout(det_grid)

        chain_row = QtWidgets.QHBoxLayout()
        chain_row.addWidget(QtWidgets.QLabel("Ordered chains (optional):"))
        self.qc_chains_edit = QtWidgets.QLineEdit()
        self.qc_chains_edit.setPlaceholderText(
            "e.g. nose,neck,spine,tail_base,tail_tip ; tail_base,tail_mid,tail_tip"
        )
        chain_row.addWidget(self.qc_chains_edit, 1)
        self.qc_thresholds_toggle_btn = QtWidgets.QToolButton()
        self.qc_thresholds_toggle_btn.setText("Thresholds ▸")
        self.qc_thresholds_toggle_btn.setCheckable(True)
        self.qc_thresholds_toggle_btn.toggled.connect(self._toggle_qc_thresholds)
        chain_row.addWidget(self.qc_thresholds_toggle_btn)
        cfg_v.addLayout(chain_row)

        self.qc_thresholds_box = QtWidgets.QWidget()
        thr_row = QtWidgets.QHBoxLayout(self.qc_thresholds_box)
        thr_row.setContentsMargins(0, 2, 0, 0)
        thr_row.setSpacing(6)

        self.qc_bone_mad_spin = QtWidgets.QDoubleSpinBox()
        self.qc_bone_mad_spin.setRange(1.0, 20.0)
        self.qc_bone_mad_spin.setSingleStep(0.5)
        self.qc_bone_mad_spin.setDecimals(1)
        self.qc_bone_mad_spin.setValue(4.0)

        self.qc_extent_mad_spin = QtWidgets.QDoubleSpinBox()
        self.qc_extent_mad_spin.setRange(1.0, 20.0)
        self.qc_extent_mad_spin.setSingleStep(0.5)
        self.qc_extent_mad_spin.setDecimals(1)
        self.qc_extent_mad_spin.setValue(4.0)

        self.qc_chimera_ratio_spin = QtWidgets.QDoubleSpinBox()
        self.qc_chimera_ratio_spin.setRange(1.2, 10.0)
        self.qc_chimera_ratio_spin.setSingleStep(0.2)
        self.qc_chimera_ratio_spin.setDecimals(1)
        self.qc_chimera_ratio_spin.setValue(2.6)

        self.qc_dup_score_spin = QtWidgets.QDoubleSpinBox()
        self.qc_dup_score_spin.setRange(0.1, 1.0)
        self.qc_dup_score_spin.setSingleStep(0.05)
        self.qc_dup_score_spin.setDecimals(2)
        self.qc_dup_score_spin.setValue(0.55)

        self.qc_chain_angle_spin = QtWidgets.QDoubleSpinBox()
        self.qc_chain_angle_spin.setRange(45.0, 180.0)
        self.qc_chain_angle_spin.setSingleStep(5.0)
        self.qc_chain_angle_spin.setDecimals(0)
        self.qc_chain_angle_spin.setSuffix("°")
        self.qc_chain_angle_spin.setValue(135.0)

        thr_row.addWidget(QtWidgets.QLabel("Bone MAD:"))
        thr_row.addWidget(self.qc_bone_mad_spin)
        thr_row.addWidget(QtWidgets.QLabel("Extent MAD:"))
        thr_row.addWidget(self.qc_extent_mad_spin)
        thr_row.addWidget(QtWidgets.QLabel("Chimera Bridge:"))
        thr_row.addWidget(self.qc_chimera_ratio_spin)
        thr_row.addWidget(QtWidgets.QLabel("Dup Score:"))
        thr_row.addWidget(self.qc_dup_score_spin)
        thr_row.addWidget(QtWidgets.QLabel("Chain Turn:"))
        thr_row.addWidget(self.qc_chain_angle_spin)
        thr_row.addStretch(1)
        self.qc_thresholds_box.setVisible(False)
        cfg_v.addWidget(self.qc_thresholds_box)
        layout.addWidget(cfg_box)

        ctrl_row = QtWidgets.QHBoxLayout()
        self.qc_run_btn = QtWidgets.QPushButton("Run Label QC")
        self.qc_run_btn.clicked.connect(self._run_qc)
        ctrl_row.addWidget(self.qc_run_btn)

        ctrl_row.addWidget(QtWidgets.QLabel("Filter:"))
        self.qc_filter_combo = QtWidgets.QComboBox()
        self.qc_filter_combo.addItem("All Issues", "all")
        self.qc_filter_combo.currentIndexChanged.connect(self._render_qc_table)
        ctrl_row.addWidget(self.qc_filter_combo)

        self.qc_search_edit = QtWidgets.QLineEdit()
        self.qc_search_edit.setClearButtonEnabled(True)
        self.qc_search_edit.setPlaceholderText("Search instance, keypoint, or details…")
        self.qc_search_edit.textChanged.connect(lambda _txt: self._render_qc_table())
        ctrl_row.addWidget(self.qc_search_edit, 1)

        self.qc_hide_reviewed_cb = QtWidgets.QCheckBox("Hide reviewed")
        self.qc_hide_reviewed_cb.setChecked(False)
        self.qc_hide_reviewed_cb.toggled.connect(self._render_qc_table)
        ctrl_row.addWidget(self.qc_hide_reviewed_cb)

        self.qc_reviewed_label = QtWidgets.QLabel("0 / 0 reviewed")
        ctrl_row.addWidget(self.qc_reviewed_label)
        layout.addLayout(ctrl_row)

        nav_row = QtWidgets.QHBoxLayout()
        self.qc_prev_btn = QtWidgets.QPushButton("◀ Prev Issue")
        self.qc_prev_btn.setEnabled(False)
        self.qc_prev_btn.clicked.connect(lambda: self._step_qc_issue(-1))
        nav_row.addWidget(self.qc_prev_btn)

        self.qc_next_unreviewed_btn = QtWidgets.QPushButton("Next Unreviewed ▶")
        self.qc_next_unreviewed_btn.setEnabled(False)
        self.qc_next_unreviewed_btn.clicked.connect(self._jump_next_unreviewed_qc)
        nav_row.addWidget(self.qc_next_unreviewed_btn)

        self.qc_mark_all_btn = QtWidgets.QPushButton("Mark Visible Reviewed")
        self.qc_mark_all_btn.setEnabled(False)
        self.qc_mark_all_btn.clicked.connect(self._mark_visible_qc_reviewed)
        nav_row.addWidget(self.qc_mark_all_btn)

        self.qc_clear_reviewed_btn = QtWidgets.QPushButton("Clear Reviewed")
        self.qc_clear_reviewed_btn.setEnabled(False)
        self.qc_clear_reviewed_btn.clicked.connect(self._clear_qc_reviewed)
        nav_row.addWidget(self.qc_clear_reviewed_btn)

        nav_row.addStretch(1)

        self.qc_queue_btn = QtWidgets.QPushButton("Send Flagged to Queue")
        self.qc_queue_btn.setEnabled(False)
        self.qc_queue_btn.clicked.connect(self._send_qc_to_queue)
        nav_row.addWidget(self.qc_queue_btn)

        self.qc_export_btn = QtWidgets.QPushButton("Export JSON/CSV…")
        self.qc_export_btn.setEnabled(False)
        self.qc_export_btn.clicked.connect(self._export_qc_report)
        nav_row.addWidget(self.qc_export_btn)
        layout.addLayout(nav_row)

        self.qc_summary_label = QtWidgets.QLabel(
            "Run Label QC to detect left/right flips, mixed animal parts, duplicate/split instances, "
            "bone or animal-size outliers, chain reversals, and negative-frame conflicts."
        )
        self.qc_summary_label.setWordWrap(True)
        layout.addWidget(self.qc_summary_label)

        self.qc_table = QtWidgets.QTableWidget(0, 6)
        self.qc_table.setHorizontalHeaderLabels(
            ["Reviewed", "Frame", "Instance", "Score", "Issue", "Details"]
        )
        self.qc_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.qc_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.qc_table.setAlternatingRowColors(True)
        self.qc_table.setSortingEnabled(True)
        self.qc_table.horizontalHeader().setStretchLastSection(True)
        self.qc_table.setToolTip(
            "Double-click any row to jump the canvas to that frame and mark it reviewed"
        )
        self.qc_table.itemChanged.connect(self._on_qc_table_item_changed)
        self.qc_table.cellDoubleClicked.connect(self._on_qc_table_double_clicked)
        layout.addWidget(self.qc_table, 1)
        return page

    def _build_cutie_pose_id_tab(self) -> QtWidgets.QWidget:
        from annolid.gui.widgets.cutie_pose_id_audit_dialog import (
            CutiePoseIDAuditWidget,
        )

        self.cutie_pose_audit_widget = CutiePoseIDAuditWidget(
            owner_window=self._owner_window,
            pose_schema_provider=self._pose_schema_arg,
            parent=self,
        )
        self.cutie_pose_audit_widget.jumpToFrameRequested.connect(
            self.jumpToFrameRequested.emit
        )
        self.cutie_pose_audit_widget.queueFramesRequested.connect(
            self.queueFramesRequested.emit
        )
        self.cutie_pose_audit_widget.correctionApplied.connect(
            self.correctionApplied.emit
        )
        return self.cutie_pose_audit_widget
