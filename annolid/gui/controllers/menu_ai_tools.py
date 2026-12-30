"""AI, tracking, pose, training, Colab, Sim2Real, and Bot menu builders for MenuController."""

from __future__ import annotations

from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets

from annolid.gui.qt_compat import configure_compact_combo
from annolid.gui.widgets.text_prompt import AiRectangleWidget
from annolid.gui.widgets.video_recording import RecordingWidget
from annolid.utils.logger import logger

__all__ = ["MenuAiToolsMixin"]


class MenuAiToolsMixin:
    """Mixin providing AI, tracking, pose, training, and agent menu builders."""

    def _create_draw_and_toolbar_widgets(self) -> None:
        w = self._window
        here = w.here
        registry = self._actions

        w.createPolygonSAMMode = self._action_factory(
            w.tr("AI Polygons"),
            w.segmentAnything,
            icon="objects",
            tip=w.tr("Start creating polygons with segment anything"),
        )
        w.createPolygonSAMMode.setIcon(QtGui.QIcon(str(here / "icons/ai_polygons.svg")))

        # Configure in-tree actions from AnnolidWindowBase (do not replace them).
        # We wire draw-mode actions in AnnolidWindow after the canvas exists.
        try:
            w.actions.createAiPolygonMode.setIcon(QtGui.QIcon.fromTheme("objects"))
            w.actions.createAiPolygonMode.setToolTip(
                w.tr("Start drawing AI polygons. Ctrl+Click ends creation.")
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed configuring createAiPolygonMode icon/tooltip: %s", exc)
        try:
            w.actions.createAiMaskMode.setIcon(QtGui.QIcon.fromTheme("objects"))
            w.actions.createAiMaskMode.setToolTip(
                w.tr("Start drawing AI masks. Ctrl+Click ends creation.")
            )
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed configuring createAiMaskMode icon/tooltip: %s", exc)

        w.createGroundingSAMMode = self._action_factory(
            w.tr("Grounding SAM"),
            lambda: w.toggleDrawMode(False, createMode="grounding_sam"),
            None,
            "objects",
            w.tr("Start using grounding_sam"),
            enabled=False,
        )
        w.actions.createGroundingSAMMode = w.createGroundingSAMMode

        step_size = QtWidgets.QWidgetAction(w)
        step_size.setIcon(QtGui.QIcon(str(here / "icons/fast_forward.png")))
        step_size.setDefaultWidget(w.stepSizeWidget)
        w.stepSizeWidget.setWhatsThis(w.tr("Step for the next or prev image. e.g. 30"))
        w.stepSizeWidget.setEnabled(False)
        registry["step_size"] = step_size

        zoom_widget_action = QtWidgets.QWidgetAction(w)
        zoom_container = QtWidgets.QWidget(w)
        zoom_layout = QtWidgets.QVBoxLayout(zoom_container)
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        zoom_layout.setSpacing(1)
        zoom_label = QtWidgets.QLabel(w.tr("Zoom"), zoom_container)
        zoom_label.setAlignment(QtCore.Qt.AlignCenter)
        zoom_layout.addWidget(zoom_label)
        zoom_layout.addWidget(w.zoomWidget)
        zoom_widget_action.setDefaultWidget(zoom_container)
        registry["zoom_widget"] = zoom_widget_action

        ai_model_action = QtWidgets.QWidgetAction(w)
        model_container = QtWidgets.QWidget(w)
        model_layout = QtWidgets.QVBoxLayout(model_container)
        model_layout.setContentsMargins(0, 0, 0, 0)
        model_layout.setSpacing(1)
        model_label = QtWidgets.QLabel(w.tr("AI Model"), model_container)
        model_label.setAlignment(QtCore.Qt.AlignCenter)
        model_layout.addWidget(model_label)
        configure_compact_combo(
            w._selectAiModelComboBox,
            min_chars=14,
            popup_min_width=310,
            max_width=195,
        )
        w._selectAiModelComboBox.setMinimumWidth(145)
        model_layout.addWidget(w._selectAiModelComboBox)
        ai_model_action.setDefaultWidget(model_container)
        registry["ai_model_widget"] = ai_model_action

    def _ai_and_workflow_action_specs(
        self, settings_profile_specs: dict[str, dict[str, dict]]
    ) -> list[dict]:
        return [
            *self._agent_and_assistant_action_specs(),
            *self._tracking_and_studio_action_specs(),
            *self._training_and_pose_toggle_action_specs(),
            *self._three_d_and_remote_action_specs(settings_profile_specs),
        ]

    def _agent_and_assistant_action_specs(self) -> list[dict]:
        w = self._window
        here = w.here
        return [
            {
                "name": "open_ai_chat",
                "text": w.tr("Annolid &Bot…"),
                "slot": w.open_annolid_bot_dock,
                "tip": w.tr(
                    "Open Annolid Bot with multimodal chat, canvas/window sharing, and voice interaction"
                ),
                "icon_path": here / "icons/icon_annolid.png",
            },
            {
                "name": "draft_research_paper",
                "text": w.tr("Draft Research Paper with Swarm…"),
                "slot": w.open_research_paper_swarm,
                "tip": w.tr(
                    "Seed Annolid Bot with the multi-agent research paper workflow"
                ),
            },
            {
                "name": "open_memory_manager",
                "text": w.tr("&Memory Manager…"),
                "slot": self._open_memory_manager,
                "tip": w.tr(
                    "Create, browse, edit, and delete memory records across scopes"
                ),
            },
            {
                "name": "open_agent_workspace_onboarding",
                "text": w.tr("Agent Workspace &Onboarding…"),
                "slot": self._open_agent_workspace_onboarding,
                "tip": w.tr(
                    "Guide workspace template initialization, updates, and prune operations"
                ),
            },
            {
                "name": "open_agent_capabilities",
                "text": w.tr("Agent &Capabilities…"),
                "slot": self._open_agent_capabilities,
                "tip": w.tr(
                    "Inspect combined agent tools, skills, and task-based suggestions"
                ),
            },
            {
                "name": "open_runtime_manager",
                "text": w.tr("&Runtime && Optional Packages…"),
                "slot": w.open_runtime_manager_dialog,
                "tip": w.tr(
                    "Inspect and install optional ML, tracking, scientific, and WebEngine runtimes on demand"
                ),
            },
            {
                "name": "open_florence2",
                "text": w.tr("Florence-&2 Assistant"),
                "slot": w.openFlorence2,
                "tip": w.tr(
                    "Florence-2 captioning and segmentation panel for the current project"
                ),
                "icon_path": here / "icons/florence2.svg",
            },
            {
                "name": "open_image_editing",
                "text": w.tr("Image &Editing…"),
                "slot": w.openImageEditing,
                "tip": w.tr(
                    "Generate/edit images with Diffusers or stable-diffusion.cpp (supports Qwen-Image GGUF presets)"
                ),
                "icon_path": here / "icons/image_editing.svg",
            },
        ]

    def _tracking_and_studio_action_specs(self) -> list[dict]:
        w = self._window
        return [
            {
                "name": "downsample_video",
                "text": w.tr("&Downsample Video(s)…"),
                "slot": w.downsample_videos,
                "tip": w.tr("Downsample one video or a folder of videos"),
            },
            {
                "name": "zones",
                "text": w.tr("&Zones…"),
                "slot": w.open_zone_manager,
                "tip": w.tr(
                    "Open the zone dock to draw, label, recolor, and export explicit zone shapes"
                ),
            },
            {
                "name": "run_optical_flow",
                "text": w.tr("Run &Optical Flow..."),
                "slot": w.run_optical_flow_tool,
                "tip": w.tr(
                    "Run optical flow with saved settings, preview on canvas, and optionally export stats"
                ),
            },
            {
                "name": "stop_optical_flow",
                "text": w.tr("Stop Optical &Flow"),
                "slot": getattr(w, "stop_optical_flow_tool", None),
                "tip": w.tr("Stop an active background optical flow run"),
            },
            {
                "name": "tracking_reports",
                "text": w.tr("&Tracking Reports"),
                "slot": w.trigger_gap_analysis,
                "tip": w.tr("Generate tracking reports for the selected video"),
            },
            {
                "name": "identity_governor",
                "text": w.tr("&Identity Governor…"),
                "slot": w.open_identity_governor_dialog,
                "tip": w.tr(
                    "Review and repair identity swaps using policy-based distance, zone, and area rules"
                ),
            },
            {
                "name": "sam3_reset_session",
                "text": w.tr("Reset SAM3 &Session"),
                "slot": w.reset_sam3_session,
                "tip": w.tr(
                    "Reset active SAM3 session state without restarting the app"
                ),
            },
            {
                "name": "sam3_close_session",
                "text": w.tr("Close SAM3 S&ession"),
                "slot": w.close_sam3_session,
                "tip": w.tr("Close active SAM3 session and release its resources"),
            },
            {
                "name": "sam3_remove_object",
                "text": w.tr("Remove SAM3 &Object…"),
                "slot": w.remove_sam3_object,
                "tip": w.tr(
                    "Remove one tracked object by object ID from the active SAM3 session"
                ),
            },
            {
                "name": "fastpose_studio",
                "text": w.tr("&FastPose Studio (Train, Infer && Reports)…"),
                "slot": w.open_fastpose_studio,
                "tip": w.tr(
                    "Train FastPose v2.1 models (ResNet-18, ShuffleNetV2, MobileNetV3-Small, RepRes), run batched/ONNX/INT8 inference & temporal tracking, benchmark vs. SLEAP, and generate HTML/Markdown/CSV results reports"
                ),
                "icon_name": "train",
            },
            {
                "name": "vlm_keypoint_draft_studio",
                "text": w.tr("VLM &Keypoint Draft Studio (Zero-Shot Pose)…"),
                "slot": w.open_vlm_keypoint_draft_studio,
                "tip": w.tr(
                    "Draft anatomical keypoints zero-shot from plain-language descriptions using VLMs, flag uncertain or disagreeing placements for selective human review, preserve manual edits on re-runs, and export to DeepLabCut, SLEAP, or FastPose Studio"
                ),
            },
            {
                "name": "voice_studio",
                "text": w.tr("&Voice && Narration Studio…"),
                "slot": w.open_voice_studio,
                "tip": w.tr(
                    "Configure Pocket (Kyutai), Kokoro, Chatterbox, and gTTS voices, save/share portable voice profile bundles, preview speech, export WAV/MP3 audio, and generate multi-scene narration packs with SRT captions"
                ),
            },
            {
                "name": "explainer_video_studio",
                "text": w.tr("&Explainer Video Studio (3B1B / Lecture)…"),
                "slot": w.open_explainer_video_studio,
                "tip": w.tr(
                    "Build 3Blue1Brown / Andrew Ng style animated concept explainer videos with 1-concept-per-step storyboards, color-coded equation anatomy, historical timelines, live ValueTracker preview scrubber, and 1080p MP4 rendering"
                ),
            },
            {
                "name": "ocr_studio",
                "text": w.tr("&OCR Studio (OCRia-nano-1)…"),
                "slot": w.open_ocr_studio,
                "tip": w.tr(
                    "Run local CPU OCR (llamaindex/OCRia-nano-1) on canvas frames, images, video frames, and scanned PDFs, add OCR boxes to canvas, and export Markdown/JSON/CSV/SRT/LabelMe"
                ),
            },
            {
                "name": "pose_workbench",
                "text": w.tr("&Pose Estimation Workbench…"),
                "slot": w.open_pose_workbench,
                "shortcut": "Ctrl+Shift+P",
                "tip": w.tr(
                    "Evaluate pose predictions (RMSE/PCK/OKS), filter & interpolate tracks, extract active-learning outliers, compute pose kinematics, render labeled videos, swap identities, and run Label QC"
                ),
                "icon_name": "visualization",
            },
            {
                "name": "pose_label_qc",
                "text": w.tr("Pose Label &QC…"),
                "slot": lambda: w.open_pose_workbench(initial_tab="qc"),
                "tip": w.tr(
                    "Run automated pose label quality checks (L/R swaps, chimeras, duplicate/split instances, bone & extent outliers, chain order, negative conflicts)"
                ),
            },
            {
                "name": "cutie_pose_id_audit",
                "text": w.tr("Cutie Mask -> Pose ID &Audit…"),
                "slot": lambda: w.open_pose_workbench(initial_tab="cutie_pose_id"),
                "tip": w.tr(
                    "Auto-correct multi-animal pose instance IDs using Cutie tracked masks and triage only ambiguous/risky spans to minimize human review"
                ),
            },
            {
                "name": "next_labeled_frame",
                "text": w.tr("Next &Labeled Frame"),
                "slot": w.jumpToNextLabeledFrame,
                "shortcut": "Ctrl+Alt+Right",
                "tip": w.tr(
                    "Jump forward to the next labeled frame (including negative frames)"
                ),
            },
            {
                "name": "prev_labeled_frame",
                "text": w.tr("Previous La&beled Frame"),
                "slot": w.jumpToPrevLabeledFrame,
                "shortcut": "Ctrl+Alt+Left",
                "tip": w.tr(
                    "Jump backward to the previous labeled frame (including negative frames)"
                ),
            },
            {
                "name": "delete_predictions_outside_range",
                "text": w.tr("Delete Predictions &Outside Frame Range…"),
                "slot": w.promptDeletePredictionsOutsideRange,
                "tip": w.tr(
                    "Delete predicted annotations before Start Frame and after End Frame while protecting manual seeds and negative frames"
                ),
            },
        ]

    def _training_and_pose_toggle_action_specs(self) -> list[dict]:
        w = self._window
        here = w.here
        return [
            {
                "name": "run_agent",
                "text": w.tr("Run &Agent Analysis…"),
                "slot": w.open_agent_run_dialog,
                "tip": w.tr("Configure and launch the unified agent pipeline"),
                "icon_name": "visualization",
            },
            {
                "name": "training_wizard",
                "text": w.tr("Training &Wizard…"),
                "slot": w.open_training_wizard,
                "tip": w.tr("Step-by-step training configuration wizard"),
            },
            {
                "name": "model_zoo",
                "text": w.tr("Pretrained Model &Zoo…"),
                "slot": getattr(w, "open_model_zoo", lambda: None),
                "tip": w.tr(
                    "Browse, download, install, and share pretrained models by behavioral paradigm (~/.annolid/models)"
                ),
                "icon_name": "models",
            },
            {
                "name": "training_dashboard",
                "text": w.tr("Training &Monitor && Visualization…"),
                "slot": w.open_training_dashboard,
                "tip": w.tr(
                    "Open unified Training Monitor & Visualization Dashboard (live curves, run comparison, plots, and TensorBoard)"
                ),
                "icon_path": here / "icons/visualization.png",
            },
            {
                "name": "inference_wizard",
                "text": w.tr("&Inference Wizard…"),
                "slot": w.open_inference_wizard,
                "tip": w.tr("Run inference on videos with trained models"),
            },
            {
                "name": "polygon_classifier_workbench",
                "text": w.tr("&Polygon Classifier Workbench…"),
                "slot": w.open_polygon_classifier_workbench,
                "tip": w.tr(
                    "Create polygon feature datasets, train behavior classifiers, and run inference"
                ),
            },
            {
                "name": "pose_schema",
                "text": w.tr("Pose && Keypoint &Manager"),
                "slot": w.open_pose_schema_dialog,
                "tip": w.tr(
                    "Open unified pose/keypoint manager (schema path, order, sequencing)"
                ),
            },
            {
                "name": "frames",
                "text": w.tr("&Select / Extract frames"),
                "slot": w.frames,
                "shortcut": "Ctrl+Shift+E",
                "tip": w.tr(
                    "Select diverse frames for pose or segmentation (queue in video or extract images)"
                ),
                "icon_path": here / "icons/extract_frames.png",
            },
            {
                "name": "models",
                "text": w.tr("&Train models"),
                "slot": w.models,
                "shortcut": "Ctrl+Shift+T",
                "tip": w.tr("Train neural networks"),
                "icon_path": here / "icons/models.png",
            },
            {
                "name": "tracks",
                "text": w.tr("&Track Animals"),
                "slot": w.tracks,
                "shortcut": "Ctrl+Shift+O",
                "tip": w.tr("Track animals and Objects"),
                "icon_path": here / "icons/track.png",
            },
            {
                "name": "quality_control",
                "text": w.tr("&Quality Control"),
                "slot": w.quality_control,
                "shortcut": "Ctrl+Shift+Q",
                "tip": w.tr(
                    "Convert tracking results CSV to LabelMe frames for visual quality control"
                ),
                "icon_path": here / "icons/quality_control.png",
            },
            {
                "name": "toggle_pose_edges",
                "text": w.tr("Show Pose &Edges"),
                "slot": w.toggle_pose_edges_display,
                "tip": w.tr("Show/hide pose skeleton edges on the canvas"),
                "checkable": True,
                "checked": bool(getattr(w, "_show_pose_edges", False)),
            },
            {
                "name": "toggle_agent_mode",
                "text": w.tr("&Agent Mode"),
                "slot": w.toggle_agent_mode,
                "tip": w.tr("Show or hide agent-powered workflow tools"),
                "checkable": True,
                "checked": bool(getattr(w, "_agent_mode_enabled", True)),
            },
            {
                "name": "toggle_embedding_search",
                "text": w.tr("Frame Search (&Embedding)"),
                "slot": w.toggle_embedding_search,
                "tip": w.tr("Show/hide frame search (embedding) dock"),
                "checkable": True,
                "checked": bool(getattr(w, "_show_embedding_search", False)),
            },
            {
                "name": "toggle_pose_bbox_display",
                "text": w.tr("Show Pose &BBoxes"),
                "slot": w.toggle_pose_bbox_display,
                "tip": w.tr("Show/hide pose bounding boxes on the canvas"),
                "checkable": True,
                "checked": bool(getattr(w, "_show_pose_bboxes", True)),
            },
            {
                "name": "toggle_pose_bbox_save",
                "text": w.tr("Save Pose &BBoxes"),
                "slot": w.toggle_pose_bbox_saving,
                "tip": w.tr("Save pose bounding boxes for YOLO pose inference"),
                "checkable": True,
                "checked": bool(getattr(w, "_save_pose_bbox", True)),
            },
        ]

    def _three_d_and_remote_action_specs(
        self, settings_profile_specs: dict[str, dict[str, dict]]
    ) -> list[dict]:
        w = self._window
        here = w.here
        return [
            {
                "name": "video_depth_anything",
                "text": w.tr("Video Depth Anything..."),
                "slot": w.run_video_depth_anything,
                "tip": w.tr("Estimate depth for a video with Video-Depth-Anything"),
                "icon_path": here / "icons/depth_anything.svg",
            },
            {
                "name": "sam3d_reconstruct",
                "text": w.tr("Reconstruct 3D (SAM 3D)..."),
                "slot": w.run_sam3d_reconstruction,
                "tip": w.tr("Generate a 3D Gaussian splat from video"),
                "icon_path": here / "icons/reconstruct_3d.svg",
            },
            {
                "name": "build_brain_3d_model",
                "text": w.tr("Build Brain 3D Model..."),
                "slot": w.startBrain3DReconstructionWorkflow,
                "tip": w.tr(
                    "Reconstruct canonical 3D region tracks from sagittal polygon pages"
                ),
                "icon_path": here / "icons/reconstruct_3d.svg",
            },
            {
                "name": "open_brain_3d_session",
                "text": w.tr("Open Brain 3D Session"),
                "slot": w.openBrain3DSession,
                "tip": w.tr(
                    "Open the Brain 3D session dock for coronal plane and region-state editing"
                ),
            },
            {
                "name": "regenerate_brain_3d_coronal",
                "text": w.tr("Regenerate Coronal Planes"),
                "slot": w.regenerateBrain3DCoronalPlanes,
                "tip": w.tr(
                    "Generate synchronized editable coronal polygons from Brain 3D model"
                ),
            },
            {
                "name": "brain_3d_create_region_on_plane",
                "text": w.tr("Create Region On Plane"),
                "slot": w.createBrain3DRegionOnPlane,
                "tip": w.tr(
                    "Create the selected Brain 3D region on the active coronal plane"
                ),
            },
            {
                "name": "brain_3d_hide_region_on_plane",
                "text": w.tr("Hide Region On Plane"),
                "slot": w.hideBrain3DRegionOnPlane,
                "tip": w.tr(
                    "Hide the selected Brain 3D region on the active coronal plane"
                ),
            },
            {
                "name": "brain_3d_restore_region_on_plane",
                "text": w.tr("Restore Region On Plane"),
                "slot": w.restoreBrain3DRegionOnPlane,
                "tip": w.tr(
                    "Restore the selected Brain 3D region on the active coronal plane"
                ),
            },
            {
                "name": "apply_coronal_edits_to_brain_3d",
                "text": w.tr("Apply Current Coronal Edits to Brain 3D"),
                "slot": w.applyCurrentCoronalEditsToBrain3DModel,
                "tip": w.tr(
                    "Push current coronal polygon edits back into the canonical Brain 3D model"
                ),
            },
            {
                "name": "open_brain_3d_preview",
                "text": w.tr("Open Brain 3D Preview"),
                "slot": w.openBrain3DMeshPreview,
                "tip": w.tr(
                    "Export canonical Brain 3D mesh and open it in the Three.js viewer"
                ),
            },
            {
                "name": "optical_flow_settings",
                "text": w.tr("Optical Flow Settings..."),
                "slot": w.configure_optical_flow_settings,
                "tip": w.tr("Configure optical flow backend, overlays, and outputs"),
            },
            settings_profile_specs["optical_flow"]["apply"],
            settings_profile_specs["optical_flow"]["save"],
            {
                "name": "depth_settings",
                "text": w.tr("Depth Settings..."),
                "slot": w.configure_video_depth_settings,
                "tip": w.tr("Configure Video-Depth-Anything defaults"),
            },
            settings_profile_specs["video_depth_anything"]["apply"],
            settings_profile_specs["video_depth_anything"]["save"],
            {
                "name": "sam3d_settings",
                "text": w.tr("SAM 3D Settings..."),
                "slot": w.configure_sam3d_settings,
                "tip": w.tr("Configure SAM 3D repository, checkpoints, and Python env"),
            },
            settings_profile_specs["sam3d"]["apply"],
            settings_profile_specs["sam3d"]["save"],
            {
                "name": "colab",
                "text": w.tr("Google &Colab…"),
                "slot": w.train_on_colab,
                "tip": w.tr(
                    "Authenticate with Google Colab and run GPU training or inference remotely"
                ),
                "icon_path": here / "icons/colab.png",
            },
            {
                "name": "sim2real_studio",
                "text": w.tr("Sim-to-Real &Studio (3D Sim → Colab)…"),
                "slot": w.open_sim2real_studio,
                "tip": w.tr(
                    "Match example videos to Mouse/Fly 3D simulations, generate synthetic datasets, iterate on Colab, and write reports"
                ),
                "icon_path": here / "icons/colab.png",
            },
            {
                "name": "mouse_body_part_studio",
                "text": w.tr("3D Mouse &Body-Part Studio (ANTs SyN / MorphNet)…"),
                "slot": w.open_mouse_body_part_studio,
                "tip": w.tr(
                    "Estimate anatomical mouse body parts inside Cutie/SAM/YOLO instance masks via ANTs-inspired 3D Mouse Atlas SyN registration or a compact trainable MorphNet"
                ),
                "icon_path": here / "icons/reconstruct_3d.svg",
            },
            {
                "name": "add_stamps_action",
                "text": w.tr("Add Real-Time Stamps…"),
                "slot": w._add_real_time_stamps,
                "tip": w.tr("Populate CSVs with true frame timestamps"),
                "icon_name": "timestamp",
            },
        ]

    def _create_ai_tool_and_recording_widgets(
        self, settings_profile_specs: dict[str, dict[str, dict]]
    ) -> None:
        w = self._window
        here = w.here
        registry = self._actions

        w.aiRectangle = AiRectangleWidget()
        w.aiRectangle.runRequested.connect(w._grounding_sam_interactive)
        w.aiRectangle.stopRequested.connect(w._cancel_grounding_sam)

        def _active_recording_view():
            stack = getattr(w, "_viewer_stack", None) or getattr(
                w, "viewer_stack", None
            )
            if stack is not None and hasattr(stack, "currentWidget"):
                current = stack.currentWidget()
                if current is not None:
                    # Prefer raw canvas widget when a scroll area wrapping canvas is active.
                    for scroll_attr in ("_main_scroll_area", "scrollArea"):
                        scroll = getattr(w, scroll_attr, None)
                        if scroll is not None and current is scroll:
                            return getattr(w, "canvas", current)
                    return current
            return getattr(w, "canvas", None)

        def _recording_source_fps():
            loader = getattr(w, "video_loader", None)
            return getattr(loader, "fps", None) if loader is not None else None

        def _recording_default_dir():
            for attr in ("video_file", "imagePath", "filename"):
                raw = getattr(w, attr, None)
                if raw:
                    parent = Path(str(raw)).parent
                    if parent.is_dir():
                        return str(parent)
            last_dir = getattr(w, "lastOpenDir", None)
            if last_dir and Path(str(last_dir)).is_dir():
                return str(last_dir)
            return None

        def _recording_source_stem():
            for attr in ("video_file", "imagePath", "filename"):
                raw = getattr(w, attr, None)
                if raw:
                    return Path(str(raw)).stem
            return "canvas"

        def _show_recording_status(msg: str) -> None:
            bar = w.statusBar() if hasattr(w, "statusBar") else None
            if bar is not None:
                bar.showMessage(msg, 4000)

        w.recording_widget = RecordingWidget(
            lambda: w.canvas,
            parent=w,
            active_view_getter=_active_recording_view,
            window_getter=lambda: w,
            source_fps_getter=_recording_source_fps,
            default_dir_getter=_recording_default_dir,
            source_stem_getter=_recording_source_stem,
            settings_getter=lambda: getattr(w, "settings", None),
        )
        w.recording_widget.recording_status_changed.connect(_show_recording_status)
        w.recording_menu = w.recording_widget.build_menu(w)

        w.patch_similarity_action = self._action_factory(
            w.tr("Patch Similarity"),
            w._toggle_patch_similarity_tool,
            icon="visualization",
            tip=w.tr("Click on the frame to generate a DINO patch similarity heatmap"),
        )
        w.patch_similarity_action.setCheckable(True)
        w.patch_similarity_action.setIcon(
            QtGui.QIcon(str(here / "icons/visualization.png"))
        )

        w.patch_similarity_settings_action = self._action_factory(
            w.tr("Patch Similarity Settings…"),
            w._open_patch_similarity_settings,
            tip=w.tr("Choose model and overlay opacity for patch similarity"),
        )
        w.apply_patch_similarity_profile_action = self._create_action_from_spec(
            settings_profile_specs["patch_similarity"]["apply"]
        )
        w.save_patch_similarity_profile_action = self._create_action_from_spec(
            settings_profile_specs["patch_similarity"]["save"]
        )

        w.pca_map_action = self._action_factory(
            w.tr("PCA Feature Map"),
            w._toggle_pca_map_tool,
            icon="visualization",
            tip=w.tr(
                "Toggle a PCA-colored DINO feature map overlay for the current frame"
            ),
        )
        w.pca_map_action.setCheckable(True)
        w.pca_map_action.setIcon(QtGui.QIcon(str(here / "icons/visualization.png")))

        w.pca_map_settings_action = self._action_factory(
            w.tr("PCA Feature Map Settings…"),
            w._open_pca_map_settings,
            tip=w.tr("Choose model and overlay opacity for the PCA map"),
        )
        w.apply_pca_map_profile_action = self._create_action_from_spec(
            settings_profile_specs["pca_map"]["apply"]
        )
        w.save_pca_map_profile_action = self._create_action_from_spec(
            settings_profile_specs["pca_map"]["save"]
        )

        w.realtime_control_action = self._action_factory(
            w.tr("Realtime Control…"),
            w._show_realtime_control_dialog,
            icon="fast_forward",
            tip=w.tr("Configure and launch realtime inference"),
        )
        w.realtime_control_action.setIcon(
            QtGui.QIcon(str(here / "icons/fast_forward.png"))
        )

        # Keep a registry entry for backwards compatibility.
        try:
            registry["create_ai_polygon_mode"] = w.actions.createAiPolygonMode
        except (AttributeError, TypeError) as exc:
            logger.debug("Failed registering create_ai_polygon_mode alias: %s", exc)

    def _create_pose_keypoint_actions(self) -> None:
        w = self._window

        # ------------------------------------------------------------------
        # Pose/keypoint annotation helpers (visible vs occluded)
        # ------------------------------------------------------------------
        w.toggle_keypoint_visibility_action = self._action_factory(
            w.tr("Toggle Keypoint Visibility"),
            w.toggle_selected_keypoint_visibility,
            shortcut="Ctrl+Alt+I",
            tip=w.tr("Toggle selected keypoint(s) between visible and occluded"),
        )
        w.mark_keypoint_visible_action = self._action_factory(
            w.tr("Mark Keypoint Visible"),
            lambda: w.set_selected_keypoint_visibility(True),
            shortcut="Ctrl+Alt+V",
            tip=w.tr("Mark selected keypoint(s) as visible (v=2)"),
        )
        w.mark_keypoint_occluded_action = self._action_factory(
            w.tr("Mark Keypoint Occluded"),
            lambda: w.set_selected_keypoint_visibility(False),
            shortcut="Ctrl+Alt+O",
            tip=w.tr("Mark selected keypoint(s) as occluded (v=1)"),
        )
        w.toggle_negative_frame_action = self._action_factory(
            w.tr("Toggle Negative (Background) Frame"),
            w.toggleNegativeFrame,
            shortcut="Ctrl+Shift+B",
            tip=w.tr(
                "Mark or unmark the current frame as an explicit negative (empty background) training frame"
            ),
        )
        w.merge_pose_instances_action = self._action_factory(
            w.tr("Merge Pose Instances…"),
            w.mergePoseInstances,
            tip=w.tr(
                "Merge two partial pose instances on the current frame into one complete instance"
            ),
        )

        # View pose display helpers (occluded toggle, transient focus mode, live trails)
        def _toggle_show_occluded(checked: bool) -> None:
            canvas_obj = getattr(w, "canvas", None)
            if canvas_obj is not None and hasattr(
                canvas_obj, "setShowOccludedKeypoints"
            ):
                canvas_obj.setShowOccludedKeypoints(bool(checked))

        w.toggle_show_occluded_keypoints_action = self._action_factory(
            w.tr("Show &Occluded Keypoints"),
            _toggle_show_occluded,
            shortcut="Shift+V",
            tip=w.tr("Show or hide occluded pose keypoints on the canvas"),
            checkable=True,
            checked=True,
        )

        def _toggle_live_pose_trails(checked: bool) -> None:
            canvas_obj = getattr(w, "canvas", None)
            if canvas_obj is not None and hasattr(canvas_obj, "setShowPoseTrails"):
                canvas_obj.setShowPoseTrails(bool(checked))

        w.toggle_pose_trails_action = self._action_factory(
            w.tr("Show Live Pose &Trails"),
            _toggle_live_pose_trails,
            tip=w.tr("Show fading recent pose motion trails on the canvas"),
            checkable=True,
            checked=False,
        )

        w.instance_focus_menu = QtWidgets.QMenu(w.tr("Instance &Focus Mode"), w)
        w.instance_focus_group = QtWidgets.QActionGroup(w)
        w.instance_focus_group.setExclusive(True)
        w.instance_focus_actions = {}
        for mode_key, mode_label, mode_tip in (
            (
                "manual",
                "Manual Visibility (Default)",
                "Respect individual shape visibility checkboxes",
            ),
            (
                "selected_only",
                "Only Selected Pose Instance",
                "Temporarily isolate only the currently selected pose instance on the canvas",
            ),
            (
                "all_visible_selected_occluded",
                "All Visible + Selected Occluded",
                "Show visible keypoints for all instances, and occluded keypoints only for the selected instance",
            ),
        ):
            act = self._action_factory(
                w.tr(mode_label),
                lambda _checked=False, mk=mode_key: (
                    w.canvas.setInstanceFocusMode(mk)
                    if getattr(w, "canvas", None) is not None
                    and hasattr(w.canvas, "setInstanceFocusMode")
                    else None
                ),
                tip=w.tr(mode_tip),
                checkable=True,
                checked=(mode_key == "manual"),
            )
            w.instance_focus_group.addAction(act)
            w.instance_focus_menu.addAction(act)
            w.instance_focus_actions[mode_key] = act

        try:
            w.actions.editMenu = tuple(getattr(w.actions, "editMenu", ())) + (
                None,
                w.toggle_keypoint_visibility_action,
                w.mark_keypoint_visible_action,
                w.mark_keypoint_occluded_action,
                None,
                w.merge_pose_instances_action,
                w.toggle_negative_frame_action,
            )
        except (AttributeError, TypeError) as exc:
            logger.debug("Failed extending actions.editMenu tuple: %s", exc)
        try:
            edit_menu = getattr(w.menus, "edit", None)
            if self._is_menu_alive(edit_menu):
                edit_menu.addSeparator()
                edit_menu.addAction(w.merge_pose_instances_action)
                edit_menu.addAction(w.toggle_negative_frame_action)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed appending pose actions to edit menu: %s", exc)

        try:
            w.actions.menu = tuple(getattr(w.actions, "menu", ())) + (
                None,
                w.toggle_keypoint_visibility_action,
                w.mark_keypoint_visible_action,
                w.mark_keypoint_occluded_action,
            )
        except (AttributeError, TypeError) as exc:
            logger.debug("Failed extending actions.menu tuple: %s", exc)

        try:
            label_list_menu = getattr(w.menus, "labelList", None)
            if label_list_menu is not None:
                label_list_menu.addSeparator()
                label_list_menu.addAction(w.toggle_keypoint_visibility_action)
                label_list_menu.addAction(w.mark_keypoint_visible_action)
                label_list_menu.addAction(w.mark_keypoint_occluded_action)
        except (AttributeError, RuntimeError) as exc:
            logger.debug("Failed appending keypoint actions to labelList menu: %s", exc)

    def _populate_video_and_ai_menus(self) -> None:
        w = self._window
        actions = self._actions

        # ============================================================
        # VIDEO TOOLS MENU - Video processing and manipulation
        # ============================================================
        video_sections = [
            (
                actions["prev_labeled_frame"],
                actions["next_labeled_frame"],
                actions["delete_predictions_outside_range"],
            ),
            (
                w.open_segment_editor_action,
                actions["frames"],
                actions["downsample_video"],
                actions["zones"],
                actions["open_audio"],
                actions["boris_sync_dock"],
            ),
            (
                actions["run_optical_flow"],
                actions["stop_optical_flow"],
                actions["identity_governor"],
                actions["cutie_pose_id_audit"],
                actions["video_depth_anything"],
                actions["add_stamps_action"],
            ),
        ]
        self._add_menu_sections(w.menus.video_tools, video_sections)

        # ============================================================
        # AI & MODELS MENU - Machine learning hub
        # ============================================================
        ai_sections = [
            # Streamlined wizards first
            (
                actions["model_zoo"],
                actions["training_wizard"],
                actions["training_dashboard"],
                actions["inference_wizard"],
                actions["fastpose_studio"],
                actions["vlm_keypoint_draft_studio"],
                actions["voice_studio"],
                actions["explainer_video_studio"],
                actions["ocr_studio"],
                actions["polygon_classifier_workbench"],
            ),
            # Legacy training dialog
            (
                actions["models"],
                actions["colab"],
                actions["sim2real_studio"],
                actions["mouse_body_part_studio"],
            ),
            # AI-assisted annotation tools
            (
                actions["open_ai_chat"],
                actions["draft_research_paper"],
                w.createPolygonSAMMode,
                actions["open_florence2"],
                actions["open_image_editing"],
            ),
            # Tracking and quality
            (
                actions["tracks"],
                actions["quality_control"],
                w.realtime_control_action,
            ),
            (
                actions["sam3_reset_session"],
                actions["sam3_close_session"],
                actions["sam3_remove_object"],
            ),
        ]
        self._add_menu_sections(w.menus.ai_models, ai_sections)

    def _open_memory_manager(self) -> None:
        w = self._window
        dialog = getattr(w, "_memory_manager_dialog", None)
        if dialog is None:
            from annolid.gui.widgets.memory_manager_dialog import MemoryManagerDialog

            parent = w if isinstance(w, QtWidgets.QWidget) else None
            dialog = MemoryManagerDialog(parent)
            w._memory_manager_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _open_agent_workspace_onboarding(self) -> None:
        w = self._window
        dialog = getattr(w, "_agent_workspace_onboarding_dialog", None)
        if dialog is None:
            from annolid.gui.widgets.agent_workspace_onboarding_dialog import (
                AgentWorkspaceOnboardingDialog,
            )

            parent = w if isinstance(w, QtWidgets.QWidget) else None
            dialog = AgentWorkspaceOnboardingDialog(parent)
            w._agent_workspace_onboarding_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _open_agent_capabilities(self) -> None:
        w = self._window
        dialog = getattr(w, "_agent_capabilities_dialog", None)
        if dialog is None:
            from annolid.gui.widgets.agent_capabilities_dialog import (
                AgentCapabilitiesDialog,
            )

            parent = w if isinstance(w, QtWidgets.QWidget) else None
            dialog = AgentCapabilitiesDialog(parent)
            w._agent_capabilities_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _show_annolid_bot_dock(self) -> None:
        try:
            open_bot = getattr(self._window, "open_annolid_bot_dock", None)
            if callable(open_bot):
                open_bot()
        except Exception as exc:
            logger.debug("Failed opening Annolid Bot dock: %s", exc)
            return
